// moe.cu — Hy4 LatentMoE on this rank (contract: moe.h).
//
// Kernel structure after TensorFold @73acccd (Apache-2.0): zig/kernels/cuda/exl3_experts.cu, exl3_grouped.cuh
// (per-lane trellis loads, decode into the two B fragments, 16-row member tiles, smem fixed-order epilogue),
// exl3_decode.cuh (fwht128, 4 values a lane). EXL3 decode: kernels/exl3/exl3_dq.cuh (after ExLlamaV3, MIT,
// Copyright (c) 2025 Turboderp).
//
// Flow of moe_experts (P = 16·T (token, slot) pairs, pair p = 16·t + k):
//   plan     pairs grouped by expert (id order), members in pair order; items = (expert, first member, count ≤ R),
//            R = 16 (decode) / 64 (prefill) — counting sort with int counters only (deterministic)
//   rotate   xh[mat][p] = fp16(H128(xl[t] · suh_mat[e]) · 2^-3.5), mat = gate, up — once per (pair, matrix)
//   gate/up  CTA = (item, 128 of this rank's 768 columns); warp w = column tile w of gate and of up; per k16 tile one
//            MMA per (m-tile, n8 half) into a chain from 0 over the 96 k tiles ascending. Epilogue: H128 · 2^-3.5 · svh
//            → bf16 g, u → SwiGLU-clamp → a (bf16) → down's input rotation → xd fp16 [P, 768]
//   down     CTA = (item, 256 of the 1536 output columns); warp w = tiles 2w, 2w+1; 48 k tiles. Epilogue: H128 ·
//            2^-3.5 · svh · w_k → bf16 → o [P, 1536]
//   combine  yl[t] = bf16(Σ_k fp32(o[16t + k])), k ascending
// A operands: decode = fp16 rows read straight from L2 (xh / xd, 32-bit loads); prefill = 64 rows staged in shared
// memory by cp.async, k chunks double-buffered (ldmatrix). Same values, same MMA chain → same bits.
#include "kernels/moe/moe.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "kernels/exl3/exl3_dq.cuh"
#include "model/patches.h"

namespace hy4 {

namespace {
namespace cg = cooperative_groups;

constexpr int kKtGU = kLatent / 16;      // 96 k tiles of gate / up
constexpr int kNtGU = kMoeInterR / 16;   // 48 column tiles of gate / up on this rank
constexpr int kKtD = kMoeInterR / 16;    // 48 k tiles of down on this rank
constexpr int kNtD = kLatent / 16;       // 96 column tiles of down
constexpr int kDecMax = 32;              // T ≤ kDecMax → decode kernels
constexpr int kRowsDec = 16, kRowsPf = 64;
constexpr int kChunk = 512;              // plan: pairs per counting block
constexpr float kHad = 0.088388347648f;  // 1/√128 (tools/ref/exl3_ref.py HAD_SCALE)
constexpr int kAS = 136;                 // smem A row stride (halves): 272 B, conflict-free ldmatrix

// ---- device helpers -------------------------------------------------------------------------------------------
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t ldw(const uint32_t* p) {  // weight stream: read once, no L1 allocation
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld32(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }

// K 4 tile: lane L holds word L; its windows span words L−1, L (exl3_dq.cuh lane_start<4>: word L−1, offset 20)
__device__ __forceinline__ void dec4(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
  const uint32_t ww[2] = {__shfl_sync(0xffffffffu, w, (lane + 31) & 31), w};
  exl3::lane_frag<4>(ww, lane, b0, b1);
}
#include "kernels/moe/moe_tile.cuh"  // Tile<K2>: the expert kernels' tile format (K 4: dec4, K 3.5, K 3)

// Unnormalized WHT of 128 fp32 values, lane l holds 4l..4l+3: strides 1, 2 in-lane, then 4 … 64 (xor 1 … 16);
// lower index gets lo + hi, upper lo − hi (tools/ref/exl3_ref.py fwht order)
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
  const float a = __fadd_rn(v[0], v[1]), b = __fsub_rn(v[0], v[1]), c = __fadd_rn(v[2], v[3]), d = __fsub_rn(v[2], v[3]);
  v[0] = __fadd_rn(a, c), v[1] = __fadd_rn(b, d), v[2] = __fsub_rn(a, c), v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? __fsub_rn(o, v[j]) : __fadd_rn(v[j], o);
    }
}
__device__ __forceinline__ void ld4(const bf16* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
__device__ __forceinline__ void ld4(const half* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
__device__ __forceinline__ uint2 pack_h4(const float (&v)[4]) {  // fp16(v · 2^-3.5), 4 values
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ uint2 pack_b4(const float (&v)[4]) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Rotated input block of one row: fp16(H128(x · suh) · 2^-3.5), lane's 4 values
template <class XT>
__device__ __forceinline__ uint2 rot4(const XT* x, const half* suh, int lane) {
  float v[4], s[4];
  ld4(x + 4 * lane, v);
  ld4(suh + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  return pack_h4(v);
}

// gate/up epilogue of one row's 128 columns (lane: c = 4·lane + j of block nb): g, u (fp32 MMA sums) → xd
__device__ __forceinline__ void gu_finish(float (&g)[4], float (&u)[4], int lane, const half* svg, const half* svu,
                                          const half* sud, half* xd) {
  fwht128(g, lane);
  fwht128(u, lane);
  float sg[4], su[4], sd[4], a[4];
  ld4(svg + 4 * lane, sg);
  ld4(svu + 4 * lane, su);
  ld4(sud + 4 * lane, sd);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gg = fminf(bf16r(__fmul_rn(__fmul_rn(g[j], kHad), sg[j])), kSwigluLimit);
    const float uu = fmaxf(fminf(bf16r(__fmul_rn(__fmul_rn(u[j], kHad), su[j])), kSwigluLimit), -kSwigluLimit);
    const float act = bf16r(__fdiv_rn(gg, __fadd_rn(1.0f, expf(-gg))));   // silu, rounded (vLLM silu_kernel)
    a[j] = __fmul_rn(bf16r(__fmul_rn(act, uu)), sd[j]);                    // a · suh_down (exact)
  }
  fwht128(a, lane);
  *reinterpret_cast<uint2*>(xd + 4 * lane) = pack_h4(a);
}
// down epilogue of one row's 128 columns: o = bf16(H128(y) · 2^-3.5 · svh · w)
__device__ __forceinline__ void dn_finish(float (&y)[4], int lane, const half* svd, float wk, bf16* o) {
  fwht128(y, lane);
  float sv[4];
  ld4(svd + 4 * lane, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) y[j] = __fmul_rn(__fmul_rn(__fmul_rn(y[j], kHad), sv[j]), wk);
  *reinterpret_cast<uint2*>(o + 4 * lane) = pack_b4(y);
}

__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], const half* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s));
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- router ---------------------------------------------------------------------------------------------------
// Fixed order (moe.h): lane c of a warp owns k = 256i + 8c + j (i = 0..11, j = 0..7), one fmaf chain from 0 in that
// order; then the 32 lane partials by xor-butterfly 16 … 1. Both kernels below run exactly that per (token, expert).
constexpr int kRI = kHidden / 256;  // 12 steps of 8 values a lane
__device__ __forceinline__ void cvt8(const uint4& u, float (&f)[8], bool bf) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float2 v;
    if (bf) v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    else v = __half22float2(*reinterpret_cast<const half2*>(&w[q]));
    f[2 * q] = v.x, f[2 * q + 1] = v.y;
  }
}
__device__ __forceinline__ float lane_tree(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
// decode / verify: warp = one expert × TT tokens, block = 4 experts
template <int TT>
__global__ void __launch_bounds__(128) k_logits_dec(const bf16* __restrict__ x, const half* __restrict__ wr, int T,
                                                    float* __restrict__ logits) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + warp, t0 = blockIdx.y * TT;
  const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * kHidden) + lane;
  const uint4* xr[TT];
#pragma unroll
  for (int r = 0; r < TT; ++r) xr[r] = reinterpret_cast<const uint4*>(x + size_t(min(t0 + r, T - 1)) * kHidden) + lane;
  float acc[TT] = {};
  uint4 wv[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wv[i] = ldg16(w + 32 * i);
#pragma unroll
  for (int i = 0; i < kRI; ++i) {
    float wf[8];
    cvt8(wv[i], wf, false);
#pragma unroll
    for (int r = 0; r < TT; ++r) {
      float xf[8];
      cvt8(xr[r][32 * i], xf, true);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < TT; ++r) {
    const float v = lane_tree(acc[r]);
    if (lane == 0 && t0 + r < T) logits[size_t(t0 + r) * kExperts + e] = v;
  }
}
// prefill: block = 16 tokens × 32 experts, warp = 8 tokens × 8 experts (lane = k slice), 256-wide k steps in smem
constexpr int kRS = 256;  // smem row stride (halves) of a 256-wide step (a warp reads one row: no conflicts)
__global__ void __launch_bounds__(256, 1) k_logits_pf(const bf16* __restrict__ x, const half* __restrict__ wr, int T,
                                                      float* __restrict__ logits) {
  __shared__ __align__(16) uint16_t sx[2][16 * kRS], sw[2][32 * kRS];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * 16, e0 = blockIdx.x * 32;
  const int wt = (warp >> 2) * 8, we = (warp & 3) * 8;
  auto stage = [&](int i, int b) {  // x 16 × 512 B, w 32 × 512 B: 48 × 32 16-B pieces, 6 a thread
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      const int s = q * 256 + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < 16) {
        const int t = t0 + row;
        cp16(&sx[b][row * kRS + seg * 8], x + size_t(min(t, T - 1)) * kHidden + i * 256 + seg * 8, true);
      } else {
        cp16(&sw[b][(row - 16) * kRS + seg * 8], wr + size_t(e0 + row - 16) * kHidden + i * 256 + seg * 8, true);
      }
    }
    cp_commit();
  };
  float acc[8][8] = {};
  stage(0, 0);
  for (int i = 0; i < kRI; ++i) {
    if (i + 1 < kRI) {
      stage(i + 1, (i + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int b = i & 1;
    float xf[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) cvt8(*reinterpret_cast<const uint4*>(&sx[b][(wt + r) * kRS + 8 * lane]), xf[r], true);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float wf[8];
      cvt8(*reinterpret_cast<const uint4*>(&sw[b][(we + q) * kRS + 8 * lane]), wf, false);
#pragma unroll
      for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float v = lane_tree(acc[r][q]);
      if (lane == 0 && t0 + wt + r < T) logits[size_t(t0 + wt + r) * kExperts + e0 + we + q] = v;
    }
}

__device__ __forceinline__ uint64_t topk_key(float v, int e) {  // vLLM TopKRedType: twiddled value, 65535 − id
  const uint32_t b = __float_as_uint(v);
  const uint32_t tw = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (uint64_t(tw) << 32) | uint32_t(0xFFFF & (65535 - e));
}
// One warp per token: vLLM single_group_topk_block_kernel (sigmoid, + bias, top 16, renormalize · 3.998)
__global__ void __launch_bounds__(256) k_topk(const float* __restrict__ logits, const float* __restrict__ bias, int T,
                                              int* __restrict__ ids, float* __restrict__ wts) {
  __shared__ float ss[8][kExperts];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.x * 8 + warp;
  if (t >= T) return;
  uint64_t key[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int e = lane + 32 * j;
    const float l = logits[size_t(t) * kExperts + e], b = bias[e];
    float s = 0.f, sel = -INFINITY;
    if (isfinite(l) && isfinite(b)) {
      s = 0.5f * tanhf(0.5f * l) + 0.5f;
      sel = __fadd_rn(s, b);
      if (sel == 0.f) sel = 0.f;
    }
    ss[warp][e] = s;
    key[j] = topk_key(sel, e);
  }
  __syncwarp();
  uint64_t mine = 0;
  for (int k = 0; k < kTopK; ++k) {
    uint64_t best = key[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) best = key[j] > best ? key[j] : best;
    uint64_t top = best;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xffffffffu, top, m);
      top = o > top ? o : top;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (key[j] == top) key[j] = 0;  // below every real key
    if (lane == k) mine = top;
  }
  const int e = 65535 - int(mine & 0xFFFF);
  const bool fin = lane < kTopK && uint32_t(mine >> 32) != topk_key(-INFINITY, 0) >> 32;
  const float s = fin ? ss[warp][e] : 0.f;
  const unsigned fmask = __ballot_sync(0xffffffffu, fin);
  const float sum = cg::reduce(cg::tiled_partition<32>(cg::this_thread_block()), s, cg::plus<float>());
  if (lane < kTopK) {
    float out = 0.f;
    if (fmask == 0) out = 1.0f / float(kTopK);
    else if (fin) out = s * (kRouteScale / (sum + 1e-20f));
    ids[t * kTopK + lane] = e;
    wts[t * kTopK + lane] = out;
  }
}

// ---- plan -----------------------------------------------------------------------------------------------------
// exclusive scan over a 512-thread block (sh: 16 ints); total of all threads in *tot
__device__ __forceinline__ int scan512(int v, int* sh, int* tot) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) sh[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    int s = lane < 16 ? sh[lane] : 0;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += n;
    }
    if (lane < 16) sh[lane] = s;
  }
  __syncthreads();
  const int pre = warp ? sh[warp - 1] : 0;
  *tot = sh[15];
  __syncthreads();
  return pre + inc - v;
}
__device__ __forceinline__ bool valid_e(int e) { return e >= 0 && e < kExperts; }

__global__ void __launch_bounds__(kChunk) k_hist(const int* __restrict__ ids, int P, int* __restrict__ hist) {
  __shared__ int c[kExperts];
  c[threadIdx.x] = 0;
  __syncthreads();
  const int i = blockIdx.x * kChunk + threadIdx.x;
  if (i < P && valid_e(ids[i])) atomicAdd(&c[ids[i]], 1);  // integer counts: order-free
  __syncthreads();
  hist[blockIdx.x * kExperts + threadIdx.x] = c[threadIdx.x];
}
// thread = expert: hist[ch][e] → first member slot of chunk ch's pairs of e; items (e, first, count ≤ R) in id order
__device__ __forceinline__ void plan_scan(int* hist, int nch, int R, int4* items, int* info) {
  __shared__ int sh[16];
  const int e = threadIdx.x;
  int tot = 0;
  for (int ch = 0; ch < nch; ++ch) {
    const int h = hist[ch * kExperts + e];
    hist[ch * kExperts + e] = tot;
    tot += h;
  }
  int all, nit_all, used;
  const int base = scan512(tot, sh, &all);
  const int nit = (tot + R - 1) / R;
  const int ib = scan512(nit, sh, &nit_all);
  scan512(tot > 0, sh, &used);
  for (int ch = 0; ch < nch; ++ch) hist[ch * kExperts + e] += base;
  for (int j = 0; j < nit; ++j) items[ib + j] = make_int4(e, base + j * R, min(R, tot - j * R), 0);
  if (e == 0) info[0] = nit_all, info[1] = used;
}
__global__ void __launch_bounds__(kExperts) k_scan(int* hist, int nch, int R, int4* items, int* info) {
  plan_scan(hist, nch, R, items, info);
}
// members in pair order within each expert: rank = earlier pairs of the chunk with the same expert
__device__ __forceinline__ void plan_place(const int* ids, int P, int ch, const int* off, int* members) {
  __shared__ int sid[kChunk];
  const int i = ch * kChunk + threadIdx.x;
  const int e = i < P ? ids[i] : -1;
  sid[threadIdx.x] = valid_e(e) ? e : -1;
  __syncthreads();
  if (!valid_e(e)) return;
  int r = 0;
  for (int j = 0; j < (int)threadIdx.x; ++j) r += sid[j] == e;
  members[off[e] + r] = i;
}
__global__ void __launch_bounds__(kChunk) k_place(const int* __restrict__ ids, int P, const int* __restrict__ hist,
                                                  int* __restrict__ members) {
  plan_place(ids, P, blockIdx.x, hist + blockIdx.x * kExperts, members);
}
// P ≤ 512: the three steps in one block
__global__ void __launch_bounds__(kChunk) k_plan1(const int* __restrict__ ids, int P, int R, int* hist, int4* items,
                                                  int* info, int* members) {
  __shared__ int c[kExperts];
  c[threadIdx.x] = 0;
  __syncthreads();
  if ((int)threadIdx.x < P && valid_e(ids[threadIdx.x])) atomicAdd(&c[ids[threadIdx.x]], 1);
  __syncthreads();
  hist[threadIdx.x] = c[threadIdx.x];
  __syncthreads();
  plan_scan(hist, 1, R, items, info);
  __syncthreads();
  plan_place(ids, P, 0, hist, members);
}

// ---- decode kernels (T ≤ 32: 16-row items, A from L2) ----------------------------------------------------------
// xh[mat][p][1536] = fp16(H128(xl[t] · suh_mat[e]) · 2^-3.5), mat 0 gate, 1 up
__global__ void __launch_bounds__(256) k_rot(const bf16* __restrict__ xl, const int* __restrict__ ids, int P,
                                             const half* __restrict__ suh_gu, half* __restrict__ xh) {
  const int p = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = ids[p];
  if (!valid_e(e)) return;
  const bf16* x = xl + size_t(p / kTopK) * kLatent;
  for (int b = warp; b < kLatent / 128; b += 8)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const uint2 h = rot4(x + b * 128, suh_gu + (size_t(e) * 2 + m) * kLatent + b * 128, lane);
      *reinterpret_cast<uint2*>(xh + (size_t(m) * P + p) * kLatent + b * 128 + 4 * lane) = h;
    }
}

struct ExpArgs {
  MoeW W;
  const int4* items;
  const int* info;
  const int* members;
  const bf16* xl;
  const half* xh;   // [2][P][1536]
  half* xd;         // [P][768]
  bf16* o;          // [P][1536]
  const float* wts; // [P]
  int P;
};

constexpr int kG = 4;  // k tiles a lane loads ahead (decode, K 4: Tile<8>::kG)

template <int K2, bool IL = false>
__global__ void __launch_bounds__(256) k_gu_dec(const ExpArgs a) {
  using TL = Tile<K2>;
  using PR = Pair<K2, IL>;
  constexpr int G = TL::kG;  // k tiles a lane loads ahead
  const int4 it = a.items[blockIdx.y];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int e = it.x, nb = blockIdx.x;
  __shared__ int rows[16];
  __shared__ float eg[16][132], eu[16][132];
  if (threadIdx.x < 16) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int r0 = rows[g], r1 = rows[g + 8];
  const half* xg0 = a.xh + size_t(max(r0, 0)) * kLatent + 2 * t;
  const half* xg1 = a.xh + size_t(max(r1, 0)) * kLatent + 2 * t;
  const size_t up = size_t(a.P) * kLatent;
  const uint32_t* wt = a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nb * 8 + warp) * (2 * TL::kW);  // the pair
  float acc[2][2][4] = {};  // [mat][n8 half][4]
  uint32_t wn[G][2], an[G][2][4];
  auto load = [&](int k0, uint32_t (&w)[G][2], uint32_t (&x)[G][2][4]) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
      const int kt = k0 + i, k = kt * 16;
      PR::load(wt + size_t(kt) * (kNtGU * 2 * TL::kW), lane, w[i][0], w[i][1]);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const size_t o = m * up;
        x[i][m][0] = r0 >= 0 ? ld32(xg0 + o + k) : 0u;
        x[i][m][1] = r1 >= 0 ? ld32(xg1 + o + k) : 0u;
        x[i][m][2] = r0 >= 0 ? ld32(xg0 + o + k + 8) : 0u;
        x[i][m][3] = r1 >= 0 ? ld32(xg1 + o + k + 8) : 0u;
      }
    }
  };
  load(0, wn, an);
  for (int k0 = 0; k0 < kKtGU; k0 += G) {
    uint32_t wc[G][2], ac[G][2][4];
#pragma unroll
    for (int i = 0; i < G; ++i) {
      wc[i][0] = wn[i][0], wc[i][1] = wn[i][1];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int q = 0; q < 4; ++q) ac[i][m][q] = an[i][m][q];
    }
    if (k0 + G < kKtGU) load(k0 + G, wn, an);
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][m], lane, b0, b1);
        mma16816(acc[m][0], ac[i][m], b0);
        mma16816(acc[m][1], ac[i][m], b1);
      }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = warp * 16 + h * 8 + 2 * t;
    eg[g][c] = acc[0][h][0], eg[g][c + 1] = acc[0][h][1], eg[g + 8][c] = acc[0][h][2], eg[g + 8][c + 1] = acc[0][h][3];
    eu[g][c] = acc[1][h][0], eu[g][c + 1] = acc[1][h][1], eu[g + 8][c] = acc[1][h][2], eu[g + 8][c + 1] = acc[1][h][3];
  }
  __syncthreads();
  const half* svg = a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * 128;
  const half* sud = a.W.suh_d + size_t(e) * kMoeInterR + nb * 128;
  for (int r = warp; r < 16; r += 8) {
    const int p = rows[r];
    if (p < 0) continue;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) gv[j] = eg[r][4 * lane + j], uv[j] = eu[r][4 * lane + j];
    gu_finish(gv, uv, lane, svg, svg + kMoeInterR, sud, a.xd + size_t(p) * kMoeInterR + nb * 128);
  }
}

template <int K2, bool IL = false>
__global__ void __launch_bounds__(256) k_dn_dec(const ExpArgs a) {
  using TL = Tile<K2>;
  using PR = Pair<K2, IL>;
  constexpr int G = TL::kG;  // k tiles a lane loads ahead
  const int4 it = a.items[blockIdx.y];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int e = it.x, nb = blockIdx.x;
  __shared__ int rows[16];
  __shared__ float ey[16][260];
  if (threadIdx.x < 16) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int r0 = rows[g], r1 = rows[g + 8];
  const half* x0 = a.xd + size_t(max(r0, 0)) * kMoeInterR + 2 * t;
  const half* x1 = a.xd + size_t(max(r1, 0)) * kMoeInterR + 2 * t;
  const uint32_t* wt = a.W.td + size_t(e) * moe_td_words(K2) + size_t(nb * 16 + 2 * warp) * TL::kW;  // the pair
  float acc[2][2][4] = {};  // [tile][n8 half][4]
  uint32_t wn[G][2], an[G][4];
  auto load = [&](int k0, uint32_t (&w)[G][2], uint32_t (&x)[G][4]) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
      const int kt = k0 + i, k = kt * 16;
      PR::load(wt + size_t(kt) * (kNtD * TL::kW), lane, w[i][0], w[i][1]);
      x[i][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
      x[i][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
      x[i][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
      x[i][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
    }
  };
  load(0, wn, an);
  for (int k0 = 0; k0 < kKtD; k0 += G) {
    uint32_t wc[G][2], ac[G][4];
#pragma unroll
    for (int i = 0; i < G; ++i) {
      wc[i][0] = wn[i][0], wc[i][1] = wn[i][1];
#pragma unroll
      for (int q = 0; q < 4; ++q) ac[i][q] = an[i][q];
    }
    if (k0 + G < kKtD) load(k0 + G, wn, an);
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][n], lane, b0, b1);
        mma16816(acc[n][0], ac[i], b0);
        mma16816(acc[n][1], ac[i], b1);
      }
  }
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (2 * warp + n) * 16 + h * 8 + 2 * t;
      ey[g][c] = acc[n][h][0], ey[g][c + 1] = acc[n][h][1], ey[g + 8][c] = acc[n][h][2], ey[g + 8][c + 1] = acc[n][h][3];
    }
  __syncthreads();
  const half* svd = a.W.svh_d + size_t(e) * kLatent + nb * 256;
  for (int r = warp; r < 16; r += 8) {
    const int p = rows[r];
    if (p < 0) continue;
    const float wk = a.wts[p];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = ey[r][b * 128 + 4 * lane + j];
      dn_finish(v, lane, svd + b * 128, wk, a.o + size_t(p) * kLatent + nb * 256 + b * 128);
    }
  }
}

// ---- prefill kernels (T > 32: 64-row items, A staged in shared memory) -----------------------------------------
constexpr int kPfSmemD = 2 * 64 * kAS * 2;   // two A stages [64][136] fp16 = 34816 B

// CTA = (item, 128 columns), warp w = column tile w of gate and of up. A = the rows of xh (k_rot: each (pair, matrix)
// rotated once, not once per column block) staged by cp.async, 64-wide k chunks double-buffered.
constexpr int kAS2 = 72;                         // smem row stride (halves) of a 64-wide chunk: 144 B
constexpr int kPfSmemGU = 2 * 2 * 64 * kAS2 * 2;  // [2 buf][2 mat][64][72] fp16 = 36864 B
template <int K2, bool IL = false>
__global__ void __launch_bounds__(256, 2) k_gu_pf(const ExpArgs a) {
  using TL = Tile<K2>;
  using PR = Pair<K2, IL>;
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = reinterpret_cast<half*>(smem);
  float* eg = reinterpret_cast<float*>(smem);  // epilogue [32][132] gate, then up (33792 B)
  float* eu = eg + 32 * 132;
  __shared__ int rows[64];
  const int4 it = a.items[blockIdx.y];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int e = it.x, nb = blockIdx.x;
  if (threadIdx.x < 64) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int nm = (it.z + 15) >> 4;
  const uint32_t* wt = a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nb * 8 + warp) * (2 * TL::kW);  // the pair
  const size_t up = size_t(a.P) * kLatent;
  auto stage = [&](int c, int buf) {  // 2 mats × 64 rows × 128 B: 4 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int s = q * 256 + threadIdx.x, mat = s >> 9, r = (s >> 3) & 63, seg = s & 7;
      const int p = rows[r];
      cp16(As + ((buf * 2 + mat) * 64 + r) * kAS2 + seg * 8,
           a.xh + mat * up + size_t(max(p, 0)) * kLatent + c * 64 + seg * 8, p >= 0);
    }
    cp_commit();
  };
  constexpr int kC = kLatent / 64;
  float acc[4][2][2][4] = {};  // [m][mat][half][4]
  uint32_t wn[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) PR::load(wt + size_t(i) * (kNtGU * 2 * TL::kW), lane, wn[i][0], wn[i][1]);
  stage(0, 0);
  for (int c = 0; c < kC; ++c) {
    if (c + 1 < kC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    uint32_t wc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) wc[i][0] = wn[i][0], wc[i][1] = wn[i][1];
    if (c + 1 < kC)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const size_t kt = size_t(c + 1) * 4 + i;
        PR::load(wt + kt * (kNtGU * 2 * TL::kW), lane, wn[i][0], wn[i][1]);
      }
    const half* A0 = As + (c & 1) * 2 * 64 * kAS2;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][mat], lane, b0, b1);
        const half* A = A0 + mat * 64 * kAS2;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (m >= nm) break;
          uint32_t af[4];
          ldsm4(af, A + (m * 16 + (lane & 15)) * kAS2 + i * 16 + (lane >> 4) * 8);
          mma16816(acc[m][mat][0], af, b0);
          mma16816(acc[m][mat][1], af, b1);
        }
      }
    __syncthreads();
  }
  const half* svg = a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * 128;
  const half* sud = a.W.suh_d + size_t(e) * kMoeInterR + nb * 128;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = warp * 16 + h * 8 + 2 * t, r = mm * 16 + g;
        const int m = 2 * hf + mm;
        eg[r * 132 + c] = acc[m][0][h][0], eg[r * 132 + c + 1] = acc[m][0][h][1];
        eg[(r + 8) * 132 + c] = acc[m][0][h][2], eg[(r + 8) * 132 + c + 1] = acc[m][0][h][3];
        eu[r * 132 + c] = acc[m][1][h][0], eu[r * 132 + c + 1] = acc[m][1][h][1];
        eu[(r + 8) * 132 + c] = acc[m][1][h][2], eu[(r + 8) * 132 + c + 1] = acc[m][1][h][3];
      }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, p = rows[hf * 32 + r];
      if (p < 0) continue;
      float gv[4], uv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) gv[j] = eg[r * 132 + 4 * lane + j], uv[j] = eu[r * 132 + 4 * lane + j];
      gu_finish(gv, uv, lane, svg, svg + kMoeInterR, sud, a.xd + size_t(p) * kMoeInterR + nb * 128);
    }
  }
}

template <int K2, bool IL = false>
__global__ void __launch_bounds__(256, 2) k_dn_pf(const ExpArgs a) {
  using TL = Tile<K2>;
  using PR = Pair<K2, IL>;
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = reinterpret_cast<half*>(smem);  // [2][64][136]
  float* ey = reinterpret_cast<float*>(smem);  // epilogue [32][260]
  __shared__ int rows[64];
  const int4 it = a.items[blockIdx.y];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int e = it.x, nb = blockIdx.x;
  if (threadIdx.x < 64) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int nm = (it.z + 15) >> 4;
  const uint32_t* wt = a.W.td + size_t(e) * moe_td_words(K2) + size_t(nb * 16 + 2 * warp) * TL::kW;  // the pair
  auto stage = [&](int c, int buf) {  // 64 rows × 256 B: 4 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int s = q * 256 + threadIdx.x, r = s >> 4, seg = s & 15;
      const int p = rows[r];
      cp16(As + (buf * 64 + r) * kAS + seg * 8, a.xd + size_t(max(p, 0)) * kMoeInterR + c * 128 + seg * 8, p >= 0);
    }
    cp_commit();
  };
  float acc[4][2][2][4] = {};  // [m][tile][half][4]
  uint32_t wn[8][2];
#pragma unroll
  for (int i = 0; i < 8; ++i) PR::load(wt + size_t(i) * (kNtD * TL::kW), lane, wn[i][0], wn[i][1]);
  stage(0, 0);
  for (int c = 0; c < kMoeInterR / 128; ++c) {
    if (c + 1 < kMoeInterR / 128) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    uint32_t wc[8][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) wc[i][0] = wn[i][0], wc[i][1] = wn[i][1];
    if (c + 1 < kMoeInterR / 128)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const size_t kt = size_t(c + 1) * 8 + i;
        PR::load(wt + kt * (kNtD * TL::kW), lane, wn[i][0], wn[i][1]);
      }
    const half* A = As + (c & 1) * 64 * kAS;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t b[2][2][2];
      TL::dec(wc[i][0], lane, b[0][0], b[0][1]);
      TL::dec(wc[i][1], lane, b[1][0], b[1][1]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        uint32_t af[4];
        ldsm4(af, A + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          mma16816(acc[m][n][0], af, b[n][0]);
          mma16816(acc[m][n][1], af, b[n][1]);
        }
      }
    }
    __syncthreads();
  }
  const half* svd = a.W.svh_d + size_t(e) * kLatent + nb * 256;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m = 2 * hf + mm;
          ey[r * 260 + c] = acc[m][n][h][0], ey[r * 260 + c + 1] = acc[m][n][h][1];
          ey[(r + 8) * 260 + c] = acc[m][n][h][2], ey[(r + 8) * 260 + c + 1] = acc[m][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, p = rows[hf * 32 + r];
      if (p < 0) continue;
      const float wk = a.wts[p];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = ey[r * 260 + b * 128 + 4 * lane + j];
        dn_finish(v, lane, svd + b * 128, wk, a.o + size_t(p) * kLatent + nb * 256 + b * 128);
      }
    }
  }
}

// ---- combine --------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kLatent / 4) k_comb(const bf16* __restrict__ o, const int* __restrict__ ids,
                                                      bf16* __restrict__ yl) {
  const int t = blockIdx.x, c = 4 * threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < kTopK; ++k) {
    const int p = t * kTopK + k;
    if (!valid_e(ids[p])) continue;
    float v[4];
    ld4(o + size_t(p) * kLatent + c, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = __fadd_rn(acc[j], v[j]);
  }
  *reinterpret_cast<uint2*>(yl + size_t(t) * kLatent + c) = pack_b4(acc);
}

// ---- patches (patches.def) ------------------------------------------------------------------------------------
const patch::Id kP243 = patch::moe_route_topk;
const patch::Id kP270 = patch::moe_pf_gu, kP271 = patch::moe_pf_dncomb, kP272 = patch::moe_route_pf;
const patch::Id kP410 = patch::moe_dec_q;
}  // namespace
}  // namespace hy4

namespace hy4 {
namespace {
#include "kernels/moe/p243_moe_route_topk.cuh"
#include "kernels/moe/p270_moe_pf_gu.cuh"
#include "kernels/moe/p271_moe_pf_dn.cuh"
#include "kernels/moe/p272_moe_route_pf.cuh"
#include "kernels/moe/p410_moe_dec_q.cuh"
#include "kernels/moe/p550_moe_quad_ld.cuh"
}  // namespace

// ---- host -----------------------------------------------------------------------------------------------------
struct MoeScratch {
  int max_rows = 0;
  float* logits = nullptr;  // [T][512]
  int* hist = nullptr;      // [chunks][512]
  int* members = nullptr;   // [P]
  int4* items = nullptr;    // [P]
  int* info = nullptr;      // [2]: items, distinct experts
  half* xh = nullptr;       // [2][P][1536] rotated gate / up inputs
  half* xd = nullptr;       // [P][768]
  bf16* o = nullptr;        // [P][1536]
  unsigned* ticket = nullptr;  // P243: last-CTA ticket (0 between calls)
  int* cnt = nullptr;          // P271: [T][6] combine tickets (0 between calls)
  float* dq_s = nullptr;       // P410: gate/up [2][512][768] + down [512][1536] fp32 sums
  p410::Ctr* dq_c = nullptr;   // P410: counters (0 between calls)
  float* q_s = nullptr;        // P550: P410's sums at ≤ 128 rows
  p550::Ctr* q_c = nullptr;    // P550: counters (0 between calls)
};

MoeScratch* moe_scratch(int max_rows) {
  auto* s = new MoeScratch;
  s->max_rows = max_rows;
  const size_t P = size_t(max_rows) * kTopK;
  CUDA_CHECK(cudaMalloc(&s->logits, size_t(max_rows) * kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->hist, size_t(cdiv(int(P), kChunk)) * kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->members, P * 4));
  CUDA_CHECK(cudaMalloc(&s->items, P * sizeof(int4)));
  CUDA_CHECK(cudaMalloc(&s->info, 16));
  CUDA_CHECK(cudaMalloc(&s->xh, 2 * P * kLatent * 2));
  CUDA_CHECK(cudaMalloc(&s->xd, P * kMoeInterR * 2));
  CUDA_CHECK(cudaMalloc(&s->o, P * kLatent * 2));
  CUDA_CHECK(cudaMalloc(&s->ticket, 4));
  CUDA_CHECK(cudaMemset(s->ticket, 0, 4));
  CUDA_CHECK(cudaMalloc(&s->cnt, size_t(max_rows) * p271::kNB * 4));
  CUDA_CHECK(cudaMemset(s->cnt, 0, size_t(max_rows) * p271::kNB * 4));
  CUDA_CHECK(cudaMalloc(&s->dq_s, size_t(p410::kPMax) * (2 * kMoeInterR + kLatent) * 4));
  CUDA_CHECK(cudaMalloc(&s->dq_c, sizeof(p410::Ctr)));
  CUDA_CHECK(cudaMemset(s->dq_c, 0, sizeof(p410::Ctr)));  // P410's counters are 0 between calls
  CUDA_CHECK(cudaMalloc(&s->q_s, size_t(std::min(max_rows, p550::kTMax)) * kTopK * (2 * kMoeInterR + kLatent) * 4));
  CUDA_CHECK(cudaMalloc(&s->q_c, sizeof(p550::Ctr)));
  CUDA_CHECK(cudaMemset(s->q_c, 0, sizeof(p550::Ctr)));
  static bool attr = false;
  if (!attr) {
    for (auto f : {k_gu_pf<8, false>, k_gu_pf<7, false>, k_gu_pf<6, false>, k_gu_pf<8, true>, k_gu_pf<7, true>,
                   k_gu_pf<6, true>})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmemGU));
    for (auto f : {k_dn_pf<8, false>, k_dn_pf<7, false>, k_dn_pf<6, false>, k_dn_pf<8, true>, k_dn_pf<7, true>,
                   k_dn_pf<6, true>})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmemD));
    for (auto f : {p270::k_gu<8, false>, p270::k_gu<7, false>, p270::k_gu<6, false>, p270::k_gu<8, true>,
                   p270::k_gu<7, true>, p270::k_gu<6, true>})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, p270::kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(p272::kern(), cudaFuncAttributeMaxDynamicSharedMemorySize, p272::kC::SMEM));
    p550::attrs();
    attr = true;
  }
  return s;
}

void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->logits), cudaFree(s->hist), cudaFree(s->members), cudaFree(s->items), cudaFree(s->info);
  cudaFree(s->xh), cudaFree(s->xd), cudaFree(s->o), cudaFree(s->ticket), cudaFree(s->cnt);
  cudaFree(s->dq_s), cudaFree(s->dq_c), cudaFree(s->q_s), cudaFree(s->q_c);
  delete s;
}

const float* moe_logits(const MoeScratch* sc) { return sc->logits; }
const int* moe_used(const MoeScratch* sc) { return sc->info + 1; }
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s) {
  const size_t P = size_t(sc->max_rows) * kTopK;
  CUDA_CHECK(cudaMemsetAsync(sc->xh, 0xff, 2 * P * kLatent * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->xd, 0xff, P * kMoeInterR * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->o, 0xff, P * kLatent * 2, s));
}

void moe_pack_expert(int rank, const int16_t* gate, const int16_t* up, const int16_t* down, uint32_t* tgu,
                     uint32_t* td, int k2) {
  if (!moe_k2_ok(k2)) qlog::fail("moe", "pack: expert bitrate K %d/2 not supported", k2);
  const int tw = moe_tile_words(k2), kTile = 2 * tw;  // uint32 / int16 per stored tile
  for (int kt = 0; kt < kKtGU; ++kt)
    for (int nt = 0; nt < kNtGU; ++nt) {
      const size_t src = (size_t(kt) * (kExpInter / 16) + kNtGU * rank + nt) * kTile;
      uint32_t* d = tgu + (size_t(kt) * kNtGU + nt) * 2 * tw;
      std::memcpy(d, gate + src, size_t(tw) * 4);
      std::memcpy(d + tw, up + src, size_t(tw) * 4);
    }
  for (int kt = 0; kt < kKtD; ++kt)
    std::memcpy(td + size_t(kt) * kNtD * tw, down + (size_t(kKtD * rank + kt) * kNtD) * kTile, size_t(kNtD) * tw * 4);
}

void moe_pair_interleave(uint32_t* buf, size_t pairs, int k2) {
  if (!moe_k2_ok(k2)) qlog::fail("moe", "pair_interleave: bitrate K %d/2 not supported", k2);
  const int w = moe_tile_words(k2);
  uint32_t t[64];
  for (size_t p = 0; p < pairs; ++p) {
    uint32_t* q = buf + p * 2 * w;
    for (int i = 0; i < w; ++i) t[2 * i] = q[i], t[2 * i + 1] = q[w + i];
    std::memcpy(q, t, size_t(8) * w);
  }
}

void moe_quad_pack(uint32_t* buf, size_t rows, int k2) {
  if (!moe_k2_ok(k2) || rows % 2) qlog::fail("moe", "quad_pack: bitrate K %d/2, %zu k tile rows", k2, rows);
  const size_t w = moe_tile_words(k2), row = 48 * 2 * w;  // words a k tile row (48 interleaved pairs)
  std::vector<uint32_t> t(2 * row);
  for (size_t r = 0; r < rows / 2; ++r) {
    uint32_t* q = buf + r * 2 * row;
    for (size_t j = 0; j < 48; ++j)
      for (size_t kl = 0; kl < 2; ++kl)
        for (size_t i = 0; i < w; ++i)
          for (size_t m = 0; m < 2; ++m) t[j * 4 * w + 4 * i + 2 * kl + m] = q[kl * row + j * 2 * w + 2 * i + m];
    std::memcpy(q, t.data(), 2 * row * 4);
  }
}

void moe_tile_dequant(const uint32_t* tiles, int n, int k2, half* out, cudaStream_t s) {
  if (!moe_k2_ok(k2)) qlog::fail("moe", "tile_dequant: bitrate K %d/2 not supported", k2);
  (k2 == 6 ? k_tile_dq<6> : k2 == 7 ? k_tile_dq<7> : k_tile_dq<8>)<<<cdiv(n, 8), 256, 0, s>>>(tiles, n, out);
  CUDA_CHECK(cudaGetLastError());
}

void moe_route(const MoeW& W, MoeScratch* sc, const bf16* x, int T, int* ids, float* w, cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "route: %d rows > scratch %d", T, sc->max_rows);
  if (T <= kDecMax && patch::on(kP243)) {
    p243::route(x, W.router, T, sc->logits, W.bias, ids, w, sc->ticket, s);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (T > kDecMax && patch::on(kP272))
    p272::kern()<<<dim3(kExperts / p272::kTE, cdiv(T, p272::kC::TT)), p272::kNW * 32, p272::kC::SMEM, s>>>(x, W.router, T, sc->logits);
  else if (T > kDecMax) k_logits_pf<<<dim3(kExperts / 32, cdiv(T, 16)), 256, 0, s>>>(x, W.router, T, sc->logits);
  else if (T == 1) k_logits_dec<1><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, W.router, T, sc->logits);
  else if (T == 2) k_logits_dec<2><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, W.router, T, sc->logits);
  else if (T <= 4) k_logits_dec<4><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, W.router, T, sc->logits);
  else k_logits_dec<8><<<dim3(kExperts / 4, cdiv(T, 8)), 128, 0, s>>>(x, W.router, T, sc->logits);
  k_topk<<<cdiv(T, 8), 256, 0, s>>>(sc->logits, W.bias, T, ids, w);
  CUDA_CHECK(cudaGetLastError());
}

void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                 cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "experts: %d rows > scratch %d", T, sc->max_rows);
  const int P = T * kTopK, nch = cdiv(P, kChunk);
  const bool dec = T <= kDecMax;
  const int R = dec ? kRowsDec : kRowsPf;
  const int items = std::min(P, P / R + std::min(P, kExperts));  // ≥ Σ_e ⌈count_e / R⌉
  if (W.quad && T <= p550::kTMax) {  // P550: P410's queue on quads at every T ≤ 128 (T = 1 too)
    if (!moe_k2_ok(W.k2)) qlog::fail("moe", "experts: bitrate K %d/2 not supported", W.k2);
    const p550::Args A{ExpArgs{W, sc->items, sc->info, sc->members, xl, sc->xh, sc->xd, sc->o, w, P}, ids, sc->hist,
                       sc->items, sc->info, sc->members, sc->xh, sc->q_s, sc->q_s + size_t(2) * P * kMoeInterR,
                       sc->q_c, yl, T};
    (W.k2 == 6 ? p550::run_dec<6> : W.k2 == 7 ? p550::run_dec<7> : p550::run_dec<8>)(A, s);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (dec && T >= p410::kTMin && patch::on(kP410)) {  // plan, then one persistent queue kernel (rotation … combine)
    if (!moe_k2_ok(W.k2)) qlog::fail("moe", "experts: bitrate K %d/2 not supported", W.k2);
    const p410::Args A{ExpArgs{W, sc->items, sc->info, sc->members, xl, sc->xh, sc->xd, sc->o, w, P}, ids, sc->hist,
                       sc->items, sc->info, sc->members, sc->xh, sc->dq_s, sc->dq_s + size_t(2) * P * kMoeInterR,
                       sc->dq_c, yl, T};
    (W.il ? (W.k2 == 6 ? p410::run<6, true> : W.k2 == 7 ? p410::run<7, true> : p410::run<8, true>)
          : (W.k2 == 6 ? p410::run<6, false> : W.k2 == 7 ? p410::run<7, false> : p410::run<8, false>))(A, s);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (nch == 1) {
    k_plan1<<<1, kChunk, 0, s>>>(ids, P, R, sc->hist, sc->items, sc->info, sc->members);
  } else {
    k_hist<<<nch, kChunk, 0, s>>>(ids, P, sc->hist);
    k_scan<<<1, kExperts, 0, s>>>(sc->hist, nch, R, sc->items, sc->info);
    k_place<<<nch, kChunk, 0, s>>>(ids, P, sc->hist, sc->members);
  }
  ExpArgs a{W, sc->items, sc->info, sc->members, xl, sc->xh, sc->xd, sc->o, w, P};
  if (!moe_k2_ok(W.k2)) qlog::fail("moe", "experts: bitrate K %d/2 not supported", W.k2);
  // K 3.5 / K 3 experts: the same kernels on Tile<7> / Tile<6>; W.il (P480): on interleaved pairs
  const int k2 = W.k2;
#define MOE_TILE_K(k)                                                       \
  (W.il ? (k2 == 6 ? k<6, true> : k2 == 7 ? k<7, true> : k<8, true>)        \
        : (k2 == 6 ? k<6, false> : k2 == 7 ? k<7, false> : k<8, false>))
  if (W.quad) {  // P550 (T > 128): P270's gate/up and k_dn_pf on quads, then k_comb (P270 / P271 switches not read)
    (k2 == 6 ? p550::run_pf<6> : k2 == 7 ? p550::run_pf<7> : p550::run_pf<8>)(a, items, s);
    k_comb<<<T, kLatent / 4, 0, s>>>(sc->o, ids, yl);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const bool on270 = !dec && patch::on(kP270);
  if (!on270) k_rot<<<P, 256, 0, s>>>(xl, ids, P, W.suh_gu, sc->xh);
  if (dec) {
    MOE_TILE_K(k_gu_dec)<<<dim3(kMoeInterR / 128, items), 256, 0, s>>>(a);
    MOE_TILE_K(k_dn_dec)<<<dim3(kLatent / 256, items), 256, 0, s>>>(a);
  } else {
    if (on270) MOE_TILE_K(p270::k_gu)<<<dim3(kMoeInterR / p270::kN, items), p270::kThreads, p270::kSmem, s>>>(a);
    else MOE_TILE_K(k_gu_pf)<<<dim3(kMoeInterR / 128, items), 256, kPfSmemGU, s>>>(a);
    if (!dec && patch::on(kP271)) {
      MOE_TILE_K(p271::k_dn)<<<dim3(p271::kNB, items), p271::kThreads, p271::kSmem, s>>>(p271::Args{a, ids, sc->cnt, yl});
      p271::k_zero<<<cdiv(T, 8), 256, 0, s>>>(ids, T, yl);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    MOE_TILE_K(k_dn_pf)<<<dim3(kLatent / 256, items), 256, kPfSmemD, s>>>(a);
  }
  k_comb<<<T, kLatent / 4, 0, s>>>(sc->o, ids, yl);
  CUDA_CHECK(cudaGetLastError());
#undef MOE_TILE_K
}

}  // namespace hy4
