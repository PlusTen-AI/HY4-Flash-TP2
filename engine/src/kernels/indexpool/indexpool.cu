// indexpool.cu — Hy4 flash IndexPool kernels (contract: indexpool.h).
// Where vLLM's Triton code runs with enable_fp_fusion=False, products and sums are separate roundings here too
// (__fmul_rn / __fadd_rn); its `/` is div.full.f32 and its libdevice exp runs with FTZ, both reproduced below.
#include "kernels/indexpool/indexpool.h"

#include <algorithm>
#include <climits>

#include "core/log.h"
#include "kernels/misc/p380_pdl.cuh"  // P380 dec_pdl
#include "model/patches.h"

namespace hy4 {
namespace {

constexpr int kK = kHidden;              // 3072
constexpr int kN = kIdxProjN;            // 144
constexpr int kSeg = 96, kNSeg = 32;     // K = 32 segments × 96
constexpr float kHad = 0.08838834764831845f;
constexpr float kWScale = 0.02209708691207961f;  // 16^-½ · 128^-½ (vLLM's double constant, as fp32)
constexpr int kSC = 128;                 // score chunk: local groups per block (2 pages)
constexpr int kTR = 32;                  // score tile: rows per block (one sequence)
constexpr int kKS = 144;                 // smem key row stride (conflict-free 16 B fragment loads)
constexpr int kC0 = 8192;                // level-0 selection chunk (local groups per block)
constexpr int kFan = 8;                  // lists merged per block
constexpr int kTop = kIdxGroups;         // 511
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
// Triton's fp32 `/`
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// libdevice expf as Triton links it (FTZ): subnormal results flush to +0
__device__ __forceinline__ float exp_ftz(float x) {
  const float r = expf(x);
  return r < 1.17549435e-38f ? 0.f : r;
}
__device__ __forceinline__ uint32_t okey(float f) {
  if (f == 0.f) f = 0.f;  // −0 ranks with +0
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ uint64_t key64(uint32_t k, int g) { return (uint64_t(k) << 32) | uint32_t(~uint32_t(g)); }

__device__ __forceinline__ int find_seq(const IdxSeq* s, int B, int r) {
  for (int i = 0; i < B; i++)
    if (r >= s[i].row0 && r < s[i].row0 + s[i].n) return i;
  return -1;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }

// D += A · B, m16n8k32 e4m3 × e4m3 → fp32
__device__ __forceinline__ void mma_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- RFQ on one warp: lane l holds v[l], v[32+l], the pair (v[64+2l], v[65+2l]) and its angle ----------------------
// natural-order FWHT over 32 lanes, strides 1 … 16 (vLLM _fwht32: lower = a + b, upper = a − b)
__device__ __forceinline__ float fwht32(float v, int l) {
#pragma unroll
  for (int st = 1; st < 32; st <<= 1) {
    const float o = __shfl_xor_sync(kFull, v, st);
    v = (l & st) ? __fsub_rn(o, v) : __fadd_rn(v, o);
  }
  return v;
}
// writes out[0 … 127] (e4m3), returns the scale
__device__ __forceinline__ float rfq(float a0, float a1, float ev, float od, float freq, uint8_t* out, int l) {
  const float c = cosf(freq), s = sinf(freq);
  float r0 = bfr(__fadd_rn(__fmul_rn(ev, c), __fmul_rn(-od, s)));
  float r1 = bfr(__fadd_rn(__fmul_rn(od, c), __fmul_rn(ev, s)));
  a0 = fwht32(a0, l), a1 = fwht32(a1, l), r0 = fwht32(r0, l), r1 = fwht32(r1, l);
  const float c0 = __fadd_rn(a0, a1), c1 = __fsub_rn(a0, a1), d0 = __fadd_rn(r0, r1), d1 = __fsub_rn(r0, r1);
  const float y0 = __fmul_rn(__fadd_rn(c0, d0), kHad), y1 = __fmul_rn(__fadd_rn(c1, d1), kHad);
  const float y2 = __fmul_rn(__fsub_rn(c0, d0), kHad), y3 = __fmul_rn(__fsub_rn(c1, d1), kHad);
  float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, o));
  const float ratio = __fdiv_rn(fmaxf(am, 1e-4f), 448.f);
  const float scale = exp2f(ceilf(log2f(ratio)));
  const float inv = div_full(1.f, scale);
  const float y[4] = {y0, y1, y2, y3};
#pragma unroll
  for (int b = 0; b < 4; b++) {
    const float q = fminf(fmaxf(__fmul_rn(y[b], inv), -448.f), 448.f);
    out[32 * b + l] = uint8_t(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
  }
  return scale;
}

// ---- weights -----------------------------------------------------------------------------------------------------
__global__ void k_rope_inv(float* inv, float theta) {
  const int j = threadIdx.x;
  if (j < 32) inv[j] = powf(theta, __fdiv_rn(-float(2 * j), 64.f));
}
__global__ void k_pack(const half* tk, const half* hwp, const float* wv, const float* wg, half* proj, half* proj_nk,
                       float* pool) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kK * kN) {
    const int k = i / kN, n = i % kN;
    proj[i] = n < kIdxDim ? tk[(size_t)n * kK + k] : hwp[(size_t)(n - kIdxDim) * kK + k];
    proj_nk[i] = i < kIdxDim * kK ? tk[i] : hwp[i - kIdxDim * kK];
  }
  if (i < 128 * 32 * 8) {
    const int k = i >> 8, l = (i >> 3) & 31, j = i & 7, b = j & 3;
    const int ch = b == 0 ? l : b == 1 ? 32 + l : b == 2 ? 64 + 2 * l : 65 + 2 * l;
    pool[i] = (j < 4 ? wv : wg)[ch * 128 + k];
  }
}

// ---- projection --------------------------------------------------------------------------------------------------
// decode (M ≤ 16): block = 16 outputs × 32 segments (thread = (segment, output)), the thread's 96 weights loaded
// up front from the n-major copy; the 32 segment sums in order
template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(512) k_proj_dec(const bf16* __restrict__ x, int M, const half* __restrict__ wnk,
                                                  float* __restrict__ y) {
  if constexpr (PDL) p380::enter();
  __shared__ float part[kNSeg][16][16];
  const int s = threadIdx.x >> 4, nl = threadIdx.x & 15, n = blockIdx.x * 16 + nl;
  uint4 wr[12];
  const uint4* wp = reinterpret_cast<const uint4*>(wnk + (size_t)n * kK + s * kSeg);
#pragma unroll
  for (int q = 0; q < 12; q++) wr[q] = __ldg(wp + q);
  for (int r = 0; r < M; r++) {
    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)r * kK + s * kSeg);
    uint4 xr[12];
#pragma unroll
    for (int q = 0; q < 12; q++) xr[q] = xp[q];
    float p = 0.f;
#pragma unroll
    for (int q = 0; q < 12; q++) {
      const bf16* xe = reinterpret_cast<const bf16*>(&xr[q]);
      const half* we = reinterpret_cast<const half*>(&wr[q]);
#pragma unroll
      for (int j = 0; j < 8; j++) p = fmaf(bf(xe[j]), __half2float(we[j]), p);
    }
    part[s][r][nl] = p;
  }
  __syncthreads();
  if (threadIdx.x < M * 16) {
    const int r = threadIdx.x >> 4;
    float t = 0.f;
    for (int j = 0; j < kNSeg; j++) t = __fadd_rn(t, part[j][r][nl]);
    y[(size_t)r * kN + n] = t;
  }
}

// prefill (M > 16): block = 32 rows × 144 outputs, thread = 4 rows × 9 outputs, one segment of k per smem round
constexpr int kPR = 32;
__global__ void __launch_bounds__(128) k_proj_pf(const bf16* __restrict__ x, int M, const half* __restrict__ wt,
                                                 float* __restrict__ y) {
  __shared__ __align__(16) float xs[kSeg][kPR];
  __shared__ __align__(16) half wsm[kSeg * kN];
  const int tid = threadIdx.x, tr = tid >> 4, tn = tid & 15, r0 = blockIdx.x * kPR;
  float tot[4][9], p[4][9];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 9; j++) tot[i][j] = 0.f;
  for (int s = 0; s < kNSeg; s++) {
    for (int i = tid; i < kPR * 12; i += 128) {
      const int r = i / 12, q = i % 12;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r0 + r < M) v = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * kK + s * kSeg + q * 8);
      const bf16* e = reinterpret_cast<const bf16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; j++) xs[q * 8 + j][r] = bf(e[j]);
    }
    const uint4* src = reinterpret_cast<const uint4*>(wt + (size_t)s * kSeg * kN);
    for (int i = tid; i < kSeg * kN / 8; i += 128) reinterpret_cast<uint4*>(wsm)[i] = src[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 9; j++) p[i][j] = 0.f;
#pragma unroll 4
    for (int k = 0; k < kSeg; k++) {
      const float4 xv = *reinterpret_cast<const float4*>(&xs[k][4 * tr]);
      float wv[9];
#pragma unroll
      for (int j = 0; j < 9; j++) wv[j] = __half2float(wsm[k * kN + 9 * tn + j]);
#pragma unroll
      for (int j = 0; j < 9; j++) {
        p[0][j] = fmaf(xv.x, wv[j], p[0][j]);
        p[1][j] = fmaf(xv.y, wv[j], p[1][j]);
        p[2][j] = fmaf(xv.z, wv[j], p[2][j]);
        p[3][j] = fmaf(xv.w, wv[j], p[3][j]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 9; j++) tot[i][j] = __fadd_rn(tot[i][j], p[i][j]);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = r0 + 4 * tr + i;
    if (r < M)
#pragma unroll
      for (int j = 0; j < 9; j++) y[(size_t)r * kN + 9 * tn + j] = tot[i][j];
  }
}

// warp per row: k̃ = bf16(RMSNorm(bf16(y[0:128]))) — Σ of squares: lane l sums 4l … 4l+3 in order, then xor 16 … 1;
// (v · rsqrt(mean + eps)) · w, one rounding. hw = bf16(y[128:144]).
template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(128) k_proj_epi(const float* __restrict__ y, int M, const bf16* __restrict__ tkn,
                                                  bf16* __restrict__ kt, bf16* __restrict__ hw) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (r >= M) return;
  const float* yr = y + (size_t)r * kN;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = bfr(yr[4 * l + i]);
  float ss = __fmul_rn(v[0], v[0]);
#pragma unroll
  for (int i = 1; i < 4; i++) ss = __fadd_rn(ss, __fmul_rn(v[i], v[i]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(kFull, ss, o));
  const float rs = rsqrtf(__fadd_rn(__fmul_rn(ss, 0.0078125f), kEps));
#pragma unroll
  for (int i = 0; i < 4; i++)
    kt[(size_t)r * kIdxDim + 4 * l + i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v[i], rs), bf(tkn[4 * l + i])));
  if (l < kIdxHeads) hw[(size_t)r * kIdxHeads + l] = __float2bfloat16_rn(yr[kIdxDim + l]);
}

// ---- pooling -----------------------------------------------------------------------------------------------------
// One warp per group slot (vLLM _gather_groups + _pool_quantize_write_kernel). Lane l owns channels l, 32 + l,
// 64 + 2l, 65 + 2l — vLLM's lanes [0:32), [32:64), rotary evens, rotary odds — so the RMSNorm sums run in its order:
// per lane-block, quads of consecutive lanes in order, then xor over quads 4, 2, 1; the four block sums in order.
__device__ __forceinline__ float block_sum(float x, int l) {
  const int q = l & ~3;
  float t = __shfl_sync(kFull, x, q);
  t = __fadd_rn(t, __shfl_sync(kFull, x, q + 1));
  t = __fadd_rn(t, __shfl_sync(kFull, x, q + 2));
  t = __fadd_rn(t, __shfl_sync(kFull, x, q + 3));
  t = __fadd_rn(t, __shfl_xor_sync(kFull, t, 16));
  t = __fadd_rn(t, __shfl_xor_sync(kFull, t, 8));
  return __fadd_rn(t, __shfl_xor_sync(kFull, t, 4));
}

template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(128) k_pool(const bf16* __restrict__ kt, const IdxSeq* __restrict__ seqs, int B,
                                              int nslot, IdxW w, IdxCache c) {
  if constexpr (PDL) p380::enter();
  __shared__ float raw[4][4][kIdxDim];
  __shared__ __align__(16) float wsh[32 * 32 * 8];  // 32 k of the packed weights
  const int wid = threadIdx.x >> 5, l = threadIdx.x & 31, slot = blockIdx.x * 4 + wid;
  int si = -1, g = 0, cum = 0;
  for (int i = 0; i < B && slot < nslot; i++) {
    const IdxSeq q = seqs[i];
    const int cnt = (q.pos0 + q.n) / 4 - q.pos0 / 4;
    if (slot < cum + cnt) {
      si = i, g = q.pos0 / 4 + slot - cum;
      break;
    }
    cum += cnt;
  }
  const bool act = si >= 0 && idx_owner(g, c.nrank) == c.rank;  // warp-uniform; idle warps still load W
  const IdxSeq q = seqs[act ? si : 0];
#pragma unroll
  for (int rr = 0; rr < 4 && act; rr++) {
    const int m = 4 * g + rr;
    const bf16* src = m < q.pos0 ? c.tail + ((size_t)q.slot * kIdxRing + m % kIdxRing) * kIdxDim
                                 : kt + (size_t)(q.row0 + m - q.pos0) * kIdxDim;
#pragma unroll
    for (int j = l; j < kIdxDim; j += 32) raw[wid][rr][j] = bf(src[j]);
  }
  // [V | G] of the lane's 4 channels × 4 members: FMA chains over k ascending
  float acc[4][8];
#pragma unroll
  for (int rr = 0; rr < 4; rr++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[rr][j] = 0.f;
  for (int kc = 0; kc < kIdxDim; kc += 32) {
    for (int i = threadIdx.x; i < 32 * 32 * 2; i += 128) cp_async16(wsh + 4 * i, w.pool + kc * 256 + 4 * i);
    cp_async_wait_all();
    __syncthreads();
    if (act) {
      const float4* wp = reinterpret_cast<const float4*>(wsh) + 2 * l;
#pragma unroll 4
      for (int k = 0; k < 32; k++) {
        const float4 w0 = wp[64 * k], w1 = wp[64 * k + 1];
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {
          const float xr = raw[wid][rr][kc + k];
#pragma unroll
          for (int j = 0; j < 8; j++) acc[rr][j] = fmaf(xr, wv[j], acc[rr][j]);
        }
      }
    }
    __syncthreads();
  }
  if (!act) return;
  const int ch[4] = {l, 32 + l, 64 + 2 * l, 65 + 2 * l};
  float pooled[4], sq = 0.f;
#pragma unroll
  for (int b = 0; b < 4; b++) {
    float a[4], peak = -INFINITY;
#pragma unroll
    for (int rr = 0; rr < 4; rr++) a[rr] = __fadd_rn(acc[rr][4 + b], w.ape[rr * kIdxDim + ch[b]]);
#pragma unroll
    for (int rr = 0; rr < 4; rr++) peak = fmaxf(peak, a[rr]);
    float tot = 0.f;
#pragma unroll
    for (int rr = 0; rr < 4; rr++) tot = __fadd_rn(tot, exp_ftz(__fsub_rn(a[rr], peak)));
    float pl = 0.f;
#pragma unroll
    for (int rr = 0; rr < 4; rr++) pl = __fadd_rn(pl, __fmul_rn(acc[rr][b], div_full(exp_ftz(__fsub_rn(a[rr], peak)), tot)));
    pooled[b] = pl;
    const float s = block_sum(__fmul_rn(pl, pl), l);
    sq = b == 0 ? s : __fadd_rn(sq, s);
  }
  const float rstd = rsqrtf(__fadd_rn(div_full(sq, 128.f), kEps));
  float a[4];
#pragma unroll
  for (int b = 0; b < 4; b++) a[b] = bfr(__fmul_rn(__fmul_rn(pooled[b], rstd), w.key_norm[ch[b]]));
  const int lg = idx_local(g, c.nrank);
  uint8_t* page = c.pool + ((size_t)q.slot * c.slot_pages + (lg >> 6)) * kIdxPage;
  const float scale = rfq(a[0], a[1], a[2], a[3], __fmul_rn(float(4 * g), w.inv[l]), page + (lg & 63) * 128, l);
  if (l == 0) reinterpret_cast<float*>(page + 64 * 128)[lg & 63] = scale;
}

// the step's last ≤ 16 raw keys → ring[slot][pos % 16] (after k_pool read the committed members)
template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(256) k_tail(const bf16* __restrict__ kt, const IdxSeq* __restrict__ seqs,
                                              IdxCache c) {
  if constexpr (PDL) p380::enter();
  const IdxSeq q = seqs[blockIdx.x];
  const int lo = max(q.pos0, q.pos0 + q.n - kIdxRing), cnt = q.pos0 + q.n - lo;
  for (int i = threadIdx.x; i < cnt * 16; i += blockDim.x) {
    const int pos = lo + i / 16, j = i % 16;
    reinterpret_cast<uint4*>(c.tail + ((size_t)q.slot * kIdxRing + pos % kIdxRing) * kIdxDim)[j] =
        reinterpret_cast<const uint4*>(kt + (size_t)(q.row0 + pos - q.pos0) * kIdxDim)[j];
  }
}

// ---- query -------------------------------------------------------------------------------------------------------
// grid (M, 4), 4 warps = 4 heads
template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(128) k_query(const bf16* __restrict__ qi, const bf16* __restrict__ hw,
                                               const IdxSeq* __restrict__ seqs, int B, const float* __restrict__ inv,
                                               uint8_t* __restrict__ q8, float* __restrict__ wq) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, h = blockIdx.y * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  const int si = find_seq(seqs, B, r);
  if (si < 0) return;
  const int p = seqs[si].pos0 + r - seqs[si].row0;
  const bf16* v = qi + ((size_t)r * kIdxHeads + h) * kIdxDim;
  const float scale = rfq(bf(v[l]), bf(v[32 + l]), bf(v[64 + 2 * l]), bf(v[65 + 2 * l]), __fmul_rn(float(p), inv[l]),
                          q8 + ((size_t)r * kIdxHeads + h) * kIdxDim, l);
  if (l == 0) wq[r * kIdxHeads + h] = __fmul_rn(__fmul_rn(bf(hw[r * kIdxHeads + h]), kWScale), scale);
}

// ---- scores ------------------------------------------------------------------------------------------------------
// grid (local chunks of 128 groups, row tiles): a tile = ≤ 32 consecutive rows of one sequence (tiles never cross
// sequences). The chunk's keys go to smem; warps split rows × groups (≤ 4 rows: every warp has all rows, n-tiles
// w, w + 8; else warp w has rows 4w … 4w+3, every n-tile).
// One score: d_h = q8_h · k8 over 4 m16n8k32 MMAs (k fed as 32t + 8kk + i, the same map for A and B); per lane the
// pair (h, h + 8): w_h·relu(d_h) + w_{h+8}·relu(d_{h+8}), then xor 4, 8, 16 (head bits 0, 1, 2); × s_g.
// R8 (P562 idx_mdec): a tile of 5 … 8 rows (a verify block) as two 4-row halves × 4 warps each (n-tiles w & 3 + 4i),
// not 2 busy warps of 8 — the same per-(row, group) code: same bits.
template <bool PDL = false, bool R8 = false>  // (P380)
__global__ void __launch_bounds__(256) k_score(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                               const IdxSeq* __restrict__ seqs, int B, int r0, int nrows, IdxCache c,
                                               float* __restrict__ L, int ldl) {
  if constexpr (PDL) p380::enter();
  int t = blockIdx.y, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kTR - 1) / kTR : 0;
    if (t < nt) {
      si = i, tr0 = a + kTR * t, tn = min(kTR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;
  const IdxSeq q = seqs[si];
  const int ulmax = idx_local_groups((q.pos0 + tr0 + tn - 1 - q.row0) / 4, c.rank, c.nrank);
  const int lg0 = blockIdx.x * kSC;
  if (lg0 >= ulmax) return;
  __shared__ __align__(16) uint8_t sk[kSC * kKS];
  __shared__ float ss[kSC];
  const int tid = threadIdx.x;
  const uint8_t* base = c.pool + (size_t)q.slot * c.slot_pages * kIdxPage;
  for (int i = tid; i < kSC * 8; i += 256) {
    const int gl = i >> 3, j = i & 7, lg = lg0 + gl;
    if (lg < ulmax) cp_async16(sk + gl * kKS + 16 * j, base + (size_t)(lg >> 6) * kIdxPage + (lg & 63) * 128 + 16 * j);
    else *reinterpret_cast<uint4*>(sk + gl * kKS + 16 * j) = make_uint4(0, 0, 0, 0);
  }
  if (tid < kSC) {
    const int lg = lg0 + tid;
    ss[tid] = lg < ulmax ? reinterpret_cast<const float*>(base + (size_t)(lg >> 6) * kIdxPage + 64 * 128)[lg & 63] : 0.f;
  }
  cp_async_wait_all();
  __syncthreads();
  const int w = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  int ra, rn, ntb, nts;
  if (tn <= 4) ra = 0, rn = tn, ntb = w, nts = 8;
  else if (R8 && tn <= 8) ra = 4 * (w >> 2), rn = min(4, tn - ra), ntb = w & 3, nts = 4;
  else ra = 4 * w, rn = min(4, tn - 4 * w), ntb = 0, nts = 1;
  if (rn <= 0) return;
  uint32_t A[4][16];
  float wa[4][2];
  int ul[4];
#pragma unroll
  for (int rr = 0; rr < 4; rr++) {
    if (rr < rn) {
      const int r = tr0 + ra + rr;
      const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g8) * kIdxDim + 32 * t4);
      const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g8 + 8) * kIdxDim + 32 * t4);
      const uint4 v0 = qa[0], v1 = qa[1], v2 = qb[0], v3 = qb[1];
      A[rr][0] = v0.x, A[rr][1] = v0.y, A[rr][2] = v0.z, A[rr][3] = v0.w;
      A[rr][4] = v1.x, A[rr][5] = v1.y, A[rr][6] = v1.z, A[rr][7] = v1.w;
      A[rr][8] = v2.x, A[rr][9] = v2.y, A[rr][10] = v2.z, A[rr][11] = v2.w;
      A[rr][12] = v3.x, A[rr][13] = v3.y, A[rr][14] = v3.z, A[rr][15] = v3.w;
      wa[rr][0] = wq[r * kIdxHeads + g8], wa[rr][1] = wq[r * kIdxHeads + g8 + 8];
      ul[rr] = idx_local_groups((q.pos0 + r - q.row0) / 4, c.rank, c.nrank);
    }
  }
  for (int nt = ntb; nt < kSC / 8; nt += nts) {
    if (lg0 + nt * 8 >= ulmax) break;
    const uint4 k0 = *reinterpret_cast<const uint4*>(sk + (nt * 8 + g8) * kKS + 32 * t4);
    const uint4 k1 = *reinterpret_cast<const uint4*>(sk + (nt * 8 + g8) * kKS + 32 * t4 + 16);
    const uint32_t bw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
    const int la = lg0 + nt * 8 + 2 * t4;
    const float sc0 = ss[nt * 8 + 2 * t4], sc1 = ss[nt * 8 + 2 * t4 + 1];
#pragma unroll
    for (int rr = 0; rr < 4; rr++) {
      if (rr < rn) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; kk++)
          mma_e4m3(d, A[rr][2 * kk], A[rr][8 + 2 * kk], A[rr][2 * kk + 1], A[rr][8 + 2 * kk + 1], bw[2 * kk],
                   bw[2 * kk + 1]);
        float s0 = __fadd_rn(__fmul_rn(wa[rr][0], fmaxf(d[0], 0.f)), __fmul_rn(wa[rr][1], fmaxf(d[2], 0.f)));
        float s1 = __fadd_rn(__fmul_rn(wa[rr][0], fmaxf(d[1], 0.f)), __fmul_rn(wa[rr][1], fmaxf(d[3], 0.f)));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 = __fadd_rn(s0, __shfl_xor_sync(kFull, s0, o));
          s1 = __fadd_rn(s1, __shfl_xor_sync(kFull, s1, o));
        }
        if (g8 == 0) {
          float* Lr = L + (size_t)(tr0 + ra + rr - r0) * ldl;
          if (la < ul[rr]) Lr[la] = __fmul_rn(s0, sc0);
          if (la + 1 < ul[rr]) Lr[la + 1] = __fmul_rn(s1, sc1);
        }
      }
    }
  }
}

// ---- selection ---------------------------------------------------------------------------------------------------
// Exact top-K by the unique key (okey(score) << 32 | ~g): radix select, 8-bit digits from the top, stopping once the
// threshold bin is taken whole. Returns T: selected ⇔ key64 ≥ T. Block of 512 threads.
struct RadixSh {
  int hist[256];
  int wsum[8];
  int bsel, need, hb;
};
template <class GF>
__device__ uint64_t radix_kth(const uint32_t* sk, int n, GF gof, int K, RadixSh& sh) {
  uint64_t pre = 0, msk = 0;
  int need = K;
  const int tid = threadIdx.x, lane = tid & 31;
  for (int shift = 56; shift >= 0; shift -= 8) {
    if (tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    for (int b0 = 0; b0 < n; b0 += blockDim.x) {
      const int i = b0 + tid;
      int bin = -1;
      if (i < n) {
        const int g = gof(i);
        if (g >= 0) {
          const uint64_t k = key64(sk[i], g);
          if ((k & msk) == pre) bin = int((k >> shift) & 255);
        }
      }
      const unsigned m = __match_any_sync(kFull, bin);
      if (bin >= 0 && lane == __ffs(m) - 1) atomicAdd(&sh.hist[bin], __popc(m));
    }
    __syncthreads();
    int v = 0, h = 0;
    if (tid < 256) {
      h = sh.hist[255 - tid], v = h;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(kFull, v, o);
        if (lane >= o) v += u;
      }
      if (lane == 31) sh.wsum[tid >> 5] = v;
    }
    __syncthreads();
    if (tid < 256) {
      int base = 0;
      for (int j = 0; j < (tid >> 5); j++) base += sh.wsum[j];
      const int incl = base + v, excl = incl - h;
      if (incl >= need && excl < need) sh.bsel = 255 - tid, sh.need = need - excl, sh.hb = h;
    }
    __syncthreads();
    const int b = sh.bsel;
    need = sh.need;
    pre |= uint64_t(b) << shift, msk |= uint64_t(255) << shift;
    const bool done = sh.hb == need;
    __syncthreads();
    if (done) break;
  }
  return pre;
}

// exclusive block scan of one int per thread (512 threads); *total = the sum
__device__ int block_excl(int v, int* wsum, int* total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(kFull, x, o);
    if (lane >= o) x += u;
  }
  if (lane == 31) wsum[w] = x;
  __syncthreads();
  int base = 0, all = 0;
  for (int j = 0; j < 16; j++) {
    if (j < w) base += wsum[j];
    all += wsum[j];
  }
  *total = all;
  __syncthreads();
  return base + x - v;
}

__device__ __forceinline__ void list_tail(IdxCand* o, int cnt) {
  for (int i = cnt + threadIdx.x; i < kIdxList; i += blockDim.x) o[i] = {i == kIdxList - 1 ? uint32_t(cnt) : 0u, INT_MAX};
}

// level 0: grid (chunks of 8192 local groups, rows) → lists [row][chunk][512], g ascending
template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(512) k_sel0(const float* __restrict__ L, int ldl, const IdxSeq* __restrict__ seqs,
                                              int B, int r0, IdxCache c, IdxCand* __restrict__ out, int nch) {
  if constexpr (PDL) p380::enter();
  __shared__ uint32_t sk[kC0];
  __shared__ RadixSh sh;
  __shared__ int wsum[16];
  const int r = r0 + blockIdx.y, ch = blockIdx.x, tid = threadIdx.x;
  IdxCand* o = out + ((size_t)blockIdx.y * nch + ch) * kIdxList;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : idx_local_groups((seqs[si].pos0 + r - seqs[si].row0) / 4, c.rank, c.nrank);
  const int lo = ch * kC0, n = max(0, min(kC0, ul - lo)), K = min(kTop, n);
  const float* Lr = L + (size_t)blockIdx.y * ldl + lo;
  for (int i = tid; i < n; i += 512) sk[i] = okey(Lr[i]);
  __syncthreads();
  const int rank = c.rank, nrank = c.nrank;
  auto gof = [=](int i) { return idx_global(lo + i, rank, nrank); };
  const uint64_t T = n > K ? radix_kth(sk, n, gof, K, sh) : 0;
  constexpr int kPer = kC0 / 512;
  int cnt = 0;
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    cnt += i < n && key64(sk[i], gof(i)) >= T;
  }
  int total;
  int pos = block_excl(cnt, wsum, &total);
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    if (i < n && key64(sk[i], gof(i)) >= T) o[pos++] = {sk[i], gof(i)};
  }
  list_tail(o, total);
}

// merge ≤ kFan sorted lists (row r: list l at in + r·rs + l·ls) → the top min(511, Σ counts), g ascending.
// Final: expand to idx [row][2048] instead (row positions from seqs).
template <bool kFinal, bool PDL = false>  // (PDL: P380)
__global__ void __launch_bounds__(512) k_merge(const IdxCand* __restrict__ in, long rs, long ls, int nin,
                                               IdxCand* __restrict__ out, int nout, const IdxSeq* __restrict__ seqs,
                                               int B, int* __restrict__ idx) {
  if constexpr (PDL) p380::enter();
  __shared__ uint32_t sk[kFan * kIdxList];
  __shared__ int sg[kFan * kIdxList];
  __shared__ short pre[kFan][kIdxList + 1];
  __shared__ int cnt[kFan];
  __shared__ RadixSh sh;
  const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int l0 = kFan * blockIdx.x, nl = min(kFan, nin - l0);
  if (tid < kFan) cnt[tid] = tid < nl ? int(in[row * rs + (l0 + tid) * ls + kIdxList - 1].key) : 0;
  __syncthreads();
  for (int i = tid; i < kFan * kIdxList; i += 512) {
    const int li = i / kIdxList, j = i % kIdxList;
    if (li < nl && j < cnt[li]) {
      const IdxCand e = in[row * rs + (l0 + li) * ls + j];
      sk[i] = e.key, sg[i] = e.g;
    } else {
      sk[i] = 0, sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  int total = 0;
  for (int j = 0; j < kFan; j++) total += cnt[j];
  const int K = min(kTop, total);
  auto gof = [&](int i) { return sg[i] == INT_MAX ? -1 : sg[i]; };
  const uint64_t T = total > K ? radix_kth(sk, nl * kIdxList, gof, K, sh) : 0;
  // per-list exclusive prefix of the selected (warp per list, 16 entries per lane)
  if (w < nl) {
    int c = 0;
    bool f[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int i = w * kIdxList + 16 * lane + j;
      f[j] = sg[i] != INT_MAX && key64(sk[i], sg[i]) >= T;
      c += f[j];
    }
    int x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kFull, x, o);
      if (lane >= o) x += u;
    }
    int e = x - c;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      pre[w][16 * lane + j] = short(e);
      e += f[j];
    }
    if (lane == 31) pre[w][kIdxList] = short(x);
  }
  __syncthreads();
  int* orow = kFinal ? idx + (size_t)row * kIdxTop : nullptr;
  IdxCand* olist = kFinal ? nullptr : out + ((size_t)row * nout + blockIdx.x) * kIdxList;
  for (int i = tid; i < nl * kIdxList; i += 512) {
    const int li = i / kIdxList, j = i % kIdxList, g = sg[i];
    if (g == INT_MAX || key64(sk[i], g) < T) continue;
    int pos = pre[li][j];
    for (int m = 0; m < nl; m++) {
      if (m == li) continue;
      int lo = 0, hi = cnt[m];  // lower_bound of g in list m
      const int* a = sg + m * kIdxList;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < g) lo = mid + 1;
        else hi = mid;
      }
      pos += pre[m][lo];
    }
    if (kFinal) {
      reinterpret_cast<int4*>(orow)[pos] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
    } else {
      olist[pos] = {sk[i], g};
    }
  }
  if (kFinal) {
    const int si = find_seq(seqs, B, row);
    const int p = si < 0 ? -1 : seqs[si].pos0 + row - seqs[si].row0, U = p < 0 ? 0 : p / 4;
    for (int i = 4 * K + tid; i < kIdxTop; i += 512) {
      const int t = 4 * U + i - 4 * K;
      orow[i] = (p >= 0 && t <= p) ? t : -1;
    }
  } else {
    list_tail(olist, K);
  }
}

int round_up(int a, int b) { return (a + b - 1) / b * b; }

#include "kernels/indexpool/p330_idx_sel.cuh"
#include "kernels/indexpool/p331_idx_proj.cuh"

}  // namespace

// ---- host --------------------------------------------------------------------------------------------------------
void idx_rope_inv(float* inv, float theta, cudaStream_t s) { k_rope_inv<<<1, 32, 0, s>>>(inv, theta); }

void idx_pack(const half* tk, const half* hwp, const float* wv, const float* wg, half* proj, half* proj_nk,
              float* pool, cudaStream_t s) {
  k_pack<<<cdiv(kK * kN, 256), 256, 0, s>>>(tk, hwp, wv, wg, proj, proj_nk, pool);
}

void idx_proj(const bf16* x, int M, const IdxW& w, float* y, bf16* kt, bf16* hw, cudaStream_t s) {
  if (M <= 0) return;
  const bool pdl = p380::on(M);  // P380
  if (M <= 16 && pdl) p380::launch(k_proj_dec<true>, dim3(kN / 16), dim3(512), 0, s, x, M, w.proj_nk, y);
  else if (M <= 16) k_proj_dec<<<kN / 16, 512, 0, s>>>(x, M, w.proj_nk, y);
  else if (patch::on(patch::idx_proj_pf)) p331::k_proj_pf2<<<cdiv(M, p331::kR), p331::kT, 0, s>>>(x, M, w.proj, y);
  else k_proj_pf<<<cdiv(M, kPR), 128, 0, s>>>(x, M, w.proj, y);
  if (pdl) p380::launch(k_proj_epi<true>, dim3(cdiv(M, 4)), dim3(128), 0, s, y, M, w.tk_norm, kt, hw);
  else k_proj_epi<<<cdiv(M, 4), 128, 0, s>>>(y, M, w.tk_norm, kt, hw);
}

void idx_pool(const bf16* kt, const IdxSeq* seqs, int B, int M, const IdxW& w, IdxCache c, cudaStream_t s) {
  if (B <= 0) return;
  const int nslot = (M + 3 * B) / 4;
  if (p380::on(M)) {  // P380
    if (nslot > 0) p380::launch(k_pool<true>, dim3(cdiv(nslot, 4)), dim3(128), 0, s, kt, seqs, B, nslot, w, c);
    p380::launch(k_tail<true>, dim3(B), dim3(256), 0, s, kt, seqs, c);
    return;
  }
  if (nslot > 0) k_pool<<<cdiv(nslot, 4), 128, 0, s>>>(kt, seqs, B, nslot, w, c);
  k_tail<<<B, 256, 0, s>>>(kt, seqs, c);
}

void idx_query(const bf16* qi, const bf16* hw, const IdxSeq* seqs, int B, int M, const IdxW& w, uint8_t* q8,
               float* wq, cudaStream_t s) {
  if (M > 0 && p380::on(M))  // P380
    p380::launch(k_query<true>, dim3(M, kIdxHeads / 4), dim3(128), 0, s, qi, hw, seqs, B, w.inv, q8, wq);
  else if (M > 0) k_query<<<dim3(M, kIdxHeads / 4), 128, 0, s>>>(qi, hw, seqs, B, w.inv, q8, wq);
}

int idx_score_ld(int max_pos, int rank, int nrank) {
  return round_up(std::max(1, idx_local_groups(max_pos / 4, rank, nrank)), kSC);
}

void idx_score(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
               IdxCache c, float* L, int ldl, cudaStream_t s) {
  const int ul = idx_local_groups(max_pos / 4, c.rank, c.nrank);
  if (rows <= 0 || ul <= 0) return;
  const bool r8 = patch::on(patch::idx_mdec);  // P562
  if (p380::on(rows))  // P380
    p380::launch(r8 ? k_score<true, true> : k_score<true>, dim3(cdiv(ul, kSC), cdiv(rows, kTR) + B), dim3(256), 0, s, q8,
                 wq, seqs, B, r0, rows, c, L, ldl);
  else if (r8) k_score<false, true><<<dim3(cdiv(ul, kSC), cdiv(rows, kTR) + B), 256, 0, s>>>(q8, wq, seqs, B, r0, rows, c, L, ldl);
  else k_score<<<dim3(cdiv(ul, kSC), cdiv(rows, kTR) + B), 256, 0, s>>>(q8, wq, seqs, B, r0, rows, c, L, ldl);
}

namespace {
struct Plan {
  int ldl, nch, nch1;
  size_t per_row;
};
Plan plan(int max_pos, int rank, int nrank) {
  Plan p;
  p.ldl = idx_score_ld(max_pos, rank, nrank);
  p.nch = cdiv(std::max(1, idx_local_groups(max_pos / 4, rank, nrank)), kC0);
  p.nch1 = p.nch > 1 ? cdiv(p.nch, kFan) : 0;
  p.per_row = size_t(p.ldl) * 4 + size_t(p.nch + p.nch1) * kIdxList * sizeof(IdxCand);
  return p;
}
}  // namespace

size_t idx_ws_bytes(int rows, int max_pos, int nrank) {
  size_t m = 0;
  for (int r = 0; r < nrank; r++) m = std::max(m, plan(max_pos, r, nrank).per_row);
  return m * size_t(std::max(rows, 1));
}

void idx_select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s) {
  if (M <= 0) return;
  if (patch::on(patch::idx_pf_sel) && p330::select(q8, wq, seqs, B, M, max_pos, c, cand, ws, ws_bytes, s)) return;
  const Plan p = plan(max_pos, c.rank, c.nrank);
  const int P = int(std::min<size_t>(M, ws_bytes / p.per_row));
  if (P < 1) qlog::fail("indexpool", "workspace %zu B < one row (%zu B)", ws_bytes, p.per_row);
  float* L = static_cast<float*>(ws);
  IdxCand* la = reinterpret_cast<IdxCand*>(static_cast<char*>(ws) + size_t(P) * p.ldl * 4);
  IdxCand* lb = la + size_t(P) * p.nch * kIdxList;
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    if (M > 64 && patch::on(patch::idx_score_pf)) idx_score_p330(q8, wq, seqs, B, r0, rows, max_pos, c, L, p.ldl, s);
    else idx_score(q8, wq, seqs, B, r0, rows, max_pos, c, L, p.ldl, s);
    IdxCand* o0 = p.nch == 1 ? cand + (size_t)r0 * kIdxList : la;
    if (p380::on(M)) p380::launch(k_sel0<true>, dim3(p.nch, rows), dim3(512), 0, s, L, p.ldl, seqs, B, r0, c, o0, p.nch);
    else k_sel0<<<dim3(p.nch, rows), 512, 0, s>>>(L, p.ldl, seqs, B, r0, c, o0, p.nch);
    IdxCand *in = la, *nx = lb;
    for (int n = p.nch; n > 1;) {
      const int no = cdiv(n, kFan);
      IdxCand* o = no == 1 ? cand + (size_t)r0 * kIdxList : nx;
      if (p380::on(M))  // P380
        p380::launch(k_merge<false, true>, dim3(no, rows), dim3(512), 0, s, in, long(n) * kIdxList, kIdxList, n, o, no,
                     seqs, B, nullptr);
      else k_merge<false><<<dim3(no, rows), 512, 0, s>>>(in, long(n) * kIdxList, kIdxList, n, o, no, seqs, B, nullptr);
      std::swap(in, nx);
      n = no;
    }
  }
}

void idx_score_p330(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
                    IdxCache c, float* L, int ldl, cudaStream_t s) {
  const int ul = idx_local_groups(max_pos / 4, c.rank, c.nrank);
  if (rows <= 0 || ul <= 0) return;
  p330::score<0>(dim3(cdiv(ul, p330::kCG), cdiv(rows, p330::kCR) + B), s, q8, wq, seqs, B, r0, rows, c, 1, L, nullptr,
                 ldl, nullptr, nullptr, nullptr, nullptr, 0);
}

void idx_p330_st(int st, int rows, int min_n) { p330::g_st = st, p330::g_rows = rows, p330::g_minn = min_n; }
void idx_p330_prof(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                   IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s, float* ms) {
  p330::profile(q8, wq, seqs, B, M, max_pos, c, cand, ws, ws_bytes, s, ms);
}
void idx_merge(const IdxCand* cand, int nrank, const IdxSeq* seqs, int B, int M, int* idx, cudaStream_t s) {
  if (M > 0 && p380::on(M))  // P380
    p380::launch(k_merge<true, true>, dim3(1, M), dim3(512), 0, s, cand, long(kIdxList), long(M) * kIdxList, nrank,
                 nullptr, 1, seqs, B, idx);
  else if (M > 0)
    k_merge<true><<<dim3(1, M), 512, 0, s>>>(cand, kIdxList, long(M) * kIdxList, nrank, nullptr, 1, seqs, B, idx);
}

}  // namespace hy4
