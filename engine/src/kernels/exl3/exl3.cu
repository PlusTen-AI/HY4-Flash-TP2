// exl3.cu — dense EXL3 linear (contract: exl3.h): the fused decode-size kernel, the input rotation, W' reconstruct,
// dispatch. The tiled large-M kernel is exl3_tiled.cuh (same chain, same bits).
// Structure after TensorFold zig/kernels/cuda/exl3_linear.cu and exl3_linear_wc.cuh (@73acccd, Apache-2.0: a warp per
// 16-column tile decoding the trellis in registers, fixed k ranges, ordered sums) and ExLlamaV3 quant/reconstruct.cu
// (dev @2d79ab5, MIT, Copyright (c) 2025 Turboderp).
//
// Fused kernel: grid (NB·S, ⌈M/16⌉), cluster (S, 1, 1), 8 warps. CTA (column block nb, group s, row tile) rotates its
// 16 rows' k range into shared memory (A fragments, zero rows past M), then warp w streams tile column nb·8 + w over
// the group's k tiles (one coalesced vector load a tile, words handed to lanes by shuffle, kPf tiles ahead in
// registers) into one fp32 chain from +0; the S partials of the cluster are
// summed v = P0, v += P1, … through distributed shared memory and finished (H · kHad · svh) by one warp per row.
#include <cooperative_groups.h>

#include <algorithm>
#include <mutex>
#include <type_traits>

#include "core/log.h"
#include "kernels/exl3/exl3.h"
#include "kernels/exl3/exl3_common.cuh"
#include "model/patches.h"

namespace hy4 {
namespace cg = cooperative_groups;
using namespace exl3;

namespace {

constexpr int kThreads = 256, kWarps = 8, kPf = 16;  // CTA threads / warps; k tiles a warp loads ahead
constexpr int kPStride = 132;                        // fp32 partial tile [16][132] (aliases the A fragments)

// Words between k tiles / between 128-column blocks of the stored layout [in/16][out/16][16K]
void strides(const Exl3Mat& w, long long& ks, long long& bs) {
  const long long TW = 8 * w.K;
  ks = (w.out / 16) * TW, bs = 8 * TW;
}

struct FArgs {
  const uint32_t* t;  // trellis words
  const half* suh;
  const half* svh;
  const void* x;
  void* y;
  int ldx, M, in, out, S, T;  // T = k tiles per group
  long long ks, bs;           // words between k tiles / between 128-column blocks (layout)
  float* z;                   // P185: the groups' partials [S][M][out] (else unused)
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }

// PDL (P182): wait for the previous kernel after the weight prefetch, let the next one launch after the k loop.
// NOCL (P185 exl3_nocl): launched without a cluster; CTA (nb, s) stores its group's fp32 partial rows to a.z
// [S][M][out] and finish_kernel (a programmatic dependent) sums them v = G0, v += G1, … and finishes — the same values
// in the same order as the cluster's sum below, so the same bits. With it at M ≤ 8 (H8: rows 8–15 of the A fragments,
// a1 / a3, are zeros) only {a0, a2} are kept in shared memory (half) and the kernel is bounded for MB CTAs an SM
// (kNoclCtas: 6 / 5 instead of 4), so a split's CTAs fit one wave; the zeros go to the MMA as registers (same operands).
template <int K, class XT, int OUT, bool PDL = false, bool NOCL = false, int PF = kPf, bool H8 = false, int MB = 1>
__global__ void __launch_bounds__(kThreads, MB) fused_kernel(FArgs a) {
  constexpr int LW = lane_words<K>(), TW = 8 * K, RT = H8 ? 8 : kExl3Fused;  // RT: rows the CTA keeps
  extern __shared__ uint4 sm[];  // [T][32 lanes] A fragments {a0, a1, a2, a3} (H8: {a0, a2} as uint2)
  const int S = a.S, T = a.T, s = int(blockIdx.x) % S, nb = int(blockIdx.x) / S, m0 = int(blockIdx.y) * kExl3Fused;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int R = min(kExl3Fused, a.M - m0), kbeg = s * T * 16, kend = kbeg + T * 16;
  const size_t kstride = size_t(a.ks);

  // the weight stream first (it does not depend on x)
  constexpr int VW = Vec<K>::VW;
  const uint32_t* tp = a.t + size_t(s * T) * kstride + size_t(nb) * a.bs + size_t(warp) * TW;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) tile_vload<K>(tp + d * kstride, lane, buf[d]);
  if constexpr (PDL) pdl_wait();

  // prologue: xh of rows m0.. (zeros past M) over [kbeg, kend), stored as A fragments
  {
    uint32_t* A = reinterpret_cast<uint32_t*>(sm);
    const int b0 = kbeg / 128, nbk = (kend + 127) / 128 - b0;
    for (int u = warp; u < RT * nbk; u += kWarps) {
      const int r = u / nbk, k0 = (b0 + u % nbk) * 128, k = k0 + 4 * lane;
      uint32_t h[2] = {0u, 0u};
      if (r < R) rot128(static_cast<const XT*>(a.x) + size_t(m0 + r) * a.ldx, a.suh, k0, lane, h);
      if (k >= kbeg && k < kend) {
        const int kl = k - kbeg, kt = kl >> 4, kk = kl & 15;
        const int ln = (r & 7) * 4 + ((kk & 7) >> 1), reg = (r >> 3) + 2 * (kk >> 3);
        if constexpr (H8) {  // reg is 0 or 2 (r < 8)
          A[(kt * 32 + ln) * 2 + (reg >> 1)] = h[0];
          A[(kt * 32 + ln + 1) * 2 + (reg >> 1)] = h[1];
        } else {
          A[(kt * 32 + ln) * 4 + reg] = h[0];      // k, k+1
          A[(kt * 32 + ln + 1) * 4 + reg] = h[1];  // k+2, k+3
        }
      }
    }
  }
  __syncthreads();

  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        uint32_t w[LW];
        tile_words<K>(buf[d], lane, w);
        if (i + PF < T) tile_vload<K>(tp + (i + PF) * kstride, lane, buf[d]);
        uint32_t b0[2], b1[2];
        lane_frag<K>(w, lane, b0, b1);
        uint32_t af[4];
        if constexpr (H8) {
          const uint2 av = reinterpret_cast<const uint2*>(sm)[i * 32 + lane];
          af[0] = av.x, af[1] = 0u, af[2] = av.y, af[3] = 0u;
        } else {
          const uint4 av = sm[i * 32 + lane];
          af[0] = av.x, af[1] = av.y, af[2] = av.z, af[3] = av.w;
        }
        mma(acc0, af, b0);
        mma(acc1, af, b1);
      }
    }
  }
  if constexpr (PDL || NOCL) pdl_launch();
  if constexpr (NOCL) {  // this group's partial rows, straight from the fragments
    float* Z = a.z + (size_t(s) * a.M + m0) * a.out + nb * 128 + warp * 16 + 2 * t4;
    if (g < R) {
      *reinterpret_cast<float2*>(Z + size_t(g) * a.out) = make_float2(acc0[0], acc0[1]);
      *reinterpret_cast<float2*>(Z + size_t(g) * a.out + 8) = make_float2(acc1[0], acc1[1]);
    }
    if (g + 8 < R) {
      *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out) = make_float2(acc0[2], acc0[3]);
      *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out + 8) = make_float2(acc1[2], acc1[3]);
    }
    return;
  }
  __syncthreads();  // A is dead: the partial tile takes its place

  float* P = reinterpret_cast<float*>(sm);
  {
    const int c = warp * 16 + 2 * t4;
    *reinterpret_cast<float2*>(P + g * kPStride + c) = make_float2(acc0[0], acc0[1]);
    *reinterpret_cast<float2*>(P + (g + 8) * kPStride + c) = make_float2(acc0[2], acc0[3]);
    *reinterpret_cast<float2*>(P + g * kPStride + c + 8) = make_float2(acc1[0], acc1[1]);
    *reinterpret_cast<float2*>(P + (g + 8) * kPStride + c + 8) = make_float2(acc1[2], acc1[3]);
  }
  cg::cluster_group cl = cg::this_cluster();
  if (S > 1) cl.sync();
  else __syncthreads();
  const int col = nb * 128 + 4 * lane;
  for (int r = s + S * warp; r < R; r += S * kWarps) {  // the cluster's CTAs share the rows
    float4 v4 = *reinterpret_cast<const float4*>((S > 1 ? cl.map_shared_rank(P, 0) : P) + r * kPStride + 4 * lane);
    float v[4] = {v4.x, v4.y, v4.z, v4.w};
    for (int q = 1; q < S; ++q) {  // fixed order q = 1 .. S-1
      const float4 p = *reinterpret_cast<const float4*>(cl.map_shared_rank(P, q) + r * kPStride + 4 * lane);
      v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
    }
    finish_store<OUT>(v, lane, a.svh, col, a.y, size_t(m0 + r) * a.out + col);
  }
  if (S > 1) cl.sync();  // keep shared memory alive until every CTA has read it
}

// P185: row blockIdx.y·4 + warp of column block blockIdx.x: v = G0, v += G1, … (fixed order), then the output transform.
// P301 exl3_fin (SN = S > 0): the S group loads unrolled (all in flight at once, the same adds in the same order), and
// the next kernel allowed to launch at once (its weight prefetch under this one; it reads our output only after its
// griddepcontrol.wait, i.e. after this grid completes) — same bits.
template <int OUT, int SN = 0>
__global__ void __launch_bounds__(128) finish_kernel(const float* z, const half* svh, void* y, int M, int out, int S) {
  if constexpr (SN > 0) pdl_launch();
  pdl_wait();
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
  if (row >= M) return;
  const size_t at = size_t(row) * out + col, gs = size_t(M) * out;
  float v[4];
  if constexpr (SN > 0) {
    float4 p[SN];
#pragma unroll
    for (int q = 0; q < SN; ++q) p[q] = *reinterpret_cast<const float4*>(z + q * gs + at);
    v[0] = p[0].x, v[1] = p[0].y, v[2] = p[0].z, v[3] = p[0].w;
#pragma unroll
    for (int q = 1; q < SN; ++q)
      v[0] = __fadd_rn(v[0], p[q].x), v[1] = __fadd_rn(v[1], p[q].y), v[2] = __fadd_rn(v[2], p[q].z),
      v[3] = __fadd_rn(v[3], p[q].w);
  } else {
    float4 v4 = *reinterpret_cast<const float4*>(z + at);
    v[0] = v4.x, v[1] = v4.y, v[2] = v4.z, v[3] = v4.w;
    for (int q = 1; q < S; ++q) {
      const float4 p = *reinterpret_cast<const float4*>(z + q * gs + at);
      v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
    }
  }
  finish_store<OUT>(v, lane, svh, col, y, at);
}

template <class XT>
__global__ void __launch_bounds__(128) rotate_kernel(const XT* x, int ldx, const half* suh, half* xh, int in) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (blk * 128 >= in) return;
  uint32_t h[2];
  rot128(x + size_t(row) * ldx, suh, blk * 128, lane, h);
  *reinterpret_cast<uint2*>(xh + size_t(row) * in + blk * 128 + 4 * lane) = make_uint2(h[0], h[1]);
}

// One warp per 16×16 tile (ki, ni) → W'[16ki + r][16ni + c]
template <int K>
__global__ void __launch_bounds__(256) reconstruct_kernel(const uint32_t* t, half* wp, int in, int out, int how) {
  constexpr int TW = 8 * K;
  const int nt = out / 16, tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tile >= (in / 16) * nt) return;
  const int ki = tile / nt, ni = tile % nt;
  const uint32_t* tp = t + size_t(tile) * TW;
  half v[8];
  if (how == 0) {
    uint32_t w[lane_words<K>()], b0[2], b1[2];
    lane_load<K>(tp, lane, w);
    lane_frag<K>(w, lane, b0, b1);
    const uint32_t u[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const half2 h = *reinterpret_cast<const half2*>(&u[j]);
      v[2 * j] = __low2half(h), v[2 * j + 1] = __high2half(h);
    }
  } else if (how == 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = mul1(state<K>(tp, lane * 8 + j));
  } else {
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
      half2 d01, d23;
      if constexpr (K == 7) dq2x2<K>(tp, lane * 8 + j, d01, d23);
      else dq4<K>(tp, lane * 8 + j, d01, d23);
      v[j] = __low2half(d01), v[j + 1] = __high2half(d01), v[j + 2] = __low2half(d23), v[j + 3] = __high2half(d23);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int r, c;
    perm_rc(lane * 8 + j, r, c);
    wp[size_t(ki * 16 + r) * out + ni * 16 + c] = v[j];
  }
}

}  // namespace
}  // namespace hy4

#include "kernels/exl3/exl3_tiled.cuh"  // tiled large-M kernel (tiled::launch), same chain
#include "kernels/exl3/p320_pf.cuh"     // P320 exl3_pf (pf::run), same chain
#include "kernels/exl3/p510_pf2.cuh"    // P510 exl3_pf2 (pf2::run), 64-k chains summed in fp32 (prefill rule)

namespace hy4 {
namespace {

void check(const Exl3Mat& w) {
  if (w.in % 128 || w.out % 128 || w.K < 4 || w.K > 8)
    qlog::fail("exl3", "unsupported shape %d→%d K %d", w.in, w.out, w.K);
}

// P185: the fused path at M ≤ kNoclRows of a split shape sums its groups by finish_kernel (no cluster), in ws; at
// M ≤ 8 the H8 kernel, bounded for kNoclCtas CTAs an SM (registers: K 8 ≤ 40, K 4 / 6 ≤ 48 — 40 spills K 6)
constexpr int kNoclRows = kExl3Fused;
template <int K>
constexpr int kNoclCtas = K == 8 ? 6 : 5;
constexpr int kDeepPf = 24, kDeepCtas = 48;  // P300 (one CTA an SM)
size_t nocl_bytes(const Exl3Mat& w, int M) {
  const int S = exl3_split(w.in, w.out);
  return S > 1 && M <= kNoclRows ? size_t(S) * M * w.out * sizeof(float) : 0;
}

}  // namespace
}  // namespace hy4

#include "kernels/exl3/p400_pair.cuh"  // P400 exl3_pair, P401 exl3_epi (p400::), same chain
#include "kernels/exl3/p470_w2.cuh"    // P470 exl3_w2 (w2::), same chain
#include "kernels/exl3/p540_mid.cuh"   // P540 exl3_mid (mid::), same chain
#include "kernels/exl3/p543_fr.cuh"    // P543 / P544 (fr::): P540's mid kernel with the rotation in its prologue

namespace hy4 {
namespace {

template <int K, class XT, int OUT>
void launch_fused(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  const int S = exl3_split(w.in, w.out), T = w.in / 16 / S;
  long long ks, bs;
  strides(w, ks, bs);
  const bool nocl = ws && nocl_bytes(w, M) && patch::on(patch::exl3_nocl);
  FArgs a{reinterpret_cast<const uint32_t*>(w.trellis), w.suh, w.svh, x, y, ldx, M, w.in, w.out, S, T, ks, bs,
          static_cast<float*>(ws)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(w.out / 128 * S, cdiv(M, kExl3Fused));
  cfg.blockDim = dim3(kThreads);
  const bool h8 = nocl && M <= 8;
  cfg.dynamicSmemBytes = h8 ? T * 256 : nocl ? T * 512 : std::max(T * 512, kExl3Fused * kPStride * 4);
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (S > 1 && !nocl) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S, at[na].val.clusterDim.y = 1, at[na].val.clusterDim.z = 1;
    ++na;
  }
  const bool pdl = patch::on(patch::exl3_pdl);
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  if (nocl) {
    constexpr int PF = K == 8 ? kPf : 8, PF8 = 8, MB = kNoclCtas<K>;  // K 4 / 6: 8 tiles ahead (16 spill K 6)
    // P300 exl3_deep: a K 7 / 8 grid of ≤ kDeepCtas CTAs (few columns: ≤ 1 an SM) keeps a whole group (≤ 24 tiles) in
    // registers, all requested before griddepcontrol.wait — loads only, same bits
    const bool deep = h8 && K >= 7 && T <= kDeepPf && int(cfg.gridDim.x) <= kDeepCtas && patch::on(patch::exl3_deep);
    // P470 exl3_w2: two tiles a warp load (p470_w2.cuh), same chain
    if (w2::fits<K>(T, M, w.out, deep) && patch::on(patch::exl3_w2)) w2::launch<K, XT>(cfg, a, deep, pdl);
    else if (deep && pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, true, true, kDeepPf, true, 2>, a));
    else if (deep) CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, false, true, kDeepPf, true, 2>, a));
    else if (h8 && pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, true, true, PF8, true, MB>, a));
    else if (h8) CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, false, true, PF8, true, MB>, a));
    else if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, true, true, PF>, a));
    else CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, false, true, PF>, a));
    cudaLaunchConfig_t f = {};
    f.gridDim = dim3(w.out / 128, cdiv(M, 4));
    f.blockDim = dim3(128);
    f.stream = st;
    cudaLaunchAttribute fa[1];
    fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    fa[0].val.programmaticStreamSerializationAllowed = 1;
    f.attrs = fa;
    f.numAttrs = 1;
    const float* z = static_cast<const float*>(ws);
    if (!patch::on(patch::exl3_fin)) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT>, z, w.svh, y, M, w.out, S));
    else if (S == 2) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 2>, z, w.svh, y, M, w.out, S));
    else if (S == 3) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 3>, z, w.svh, y, M, w.out, S));
    else if (S == 4) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 4>, z, w.svh, y, M, w.out, S));
    else if (S == 6) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 6>, z, w.svh, y, M, w.out, S));
    else CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 8>, z, w.svh, y, M, w.out, S));
  } else if (pdl) {
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, true>, a));
  } else {
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, false>, a));
  }
}

template <class XT>
void rotate(const Exl3Mat& w, const XT* x, int M, int ldx, half* xh, cudaStream_t st) {
  if (M <= 0) return;
  rotate_kernel<XT><<<dim3(cdiv(w.in / 128, 4), M), 128, 0, st>>>(x, ldx, w.suh, xh, w.in);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace
}  // namespace hy4

#include "kernels/exl3/p545_tk.cuh"  // P545 (tk::): the tiled 128-row kernel split by k groups, partials + finish

namespace hy4 {
namespace {

bool g_dec_step = false;  // exl3_dec_step: every call runs the decode chain's kernels (else M > 64: prefill kernels)
int g_mid_force = 0;      // exl3_mid_variant (tests)

// P540: the kernel of a decode-step call of 17 … 128 rows (shape and M only; every variant is the decode chain, so the
// choice changes no bits): 1 mid (p540_mid.cuh: K-split CTAs, row blocks, partials + finish), 2 P320's 64-row
// kernel, 3 the tiled 128-row kernel — the fastest of the three per shape class (test_exl3_mid.py --bench; only
// out < 4096 may take 1: exl3_ws_bytes sizes its partials by that)
int mid_variant(const Exl3Mat& w, int M) {
  if (g_mid_force) return g_mid_force == 4 && !tk::fits(w) ? 1 : g_mid_force;
  if (w.out >= 4096) return M > 4 * kExl3Fused && w.out >= 6144 ? 3 : 2;
  if (w.out <= 1536 && M > 32 && patch::on(patch::exl3_mid_tk) && tk::fits(w)) return 4;  // P545
  return M > 4 * kExl3Fused && w.out > 1536 ? 2 : 1;
}
// P543: the mid kernel's call with the rotation in its prologue (≤ 32 rows, outputs of ≤ 768 or 1536 columns:
// measured faster there; slower above 32 rows and for q_a / o / dense down)
bool use_fr(const Exl3Mat& w, int M) {
  return patch::on(patch::exl3_mid_fr) && M <= 32 && (w.out <= 768 || w.out == 1536) &&
         w.in / 16 / exl3_split(w.in, w.out) * 512 <= fr::kMaxSmem;
}
// P544: this call of a P400 / P401 entry point runs the mid kernel (17 … 128 rows of a decode-chain call, its shape)
bool mid_ok(const Exl3Mat& w, int M, const void* ws) {
  return ws && M > kNoclRows && M <= mid::kMaxRows && (M <= 4 * kExl3Fused || g_dec_step) &&
         patch::on(patch::exl3_mid) && patch::on(patch::exl3_mid_pair) &&
         (mid_variant(w, M) == 1 || mid_variant(w, M) == 4) &&
         exl3_split(w.in, w.out) > 1;
}
template <class F>
void by_k(int K, F f) {  // f(std::integral_constant<int, K>)
  if (K == 4) f(std::integral_constant<int, 4>{});
  else if (K == 5) f(std::integral_constant<int, 5>{});
  else if (K == 6) f(std::integral_constant<int, 6>{});
  else if (K == 7) f(std::integral_constant<int, 7>{});
  else f(std::integral_constant<int, 8>{});
}
// P544 pair (ws: P543 the partials z0, z1; else xf0, xf1, z0, z1); z0 / z1 / S returned for the finish
bool mid_pair(const Exl3Mat& a, const Exl3Mat& b, const bf16* x, int M, int ldx, void* ws, float*& z0, float*& z1,
              int& S, cudaStream_t st) {
  if (!mid_ok(a, M, ws) || !mid_ok(b, M, ws) || a.in != b.in || a.K != b.K ||
      exl3_split(a.in, a.out) != exl3_split(b.in, b.out))
    return false;
  check(a), check(b);
  S = exl3_split(a.in, a.out);
  const int na = a.out / 128 * S, nb = b.out / 128 * S;
  if (use_fr(a, M) && use_fr(b, M)) {
    z0 = static_cast<float*>(ws), z1 = z0 + size_t(S) * M * a.out;
    const fr::A1 a0 = fr::make(a, x, M, ldx, z0, nb), a1 = fr::make(b, x, M, ldx, z1, na);
    by_k(a.K, [&](auto k) { fr::launch2<decltype(k)::value>(a0, a1, st); });
    return true;
  }
  char* p = static_cast<char*>(ws);
  uint32_t* f0 = reinterpret_cast<uint32_t*>(p);
  uint32_t* f1 = reinterpret_cast<uint32_t*>(p + mid::xf_bytes(a, M));
  z0 = reinterpret_cast<float*>(p + mid::xf_bytes(a, M) + mid::xf_bytes(b, M)), z1 = z0 + size_t(S) * M * a.out;
  if (mid_variant(a, M) == 4 && mid_variant(b, M) == 4) {  // P545 pair: xh0, xh1, z0, z1
    const tk::KArgs k0 = tk::prep(a, reinterpret_cast<half*>(f0), M, z0), k1 = tk::prep(b, reinterpret_cast<half*>(f1), M, z1);
    by_k(a.K, [&](auto k) { tk::launch2<decltype(k)::value>(a, b, x, ldx, k0, k1, st); });
    return true;
  }
  mid::RArgs r0, r1;
  mid::MArgs m0, m1;
  mid::prep(a, x, M, ldx, f0, z0, r0, m0, nb);
  mid::prep(b, x, M, ldx, f1, z1, r1, m1, na);
  by_k(a.K, [&](auto k) { mid::launch<decltype(k)::value, bf16>(r0, m0, &r1, &m1, st); });
  return true;
}
// P544 single (the _round / _acc_bf16 entry points): the GEMM of a mid-kernel call, partials returned for fin1
bool mid_one(const Exl3Mat& w, const bf16* x, int M, int ldx, void* ws, FArgs& f, cudaStream_t st) {
  if (!mid_ok(w, M, ws)) return false;
  check(w);
  if (use_fr(w, M)) {
    const fr::A1 a = fr::make(w, x, M, ldx, static_cast<float*>(ws));
    by_k(w.K, [&](auto k) { fr::launch1<decltype(k)::value, bf16>(a, st); });
    f = fr::fargs(a);
    return true;
  }
  if (mid_variant(w, M) == 4) {  // P545
    tk::KArgs a;
    by_k(w.K, [&](auto k) { a = tk::run_gemm<decltype(k)::value, bf16>(w, x, M, ldx, st, ws); });
    f = FArgs{};
    f.svh = w.svh, f.M = M, f.out = w.out, f.S = a.S, f.z = a.z;
    return true;
  }
  mid::RArgs r;
  mid::MArgs a;
  mid::prep(w, x, M, ldx, static_cast<uint32_t*>(ws),
            reinterpret_cast<float*>(static_cast<char*>(ws) + mid::xf_bytes(w, M)), r, a);
  by_k(w.K, [&](auto k) { mid::launch<decltype(k)::value, bf16>(r, a, nullptr, nullptr, st); });
  f = FArgs{};
  f.svh = w.svh, f.M = M, f.out = w.out, f.S = a.S, f.z = a.z;
  return true;
}

template <int K, class XT, int OUT>
void run_k(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  if (ws && M > 4 * kExl3Fused && !g_dec_step) {
    if (patch::on(patch::exl3_pf2) && pf2::takes(w)) {  // P510 (wide shapes): 64-k chains summed in fp32 (p510_pf2.cuh)
      pf2::run<K, XT, OUT>(w, x, M, ldx, y, st, ws);
      return;
    }
    if (patch::on(patch::exl3_pf)) {  // P320: 64-row tiles, rotation slabs under the GEMM (p320_pf.cuh), same chain
      pf::run<K, XT, OUT>(w, x, M, ldx, y, st, ws);
      return;
    }
    rotate(w, x, M, ldx, static_cast<half*>(ws), st);
    tiled::launch<K, OUT>(w, static_cast<const half*>(ws), M, y, st);
  } else if (ws && mid::fits(w, M) && patch::on(patch::exl3_mid)) {  // P540 (17 … 128 rows), same chain
    const int v = mid_variant(w, M);
    if (v == 4 && tk::fits(w)) {  // P545
      tk::run<K, XT, OUT>(w, x, M, ldx, y, st, ws);
    } else if (v == 2) {
      pf::run<K, XT, OUT>(w, x, M, ldx, y, st, ws);
    } else if (v == 3) {
      rotate(w, x, M, ldx, static_cast<half*>(ws), st);
      tiled::launch<K, OUT>(w, static_cast<const half*>(ws), M, y, st);
    } else {
      const fr::A1 a = use_fr(w, M) ? fr::make(w, x, M, ldx, static_cast<float*>(ws)) : fr::A1{};
      if (a.mtc) {  // P543
        fr::launch1<K, XT>(a, st);
        fr::finish<OUT>(a, y, st);
      } else {
        mid::run<K, XT, OUT>(w, x, M, ldx, y, st, ws);
      }
    }
  } else {
    launch_fused<K, XT, OUT>(w, x, M, ldx, y, st, ws);
  }
}

template <class XT, int OUT>
void run(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  check(w);
  if (M <= 0) return;
  if (w.K == 4) run_k<4, XT, OUT>(w, x, M, ldx, y, st, ws);
  else if (w.K == 5) run_k<5, XT, OUT>(w, x, M, ldx, y, st, ws);
  else if (w.K == 6) run_k<6, XT, OUT>(w, x, M, ldx, y, st, ws);
  else if (w.K == 7) run_k<7, XT, OUT>(w, x, M, ldx, y, st, ws);
  else run_k<8, XT, OUT>(w, x, M, ldx, y, st, ws);
}

}  // namespace

int exl3_split(int in, int out) {
  const int kt = in / 16, nb = out / 128;
  constexpr int cand[] = {1, 2, 3, 4, 6, 8};
  for (int S : cand)  // the smallest S with ≤ 1024 k a group and ≥ 192 CTAs (4 a SM)
    if (kt % S == 0 && in / S <= 1024 && nb * S >= 192) return S;
  for (int i = 5; i >= 0; --i)  // else the largest whose group fits the fused kernel's shared memory (≤ 1536 k)
    if (kt % cand[i] == 0 && in / cand[i] <= 1536) return cand[i];
  qlog::fail("exl3", "no k split for %d→%d", in, out);
}

size_t exl3_ws_bytes(const Exl3Mat& w, int M) {
  const size_t tiled = M > 4 * kExl3Fused ? size_t(M) * w.in * sizeof(half) : 0;
  // P185's partials at any M ≤ this M; P540's A fragments (M ≤ 128)
  // (P540's partials only for shapes its table may give the mid kernel (out < 4096) or P545 (out ≤ 8192))
  return std::max({tiled, nocl_bytes(w, std::min(M, kNoclRows)), mid::ws_bytes(w, M, w.out <= 8192 || g_mid_force)});
}

void exl3_dec_step(bool on) { g_dec_step = on; }
void exl3_mid_variant(int v) { g_mid_force = v; }
static Exl3Hook g_hook = nullptr;  // (P590)
void exl3_set_hook(Exl3Hook h) { g_hook = h; }

void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  run<bf16, kF32>(w, x, M, ldx, y, s, ws);
}
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  run<float, kF32>(w, x, M, ldx, y, s, ws);
}
void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws) {
  if (g_hook && g_hook(w, x, M, ldx, y, s)) return;  // (P590 draft_bf16: a bf16 twin)
  run<bf16, kBF16>(w, x, M, ldx, y, s, ws);
}
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws) {
  run<float, kBF16>(w, x, M, ldx, y, s, ws);
}
void exl3_linear_acc(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  run<bf16, kAcc>(w, x, M, ldx, y, s, ws);
}
void exl3_linear_acc(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  run<float, kAcc>(w, x, M, ldx, y, s, ws);
}

void exl3_rotate(const Exl3Mat& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t s) {
  check(w);
  rotate(w, x, M, ldx, xh, s);
}
void exl3_rotate(const Exl3Mat& w, const float* x, int M, int ldx, half* xh, cudaStream_t s) {
  check(w);
  rotate(w, x, M, ldx, xh, s);
}

void exl3_reconstruct(const Exl3Mat& w, half* wp, cudaStream_t s, int how) {
  check(w);
  const int tiles = (w.in / 16) * (w.out / 16);
  const auto* t = reinterpret_cast<const uint32_t*>(w.trellis);
  if (w.K == 4) reconstruct_kernel<4><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how);
  else if (w.K == 5) reconstruct_kernel<5><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how);
  else if (w.K == 6) reconstruct_kernel<6><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how);
  else if (w.K == 7) reconstruct_kernel<7><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how);
  else reconstruct_kernel<8><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how);
  CUDA_CHECK(cudaGetLastError());
}

size_t exl3_ws_bytes2(const Exl3Mat& a, const Exl3Mat& b, int M) {
  const int m = std::min(M, mid::kMaxRows);  // P544's pair partials at 17 … 128 rows
  const size_t pair = M > kNoclRows ? mid::xf_bytes(a, m) + mid::xf_bytes(b, m) +
                                          size_t(exl3_split(a.in, a.out)) * m * (a.out + b.out) * sizeof(float)
                                    : 0;
  return std::max(pair, nocl_bytes(a, std::min(M, kNoclRows)) + nocl_bytes(b, std::min(M, kNoclRows)));
}

// P400 / P401 (p400_pair.cuh): false = not taken, nothing launched
bool exl3_linear2(const Exl3Mat& a, const Exl3Mat& b, const bf16* x, int M, int ldx, bf16* ya, bf16* yb,
                  cudaStream_t s, void* ws) {
  float *q0, *q1;
  int S0;
  if (mid_pair(a, b, x, M, ldx, ws, q0, q1, S0, s)) {  // P544
    p400::finish2<false>(p400::F2{q0, q1, a.svh, b.svh, ya, yb, M, a.out, b.out, a.out / 128}, S0,
                         a.out / 128 + b.out / 128, s);
    return true;
  }
  if (!patch::on(patch::exl3_pair) || !p400::fits(a, M, ws) || !p400::fits(b, M, ws) || a.in != b.in) return false;
  const int S = exl3_split(a.in, a.out);
  if (exl3_split(b.in, b.out) != S) return false;
  check(a), check(b);
  float* z0 = static_cast<float*>(ws);
  float* z1 = z0 + size_t(S) * M * a.out;
  if (w2::take(a, M, true) && w2::take(b, M, true))  // P470: its CTAs
    w2::launch_pair<8>(p400::args(a, x, M, ldx, z0), p400::args(b, x, M, ldx, z1), M, s);
  else p400::launch2(p400::args(a, x, M, ldx, z0), p400::args(b, x, M, ldx, z1), M, s);
  p400::finish2<false>(p400::F2{z0, z1, a.svh, b.svh, ya, yb, M, a.out, b.out, a.out / 128}, S,
                       a.out / 128 + b.out / 128, s);
  return true;
}
bool exl3_linear2_silu(const Exl3Mat& gate, const Exl3Mat& up, const bf16* x, int M, int ldx, bf16* act,
                       cudaStream_t s, void* ws) {
  float *q0, *q1;
  int S0;
  if (gate.out == up.out && mid_pair(gate, up, x, M, ldx, ws, q0, q1, S0, s)) {  // P544
    p400::finish2<true>(p400::F2{q0, q1, gate.svh, up.svh, act, nullptr, M, gate.out, up.out, gate.out / 128}, S0,
                        gate.out / 128, s);
    return true;
  }
  if (!patch::on(patch::exl3_pair) || !patch::on(patch::exl3_epi) || !p400::fits(gate, M, ws) ||
      !p400::fits(up, M, ws) || gate.in != up.in || gate.out != up.out)
    return false;
  const int S = exl3_split(gate.in, gate.out);
  check(gate), check(up);
  float* z0 = static_cast<float*>(ws);
  float* z1 = z0 + size_t(S) * M * gate.out;
  if (w2::take(gate, M, true) && w2::take(up, M, true))  // P470: its CTAs
    w2::launch_pair<8>(p400::args(gate, x, M, ldx, z0), p400::args(up, x, M, ldx, z1), M, s);
  else p400::launch2(p400::args(gate, x, M, ldx, z0), p400::args(up, x, M, ldx, z1), M, s);
  p400::finish2<true>(p400::F2{z0, z1, gate.svh, up.svh, act, nullptr, M, gate.out, up.out, gate.out / 128}, S,
                      gate.out / 128, s);
  return true;
}
bool exl3_linear_round(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  FArgs f;
  if (mid_one(w, x, M, ldx, ws, f, s)) {  // P544
    p400::finish1<0>(f, y, nullptr, s);
    return true;
  }
  if (!patch::on(patch::exl3_epi) || !p400::fits(w, M, ws)) return false;
  check(w);
  const FArgs a = p400::args(w, x, M, ldx, static_cast<float*>(ws));
  if (w2::take(w, M)) w2::launch1<8>(a, M, s);  // P470: its CTAs
  else p400::launch1(a, M, s);
  p400::finish1<0>(a, y, nullptr, s);
  return true;
}
bool exl3_linear_acc_bf16(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, bf16* yb, cudaStream_t s,
                          void* ws) {
  FArgs f;
  if (mid_one(w, x, M, ldx, ws, f, s)) {  // P544
    p400::finish1<1>(f, y, yb, s);
    return true;
  }
  if (!patch::on(patch::exl3_epi) || !p400::fits(w, M, ws)) return false;
  check(w);
  const FArgs a = p400::args(w, x, M, ldx, static_cast<float*>(ws));
  if (w2::take(w, M)) w2::launch1<8>(a, M, s);  // P470: its CTAs
  else p400::launch1(a, M, s);
  p400::finish1<1>(a, y, yb, s);
  return true;
}

void exl3_init() { tiled::init(), pf::init(), pf2::init(), fr::init(); }

}  // namespace hy4
