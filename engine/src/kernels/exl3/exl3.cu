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

// Words between k tiles / between 128-column blocks of w's layout
void strides(const Exl3Mat& w, long long& ks, long long& bs) {
  const long long TW = 8 * w.K;
  if (w.strips) ks = 8 * TW, bs = (w.in / 16) * 8 * TW;  // [out/128][in/16][8][TW]
  else ks = (w.out / 16) * TW, bs = 8 * TW;              // [in/16][out/16][TW]
}

struct FArgs {
  const uint32_t* t;  // trellis words
  const half* suh;
  const half* svh;
  const void* x;
  void* y;
  int ldx, M, in, out, S, T;  // T = k tiles per group
  long long ks, bs;           // words between k tiles / between 128-column blocks (layout)
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }

// PDL (P182): wait for the previous kernel after the weight prefetch, let the next one launch after the k loop
template <int K, class XT, int OUT, bool PDL = false>
__global__ void __launch_bounds__(kThreads) fused_kernel(FArgs a) {
  constexpr int LW = lane_words<K>(), TW = 8 * K;
  extern __shared__ uint4 sm[];  // [T][32 lanes] A fragments {a0, a1, a2, a3}
  const int S = a.S, T = a.T, s = int(blockIdx.x) % S, nb = int(blockIdx.x) / S, m0 = int(blockIdx.y) * kExl3Fused;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int R = min(kExl3Fused, a.M - m0), kbeg = s * T * 16, kend = kbeg + T * 16;
  const size_t kstride = size_t(a.ks);

  // the weight stream first (it does not depend on x)
  constexpr int VW = Vec<K>::VW;
  const uint32_t* tp = a.t + size_t(s * T) * kstride + size_t(nb) * a.bs + size_t(warp) * TW;
  uint32_t buf[kPf][VW];
#pragma unroll
  for (int d = 0; d < kPf; ++d)
    if (d < T) tile_vload<K>(tp + d * kstride, lane, buf[d]);
  if constexpr (PDL) pdl_wait();

  // prologue: xh of rows m0.. (zeros past M) over [kbeg, kend), stored as A fragments
  {
    uint32_t* A = reinterpret_cast<uint32_t*>(sm);
    const int b0 = kbeg / 128, nbk = (kend + 127) / 128 - b0;
    for (int u = warp; u < kExl3Fused * nbk; u += kWarps) {
      const int r = u / nbk, k0 = (b0 + u % nbk) * 128, k = k0 + 4 * lane;
      uint32_t h[2] = {0u, 0u};
      if (r < R) rot128(static_cast<const XT*>(a.x) + size_t(m0 + r) * a.ldx, a.suh, k0, lane, h);
      if (k >= kbeg && k < kend) {
        const int kl = k - kbeg, kt = kl >> 4, kk = kl & 15;
        const int ln = (r & 7) * 4 + ((kk & 7) >> 1), reg = (r >> 3) + 2 * (kk >> 3);
        A[(kt * 32 + ln) * 4 + reg] = h[0];      // k, k+1
        A[(kt * 32 + ln + 1) * 4 + reg] = h[1];  // k+2, k+3
      }
    }
  }
  __syncthreads();

  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += kPf) {
#pragma unroll
    for (int d = 0; d < kPf; ++d) {
      const int i = i0 + d;
      if (i < T) {
        uint32_t w[LW];
        tile_words<K>(buf[d], lane, w);
        if (i + kPf < T) tile_vload<K>(tp + (i + kPf) * kstride, lane, buf[d]);
        uint32_t b0[2], b1[2];
        lane_frag<K>(w, lane, b0, b1);
        const uint4 av = sm[i * 32 + lane];
        const uint32_t af[4] = {av.x, av.y, av.z, av.w};
        mma(acc0, af, b0);
        mma(acc1, af, b1);
      }
    }
  }
  if constexpr (PDL) pdl_launch();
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
__global__ void __launch_bounds__(256) reconstruct_kernel(const uint32_t* t, half* wp, int in, int out, int how,
                                                          bool strips) {
  constexpr int TW = 8 * K;
  const int nt = out / 16, tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tile >= (in / 16) * nt) return;
  const int ki = tile / nt, ni = tile % nt;
  const uint32_t* tp = t + (strips ? (size_t(ni / 8) * (in / 16) + ki) * 8 * TW + size_t(ni % 8) * TW : size_t(tile) * TW);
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
      dq4<K>(tp, lane * 8 + j, d01, d23);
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

// P181: stored tile (ki, ni) → strips [ni/8][ki][ni%8] (one warp a tile)
__global__ void __launch_bounds__(256) strips_kernel(const uint32_t* src, uint32_t* dst, int in, int out, int TW) {
  const int nt = out / 16, tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tile >= (in / 16) * nt) return;
  const int ki = tile / nt, ni = tile % nt;
  const uint32_t* s = src + size_t(tile) * TW;
  uint32_t* d = dst + (size_t(ni / 8) * (in / 16) + ki) * 8 * TW + size_t(ni % 8) * TW;
  for (int i = lane; i < TW; i += 32) d[i] = s[i];
}

}  // namespace
}  // namespace hy4

#include "kernels/exl3/exl3_tiled.cuh"  // tiled large-M kernel (tiled::launch), same chain

namespace hy4 {
namespace {

void check(const Exl3Mat& w) {
  if (w.in % 128 || w.out % 128 || (w.K != 4 && w.K != 6 && w.K != 8))
    qlog::fail("exl3", "unsupported shape %d→%d K %d", w.in, w.out, w.K);
}

template <int K, class XT, int OUT>
void launch_fused(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st) {
  const int S = exl3_split(w.in, w.out), T = w.in / 16 / S;
  long long ks, bs;
  strides(w, ks, bs);
  FArgs a{reinterpret_cast<const uint32_t*>(w.trellis), w.suh, w.svh, x, y, ldx, M, w.in, w.out, S, T, ks, bs};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(w.out / 128 * S, cdiv(M, kExl3Fused));
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = std::max(T * 512, kExl3Fused * kPStride * 4);
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (S > 1) {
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
  if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, true>, a));
  else CUDA_CHECK(cudaLaunchKernelEx(&cfg, fused_kernel<K, XT, OUT, false>, a));
}

template <class XT>
void rotate(const Exl3Mat& w, const XT* x, int M, int ldx, half* xh, cudaStream_t st) {
  if (M <= 0) return;
  rotate_kernel<XT><<<dim3(cdiv(w.in / 128, 4), M), 128, 0, st>>>(x, ldx, w.suh, xh, w.in);
  CUDA_CHECK(cudaGetLastError());
}

template <int K, class XT, int OUT>
void run_k(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  if (ws && M > 4 * kExl3Fused) {
    rotate(w, x, M, ldx, static_cast<half*>(ws), st);
    tiled::launch<K, OUT>(w, static_cast<const half*>(ws), M, y, st);
  } else {
    launch_fused<K, XT, OUT>(w, x, M, ldx, y, st);
  }
}

template <class XT, int OUT>
void run(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  check(w);
  if (M <= 0) return;
  if (w.K == 4) run_k<4, XT, OUT>(w, x, M, ldx, y, st, ws);
  else if (w.K == 6) run_k<6, XT, OUT>(w, x, M, ldx, y, st, ws);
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

size_t exl3_ws_bytes(const Exl3Mat& w, int M) { return M > 4 * kExl3Fused ? size_t(M) * w.in * sizeof(half) : 0; }

void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  run<bf16, kF32>(w, x, M, ldx, y, s, ws);
}
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws) {
  run<float, kF32>(w, x, M, ldx, y, s, ws);
}
void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws) {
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
  if (w.K == 4) reconstruct_kernel<4><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how, w.strips);
  else if (w.K == 6) reconstruct_kernel<6><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how, w.strips);
  else reconstruct_kernel<8><<<cdiv(tiles, 8), 256, 0, s>>>(t, wp, w.in, w.out, how, w.strips);
  CUDA_CHECK(cudaGetLastError());
}

size_t exl3_trellis_bytes(const Exl3Mat& w) { return size_t(w.in / 16) * (w.out / 16) * 16 * w.K * sizeof(uint16_t); }

void exl3_to_strips(Exl3Mat& w, void* tmp, cudaStream_t s) {
  check(w);
  if (w.strips) return;
  const int tiles = (w.in / 16) * (w.out / 16);
  CUDA_CHECK(cudaMemcpyAsync(tmp, w.trellis, exl3_trellis_bytes(w), cudaMemcpyDeviceToDevice, s));
  strips_kernel<<<cdiv(tiles, 8), 256, 0, s>>>(static_cast<const uint32_t*>(tmp),
                                               reinterpret_cast<uint32_t*>(const_cast<uint16_t*>(w.trellis)), w.in,
                                               w.out, 8 * w.K);
  CUDA_CHECK(cudaGetLastError());
  w.strips = true;
}

void exl3_init() { tiled::init(); }

}  // namespace hy4
