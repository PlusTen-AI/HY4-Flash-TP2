// p241_ihc_onepass.cuh — P241 ihc_onepass (included by ihc.cu after the base kernels): a boundary (post step + pre
// statistics + gated reduction + norm) as one launch of persistent C-CTA thread-block clusters instead of k_stats +
// k_finish. Each CTA keeps the fn weights of its 48/C slices in registers for the whole call (read once per cluster,
// not once per 8 tokens); per group of 8 tokens: phase 1 (every CTA: its slices of each token — the post step, R'
// stored, the slice partials stored) → one cluster barrier (release / acquire: the partials and R' through L2) →
// phase 2 (CTA c finishes tokens c, c + C, … of the group: k_finish's code, R' read back from L2 instead of DRAM).
// Every value is computed by exactly the base's operations in the base's order (the slice chains, the warp folds,
// stat = P_0 + P_1 + … + P_47, the per-row reduction of 384 threads) → the same bits; only the partials' workspace
// layout differs (token-major [t][48][nm + 1], same size).
#pragma once

#include <algorithm>

namespace hy4 {
namespace p241 {

constexpr int kG = 8;        // tokens a group (one cluster barrier)
constexpr int kDecT = 64;    // T ≤ kDecT: 8-CTA clusters (fn read by 8 SMs), else 4-CTA clusters

__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }

// grid (C, clusters), cluster (C, 1, 1); CTA c of a cluster owns slices s = c·NS + w (warp w < NS)
template <int C, int NM, bool POST, bool ROUND>
__global__ void __launch_bounds__(384, 1) k_one(const float* __restrict__ fn, const float* __restrict__ sb,
                                                const bf16* __restrict__ normw, bf16* R, const bf16* __restrict__ y,
                                                const float* post_in, int T, float* ws, float* post_out,
                                                bf16* __restrict__ out) {
  constexpr int NS = kIhcSlices / C;
  const int c = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ng = cdiv(T, kG);
  const bool act = warp < NS;
  const int s = c * NS + warp;
  const int q0 = s * kSliceQ + lane * 8, j = q0 / kHidden, h1 = q0 % kHidden;
  float w[NM][8];
  if (act) {
#pragma unroll
    for (int m = 0; m < NM; m++) {
      const float4 a = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0);
      const float4 b = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0 + 4);
      w[m][0] = a.x, w[m][1] = a.y, w[m][2] = a.z, w[m][3] = a.w;
      w[m][4] = b.x, w[m][5] = b.y, w[m][6] = b.z, w[m][7] = b.w;
    }
  }
  __shared__ float st[NM + 1], pre[4], red[12];
  for (int g = blockIdx.y; g < ng; g += gridDim.y) {
    const int t0 = g * kG, nt = min(kG, T - t0);
    // ---- phase 1: this CTA's slices of the group's tokens (k_stats' operations) ----
    if (act) {
#pragma unroll
      for (int u0 = 0; u0 < kG; u0 += 4) {
        uint4 rv[4], yv[4];
        float pv[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int t = t0 + u0 + u;
          if (u0 + u < nt) {
            rv[u] = *reinterpret_cast<const uint4*>(R + size_t(t) * kQ + q0);
            if constexpr (POST) {
              yv[u] = *reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h1);
              pv[u] = post_in[t * 4 + j];
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
          if (u0 + u >= nt) break;
          const int t = t0 + u0 + u;
          float f[8];
          unpack8(rv[u], f);
          if constexpr (POST) {
            float yy[8];
            unpack8(yv[u], yy);
#pragma unroll
            for (int v = 0; v < 8; v++) f[v] = rbf(fmaf(pv[u], yy[v], f[v]));
            *reinterpret_cast<uint4*>(R + size_t(t) * kQ + q0) = pack8(f);
          }
          float acc[NM + 1];
#pragma unroll
          for (int n = 0; n <= NM; n++) acc[n] = 0.f;
#pragma unroll
          for (int v = 0; v < 8; v++) {
#pragma unroll
            for (int m = 0; m < NM; m++) acc[m] = fmaf(f[v], w[m][v], acc[m]);
            acc[NM] = fmaf(f[v], f[v], acc[NM]);
          }
#pragma unroll
          for (int n = 0; n <= NM; n++) acc[n] = fold32(acc[n]);
          if (lane == 0) {
#pragma unroll
            for (int n = 0; n <= NM; n++) ws[(size_t(t) * kIhcSlices + s) * (NM + 1) + n] = acc[n];
          }
        }
      }
    }
    cl_arrive();
    cl_wait();
    // ---- phase 2: tokens c, c + C, … of the group (k_finish's operations) ----
    for (int u = c; u < nt; u += C) {
      const int t = t0 + u;
      const float* wt = ws + size_t(t) * kIhcSlices * (NM + 1);
      if (tid <= NM) {
        float pv[kIhcSlices];
#pragma unroll
        for (int q = 0; q < kIhcSlices; q++) pv[q] = __ldcg(wt + q * (NM + 1) + tid);
        float v = pv[0];
#pragma unroll
        for (int q = 1; q < kIhcSlices; q++) v = __fadd_rn(v, pv[q]);
        st[tid] = v;
      }
      __syncthreads();
      if (tid < 4) {
        const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(st[NM], float(kQ)), kEps));
        pre[tid] = __fadd_rn(sigm(fmaf(__fmul_rn(st[tid], rstd), sb[NM], sb[tid])), 1e-6f);
        if constexpr (NM == 8)
          post_out[t * 4 + tid] =
              __fadd_rn(__fmul_rn(2.f, sigm(fmaf(__fmul_rn(st[4 + tid], rstd), sb[NM + 1], sb[4 + tid]))), 1e-6f);
      }
      __syncthreads();
      const int h = tid * 8;
      float a[8];
#pragma unroll
      for (int v = 0; v < 8; v++) a[v] = 0.f;
      uint4 rr[4];
#pragma unroll
      for (int jj = 0; jj < 4; jj++) rr[jj] = __ldcg(reinterpret_cast<const uint4*>(R + size_t(t) * kQ + jj * kHidden + h));
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        float r[8];
        unpack8(rr[jj], r);
        const float p = pre[jj];
#pragma unroll
        for (int v = 0; v < 8; v++) a[v] = ROUND ? __fadd_rn(a[v], __fmul_rn(p, r[v])) : fmaf(p, r[v], a[v]);
      }
      float sq = 0.f;
#pragma unroll
      for (int v = 0; v < 8; v++) {
        if constexpr (ROUND) a[v] = rbf(a[v]);
        sq = fmaf(a[v], a[v], sq);
      }
      sq = fold32(sq);
      if (lane == 0) red[warp] = sq;
      __syncthreads();
      float tot = red[0];
#pragma unroll
      for (int ww = 1; ww < 12; ww++) tot = __fadd_rn(tot, red[ww]);
      const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
      float nw[8];
      unpack8(*reinterpret_cast<const uint4*>(normw + h), nw);
#pragma unroll
      for (int v = 0; v < 8; v++) a[v] = __fmul_rn(__fmul_rn(a[v], rn), nw[v]);
      *reinterpret_cast<uint4*>(out + size_t(t) * kHidden + h) = pack8(a);
      __syncthreads();  // st / pre / red reused by the next token
    }
  }
}

template <int C, int NM, bool POST, bool ROUND>
void launch(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* out,
            cudaStream_t s) {
  static int fit = 0;  // co-resident clusters (persistent grid)
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{dim3(C, 1), dim3(384), 0, s, at, 1};
  if (!fit) {
    CUDA_CHECK(cudaOccupancyMaxActiveClusters(&fit, k_one<C, NM, POST, ROUND>, &cfg));
    if (fit < 1) qlog::fail("ihc", "P241: no %d-CTA cluster fits", C);
  }
  cfg.gridDim = dim3(C, std::min(fit, cdiv(T, kG)));
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_one<C, NM, POST, ROUND>, (const float*)w.fn, (const float*)w.sb,
                                (const bf16*)w.normw, R, y, post_in, T, ws, post_out, out));
}

template <int NM, bool ROUND>
void run(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* out,
         cudaStream_t s) {
  if (T <= kDecT) {
    if (y) launch<8, NM, true, ROUND>(w, R, y, post_in, T, ws, post_out, out, s);
    else launch<8, NM, false, ROUND>(w, R, nullptr, nullptr, T, ws, post_out, out, s);
  } else {
    if (y) launch<4, NM, true, ROUND>(w, R, y, post_in, T, ws, post_out, out, s);
    else launch<4, NM, false, ROUND>(w, R, nullptr, nullptr, T, ws, post_out, out, s);
  }
}

}  // namespace p241
}  // namespace hy4
