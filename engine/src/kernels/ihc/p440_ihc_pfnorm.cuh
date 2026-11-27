// p440_ihc_pfnorm.cuh — P440 ihc_pfnorm (included by ihc.cu after p241): ihc_pre_norm at T ≥ 65 as one launch — the
// sublayer's post-all-reduce RMSNorm (y = RMSNorm_zw(z)) folded into P241's one-pass boundary (post step + pre
// statistics + gated reduction + norm), so the boundary reads z instead of y and the separate k_rmsnorm pass
// (z read + y written) is gone. P241's persistent 4-CTA clusters: CTA c of a cluster owns stream c (12 slices = its
// 12 warps), so its thread i owns h = 8i … 8i + 7 of every token — exactly k_rmsnorm's 384-thread layout: per group of
// 8 tokens each CTA computes the row norm of z in k_rmsnorm's order (the thread's fmaf chain, the warp fold, the 12 warp
// sums in order), y = bf16((z · rn) · w), then P241's phase 1 (post step, R', slice partials) with that y and its
// phase 2 unchanged. y is stored (by CTA 0) only when asked (yout); the callers that fold it read y nowhere else.
// The base's operations in the base's order → the same bits (test_ihc T = 65 … 8192).
#pragma once

#include <algorithm>

namespace hy4 {
namespace p440 {

constexpr int kMinT = 65;

// grid (4, clusters), cluster (4, 1, 1)
__global__ void __launch_bounds__(384, 1) k_onen(const float* __restrict__ fn, const float* __restrict__ sb,
                                                 const bf16* __restrict__ normw, bf16* R, const bf16* __restrict__ z,
                                                 const bf16* __restrict__ zw, bf16* __restrict__ yout,
                                                 const float* post_in, int T, float* ws, float* post_out,
                                                 bf16* __restrict__ out) {
  constexpr int C = 4, NM = 8, NS = kIhcSlices / C, G = p241::kG;
  static_assert(NS * 32 * 8 == kHidden, "a CTA = one stream, 8 h a thread");
  const int c = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ng = cdiv(T, G);
  const int s = c * NS + warp;
  const int q0 = s * kSliceQ + lane * 8, j = c, h1 = tid * 8;  // q0 / kHidden = c, q0 % kHidden = 8 · tid
  float w[NM][8];
#pragma unroll
  for (int m = 0; m < NM; m++) {
    const float4 a = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0);
    const float4 b = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0 + 4);
    w[m][0] = a.x, w[m][1] = a.y, w[m][2] = a.z, w[m][3] = a.w;
    w[m][4] = b.x, w[m][5] = b.y, w[m][6] = b.z, w[m][7] = b.w;
  }
  const uint4 zwv = *reinterpret_cast<const uint4*>(zw + h1);
  __shared__ float st[NM + 1], pre[4], red[12], zr[G][12];
  for (int g = blockIdx.y; g < ng; g += gridDim.y) {
    const int t0 = g * G, nt = min(G, T - t0);
    // ---- phase 0: y = RMSNorm_zw(z) of the group's tokens (k_rmsnorm's operations; every CTA, its thread's 8 h) ----
    uint4 yv[G];
    float pv[G];
#pragma unroll
    for (int u = 0; u < G; u++) {
      if (u < nt) {
        yv[u] = *reinterpret_cast<const uint4*>(z + size_t(t0 + u) * kHidden + h1);
        pv[u] = post_in[(t0 + u) * 4 + j];
      }
    }
#pragma unroll
    for (int u = 0; u < G; u++) {
      if (u < nt) {
        float x[8];
        unpack8(yv[u], x);
        float sq = 0.f;
#pragma unroll
        for (int v = 0; v < 8; v++) sq = fmaf(x[v], x[v], sq);
        sq = fold32(sq);
        if (lane == 0) zr[u][warp] = sq;
      }
    }
    __syncthreads();
    {
      float gw[8];
      unpack8(zwv, gw);
#pragma unroll
      for (int u = 0; u < G; u++) {
        if (u < nt) {
          float tot = zr[u][0];
#pragma unroll
          for (int ww = 1; ww < 12; ww++) tot = __fadd_rn(tot, zr[u][ww]);
          const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
          float x[8];
          unpack8(yv[u], x);
#pragma unroll
          for (int v = 0; v < 8; v++) x[v] = __fmul_rn(__fmul_rn(x[v], r), gw[v]);
          yv[u] = pack8(x);
          if (yout && c == 0) *reinterpret_cast<uint4*>(yout + size_t(t0 + u) * kHidden + h1) = yv[u];
        }
      }
    }
    // ---- phase 1: P241's (the post step with that y, R' stored, the slice partials) ----
#pragma unroll
    for (int u0 = 0; u0 < G; u0 += 4) {
      uint4 rv[4];
#pragma unroll
      for (int u = 0; u < 4; u++)
        if (u0 + u < nt) rv[u] = *reinterpret_cast<const uint4*>(R + size_t(t0 + u0 + u) * kQ + q0);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (u0 + u >= nt) break;
        const int t = t0 + u0 + u;
        float f[8], yy[8];
        unpack8(rv[u], f);
        unpack8(yv[u0 + u], yy);
#pragma unroll
        for (int v = 0; v < 8; v++) f[v] = rbf(fmaf(pv[u0 + u], yy[v], f[v]));
        *reinterpret_cast<uint4*>(R + size_t(t) * kQ + q0) = pack8(f);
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
    p241::cl_arrive();
    p241::cl_wait();
    // ---- phase 2: P241's (k_finish's operations), tokens c, c + C, … of the group ----
    for (int u = c; u < nt; u += C) {
      const int t = t0 + u;
      const float* wt = ws + size_t(t) * kIhcSlices * (NM + 1);
      if (tid <= NM) {
        float pq[kIhcSlices];
#pragma unroll
        for (int q = 0; q < kIhcSlices; q++) pq[q] = __ldcg(wt + q * (NM + 1) + tid);
        float v = pq[0];
#pragma unroll
        for (int q = 1; q < kIhcSlices; q++) v = __fadd_rn(v, pq[q]);
        st[tid] = v;
      }
      __syncthreads();
      if (tid < 4) {
        const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(st[NM], float(kQ)), kEps));
        pre[tid] = __fadd_rn(sigm(fmaf(__fmul_rn(st[tid], rstd), sb[NM], sb[tid])), 1e-6f);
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
        for (int v = 0; v < 8; v++) a[v] = fmaf(p, r[v], a[v]);
      }
      float sq = 0.f;
#pragma unroll
      for (int v = 0; v < 8; v++) sq = fmaf(a[v], a[v], sq);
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

// y: written (stream-0 CTAs) unless nullptr
inline void run(const IhcW& w, bf16* R, const bf16* z, const bf16* zw, bf16* y, const float* post_in, int T, float* ws,
                float* post_out, bf16* inp, cudaStream_t s) {
  static int fit = 0;  // co-resident clusters (persistent grid)
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 4, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{dim3(4, 1), dim3(384), 0, s, at, 1};
  if (!fit) {
    CUDA_CHECK(cudaOccupancyMaxActiveClusters(&fit, k_onen, &cfg));
    if (fit < 1) qlog::fail("ihc", "P440: no 4-CTA cluster fits");
  }
  cfg.gridDim = dim3(4, std::min(fit, cdiv(T, p241::kG)));
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_onen, (const float*)w.fn, (const float*)w.sb, (const bf16*)w.normw, R, z, zw,
                                y, post_in, T, ws, post_out, inp));
}

}  // namespace p440
}  // namespace hy4
