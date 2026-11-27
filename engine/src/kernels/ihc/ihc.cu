// ihc.cu — base iHC kernels (contract and fp32 order: ihc.h).
#include "kernels/ihc/ihc.h"

#include "core/log.h"
#include "model/patches.h"

namespace hy4 {
namespace {

constexpr int kQ = kHcDim;          // 12288
constexpr int kSliceQ = kQ / kIhcSlices;  // 256
static_assert(kSliceQ == 256 && kHidden % kSliceQ == 0, "slices must stay inside one stream");

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]));
    const uint32_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]));
    w[i] = lo | (hi << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float fold32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// R'_j = bf16(fmaf(post_j, y, R_j)), 8 elements a thread
__global__ void k_post(bf16* __restrict__ R, const bf16* __restrict__ y, const float* __restrict__ post, int T) {
  const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= size_t(T) * kQ) return;
  const int t = int(i / kQ), q = int(i % kQ), j = q / kHidden, h = q % kHidden;
  float r[8], yy[8];
  unpack8(*reinterpret_cast<const uint4*>(R + i), r);
  unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
  const float p = post[t * 4 + j];
#pragma unroll
  for (int v = 0; v < 8; v++) r[v] = fmaf(p, yy[v], r[v]);
  *reinterpret_cast<uint4*>(R + i) = pack8(r);
}

// Slice statistics: grid (48, ⌈T/tb⌉), one warp. ws[(s·T + t)·(NM+1) + n]: n < NM mixer partials, n = NM Σ F².
template <int NM, bool POST>
__global__ void __launch_bounds__(32) k_stats(const float* __restrict__ fn, bf16* __restrict__ R,
                                              const bf16* __restrict__ y, const float* __restrict__ post, int T,
                                              int tb, float* __restrict__ ws) {
  const int s = blockIdx.x, lane = threadIdx.x;
  const int q0 = s * kSliceQ + lane * 8, j = q0 / kHidden, h = q0 % kHidden;
  float w[NM][8];
#pragma unroll
  for (int m = 0; m < NM; m++) {
    const float4 a = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0);
    const float4 b = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0 + 4);
    w[m][0] = a.x, w[m][1] = a.y, w[m][2] = a.z, w[m][3] = a.w;
    w[m][4] = b.x, w[m][5] = b.y, w[m][6] = b.z, w[m][7] = b.w;
  }
  const int t0 = blockIdx.y * tb, t1 = min(T, t0 + tb);
  for (int t = t0; t < t1; t++) {
    bf16* rp = R + size_t(t) * kQ + q0;
    float f[8];
    unpack8(*reinterpret_cast<const uint4*>(rp), f);
    if constexpr (POST) {
      float yy[8];
      unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
      const float p = post[t * 4 + j];
#pragma unroll
      for (int v = 0; v < 8; v++) f[v] = rbf(fmaf(p, yy[v], f[v]));
      *reinterpret_cast<uint4*>(rp) = pack8(f);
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
      for (int n = 0; n <= NM; n++) ws[(size_t(s) * T + t) * (NM + 1) + n] = acc[n];
    }
  }
}

// Finish: one 384-thread CTA a token. Gates, the gated reduction (ROUND: head form), the norm.
template <int NM, bool ROUND>
__global__ void __launch_bounds__(384) k_finish(const float* __restrict__ ws, const float* __restrict__ sb,
                                                const bf16* __restrict__ normw, const bf16* __restrict__ R, int T,
                                                float* __restrict__ post_out, bf16* __restrict__ out) {
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float st[NM + 1], pre[4], red[12];
  if (tid <= NM) {
    float v = ws[size_t(t) * (NM + 1) + tid];
    for (int s = 1; s < kIhcSlices; s++) v = __fadd_rn(v, ws[(size_t(s) * T + t) * (NM + 1) + tid]);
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
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    float r[8];
    unpack8(*reinterpret_cast<const uint4*>(R + size_t(t) * kQ + jj * kHidden + h), r);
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
  for (int w = 1; w < 12; w++) tot = __fadd_rn(tot, red[w]);
  const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
  float nw[8];
  unpack8(*reinterpret_cast<const uint4*>(normw + h), nw);
#pragma unroll
  for (int v = 0; v < 8; v++) a[v] = __fmul_rn(__fmul_rn(a[v], rn), nw[v]);
  *reinterpret_cast<uint4*>(out + size_t(t) * kHidden + h) = pack8(a);
}

int tokens_per_cta(int T) { return T <= 64 ? 1 : 8; }  // weights reuse only; no effect on any value

template <int NM, bool ROUND>
void run(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* out,
         cudaStream_t s) {
  if (T <= 0) return;
  const int tb = tokens_per_cta(T);
  const dim3 g1(kIhcSlices, cdiv(T, tb));
  if (y) k_stats<NM, true><<<g1, 32, 0, s>>>(w.fn, R, y, post_in, T, tb, ws);
  else k_stats<NM, false><<<g1, 32, 0, s>>>(w.fn, R, nullptr, nullptr, T, tb, ws);
  k_finish<NM, ROUND><<<T, 384, 0, s>>>(ws, w.sb, w.normw, R, T, post_out, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace
}  // namespace hy4

#include "kernels/ihc/p241_ihc_onepass.cuh"
#include "kernels/ihc/p360_ihc_dec.cuh"
#include "kernels/ihc/p440_ihc_pfnorm.cuh"

namespace hy4 {
namespace {
const patch::Id kP241 = patch::ihc_onepass;  // P241
const patch::Id kP440 = patch::ihc_pfnorm;   // P440
bool use360(int T) { return T <= p360::kMaxT && patch::on(patch::ihc_pdl); }  // P360
}

IhcW ihc_make(int nm, const float* fn, const float* base, const float* scale, const uint16_t* normw) {
  if (nm != 8 && nm != 4) qlog::fail("ihc", "nm %d (8 or 4)", nm);
  IhcW w;
  w.nm = nm;
  CUDA_CHECK(cudaMalloc(&w.fn, sizeof(float) * nm * kQ));
  CUDA_CHECK(cudaMalloc(&w.sb, sizeof(float) * (nm + 2)));
  CUDA_CHECK(cudaMalloc(&w.normw, sizeof(bf16) * kHidden));
  float sb[10] = {};
  for (int i = 0; i < nm; i++) sb[i] = base[i];
  sb[nm] = scale[0];
  sb[nm + 1] = nm == 8 ? scale[1] : 0.f;
  CUDA_CHECK(cudaMemcpy(w.fn, fn, sizeof(float) * nm * kQ, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w.sb, sb, sizeof(float) * (nm + 2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w.normw, normw, sizeof(bf16) * kHidden, cudaMemcpyHostToDevice));
  return w;
}

void ihc_free(IhcW& w) {
  cudaFree(w.fn), cudaFree(w.sb), cudaFree(w.normw);
  w = IhcW{};
}

void ihc_post(bf16* R, const bf16* y, const float* post, int T, cudaStream_t s) {
  if (T <= 0) return;
  if (use360(T)) return p360::post(R, y, post, T, s);
  const size_t n8 = size_t(T) * kQ / 8;
  k_post<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(R, y, post, T);
  CUDA_CHECK(cudaGetLastError());
}

void ihc_pre(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* inp,
             cudaStream_t s) {
  if (w.nm != 8) qlog::fail("ihc", "ihc_pre needs a sublayer mixer (nm 8)");
  if (T >= p241::kMinT && patch::on(kP241)) return p241::run<8, false>(w, R, y, post_in, T, ws, post_out, inp, s);
  if (use360(T)) return p360::run<8, false>(w, R, y, nullptr, nullptr, post_in, T, ws, post_out, inp, s);
  run<8, false>(w, R, y, post_in, T, ws, post_out, inp, s);
}

void ihc_pre_norm(const IhcW& w, bf16* R, const bf16* z, const bf16* zw, bf16* y, const float* post_in, int T,
                  float* ws, float* post_out, bf16* inp, cudaStream_t s, bool keep_y) {
  if (w.nm != 8) qlog::fail("ihc", "ihc_pre_norm needs a sublayer mixer (nm 8)");
  if (T >= p440::kMinT && patch::on(kP440))
    return p440::run(w, R, z, zw, keep_y ? y : nullptr, post_in, T, ws, post_out, inp, s);
  if (use360(T) && patch::on(patch::ihc_norm))
    return p360::run<8, false>(w, R, z, zw, y, post_in, T, ws, post_out, inp, s);
  rmsnorm(z, nullptr, zw, T, kHidden, kEps, y, nullptr, s);
  ihc_pre(w, R, y, post_in, T, ws, post_out, inp, s);
}

void ihc_head(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, bf16* h, cudaStream_t s) {
  if (w.nm != 4) qlog::fail("ihc", "ihc_head needs the head mixer (nm 4)");
  if (T >= p241::kMinT && patch::on(kP241)) return p241::run<4, true>(w, R, y, post_in, T, ws, nullptr, h, s);
  if (use360(T)) return p360::run<4, true>(w, R, y, nullptr, nullptr, post_in, T, ws, nullptr, h, s);
  run<4, true>(w, R, y, post_in, T, ws, nullptr, h, s);
}

}  // namespace hy4
