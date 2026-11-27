// norm.cu — plain RMSNorm with the optional fused TP2 partial sum (contract: ihc.h "RMSNorm").
#include "core/log.h"
#include "kernels/ihc/ihc.h"

namespace hy4 {
namespace {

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
  for (int i = 0; i < 4; i++)
    w[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]))) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// one CTA a row, thread i owns 8i..8i+7; threads past n/8 contribute 0 to the fold
__global__ void k_rmsnorm(const bf16* __restrict__ a, const bf16* __restrict__ b, const bf16* __restrict__ w, int n,
                          float eps, bf16* __restrict__ out, bf16* __restrict__ sum_out) {
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  __shared__ float red[32];
  const bool on = tid * 8 < n;
  const size_t o = size_t(t) * n + tid * 8;
  float x[8];
  float sq = 0.f;
  if (on) {
    unpack8(*reinterpret_cast<const uint4*>(a + o), x);
    if (b) {
      float y[8];
      unpack8(*reinterpret_cast<const uint4*>(b + o), y);
#pragma unroll
      for (int v = 0; v < 8; v++) x[v] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(x[v], y[v])));
      if (sum_out) *reinterpret_cast<uint4*>(sum_out + o) = pack8(x);
    }
#pragma unroll
    for (int v = 0; v < 8; v++) sq = fmaf(x[v], x[v], sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
  if (lane == 0) red[warp] = sq;
  __syncthreads();
  float tot = red[0];
  for (int i = 1; i < nw; i++) tot = __fadd_rn(tot, red[i]);
  if (!on) return;
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(n)), eps));
  float g[8];
  unpack8(*reinterpret_cast<const uint4*>(w + tid * 8), g);
#pragma unroll
  for (int v = 0; v < 8; v++) x[v] = __fmul_rn(__fmul_rn(x[v], r), g[v]);
  *reinterpret_cast<uint4*>(out + o) = pack8(x);
}

}  // namespace

void rmsnorm(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
             cudaStream_t s) {
  if (T <= 0) return;
  if (n % 8 || n > 8192) qlog::fail("norm", "width %d (multiple of 8, ≤ 8192)", n);
  const int threads = cdiv(n / 8, 32) * 32;
  k_rmsnorm<<<T, threads, 0, s>>>(a, b, w, n, eps, out, b ? sum_out : nullptr);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy4
