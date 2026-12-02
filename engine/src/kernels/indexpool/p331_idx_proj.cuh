// p331_idx_proj.cuh — P2115 idx_proj_pf: the prefill projection (M > 16) with the base's chains (included by
// indexpool.cu inside its anonymous namespace). Per output: Σ_{s<32} (fmaf chain over k ∈ [96s, 96s + 96) from 0), the
// segment sums added to 0 in order — as k_proj_pf. Block = 32 rows × 144 outputs, 64 threads, thread = 8 rows × 9
// outputs (n = tn + 16j); k in stages of 32 (3 a segment): the stage's weights converted to fp32 once into shared
// memory (k_proj_pf converts at every use), x transposed to fp32; the next stage's loads in registers under the math.
namespace p331 {

constexpr int kR = 32, kS = 32, kT = 64;  // rows a block, k a stage, threads

__global__ void __launch_bounds__(kT) k_proj_pf2(const bf16* __restrict__ x, int M, const half* __restrict__ wt,
                                                 float* __restrict__ y) {
  __shared__ __align__(16) float ws[kS][kN];
  __shared__ __align__(16) float xs[kS][kR];
  const int tid = threadIdx.x, tr = tid >> 4, tn = tid & 15, r0 = blockIdx.x * kR;
  float tot[8][9], p[8][9];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 9; j++) tot[i][j] = 0.f, p[i][j] = 0.f;
  uint4 wr[9], xr[2];
  auto load = [&](int st) {
    const uint4* src = reinterpret_cast<const uint4*>(wt + (size_t)st * kS * kN);
#pragma unroll
    for (int i = 0; i < 9; i++) wr[i] = __ldg(src + tid + kT * i);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int c = tid + kT * i, r = c >> 2, q = c & 3;
      xr[i] = r0 + r < M ? *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * kK + st * kS + q * 8)
                         : make_uint4(0, 0, 0, 0);
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < 9; i++) {
      const half* h = reinterpret_cast<const half*>(&wr[i]);
      float* d = &ws[0][0] + 8 * (tid + kT * i);
      reinterpret_cast<float4*>(d)[0] = make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]),
                                                    __half2float(h[3]));
      reinterpret_cast<float4*>(d)[1] = make_float4(__half2float(h[4]), __half2float(h[5]), __half2float(h[6]),
                                                    __half2float(h[7]));
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int c = tid + kT * i, r = c >> 2, q = c & 3;
      const bf16* e = reinterpret_cast<const bf16*>(&xr[i]);
#pragma unroll
      for (int j = 0; j < 8; j++) xs[q * 8 + j][r] = bf(e[j]);
    }
  };
  constexpr int kStages = kK / kS;  // 96
  load(0);
  for (int st = 0; st < kStages; st++) {
    store();
    __syncthreads();
    if (st + 1 < kStages) load(st + 1);
#pragma unroll 2
    for (int k = 0; k < kS; k++) {
      const float4 xa = *reinterpret_cast<const float4*>(&xs[k][8 * tr]);
      const float4 xb = *reinterpret_cast<const float4*>(&xs[k][8 * tr + 4]);
      const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
      float wv[9];
#pragma unroll
      for (int j = 0; j < 9; j++) wv[j] = ws[k][tn + 16 * j];
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 9; j++) p[i][j] = fmaf(xv[i], wv[j], p[i][j]);
    }
    if (st % 3 == 2) {  // a segment (96 k) ends
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 9; j++) tot[i][j] = __fadd_rn(tot[i][j], p[i][j]), p[i][j] = 0.f;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = r0 + 8 * tr + i;
    if (r < M)
#pragma unroll
      for (int j = 0; j < 9; j++) y[(size_t)r * kN + tn + 16 * j] = tot[i][j];
  }
}

}  // namespace p331
