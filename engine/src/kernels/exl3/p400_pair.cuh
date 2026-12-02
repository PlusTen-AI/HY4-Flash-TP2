// p400_pair.cuh — P1305 exl3_pair and P1306 exl3_epi (included by exl3.cu after the base kernels; decode / verify sizes,
// M ≤ 16, the P1301 partial path, K 8, bf16 x).
// P1305: two matrices that read the same x (q_a + kv_a; the shared expert's gate + up) as one fused grid — matrix 0's
// (column block, group) CTAs, then matrix 1's — and one finish grid over both matrices' column blocks. Every CTA is the
// base P1301 CTA of its matrix (its own suh, k groups, MMA chain from +0, partial rows), every finish the base's
// v = G0, v += G1, … and output transform: the same values in the same order, same bits.
// P1306: the next elementwise kernel folded into the finish — the gate + up pair as bf16(silu(bf16 g) · bf16 u) (misc
// k_silu_mul's operations on the base's bf16 outputs), fp32(bf16(v)) (misc f32_round_bf16), y += v then bf16(y) (misc
// f32_to_bf16; y is written too) — same operations, same bits.
#pragma once

namespace hy4 {
namespace {
namespace p400 {

// The base fused_kernel's NOCL CTA (exl3.cu) for matrix a, CTA index bx along x: the same loads, rotation, chain and
// partial store
template <int K, class XT, int PF, bool H8>
__device__ __forceinline__ void cta(const FArgs& a, int bx) {
  constexpr int LW = lane_words<K>(), TW = 8 * K, RT = H8 ? 8 : kExl3Fused;
  extern __shared__ uint4 sm[];
  const int S = a.S, T = a.T, s = bx % S, nb = bx / S, m0 = int(blockIdx.y) * kExl3Fused;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int R = min(kExl3Fused, a.M - m0), kbeg = s * T * 16, kend = kbeg + T * 16;
  const size_t kstride = size_t(a.ks);

  constexpr int VW = Vec<K>::VW;
  const uint32_t* tp = a.t + size_t(s * T) * kstride + size_t(nb) * a.bs + size_t(warp) * TW;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) tile_vload<K>(tp + d * kstride, lane, buf[d]);
  pdl_wait();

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
        if constexpr (H8) {
          A[(kt * 32 + ln) * 2 + (reg >> 1)] = h[0];
          A[(kt * 32 + ln + 1) * 2 + (reg >> 1)] = h[1];
        } else {
          A[(kt * 32 + ln) * 4 + reg] = h[0];
          A[(kt * 32 + ln + 1) * 4 + reg] = h[1];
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
  pdl_launch();
  float* Z = a.z + (size_t(s) * a.M + m0) * a.out + nb * 128 + warp * 16 + 2 * t4;
  if (g < R) {
    *reinterpret_cast<float2*>(Z + size_t(g) * a.out) = make_float2(acc0[0], acc0[1]);
    *reinterpret_cast<float2*>(Z + size_t(g) * a.out + 8) = make_float2(acc1[0], acc1[1]);
  }
  if (g + 8 < R) {
    *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out) = make_float2(acc0[2], acc0[3]);
    *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out + 8) = make_float2(acc1[2], acc1[3]);
  }
}

// P1305: CTAs [0, n0) of matrix a0, the rest of a1 (both PDL dependents of the previous kernel)
template <int K, class XT, int PF, bool H8, int MB>
__global__ void __launch_bounds__(kThreads, MB) fused2(FArgs a0, FArgs a1, int n0) {
  if (int(blockIdx.x) < n0) cta<K, XT, PF, H8>(a0, int(blockIdx.x));
  else cta<K, XT, PF, H8>(a1, int(blockIdx.x) - n0);
}

// v = G0, v += G1, … of one row's 4 columns at `at` (groups gs apart): finish_kernel<OUT, SN>'s loads and adds
template <int SN>
__device__ __forceinline__ void gsum(const float* z, size_t gs, size_t at, float (&v)[4]) {
  float4 p[SN];
#pragma unroll
  for (int q = 0; q < SN; ++q) p[q] = *reinterpret_cast<const float4*>(z + q * gs + at);
  v[0] = p[0].x, v[1] = p[0].y, v[2] = p[0].z, v[3] = p[0].w;
#pragma unroll
  for (int q = 1; q < SN; ++q)
    v[0] = __fadd_rn(v[0], p[q].x), v[1] = __fadd_rn(v[1], p[q].y), v[2] = __fadd_rn(v[2], p[q].z),
    v[3] = __fadd_rn(v[3], p[q].w);
}
// finish_store's output transform without the store: H · kHad · svh
__device__ __forceinline__ void fin_vals(float (&v)[4], int lane, const half* svh, int col) {
  fwht128(v, lane);
  float sv[4];
  load4(svh + col, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), sv[j]);
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct F2 {
  const float* z0;
  const float* z1;
  const half* sv0;
  const half* sv1;
  void* y0;
  void* y1;
  int M, out0, out1, nb0;
};
// P1305 finish: column blocks [0, nb0) of matrix 0, the rest of matrix 1, bf16 out each; SILU (P1306, out0 == out1):
// column block blockIdx.x of both, y0 = bf16(silu(bf16 g) · bf16 u) (misc k_silu_mul on the two bf16 outputs)
template <int SN, bool SILU>
__global__ void __launch_bounds__(128) fin2(F2 f) {
  pdl_launch();
  pdl_wait();
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= f.M) return;
  if constexpr (SILU) {
    const int col = blockIdx.x * 128 + 4 * lane;
    const size_t at = size_t(row) * f.out0 + col, gs = size_t(f.M) * f.out0;
    float gv[4], uv[4];
    gsum<SN>(f.z0, gs, at, gv);
    fin_vals(gv, lane, f.sv0, col);
    gsum<SN>(f.z1, gs, at, uv);
    fin_vals(uv, lane, f.sv1, col);
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x = bfr(gv[j]);
      const float sl = bfr(__fdiv_rn(x, __fadd_rn(1.f, expf(-x))));
      o[j] = __fmul_rn(sl, bfr(uv[j]));
    }
    const __nv_bfloat162 a = __floats2bfloat162_rn(o[0], o[1]), b = __floats2bfloat162_rn(o[2], o[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(static_cast<bf16*>(f.y0) + at) = u;
  } else {
    const bool m1 = int(blockIdx.x) >= f.nb0;
    const int nb = m1 ? int(blockIdx.x) - f.nb0 : int(blockIdx.x), out = m1 ? f.out1 : f.out0, col = nb * 128 + 4 * lane;
    const size_t at = size_t(row) * out + col, gs = size_t(f.M) * out;
    float v[4];
    gsum<SN>(m1 ? f.z1 : f.z0, gs, at, v);
    finish_store<kBF16>(v, lane, m1 ? f.sv1 : f.sv0, col, m1 ? f.y1 : f.y0, at);
  }
}

// P1306 single-matrix finish: EPI 0 y = fp32(bf16(v)); EPI 1 y += v (fp32, stored) and yb = bf16(y)
template <int SN, int EPI>
__global__ void __launch_bounds__(128) fin1(const float* z, const half* svh, float* y, bf16* yb, int M, int out) {
  pdl_launch();
  pdl_wait();
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
  if (row >= M) return;
  const size_t at = size_t(row) * out + col, gs = size_t(M) * out;
  float v[4];
  gsum<SN>(z, gs, at, v);
  fin_vals(v, lane, svh, col);
  float4* p = reinterpret_cast<float4*>(y + at);
  if constexpr (EPI == 0) {
    *p = make_float4(bfr(v[0]), bfr(v[1]), bfr(v[2]), bfr(v[3]));
  } else {
    float4 o = *p;
    o.x = __fadd_rn(o.x, v[0]), o.y = __fadd_rn(o.y, v[1]), o.z = __fadd_rn(o.z, v[2]), o.w = __fadd_rn(o.w, v[3]);
    *p = o;
    const __nv_bfloat162 a = __floats2bfloat162_rn(o.x, o.y), b = __floats2bfloat162_rn(o.z, o.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(yb + at) = u;
  }
}

// ---- host ----------------------------------------------------------------------------------------------------------
FArgs args(const Exl3Mat& w, const bf16* x, int M, int ldx, float* z) {
  const int S = exl3_split(w.in, w.out);
  long long ks, bs;
  strides(w, ks, bs);
  return FArgs{reinterpret_cast<const uint32_t*>(w.trellis), w.suh, w.svh, x, nullptr, ldx, M, w.in, w.out, S,
               w.in / 16 / S, ks, bs, z};
}
cudaLaunchConfig_t pdl_cfg(dim3 grid, int threads, size_t smem, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid;
  c.blockDim = dim3(threads);
  c.dynamicSmemBytes = smem;
  c.stream = st;
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at;
  c.numAttrs = 1;
  return c;
}
// the shapes these paths take: K 8, a split shape (P1301 partials), M ≤ 16, a workspace, P1300 + P1301 on
bool fits(const Exl3Mat& w, int M, const void* ws) {
  return ws && w.K == 8 && M >= 1 && M <= kNoclRows && nocl_bytes(w, M) && patch::on(patch::exl3_pdl) &&
         patch::on(patch::exl3_nocl);
}
// the fused grid of both matrices (partials: matrix 0's at ws, matrix 1's after them). M ≤ 8: the H8 CTA with 8 tiles
// ahead, 6 an SM (the pairs' 96–104 CTAs: measured faster than P1302's 24 tiles ahead at 2–3 an SM, 24.9 vs 27.9 µs)
void launch2(const FArgs& a0, const FArgs& a1, int M, cudaStream_t st) {
  const int n0 = a0.out / 128 * a0.S, n1 = a1.out / 128 * a1.S, T = std::max(a0.T, a1.T);
  const bool h8 = M <= 8;
  cudaLaunchAttribute at[1];
  const cudaLaunchConfig_t c = pdl_cfg(dim3(n0 + n1, cdiv(M, kExl3Fused)), kThreads, h8 ? T * 256 : T * 512, st, at);
  if (h8) CUDA_CHECK(cudaLaunchKernelEx(&c, fused2<8, bf16, 8, true, kNoclCtas<8>>, a0, a1, n0));
  else CUDA_CHECK(cudaLaunchKernelEx(&c, fused2<8, bf16, kPf, false, 1>, a0, a1, n0));
}

template <bool SILU>
void finish2(const F2& f, int S, int nb, cudaStream_t st) {
  cudaLaunchAttribute at[1];
  const cudaLaunchConfig_t c = pdl_cfg(dim3(nb, cdiv(f.M, 4)), 128, 0, st, at);
  if (S == 2) CUDA_CHECK(cudaLaunchKernelEx(&c, fin2<2, SILU>, f));
  else if (S == 3) CUDA_CHECK(cudaLaunchKernelEx(&c, fin2<3, SILU>, f));
  else if (S == 4) CUDA_CHECK(cudaLaunchKernelEx(&c, fin2<4, SILU>, f));
  else if (S == 6) CUDA_CHECK(cudaLaunchKernelEx(&c, fin2<6, SILU>, f));
  else CUDA_CHECK(cudaLaunchKernelEx(&c, fin2<8, SILU>, f));
}

template <int EPI>
void finish1(const FArgs& a, float* y, bf16* yb, cudaStream_t st) {
  cudaLaunchAttribute at[1];
  const cudaLaunchConfig_t c = pdl_cfg(dim3(a.out / 128, cdiv(a.M, 4)), 128, 0, st, at);
  if (a.S == 2) CUDA_CHECK(cudaLaunchKernelEx(&c, fin1<2, EPI>, a.z, a.svh, y, yb, a.M, a.out));
  else if (a.S == 3) CUDA_CHECK(cudaLaunchKernelEx(&c, fin1<3, EPI>, a.z, a.svh, y, yb, a.M, a.out));
  else if (a.S == 4) CUDA_CHECK(cudaLaunchKernelEx(&c, fin1<4, EPI>, a.z, a.svh, y, yb, a.M, a.out));
  else if (a.S == 6) CUDA_CHECK(cudaLaunchKernelEx(&c, fin1<6, EPI>, a.z, a.svh, y, yb, a.M, a.out));
  else CUDA_CHECK(cudaLaunchKernelEx(&c, fin1<8, EPI>, a.z, a.svh, y, yb, a.M, a.out));
}

// the base NOCL fused kernel of one matrix (launch_fused's choice for M ≤ 16, PDL on), partials into a.z
void launch1(const FArgs& a, int M, cudaStream_t st) {
  const bool h8 = M <= 8;
  const int grid = a.out / 128 * a.S;
  const bool deep = h8 && a.T <= kDeepPf && grid <= kDeepCtas && patch::on(patch::exl3_deep);
  cudaLaunchAttribute at[1];
  const cudaLaunchConfig_t c = pdl_cfg(dim3(grid, cdiv(M, kExl3Fused)), kThreads, h8 ? a.T * 256 : a.T * 512, st, at);
  if (deep) CUDA_CHECK(cudaLaunchKernelEx(&c, fused_kernel<8, bf16, kF32, true, true, kDeepPf, true, 2>, a));
  else if (h8) CUDA_CHECK(cudaLaunchKernelEx(&c, fused_kernel<8, bf16, kF32, true, true, 8, true, kNoclCtas<8>>, a));
  else CUDA_CHECK(cudaLaunchKernelEx(&c, fused_kernel<8, bf16, kF32, true, true, kPf>, a));
}

}  // namespace p400
}  // namespace
}  // namespace hy4
