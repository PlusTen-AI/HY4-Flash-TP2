// p543_fr.cuh — P1310 exl3_mid_fr and P1311 exl3_mid_pair (included by exl3.cu after p540_mid.cuh): P1309's mid kernel
// (decode-step calls of 17 … 128 rows whose mid_variant is the mid kernel: the narrow outputs) with the rotation in
// the CTA's prologue instead of rot_kernel + an ordinary launch — one launch less, and the weight prefetch before
// griddepcontrol.wait (P1300's form) under the previous kernel:
//   CTA (column block nb, row block rb, group s) requests its first PF k tiles, waits, rotates its rows' k range
//   [s·T·16, (s+1)·T·16) into shared memory as the A fragments [k tile][row tile][32 lanes] (the fused kernel's
//   prologue, rows past M zeros), then runs P1309's chain with every fragment resident (no ring, no barrier in the loop)
//   and stores the group's partial rows; the finish sums them. The same rot128 values, fragments, chains and sums as
//   P1309 / the base: same bits.
// P1311 (exl3.cu mid_pair / mid_one): the calls model.cc makes through exl3_linear2 / _silu / _round / _acc_bf16
// (P1305 / P1306's API, there M ≤ 16) at 17 … 128 rows of the mid kernel's / P1312's shapes: a pair as one grid (matrix
// 0's CTAs, then matrix 1's — this file's k2, p540_mid.cuh's k2 after one rotation launch, or p545_tk.cuh's kernel2)
// and P1305's finish kernels (fin2 / fin1: the base sums, silu_mul / f32_round_bf16 / f32_to_bf16 folded in) — same
// bits. P1310 is used at ≤ 32 rows only (exl3.cu use_fr: measured slower above).
#pragma once

namespace hy4 {
namespace {
namespace fr {

using mid::MTX;
using mid::NTH;
using mid::NW;
constexpr int kMaxSmem = 96 * 1024, PF = 8, MB = 2;

struct A1 {  // one matrix of a call
  const uint32_t* t;
  const half* suh;
  const half* svh;
  const void* x;
  float* z;  // partials [S][M][out]
  int ldx, M, mt, mtc, RB, out, S, T;
  long long ks, bs;
};

template <int K, class XT>
__device__ __forceinline__ void cta(const A1& a, int bx) {
  constexpr int VW = Vec<K>::VW, LW = lane_words<K>(), TW = 8 * K;
  extern __shared__ uint4 sm[];
  const int S = a.S, T = a.T, s = bx % S, rb = bx / S % a.RB, nb = bx / S / a.RB;
  const int t0 = rb * a.mtc, mt = min(a.mtc, a.mt - t0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int kbeg = s * T * 16, kend = kbeg + T * 16;
  const size_t kstride = size_t(a.ks);

  const uint32_t* tp = a.t + size_t(s * T) * kstride + size_t(nb) * a.bs + size_t(warp) * TW;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) tile_vload<K>(tp + d * kstride, lane, buf[d]);
  pdl_wait();

  {  // xh of rows t0·16 … over [kbeg, kend) as A fragments (the fused kernel's prologue, mt row tiles)
    uint32_t* A = reinterpret_cast<uint32_t*>(sm);
    const int b0 = kbeg / 128, nbk = (kend + 127) / 128 - b0;
    for (int u = warp; u < mt * 16 * nbk; u += NW) {
      const int r = u / nbk, k0 = (b0 + u % nbk) * 128, k = k0 + 4 * lane, row = t0 * 16 + r;
      uint32_t h[2] = {0u, 0u};
      if (row < a.M) rot128(static_cast<const XT*>(a.x) + size_t(row) * a.ldx, a.suh, k0, lane, h);
      if (k >= kbeg && k < kend) {
        const int kl = k - kbeg, kt = kl >> 4, kk = kl & 15, rr = r & 15;
        const int ln = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
        uint32_t* f = A + (size_t(kt) * mt + (r >> 4)) * 128;
        f[ln * 4 + reg] = h[0];
        f[(ln + 1) * 4 + reg] = h[1];
      }
    }
  }
  __syncthreads();

  float acc[MTX][2][4];
#pragma unroll
  for (int r = 0; r < MTX; ++r)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[r][0][e] = 0.f, acc[r][1][e] = 0.f;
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
        const uint4* Ap = sm + size_t(i) * mt * 32 + lane;
#pragma unroll
        for (int r = 0; r < MTX; ++r)
          if (r < mt) {
            const uint4 av = Ap[r * 32];
            const uint32_t af[4] = {av.x, av.y, av.z, av.w};
            mma(acc[r][0], af, b0);
            mma(acc[r][1], af, b1);
          }
      }
    }
  }
  pdl_launch();
#pragma unroll
  for (int r = 0; r < MTX; ++r)  // this group's partial rows
    if (r < mt) {
      const int m = (t0 + r) * 16 + g;
      float* Zp = a.z + (size_t(s) * a.M + m) * a.out + nb * 128 + warp * 16 + 2 * t4;
      if (m < a.M) {
        *reinterpret_cast<float2*>(Zp) = make_float2(acc[r][0][0], acc[r][0][1]);
        *reinterpret_cast<float2*>(Zp + 8) = make_float2(acc[r][1][0], acc[r][1][1]);
      }
      if (m + 8 < a.M) {
        *reinterpret_cast<float2*>(Zp + 8 * a.out) = make_float2(acc[r][0][2], acc[r][0][3]);
        *reinterpret_cast<float2*>(Zp + 8 * a.out + 8) = make_float2(acc[r][1][2], acc[r][1][3]);
      }
    }
}

template <int K, class XT>
__global__ void __launch_bounds__(NTH, MB) k1(A1 a) {
  cta<K, XT>(a, int(blockIdx.x));
}
template <int K, class XT>
__global__ void __launch_bounds__(NTH, MB) k2(A1 a0, A1 a1, int n0) {
  if (int(blockIdx.x) < n0) cta<K, XT>(a0, int(blockIdx.x));
  else cta<K, XT>(a1, int(blockIdx.x) - n0);
}

int ctas(const A1& a) { return a.out / 128 * a.RB * a.S; }
size_t smem(const A1& a) { return size_t(a.T) * a.mtc * 512; }

// A1 of a call, or mtc 0 when this path does not take it (not the mid kernel's shape / M, or the group's fragments
// would not fit); ncta: the grid's other CTAs (a pair's other matrix) for the row-block choice
template <class XT>
A1 make(const Exl3Mat& w, const XT* x, int M, int ldx, float* z, int ncta_other = 0) {
  A1 a{};
  const int S = exl3_split(w.in, w.out), T = w.in / 16 / S, mt = cdiv(M, 16);
  if (!mid::fits(w, M) || T * 512 > kMaxSmem) return a;
  long long ks, bs;
  strides(w, ks, bs);
  const int lim = std::min(MTX, kMaxSmem / (T * 512));
  int mtc = std::min(mid::block_tiles(w.out / 128 * S + ncta_other, mt), lim);
  a = A1{reinterpret_cast<const uint32_t*>(w.trellis), w.suh, w.svh, x, z, ldx, M, mt, mtc, cdiv(mt, mtc), w.out, S, T,
         ks, bs};
  return a;
}

template <class F>
void set_smem(F* f) {
  CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem));
}
template <int K>
void init_k() {
  set_smem(k1<K, bf16>), set_smem(k1<K, float>), set_smem(k2<K, bf16>);
}
void init() {
  static std::once_flag once;
  std::call_once(once, [] { init_k<4>(), init_k<5>(), init_k<6>(), init_k<7>(), init_k<8>(); });
}

cudaLaunchConfig_t cfg(int grid, size_t sm, cudaStream_t st, cudaLaunchAttribute* at, bool pdl) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(grid);
  c.blockDim = dim3(NTH);
  c.dynamicSmemBytes = sm;
  c.stream = st;
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at;
  c.numAttrs = pdl ? 1 : 0;
  return c;
}

template <int K, class XT>
void launch1(const A1& a, cudaStream_t st) {
  init();
  cudaLaunchAttribute at[1];
  const cudaLaunchConfig_t c = cfg(ctas(a), smem(a), st, at, patch::on(patch::exl3_pdl));
  CUDA_CHECK(cudaLaunchKernelEx(&c, k1<K, XT>, a));
}
template <int K>
void launch2(const A1& a0, const A1& a1, cudaStream_t st) {
  init();
  cudaLaunchAttribute at[1];
  const cudaLaunchConfig_t c =
      cfg(ctas(a0) + ctas(a1), std::max(smem(a0), smem(a1)), st, at, patch::on(patch::exl3_pdl));
  CUDA_CHECK(cudaLaunchKernelEx(&c, k2<K, bf16>, a0, a1, ctas(a0)));
}

// the base finish (finish_kernel<OUT, S>, P1303 form) of a P1310 call
template <int OUT>
void finish(const A1& a, void* y, cudaStream_t st) {
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t f = p400::pdl_cfg(dim3(a.out / 128, cdiv(a.M, 4)), 128, 0, st, at);
  const int S = a.S;
  if (S == 2) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 2>, a.z, a.svh, y, a.M, a.out, S));
  else if (S == 3) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 3>, a.z, a.svh, y, a.M, a.out, S));
  else if (S == 4) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 4>, a.z, a.svh, y, a.M, a.out, S));
  else if (S == 6) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 6>, a.z, a.svh, y, a.M, a.out, S));
  else if (S == 8) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 8>, a.z, a.svh, y, a.M, a.out, S));
  else CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT>, a.z, a.svh, y, a.M, a.out, S));
}
// P1305 / P1306's finish kernels read an FArgs (z, svh, M, out, S)
FArgs fargs(const A1& a) {
  FArgs f{};
  f.svh = a.svh, f.M = a.M, f.out = a.out, f.S = a.S, f.z = a.z;
  return f;
}

}  // namespace fr
}  // namespace
}  // namespace hy4
