// p545_tk.cuh — P1312 exl3_mid_tk (included by exl3.cu after p543_fr.cuh): P1309's tiled 128-row kernel split by the
// shape's k groups. The tiled kernel (exl3_tiled.cuh) runs a column block's whole k range in one CTA, so a wide shape
// at 17 … 128 rows has out / 128 CTAs — 1.33 waves of one CTA an SM (gate_swa) or a third of the SMs' slots (o_swa).
// Here CTA (column block nb, group s, 128-row block) runs only group s's k chunks — the tiled kernel's loads, ldmatrix
// A fragments, lane_frag B fragments and MMA chain from +0 over the group's k16 tiles ascending, i.e. the chain the
// tiled kernel folds as G_s — and stores G_s's fp32 rows to ws; P1301's finish_kernel sums v = G0, v += G1, … and
// finishes. Same chain, same sums: same bits. Needs groups of whole 64-k chunks (Tg % 4 == 0).
#pragma once

namespace hy4 {
namespace {
namespace tk {

using tiled::BK;
using tiled::BM;
using tiled::KT;
using tiled::Lay;
using tiled::NTH;
using tiled::ST;
using tiled::cp16;
using tiled::cp_commit;
using tiled::cp_wait;
using tiled::ldsm4;

struct KArgs {
  const half* xh;     // [M, in]
  const uint32_t* t;  // trellis words
  float* z;           // partials [S][M][out]
  int M, in, out, S, Tg;
  long long ks, bs;
};

template <int K>
__device__ __forceinline__ void cta(const KArgs& a, int bx) {
  using C = Lay<K>;
  constexpr int TW = C::TW, LW = lane_words<K>(), CH = 8 * TW / 4;
  extern __shared__ __align__(128) unsigned char sm[];
  const int S = a.S, s = bx % S, nb = bx / S, m0 = blockIdx.y * BM;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, wm = warp >> 2, wn = warp & 3;
  const int nkc = a.Tg / KT, c0 = s * nkc;  // this group's 64-k chunks
  const size_t kstride = size_t(a.ks);
  const uint32_t* tb = a.t + size_t(nb) * a.bs;

  auto load = [&](int c, int slot) {  // chunk c0 + c
    unsigned char* st = sm + slot * C::STAGE;
    const int kc = c0 + c;
    for (int idx = threadIdx.x; idx < BM * 8; idx += NTH) {
      const int r = idx >> 3, ch = idx & 7, row = min(m0 + r, a.M - 1);  // rows past M: computed, dropped
      cp16(st + r * 128 + ((ch ^ (r & 7)) << 4), a.xh + size_t(row) * a.in + kc * BK + ch * 8);
    }
    unsigned char* sb = st + C::A_ST;
    for (int idx = threadIdx.x; idx < KT * CH; idx += NTH) {
      const int kk = idx / CH, p = idx % CH;
      cp16(sb + (kk * 8 * TW + p * 4) * 4, tb + size_t(kc * KT + kk) * kstride + p * 4);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;

#pragma unroll
  for (int c = 0; c < ST - 1; ++c) {
    if (c < nkc) load(c, c);
    cp_commit();
  }
#pragma unroll 1
  for (int c = 0; c < nkc; ++c) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (c + ST - 1 < nkc) load(c + ST - 1, (c + ST - 1) % ST);
    cp_commit();
    const unsigned char* st = sm + (c % ST) * C::STAGE;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(st + C::A_ST);
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
      uint32_t b[4][2];
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        uint32_t w[LW];
        lane_load<K>(sb + (kk * 8 + wn * 2 + jt) * TW, lane, w);
        lane_frag<K>(w, lane, b[2 * jt], b[2 * jt + 1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t af[4];
        const int r = wm * 64 + i * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
        ldsm4(af, st + r * 128 + ((ch ^ (r & 7)) << 4));
#pragma unroll
        for (int n = 0; n < 4; ++n) mma(acc[i][n], af, b[n]);
      }
    }
  }
  cp_wait<0>();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int row = m0 + wm * 64 + i * 16 + g, col = nb * 128 + wn * 32 + n * 8 + 2 * t4;
      float* Z = a.z + (size_t(s) * a.M + row) * a.out + col;
      if (row < a.M) *reinterpret_cast<float2*>(Z) = make_float2(acc[i][n][0], acc[i][n][1]);
      if (row + 8 < a.M) *reinterpret_cast<float2*>(Z + 8 * a.out) = make_float2(acc[i][n][2], acc[i][n][3]);
    }
}

template <int K>
__global__ void __launch_bounds__(NTH, 1) kernel(KArgs a) {
  cta<K>(a, int(blockIdx.x));
}
// P1311 pairs: matrix 0's CTAs, then matrix 1's (grid y: 128-row blocks)
template <int K>
__global__ void __launch_bounds__(NTH, 1) kernel2(KArgs a0, KArgs a1, int n0) {
  if (int(blockIdx.x) < n0) cta<K>(a0, int(blockIdx.x));
  else cta<K>(a1, int(blockIdx.x) - n0);
}
// exl3_rotate's rotate_kernel for the two matrices of a pair (blockIdx.z: which; the same x and in)
template <class XT>
__global__ void __launch_bounds__(128) rot2(const XT* x, int ldx, const half* su0, half* xh0, const half* su1, half* xh1,
                                            int in) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (blk * 128 >= in) return;
  half* xh = blockIdx.z ? xh1 : xh0;
  uint32_t h[2];
  rot128(x + size_t(row) * ldx, blockIdx.z ? su1 : su0, blk * 128, lane, h);
  *reinterpret_cast<uint2*>(xh + size_t(row) * in + blk * 128 + 4 * lane) = make_uint2(h[0], h[1]);
}

bool fits(const Exl3Mat& w) {
  const int S = exl3_split(w.in, w.out);
  return S > 1 && (w.in / 16 / S) % KT == 0;
}

void init() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto set = [](auto f, int b) { CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, b)); };
    set(kernel<4>, Lay<4>::SMEM), set(kernel<5>, Lay<5>::SMEM), set(kernel<6>, Lay<6>::SMEM);
    set(kernel<7>, Lay<7>::SMEM), set(kernel<8>, Lay<8>::SMEM);
    set(kernel2<4>, Lay<4>::SMEM), set(kernel2<5>, Lay<5>::SMEM), set(kernel2<6>, Lay<6>::SMEM);
    set(kernel2<7>, Lay<7>::SMEM), set(kernel2<8>, Lay<8>::SMEM);
  });
}

KArgs prep(const Exl3Mat& w, const half* xh, int M, float* z) {
  const int S = exl3_split(w.in, w.out);
  KArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), z, M, w.in, w.out, S, w.in / 16 / S, 0, 0};
  strides(w, a.ks, a.bs);
  return a;
}
template <int K>
void gemm(const KArgs& a, cudaStream_t st) {
  init();
  kernel<K><<<dim3(a.out / 128 * a.S, cdiv(a.M, BM)), NTH, Lay<K>::SMEM, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}
// P1311 pair (a0.in == a1.in): both rotations in one launch, both GEMMs in one grid
template <int K>
void launch2(const Exl3Mat& w0, const Exl3Mat& w1, const bf16* x, int ldx, const KArgs& a0, const KArgs& a1,
             cudaStream_t st) {
  init();
  rot2<bf16><<<dim3(cdiv(w0.in / 128, 4), a0.M, 2), 128, 0, st>>>(x, ldx, w0.suh, const_cast<half*>(a0.xh), w1.suh,
                                                                   const_cast<half*>(a1.xh), w0.in);
  CUDA_CHECK(cudaGetLastError());
  const int n0 = a0.out / 128 * a0.S, n1 = a1.out / 128 * a1.S;
  kernel2<K><<<dim3(n0 + n1, cdiv(a0.M, BM)), NTH, Lay<K>::SMEM, st>>>(a0, a1, n0);
  CUDA_CHECK(cudaGetLastError());
}

// ws: xh [M, in] fp16 (mid::xf_bytes), then the partials
template <int K, class XT>
KArgs run_gemm(const Exl3Mat& w, const XT* x, int M, int ldx, cudaStream_t st, void* ws) {
  half* xh = static_cast<half*>(ws);
  rotate(w, x, M, ldx, xh, st);
  const KArgs a = prep(w, xh, M, reinterpret_cast<float*>(static_cast<char*>(ws) + mid::xf_bytes(w, M)));
  gemm<K>(a, st);
  return a;
}
template <int K, class XT, int OUT>
void run(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  const KArgs a = run_gemm<K, XT>(w, x, M, ldx, st, ws);
  const fr::A1 f{nullptr, nullptr, w.svh, nullptr, a.z, 0, M, 0, 0, 0, w.out, a.S, 0, 0, 0};
  fr::finish<OUT>(f, y, st);
}

}  // namespace tk
}  // namespace
}  // namespace hy4
