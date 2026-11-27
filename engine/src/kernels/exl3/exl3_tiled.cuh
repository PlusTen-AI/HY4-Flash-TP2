// exl3_tiled.cuh — large-M path of exl3_linear (included by exl3.cu): tiled GEMM over xh (exl3_rotate's output) and
// the trellis decoded in registers. Bitwise the fused kernel's outputs: the same MMA instruction with the same
// operands (A fragments by ldmatrix = the fused kernel's shared layout, B by lane_frag), per output the S groups'
// chains over ascending k16 tiles from +0, folded at the group boundaries as v = G0, v += G1, … — only the work
// placement differs. CTA = 128 rows × 128 columns (one Hadamard block), 8 warps of 64 rows × 32 columns, k chunks of
// 64 through a 3-stage cp.async ring (xh rows swizzled per 16 B, trellis tiles as stored).
// Tiling after ExLlamaV3 quant/exl3_gemm_inner.cuh (MIT, Copyright (c) 2025 Turboderp) and TensorFold
// exl3_prompt.cuh (Apache-2.0).
#pragma once
#include <mutex>

namespace hy4 {
namespace {
namespace tiled {

constexpr int BM = 128, BK = 64, KT = BK / 16, ST = 3, NTH = 256, PS = 132;

template <int K>
struct Lay {
  static constexpr int TW = 8 * K;                   // words a tile
  static constexpr int A_ST = BM * BK * 2;           // xh bytes a stage
  static constexpr int B_ST = KT * 8 * TW * 4;       // trellis bytes a stage (8 tiles × KT k tiles)
  static constexpr int STAGE = A_ST + B_ST;
  static constexpr int SMEM = ST * STAGE > BM * PS * 4 ? ST * STAGE : BM * PS * 4;
};

struct TArgs {
  const half* xh;     // [M, in]
  const uint32_t* t;  // trellis words
  const half* svh;
  void* y;
  int M, in, out, Tg;  // Tg = k tiles a group
  long long ks, bs;    // words between k tiles / between 128-column blocks (layout)
};

__device__ __forceinline__ void cp16(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

template <int K, int OUT, bool FOLD>
__global__ void __launch_bounds__(NTH, 1) kernel(TArgs a) {
  using C = Lay<K>;
  constexpr int TW = C::TW, LW = lane_words<K>(), CH = 8 * TW / 4;  // CH: 16-B pieces of a k tile's 8 tiles
  extern __shared__ __align__(128) unsigned char sm[];
  const int nb = blockIdx.x, m0 = blockIdx.y * BM;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, wm = warp >> 2, wn = warp & 3;
  const int nkc = a.in / BK;
  const size_t kstride = size_t(a.ks);
  const uint32_t* tb = a.t + size_t(nb) * a.bs;  // this column block's 8 tiles of a k tile are contiguous (either layout)

  auto load = [&](int c, int slot) {
    unsigned char* st = sm + slot * C::STAGE;
    for (int idx = threadIdx.x; idx < BM * 8; idx += NTH) {
      const int r = idx >> 3, ch = idx & 7, row = min(m0 + r, a.M - 1);  // rows past M: computed, dropped
      cp16(st + r * 128 + ((ch ^ (r & 7)) << 4), a.xh + size_t(row) * a.in + c * BK + ch * 8);
    }
    unsigned char* sb = st + C::A_ST;
    for (int idx = threadIdx.x; idx < KT * CH; idx += NTH) {
      const int kk = idx / CH, p = idx % CH;
      cp16(sb + (kk * 8 * TW + p * 4) * 4, tb + size_t(c * KT + kk) * kstride + p * 4);
    }
  };

  float acc[4][4][4], tot[FOLD ? 4 : 1][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[i][n][e] = 0.f;
        if constexpr (FOLD) tot[i][n][e] = 0.f;
      }

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < nkc) load(s, s);
    cp_commit();
  }
  int left = a.Tg, grp = 0;  // k tiles left in the current group, its index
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
      uint32_t b[4][2];  // n8 block 2·jt + h of this warp's 32 columns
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
      if constexpr (FOLD) {
        if (--left == 0) {  // group boundary: v = G0, then v += G_grp
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                tot[i][n][e] = grp ? __fadd_rn(tot[i][n][e], acc[i][n][e]) : acc[i][n][e];
                acc[i][n][e] = 0.f;
              }
          left = a.Tg;
          ++grp;
        }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const float* v = FOLD ? tot[FOLD ? i : 0][n] : acc[i][n];
      const int row = wm * 64 + i * 16 + g, col = wn * 32 + n * 8 + 2 * t4;
      *reinterpret_cast<float2*>(P + row * PS + col) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(P + (row + 8) * PS + col) = make_float2(v[2], v[3]);
    }
  __syncthreads();
  const int col = nb * 128 + 4 * lane;
  for (int r = warp; r < BM && m0 + r < a.M; r += NTH / 32) {
    const float4 u = *reinterpret_cast<const float4*>(P + r * PS + 4 * lane);
    float v[4] = {u.x, u.y, u.z, u.w};
    finish_store<OUT>(v, lane, a.svh, col, a.y, size_t(m0 + r) * a.out + col);
  }
}

template <int K, int OUT, bool FOLD>
void set_smem() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, FOLD>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
}
template <int K>
void init_k() {
  set_smem<K, kF32, false>(), set_smem<K, kF32, true>();
  set_smem<K, kBF16, false>(), set_smem<K, kBF16, true>();
  set_smem<K, kAcc, false>(), set_smem<K, kAcc, true>();
}
void init() {
  static std::once_flag once;
  std::call_once(once, [] { init_k<4>(), init_k<5>(), init_k<6>(), init_k<7>(), init_k<8>(); });
}

template <int K, int OUT>
void launch(const Exl3Mat& w, const half* xh, int M, void* y, cudaStream_t st) {
  init();
  const int S = exl3_split(w.in, w.out);
  TArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, w.in / 16 / S, 0, 0};
  strides(w, a.ks, a.bs);
  const dim3 grid(w.out / 128, cdiv(M, BM));
  if (S > 1) kernel<K, OUT, true><<<grid, NTH, Lay<K>::SMEM, st>>>(a);
  else kernel<K, OUT, false><<<grid, NTH, Lay<K>::SMEM, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tiled
}  // namespace
}  // namespace hy4
