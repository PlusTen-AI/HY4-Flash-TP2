// p245_engram_proj128.cuh — P2800 engram_proj128 (included by proj.cu inside its anonymous namespace): the projection at
// T > 64 with 128 × 128 CTA tiles (8 warps, 64 × 32 each: half the B splits a MMA of the base's 32 × 64 warp tiles) and
// the grid walked m-fastest — the CTAs in flight share one 128-row weight block (196 KB) while X (T · 1.5 KB) stays in
// L2, instead of every m row of CTAs sweeping the whole 23.6 MB weight (≈ L2 size) again from DRAM. Per output the
// same chain as k_proj: per k16 step (ascending) the hi MMA then the lo MMA into one fp32 accumulator, then + bias, one
// bf16 rounding → the same bits.
#pragma once

namespace p245 {

constexpr int BM = 128, BN = 128, ST = 3;
constexpr int kSmem = ST * (BM + BN) * LD * 2;  // 61440 B

__global__ void __launch_bounds__(256, 1) k_proj128(const bf16* __restrict__ X, const half* __restrict__ W,
                                                    const half* __restrict__ bias, int T, bf16* __restrict__ P) {
  extern __shared__ __align__(16) uint16_t sm[];
  uint16_t* sa = sm;                    // [ST][BM * LD]
  uint16_t* sb = sm + ST * BM * LD;     // [ST][BN * LD]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  auto load = [&](int stage, int kb) {
    const int k0 = kb * BK;
#pragma unroll
    for (int i = 0; i < 2; i++) {  // A: 128 rows × 4 chunks of 16 B
      const int c = tid + i * 256, r = c >> 2, kc = (c & 3) * 8;
      const bool ok = m0 + r < T;
      cp16(&sa[stage * BM * LD + r * LD + kc], X + size_t(ok ? m0 + r : 0) * KK + k0 + kc, ok);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {  // B: 128 rows × 4 chunks
      const int c = tid + i * 256, r = c >> 2, kc = (c & 3) * 8;
      cp16(&sb[stage * BN * LD + r * LD + kc], W + size_t(n0 + r) * KK + k0 + kc, true);
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int b = 0; b < 4; b++)
#pragma unroll
      for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
  constexpr int NKB = KK / BK;
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    load(s, s);
    asm volatile("cp.async.commit_group;\n" ::);
  }
  for (int kb = 0; kb < NKB; kb++) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
    __syncthreads();
    if (kb + ST - 1 < NKB) load((kb + ST - 1) % ST, kb + ST - 1);
    asm volatile("cp.async.commit_group;\n" ::);
    const uint16_t* A = sa + (kb % ST) * BM * LD;
    const uint16_t* Bs = sb + (kb % ST) * BN * LD;
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t bh[4][2], bl[4][2];
#pragma unroll
      for (int np = 0; np < 2; np++) {  // two n8 tiles per ldmatrix.x4
        uint32_t r[4];
        ldsm4(r, Bs + (wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + ks + ((lane >> 3) & 1) * 8);
        split(r[0], bh[2 * np][0], bl[2 * np][0]);
        split(r[1], bh[2 * np][1], bl[2 * np][1]);
        split(r[2], bh[2 * np + 1][0], bl[2 * np + 1][0]);
        split(r[3], bh[2 * np + 1][1], bl[2 * np + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        uint32_t af[4];
        ldsm4(af, A + (wm * 64 + mi * 16 + (lane & 15)) * LD + ks + (lane >> 4) * 8);
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
          mma(acc[mi][ni], af, bh[ni][0], bh[ni][1]);
          mma(acc[mi][ni], af, bl[ni][0], bl[ni][1]);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int mi = 0; mi < 4; mi++)
#pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      const int n = n0 + wn * 32 + ni * 8 + tq * 2;
      const float b0 = bias ? __half2float(bias[n]) : 0.f, b1 = bias ? __half2float(bias[n + 1]) : 0.f;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int m = m0 + wm * 64 + mi * 16 + g + hh * 8;
        if (m >= T) continue;
        float y0 = acc[mi][ni][2 * hh], y1 = acc[mi][ni][2 * hh + 1];
        if (bias) y0 = __fadd_rn(y0, b0), y1 = __fadd_rn(y1, b1);
        *reinterpret_cast<__nv_bfloat162*>(P + size_t(m) * NN + n) = __floats2bfloat162_rn(y0, y1);
      }
    }
}

inline void run(const half* w, const half* bias, const bf16* X, int T, bf16* P, cudaStream_t s) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_proj128, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    attr = true;
  }
  k_proj128<<<dim3(cdiv(T, BM), NN / BN), 256, kSmem, s>>>(X, w, bias, T, P);
}

}  // namespace p245
