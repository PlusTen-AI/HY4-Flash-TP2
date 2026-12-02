// proj.cu — Engram key/value projection of one rank (contract: engram.h "Projection"): P = bf16(X · Wᵀ + bias) with
// X bf16 [T, 768], W fp16 [15360, 768]. Exact products: each fp16 weight pair is split in registers into bf16 hi + lo
// (hi = bf16(w), lo = bf16(w − hi), both exact), and every k16 step issues the hi MMA then the lo MMA into the same fp32
// accumulator, k ascending. CTA tile 64 rows × 128 outputs, 4 warps (2 × 2, 32 × 64 each), 3-stage cp.async ring of
// k32 slabs; rows past T are zero-filled and never stored. A row's chain is the same for every T.
#include <algorithm>
#include <vector>

#include "core/log.h"
#include "kernels/engram/engram.h"
#include "model/patches.h"

namespace hy4 {
namespace {

constexpr int BM = 64, BN = 128, BK = 32, ST = 3, LD = BK + 8;  // LD: 80-byte smem rows (ldmatrix without conflicts)
constexpr int KK = kEngramRankK, NN = kEngramProjN;
static_assert(KK % BK == 0 && NN % BN == 0, "shape");

__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* smem) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// fp16 pair → bf16 hi pair + bf16 lo pair (hi + lo == w exactly)
__device__ __forceinline__ void split(uint32_t w, uint32_t& hi, uint32_t& lo) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
  const __nv_bfloat162 h = __floats2bfloat162_rn(f.x, f.y);
  const float2 hf = __bfloat1622float2(h);
  const __nv_bfloat162 l = __floats2bfloat162_rn(f.x - hf.x, f.y - hf.y);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = *reinterpret_cast<const uint32_t*>(&l);
}

__global__ void __launch_bounds__(128) k_proj(const bf16* __restrict__ X, const half* __restrict__ W,
                                              const half* __restrict__ bias, int T, bf16* __restrict__ P) {
  __shared__ __align__(16) uint16_t sa[ST][BM * LD];
  __shared__ __align__(16) uint16_t sb[ST][BN * LD];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  auto load = [&](int stage, int kb) {
    const int k0 = kb * BK;
#pragma unroll
    for (int i = 0; i < 2; i++) {  // A: 64 rows × 4 chunks of 16 B
      const int c = tid + i * 128, r = c >> 2, kc = (c & 3) * 8;
      const bool ok = m0 + r < T;
      cp16(&sa[stage][r * LD + kc], X + size_t(ok ? m0 + r : 0) * KK + k0 + kc, ok);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {  // B: 128 rows × 4 chunks
      const int c = tid + i * 128, r = c >> 2, kc = (c & 3) * 8;
      cp16(&sb[stage][r * LD + kc], W + size_t(n0 + r) * KK + k0 + kc, true);
    }
  };
  float acc[2][8][4];
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 8; b++)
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
    const uint16_t* A = sa[kb % ST];
    const uint16_t* Bs = sb[kb % ST];
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
        ldsm4(af[mi], A + (wm * 32 + mi * 16 + (lane & 15)) * LD + ks + (lane >> 4) * 8);
      uint32_t bh[8][2], bl[8][2];
#pragma unroll
      for (int np = 0; np < 4; np++) {  // two n8 tiles per ldmatrix.x4
        uint32_t r[4];
        ldsm4(r, Bs + (wn * 64 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + ks + ((lane >> 3) & 1) * 8);
        split(r[0], bh[2 * np][0], bl[2 * np][0]);
        split(r[1], bh[2 * np][1], bl[2 * np][1]);
        split(r[2], bh[2 * np + 1][0], bl[2 * np + 1][0]);
        split(r[3], bh[2 * np + 1][1], bl[2 * np + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
          mma(acc[mi][ni], af[mi], bh[ni][0], bh[ni][1]);
          mma(acc[mi][ni], af[mi], bl[ni][0], bl[ni][1]);
        }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int mi = 0; mi < 2; mi++)
#pragma unroll
    for (int ni = 0; ni < 8; ni++) {
      const int n = n0 + wn * 64 + ni * 8 + tq * 2;
      const float b0 = bias ? __half2float(bias[n]) : 0.f, b1 = bias ? __half2float(bias[n + 1]) : 0.f;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int m = m0 + wm * 32 + mi * 16 + g + hh * 8;
        if (m >= T) continue;
        float y0 = acc[mi][ni][2 * hh], y1 = acc[mi][ni][2 * hh + 1];
        if (bias) y0 = __fadd_rn(y0, b0), y1 = __fadd_rn(y1, b1);
        *reinterpret_cast<__nv_bfloat162*>(P + size_t(m) * NN + n) = __floats2bfloat162_rn(y0, y1);
      }
    }
}

#include "kernels/engram/p245_engram_proj128.cuh"
const patch::Id kP245 = patch::engram_proj128;  // P2800
}  // namespace

EngramProj engram_proj_make(const uint16_t* key_w, const uint16_t* val_w, const uint16_t* key_b, const uint16_t* val_b,
                            int rank) {
  if (rank != 0 && rank != 1) qlog::fail("engram", "rank %d", rank);
  EngramProj p;
  std::vector<uint16_t> w(size_t(NN) * KK);
  const int full = 2 * KK, c0 = rank * KK;
  for (int n = 0; n < NN; n++) {
    const uint16_t* src = n < 4 * kHidden ? key_w + size_t(n) * full : val_w + size_t(n - 4 * kHidden) * full;
    std::copy(src + c0, src + c0 + KK, w.begin() + size_t(n) * KK);
  }
  CUDA_CHECK(cudaMalloc(&p.w, w.size() * 2));
  CUDA_CHECK(cudaMemcpy(p.w, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
  if (rank == 0) {
    CUDA_CHECK(cudaMalloc(&p.bias, NN * 2));
    CUDA_CHECK(cudaMemcpy(p.bias, key_b, 4 * kHidden * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.bias + 4 * kHidden, val_b, kHidden * 2, cudaMemcpyHostToDevice));
  }
  return p;
}
void engram_proj_free(EngramProj& p) {
  cudaFree(p.w);
  if (p.bias) cudaFree(p.bias);
  p = EngramProj{};
}

void engram_proj(const EngramProj& p, const bf16* X, int T, bf16* P, cudaStream_t s) {
  if (T <= 0) return;
  if (T > 64 && patch::on(kP245)) {
    p245::run(p.w, p.bias, X, T, P, s);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  k_proj<<<dim3(NN / BN, cdiv(T, BM)), 128, 0, s>>>(X, p.w, p.bias, T, P);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy4
