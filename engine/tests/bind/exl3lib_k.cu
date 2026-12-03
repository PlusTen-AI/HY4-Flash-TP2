// exl3lib_k.cu — the EXL3 format policy of the expert library (kernels/expert/fmt_exl3.cuh, mul1 codebook) for
// engine/tests/lib_check.py (binding: tests/bind/exl3lib.cpp; no torch here): the calls every tree since common-1.3.1
// has — the activations' rotation (rot128), a warp's 128 output columns over the k chain (tile pairs loaded by
// load_tiles, plain or P2712-interleaved; Tile<K2>::dec into mma.m16n8k16 B fragments; the f16 MMA; finish_store's
// output rotation), and the reference decoders (state + mul1, dq4, dq2x2).
#include "kernels/expert/fmt_exl3.cuh"

namespace exl3t {
using namespace PLUS_NS::exl3;
using bf16 = PLUS_NS::bf16;

// xh [rows, K] fp16 = rot128 of x [rows, K] bf16 (grid rows × K/128, a warp each)
__global__ void k_rot(const bf16* x, const half* suh, int K, half* xh) {
  const int r = blockIdx.x, k0 = blockIdx.y * 128, lane = threadIdx.x;
  uint32_t h[2];
  rot128(x + size_t(r) * K, suh, k0, lane, h);
  *reinterpret_cast<uint2*>(xh + size_t(r) * K + k0 + 4 * lane) = make_uint2(h[0], h[1]);
}

// y [16, N] = finish(xh[16, K] · W'): a warp a 128-column block (4 tile pairs a k tile). w: per k tile, N/32 pairs of
// 2 kW words; frag [K/16][N/16][32][4]: each tile's decoded B fragments (b0, b1)
template <int K2, bool IL, int OUT>
__global__ void k_gemm(const uint32_t* w, const half* xh, const half* svh, int K, int N, uint32_t* frag, void* y) {
  using TL = Tile<K2>;
  constexpr int kW = TL::kW;
  __shared__ float ys[16][128];
  const int lane = threadIdx.x, cb = blockIdx.x, g = lane / 4, t = lane % 4, NP = N / 32;
  float acc[8][2][4] = {};
  for (int kt = 0; kt < K / 16; ++kt) {
    const half* x0 = xh + size_t(g) * K + kt * 16 + 2 * t;
    const half* x1 = x0 + size_t(8) * K;
    const uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(x0), *reinterpret_cast<const uint32_t*>(x1),
                           *reinterpret_cast<const uint32_t*>(x0 + 8), *reinterpret_cast<const uint32_t*>(x1 + 8)};
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) {
      const int cp = cb * 4 + pp;
      uint32_t wd[2];
      load_tiles<K2, IL, 2>(w + (size_t(kt) * NP + cp) * 2 * kW, 0, lane, wd);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        uint32_t b0[2], b1[2];
        TL::dec(wd[m], lane, b0, b1);
        uint32_t* f = frag + ((size_t(kt) * (N / 16) + 2 * cp + m) * 32 + lane) * 4;
        f[0] = b0[0], f[1] = b0[1], f[2] = b1[0], f[3] = b1[1];
        mma(acc[2 * pp + m][0], a, b0);
        mma(acc[2 * pp + m][1], a, b1);
      }
    }
  }
#pragma unroll
  for (int ct = 0; ct < 8; ++ct)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = ct * 16 + h * 8 + 2 * t;
      ys[g][c] = acc[ct][h][0], ys[g][c + 1] = acc[ct][h][1], ys[g + 8][c] = acc[ct][h][2], ys[g + 8][c + 1] = acc[ct][h][3];
    }
  __syncwarp();
  for (int r = 0; r < 16; ++r) {
    float v[4] = {ys[r][4 * lane], ys[r][4 * lane + 1], ys[r][4 * lane + 2], ys[r][4 * lane + 3]};
    const int col = cb * 128 + 4 * lane;
    finish_store<OUT>(v, lane, svh, col, y, size_t(r) * N + col);
  }
}

// the reference decoders of one tile (8K words) a block of 64 threads: out [tiles, 256] fp16 bits by ring position;
// form 0 state + mul1, 1 dq4, 2 dq2x2
template <int K>
__global__ void k_ref(const uint32_t* tiles, int form, uint16_t* out) {
  const uint32_t* tile = tiles + size_t(blockIdx.x) * 8 * K;
  uint16_t* o = out + size_t(blockIdx.x) * 256;
  const int p = 4 * threadIdx.x;
  half2 d01, d23;
  if (form == 0) {
    for (int j = 0; j < 4; ++j) o[p + j] = __half_as_ushort(mul1(state<K>(tile, p + j)));
    return;
  }
  if (form == 1) dq4<K>(tile, p, d01, d23);
  else dq2x2<K>(tile, p, d01, d23);
  o[p] = __half_as_ushort(__low2half(d01)), o[p + 1] = __half_as_ushort(__high2half(d01));
  o[p + 2] = __half_as_ushort(__low2half(d23)), o[p + 3] = __half_as_ushort(__high2half(d23));
}

void rot(const void* x, const void* suh, int rows, int K, void* xh, cudaStream_t s) {
  k_rot<<<dim3(rows, K / 128), 32, 0, s>>>(static_cast<const bf16*>(x), static_cast<const half*>(suh), K,
                                           static_cast<half*>(xh));
}

template <int K2>
void gemm_k(bool il, bool f32, const uint32_t* w, const half* xh, const half* svh, int K, int N, uint32_t* frag, void* y,
            cudaStream_t s) {
  const dim3 grid(N / 128);
  if (il && f32) k_gemm<K2, true, kF32><<<grid, 32, 0, s>>>(w, xh, svh, K, N, frag, y);
  else if (il) k_gemm<K2, true, kBF16><<<grid, 32, 0, s>>>(w, xh, svh, K, N, frag, y);
  else if (f32) k_gemm<K2, false, kF32><<<grid, 32, 0, s>>>(w, xh, svh, K, N, frag, y);
  else k_gemm<K2, false, kBF16><<<grid, 32, 0, s>>>(w, xh, svh, K, N, frag, y);
}
// k2 = 2·K: 6 (K 3), 7 (K 3.5), 8 (K 4); words a tile (Tile<K2>::kW)
int words(int k2) { return k2 == 6 ? Tile<6>::kW : k2 == 7 ? Tile<7>::kW : Tile<8>::kW; }
void gemm(int k2, bool il, bool f32, const uint32_t* w, const void* xh, const void* svh, int K, int N, uint32_t* frag,
          void* y, cudaStream_t s) {
  const half* h = static_cast<const half*>(xh);
  const half* v = static_cast<const half*>(svh);
  if (k2 == 6) gemm_k<6>(il, f32, w, h, v, K, N, frag, y, s);
  else if (k2 == 7) gemm_k<7>(il, f32, w, h, v, K, N, frag, y, s);
  else gemm_k<8>(il, f32, w, h, v, K, N, frag, y, s);
}
// integer K 3 / 4
void ref(int K, const uint32_t* tiles, int n, int form, uint16_t* out, cudaStream_t s) {
  if (K == 3) k_ref<3><<<n, 64, 0, s>>>(tiles, form, out);
  else k_ref<4><<<n, 64, 0, s>>>(tiles, form, out);
}

}  // namespace exl3t
