// k57_probe.cu — (diagnostic, k57 worker) where the EXL3 decode-size kernel's time goes at K 7 vs K 8: the H8 stream
// loop of kernels/exl3 fused_kernel (PF tiles ahead, one coalesced vector load a tile, words by shuffle) with parts cut:
// mode 0 full (tile_words + lane_frag + 2 MMA, A = zeros), 1 loads + tile_words (words XORed), 2 loads only.
#include <cuda_fp16.h>

#include "kernels/exl3/exl3_common.cuh"

namespace {
using namespace hy4::exl3;

template <int K, int MODE, int PF>
__global__ void __launch_bounds__(256, 5) probe(const uint32_t* t, float* out, int T, long long ks, long long bs, int S) {
  constexpr int LW = lane_words<K>(), TW = 8 * K, VW = Vec<K>::VW;
  const int s = int(blockIdx.x) % S, nb = int(blockIdx.x) / S, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t* tp = t + size_t(s * T) * size_t(ks) + size_t(nb) * bs + size_t(warp) * TW;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) tile_vload<K>(tp + d * size_t(ks), lane, buf[d]);
  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t x = 0u;
  const uint32_t af[4] = {0u, 0u, 0u, 0u};
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        if constexpr (MODE == 2) {
#pragma unroll
          for (int v = 0; v < VW; ++v) x ^= buf[d][v];
          if (i + PF < T) tile_vload<K>(tp + (i + PF) * size_t(ks), lane, buf[d]);
        } else {
          uint32_t w[LW];
          tile_words<K>(buf[d], lane, w);
          if (i + PF < T) tile_vload<K>(tp + (i + PF) * size_t(ks), lane, buf[d]);
          if constexpr (MODE == 1) {
#pragma unroll
            for (int q = 0; q < LW; ++q) x ^= w[q];
          } else {
            uint32_t b0[2], b1[2];
            lane_frag<K>(w, lane, b0, b1);
            mma(acc0, af, b0);
            mma(acc1, af, b1);
          }
        }
      }
    }
  }
  out[blockIdx.x * 256 + threadIdx.x] = acc0[0] + acc0[1] + acc0[2] + acc0[3] + acc1[0] + acc1[1] + acc1[2] + acc1[3] +
                                        float(x & 1u);
}

// mode 3: loads only, each warp two adjacent tiles a request (v4: 16 B a lane, 2 · 32K B), the CTA 16 tiles (two
// column blocks) a k tile — the same bytes in half the requests
template <int K, int PF>
__global__ void __launch_bounds__(256, 5) probe2(const uint32_t* t, float* out, int T, long long ks, long long bs, int S) {
  constexpr int TW = 8 * K, ACT = 2 * TW / 4;  // lanes that load 16 B
  const int s = int(blockIdx.x) % S, nb = int(blockIdx.x) / S, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t* tp = t + size_t(s * T) * size_t(ks) + size_t(nb) * 2 * bs + size_t(warp) * 2 * TW;
  uint4 buf[PF];
  auto ld = [&](const uint32_t* p, uint4& r) {
    r = make_uint4(0u, 0u, 0u, 0u);
    if (ACT >= 32 || lane < ACT)
      asm("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];\n"
          : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p + 4 * lane));
  };
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) ld(tp + d * size_t(ks), buf[d]);
  uint32_t x = 0u;
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        x ^= buf[d].x ^ buf[d].y ^ buf[d].z ^ buf[d].w;
        if (i + PF < T) ld(tp + (i + PF) * size_t(ks), buf[d]);
      }
    }
  }
  out[blockIdx.x * 256 + threadIdx.x] = float(x & 1u);
}

}  // namespace

// µs per call: `calls` back-to-back launches over the weight copies (in, out, K: the stored layout), median of runs
template <int K, int MODE, int PF>
static void launch(const uint32_t* t, float* out, int in, int nout, int S, cudaStream_t st) {
  const int T = in / 16 / S;
  const long long ks = (nout / 16) * 8LL * K, bs = 8 * 8LL * K;
  if constexpr (MODE == 3) probe2<K, PF><<<nout / 256 * S, 256, 0, st>>>(t, out, T, ks, bs, S);
  else probe<K, MODE, PF><<<nout / 128 * S, 256, 0, st>>>(t, out, T, ks, bs, S);
}
void k57_probe_launch(const void* t, float* out, int in, int nout, int K, int mode, int pf, int S, cudaStream_t st) {
  const auto* p = static_cast<const uint32_t*>(t);
#define L(k, m, f) \
  if (K == k && mode == m && pf == f) return launch<k, m, f>(p, out, in, nout, S, st);
  L(7, 0, 8) L(7, 1, 8) L(7, 2, 8) L(8, 0, 8) L(8, 1, 8) L(8, 2, 8) L(7, 0, 12) L(7, 2, 12) L(8, 0, 12) L(8, 2, 12)
  L(7, 3, 4) L(7, 3, 8) L(8, 3, 4) L(8, 3, 8) L(7, 2, 4) L(8, 2, 4)
#undef L
}
