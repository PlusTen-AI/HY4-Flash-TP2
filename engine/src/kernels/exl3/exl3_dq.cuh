// exl3_dq.cuh — EXL3 (mul1 codebook, integer K) weight decode helpers shared by kernels/exl3 and kernels/moe.
// Ported from ExLlamaV3 (dev @ 2d79ab5, MIT, Copyright (c) 2025 Turboderp): exllamav3_ext/quant/codebook.cuh
// (decode_3inst<2>, decode_mul1_product_2) and quant/exl3_dq.cuh (dq, dq2, dq4). Bit-exact with tools/ref/exl3_ref.py.
//
// A 16×16 tile is 256·K bits (8K uint32: the stored int16 pairs read as little-endian uint32), a tail-biting ring read
// MSB-first; ring position p's 16-bit state is the window ending at bit (p+1)·K. Position p = 8t + j belongs to lane t
// of an mma.m16n8k16 B fragment (tensor_core_perm): j 0..3 → rows (t%4)·2 + {0,1,8,9} at column t/4, j 4..7 → the same
// rows at column t/4 + 8. Tile row = k (input), column = n (output).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace hy4::exl3 {

// mul1 value of a 16-bit state: h = 1024 + bytesum(state · 0x83DCD12D) as fp16 (0x6400 + sum), one fp16 FMA
__device__ __forceinline__ half mul1(uint32_t state) {
  const uint32_t x = state * 0x83DCD12Du;
  const uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);
  return __hfma(__ushort_as_half((unsigned short)sum), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}
__device__ __forceinline__ half2 mul1_2(uint32_t s0, uint32_t s1) {
  const uint32_t a = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
  const uint32_t b = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
  return __hfma2(__halves2half2(__ushort_as_half((unsigned short)a), __ushort_as_half((unsigned short)b)),
                 __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
}

// 16-bit state of ring position p in one tile (tile = 8K uint32)
template <int K>
__device__ __forceinline__ uint32_t state(const uint32_t* tile, int p) {
  constexpr int kWords = 8 * K;
  const int b0 = p * K + K - 16 + 256 * K;  // first bit of the window (kept positive)
  const int i0 = (b0 >> 5) % kWords, i1 = ((b0 + 15) >> 5) % kWords;
  const int s = 32 - ((b0 + 16) & 31);       // right shift that aligns the window's end; (b0+16)&31 == 0 → s = 32
  const uint64_t cat = (uint64_t(tile[i0]) << 32) | tile[i1];
  return uint32_t((i0 == i1 ? (uint64_t(tile[i0]) >> (s & 31)) : (cat >> s))) & 0xffffu;
}

// Four consecutive positions p..p+3 (p % 4 == 0) → two half2 (positions p, p+1 | p+2, p+3): one B-fragment register
// pair. Their windows (3K + 16 bits) must lie in two words: K 4, 5, 6, 8 (K 7 can need three: dq2x2)
template <int K>
__device__ __forceinline__ void dq4(const uint32_t* tile, int p, half2& d01, half2& d23) {
  static_assert(K != 7, "K 7: dq2x2");
  constexpr int kWords = 8 * K;
  const int b0 = (p + 257) * K - 16;         // first bit of position p's window (+256K keeps it positive)
  const int b2 = b0 + 3 * K + 16;            // end of position p+3's window
  const int i0 = (b0 >> 5) % kWords, i2 = ((b2 - 1) >> 5) % kWords;
  const int s2 = ((b2 - 1) / 32 + 1) * 32 - b2;
  const uint64_t cat = (uint64_t(tile[i0]) << 32) | tile[i2];
  const uint32_t w3 = uint32_t(cat >> s2) & 0xffffu;
  const uint32_t w2 = uint32_t(cat >> (s2 + K)) & 0xffffu;
  const uint32_t w1 = uint32_t(cat >> (s2 + 2 * K)) & 0xffffu;
  const uint32_t w0 = uint32_t(cat >> (s2 + 3 * K)) & 0xffffu;
  d01 = mul1_2(w0, w1);
  d23 = mul1_2(w2, w3);
}

// dq4's result as two pairs (positions p, p+1 and p+2, p+3: K + 16 bits each, always in two words) — exllamav3's
// K 7 form
template <int K>
__device__ __forceinline__ void dq2x2(const uint32_t* tile, int p, half2& d01, half2& d23) {
  constexpr int kWords = 8 * K;
  half2 d[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int b0 = (p + 2 * i + 257) * K - 16, b2 = b0 + K + 16;
    const int i0 = (b0 >> 5) % kWords, i2 = ((b2 - 1) >> 5) % kWords;
    const int s2 = ((b2 - 1) / 32 + 1) * 32 - b2;
    const uint64_t cat = (uint64_t(tile[i0]) << 32) | tile[i2];
    d[i] = mul1_2(uint32_t(cat >> (s2 + K)) & 0xffffu, uint32_t(cat >> s2) & 0xffffu);
  }
  d01 = d[0], d23 = d[1];
}

// Row-major element (r, c) of the tile for ring position p (tensor_core_perm)
__host__ __device__ __forceinline__ void perm_rc(int p, int& r, int& c) {
  const int t = p >> 3, j = p & 7, r0 = (t & 3) * 2;
  const int dr[4] = {0, 1, 8, 9};
  r = r0 + dr[j & 3];
  c = (t >> 2) + ((j & 4) ? 8 : 0);
}

// ---- lane form (the GEMM kernels; after TensorFold exl3_decode.cuh, Apache-2.0, itself after ExLlamaV3) -----------
// Lane L of a warp owns ring positions 8L..8L+7 of a tile. Their windows start at bit f = 8LK + K − 16 (mod 256K) and
// span 7K + 16 bits, so they lie in lane_words<K>() consecutive words (ring order) from word f/32. lane_frag decodes
// them straight into the tile's two mma.m16n8k16 B fragments: b0 = columns 0–7 (k rows 2t, 2t+1 | 2t+8, 2t+9 of
// column lane/4), b1 = columns 8–15.
template <int K>
__host__ __device__ constexpr int lane_words() {
  int most = 0;
  for (int L = 0; L < 32; ++L) {
    const int need = ((8 * L * K + K - 16 + 256 * K) & 31) + 7 * K + 16;
    most = need > most ? need : most;
  }
  return (most + 31) / 32;
}
template <int K>
__device__ __forceinline__ void lane_start(int lane, int& word, int& off) {
  const int f = 8 * lane * K + K - 16 + 256 * K;
  word = (f >> 5) % (8 * K);
  off = f & 31;
}
// This lane's words of a tile (tile = its first uint32; global or shared memory)
template <int K>
__device__ __forceinline__ void lane_load(const uint32_t* tile, int lane, uint32_t (&w)[lane_words<K>()]) {
  int word, off;
  lane_start<K>(lane, word, off);
#pragma unroll
  for (int q = 0; q < lane_words<K>(); ++q) w[q] = tile[(word + q) % (8 * K)];
}
// Bits [d, d + 16) of the 96-bit MSB-first stream hi:mid:lo (d constant after unrolling)
__device__ __forceinline__ uint32_t window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
  if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
  if (d < 32) return __funnelshift_l(mid, hi, d) >> 16;
  if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
  if (d < 64) return __funnelshift_l(lo, mid, d - 32) >> 16;
  return (lo >> (80 - d)) & 0xffffu;
}
template <int K>
__device__ __forceinline__ void lane_frag(const uint32_t (&w)[lane_words<K>()], int lane, uint32_t (&b0)[2],
                                          uint32_t (&b1)[2]) {
  constexpr int LW = lane_words<K>();
  static_assert(LW <= 3, "integer K <= 8");
  int word, off;
  lane_start<K>(lane, word, off);
  const uint32_t w2 = LW > 2 ? w[LW > 2 ? 2 : 0] : 0u;
  const uint32_t hi = __funnelshift_l(w[1], w[0], off), mid = __funnelshift_l(w2, w[1], off), lo = w2 << off;
  uint32_t s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, lo, j * K);
  const half2 v0 = mul1_2(s[0], s[1]), v1 = mul1_2(s[2], s[3]), v2 = mul1_2(s[4], s[5]), v3 = mul1_2(s[6], s[7]);
  b0[0] = *reinterpret_cast<const uint32_t*>(&v0);
  b0[1] = *reinterpret_cast<const uint32_t*>(&v1);
  b1[0] = *reinterpret_cast<const uint32_t*>(&v2);
  b1[1] = *reinterpret_cast<const uint32_t*>(&v3);
}

}  // namespace hy4::exl3
