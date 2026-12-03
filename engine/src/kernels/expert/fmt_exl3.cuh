// fmt_exl3.cuh — expert GEMM library, format policy EXL3 (trellis, mul1 or mcg codebook; kernels/expert/expert.h): the tile
// loads, the exact decode of a 16×16 tile into mma.m16n8k16 fp16 B fragments, the f16 MMA, and the 128-point
// Walsh–Hadamard rotation of the activations (prologue: xh = fp16(H128(x · suh) / √128)) and of the outputs (epilogue:
// H128(y) / √128 · svh). Header-only; the engine's kernels (dense linears, expert regimes) use it. Every product is
// __fmul_rn (never contracted into an FMA), so each step rounds exactly where the reference decoder does.
//
// ---- decode (after ExLlamaV3 dev @ 2d79ab5, MIT, Copyright (c) 2025 Turboderp: exllamav3_ext/quant/codebook.cuh
// decode_3inst<2>, decode_mul1_product_2, and quant/exl3_dq.cuh dq, dq2, dq4) ----------------------------------------
// A 16×16 tile is 256·K bits (8K uint32: the stored int16 pairs read as little-endian uint32), a tail-biting ring read
// MSB-first; ring position p's 16-bit state is the window ending at bit (p+1)·K. Position p = 8t + j belongs to lane t
// of an mma.m16n8k16 B fragment (tensor_core_perm): j 0..3 → rows (t%4)·2 + {0,1,8,9} at column t/4, j 4..7 → the same
// rows at column t/4 + 8. Tile row = k (input), column = n (output).
//
// ---- rotation, tile loads (fwht128 / rotation / finish after TensorFold zig/kernels/cuda/exl3_decode.cuh,
// exl3_linear.cu @73acccd, Apache-2.0, themselves after ExLlamaV3 quant/hadamard_inner.cuh) ---------------------------
//
// ---- expert tiles by bitrate (Tile<K2>, K2 = 2·K: 8 = K 4, 7 = K 3.5, 6 = K 3) --------------------------------------
// Tile<K2>, K2 = 2·K of the stored trellises (MoeW::k2): 8 = K 4 (32 uint32 a 16×16 tile), 7 = K 3.5 (28 uint32),
// 6 = K 3 (24 uint32).
// Every expert kernel is a template on K2 and differs only here: lane L loads word word(L) of each tile (one coalesced
// 32-bit load a tile), dec() turns the warp's words into lane L's two mma.m16n8k16 B fragments (lane_frag
// order: positions 8L … 8L+7, b0 = columns 0–7, b1 = columns 8–15). The MMA chains and epilogues are the same code for
// every K2, so the bits are those of the decoded W' (tools/ref/exl3_ref.py wprime) under the base's chains.
//
// Half-integer K = KA + 0.5 (mul1 codebook only): ring position p takes KA new bits, the odd positions KA + 1
// (exllamav3 dev @ 2d79ab5, MIT, Copyright (c) 2025 Turboderp: quant/exl3_dq.cuh dq8_half, quant/frac.cu mask 0xAAAA),
// so a tile is 128·(2KA + 1) bits = 4·(2KA + 1) words, read MSB-first as the integer rates, and position p's 16-bit
// state is the window ending at E(p) = (p/2)·(2KA + 1) + (p even ? KA : 2KA + 1) (tail-biting, mod the ring).
// Lane L's windows end at 4L·(2KA + 1) + e_j, so they start d_j = e_j − KA bits after f_L = 4L·(2KA + 1) + KA − 16
// and lie in the 3 words from f_L / 32 (K 3.5: 41 bits), gathered by shuffles from the lanes holding them.
//
// ---- codebooks (template argument CB, default kMul1 — every mul1 call site keeps its code and bits) ----------------
// The codebook changes only the value of a 16-bit state, never the bit extraction (exllamav3 v1.4.2 @ 5f3c537, MIT,
// Copyright (c) 2025 Turboderp: quant/exl3_dq.cuh dq<bits, cb>, quant/codebook.cuh decode_3inst<cb>):
//   kMul1 (cb 2)  h = 1024 + bytesum(s · 0x83DCD12D) as fp16, v = fp16(h · k_inv + k_bias)   (one fp16 FMA)
//   kMcg  (cb 1)  x = s · 0xCBAC1FED (mod 2^32); x = (x & 0x8FFF8FFF) ^ 0x3B603B60; v = fp16(lo16(x)) + fp16(hi16(x))
//                 (one fp16 add, round to nearest: codebook.cuh decode_mcg_product_2 / decode_3inst<1>). The checkpoint's
//                 `mcg` scalar only marks the codebook (its value is the multiplier, never read).
// Half-integer K (HalfK, Tile<7>) is mul1 only. Tile<4> = K 2 (16 words a tile), integer K 2 / 3 / 4 take either codebook.
//
// ---- expert groups (Grp<K2, CB>: the Inkling expert regimes) ------------------------------------------------------
// A group = KT k tiles (KT 4 at K 2, else 2) × 2 tiles m (gate | up of one column tile, or down tiles 2j, 2j + 1),
// packed at load (Grp::pos) so that one 16-byte load a lane carries the warp's words of all 2·KT tiles: a warp request of
// 512 B (K 2, K 4) / 384 B (K 3: lanes 24–31 load lanes 0–7's words again, same sectors). Lane L's 4 words are
//   K 2: word L % 16 of tile m = L / 16 at k tiles kk = 0..3        (pos(kk, m, i) = 4·(16 m + i) + kk)
//   K 3, K 4: word hold(L) of tile m at k tile kk, component 2 kk + m  (pos(kk, m, i) = 4 i + 2 kk + m)
// and Grp::dec gives tile (kk, m)'s two B fragments from them (the words reach Tile<K2>::dec / lane_frag as from a plain
// tile: same values).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS::exl3 {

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

// mcg value of two 16-bit states (low half = s0): exllamav3 decode_3inst_2<1>
__device__ __forceinline__ half2 mcg_2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
  const half2 h0 = *reinterpret_cast<const half2*>(&x0), h1 = *reinterpret_cast<const half2*>(&x1);
  return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
}
enum Cb : int { kMcg = 1, kMul1 = 2 };  // exllamav3's codebook numbers
template <int CB>
__device__ __forceinline__ half2 cb_2(uint32_t s0, uint32_t s1) {
  static_assert(CB == kMul1 || CB == kMcg, "codebook");
  if constexpr (CB == kMcg) return mcg_2(s0, s1);
  else return mul1_2(s0, s1);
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
template <int K, int CB = kMul1>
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
  const half2 v0 = cb_2<CB>(s[0], s[1]), v1 = cb_2<CB>(s[2], s[3]), v2 = cb_2<CB>(s[4], s[5]), v3 = cb_2<CB>(s[6], s[7]);
  b0[0] = *reinterpret_cast<const uint32_t*>(&v0);
  b0[1] = *reinterpret_cast<const uint32_t*>(&v1);
  b1[0] = *reinterpret_cast<const uint32_t*>(&v2);
  b1[1] = *reinterpret_cast<const uint32_t*>(&v3);
}

// ---- rotation, MMA, tile loads ----
constexpr float kHad = 0.088388347648f;  // 1/√128 as the reference writes it (same fp32 as 1/sqrt(128))
enum Out : int { kF32 = 0, kBF16 = 1, kAcc = 2 };

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Weight stream: read once, no L1 allocation
__device__ __forceinline__ uint32_t ldw(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Unnormalized WHT of 128 fp32 values held 4 a lane (lane l: elements 4l..4l+3): strides 1, 2 in-lane, then 4 … 64
// across lanes (xor 1 … 16). Element i with stride bit clear gets lo + hi, set gets lo − hi (the reference's order).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
  const float a = __fadd_rn(v[0], v[1]), b = __fsub_rn(v[0], v[1]), c = __fadd_rn(v[2], v[3]), d = __fsub_rn(v[2], v[3]);
  v[0] = __fadd_rn(a, c);
  v[1] = __fadd_rn(b, d);
  v[2] = __fsub_rn(a, c);
  v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? __fsub_rn(o, v[j]) : __fadd_rn(v[j], o);
    }
  }
}

// Coalesced tile load for a warp streaming tiles from global memory: the tile's 8K words are read once as VW-word
// vectors (lanes 0 .. 8K/VW − 1), then each lane collects its lane_words<K>() words (lane_start) by shuffles.
template <int K>
struct Vec {
  static constexpr int VW = K == 4 ? 1 : 2, ACT = 8 * K / VW;  // words a lane loads, lanes that load
};
template <int K>
__device__ __forceinline__ void tile_vload(const uint32_t* tile, int lane, uint32_t (&r)[Vec<K>::VW]) {
  if constexpr (Vec<K>::VW == 2) {
    uint32_t a = 0u, b = 0u;
    if (Vec<K>::ACT == 32 || lane < Vec<K>::ACT)
      asm("ld.global.nc.L1::no_allocate.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "l"(tile + 2 * lane));
    r[0] = a, r[1] = b;
  } else {
    r[0] = ldw(tile + lane);
  }
}
template <int K>
__device__ __forceinline__ void tile_words(const uint32_t (&r)[Vec<K>::VW], int lane, uint32_t (&w)[lane_words<K>()]) {
  if constexpr (K == 8) {  // lane L needs words 2L − 1, 2L, 2L + 1
    w[0] = __shfl_sync(0xffffffffu, r[1], (lane + 31) & 31), w[1] = r[0], w[2] = r[1];
  } else if constexpr (K == 5 || K == 7) {  // words word … word + 2 lie in the pairs of lanes word/2 and word/2 + 1
    int word, off;
    lane_start<K>(lane, word, off);
    const int p0 = word >> 1, p1 = (p0 + 1) % (4 * K);
    const uint32_t a0 = __shfl_sync(0xffffffffu, r[0], p0), b0 = __shfl_sync(0xffffffffu, r[1], p0);
    const uint32_t a1 = __shfl_sync(0xffffffffu, r[0], p1), b1 = __shfl_sync(0xffffffffu, r[1], p1);
    const bool odd = word & 1;
    w[0] = odd ? b0 : a0, w[1] = odd ? a1 : b0, w[2] = odd ? b1 : a1;
  } else {
    constexpr int VW = Vec<K>::VW;
    int word, off;
    lane_start<K>(lane, word, off);
#pragma unroll
    for (int q = 0; q < lane_words<K>(); ++q) {
      const int wi = (word + q) % (8 * K), src = wi / VW;
      const uint32_t a = __shfl_sync(0xffffffffu, r[0], src);
      if constexpr (VW == 2) {
        const uint32_t b = __shfl_sync(0xffffffffu, r[VW - 1], src);
        w[q] = (wi & 1) ? b : a;
      } else {
        w[q] = a;
      }
    }
  }
}

__device__ __forceinline__ void load4(const bf16* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
__device__ __forceinline__ void load4(const float* p, float (&v)[4]) {
  const float4 u = *reinterpret_cast<const float4*>(p);
  v[0] = u.x, v[1] = u.y, v[2] = u.z, v[3] = u.w;
}
__device__ __forceinline__ void load4(const half* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}

// xh of one row's 128-block k0..k0+127, this lane's 4 values (k0 + 4 lane ..): fp16(H(x·suh)·kHad) as two half2
// (elements 0,1 | 2,3)
template <class XT>
__device__ __forceinline__ void rot128(const XT* xrow, const half* suh, int k0, int lane, uint32_t (&h)[2]) {
  float v[4], s[4];
  load4(xrow + k0 + 4 * lane, v);
  load4(suh + k0 + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  h[0] = *reinterpret_cast<const uint32_t*>(&a);
  h[1] = *reinterpret_cast<const uint32_t*>(&b);
}

// Output transform of one row's 128 columns (4 a lane, columns col + 0..3): H · kHad · svh, then the store mode
template <int OUT>
__device__ __forceinline__ void finish_store(float (&v)[4], int lane, const half* svh, int col, void* y, size_t at) {
  fwht128(v, lane);
  float sv[4];
  load4(svh + col, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), sv[j]);
  if constexpr (OUT == kF32) {
    *reinterpret_cast<float4*>(static_cast<float*>(y) + at) = make_float4(v[0], v[1], v[2], v[3]);
  } else if constexpr (OUT == kAcc) {
    float4* p = reinterpret_cast<float4*>(static_cast<float*>(y) + at);
    float4 o = *p;
    o.x = __fadd_rn(o.x, v[0]), o.y = __fadd_rn(o.y, v[1]), o.z = __fadd_rn(o.z, v[2]), o.w = __fadd_rn(o.w, v[3]);
    *p = o;
  } else {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(static_cast<bf16*>(y) + at) = u;
  }
}

// ---- expert tiles ----
// K 4 tile: lane L holds word L; its windows span words L−1, L (lane_start<4>: word L−1, offset 20)
template <int CB = kMul1>
__device__ __forceinline__ void dec4(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
  const uint32_t ww[2] = {__shfl_sync(0xffffffffu, w, (lane + 31) & 31), w};
  lane_frag<4, CB>(ww, lane, b0, b1);
}
template <int KA>
struct HalfK {
  static_assert(KA >= 1 && KA <= 3, "half-integer K 1.5 / 2.5 / 3.5");
  static constexpr int kB2 = 2 * KA + 1;  // bits of two positions
  static constexpr int kW = 4 * kB2;      // uint32 a tile (≤ 32: one word a lane)
  __host__ __device__ static constexpr int e(int j) { return (j >> 1) * kB2 + ((j & 1) ? kB2 : KA); }
  __host__ __device__ static constexpr int d(int j) { return e(j) - KA; }
  static constexpr int kNW = (31 + d(7) + 16 + 31) / 32;  // words a lane's windows can touch
  static_assert(d(7) + 16 <= 64 && kNW <= 3, "windows within two words after the shift");
  __device__ static __forceinline__ int word(int lane) { return lane < kW ? lane : lane - kW; }
  __device__ static __forceinline__ void dec(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const int f = 4 * lane * kB2 + KA - 16 + 128 * kB2;  // first window bit, + one ring (positive)
    const int off = f & 31;
    int i = (f >> 5) % kW;
    uint32_t ww[3];
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      ww[q] = q < kNW ? __shfl_sync(0xffffffffu, w, i) : 0u;
      i = i + 1 == kW ? 0 : i + 1;
    }
    const uint32_t hi = __funnelshift_l(ww[1], ww[0], off), mid = __funnelshift_l(ww[2], ww[1], off);
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, 0u, d(j));
    const half2 v0 = mul1_2(s[0], s[1]), v1 = mul1_2(s[2], s[3]);
    const half2 v2 = mul1_2(s[4], s[5]), v3 = mul1_2(s[6], s[7]);
    b0[0] = *reinterpret_cast<const uint32_t*>(&v0);
    b0[1] = *reinterpret_cast<const uint32_t*>(&v1);
    b1[0] = *reinterpret_cast<const uint32_t*>(&v2);
    b1[1] = *reinterpret_cast<const uint32_t*>(&v3);
  }
};

template <int K2, int CB = kMul1>
struct Tile;
template <int CB>
struct Tile<8, CB> {  // K 4: lane L holds word L, its windows span words L − 1, L (dec4)
  static constexpr int kW = 32;
  static constexpr int kG = 4;  // decode kernels: k tiles a lane loads ahead
  __device__ static __forceinline__ int word(int lane) { return lane; }
  __device__ static __forceinline__ void dec(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    dec4<CB>(w, lane, b0, b1);
  }
};
template <int CB>
struct Tile<7, CB> : HalfK<3> {  // K 3.5: 28 words, lanes 28–31 load words 0–3 again (same sectors) and use the others'
  static_assert(CB == kMul1, "half-integer K: mul1 only");
  static constexpr int kG = 8;  // decode kernels: k tiles a lane loads ahead (loads only; layer 5 T = 6: 4 / 6 / 8 →
                                // 607 / 594 / 577 µs, T = 1 150 µs at all three)
};
template <int CB>
struct Tile<6, CB> {  // K 3 (sc_3.00bpw): 24 words, lanes 24–31 load words 0–7 again (same sectors) and use the others';
                      // lane L's windows (37 bits from bit 24L + 3 − 16) lie in words w, w + 1 (lane_start<3>)
  static constexpr int kW = 24;
  static constexpr int kG = 8;  // decode kernels: k tiles a lane loads ahead (as K 3.5)
  __device__ static __forceinline__ int word(int lane) { return lane < kW ? lane : lane - kW; }
  __device__ static __forceinline__ void dec(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    int wd, off;
    lane_start<3>(lane, wd, off);
    const uint32_t ww[2] = {__shfl_sync(0xffffffffu, w, wd), __shfl_sync(0xffffffffu, w, wd + 1 == kW ? 0 : wd + 1)};
    lane_frag<3, CB>(ww, lane, b0, b1);
  }
};
static_assert(lane_words<3>() == 2, "K 3 windows in two words");
template <int CB>
struct Tile<4, CB> {  // K 2: 16 words, lanes 16–31 load words 0–15 again (same sectors) and use the others'; lane L's
                      // windows (30 bits from bit 16L + 2 − 16) lie in words w, w + 1 (lane_start<2>). src0: the lane
                      // holding word 0 (Grp<4> keeps the two tiles of a pair in lanes 0–15 / 16–31)
  static constexpr int kW = 16;
  static constexpr int kG = 8;
  __device__ static __forceinline__ int word(int lane) { return lane < kW ? lane : lane - kW; }
  __device__ static __forceinline__ void dec(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2], int src0 = 0) {
    int wd, off;
    lane_start<2>(lane, wd, off);
    const uint32_t ww[2] = {__shfl_sync(0xffffffffu, w, src0 + wd),
                            __shfl_sync(0xffffffffu, w, src0 + (wd + 1 == kW ? 0 : wd + 1))};
    lane_frag<2, CB>(ww, lane, b0, b1);
  }
};
static_assert(lane_words<2>() == 2, "K 2 windows in two words");

// ---- tile pairs, P2712 moe_pair_ld ---------------------------------------------------------------------------------
// The expert kernels read tiles in pairs: (gate, up) of a column tile from tgu, (2j, 2j + 1) from td — 2 kW words back
// to back (moe.h). With MoeW::il (P2712, set at load) each pair is word-interleaved (moe_pair_interleave: word i of tile
// m at 2i + m), so lane L's two words — word(L) of both tiles — are one 8-byte load: a warp's request is the whole
// pair, 256 B (K 4) / 224 B (K 3.5) / 192 B (K 3) aligned to 32 B, not two of 128 / 112 / 96 B (K 3.5's mostly straddling
// a 128 B line).
// The same words reach dec(): same bits. p = the pair's first word.
__device__ __forceinline__ uint2 ldw2(const uint32_t* p) {  // weight stream: read once, no L1 allocation
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
template <int K2, bool IL>
struct Pair {
  using TL = Tile<K2>;
  // lane's word of tile m (0 / 1) of a pair
  __device__ static __forceinline__ int off(int m, int lane) {
    return IL ? 2 * TL::word(lane) + m : m * TL::kW + TL::word(lane);
  }
  __device__ static __forceinline__ void load(const uint32_t* p, int lane, uint32_t& a, uint32_t& b) {
    if constexpr (IL) {
      const uint2 v = ldw2(p + 2 * TL::word(lane));
      a = v.x, b = v.y;
    } else {
      a = ldw(p + TL::word(lane)), b = ldw(p + TL::kW + TL::word(lane));
    }
  }
};
// NM tiles of a pair from tile m0 (NM 2: the whole pair, m0 = 0; NM 1: tile m0 alone) → w
template <int K2, bool IL, int NM>
__device__ __forceinline__ void load_tiles(const uint32_t* p, int m0, int lane, uint32_t (&w)[NM]) {
  static_assert(NM == 1 || NM == 2, "a pair");
  if constexpr (NM == 2) Pair<K2, IL>::load(p, lane, w[0], w[1]);
  else w[0] = ldw(p + Pair<K2, IL>::off(m0, lane));
}

// ---- expert groups (Grp, file header): KT k tiles × 2 tiles, one 16-byte load a lane ---------------------------------
__device__ __forceinline__ uint4 ldw4(const uint32_t* p) {  // weight stream: read once, no L1 allocation
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
template <int K2, int CB = kMcg>
struct Grp {
  static_assert(K2 == 4 || K2 == 6 || K2 == 8, "integer K 2 / 3 / 4");
  using TL = Tile<K2, CB>;
  static constexpr int KT = K2 == 4 ? 4 : 2;      // k tiles a group
  static constexpr int kGW = KT * 2 * TL::kW;     // words a group: 128 (K 2, K 4) / 96 (K 3)
  // word i of tile m at k tile kk → its place in the group
  __host__ __device__ static constexpr int pos(int kk, int m, int i) {
    return K2 == 4 ? 4 * (16 * m + i) + kk : 4 * i + 2 * kk + m;
  }
  __device__ static __forceinline__ int hold(int lane) { return K2 == 6 ? (lane < 24 ? lane : lane - 24) : lane; }
  __device__ static __forceinline__ uint4 load(const uint32_t* g, int lane) { return ldw4(g + 4 * hold(lane)); }
  // tile (kk, m) of the group whose words this lane loaded as v (kk, m constant after unrolling)
  __device__ static __forceinline__ void dec(const uint4& v, int kk, int m, int lane, uint32_t (&b0)[2],
                                             uint32_t (&b1)[2]) {
    const int c = K2 == 4 ? kk : 2 * kk + m;
    const uint32_t w = c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
    if constexpr (K2 == 4) TL::dec(w, lane, b0, b1, 16 * m);
    else TL::dec(w, lane, b0, b1);
  }
};

}  // namespace PLUS_NS::exl3
