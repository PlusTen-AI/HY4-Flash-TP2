// moe_tile.cuh — routed-expert weight tiles by bitrate (included by moe.cu inside its anonymous namespace, after dec4).
// Tile<K2>, K2 = 2·K of the stored trellises (MoeW::k2): 8 = K 4 (32 uint32 a 16×16 tile), 7 = K 3.5 (28 uint32),
// 6 = K 3 (24 uint32).
// Every expert kernel is a template on K2 and differs only here: lane L loads word word(L) of each tile (one coalesced
// 32-bit load a tile), dec() turns the warp's words into lane L's two mma.m16n8k16 B fragments (exl3_dq.cuh lane_frag
// order: positions 8L … 8L+7, b0 = columns 0–7, b1 = columns 8–15). The MMA chains and epilogues are the same code for
// every K2, so the bits are those of the decoded W' (tools/ref/exl3_ref.py wprime) under the base's chains.
//
// Half-integer K = KA + 0.5 (mul1 codebook only): ring position p takes KA new bits, the odd positions KA + 1
// (exllamav3 dev @ 2d79ab5, MIT, Copyright (c) 2025 Turboderp: quant/exl3_dq.cuh dq8_half, quant/frac.cu mask 0xAAAA),
// so a tile is 128·(2KA + 1) bits = 4·(2KA + 1) words, read MSB-first as the integer rates, and position p's 16-bit
// state is the window ending at E(p) = (p/2)·(2KA + 1) + (p even ? KA : 2KA + 1) (tail-biting, mod the ring).
// Lane L's windows end at 4L·(2KA + 1) + e_j, so they start d_j = e_j − KA bits after f_L = 4L·(2KA + 1) + KA − 16
// and lie in the 3 words from f_L / 32 (K 3.5: 41 bits), gathered by shuffles from the lanes holding them.
#pragma once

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
    for (int j = 0; j < 8; ++j) s[j] = exl3::window16(hi, mid, 0u, d(j));
    const half2 v0 = exl3::mul1_2(s[0], s[1]), v1 = exl3::mul1_2(s[2], s[3]);
    const half2 v2 = exl3::mul1_2(s[4], s[5]), v3 = exl3::mul1_2(s[6], s[7]);
    b0[0] = *reinterpret_cast<const uint32_t*>(&v0);
    b0[1] = *reinterpret_cast<const uint32_t*>(&v1);
    b1[0] = *reinterpret_cast<const uint32_t*>(&v2);
    b1[1] = *reinterpret_cast<const uint32_t*>(&v3);
  }
};

template <int K2>
struct Tile;
template <>
struct Tile<8> {  // K 4: lane L holds word L, its windows span words L − 1, L (dec4)
  static constexpr int kW = 32;
  static constexpr int kG = 4;  // decode kernels: k tiles a lane loads ahead
  __device__ static __forceinline__ int word(int lane) { return lane; }
  __device__ static __forceinline__ void dec(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    dec4(w, lane, b0, b1);
  }
};
template <>
struct Tile<7> : HalfK<3> {  // K 3.5: 28 words, lanes 28–31 load words 0–3 again (same sectors) and use the others'
  static constexpr int kG = 8;  // decode kernels: k tiles a lane loads ahead (loads only; layer 5 T = 6: 4 / 6 / 8 →
                                // 607 / 594 / 577 µs, T = 1 150 µs at all three)
};
template <>
struct Tile<6> {  // K 3 (sc_3.00bpw): 24 words, lanes 24–31 load words 0–7 again (same sectors) and use the others';
                  // lane L's windows (37 bits from bit 24L + 3 − 16) lie in words w, w + 1 (exl3_dq.cuh lane_start<3>)
  static constexpr int kW = 24;
  static constexpr int kG = 8;  // decode kernels: k tiles a lane loads ahead (as K 3.5)
  __device__ static __forceinline__ int word(int lane) { return lane < kW ? lane : lane - kW; }
  __device__ static __forceinline__ void dec(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    int wd, off;
    exl3::lane_start<3>(lane, wd, off);
    const uint32_t ww[2] = {__shfl_sync(0xffffffffu, w, wd), __shfl_sync(0xffffffffu, w, wd + 1 == kW ? 0 : wd + 1)};
    exl3::lane_frag<3>(ww, lane, b0, b1);
  }
};
static_assert(exl3::lane_words<3>() == 2, "K 3 windows in two words");
static_assert(Tile<6>::kW == moe_tile_words(6) && Tile<7>::kW == moe_tile_words(7) && Tile<8>::kW == moe_tile_words(8),
              "moe.h tile sizes");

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

// Tests (moe_tile_dequant): warp w decodes tile 8·blockIdx + w of a packed tgu / td buffer (tiles of kW words back to
// back) through dec() and stores it row-major [16 k][16 n] fp16 from the B-fragment layout (b0: k 2(L%4) + {0, 1},
// k + 8 | n L/4; b1: n + 8) — the values the expert kernels multiply, for a bitwise check against exl3_ref.wprime
template <int K2>
__global__ void __launch_bounds__(256) k_tile_dq(const uint32_t* __restrict__ w, int n, half* __restrict__ out) {
  using TL = Tile<K2>;
  const int tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tile >= n) return;  // warp-uniform
  uint32_t b0[2], b1[2];
  TL::dec(w[size_t(tile) * TL::kW + TL::word(lane)], lane, b0, b1);
  half* o = out + size_t(tile) * 256;
  const int r = 2 * (lane & 3), c = lane >> 2;
  const uint32_t v[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const half2 h = *reinterpret_cast<const half2*>(&v[q]);
    const int rr = r + (q & 1) * 8, cc = c + (q >> 1) * 8;
    o[rr * 16 + cc] = __low2half(h);
    o[(rr + 1) * 16 + cc] = __high2half(h);
  }
}
