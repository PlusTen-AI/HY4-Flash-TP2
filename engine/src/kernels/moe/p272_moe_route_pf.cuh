// p272_moe_route_pf.cuh — P2604 moe_route_pf (included by moe.cu inside its anonymous namespace): prefill router logits
// (T > 32) with 4× the (token, expert) pairs a CTA and a cheaper lane reduction. The logit order is moe.h's (it is not
// an MMA: lane c's fmaf chain from 0 over k = 256i + 8c + j, i = 0..11, j = 0..7, then the xor tree 16 … 1), so the
// floor is the fp32 FMA rate: 6.4 G fmaf at T = 4096 ≈ 0.5 ms.
//   CTA  = 32 tokens × 32 experts (base 16 × 32): L2 bytes a pair 375 B (base 574 B); 3-stage cp.async ring
//   warp = 8 tokens × 16 experts; per 256-wide step and half of j, x of its 8 rows held as fp32 (32 values), each
//          expert's 4 weights streamed: per lane and step 1024 FMAs for 192 conversions (base 512 for 128)
//   tree = the 128 lane partials reduced transposed: at stage m (16, 8, 4, 2, 1) a lane keeps half its values and sends
//          the other half to lane ^ m, keep + received — every output's additions are the base tree's (the same
//          operand pairs, fp32 addition commutes), ~250 instructions instead of 128 × 10
#pragma once

namespace p272 {

constexpr int kTE = 32;  // experts a CTA
template <int TR, int NW, int ST>
struct Cfg {
  static constexpr int TT = TR * NW / 2;           // tokens a CTA
  static constexpr int ROWS = TT + kTE;            // staged rows a step (x, then w)
  static constexpr int STAGE = ROWS * kRS;         // halves a stage
  static constexpr int SMEM = ST * STAGE * 2;
};

__device__ __forceinline__ void cvt4(const uint2& u, float (&f)[4], bool bf) {  // cvt8's conversions, 4 values
  const uint32_t w[2] = {u.x, u.y};
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    float2 v;
    if (bf) v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    else v = __half22float2(*reinterpret_cast<const half2*>(&w[q]));
    f[2 * q] = v.x, f[2 * q + 1] = v.y;
  }
}

// TR tokens × 16 experts a warp, NW warps (NW / 2 token groups × 2 expert groups), ST-stage cp.async ring
template <int TR, int NW, int ST>
__global__ void __launch_bounds__(NW * 32, 1) k_logits(const bf16* __restrict__ x, const half* __restrict__ wr, int T,
                                                        float* __restrict__ logits) {
  using C = Cfg<TR, NW, ST>;
  constexpr int kTT = C::TT, kStage = C::STAGE, NV = TR * 16, NT = NW * 32;
  extern __shared__ __align__(16) uint16_t sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * kTT, e0 = blockIdx.x * kTE;
  const int wt = (warp >> 1) * TR, we = (warp & 1) * 16;
  auto stage = [&](int i, int b) {  // ROWS rows × 512 B
    uint16_t* st = sm + b * kStage;
#pragma unroll
    for (int q = 0; q < (C::ROWS * 32 + NT - 1) / NT; ++q) {
      const int s = q * NT + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < kTT)
        cp16(st + row * kRS + seg * 8, x + size_t(min(t0 + row, T - 1)) * kHidden + i * 256 + seg * 8, true);
      else if (row < C::ROWS)
        cp16(st + row * kRS + seg * 8, wr + size_t(e0 + row - kTT) * kHidden + i * 256 + seg * 8, true);
    }
  };
  float acc[TR][16] = {};
#pragma unroll
  for (int b = 0; b < ST - 1; ++b) {
    stage(b, b);
    cp_commit();
  }
  for (int i = 0; i < kRI; ++i) {
    if (i + ST - 1 < kRI) stage(i + ST - 1, (i + ST - 1) % ST);
    cp_commit();  // possibly empty: keeps the group count uniform
    cp_wait<ST - 1>();
    __syncthreads();
    const uint16_t* st = sm + (i % ST) * kStage;
    // j in two halves (k = 8c + 0…3, then 4…7: each (r, q) chain still runs j ascending): x of the half as fp32
    // (TR × 4 values), each expert's 4 weights streamed — half the registers of whole-j, the room ptxas needs to
    // keep loads ahead of the FFMAs
#pragma unroll
    for (int jh = 0; jh < 2; ++jh) {
      float xf[TR][4];
#pragma unroll
      for (int r = 0; r < TR; ++r) cvt4(*reinterpret_cast<const uint2*>(st + (wt + r) * kRS + 8 * lane + 4 * jh), xf[r], true);
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        float wf[4];
        cvt4(*reinterpret_cast<const uint2*>(st + (kTT + we + q) * kRS + 8 * lane + 4 * jh), wf, false);
#pragma unroll
        for (int r = 0; r < TR; ++r)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
      }
    }
    __syncthreads();
  }
  // transposed xor tree over v[n], n = 16 r + q: at stage m (16 … 1, list length L) a lane keeps half (the upper if
  // its bit m is set) and adds the partner's copy of it; lane l ends with outputs base(l) + 0 … NV / 32 − 1
  float* v = &acc[0][0];
  int base = 0;
#pragma unroll
  for (int m = 16, n = NV; m > 0; m >>= 1, n >>= 1) {
    const bool hi = lane & m;
#pragma unroll
    for (int a = 0; a < n / 2; ++a) {
      const float send = hi ? v[a] : v[a + n / 2], keep = hi ? v[a + n / 2] : v[a];
      v[a] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, m));
    }
    base += hi ? n / 2 : 0;
  }
  const int r = base >> 4, q = base & 15, t = t0 + wt + r;
  if (t < T) {
    float* o = logits + size_t(t) * kExperts + e0 + we + q;
    if constexpr (NV / 32 == 4) *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
    else *reinterpret_cast<float2*>(o) = make_float2(v[0], v[1]);
  }
}
// the variant moe.cu launches (measured: 4 × 16 with 16 warps slower — more conversions a FMA; 12 warps spill)
constexpr int kTR = 8, kNW = 8, kST = 3;
using kC = Cfg<kTR, kNW, kST>;
inline auto kern() { return k_logits<kTR, kNW, kST>; }

}  // namespace p272
