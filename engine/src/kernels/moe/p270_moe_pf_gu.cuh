// p270_moe_pf_gu.cuh — P2709 moe_pf_gu (included by moe.cu inside its anonymous namespace): prefill gate/up (T > 32)
// with the input rotation inside the kernel. No k_rot launch and no xh round trip (2 × 6 KB a pair written and read
// back): each CTA rotates its item's rows itself (rot4's operations, fp16(H128(xl · suh) · 2^-3.5), from the bf16
// latent in L2) into a shared double buffer, 128-wide k block b + 1 rotated between the MMAs of block b.
//   CTA  = (item of ≤ 64 rows, 256 of this rank's 768 columns of gate and of up), 16 warps, one CTA an SM: 3 CTAs an
//          item rotate it (6 would with the base's 128-column CTAs)
//   warp = all 64 rows × column tile 16 nb + w of gate and of up (the base's warp tile: per k16 tile 2 weight tiles
//          decoded, 8 A fragments, 16 MMAs) + 4 of the rows' rotations
//   the item's active m tiles NM are a template parameter (no per-MMA guards: the base's `if (m >= nm) break` makes
//   the compiler wrap every MMA in divergence handling); FWHT butterflies as single FFMAs (fwht_f, same values)
// Every (pair, column) value is the base's MMA chain (acc = 0, k tiles 0..95 ascending, the same fp16 A and B) and
// gu_finish's operations → same bits.
#pragma once

namespace p270 {

constexpr int kN = 256;                // columns of each matrix a CTA
constexpr int kRows = 64;
constexpr int kAS = 136;               // A row stride (halves): 272 B, conflict-free ldmatrix / stores
constexpr int kBuf = 2 * kRows * kAS;  // one buffer: [2 mats][64 rows][136]
constexpr int kES = kN + 4;            // epilogue row stride (floats)
constexpr int kSmem = 2 * kBuf * 2;    // 69632 B (the epilogue's 2 × 16 × 260 floats = 33280 B reuse it)
constexpr int kD = 8;                  // k tiles of weights in flight a lane
constexpr int kThreads = 512;          // 16 warps: warp w = column tile w of gate and of up
constexpr int kWK = kNtGU * 64;        // words of one k tile of tgu (all column tiles, gate + up), K 4
constexpr int kKB = kLatent / 128;     // 12 k blocks

// fwht128 with each butterfly as one FFMA: lower lane fmaf(1, v, o) = v + o, upper fmaf(−1, v, o) = o − v — the
// exact product, one rounding: the same values (signed zeros included) as fwht128's __fadd_rn / __fsub_rn
__device__ __forceinline__ void fwht_f(float (&v)[4], int lane) {
  const float a = __fadd_rn(v[0], v[1]), b = __fsub_rn(v[0], v[1]), c = __fadd_rn(v[2], v[3]), d = __fsub_rn(v[2], v[3]);
  v[0] = __fadd_rn(a, c), v[1] = __fadd_rn(b, d), v[2] = __fsub_rn(a, c), v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float sg = (lane & m) ? -1.f : 1.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(sg, v[j], __shfl_xor_sync(0xffffffffu, v[j], m));
  }
}
// gu_finish with fwht_f, the store predicated (st = false: computed, not stored — no divergence around shuffles)
__device__ __forceinline__ void gu_fin(float (&g)[4], float (&u)[4], int lane, const half* svg, const half* svu,
                                       const half* sud, half* xd, bool st) {
  fwht_f(g, lane);
  fwht_f(u, lane);
  float sg[4], su[4], sd[4], a[4];
  load4(svg + 4 * lane, sg);
  load4(svu + 4 * lane, su);
  load4(sud + 4 * lane, sd);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gg = fminf(bf16r(__fmul_rn(__fmul_rn(g[j], kHad), sg[j])), kSwigluLimit);
    const float uu = fmaxf(fminf(bf16r(__fmul_rn(__fmul_rn(u[j], kHad), su[j])), kSwigluLimit), -kSwigluLimit);
    const float act = bf16r(__fdiv_rn(gg, __fadd_rn(1.0f, expf(-gg))));
    a[j] = __fmul_rn(bf16r(__fmul_rn(act, uu)), sd[j]);
  }
  fwht_f(a, lane);
  const uint2 h = pack_h4(a);
  if (st) *reinterpret_cast<uint2*>(xd + 4 * lane) = h;
}
// rot4 on loaded values: x bf16 ×4, suh fp16 ×4 → fp16(H128(x · suh) · 2^-3.5) (the same operations as rot4)
__device__ __forceinline__ uint2 rot_raw(uint2 xr, uint2 sr, int lane) {
  float v[4], s[4];
  const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
  const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sr.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sr.y));
  v[0] = x0.x, v[1] = x0.y, v[2] = x1.x, v[3] = x1.y;
  s[0] = s0.x, s[1] = s0.y, s[2] = s1.x, s[3] = s1.y;
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht_f(v, lane);
  return pack_h4(v);
}

// NM = active 16-row m tiles of the item (compile-time: no per-MMA guards, no divergence wrappers around the MMAs);
// K2 = the expert tile format (kernels/expert/fmt_exl3.cuh Tile)
template <int K2, bool IL, int NM>
__device__ __forceinline__ void run(const ExpArgs& a, const int4 it, unsigned char* smem, const int* rows,
                                    const int* xo) {
  using TL = Tile<K2>;
  using PR = Pair<K2, IL>;
  constexpr int WK = kNtGU * 2 * TL::kW;  // words of one k tile of tgu
  half* As = reinterpret_cast<half*>(smem);
  float* eg = reinterpret_cast<float*>(smem);  // epilogue [16][260] gate, then up
  float* eu = eg + 16 * kES;
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint32_t* wt = a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nb * 16 + warp) * (2 * TL::kW);  // the pair
  const half* suh = a.W.suh_gu + size_t(e) * 2 * kLatent + 4 * lane;
  // rotation: rows 4 warp + q (q 0..3), both matrices; k tile i of a block rotates (row i / 2, matrix i % 2) of the next
  // block (rows past the item: zeros, never stored and never read by a stored row)
  const int* xw = xo + 4 * warp;
  const bf16* xl = a.xl + 4 * lane;
  auto ldx = [&](int q, int k) {
    const int o = xw[q];
    return o >= 0 ? *reinterpret_cast<const uint2*>(xl + o + k) : make_uint2(0u, 0u);
  };
  auto rot_store = [&](half* buf, int q, int mat, uint2 x, uint2 sm) {
    const uint2 h = rot_raw(x, sm, lane);
    *reinterpret_cast<uint2*>(buf + (mat * kRows + 4 * warp + q) * kAS + 4 * lane) = h;
  };
  uint32_t wb[kD][2];
#pragma unroll
  for (int d = 0; d < kD; ++d) PR::load(wt + size_t(d) * WK, lane, wb[d][0], wb[d][1]);
  {  // block 0
    const uint2 s0 = *reinterpret_cast<const uint2*>(suh), s1 = *reinterpret_cast<const uint2*>(suh + kLatent);
    uint2 x[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) x[q] = ldx(q, 0);
#pragma unroll
    for (int q = 0; q < 4; ++q) rot_store(As, q, 0, x[q], s0), rot_store(As, q, 1, x[q], s1);
  }
  __syncthreads();
  float acc[4][2][2][4] = {};  // [m][mat][n8 half][4]
  for (int b = 0; b < kKB; ++b) {
    const bool more = b + 1 < kKB;
    uint2 s[2], x[2];  // row q's x is loaded two k tiles before its first rotation
    const int k1 = (b + 1) * 128;
    if (more) {
      s[0] = *reinterpret_cast<const uint2*>(suh + k1);
      s[1] = *reinterpret_cast<const uint2*>(suh + kLatent + k1);
      x[0] = ldx(0, k1);
    }
    const half* A0 = As + (b & 1) * kBuf;
    half* An = As + ((b + 1) & 1) * kBuf;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int kt = b * 8 + i;
      const uint32_t wc[2] = {wb[i % kD][0], wb[i % kD][1]};
      if (kt + kD < kKtGU)
        PR::load(wt + size_t(kt + kD) * WK, lane, wb[i % kD][0], wb[i % kD][1]);
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[mat], lane, b0, b1);
#pragma unroll
        for (int m = 0; m < 4; ++m)
          if (m < NM) {
            uint32_t af[4];
            ldsm4(af, A0 + (mat * kRows + m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
            exl3::mma(acc[m][mat][0], af, b0);
            exl3::mma(acc[m][mat][1], af, b1);
          }
      }
      if (more) {
        if ((i & 1) == 0 && i + 2 < 8) x[((i >> 1) + 1) & 1] = ldx((i >> 1) + 1, k1);
        rot_store(An, i >> 1, i & 1, x[(i >> 1) & 1], s[i & 1]);
      }
    }
    __syncthreads();
  }
  const half* svg = a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * kN;
  const half* sud = a.W.suh_d + size_t(e) * kMoeInterR + nb * kN;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    if (m < NM) {
      if (m) __syncthreads();
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = warp * 16 + h * 8 + 2 * t;
        eg[g * kES + c] = acc[m][0][h][0], eg[g * kES + c + 1] = acc[m][0][h][1];
        eg[(g + 8) * kES + c] = acc[m][0][h][2], eg[(g + 8) * kES + c + 1] = acc[m][0][h][3];
        eu[g * kES + c] = acc[m][1][h][0], eu[g * kES + c + 1] = acc[m][1][h][1];
        eu[(g + 8) * kES + c] = acc[m][1][h][2], eu[(g + 8) * kES + c + 1] = acc[m][1][h][3];
      }
      __syncthreads();
#pragma unroll
      for (int q = 0; q < 2; ++q) {  // 16 rows × 2 column blocks, 2 a warp
        const int r = warp, cb = q, p = rows[m * 16 + r];
        float gv[4], uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) gv[j] = eg[r * kES + cb * 128 + 4 * lane + j], uv[j] = eu[r * kES + cb * 128 + 4 * lane + j];
        gu_fin(gv, uv, lane, svg + cb * 128, svg + kMoeInterR + cb * 128, sud + cb * 128,
               a.xd + size_t(max(p, 0)) * kMoeInterR + nb * kN + cb * 128, p >= 0);
      }
    }
  }
}

template <int K2, bool IL = false>
__global__ void __launch_bounds__(kThreads, 1) k_gu(const ExpArgs a) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int rows[kRows], xo[kRows];  // pair, latent row offset of its token (−1: no row)
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if (threadIdx.x < kRows) {
    const int p = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
    rows[threadIdx.x] = p;
    xo[threadIdx.x] = p >= 0 ? (p / kTopK) * kLatent : -1;
  }
  __syncthreads();
  switch ((it.z + 15) >> 4) {
    case 1: run<K2, IL, 1>(a, it, smem, rows, xo); break;
    case 2: run<K2, IL, 2>(a, it, smem, rows, xo); break;
    case 3: run<K2, IL, 3>(a, it, smem, rows, xo); break;
    default: run<K2, IL, 4>(a, it, smem, rows, xo); break;
  }
}

}  // namespace p270
