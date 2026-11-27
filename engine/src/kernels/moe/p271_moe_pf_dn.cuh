// p271_moe_pf_dn.cuh — P271 moe_pf_dncomb (included by moe.cu after p270, inside its anonymous namespace): prefill
// down (T > 32) with the combine in its epilogue — no k_comb launch, its reads overlap the down GEMM.
//   down    the base's k_dn_pf tile (CTA = item × 256 of the 1536 columns, 8 warps of 64 rows × 2 tiles, 2 CTAs an
//           SM), the item's active m tiles NM a template parameter (no divergence wrappers around the MMAs); o stored
//           as the base (bf16, [P][1536])
//   combine an ordered last-writer ticket per (token, 256-column block): after its o stores (+ fence) a CTA bumps the
//           integer counter of each of its rows' (token, block); the CTA that brings it to the token's number of
//           valid slots reads the token's 16 o rows of that block back from L2 (ld.cg, after a fence) and sums them
//           exactly as k_comb: from +0, slots 0..15 ascending, __fadd_rn, invalid slots skipped, one bf16 rounding —
//           then resets the counter (0 between calls). Integer atomics only; tokens with no valid slot: k_zero.
// Every o is the base's MMA chain + dn_finish's operations, every yl the base's sum → same bits.
#pragma once

namespace p271 {

constexpr int kN = 256;                    // output columns a CTA
constexpr int kNB = kLatent / kN;          // 6 column blocks (= counters a token)
constexpr int kRows = 64;
constexpr int kThreads = 256;
constexpr int kES = kN + 4;                // epilogue row stride (floats)
constexpr int kSmem = 2 * kRows * kAS * 2;  // A [2][64][136] fp16 = 34816 B; the epilogue's 16 × 260 floats reuse it
constexpr int kD = 8;                      // k tiles of weights in flight a lane
constexpr int kWK = kNtD * 32;             // words of one k tile of td (K 4)

struct Args {
  ExpArgs a;
  const int* ids;  // [T][16]
  int* cnt;        // [T][6] tickets, 0 between calls
  bf16* yl;        // [T][1536]
};

// dn_finish with p270::fwht_f, the store predicated (no divergence around the shuffles)
__device__ __forceinline__ void dn_fin(float (&y)[4], int lane, const half* svd, float wk, bf16* o, bool st) {
  p270::fwht_f(y, lane);
  float sv[4];
  ld4(svd + 4 * lane, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) y[j] = __fmul_rn(__fmul_rn(__fmul_rn(y[j], kHad), sv[j]), wk);
  const uint2 b = pack_b4(y);
  if (st) *reinterpret_cast<uint2*>(o + 4 * lane) = b;
}

__device__ __forceinline__ int n_valid(const int* ids, int t) {
  int n = 0;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) n += valid_e(ids[t * kTopK + k]);
  return n;
}

template <int K2, bool IL, int NM>  // K2 = the expert tile format (moe_tile.cuh)
__device__ __forceinline__ void run(const Args& A, const int4 it, unsigned char* smem, const int* rows, int* last) {
  using TL = Tile<K2>;
  using PR = Pair<K2, IL>;
  constexpr int WK = kNtD * TL::kW;  // words of one k tile of td
  const ExpArgs& a = A.a;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);  // epilogue [16][260]
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint32_t* wt = a.W.td + size_t(e) * moe_td_words(K2) + size_t(nb * (kN / 16) + 2 * warp) * TL::kW;  // the pair
  auto stage = [&](int c, int buf) {  // 64 rows × 256 B: 4 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 1024 / kThreads; ++q) {
      const int s = q * kThreads + threadIdx.x, r = s >> 4, seg = s & 15;
      const int p = rows[r];
      cp16(As + (buf * 64 + r) * kAS + seg * 8, a.xd + size_t(max(p, 0)) * kMoeInterR + c * 128 + seg * 8, p >= 0);
    }
    cp_commit();
  };
  uint32_t wb[kD][2];
#pragma unroll
  for (int d = 0; d < kD; ++d) PR::load(wt + size_t(d) * WK, lane, wb[d][0], wb[d][1]);
  float acc[4][2][2][4] = {};  // [m][tile j][n8 half][4]
  constexpr int kC = kMoeInterR / 128;
  stage(0, 0);
  for (int c = 0; c < kC; ++c) {
    if (c + 1 < kC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const half* Ab = As + (c & 1) * 64 * kAS;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int kt = c * 8 + i;
      const uint32_t wc[2] = {wb[i % kD][0], wb[i % kD][1]};
      if (kt + kD < kKtD)
        PR::load(wt + size_t(kt + kD) * WK, lane, wb[i % kD][0], wb[i % kD][1]);
      uint32_t af[4][4];
#pragma unroll
      for (int m = 0; m < NM; ++m) ldsm4(af[m], Ab + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[j], lane, b0, b1);
#pragma unroll
        for (int m = 0; m < NM; ++m) {
          mma16816(acc[m][j][0], af[m], b0);
          mma16816(acc[m][j][1], af[m], b1);
        }
      }
    }
    __syncthreads();
  }
  const half* svd = a.W.svh_d + size_t(e) * kLatent + nb * kN;
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    if (m) __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = (2 * warp + j) * 16 + h * 8 + 2 * t;
        ey[g * kES + col] = acc[m][j][h][0], ey[g * kES + col + 1] = acc[m][j][h][1];
        ey[(g + 8) * kES + col] = acc[m][j][h][2], ey[(g + 8) * kES + col + 1] = acc[m][j][h][3];
      }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {  // 16 rows × 2 column blocks, 4 a warp
      const int ix = warp * 4 + q, r = ix >> 1, cb = ix & 1, p = rows[m * 16 + r];
      const float wk = p >= 0 ? a.wts[p] : 0.f;
      float v[4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) v[jj] = ey[r * kES + cb * 128 + 4 * lane + jj];
      dn_fin(v, lane, svd + cb * 128, wk, a.o + size_t(max(p, 0)) * kLatent + nb * kN + cb * 128, p >= 0);
    }
  }
  // ---- combine: tickets, then the tokens this CTA completed ----
  __threadfence();  // this thread's o stores before the ticket (release side)
  __syncthreads();
  if (threadIdx.x < kRows) {
    const int p = rows[threadIdx.x];
    int tk = -1;
    if (p >= 0) {
      const int tok = p / kTopK;
      int* c = A.cnt + tok * kNB + nb;
      if (atomicAdd(c, 1) + 1 == n_valid(A.ids, tok)) {
        *c = 0;  // the call's last access to it
        tk = tok;
      }
    }
    last[threadIdx.x] = tk;
  }
  __syncthreads();
  __threadfence();  // acquire side: the other CTAs' o stores visible to the ld.cg below
  for (int r = warp; r < kRows; r += kThreads / 32) {
    const int tok = last[r];
    if (tok < 0) continue;
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < kTopK; ++k) {
      const int p = tok * kTopK + k;
      if (!valid_e(A.ids[p])) continue;
      const uint4 u = __ldcg(reinterpret_cast<const uint4*>(a.o + size_t(p) * kLatent + nb * kN) + lane);
      const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[q]));
        s[2 * q] = __fadd_rn(s[2 * q], f.x), s[2 * q + 1] = __fadd_rn(s[2 * q + 1], f.y);
      }
    }
    const float lo[4] = {s[0], s[1], s[2], s[3]}, hi[4] = {s[4], s[5], s[6], s[7]};
    const uint2 b0 = pack_b4(lo), b1 = pack_b4(hi);
    *reinterpret_cast<uint4*>(A.yl + size_t(tok) * kLatent + nb * kN + 8 * lane) = make_uint4(b0.x, b0.y, b1.x, b1.y);
  }
}

template <int K2, bool IL = false>
__global__ void __launch_bounds__(kThreads, 2) k_dn(const Args A) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int rows[kRows], last[kRows];
  if ((int)blockIdx.y >= A.a.info[0]) return;
  const int4 it = A.a.items[blockIdx.y];
  if (threadIdx.x < kRows) rows[threadIdx.x] = (int)threadIdx.x < it.z ? A.a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  switch ((it.z + 15) >> 4) {
    case 1: run<K2, IL, 1>(A, it, smem, rows, last); break;
    case 2: run<K2, IL, 2>(A, it, smem, rows, last); break;
    case 3: run<K2, IL, 3>(A, it, smem, rows, last); break;
    default: run<K2, IL, 4>(A, it, smem, rows, last); break;
  }
}

// tokens without a valid slot: k_comb's zero row (no down CTA ever completes them)
__global__ void __launch_bounds__(256) k_zero(const int* __restrict__ ids, int T, bf16* __restrict__ yl) {
  const int tok = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tok >= T || n_valid(ids, tok) > 0) return;
  for (int c = 8 * lane; c < kLatent; c += 256) *reinterpret_cast<uint4*>(yl + size_t(tok) * kLatent + c) = make_uint4(0, 0, 0, 0);
}

}  // namespace p271
