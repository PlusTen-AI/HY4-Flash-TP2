// p421_idx_score.cuh — P2117 idx_score3: P2114's keys-as-A score kernel (k_score2) with a leaner per-row epilogue, for
// all three modes (fp32 scores, sample okeys, candidates ≥ T0). Included by indexpool.cu after p330_idx_sel.cuh
// (uses its constants and helpers). Selected by p330::select / profile / idx_score_p330 when patch::on(idx_score3).
//
// Same bits as k_score2: the same key / query fragments, the same 16 MMAs a row (k split, chains from 0), the same
// per-head terms w_h · relu(d_h) and pair sums P_t4 = s_2t4 + s_2t4+1, the same head-sum tree (P0 + P1) + (P2 + P3)
// (IEEE adds commute, so which lane adds which side does not change a bit), × s_g. Scheduling only:
//  - transposed reduction: of the warp's 4 groups a lane row (tile u, g | g + 8), lane t4 ends with group G_t4
//    (G0 = (0, g), G1 = (0, g + 8), G2 = (1, g), G3 = (1, g + 8)): xor 1 exchanges the two groups the pair partner
//    keeps, xor 2 the one it owns — 3 shuffles + 3 adds a lane instead of 8 + 8, and each group's okey / store /
//    T0 test once (one lane) instead of on 2 of 4 lanes
//  - rows in a software pipeline: row r + 1's MMAs issued before row r's epilogue (two accumulator / query register
//    sets, the loop body one basic block — rows past the tile's last clamped to it, their results unused), so a
//    warp's epilogue runs under its own MMAs; branch-free appends (mode 2: one ballot, the slot atomic a row ahead as
//    k_score2, predicated stores)
// Why k_score2 ran at ~55% of the e4m3 MMA peak (204 TFLOPS measured): on GB10 the time fits 17.6 clk per QMMA plus
// ~1 clk per other instruction per SMSP (k_score2 / k_score3 v1 / this: 231 / 158 / 145 instructions a warp row of 16
// QMMAs → 18.5 / 15.9 / 15.4 ms modelled vs 20.0 / 16.3 / 15.7 measured, 4096 rows at 1M) — the epilogue does not
// hide under the MMAs, so the instruction count is the lever (floor: the MMAs alone, 10.2 ms there).
namespace p421 {

using p330::kCG;
using p330::kCR;
using p330::sample_count;
using p330::sample_lg;

template <int kMode>
__global__ void __launch_bounds__(256, 2) k_score3(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                   const IdxSeq* __restrict__ seqs, int B, int r0, int nrows, IdxCache c,
                                                   int st, float* __restrict__ L, uint32_t* __restrict__ Lk, int ldl,
                                                   const uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                   uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld) {
  __shared__ int sul[kCR];
  int t = blockIdx.y, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kCR - 1) / kCR : 0;
    if (t < nt) {
      si = i, tr0 = a + kCR * t, tn = min(kCR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;
  const IdxSeq q = seqs[si];
  const int ulmax = idx_local_groups((q.pos0 + tr0 + tn - 1 - q.row0) / 4, c.rank, c.nrank);
  const int imax = kMode == 1 ? sample_count(ulmax, st) : ulmax;
  if (blockIdx.x * kCG >= imax) return;
  if (threadIdx.x < tn) {
    const int ul = idx_local_groups((q.pos0 + tr0 + int(threadIdx.x) - q.row0) / 4, c.rank, c.nrank);
    sul[threadIdx.x] = kMode == 1 ? sample_count(ul, st) : ul;
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int odd = t4 & 1, hi = t4 >> 1;
  const int i0 = blockIdx.x * kCG + 32 * w;
  if (i0 >= imax) return;
  const uint8_t* base = c.pool + (size_t)q.slot * c.slot_pages * kIdxPage;
  uint32_t ka[2][8], kb[2][8];
  float sown = 0.f;
  int gown = 0;
  const int iown = i0 + 16 * hi + g + 8 * odd;  // the lane's own group (index space of the mode)
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int ia = i0 + 16 * u + g, ib = ia + 8;
    const int la = kMode == 1 ? sample_lg(ia, st) : ia, lb = kMode == 1 ? sample_lg(ib, st) : ib;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
    float sa = 0.f, sb = 0.f;
    if (ia < imax) {
      const uint8_t* pg = base + (size_t)(la >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * 128 + 32 * t4);
      v0 = __ldg(p), v1 = __ldg(p + 1);
      sa = reinterpret_cast<const float*>(pg + 64 * 128)[la & 63];
    }
    if (ib < imax) {
      const uint8_t* pg = base + (size_t)(lb >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * 128 + 32 * t4);
      v2 = __ldg(p), v3 = __ldg(p + 1);
      sb = reinterpret_cast<const float*>(pg + 64 * 128)[lb & 63];
    }
    ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
    ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
    kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
    kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
    if (u == hi) {
      sown = odd ? sb : sa;
      gown = idx_global(odd ? lb : la, c.rank, c.nrank);
    }
  }
  int rs = 0;
  while (rs < tn && sul[rs] <= i0) rs++;
  if (rs >= tn) return;
  // rows in a software pipeline: row rr + 1's 16 MMAs are issued before row rr's epilogue (two accumulator sets,
  // one basic block: no branch in the loop body — rows past the tile's last are clamped to it and their results
  // never used), so the warp's own epilogue runs under its MMAs
  auto ldx = [&](int rr, uint4 (&x)[4]) {
    const int r = tr0 + min(rr, tn - 1);
    const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g) * kIdxDim + 32 * t4);
    const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g + 8) * kIdxDim + 32 * t4);
    x[0] = __ldg(qa), x[1] = __ldg(qa + 1), x[2] = __ldg(qb), x[3] = __ldg(qb + 1);
  };
  auto ldw = [&](int rr, float2 (&wv)[2], uint64_t& tq) {
    const int r = tr0 + min(rr, tn - 1);
    wv[0] = __ldg(reinterpret_cast<const float2*>(wq + r * kIdxHeads + 2 * t4));
    wv[1] = __ldg(reinterpret_cast<const float2*>(wq + r * kIdxHeads + 8 + 2 * t4));
    if (kMode == 2) tq = __ldg(T0 + (r - r0));
  };
  auto mma = [&](const uint4 (&x)[4], float (&d)[2][2][4]) {
    const uint32_t b0[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
    const uint32_t b1[8] = {x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int j = 0; j < 4; j++) d[u][h][j] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int u = 0; u < 2; u++) {
        mma_e4m3(d[u][0], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b0[2 * kk], b0[2 * kk + 1]);
        mma_e4m3(d[u][1], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b1[2 * kk], b1[2 * kk + 1]);
      }
  };
  // mode 2: appends of the previous row (its slot's atomic issued then); predicated PTX (no branch)
  unsigned pm = 0;
  int pat = 0;
  uint32_t pk = 0;
  size_t prow = 0;
  const unsigned lt = (1u << lane) - 1;
  auto epi = [&](int rr, const float (&d)[2][2][4], const float2 (&wv)[2], uint64_t tq) {
    const int r = tr0 + rr, bound = sul[rr];
    // pair sums P_t4 of the 4 groups G = 2u + h (h = 0: group g, 1: g + 8), as k_score2's `sum`
    float P[4];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float e0 = __fadd_rn(__fmul_rn(wv[0].x, fmaxf(d[u][0][2 * h], 0.f)),
                                   __fmul_rn(wv[1].x, fmaxf(d[u][1][2 * h], 0.f)));
        const float e1 = __fadd_rn(__fmul_rn(wv[0].y, fmaxf(d[u][0][2 * h + 1], 0.f)),
                                   __fmul_rn(wv[1].y, fmaxf(d[u][1][2 * h + 1], 0.f)));
        P[2 * u + h] = __fadd_rn(e0, e1);
      }
    // xor 1: keep G_odd, G_2+odd; xor 2: keep G_t4
    const float r0v = __shfl_xor_sync(kFull, odd ? P[0] : P[1], 1);
    const float r1v = __shfl_xor_sync(kFull, odd ? P[2] : P[3], 1);
    const float q0 = __fadd_rn(odd ? P[1] : P[0], r0v), q1 = __fadd_rn(odd ? P[3] : P[2], r1v);
    const float rv = __shfl_xor_sync(kFull, hi ? q0 : q1, 2);
    const float v = __fmul_rn(__fadd_rn(hi ? q1 : q0, rv), sown);
    const bool ok = iown < bound;
    if (kMode == 0) {
      if (ok) L[(size_t)(r - r0) * ldl + iown] = v;
    } else if (kMode == 1) {
      if (ok) Lk[(size_t)(r - r0) * ldl + iown] = okey(v);
    } else {
      const uint32_t kv = okey(v);
      const bool keep = ok && key64(kv, gown) >= tq;
      {  // the previous row's appends
        const int at = __shfl_sync(kFull, pat, 0);
        const size_t o = prow + at + __popc(pm & lt);
        const uint32_t sel = pm >> lane & 1;
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %0, 0;\n@p st.global.u32 [%1], %2;\n@p st.global.u32 [%3], %4;\n}\n"
                     ::"r"(sel), "l"(ck + o), "r"(pk), "l"(cg + o), "r"(gown) : "memory");
      }
      pm = __ballot_sync(kFull, keep);
      pk = kv, prow = (size_t)(r - r0) * cand_ld;
      const uint32_t go = (lane == 0 && pm) ? 1u : 0u;
      int na = pat;
      asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p atom.global.add.u32 %0, [%2], %3;\n}\n"
                   : "+r"(na) : "r"(go), "l"(cnt + (r - r0)), "r"(__popc(pm)) : "memory");
      pat = na;
    }
  };
  uint4 x0[4], x1[4];
  float2 w0[2], w1[2];
  uint64_t t00 = 0, t01 = 0;
  float d0[2][2][4], d1[2][2][4];
  int rr = rs;
  ldx(rr, x0), ldw(rr, w0, t00);
  mma(x0, d0);
  ldx(rr + 1, x1), ldw(rr + 1, w1, t01);
  for (; rr + 1 < tn; rr += 2) {
    mma(x1, d1);  // row rr + 1
    ldx(rr + 2, x0);
    epi(rr, d0, w0, t00);
    ldw(rr + 2, w0, t00);
    mma(x0, d0);  // row rr + 2 (clamped past the last: unused)
    ldx(rr + 3, x1);
    epi(rr + 1, d1, w1, t01);
    ldw(rr + 3, w1, t01);
  }
  if (rr < tn) epi(rr, d0, w0, t00);
  if (kMode == 2) {
    const int at = __shfl_sync(kFull, pat, 0);
    if (pm >> lane & 1) {
      const size_t o = prow + at + __popc(pm & lt);
      ck[o] = pk, cg[o] = gown;
    }
  }
}

}  // namespace p421
