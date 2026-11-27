// p330_idx_sel.cuh — P330 idx_pf_sel: prefill idx_select by a sampled lower bound, and the keys-as-A score kernel
// that P332 (idx_score_pf) also uses in the base path (included by indexpool.cu inside its anonymous namespace, after
// the base selection code it reuses: okey, key64, radix_kth, list_tail).
//
// Per row (local groups n = ul, K = min(511, n)), in passes of the rows the workspace holds (n·8 B a row of candidate
// room: every group could be one, so no count can overflow):
//   1. sample: the scores of the groups on local pages lp ≡ 0 (mod st) → okeys at sample index j = (lp / st)·64 + lg & 63
//   2. T0 = the 511th largest key64 of the sample (0 when the sample has ≤ 511): the row's 511th key over all groups is
//      ≥ T0, so every group of the exact top K has key64 ≥ T0
//   3. every group scored again; (okey, g) with key64 ≥ T0 appended to the row's candidates (order: any; one atomic a
//      warp and row, its result used a row later)
//   4. the top K candidates by key64 (radix_kth: unique keys, one set whatever the order), sorted by g → the base's
//      list (the merge tree's input / output format)
// Scores: keys as the MMA A operand (16 groups × 32 of k), queries as B (8 heads), the same k split per MMA step as the
// base (step kk: dims 32t + 8kk … + 7), the same per-head terms w_h · relu(d_h) and the same head-sum tree
// ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)), s_h = a_h + a_{h+8}, × s_g — the base's bits (test_indexpool).
namespace p330 {

constexpr int kCG = 256;     // groups per CTA: 8 warps × 2 tiles of 16
constexpr int kCR = 64;      // rows per CTA (one sequence)
constexpr int kMinN = 12288;  // the path runs when the last row has ≥ this many local groups (below: the base wins)

// sample page stride (measured at 128K … 512K, 4096 rows): the least pow2 ≥ 4 with a sample of ≤ 132 pages, ≥ 16
// above 34K local groups
__host__ __device__ inline int stride_for(int nmax) {
  const int pages = (nmax + 63) >> 6;
  int st = nmax > 34816 ? 16 : 4;
  while ((pages + st - 1) / st > 132) st <<= 1;
  return st;
}
__host__ __device__ inline int sample_count(int ul, int st) {  // sample groups below local count ul
  const int fp = ul >> 6, rem = ul & 63;
  return 64 * ((fp + st - 1) / st) + (fp % st == 0 ? rem : 0);
}
__device__ __forceinline__ int sample_lg(int j, int st) { return ((j >> 6) * st) << 6 | (j & 63); }

// kMode 0: fp32 scores at local index (as idx_score); 1: okeys at sample index; 2: candidates (key64 ≥ T0) appended.
// Block = 256 groups (warp w: tiles of 16 at 32w, 32w + 16) × ≤ 64 rows of one sequence; the rows' bounds in shared
// memory; per row the next row's queries loaded under this row's 16 MMAs.
template <int kMode>
__global__ void __launch_bounds__(256, 2) k_score2(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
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
  const int imax = kMode == 1 ? sample_count(ulmax, st) : ulmax;  // index space: sample or local
  if (blockIdx.x * kCG >= imax) return;
  if (threadIdx.x < tn) {
    const int ul = idx_local_groups((q.pos0 + tr0 + int(threadIdx.x) - q.row0) / 4, c.rank, c.nrank);
    sul[threadIdx.x] = kMode == 1 ? sample_count(ul, st) : ul;
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int i0 = blockIdx.x * kCG + 32 * w;
  if (i0 >= imax) return;
  // the warp's 2 × 16 groups: A fragments (rows g, g + 8 of each tile), scales, global groups
  const uint8_t* base = c.pool + (size_t)q.slot * c.slot_pages * kIdxPage;
  uint32_t ka[2][8], kb[2][8];
  float sa[2], sb[2];
  int ga[2], gb[2];
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int ia = i0 + 16 * u + g, ib = ia + 8;
    const int la = kMode == 1 ? sample_lg(ia, st) : ia, lb = kMode == 1 ? sample_lg(ib, st) : ib;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
    sa[u] = sb[u] = 0.f;
    if (ia < imax) {
      const uint8_t* pg = base + (size_t)(la >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * 128 + 32 * t4);
      v0 = __ldg(p), v1 = __ldg(p + 1);
      sa[u] = reinterpret_cast<const float*>(pg + 64 * 128)[la & 63];
    }
    if (ib < imax) {
      const uint8_t* pg = base + (size_t)(lb >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * 128 + 32 * t4);
      v2 = __ldg(p), v3 = __ldg(p + 1);
      sb[u] = reinterpret_cast<const float*>(pg + 64 * 128)[lb & 63];
    }
    ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
    ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
    kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
    kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
    ga[u] = idx_global(la, c.rank, c.nrank), gb[u] = idx_global(lb, c.rank, c.nrank);
  }
  int rs = 0;  // rows ascend in bound: skip those that see none of the warp's groups
  while (rs < tn && sul[rs] <= i0) rs++;
  if (rs >= tn) return;
  auto ldq = [&](int r, uint4 (&x)[4], float2 (&wv)[2]) {
    const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g) * kIdxDim + 32 * t4);
    const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g + 8) * kIdxDim + 32 * t4);
    x[0] = __ldg(qa), x[1] = __ldg(qa + 1), x[2] = __ldg(qb), x[3] = __ldg(qb + 1);
    wv[0] = *reinterpret_cast<const float2*>(wq + r * kIdxHeads + 2 * t4);
    wv[1] = *reinterpret_cast<const float2*>(wq + r * kIdxHeads + 8 + 2 * t4);
  };
  uint4 xq[4];
  float2 wv[2];
  ldq(tr0 + rs, xq, wv);
  uint64_t tq = kMode == 2 ? T0[tr0 + rs - r0] : 0;
  // mode 2: the previous row's appends wait for its slot (the atomic issued a row earlier, its latency under this
  // row's MMAs)
  int pat = 0;
  unsigned pm0 = 0, pm1 = 0;
  uint32_t pk[2] = {0, 0};
  int pg[2] = {0, 0};
  size_t prow = 0;
  auto flush = [&]() {
    if (pm0 | pm1) {
      const int at = __shfl_sync(kFull, pat, 0);
      const size_t o = prow + at;
      const unsigned lt = (1u << lane) - 1;
      if (pm0 >> lane & 1) ck[o + __popc(pm0 & lt)] = pk[0], cg[o + __popc(pm0 & lt)] = pg[0];
      if (pm1 >> lane & 1) ck[o + __popc(pm0) + __popc(pm1 & lt)] = pk[1], cg[o + __popc(pm0) + __popc(pm1 & lt)] = pg[1];
    }
  };
  for (int rr = rs; rr < tn; rr++) {
    const int r = tr0 + rr, bound = sul[rr];
    const uint32_t b0[8] = {xq[0].x, xq[0].y, xq[0].z, xq[0].w, xq[1].x, xq[1].y, xq[1].z, xq[1].w};
    const uint32_t b1[8] = {xq[2].x, xq[2].y, xq[2].z, xq[2].w, xq[3].x, xq[3].y, xq[3].z, xq[3].w};
    const float2 w0 = wv[0], w1 = wv[1];
    const uint64_t t0r = tq;
    if (rr + 1 < tn) {
      ldq(r + 1, xq, wv);
      if (kMode == 2) tq = T0[r + 1 - r0];
    }
    float d[2][2][4];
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
    // lane (g, t4) of tile u: heads 2t4, 2t4 + 1 (d[u][0]) and 2t4 + 8, 2t4 + 9 (d[u][1]) of groups g (j = 0, 1) and
    // g + 8 (j = 2, 3); after the two xor folds every lane holds both groups' scores
    float res[2][2];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float e0 = __fadd_rn(__fmul_rn(w0.x, fmaxf(d[u][0][2 * h], 0.f)), __fmul_rn(w1.x, fmaxf(d[u][1][2 * h], 0.f)));
        const float e1 =
            __fadd_rn(__fmul_rn(w0.y, fmaxf(d[u][0][2 * h + 1], 0.f)), __fmul_rn(w1.y, fmaxf(d[u][1][2 * h + 1], 0.f)));
        float sum = __fadd_rn(e0, e1);
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, 1));
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, 2));
        res[u][h] = __fmul_rn(sum, h ? sb[u] : sa[u]);
      }
    // lane t4 = 0 stores group g, t4 = 1 group g + 8 (of each tile)
    const bool mine = t4 < 2;
    bool keep[2];
    uint32_t kv[2];
    int gv[2];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const int ix = i0 + 16 * u + g + 8 * t4;
      const bool ok = mine && ix < bound;  // (bound ≤ imax)
      const float v = t4 ? res[u][1] : res[u][0];
      kv[u] = okey(v), gv[u] = t4 ? gb[u] : ga[u];
      if (kMode == 0) {
        if (ok) L[(size_t)(r - r0) * ldl + ix] = v;
      } else if (kMode == 1) {
        if (ok) Lk[(size_t)(r - r0) * ldl + ix] = kv[u];
      }
      keep[u] = kMode == 2 && ok && key64(kv[u], gv[u]) >= t0r;
    }
    if (kMode == 2) {
      flush();
      pm0 = __ballot_sync(kFull, keep[0]), pm1 = __ballot_sync(kFull, keep[1]);
      pk[0] = kv[0], pk[1] = kv[1], pg[0] = gv[0], pg[1] = gv[1], prow = (size_t)(r - r0) * cand_ld;
      if ((pm0 | pm1) && lane == 0) pat = atomicAdd(cnt + (r - r0), __popc(pm0) + __popc(pm1));
    }
  }
  if (kMode == 2) flush();
}

// T0 and the top K: one 256-thread block a row, the base's radix_kth straight over the global (L2) arrays (small
// shared memory: many rows an SM).
// sample keys Lk [rows][ldl] → T0 (0 when the sample has ≤ 511); cnt = 0
__global__ void __launch_bounds__(256) k_t0g(const uint32_t* __restrict__ Lk, int ldl, const IdxSeq* __restrict__ seqs,
                                             int B, int r0, IdxCache c, int st, uint64_t* __restrict__ T0,
                                             int* __restrict__ cnt) {
  __shared__ RadixSh sh;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : idx_local_groups((seqs[si].pos0 + r - seqs[si].row0) / 4, c.rank, c.nrank);
  const int n = sample_count(ul, st);
  if (tid == 0) cnt[blockIdx.x] = 0;
  if (n <= kTop) {
    if (tid == 0) T0[blockIdx.x] = 0;
    return;
  }
  const int rank = c.rank, nrank = c.nrank;
  auto gof = [=](int i) { return idx_global(sample_lg(i, st), rank, nrank); };
  const uint64_t T = radix_kth(Lk + (size_t)blockIdx.x * ldl, n, gof, kTop, sh);
  if (tid == 0) T0[blockIdx.x] = T;
}
// candidates ck / cg [rows][ld] (cnt each) → the top K by key64, sorted by g (bitonic over 512, pads g = INT_MAX) →
// cand list [row][512]
__global__ void __launch_bounds__(256) k_cselg(const uint32_t* __restrict__ ck, const int* __restrict__ cg, long ld,
                                               const int* __restrict__ cnt, const IdxSeq* __restrict__ seqs, int B,
                                               int r0, IdxCache c, IdxCand* __restrict__ out) {
  __shared__ RadixSh sh;
  __shared__ uint32_t sk[512];
  __shared__ int sg[512];
  __shared__ int nsel;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : idx_local_groups((seqs[si].pos0 + r - seqs[si].row0) / 4, c.rank, c.nrank);
  const int K = min(kTop, ul), cn = cnt[blockIdx.x];
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  auto gof = [=](int i) { return gr[i]; };
  const uint64_t T = cn > K ? radix_kth(kr, cn, gof, K, sh) : 0;
  if (tid == 0) nsel = 0;
  __syncthreads();
  for (int i = tid; i < cn; i += 256) {
    const uint32_t k = kr[i];
    const int g = gr[i];
    if (key64(k, g) >= T) {
      const int at = atomicAdd(&nsel, 1);
      sk[at] = k, sg[at] = g;
    }
  }
  __syncthreads();
  for (int i = K + tid; i < 512; i += 256) sk[i] = 0, sg[i] = INT_MAX;
  __syncthreads();
  for (int k = 2; k <= 512; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int i = tid + 256 * h, ixj = i ^ j;
        if (ixj > i) {
          const bool up = (i & k) == 0;
          const int a = sg[i], b = sg[ixj];
          if ((a > b) == up) {
            sg[i] = b, sg[ixj] = a;
            const uint32_t t = sk[i];
            sk[i] = sk[ixj], sk[ixj] = t;
          }
        }
      }
      __syncthreads();
    }
  IdxCand* o = out + (size_t)blockIdx.x * kIdxList;
  for (int i = tid; i < K; i += 256) o[i] = {sk[i], sg[i]};
  list_tail(o, K);
}

}  // namespace p330
#include "kernels/indexpool/p421_idx_score.cuh"  // P421 idx_score3
namespace p330 {

// the score kernel of mode kMode: k_score2, or P421's k_score3 (same bits)
template <int kMode>
inline void score(dim3 grid, cudaStream_t s, const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0,
                  int nrows, IdxCache c, int st, float* L, uint32_t* Lk, int ldl, const uint64_t* T0, int* cnt,
                  uint32_t* ck, int* cg, long cand_ld) {
  if (patch::on(patch::idx_score3))
    p421::k_score3<kMode><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, nrows, c, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
  else
    k_score2<kMode><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, nrows, c, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
}

inline int g_st = 0;    // tests: the sample stride (0: stride_for)
inline int g_rows = 0;  // tests: at most this many rows a pass (0: what the workspace holds)
inline int g_minn = 0;  // tests: the path from this many local groups (0: kMinN)

struct Plan {
  int st, nmax, ldk, ldc;
  size_t per_row;
};
inline Plan plan(int max_pos, int rank, int nrank) {
  Plan p;
  p.nmax = std::max(1, idx_local_groups(max_pos / 4, rank, nrank));
  p.st = g_st ? g_st : stride_for(p.nmax);
  p.ldk = round_up(sample_count(p.nmax, p.st), 4);
  p.ldc = round_up(p.nmax, 2);
  p.per_row = size_t(p.ldk) * 4 + size_t(p.ldc) * sizeof(IdxCand) + 16;
  return p;
}

// true: done (the patch ran); false: the caller runs the base
inline bool select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                   IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s) {
  const Plan p = plan(max_pos, c.rank, c.nrank);
  if (M <= 64 || p.nmax < (g_minn ? g_minn : kMinN)) return false;
  int P = int(std::min<size_t>(M, ws_bytes / p.per_row));
  if (P < std::min(M, 64)) return false;
  if (g_rows) P = std::min(P, g_rows);
  char* w = static_cast<char*>(ws);
  uint64_t* T0 = reinterpret_cast<uint64_t*>(w);
  int* cnt = reinterpret_cast<int*>(w + size_t(P) * 8);
  uint32_t* ck = reinterpret_cast<uint32_t*>(w + size_t(P) * 16);
  int* cg = reinterpret_cast<int*>(ck + size_t(P) * p.ldc);
  uint32_t* Lk = reinterpret_cast<uint32_t*>(cg + size_t(P) * p.ldc);
  const int ns = sample_count(p.nmax, p.st);
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    const int ty = cdiv(rows, kCR) + B;
    score<1>(dim3(cdiv(ns, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, Lk, p.ldk, nullptr, nullptr,
             nullptr, nullptr, 0);
    k_t0g<<<rows, 256, 0, s>>>(Lk, p.ldk, seqs, B, r0, c, p.st, T0, cnt);
    score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
             p.ldc);
    k_cselg<<<rows, 256, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c, cand + (size_t)r0 * kIdxList);
  }
  return true;
}

// tests: select() stage by stage, ms summed over passes: [sample score, T0, main score, select, main score with no
// candidate kept (T0 = max: the scores alone)]
__global__ void k_tmax(uint64_t* T0, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) T0[i] = ~0ull;
}
inline void profile(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                    IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s, float* ms) {
  const Plan p = plan(max_pos, c.rank, c.nrank);
  int P = int(std::min<size_t>(M, ws_bytes / p.per_row));
  if (g_rows) P = std::min(P, g_rows);
  char* w = static_cast<char*>(ws);
  uint64_t* T0 = reinterpret_cast<uint64_t*>(w);
  int* cnt = reinterpret_cast<int*>(w + size_t(P) * 8);
  uint32_t* ck = reinterpret_cast<uint32_t*>(w + size_t(P) * 16);
  int* cg = reinterpret_cast<int*>(ck + size_t(P) * p.ldc);
  uint32_t* Lk = reinterpret_cast<uint32_t*>(cg + size_t(P) * p.ldc);
  const int ns = sample_count(p.nmax, p.st);
  cudaEvent_t e[6];
  for (auto& x : e) CUDA_CHECK(cudaEventCreate(&x));
  for (int i = 0; i < 5; i++) ms[i] = 0.f;
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    const int ty = cdiv(rows, kCR) + B;
    CUDA_CHECK(cudaEventRecord(e[0], s));
    score<1>(dim3(cdiv(ns, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, Lk, p.ldk, nullptr, nullptr,
             nullptr, nullptr, 0);
    CUDA_CHECK(cudaEventRecord(e[1], s));
    k_t0g<<<rows, 256, 0, s>>>(Lk, p.ldk, seqs, B, r0, c, p.st, T0, cnt);
    CUDA_CHECK(cudaEventRecord(e[2], s));
    score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
             p.ldc);
    CUDA_CHECK(cudaEventRecord(e[3], s));
    k_cselg<<<rows, 256, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c, cand + (size_t)r0 * kIdxList);
    CUDA_CHECK(cudaEventRecord(e[4], s));
    k_tmax<<<cdiv(rows, 256), 256, 0, s>>>(T0, rows);
    CUDA_CHECK(cudaEventRecord(e[4], s));
    score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
             p.ldc);
    CUDA_CHECK(cudaEventRecord(e[5], s));
    CUDA_CHECK(cudaEventSynchronize(e[5]));
    float t;
    for (int i = 0; i < 4; i++) {
      CUDA_CHECK(cudaEventElapsedTime(&t, e[i], e[i + 1]));
      ms[i] += t;
    }
    CUDA_CHECK(cudaEventElapsedTime(&t, e[4], e[5]));
    ms[4] += t;
  }
  for (auto& x : e) CUDA_CHECK(cudaEventDestroy(x));
}

}  // namespace p330
