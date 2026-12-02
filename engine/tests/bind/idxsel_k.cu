// Test kernels for kernels/idxsel (tests/test_idxsel.py): the library's selection kernels with two rules — 0: like
// GLM's indexer (top 512, the open pool as the tail, dense short rows, the count written), 1: like Hy4's IndexPool
// (top 511, the row's own group as the tail, a list's count in its last entry) — on caller-owned device buffers.
#include "kernels/idxsel/idxsel.cuh"

namespace PLUS_NS {
namespace {
struct RuleOpen {
  static constexpr int kTop = 512, kPool = 4, kLd = 2056;
  static constexpr bool kOwnTail = false, kCountLast = false, kDense = true, kCount = true;
};
struct RuleOwn {
  static constexpr int kTop = 511, kPool = 4, kLd = 2048;
  static constexpr bool kOwnTail = true, kCountLast = true, kDense = false, kCount = false;
};
template <class F>
void by_rule(int rule, F&& f) {
  if (rule == 0) f(RuleOpen{});
  else f(RuleOwn{});
}
using idxsel::Cand;
using idxsel::Seq;
}  // namespace

// dense path (k_sel0 + merge tree): fp32 scores L [rows][ldl] → out [rows][512]; la / lb: the tree's lists
void sel_dense(int rule, const float* L, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int nch,
               void* la, void* lb, void* out, cudaStream_t s) {
  by_rule(rule, [&](auto r) {
    idxsel::select_dense<decltype(r)>(L, ldl, (const Seq*)seqs, B, 0, rows, rank, nrank, nch, (Cand*)la, (Cand*)lb,
                                      (Cand*)out, false, s);
  });
}
// prefix levels (k_dsel; hist: the first level's counts gh [rows][2048] given)
void sel_dsel(int rule, const uint32_t* Lk, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int cap,
              const int* gh, void* out, cudaStream_t s) {
  by_rule(rule, [&](auto r) {
    using R = decltype(r);
    if (gh)
      idxsel::k_dsel<R, false, true><<<rows, idxsel::kDselThreads, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank,
                                                                           nrank, (Cand*)out, cap, gh);
    else
      idxsel::k_dsel<R><<<rows, idxsel::kDselThreads, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank,
                                                              (Cand*)out, cap, nullptr);
  });
}
// sampled bound's T0 (prefix: k_t0s, else k_t0) from the sample keys Lk [rows][ldl]; app: the sample's keys ≥ T0
// appended to ck / cg [rows][ld] (cnt)
void sel_t0(int rule, bool prefix, const uint32_t* Lk, int ldl, const void* seqs, int B, int rows, int rank, int nrank,
            int st, uint64_t* T0, int* cnt, uint32_t* ck, int* cg, long ld, int app, cudaStream_t s) {
  by_rule(rule, [&](auto r) {
    using R = decltype(r);
    if (prefix)
      idxsel::k_t0s<R><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank, st, T0, cnt,
                                                            ck, cg, ld, app);
    else
      idxsel::k_t0<R><<<rows, 256, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank, st, T0, cnt, ck, cg, ld, app);
  });
}
// the candidates' top K (prefix: k_csels, else k_csel) → out [rows][512]
void sel_csel(int rule, bool prefix, const uint32_t* ck, const int* cg, long ld, const int* cnt, const void* seqs,
              int B, int rows, int rank, int nrank, void* out, cudaStream_t s) {
  by_rule(rule, [&](auto r) {
    using R = decltype(r);
    if (prefix)
      idxsel::k_csels<R><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, ld, cnt, (const Seq*)seqs, B, 0, rank, nrank,
                                                              (Cand*)out);
    else
      idxsel::k_csel<R><<<rows, 256, 0, s>>>(ck, cg, ld, cnt, (const Seq*)seqs, B, 0, rank, nrank, (Cand*)out);
  });
}
// the final merge (two: k_merge2, else k_merge<final>): cand [nrank][M][512] → idx [M][kLd] (+ cnt)
void sel_merge(int rule, bool two, const void* cand, int nrank, const void* seqs, int B, int M, int* idx, int* cnt,
               cudaStream_t s) {
  by_rule(rule, [&](auto r) {
    using R = decltype(r);
    if (two)
      idxsel::k_merge2<R><<<M, idxsel::kM2Threads, 0, s>>>((const Cand*)cand, long(M) * idxsel::kList, nrank,
                                                           (const Seq*)seqs, B, idx, cnt);
    else idxsel::merge_final<R>((const Cand*)cand, nrank, (const Seq*)seqs, B, M, idx, cnt, false, s);
  });
}
int sel_ld(int rule) { return rule == 0 ? RuleOpen::kLd : RuleOwn::kLd; }

}  // namespace PLUS_NS
