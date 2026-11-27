// dhead.h — the DFly draft head (P210 draft_subhead, model/dfly.cc): an int8 copy of the whole lm_head, read only at
// a list of vocabulary rows, for the 5 drafts' greedy argmax. Drafting only: verification keeps the exact EXL3 head,
// so this head and its list decide which drafts are proposed (the acceptance), never the emitted tokens.
//
//   build (load, each rank its own half, then all-gathered: both ranks hold all kVocab rows):
//     W [3072, 60416] fp32 = the rank's lm_head on identity rows (exl3_linear: the effective weights in the input
//     basis — suh, both 128-Hadamards, svh folded in; the rotated identity's fp16 rounding is one common factor),
//     quantized per (token t, k group g of 256): s = max|w| / 127, q = rint(w / s) ∈ [−127, 127]
//     → q [kVocab][3072] int8 (token-major) + s [kVocab][12] fp32
//   logits (approximate): l[b, t] = Σ_g s[t][g] · (Σ_{k∈g} fp32(x[b][k]) · q[t][k])   one fixed chain per (b, t)
//   argmax: key(l, t) = ordered(fp32 bits of l) << 32 | (0xffffffff − t); the max key over the list — both ranks'
//     parts — is the largest logit, ties → the smallest token. Integer max: any grid, any order, the same token.
// Deterministic and batch-invariant (a row's token depends only on its x and the list).
//
// DraftHead — the head plus its list policy, after exllamav3's sparse_draft_head (dev @2d79ab5,
// exllamav3/modules/sparse_head.py, generator/generator.py _sparse_head_update): the list = the S tokens of the highest
// score; score = a running count of the tokens of each new sequence's history (its prompt: 0.2 a token) and of the
// tokens the rounds emit (1 a token), halved every 8192 emitted tokens, + a prior — the template's special tokens
// 120000 … 120043 always, then the lower BPE ids first (merge order; Hy4's ids are merge ranks + 256). Rebuilt before a
// drafting once a prompt came or 128 tokens were emitted since the last. Guard: while the emitted tokens' miss rate
// (not in the list they were drafted with; EMA over 512 tokens) is above HY4_DFLY_SUB_MISS the drafts take the full
// head (back below 0.8 × it); misses are counted either way. S = HY4_DFLY_SUB (read at each rebuild). Both ranks see
// the same tokens, so they build the same lists; the head is replicated (each rank quantizes its lm_head half, then
// all-gathered) and the list split in halves (rank r reads its half, one key a CTA all-gathered, both pick alike).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/common.h"

namespace hy4 {

class Comm;

constexpr int kDhGroup = 256, kDhGroups = kHidden / kDhGroup;  // scales a token row
constexpr int kDhRows = 8;                                     // x rows a launch (more: launches of ≤ 8)

// The part arrays' width: keys per row a rank (fixed per device: both ranks the same GPU; even)
int dhead_ctas();

// build: w [256][N] fp32 = W rows k0 … k0 + 255 (k0 = 256 · g) for tokens tok0 … tok0 + N − 1 → q, s of those rows
void dhead_quant(const float* w, int N, int g, int tok0, int8_t* q, float* sc, cudaStream_t s);

// part [B][dhead_ctas()] = the max key of each CTA's share of list[0 … n) (token ids, n ≥ 0) for rows x [B][ldx] bf16
void dhead_part(const int8_t* q, const float* sc, const int* list, int n, const bf16* x, int B, int ldx,
                uint64_t* part, cudaStream_t s);
// P252: lg[b · ldl + j] = the logit l[b, list[j]] (the value whose key dhead_part takes) for j < n
void dhead_logits(const int8_t* q, const float* sc, const int* list, int n, const bf16* x, int B, int ldx, float* lg,
                  int ldl, cudaStream_t s);
// P252: out [B][kVocab] fp32: out[b][v] = both[b · ldb + pos[v]] where pos[v] ≥ 0, −inf elsewhere
void dhead_qfill(const float* both, int ldb, const int* pos, int B, float* out, cudaStream_t s);
// out[b] = the token of the max key of both [b][w] (w = 2 · dhead_ctas(): both ranks' parts)
void dhead_pick(const uint64_t* both, int B, int w, int* out, cudaStream_t s);

// P250 prob_draft: qs[(slot[b] · kDflyLayers + step) · V …] = lg[b · V …] for b < B (a drafting step's fp32 rows into
// each slot's draft rows, kept until that slot's verify; a plain copy). V % 4 == 0, 16-B aligned rows; slot: device [B]
void dhead_qrows(const float* lg, int B, int V, const int* slot, int step, float* qs, cudaStream_t s);

// P394 draft_argmax: part[b · kArgParts + g] = the largest argmax key of CTA g's slice of row b of lg (row stride ld,
// Vh values, token ids off … off + Vh − 1) — key(v, t) = ord(v) << 32 | (0xffffffff − t), ord the order-preserving
// fp32 bits with −0 as +0 and every NaN above +inf: the max key over both ranks' parts (dhead_pick) is torch.argmax of
// the full row (sample_rows' greedy token: the first maximum, a NaN the maximum). Integer max: any grid, same token.
constexpr int kArgParts = 8;
void dhead_argpart(const float* lg, int B, int ld, int Vh, int off, uint64_t* part, cudaStream_t s);

// P395 draft_hpre — exl3_linear split by its k groups (S = exl3_split: the chain of exl3.h): dhead_groups writes the
// fp32 partial of groups g0 … g1 − 1 for rows x [M ≤ 8][ldx] (each group's MMA chain from +0 over its k tiles, the A
// fragments rot128 of those rows — P185's partial rows) to z[((g − g0)·zM + zr + m)·out …]; dhead_gfinish sums all S
// groups of each row in order v = G0, v += G1, … — groups g < ga from za (slabs of Ma rows, row ra + m), the others
// from zb (slabs of Mb rows, row m) — and finishes to bf16: bitwise exl3_linear's bf16 output whenever every partial
// came from these rows. Groups whose k range lies in the first half of x need only that half: computed ahead.
// w2 (optional, the same shape and K): a second matrix on the same rows in the same launch (its own partials z2 / za2 /
// zb2, output y2) — the correction's gate and up.
int dhead_groups_of(const Exl3Mat& w);
void dhead_groups(const Exl3Mat& w, const Exl3Mat* w2, const bf16* x, int M, int ldx, int g0, int g1, float* z,
                  float* z2, int zM, int zr, cudaStream_t s);
void dhead_gfinish(const Exl3Mat& w, const Exl3Mat* w2, const float* za, const float* za2, int Ma, int ra, int ga,
                   const float* zb, const float* zb2, int Mb, int M, bf16* y, bf16* y2, cudaStream_t s);

// P396 draft_l2pf: L2 prefetch (cp.async.bulk.prefetch, one block, paced at gbps GB/s; 0: at once) of up to `bytes`
// of each EXL3 matrix in the order its decode-size kernel consumes them — k step i = 0, 1, … of every k group from g0
// in turn, each the row segment of the first ncb column blocks (≤ 0: all; the grid's first wave). Loads into L2 only,
// writes nothing: no kernel's bits change.
constexpr int kPfMats = 4;
struct DhPf {
  const Exl3Mat* w;
  size_t bytes;
  int ncb = 0, g0 = 0;
};
void dhead_l2pf(const DhPf* ms, int n, double gbps, cudaStream_t s);

class DraftHead {
 public:
  ~DraftHead();
  // the int8 head of lm (this rank's EXL3 half), for up to `rows` x rows a call; collective (both ranks)
  void build(const Exl3Mat& lm, Comm& comm, int rank, int rows, cudaStream_t s);
  bool built() const { return built_; }
  // the patch's state at a call: an off → on switch (or a new HY4_DFLY_SUB) starts the counts, guard, stats again
  void state(bool on);
  void prompt(const std::vector<int>& toks);   // a new sequence's history (spec_first)
  void emitted(const std::vector<int>& toks);  // the tokens a round emitted
  // before a drafting: rebuild the list if due (upload on s); true = the drafts take the list (the guard)
  bool use(cudaStream_t s);
  // out[b] = the list's argmax for rows x [B][ldx] bf16; collective (one all-gather of B · 2G keys)
  void argmax(const bf16* x, int B, int ldx, int* out, cudaStream_t s);
  // P252 draft_subq: rows out [B][kVocab] fp32 = the list's logits l (those argmax compares) at its tokens, −inf
  // elsewhere — a draft distribution over the list (deterministic, batch-invariant; both ranks the same rows);
  // collective (one all-gather of B · ⌈n/2⌉ floats)
  void logits(const bf16* x, int B, int ldx, float* out, cudaStream_t s);
  int size() const { return n_; }
  std::string stats(bool reset);  // one line for the log

 private:
  void start();
  void rebuild(cudaStream_t s);
  Comm* comm_ = nullptr;
  int rank_ = 0, rows_ = 0;
  int8_t* q_ = nullptr;   // [kVocab][3072]
  float* sc_ = nullptr;   // [kVocab][12]
  int* list_ = nullptr;   // [kVocab]
  uint64_t *part_ = nullptr, *both_ = nullptr;  // [rows][G], [rows][2G]
  float *lc_ = nullptr, *lb_ = nullptr;          // P252: [rows][⌈V/2⌉], [rows][2·⌈V/2⌉]
  int* pos_ = nullptr;                           // P252: [kVocab] token → list index, −1 outside
  std::vector<int> pos_h_;
  bool built_ = false, was_on_ = false, dirty_ = true, mode_ = true;
  int n_ = 0, S_ = 0;
  std::vector<float> cnt_;
  std::vector<int> lst_;
  std::vector<uint8_t> mem_;
  long since_ = 0, since_decay_ = 0;
  double miss_ = 0;
  long looks_ = 0, misses_ = 0, rebuilds_ = 0, sub_ = 0, full_ = 0;
};

}  // namespace hy4
