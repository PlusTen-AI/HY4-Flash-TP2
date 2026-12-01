// model.h — one step of Hy4 flash on this rank (TP=2; docs/model.md, docs/design.md), kernels from src/kernels/*.
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive positions starting at the slot's history length
// (caches are positional; the caller continues a slot's sequence or resets it). Every rank makes the same calls in the
// same order (collectives in every layer). Output: fp32 logits [R, 120832] on both ranks (each rank computes its vocab
// half with lm_head, the halves are all-gathered).
//
// TP = 2 layout (results/runs/2026-11-27-session2/plan.md decision 4, tools/tensor_table.py):
//   DSA (12 layers): MLA latent rows and IndexPool keys split by position — token t on rank (t >> 8) & 1. Each rank
//     scores its own groups (local top-511 → all-gather → idx_merge: the same global list on both), attends with all 32
//     heads over its own positions (fp32 partials), the partials are exchanged and merged (attn_merge2), then 16 heads a
//     rank for W_UV · gate · o_proj (partial sums → bf16 all-reduce → post_proj_norm).
//   SWA (30 layers): KV replicated (a ring of kWindow + logit_rows rows a slot), heads 32 + 32.
//   MoE: router, latent projections replicated; every routed expert's and the shared expert's intermediate 768 + 768.
//   Engram: hash heads 0–7 on rank 0, 8–15 on rank 1 (each rank's table rows), partial projections all-reduced.
//   Every all-reduce of bf16 partials is bf16(a + b), then the RMSNorm that vLLM fuses with it.
#pragma once
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/comm.h"
#include "core/common.h"
#include "core/weights.h"
#include "kernels/attn/attn.h"
#include "kernels/engram/engram.h"
#include "kernels/exl3/exl3.h"
#include "kernels/ihc/ihc.h"
#include "kernels/indexpool/indexpool.h"
#include "kernels/moe/moe.h"
#include "kernels/sample/sample.h"

namespace hy4 {

// Debugging (model.cc chk): 0 off · 1 synchronize after every stage and name a failing kernel · 2 also time each
// stage (wall time since the previous one, synchronized) into a per-source-line table that prof_take returns and clears
struct ProfLine {
  std::string what;
  int line;
  double ms;
  long n;
};
void set_sync_mode(int m);
std::vector<ProfLine> prof_take();

// One sequence in speculative generation (DFly2, model/dfly.cc). pos = position of `last` (emitted, not yet through
// the target); drafts = the drafter's 5 proposals for positions pos + 1 … (greedy, from the target row that produced
// `last`: its final hidden and the IndexPool selections of layers 25 / 29 / 33 / 37 / 41). src_ok: the slot's kept
// draft source is that row (false after spec_last replaced `last`: the next round verifies none). cap (> 0): emit at most
// cap tokens this round (verify at most cap − 1 drafts; P250 prob_draft drafts — drawn from q — are all verified and
// the cap cuts the emitted tokens only, since a verify length chosen from random drafts would bias them). P250: a
// sampling sequence's drafts are drawn from the draft rows q with its own sampling. Sampling as kernels/sample: temp 0
// = greedy, top_k, top_p, min_p, penalties (target rows only; pen owned by the caller, cnt == null = off), seed
// (Philox key).
// conf: per draft the checkpoint's confidence head on its corrected hidden h' (model.dfly_layers.confidence_head:
// fp32 bias + Σ w·h', host, fixed order) — a logit trained towards P(the target accepts it | the drafts before it
// were); empty without the head. Read by the server's verify-length choice only (it never changes a token; with P250's
// drawn drafts a length chosen from it is not lossless — keep P230 off then).
struct SpecSeq {
  int slot = 0, pos = 0, last = 0, cap = 0;
  float temp = 0.f, top_p = 1.f, min_p = 0.f;
  int top_k = 0;
  float rep = 1.f, freq = 0.f, pres = 0.f;
  PenSeen pen{nullptr, nullptr, nullptr};
  uint64_t seed = 0;
  bool src_ok = false;
  std::vector<int> drafts;
  std::vector<float> conf;
  bool penal() const { return pen.cnt && (rep != 1.f || freq != 0.f || pres != 0.f); }
};
// spec_round wall time per phase (cudaEvents, ms summed over rounds): verify = the target step, accept = penalties +
// spec_accept, commit = history / rollback / draft source, draft = the drafter for the next round
struct SpecStats {
  double ms_verify = 0, ms_accept = 0, ms_commit = 0, ms_draft = 0;
  long rounds = 0, seqs = 0, rows = 0, verified = 0, accepted = 0, emitted = 0;
};

// P125 kv_pool: a step (or a spec round) needs pool chunks the pool does not have. Thrown before anything changed; both
// ranks throw at the same call (their accounting changes in step). The server admits requests by the pool, so this
// comes only when its accounting was wrong: it ends that slot's request and goes on.
struct KvFull : std::runtime_error {
  int slot;
  KvFull(int s, const std::string& m) : std::runtime_error(m), slot(s) {}
};

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0;
  std::string head_ip;   // the head's CX7 address (NCCL bootstrap)
  int port = 29611;
  int slots = 4;         // sequences with resident caches
  int ctx = 32768;       // tokens per slot (the caches' address ranges; memory as they grow)
  int max_rows = 4096;   // M per step (prefill chunk)
  int logit_rows = 64;   // rows that can get logits in one step (≥ a verify / copy round)
  int pool_tokens = 0;   // (kept for the binding's signature; the managed pool needs no warm-up room)
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  // ids / pos [M], slot [B], seq_start [B+1] (host). Returns device fp32 [R, 120832] (valid until the next step):
  // R = M if all_logits (M ≤ logit_rows), else the last row of each sequence (R = B); `rows` (non-empty) names the
  // logit rows instead (the gate). Each sequence's last row (when it gets logits) becomes its slot's draft source.
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows = {});
  int logit_rows_last() const { return last_rows_; }
  void reset(int slot);  // history 0 (P125: the slot's chunks go back)
  int history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, int n);  // test hook: the caller vouches for the caches (and the token history)
  void test_verify(bool v) { verify_ = v; }  // test hook: the next step()s are verify-kind (decode bits at any M)
  // Gate taps: rows (of the next steps, step-local indices) whose states are kept (device): resid [42][n][4][3072]
  // (after each layer), attn / ffn [42][n][3072] (sublayer outputs after their post norm), route [42][n][16] (expert
  // ids, slot order; layer 0 unset), engram [4][n][4][3072] (residual after the Engram update of layers 1, 11, 21,
  // 31), sel [12][n][2048] (IndexPool lists of the DSA layers), hidden [n][3072] (after hc_head + norm; rows that got
  // logits)
  void set_taps(const std::vector<int>& rows);
  int ntaps() const { return int(taps_.size()); }
  const bf16* tap_resid() const { return tap_r_; }
  const bf16* tap_attn() const { return tap_a_; }
  const bf16* tap_ffn() const { return tap_f_; }
  const int* tap_route() const { return tap_route_; }
  const bf16* tap_engram() const { return tap_e_; }
  const int* tap_sel() const { return tap_sel_; }
  const bf16* tap_hidden() const { return tap_h_; }
  // gate diagnostics: with taps on, layer dbg_layer's intermediates (inputs and outputs of each op) for the tapped rows,
  // this rank's view (local heads / columns), as raw rows; cleared by set_taps
  int dbg_layer = -1;
  struct Dbg {
    std::string name;
    void* p;
    int width;  // bytes a row
  };
  const std::vector<Dbg>& dbg() const { return dbg_; }
  cudaStream_t stream() const { return s_; }
  int rank() const { return c_.rank; }
  const EngineCfg& cfg() const { return c_; }

  // ---- Engram (layers 1, 11, 21, 31): this rank's hash heads' table rows (32 GB) into managed memory --------------
  void engram_init();
  bool engram() const { return eng_ready_; }

  // ---- P125 kv_pool: accounting of the growing caches (DSA MLA rows, IndexPool pages) in 2 MiB chunks -----------
  // The growing caches of all slots live in cudaMallocManaged arrays (preferred location + accessed by the GPU) of
  // ctx positions a slot: pages are taken as rows are written; reset / shrink discard a slot's range above its new
  // length (cudaMemDiscardBatchAsync). The pool counts chunks: a step needs every sequence's positions (+ kKvSlack)
  // covered (KvFull before anything changed when the pool has too few). kv_pool_init (both ranks, after engram_init /
  // dfly_init and a warm-up of the serving paths): every slot reset, then the pool holds the room left = min over both
  // nodes of MemFree − reserve_gib, at most max_gib (> 0) — the same chunk count on both ranks. Returns it (0: off).
  size_t kv_pool_init(double reserve_gib, double max_gib);
  bool kv_pool() const { return pool_on_; }
  size_t kv_need(long tokens) const;  // chunks one sequence of `tokens` positions takes (slack included)
  size_t kv_held(int slot) const;
  size_t kv_free() const;
  size_t kv_total() const { return pool_on_ ? kv_total_ : 0; }
  // both nodes' MemFree in GiB [rank0, rank1] (a collective: every rank calls it in the same order)
  std::vector<double> mem_free_gib();

  // ---- P146 prefix_ckpt (needs P125) ---------------------------------------------------------------------------------
  // What a slot holds beyond its positional rows only moves forward: the 30 SWA rings (positions Q − R … Q − 1 by
  // position % R) and each DSA layer's IndexPool tail ring (raw keys of positions Q − 16 … Q − 1: the open group's
  // members). A checkpoint copies both at the slot's history Q (one entry: 30 × R × 1152 + 12 × 16 × 256 bytes); restoring
  // it copies them back, sets the history to Q, drops the slot's entries above Q and gives back the chunks above Q —
  // the slot is then exactly a slot whose first Q positions just ran. ckpt_copy: an empty slot takes another slot's
  // first Q positions (rows copied) and that slot's entry. Every call is the same on both ranks.
  bool ckpt_on() const;
  void ckpt_init(int per_slot);
  int ckpt_cap() const { return ck_.empty() ? 0 : int(ck_[0].size()); }
  size_t ckpt_bytes(long pos) const;
  size_t ckpt_need(long pos) const { return (ckpt_bytes(pos) + kChunk - 1) / kChunk; }
  bool ckpt_save(int slot, int k);
  void ckpt_restore(int slot, int k);
  bool ckpt_copy(int dst, int src, int k);
  void ckpt_drop(int slot, int k);
  long ckpt_pos(int slot, int k) const { return ck_.empty() ? -1 : ck_.at(slot).at(k).pos; }
  size_t ckpt_held(int slot) const;

  // ---- DFly2 speculative decoding (model/dfly.cc) --------------------------------------------------------------------
  void dfly_init();
  bool dfly() const { return dfl_ != nullptr; }
  // the first token of a sequence whose prompt ran in the last step (its logits row lrow), sampled as run() samples
  // (ctr = q.pos = the token's position); sets q.last, q.pos, q.src_ok. No drafts yet (spec_draft).
  int spec_first(SpecSeq& q, int lrow);
  // drafts (greedy; P250: drawn from q for temp > 0) at the sequences' anchors (q.last at q.pos) from each slot's kept
  // source row (position q.pos − 1)
  void spec_draft(const std::vector<SpecSeq*>& seqs);
  // verify [last, drafts…] of every sequence in one target step, accept (greedy: the target's argmax; temp > 0:
  // spec_accept with the greedy drafts' one-hot q, or — P250 — the q rows the drafts were drawn from), keep the
  // accepted rows, the source row, then draft the next round.
  // Returns per sequence the emitted tokens (1 … k + 1, ≤ cap). The caches and the history end as plain decoding of
  // the emitted tokens would have left them.
  std::vector<std::vector<int>> spec_round(const std::vector<SpecSeq*>& seqs, bool draft_next = true);
  // P168 copy_draft: one sequence's round verifying `copy` in place of drafts (each row drawn as plain decoding draws
  // it), then the DFly drafts unless every copied token and then `follow` (≥ 0) came out.
  std::vector<int> spec_copy(SpecSeq& q, const std::vector<int>& copy, int follow, bool draft_next);
  const float* spec_logits(int* rows) const;   // the last verify step's logits [rows, V]
  const float* draft_logits(int* rows) const;  // the last drafting's logits [5][B][V] (tests)
  SpecStats spec_stats(bool reset);

  struct AttnW;
  struct FfnW;
  struct Layer;
  struct EngramL;
  struct Dfly;
  static constexpr size_t kChunk = size_t(2) << 20;

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  cudaStream_t s_ = nullptr;
  std::vector<std::unique_ptr<Layer>> L_;
  IhcW head_;
  Exl3Mat lm_;
  uint16_t* emb_ = nullptr;  // embed_tokens.trellis [V, 1164]
  half* emb_signs_ = nullptr;
  std::vector<void*> arena_;  // device weight blocks
  uint8_t* ar_ptr_ = nullptr;
  size_t ar_left_ = 0;
  void* dev_alloc(size_t bytes);
  // batched upload: want() queues this rank's slice of a tensor for a device pointer field, flush() reads every
  // queued slice (Weights::read_many) and uploads it, setting the fields
  std::vector<std::pair<std::string, void**>> lq_;
  template <typename T>
  void want(const std::string& name, T** dst) { lq_.emplace_back(name, (void**)dst); }
  void flush();
  void want_exl3(Exl3Mat& m, const std::string& key);  // m must stay where it is until flush()
  size_t xws_bytes_ = 0;                                // the EXL3 tiled path's workspace
  void load_attn(AttnW& a, const std::string& p, bool dsa, bool indexer = true);
  void load_experts(FfnW& f, const std::string& p);
  void load_layer(int i);
  void grow_xws();
  size_t xws_have_ = 0;

  // caches
  int dsa_of_[kLayers], swa_of_[kLayers];  // layer → DSA / SWA index (−1)
  std::vector<bf16*> dkv_;                 // DSA: managed [slots][drows_][576]
  std::vector<IdxCache> ic_;               // DSA IndexPool: pool managed [slots][dpages_][kIdxPage], tail [slots][16][128]
  std::vector<bf16*> skv_;                 // SWA: [slots][ring_][576]
  long drows_ = 0, dpages_ = 0;            // per slot (stride: whole 2 MiB chunks)
  int ring_ = 0;
  long cap_pos_ = 0;                       // positions a slot's range holds (ctx + kKvSlack)
  std::vector<int> hist_;
  std::vector<std::vector<int>> toks_;     // per slot: the token history (Engram look-back, checkpoints)
  long rows_for(long tokens) const;        // local DSA rows (both ranks: the larger count) for positions < tokens
  long pages_for(long tokens) const;       // local IndexPool pages for positions < tokens
  // P125 accounting
  bool pool_on_ = false;
  size_t kv_total_ = 0;
  std::vector<long> kv_cover_;  // positions each slot covers (+ slack)
  void kv_ensure(const std::vector<int>& slot, const std::vector<long>& end);
  void kv_discard(int slot, long from_tokens);  // give the pages of positions ≥ from_tokens back
  float* mem_d_ = nullptr;
  // P146
  struct Ckpt {
    uint8_t* buf = nullptr;
    long pos = -1;
  };
  std::vector<std::vector<Ckpt>> ck_;
  void ckpt_move(int slot, uint8_t* buf, bool save);

  // Engram
  std::vector<std::unique_ptr<EngramL>> eng_;
  EngramHash ehash_{};
  bool eng_ready_ = false;

  // activations [max_rows, …]
  MoeScratch* moe_ = nullptr;
  bf16 *R_, *inp_, *aout_, *fout_, *zb_, *cqr_, *cq_, *kvr_, *krow_, *q_, *q576_, *o_, *g_, *y_;
  bf16 *kt_, *hw_, *qi_, *ex_, *ep_, *g1_, *u1_, *a1_, *xl_, *yl_;
  float *post_a_, *post_f_, *ihc_ws_, *part_, *recv_, *idx_y_, *wq_, *z32_, *mw_;
  uint8_t* q8_ = nullptr;
  IdxCand *cand_, *cand2_;
  int *d_ids_, *d_idx_, *d_hash_, *d_mids_, *d_lrows_, *d_starts_, *d_look_;
  AttnRow* d_arow_ = nullptr;
  IdxSeq* d_iseq_ = nullptr;
  void *xws_ = nullptr, *aws_ = nullptr, *iws_ = nullptr;
  size_t iws_bytes_ = 0;
  // logit rows [logit_rows, …]
  bf16 *Rg_, *fg_, *hbuf_;
  float *pg_, *lgh_, *lg_;
  int last_rows_ = 0, last_M_ = 0;
  std::vector<int> last_lrows_;  // the last step's logit rows (step-local)

  // DFly sources: per slot the final hidden of the row that produced its last token and the 5 layers' selections
  bf16* src_h_ = nullptr;   // [slots][3072]
  int* src_sel_ = nullptr;  // [slots][5][2048]
  std::vector<long> src_pos_;  // −1: none
  int* sel_st_ = nullptr;   // the step's stashed lists [5][logit_rows][2048] of rows d_st_
  int* d_st_ = nullptr;     // rows stashed (step-local) [logit_rows]
  int n_st_ = 0;
  bool verify_ = false;     // the step is a verify: all its rows stashed
  bool kt_keep_ = false;    // P168 long copy rounds: the step's raw IndexPool keys kept (kt_st_)
  bf16* kt_st_ = nullptr;   // [12][logit_rows][128]
  void keep_source(int slot, int lrow_index, int stash_index, long pos);

  // taps
  std::vector<int> taps_;
  int* d_taps_ = nullptr;
  bf16 *tap_r_ = nullptr, *tap_a_ = nullptr, *tap_f_ = nullptr, *tap_e_ = nullptr, *tap_h_ = nullptr;
  int *tap_route_ = nullptr, *tap_sel_ = nullptr;
  void tap(void* dst, const void* src, long ld, int width);
  std::vector<Dbg> dbg_;
  bool dbg_on_ = false;
  void dbg_keep(const char* name, const void* src, int width);

  // one layer's parts (rows of the step: M; seqs B)
  void attention(Layer& l, int L, int M, int B, int max_pos);
  // side: q576_ (after event 0) and g_ (after event 1) come from the side stream (P203 attn_side, model.cc attention)
  void attn_dsa(AttnW& a, int d, int M, const bf16* x, const int* list, int ld, const AttnRow* rows, bf16* out,
                bool side = false);
  void indexpool(AttnW& a, int d, int M, int B, int max_pos);
  void ffn(Layer& l, int M);
  void engram_layer(int e, int M);

  // ---- step speed patches (model.cc; patches.def P201–P205) -------------------------------------------------------
  // the step's device work after the inputs are on the device (embed … the logits all-gather): eager or captured
  void forward(int M, int B, int R, int max_pos, int L0 = 0, int L1 = kLayers);  // (P383: layers L0 … L1 − 1)
  void run_graph(int M, int B, int R, int max_pos);  // P201 (below)
  // P260 pf_lanes (model.cc): a one-sequence prefill step in lanes, its collectives asynchronous (P075 tickets)
  static constexpr int kPfMaxLanes = 8;
  std::vector<int> lane_;     // this step's lane bounds [0 … nl] (empty: no lanes)
  IdxSeq* d_lseq_ = nullptr;  // [kPfMaxLanes] the lanes' sequences (device)
  void forward_lanes(int M, int R, int max_pos);
  int ag_async(const void* send, void* recv, size_t bytes);  // all-gather of a flat block as P076's rows, async
  // side streams: work of a decode / verify step (M ≤ 64: no EXL3 workspace) independent of the main chain on s_ —
  // s2_ the attention / shared-expert pieces, s3_ the early Engram work. side_fork(t): t waits for what s_ queued so
  // far; side_mark(t, k): event k at t's end; side_wait(k): s_ waits for event k (0 q576, 1 gate, 2 shared expert,
  // 3 + e Engram layer e, 7 kv_a, 8 router, 9 P381's IndexPool proj + pool, 10 its SWA ring store); s4_ P206 / P207's
  // short pieces, s6_ P381's. Each event is waited for before it is recorded again.
  cudaStream_t s2_ = nullptr, s3_ = nullptr, s4_ = nullptr, s6_ = nullptr;
  void *xws2_ = nullptr, *xws4_ = nullptr;  // s2_'s / s4_'s EXL3 workspaces (xws_side_ bytes: M ≤ 64)
  size_t xws_side_ = 0;
  cudaEvent_t ev_fork_ = nullptr, ev_side_[11] = {}, ev_cut_ = nullptr;
  void side_fork(cudaStream_t t);
  void side_mark(cudaStream_t t, int k);
  void side_cut(cudaStream_t t);  // (model.cc: a non-kernel graph node at t's end before a join or fork into a PDL launch)
  void side_wait(int k);
  bool side_attn_ = false, side_ffn_ = false, eng_early_ = false;  // this step's P203 / P204 / P205
  bool side_route_ = false, side_kva_ = false;                      // P206 / P207
  bool side_dec_ = false;                                           // P381 dec_side
  bool eng_joined_ = false;  // P383: s3_'s Engram work joined at the end of the step graph's first part
  int part_L1_ = kLayers;    // P383: the end of the part forward() makes (no P350 prefetch across a part's end)
  // P350 l2pf: paced L2 prefetches of the coming weights on s5_ in the collective windows (l2pf(): fork from s_ before
  // the collective; s_ joins s5_ once at the forward's end); l2pf_mb_ the window budgets (HY4_L2PF), pf_L_ the layer
  cudaStream_t s5_ = nullptr;
  cudaEvent_t ev_pfj_ = nullptr;
  bool l2pf_ = false, pf_out_ = false;
  int pf_L_ = -1;  // (−1 outside forward(): dfly.cc's attn_dsa calls prefetch nothing)
  double l2pf_cfg_[6] = {16, 16, 8, 12, 3, 230};  // MiB: FFN, attention o, DSA candidates, DSA partials; delay µs; GB/s
  std::string l2pf_env_;
  enum { kPfFfn, kPfAttn, kPfCand, kPfPart };
  void l2pf(int window);
  // The step's host inputs (ids, rows, sequences, look-back, logit / stash rows) live in one device block (in_d_, fixed
  // offsets). P201 steps send them as one copy from pinned memory (two buffers, alternating; each reused after its
  // previous copy ended, so a graph never reads host memory); other steps copy each array from its std::vector.
  uint8_t* in_d_ = nullptr;
  uint8_t* in_h_[2] = {nullptr, nullptr};
  cudaEvent_t in_ev_[2] = {nullptr, nullptr};
  int in_k_ = 0;
  // P205 engram_early: the 4 Engram layers' lookups + projections at the step start on s3_ (event 3 + e each)
  bf16* ep4_ = nullptr;  // [4][logit_rows][kEngramProjN]
  // P201 step_graph: one CUDA graph per step shape (M, B, R, stashed rows, P168 key copy, side patches, max_pos
  // bucket), captured the second time the shape comes, replayed after; at most kGraphs kept (least recently used out)
  struct GraphEnt {
    std::vector<long> key;
    cudaGraphExec_t exec = nullptr;
    std::vector<cudaGraphExec_t> more;  // P383 graph_split: the step's later parts (launched after exec)
    long used = 0;
    bool made = false;  // false: seen once (ran eagerly)
  };
  std::vector<GraphEnt> graphs_;
  long graph_tick_ = 0;
  double graph_ms_ = 0;  // capture + instantiate time so far (log)
  long graph_n_ = 0;

  // DFly (model/dfly.cc)
  static void dfly_delete(Dfly* d);
  std::unique_ptr<Dfly, void (*)(Dfly*)> dfl_{nullptr, &dfly_delete};
  void dfly_forward(const std::vector<SpecSeq*>& seqs);
  void dfly_load_head();  // P254 draft_head (dfly.cc)
  void spec_commit(const std::vector<SpecSeq*>& seqs, const std::vector<int>& p0, const std::vector<int>& n,
                   const std::vector<int>& keep);
};

}  // namespace hy4
