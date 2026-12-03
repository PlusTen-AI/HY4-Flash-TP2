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

#include "core/cache.h"  // KvFull
#include "core/comm.h"
#include "core/common.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"   // SpecSeq, SpecStats, Spec, SpecTarget
#include "core/stage.h"  // ProfLine, set_sync_mode, prof_take, chk_*
#include "core/step.h"
#include "core/weights.h"
#include "kernels/attn/attn.h"
#include "kernels/engram/engram.h"
#include "kernels/exl3/exl3.h"
#include "kernels/ihc/ihc.h"
#include "kernels/indexpool/indexpool.h"
#include "kernels/moe/moe.h"
#include "kernels/sample/sample.h"

namespace hy4 {

// Debugging (core/stage.h): chk_stage marks, sync mode (HY4_SYNC / sync_mode()), per-stage times (prof_take).

// SpecSeq / SpecStats (core/spec.h): one sequence in speculative generation, the round's phase times. Here (DFly2,
// model/dfly.cc): drafts = the drafter's 5 proposals for positions pos + 1 … (greedy, from the target row that
// produced `last`: its final hidden and the IndexPool selections of layers 25 / 29 / 33 / 37 / 41); conf = the
// checkpoint's confidence head on each draft's corrected hidden h' (model.dfly_layers.confidence_head: fp32 bias +
// Σ w·h', host, fixed order), read by P803's gate only; qp is not used.

// P125 kv_pool: a step (or a spec round) needs pool chunks the pool does not have → KvFull (core/cache.h), thrown
// before anything changed, on both ranks at the same call; the server ends that slot's request and goes on.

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
  // nodes of MemAvailable − reserve_gib, at most max_gib (> 0) — the same chunk count on both ranks. Returns it (0: off).
  size_t kv_pool_init(double reserve_gib, double max_gib);
  bool kv_pool() const { return pool_on_; }
  size_t kv_need(long tokens) const;  // chunks one sequence of `tokens` positions takes (slack included)
  size_t kv_held(int slot) const;
  size_t kv_free() const;
  size_t kv_total() const { return pool_on_ ? kv_total_ : 0; }
  // both nodes' MemAvailable in GiB [rank0, rank1] (a collective: every rank calls it in the same order)
  std::vector<double> mem_free_gib();

  // ---- P146 prefix_ckpt (needs P125) ---------------------------------------------------------------------------------
  // What a slot holds beyond its positional rows only moves forward: the 30 SWA rings (positions Q − R … Q − 1 by
  // position % R) and each DSA layer's IndexPool tail ring (raw keys of positions Q − 16 … Q − 1: the open group's
  // members). A checkpoint copies both at the slot's history Q (one buffer: 30 × R × 1152 + 12 × 16 × 256 bytes);
  // restoring it copies them back, sets the history to Q, drops the slot's buffers above Q and gives back the chunks
  // above Q — the slot is then exactly a slot whose first Q positions just ran. n buffers that all slots share (iface 1:
  // ckpt_init(n), buffer ids 0 … n − 1, each held by one slot). ckpt_share: an empty slot takes another slot's buffer
  // (its first Q positions' rows copied, then the buffer restored into it) → Q, or −1 when the pool has no room for the
  // copy (nothing changed). Every call is the same on both ranks.
  bool ckpt_on() const;
  void ckpt_init(int n);
  int ckpt_cap() const { return int(ck_.size()); }
  size_t ckpt_bytes(long pos) const;
  size_t ckpt_need(long pos) const { return (ckpt_bytes(pos) + kChunk - 1) / kChunk; }
  bool ckpt_save(int slot, int id);
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id);
  long ckpt_pos(int id) const { return ck_.at(id).pos; }
  int ckpt_slot(int id) const { return ck_.at(id).slot; }
  size_t ckpt_chunks(int id) const { return ck_.at(id).pos >= 0 ? ckpt_need(ck_[id].pos) : 0; }
  size_t ckpt_held(int slot) const;

  // ---- DFly2 speculative decoding (model/dfly.cc) --------------------------------------------------------------------
  void dfly_init();
  bool dfly() const { return dfl_ != nullptr; }
  // the first token of a sequence whose prompt ran in the last step (its logits row lrow), sampled as run() samples
  // (ctr = q.pos = the token's position); sets q.last, q.pos, q.src_ok. No drafts yet (spec_draft).
  int spec_first(SpecSeq& q, int lrow);
  // drafts (greedy; P3201: drawn from q for temp > 0) at the sequences' anchors (q.last at q.pos) from each slot's kept
  // source row (position q.pos − 1)
  void spec_draft(const std::vector<SpecSeq*>& seqs);
  // verify [last, drafts…] of every sequence in one target step, accept (greedy: the target's argmax; temp > 0:
  // spec_accept with the greedy drafts' one-hot q, or — P3201 — the q rows the drafts were drawn from), keep the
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
  // per sequence of the last spec_round / spec_copy, the drafts (copied tokens) it verified (iface 1 spec_verified)
  const std::vector<int>& spec_verified() const;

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
    int slot = -1;  // the slot whose state it holds (−1: empty)
  };
  std::vector<Ckpt> ck_;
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
  void tap(void* dst, const void* src, long ld, int width, cudaStream_t s);
  std::vector<Dbg> dbg_;
  void dbg_keep(int layer, const char* name, const void* src, int width, cudaStream_t s);

  // ---- the step on core's frame (model/layer.cc: the op table; core/program.h) ----------------------------------
  // The layer program: per layer kind the kernel calls in forward order; the frame derives the decode path's side
  // streams (P754–P757, P759 each an op's gate; P756 the Engram lookups `early`), its L2 prefetch windows (P350), the
  // step graph (P201, P531) in parts (P383), and the prefill lanes (P260) with sequence parallel (P261).
  std::unique_ptr<PComm> pc_;
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  static constexpr int kSides = 4;  // side streams (1 attention pieces / shared expert, 2 router, 3 P759, 4 Engram)
  void* sws_[kSides + 1] = {};      // the side streams' EXL3 workspaces (decode-path rows)
  size_t xws_side_ = 0;
  bf16* ep4_ = nullptr;             // [4][logit_rows][kEngramProjN]: the Engram projections of a decode-path step
  IdxSeq* d_lseq_ = nullptr;        // [kPfMaxLanes] the lanes' sequences (device)
  static constexpr int kPfMaxLanes = 8;
  int M_ = 0, B_ = 0, NR_ = 0, maxpos_ = 0;  // the step: rows, sequences, logit rows, max position (graph: bucketed)
  bool dn_ = false;                 // P2412: the sublayers' output norms folded into the next iHC pre
  struct Bufs {
    int R, INP, AOUT, FOUT, ZB, PA, PF, CQR, KVR, CQ, KROW, Q, Q576, O, G, Y, KT, HW, QI, Q8, WQ, CAND, CAND2, IDX,
        PART, RECV, HASH, EP, MIDS, MW, XL, YL, Z32, A1, HEAD, MLA, IDXC, SWAN, SWAO;
  } b_{};
  void build_program();  // layer.cc
  void* ws(int sid) const { return sid ? sws_[sid] : xws_; }
  bf16* ep_of(int e) const;  // an Engram layer's projection rows of this step

  // DFly (model/dfly.cc)
  static void dfly_delete(Dfly* d);
  std::unique_ptr<Dfly, void (*)(Dfly*)> dfl_{nullptr, &dfly_delete};
  std::unique_ptr<Spec> spec_;  // the rounds (core/spec.h): verify, accept, commit, draft
  SpecTarget target();
  void dfly_forward(const std::vector<SpecSeq*>& seqs);
  void dfly_load_head();  // P3203 draft_head (dfly.cc)
  // a draft layer's DSA attention (q_b + absorb done by the caller when side: the gate then comes from side stream 0)
  void dfly_attn(AttnW& a, int d, int M, const bf16* x, const int* list, int ld, const AttnRow* rows, bf16* out,
                 bool side);
  void spec_commit(const std::vector<SpecSeq*>& seqs, const std::vector<int>& p0, const std::vector<int>& n,
                   const std::vector<int>& keep);
};

}  // namespace hy4
