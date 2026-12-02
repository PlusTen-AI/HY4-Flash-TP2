// indexpool.h — Hy4 flash IndexPool, the DSA layers' token selector (docs/model.md "IndexPool"), with the TP2 position
// split. Numerics follow vLLM c58be70 (hy_v4_flash/nvidia/indexpool_ops.py, indexpool_prepare.py, compressed_indexer.py)
// at every rounding point its Triton code shows; where vLLM's order is not observable (cuBLAS / DeepGEMM sums) the order
// is fixed here and written next to the kernel. Every row's result is the same chain of operations for any M.
//
// One DSA layer, one step (both ranks run every call; only the pooling, scoring and local selection are split):
//   idx_proj    x [M, 3072] bf16 → k̃ [M, 128] bf16 = bf16(RMSNorm(bf16(x · token_key_projectionᵀ))), hw [M, 16] bf16 =
//               bf16(x · head_weight_projectionᵀ). fp16 weights, exact products, fp32 FMA chains: per output
//               Σ_{s<32} (FMA chain over k ∈ [96s, 96s+96) from 0), the 32 segment sums added in order.
//   idx_pool    groups completed in the step and owned by this rank: [V|G] = raw · [key_value ; key_gate]ᵀ (fp32 FMA
//               chains over k ascending), per-channel softmax over the 4 members (+ intra_group_ape), Σ in member order,
//               RMSNorm(key_norm) in vLLM's lane-block order, bf16, RFQ at position 4g → the pool page. Then the step's
//               last ≤ 16 raw keys go to the tail ring (members of open groups come from there in later steps).
//   idx_query   qi [M, 16, 128] bf16 (query_projection, EXL3) → q8 [M, 16, 128] e4m3 + wq [M, 16] fp32 =
//               fp32(hw) · 16^-½ · 128^-½ · s_q (the query scale folded into the head weight).
//   idx_select  scores L_g = s_g · Σ_h wq_h · ReLU(q8_h · k8_g) of this rank's groups g < p/4 (e4m3 MMA, fp32), then
//               this rank's top min(511, local) by (higher score, lower g) → cand [M][512] (fixed size: one all-gather).
//   idx_merge   cand of all ranks [nrank][M][512] (rank order) → the global top min(511, p/4) with the same rule,
//               identical on every rank → idx [M][2048] int32: tokens of the groups ascending, then 4·(p/4) … p, −1.
// RFQ(v, pos): RoPE on v[64:128] (interleaved pairs; fp32 libdevice cos/sin, rotated half rounded to bf16, stored
//   de-interleaved: evens then odds) → H128 (natural order, fp32 butterflies, no FMA) · 128^-½ → s = 2^ceil(log2(
//   max(amax, 1e-4) / 448)) → e4m3(clamp(y / s, ±448)) (RNE) — 128 B + fp32 s.
// Position split: token t lives on rank (t >> 8) & 1; a group (4 tokens) follows its tokens, so group g is on rank
// (g >> 6) % nrank, at local index ((g >> 6) / nrank) · 64 + (g & 63). nrank = 1: one rank holds everything.
#pragma once
#include "core/common.h"
#include "kernels/idxsel/idxsel.h"

namespace hy4 {

constexpr int kIdxPageGroups = 64;           // groups per pool page (= 256 tokens: one rank page)
constexpr int kIdxPage = 64 * kIdxKeyBytes;  // page bytes: 64 × 128 B e4m3 keys, then 64 fp32 scales
constexpr int kIdxRing = 16;                 // raw keys kept per sequence (positions mod 16): open group + spec rows
constexpr int kIdxList = 512;                // candidate list entries per row (≤ 511 used, the last holds the count)
constexpr int kIdxProjN = kIdxDim + kIdxHeads;  // 144: token key ‖ head weights

// One sequence's rows in this step: rows row0 … row0 + n − 1 at positions pos0 … pos0 + n − 1 (positions = token
// indices). Its context before the step is pos0 tokens. Steps with n ≤ 13 may be rolled back (the ring holds 16).
using IdxSeq = idxsel::Seq;

// One DSA layer's IndexPool weights (replicated on both ranks), the packed forms made by idx_pack.
struct IdxW {
  const half* proj = nullptr;      // [3072][144] fp16, k-major: token_key_projection ‖ head_weight_projection (prefill)
  const half* proj_nk = nullptr;   // [144][3072] fp16, the same rows as stored (decode, M ≤ 16)
  const bf16* tk_norm = nullptr;   // [128] token_key_norm
  const float* pool = nullptr;     // [128 k][32 lanes][8] fp32: lane l's key_value then key_gate columns
                                   //   l, 32 + l, 64 + 2l, 65 + 2l (the channels a lane owns in the pooling kernel)
  const float* ape = nullptr;      // [4][128] intra_group_ape
  const float* key_norm = nullptr; // [128] key_norm (fp32)
  const float* inv = nullptr;      // [32] RoPE inverse frequencies θ^(−2j/64), θ = 1e7 (idx_rope_inv)
};

// This rank's IndexPool cache of one DSA layer.
struct IdxCache {
  uint8_t* pool = nullptr;  // [slots][slot_pages][kIdxPage]
  bf16* tail = nullptr;     // [slots][kIdxRing][128] raw keys k̃ by position mod 16
  long slot_pages = 0;      // pool pages per slot (local pages: groups of this rank / 64)
  int rank = 0, nrank = 2;
};

// A candidate: the ordered key of the fp32 score (okey: larger key = larger score; −0 is scored as +0) and the global
// group. Lists hold their entries sorted by g ascending; unused entries have g = INT_MAX; entry 511's key = count.
using IdxCand = idxsel::Cand;
// The selection rule (kernels/idxsel: idx_select's lists, idx_merge's token lists): the top 511 groups, the row's own
// group always a tail (groups g < p/4 scored), a list's count in entry 511's key, no count written.
struct IdxRule {
  static constexpr int kTop = kIdxGroups, kPool = kIdxGroup, kLd = kIdxTop;
  static constexpr bool kOwnTail = true, kCountLast = true, kDense = false, kCount = false;
};
static_assert(kIdxList == idxsel::kList && kIdxPageGroups == idxsel::kPage, "kernels/idxsel's list and page");

__host__ __device__ inline int idx_owner(int g, int nrank) { return idxsel::owner(g, nrank); }
__host__ __device__ inline int idx_local(int g, int nrank) { return idxsel::local(g, nrank); }
__host__ __device__ inline int idx_global(int lg, int rank, int nrank) { return idxsel::global(lg, rank, nrank); }
// groups g < U owned by `rank`
__host__ __device__ inline int idx_local_groups(int U, int rank, int nrank) {
  return idxsel::local_count(U, rank, nrank);
}

// ---- weights (once per layer, at load) ---------------------------------------------------------------------------
void idx_rope_inv(float* inv, float theta, cudaStream_t s);  // vLLM's θ ** (−arange(0, 64, 2) / 64), on the GPU
// tk [128, 3072] fp16, hwp [16, 3072] fp16 → proj [3072][144], proj_nk [144][3072]; wv, wg [128, 128] fp32 → pool
void idx_pack(const half* tk, const half* hwp, const float* wv, const float* wg, half* proj, half* proj_nk,
              float* pool, cudaStream_t s);

// ---- one step ----------------------------------------------------------------------------------------------------
// y: scratch [M][144] fp32
void idx_proj(const bf16* x, int M, const IdxW& w, float* y, bf16* kt, bf16* hw, cudaStream_t s);
// kt [M, 128]: this step's k̃ (rows as in seqs); writes the pooled groups this rank owns, then the tail ring
void idx_pool(const bf16* kt, const IdxSeq* seqs, int B, int M, const IdxW& w, IdxCache c, cudaStream_t s);
void idx_query(const bf16* qi, const bf16* hw, const IdxSeq* seqs, int B, int M, const IdxW& w, uint8_t* q8,
               float* wq, cudaStream_t s);
// workspace bytes for `rows` rows in one pass (idx_select runs passes of what fits ws_bytes; ≥ one row)
size_t idx_ws_bytes(int rows, int max_pos, int nrank);
// max_pos ≥ every row's position (grids are sized by it). cand [M][512]: this rank's list per row.
void idx_select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s);
// cand [nrank][M][512] → idx [M][2048]
void idx_merge(const IdxCand* cand, int nrank, const IdxSeq* seqs, int B, int M, int* idx, cudaStream_t s);

// ---- parts (tests) -----------------------------------------------------------------------------------------------
// scores of rows r0 … r0 + rows − 1 → L [rows][ldl] fp32 at local group index (entries ≥ the row's local count unset)
void idx_score(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
               IdxCache c, float* L, int ldl, cudaStream_t s);
int idx_score_ld(int max_pos, int rank, int nrank);  // the ldl idx_select uses
// P2114's score kernel (keys as the MMA A operand), the same output as idx_score
void idx_score_p330(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
                    IdxCache c, float* L, int ldl, cudaStream_t s);
void idx_p330_cap(int cap);
// P2114 (tests): sample page stride, rows a pass, the path's least local groups (0 = by context / workspace / 12288)
void idx_p330_st(int st, int rows, int min_n);
// P2114 stage by stage (tests): ms[5] = sample score, T0, main score, select, main score keeping nothing
void idx_p330_prof(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                   IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s, float* ms);  // P2114's candidates per select round (tests; default 8192)

}  // namespace hy4
