// attn.h — the absorbed MLA attention core of Hy4 flash, both layer kinds (docs/model.md "Attention"; vLLM @c58be70:
// hy_v4_flash/nvidia/attention.py, layers/attention/mla_attention.py, hy_v4/nvidia/flashmla_sparse.py). Not here: the
// EXL3 projections (q_a / kv_a / q_b / gate / o) and the IndexPool selection.
//
// One layer, per step (rows = this step's tokens; rows of one sequence are consecutive positions):
//   attn_prep      c_q = RMSNorm(c_q_raw; q_a_layernorm), c_kv = RMSNorm(kv[:512]; kv_a_layernorm), k_pe = RoPE(kv[512:])
//                  → the step's cache rows [c_kv | k_pe] (576 bf16); DSA: also stored in the cache (owned positions)
//   attn_q_absorb  Q_h = [bf16(q_nope_h · W_UK_h) | RoPE(q_pe_h)]                        (q = q_b_proj output)
//   attn_core      o_h = softmax over {Q_h·row_j / 16 : j ∈ I_t} ∪ {sink_h}, applied to c_kv_j  (or a DSA partial)
//   attn_merge2    DSA position split: the two ranks' partials + sink → o of one 16-head set
//   attn_out       y = bf16( bf16(bf16(o_h) · W_UV_hᵀ) · sigmoid(gate_h) )                  (→ o_proj)
//   attn_ring_store  SWA: the step's rows → the ring (after attn_core)
//
// Rounding points (vLLM): norms fp32 (x·rrms)·w, one rounding; RoPE: interleaved pairs, bf16 cos/sin of vLLM's GPU-built
// table (inv = 1 / θ^(2j/64), angle = pos·inv, cosf / sinf) recomputed per use (same bits), fp32 math, bf16 out;
// W_UK / W_UV products exact (kv_b_proj is fp16: split into bf16 hi + lo, lo skipped when all zero), fp32 sums, bf16 out;
// scores bf16 MMA, fp32; softmax fp32 (P rounded to bf16 for the P·V MMA, as FlashMLA; exact_p: hi + lo), sink in the
// denominator; gate
// fp32 x·σ(g), one rounding.
//
// Determinism / batch invariance: a row's result is one fixed chain whatever M is. The key list of a row is cut into
// chunks of kChunk entries (by list index; −1 entries and, under the DSA split, the other rank's positions skipped);
// a chunk runs in 32-key tiles in list order (online softmax from a fresh state), and the chunk partials (m, l, o) are
// folded in chunk order, empty chunks skipped:
//   fold(A, B):  m = max(mA, mB);  a = e^(mA−m), b = e^(mB−m);  l = lA·a + lB·b;  o = oA·a + oB·b   (A or B empty → the other)
//   final:       M = max(m, sink);  o = (o·e^(m−M)) / (l·e^(m−M) + e^(sink−M))
// Small M: one CTA per (row, 16 heads, chunk), the row's last CTA folds the partials; large M: one CTA per (row, 16
// heads) folds as it goes (P2020 attn_core_pf: per (row, 32 heads), each key tile gathered once for both head sets) — the
// same operations (scheduling only). fold is commutative bit for bit (no contraction), so
// attn_merge2(A, B) == attn_merge2(B, A).
#pragma once
#include "core/common.h"

namespace hy4 {

// One step row: position, sequence slot, index (in this call's rows) of its sequence's first row in this step and that
// row's position, the sequence's last position in this step.
struct AttnRow {
  int pos, slot, r0, p0, pend;
};

// A layer's latent cache: rows of 576 bf16 [c_kv 512 | k_pe 64].
//   DSA (ring == 0): full history. split 1: position t at row t. split 2 (TP2 position split): t lives on rank
//        (t >> 8) & 1 (256-token pages alternate), at local row (t >> 9)·256 + (t & 255).
//   SWA (ring == R): position t at row t % R. R ≥ 512 + the rows one step can reject (speculative rows are written
//        before acceptance is known; a rejected row must not overwrite a row the next step's window still reads):
//        R = 520 for DFly blocks of 6.
struct AttnCache {
  bf16* kv = nullptr;  // [slots][rows][576]
  long rows = 0;       // rows per slot
  int ring = 0;
  int split = 1, rank = 0;
};

// kv_b_proj prepared for the absorbed form (attn_wkvb_prep), H heads: W_UK_h[n][k] = kv_b[448h + k][n] (n < 512 latent,
// k < 192), W_UV_h[v][n] = kv_b[448h + 192 + v][n]; each as bf16 hi and lo = fp16 − hi (exact). lo null: all zero.
// P2023 attn_kvb12: a lossless 12-bit copy of uk_hi or uv_hi (layout: p291_kvb12.cuh); lo null: not built.
struct AttnW12 {
  const uint8_t* lo = nullptr;    // [H·N/64][K/64][6144] blocks
  const uint8_t* base = nullptr;  // [H][N]
  const uint32_t* xo = nullptr;   // [H·N/64 + 1] (absolute offsets into xe)
  const uint32_t* xe = nullptr;
  // the copy of heads h0 … (as uv_hi + h0·N·K)
  AttnW12 from(int h0, int N, int K) const {
    if (!lo) return *this;
    AttnW12 w = *this;
    w.lo += (size_t)h0 * N * K * 3 / 2, w.base += (size_t)h0 * N, w.xo += (size_t)h0 * N / 64;
    return w;
  }
};

struct AttnWkvb {
  const bf16* uk_hi = nullptr;  // [H][512][192]
  const bf16* uk_lo = nullptr;
  const bf16* uv_hi = nullptr;  // [H][256][512]
  const bf16* uv_lo = nullptr;
  int heads = 0;
  AttnW12 uk12, uv12;  // P2023 (optional; uv12 not built: attn_out keeps the bf16 copy)
};

constexpr int kAttnChunk = 128;    // list entries per chunk (fixed: part of the arithmetic)
constexpr int kAttnMaxList = 2304; // longest key list (DSA 2048, DFly 2048 + 6)
constexpr int kAttnSlab = 16 * kKvLora + 32;  // floats of one 16-head partial: o [16][512], m [16], l [16]

// fp16 kv_b [H·448, 512] (device) → the four arrays (device, [H][512][192] / [H][256][512] bf16 each). Returns true when
// some lo is non-zero (the caller keeps the lo arrays; else passes null).
bool attn_wkvb_prep(const half* kvb, int H, bf16* uk_hi, bf16* uk_lo, bf16* uv_hi, bf16* uv_lo, cudaStream_t s);
// P2023 attn_kvb12: the host fp16 kv_b [H·448, 512] → w.uk12 (device memory from alloc(ctx, bytes), uploaded
// synchronously). False (w unchanged) when some value is not exactly a bf16 (lo non-zero) or a 64-row tile has more
// exceptions than the kernel holds.
bool attn_wkvb_pack12(const uint16_t* kvb, int H, AttnWkvb& w, void* (*alloc)(void* ctx, size_t bytes), void* ctx);

// cq [M, ldcq] raw c_q (1024) → cq_out [M, ldo] (null: skipped); kv [M, ldkv] raw (cols 0…575) → krow [M, 576] (null:
// not written) and, for a DSA cache (c.kv non-null, c.ring == 0), the rows this rank owns. theta: 1e7 DSA, 1e4 SWA.
void attn_prep(const bf16* cq, int ldcq, const bf16* wq, bf16* cq_out, int ldo, const bf16* kv, int ldkv, const bf16* wkv,
               const AttnRow* rows, int M, float theta, AttnCache c, bf16* krow, cudaStream_t s);

// q [M, H, 256] (q_b_proj out: nope 192 | pe 64) → q576 [M, H, 576]: cols 0…511 = bf16(q_nope · W_UK), 512… = RoPE(q_pe)
void attn_q_absorb(const bf16* q, const AttnWkvb& w, const AttnRow* rows, int M, float theta, bf16* q576,
                   cudaStream_t s);

// Attention over heads [h0, h0 + nh) of q576 [M, H, 576] (nh a multiple of 16), sink[h] fp32 for those heads (sink[0]
// = head h0). Keys: list [M, ld] positions (−1: none; DSA) or null = the SWA window max(0, pos − 511) … pos (keys of
// positions ≥ the row's p0 read from krow [M, 576] at r0 + (t − p0), the older ones from the ring).
// Output, one of: o [M, nh, 512] bf16 (final, with the sink) and/or o32 (the same, fp32 before rounding, tests);
// part (DSA split): [nh/16][M][kAttnSlab] fp32 folded partials of this rank's keys, no sink.
// ws: attn_core_ws_bytes(M, nh, ld) bytes, zeroed once when allocated (its counters return to zero after every call).
// exact_p: P enters the P·V MMA as bf16 hi + lo (exact to ~2^-16) instead of bf16 (FlashMLA's rounding point, the
// default). With bf16 P the rounding of p = e^(s − m) depends on each chunk's max m, so differently cut key sets (the
// DSA split vs one rank) agree only to the bf16-P level (~1e-3 rel); exact_p brings that to fp32 order. 2× P·V MMAs.
size_t attn_core_ws_bytes(int M, int nh, int ld);
// The engine marks a decode / verify step (each sequence a few rows): attn_core then keeps the decode bits at any M (no
// prefill-rule P2025 at M ≥ 65). Unmarked, M ≥ 65 is a prefill chunk. Host state, read when a call is issued.
void attn_dec_step(bool on);
void attn_core(const bf16* q576, int H, int h0, int nh, const float* sink, const int* list, int ld, const bf16* krow,
               const AttnRow* rows, int M, AttnCache c, bf16* o, float* o32, float* part, void* ws, cudaStream_t s,
               bool exact_p = false);

// DSA position split: fold(pa, pb) + sink for one 16-head set → o [M, 16, 512] bf16 (and/or o32). pa / pb: that set's
// [M][kAttnSlab] partials of the two ranks (either order: the same bits). sink[16].
void attn_merge2(const float* pa, const float* pb, const float* sink, int M, bf16* o, float* o32, cudaStream_t s);

// o [M, H, 512] bf16, W_UV of those H heads (w.heads = H) → y [M, ldy] (head h at cols 256h …):
// y = bf16(bf16(o_h · W_UV_hᵀ) · sigmoid(gate)), gate [M, ldg] bf16 laid out like y
void attn_out(const bf16* o, const AttnWkvb& w, const bf16* gate, int ldg, int M, bf16* y, int ldy, cudaStream_t s);

// SWA: krow [M, 576] → ring rows (pos % R) of the rows within the last R positions of their sequence's step
void attn_ring_store(const bf16* krow, const AttnRow* rows, int M, AttnCache c, cudaStream_t s);

}  // namespace hy4
