// moe.h — Hy4 LatentMoE on this rank: router + routed experts + slot-order combine (docs/model.md "FFN").
// The latent projections (routed_expert_down_proj / up_proj) and the shared expert are dense EXL3 linears (kernels/exl3).
//
//   router   logit[t][e] = Σ_k fp32(x[t][k]) · fp32(gate.weight[e][k])  (fp16 weight: every product exact in fp32)
//            fixed order: lane c of a warp sums k = 256i + 8c + j (i = 0..11, j = 0..7 ascending) by fmaf from 0, then the
//            32 lane partials by xor-butterfly 16, 8, 4, 2, 1 (out = own + other) — same bits for any T
//            s = 0.5·tanhf(0.5·logit) + 0.5                       (vLLM grouped_topk_kernels.cu sigmoid_accurate)
//            slots = the 16 experts with the largest s + bias (fp32), descending, equal values → lower id first
//            (vLLM's packed (value, 65535 − id) key); non-finite logit → never picked (vLLM: −inf selection, s = 0)
//            w_k = s_k · (3.998f / (Σ + 1e-20f)), Σ = cg::reduce plus over 32 lanes (slots 0..15, 16 zeros),
//            xor 16, 8, 4, 2, 1 — vLLM single_group_topk_block_kernel (T ≤ 1024 there; its T > 1024 warp kernel uses
//            (s + b) − b instead of s: batch-variant in vLLM, the engine always follows the block kernel)
//   experts  per (token t, slot k), e = ids[t][k], this rank's half r of the 1536 intermediate (columns [768r, 768r+768)):
//            g = bf16(EXL3(xl, gate_e)), u = bf16(EXL3(xl, up_e))        (vLLM fused_moe GEMM1 stores bf16)
//            a = bf16(bf16(silu(min(g, 10))) · clamp(u, ±10))             (silu_and_mul_with_clamp: x / (1 + expf(−x)))
//            o = bf16(EXL3(a, down_e)_fp32 · w_k)                         (GEMM2 epilogue: acc · w, one rounding)
//            EXL3(x, W) = H128(xh @ W') · 2^-3.5 · svh in fp32, xh = fp16(H128(x · suh) · 2^-3.5) (kernels/exl3)
//   combine  yl[t] = bf16(Σ_{k=0..15} fp32(o_k)), from 0, slot order (vLLM moe_sum) — this rank's partial: vLLM TP2
//            rounds each rank's routed output the same way; the caller adds yl @ latent_up into its shared partial and
//            all-reduces.
// vLLM @c58be70 sources of these rounding points: csrc/moe/grouped_topk_kernels.cu:410 (sigmoid), :891 (−0 → 0),
// :905 (sum), :916 (scale), :1216 (block kernel for T ≤ 1024), :1172 (the T > 1024 warp kernel's (s + b) − b);
// csrc/moe/moeTopKFuncs.cuh:54 (tie key); fused_moe.py:671/675 (GEMM2 · w, then bf16; GEMM1 the same store without w);
// csrc/activation_kernels.cu:72–81, 165 (clamp, bf16 silu, · u, bf16); csrc/moe/moe_align_sum_kernels.cu:534 (moe_sum).
// Every (token, slot) output is one MMA chain: acc = 0; for kt = 0..K/16−1: acc = mma(A_kt, B_kt, acc), A = the fp16
// activation rows, B = the decoded 16×16 weight tile — the same in the decode and prefill kernels, whatever T or the
// other rows of the m-tile (bitwise batch invariant). Grouping by expert is deterministic (no float atomics).
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/common.h"

namespace hy4 {

// One MoE layer on this rank, device memory. Expert tensors packed by moe_pack_expert (rank r's half), W words (uint32)
// a 16×16 tile = moe_tile_words(k2): 32 at K 4 (64 int16 as stored), 28 at K 3.5 (56 int16), 24 at K 3 (48 int16):
//   tgu   uint32 [512][96 kt][48 nt][2: gate, up][W]  tile (kt, 48r + nt) of gate_proj / up_proj .trellis, as stored
//   td    uint32 [512][48 kt][96 nt][W]               tile (48r + kt, nt) of down_proj.trellis
//   suh_gu fp16 [512][2][1536] (gate, up), svh_gu fp16 [512][2][768] (columns 768r…), suh_d fp16 [512][768] (rows
//   768r…), svh_d fp16 [512][1536]
// k2 = 2·K of the layer's expert trellises (all 512 × 3 the same; the loader reads it from the trellis width 8·k2):
// 8 (K 4), 7 (K 3.5, mul1 half-integer rate) or 6 (K 3) — kernels/expert/fmt_exl3.cuh Tile.
struct MoeW {
  const half* router = nullptr;  // gate.weight fp16 [512, 3072] (replicated)
  const float* bias = nullptr;   // gate.e_score_correction_bias fp32 [512]
  const uint32_t* tgu = nullptr;
  const uint32_t* td = nullptr;
  const half* suh_gu = nullptr;
  const half* svh_gu = nullptr;
  const half* suh_d = nullptr;
  const half* svh_d = nullptr;
  int k2 = 8;
  bool il = false;  // P2712 moe_pair_ld: tile pairs word-interleaved (moe_pair_interleave), set when packed
  bool quad = false;  // P2713 moe_quad_ld: interleaved pairs then packed as quads (moe_quad_pack, needs il), set when packed
};
constexpr int kMoeInterR = kExpInter / 2;                                  // 768 intermediate columns per rank
constexpr bool moe_k2_ok(int k2) { return k2 == 8 || k2 == 7 || k2 == 6; }  // expert bitrates the kernels take
constexpr int moe_tile_words(int k2) { return 4 * k2; }                    // uint32 a tile (256·K bits)
constexpr size_t moe_tgu_words(int k2) { return size_t(kLatent / 16) * (kMoeInterR / 16) * 2 * moe_tile_words(k2); }
constexpr size_t moe_td_words(int k2) { return size_t(kMoeInterR / 16) * (kLatent / 16) * moe_tile_words(k2); }
constexpr size_t kMoeTguWords = moe_tgu_words(8);  // per expert, K 4
constexpr size_t kMoeTdWords = moe_td_words(8);

// Host: repack one expert's stored trellises (int16 [96, 96, 8·k2] each, host memory) into its rank-r slots of tgu / td
// (host buffers of moe_tgu_words(k2) / moe_td_words(k2) uint32). Scales are plain slices (see MoeW).
void moe_pack_expert(int rank, const int16_t* gate, const int16_t* up, const int16_t* down, uint32_t* tgu,
                     uint32_t* td, int k2 = 8);
// P2712: a packed tgu / td buffer (any run of tile pairs: (gate, up) of a column tile, down tiles (2j, 2j + 1), 2·W
// words each) → word-interleaved in place: word i of the pair's tile m at 2i + m (MoeW::il = true for it)
void moe_pair_interleave(uint32_t* buf, size_t pairs, int k2);
// P2713: an interleaved tgu / td buffer of `rows` k tile rows (tgu 96, td 48; 48 pairs a row) → quads in place: pair j
// at k tiles 2r, 2r + 1 as 4·W words from (48 r + j)·4W, word 4i + 2 kl + m = word i of tile m at k tile 2r + kl
// (one 16-byte load a lane: kernels/moe/p550_moe_quad_ld.cuh; MoeW::quad = true for it)
void moe_quad_pack(uint32_t* buf, size_t rows, int k2);

// Tests: decode n packed tiles (tgu / td words, moe_tile_words(k2) a tile) as the expert kernels do → fp16 [n][16 k][16 n]
void moe_tile_dequant(const uint32_t* tiles, int n, int k2, half* out, cudaStream_t s);

// Scratch for T ≤ max_rows tokens (stream-ordered; one per engine): ~168 KB a token (16 pairs × rotated gate/up inputs
// 6 KB + down input 1.5 KB + slot outputs 3 KB), 690 MB at 4096.
struct MoeScratch;
MoeScratch* moe_scratch(int max_rows);
void moe_scratch_free(MoeScratch* s);

// x bf16 [T, 3072] (the MoE input after post_attention_layernorm) → ids int32 [T, 16], w fp32 [T, 16]
// (logits fp32 [T, 512] kept in the scratch; moe_logits returns them for tests).
void moe_route(const MoeW& W, MoeScratch* sc, const bf16* x, int T, int* ids, float* w, cudaStream_t s);
const float* moe_logits(const MoeScratch* sc);
// xl bf16 [T, 1536] (the latent), ids / w from moe_route → yl bf16 [T, 1536] (this rank's partial).
// T ≤ 32: decode kernels (16-row items, A from L2), else prefill kernels (64-row items, A staged in smem) — same bits.
void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                 cudaStream_t s);
// Distinct experts of the last moe_experts call (device int, for byte accounting in tests).
const int* moe_used(const MoeScratch* sc);
// Tests: fill the intermediate buffers (xh, xd, o) with a NaN pattern, so a kernel that skips a store shows.
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s);

}  // namespace hy4
