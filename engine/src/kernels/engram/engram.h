// engram.h — the token embedding and the Engram layers (docs/model.md "Engram", "Linear layers" ring codec) with the
// rounding points of vLLM's Triton kernels (vllm/vllm/models/hy_v4_flash/common/engram_ops.py) and the EXL3 ring decode
// of tools/ref/exl3_ref.py (ring_rows / embed_rows, bit-exact).
//
// Embedding (replicated, no vocab split): 12 groups of 256 a token, K 6 ring + FWHT256 →
//   e16 = fp16((FWHT256(fp32(mul1(state)) · scale) · (1/16)) · sign)   (exl3_ref.embed_rows, bitwise)
//   R[t, j] = bf16(e16) for the 4 streams — the residual dtype step (fp16 → bf16 round-to-nearest-even; the decoded
//   value is a general fp16, so this is a rounding, the only one after the ring decode).
// Hash (all 4 Engram layers in one launch, on device): c_s = token_map[tok_{t−s}] (s = 0, 1, 2; before the sequence
//   start, or an id outside [0, V) and everything older: c = token_map[pad]); h2 = c0·m0 ^ c1·m1, h3 = h2 ^ c2·m2
//   (int64); bucket[k] = (k < 8 ? h2 % p[k] : h3 % p[k]) + off[k]; own token pad / outside [0, V) → all 16 = −1.
//   History comes from the batch (same request) or `look` [req, 2] (ids before the chunk, nearest first, −1 = before
//   the sequence start).
// Lookup (one layer, one rank = heads 8r … 8r+7; warp per (token, head)): row = the ring (K 8, 49 words) of the bucket
//   if it is in this rank's rows, else 0; x_i = fp16(fp32(mul1(b_i | b_{i−1} << 8)) · scale + head_bias[k][i]) (a
//   separate multiply and add, exl3_ref.ring_rows bitwise); Σx² lane l over i = l, l+32, l+64 (fmaf chain from 0) and
//   the warp xor fold; X[t, 96(k−8r) + i] = bf16((x · rsqrtf(Σx² / 96 + eps32)) · head_norm[k][i]).
// Projection (rank r: its 768 input columns of key_proj ‖ value_proj, [15360, 768] fp16; bias on rank 0 only):
//   P_r = bf16(acc + bias), acc = Σ_k X·W with exact products — W split into bf16 hi + lo (exact), per k16 step one
//   bf16 MMA with hi then one with lo, k ascending (mma.sync m16n8k16, fp32 accumulate; a row's chain never depends on
//   T). The caller all-reduces: P = bf16(P_0 + P_1).
// Update (replicated; one 384-thread CTA a token, thread i owns h = 8i … 8i+7; sums: chain over v from 0, warp xor
//   fold, warps 0 … 11 in order; Σx² chains use fmaf, the dot sums plain adds of the bf16 products):
//   kn = bf16((k_c · rsqrtf(Σk²/3072 + eps32)) · norm_key_c), qn likewise from R_c with norm_query_c
//   d = bf16(Σ bf16(kn · qn)); d = bf16(d · fp32(1/√3072)); mag = bf16(sqrtf(max(|d|, 1e-6))); g = bf16(σ(sign(d)·mag))
//   sig = (gamma · v) · rsqrtf(Σv²/3072 + eps32)  (fp32, not rounded); upd = bf16((g + branch_scale_c) · sig)
//   R_c = bf16(R_c + upd) if any of the token's 16 buckets ≥ 0, else unchanged.   σ(x) = 1 / (1 + expf(−x)).
#pragma once
#include <string>

#include "core/common.h"

namespace hy4 {

constexpr int kEmbedWords = 1164;             // int16 per token row: 12 groups × (1 + 256·6/16)
constexpr int kEngramWords = 49;              // int16 per Engram row: 1 + 96·8/16
constexpr int kEngramProjN = 5 * kHidden;     // 15360: key 0..3 ‖ value
constexpr int kEngramRankK = 8 * kEngramDim;  // 768 input columns a rank

// ---- embedding ----
// trellis [V, 1164] int16, signs [12, 256] fp16; R bf16 [T, 4, 3072]; e16 (optional) fp16 [T, 3072]
void embed(const uint16_t* trellis, const half* signs, const int* ids, int T, bf16* R, half* e16, cudaStream_t s);

// ---- hash ----
struct EngramHash {
  int* token_map = nullptr;  // device int32 [V] (lookup_table)
  int64_t* par = nullptr;    // device int64: mult [4][3], prime [4][16], off [4][16]
  int pad_c = 0;             // token_map[pad]
};
EngramHash engram_hash_make(const int32_t* lookup, const int64_t (*mult)[3], const int64_t (*prime)[16],
                            const int64_t (*off)[16]);
void engram_hash_free(EngramHash& h);
// ids [T] int32; starts [nreq + 1] (row offsets of each request in the batch); look [nreq, 2]; out int32 [4, T, 16]
void engram_hash(const EngramHash& h, const int* ids, int T, const int* starts, int nreq, const int* look, int* out,
                 cudaStream_t s);

// ---- table (one layer, one rank) ----
struct EngramTable {
  const uint16_t* rows = nullptr;  // device-visible ring rows of buckets [row0, row1), 49 int16 each
  int64_t row0 = 0, row1 = 0;
  half* head_bias = nullptr;       // device fp16 [16, 96]
  int64_t mult[3] = {}, prime[16] = {}, off[16] = {};  // host copies (layer_multipliers, head_vocab_sizes, head_offsets)
  void* alloc = nullptr;           // what to free
  int mode = 0;
  double load_s = 0;               // wall time of the read
  bool direct = false;             // read with O_DIRECT (no page cache)
};
// mode 2 (the engine's): cudaMallocManaged (preferred location + accessed by the GPU) filled through pinned staging
// buffers; mode 1: the same into cudaMalloc memory; mode 0: pinned host memory
// mapped for the GPU (vLLM's cpu_offload form) — on GB10 its random-row gather is ~130× slower (T = 4096: 3.7 ms vs
// 29 µs a layer, test_engram.py). layer: decoder layer (1, 11, 21, 31); rank 0 → heads 0–7, rank 1 → heads 8–15.
EngramTable engram_table_load(const std::string& ngram_file, int layer, int rank, int mode);
void engram_table_free(EngramTable& t);

// head_norm fp16 [16, 96] device; hashes int32 [T, 16] (this layer); X bf16 [T, 768]; rows_out (optional) fp16
// [T, 8, 96] = the decoded rows before the norm (0 where not found)
void engram_lookup(const EngramTable& tab, const half* head_norm, const int* hashes, int rank, int T, bf16* X,
                   half* rows_out, cudaStream_t s);

// ---- projection ----
struct EngramProj {
  half* w = nullptr;     // device fp16 [15360, 768]: this rank's input columns, rows key 0..3 then value
  half* bias = nullptr;  // device fp16 [15360] on rank 0, null on rank 1
};
// key_w [12288, 1536], val_w [3072, 1536], key_b [12288], val_b [3072] (host fp16 bits as stored)
EngramProj engram_proj_make(const uint16_t* key_w, const uint16_t* val_w, const uint16_t* key_b, const uint16_t* val_b,
                            int rank);
void engram_proj_free(EngramProj& p);
// X bf16 [T, 768] → P bf16 [T, 15360] (this rank's partial)
void engram_proj(const EngramProj& p, const bf16* X, int T, bf16* P, cudaStream_t s);

// ---- gated update ----
struct EngramGate {
  half* nk = nullptr;     // norm_key [4, 3072]
  half* nq = nullptr;     // norm_query [4, 3072]
  half* bs = nullptr;     // branch_scales [4, 3072] (unified_per_hc_scales)
  bf16* gamma = nullptr;  // unified_pre_gamma [3072]
};
EngramGate engram_gate_make(const uint16_t* nk, const uint16_t* nq, const uint16_t* bs, const uint16_t* gamma);
void engram_gate_free(EngramGate& g);
// R bf16 [T, 4, 3072] in place; P bf16 [T, 15360] (all-reduced); hashes int32 [T, 16] (this layer)
void engram_update(const EngramGate& g, bf16* R, const bf16* P, const int* hashes, int T, cudaStream_t s);

}  // namespace hy4
