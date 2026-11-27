// ihc.h — Hy4's identity hyper-connections (docs/model.md "iHC") with the numerics of vLLM's fused boundary
// (vllm/csrc/hy_v4_ihc_kernels.cu, round_before_norm = false for the sublayer pres, true for the head), and the plain
// RMSNorms of the post-norms (all-reduce + norm). Residual R [T, 4, 3072] bf16; runs replicated on both ranks (no TP).
//
// One fp32 order for every T (batch-invariant; vLLM itself differs between its ≤ 48-token and prefill paths):
//   F = R.flatten (q = j·3072 + h), 48 slices of 256 q (slice s: stream s/12, h ∈ [256·(s%12), +256)); in slice s lane l
//   owns q = 256s + 8l + v (v = 0..7): chain c = fmaf(F_q, w_q, c) from 0 over v, then the warp's xor fold (16, 8, 4, 2,
//   1) → slice partial P_s; stat = P_0, then stat += P_s for s = 1 … 47 (in that order). The same for Σ F² (fmaf(F, F)).
//   rstd   = rsqrtf(ΣF² / 12288 + 1e-5)
//   pre_j  = 1 / (1 + expf(−fmaf(mix_j · rstd, scale0, base_j))) + 1e-6                       j = 0..3
//   post_j = 2 · (1 / (1 + expf(−fmaf(mix_{4+j} · rstd, scale1, base_{4+j})))) + 1e-6
//   a[h]   = fmaf(pre_3, R_3, fmaf(pre_2, R_2, fmaf(pre_1, R_1, fmaf(pre_0, R_0, 0))))          fp32, not rounded
//   inp    = bf16((a · rnorm) · w),  rnorm = rsqrtf(Σa² / 3072 + 1e-5),  Σa²: per-row reduction below
// head (model.hc_head; 4 mixers, one scale): pre_j as above with scale0 = hc_head_scale; a = Σ_j (pre_j · R_j) as plain
//   multiply + add (no FMA, vLLM round_before_norm = true), a ← bf16(a), then h = bf16((a · rnorm) · w_norm).
// post: R'_j[h] = bf16(fmaf(post_j, y[h], R_j[h])) — the statistics of the next pre read the rounded R'.
// Per-row reduction of 3072 (Σa², the norms): 384 threads, thread i owns h = 8i + v: chain from 0 over v (fmaf), warp
//   xor fold, then the 12 warp sums in order (w0 + w1 + … + w11).
// RMSNorm (post_proj_norm, post_fc2_norm, combine_output_norm = norm after the TP2 all-reduce): x = bf16(a + b) of the
//   two ranks' bf16 partials (or x alone), out = bf16((x · rsqrtf(Σx² / n + eps)) · w) — the flashinfer
//   trtllm allreduce+norm form (fp32_acc sum rounded to bf16, norm in fp32, one rounding).
//
// Base: two kernels a boundary (slice statistics on 48 × ⌈T/tb⌉ one-warp CTAs, then one 384-thread CTA a token).
#pragma once
#include "core/common.h"

namespace hy4 {

constexpr int kIhcSlices = 48;  // 256-q slices of the 12288-long mixer rows

struct IhcW {
  float* fn = nullptr;    // device fp32 [nm, 12288] (hc_fn / hc_head_fn as stored)
  float* sb = nullptr;    // device fp32 [nm + 2]: base[nm], scale0, scale1 (head: scale1 unused)
  bf16* normw = nullptr;  // device bf16 [3072]: input_layernorm / post_attention_layernorm / model.norm
  int nm = 8;             // 8 (sublayer pre) or 4 (head)
};
// From host arrays (fn [nm, 12288], base [nm], scale [nm == 8 ? 2 : 1], normw [3072] bf16 bits).
IhcW ihc_make(int nm, const float* fn, const float* base, const float* scale, const uint16_t* normw);
void ihc_free(IhcW& w);

// Workspace for ihc_pre / ihc_head: floats needed at T tokens (slice partials [48][T][nm + 1]).
inline size_t ihc_ws_floats(int T) { return size_t(kIhcSlices) * T * 9; }

// Shapes: R bf16 [T, 4, 3072] (updated in place when y is given); y bf16 [T, 3072]; post fp32 [T, 4]; inp/h bf16
// [T, 3072]. y == nullptr: no post step. post_in may alias post_out (read before it is written).
void ihc_post(bf16* R, const bf16* y, const float* post, int T, cudaStream_t s);
void ihc_pre(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* inp,
             cudaStream_t s);
void ihc_head(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, bf16* h, cudaStream_t s);
// y = RMSNorm_zw(z) (written to y: rmsnorm(z, nullptr, zw, T, kHidden, kEps, y)), then ihc_pre(w, R, y, post_in, …);
// P361 (T ≤ 64, with P360): one statistics launch does both (p360_ihc_dec.cuh) — the same bits.
// P440 (T ≥ 65): one P241-style launch does both (p440_ihc_pfnorm.cuh); keep_y = false lets it skip storing y (the
// caller reads y nowhere else; the other paths always write it — y must stay a valid buffer).
void ihc_pre_norm(const IhcW& w, bf16* R, const bf16* z, const bf16* zw, bf16* y, const float* post_in, int T,
                  float* ws, float* post_out, bf16* inp, cudaStream_t s, bool keep_y = true);

// out [T, n] = RMSNorm_w(bf16(a + b)) (b == nullptr: x = a); n % 8 == 0, n ≤ 8192. sum_out (optional) = bf16(a + b).
void rmsnorm(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
             cudaStream_t s);

}  // namespace hy4
