// ihc.h — Hy4's identity hyper-connections (docs/model.md "iHC") with the numerics of vLLM's fused boundary
// (vllm/csrc/hy_v4_ihc_kernels.cu, round_before_norm = false for the sublayer pres, true for the head), and the plain
// RMSNorms of the post-norms (all-reduce + norm). Residual R [T, 4, 3072] bf16; runs replicated on both ranks (no TP).
//
// Arithmetic (one fp32 order for every T; the schedules): kernels/mhc/ihc_lib.h.
// RMSNorm (post_proj_norm, post_fc2_norm, combine_output_norm = norm after the TP2 all-reduce): x = bf16(a + b) of the
//   two ranks' bf16 partials (or x alone), out = bf16((x · rsqrtf(Σx² / n + eps)) · w) — the flashinfer
//   trtllm allreduce+norm form (fp32_acc sum rounded to bf16, norm in fp32, one rounding).
//
// Base: two kernels a boundary (slice statistics on 48 × ⌈T/tb⌉ one-warp CTAs, then one 384-thread CTA a token).
#pragma once
#include "core/common.h"

namespace hy4 {
struct IhcPolicy {  // the hyper-connection library's iHC policy (kernels/mhc/ihc_lib.h)
  static constexpr int kHidden = hy4::kHidden;
  static constexpr float kEps = hy4::kEps;
};
}  // namespace hy4
#include "kernels/mhc/ihc_lib.h"

namespace hy4 {

constexpr int kIhcSlices = ihclib::kSlices;  // 256-q slices of the 12288-long mixer rows
using IhcW = ihclib::IhcW;

// From host arrays (fn [nm, 12288], base [nm], scale [nm == 8 ? 2 : 1], normw [3072] bf16 bits).
IhcW ihc_make(int nm, const float* fn, const float* base, const float* scale, const uint16_t* normw);
void ihc_free(IhcW& w);

// Workspace for ihc_pre / ihc_head: floats needed at T tokens (slice partials [48][T][nm + 1]).
inline size_t ihc_ws_floats(int T) { return ihclib::ws_floats(T); }

// Shapes: R bf16 [T, 4, 3072] (updated in place when y is given); y bf16 [T, 3072]; post fp32 [T, 4]; inp/h bf16
// [T, 3072]. y == nullptr: no post step. post_in may alias post_out (read before it is written).
void ihc_post(bf16* R, const bf16* y, const float* post, int T, cudaStream_t s);
void ihc_pre(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* inp,
             cudaStream_t s);
void ihc_head(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, bf16* h, cudaStream_t s);
// y = RMSNorm_zw(z) (written to y: rmsnorm(z, nullptr, zw, T, kHidden, kEps, y)), then ihc_pre(w, R, y, post_in, …);
// P2412 (T ≤ 64, with P2411): one statistics launch does both (kernels/mhc/ihc_lib.cuh dec) — the same bits.
void ihc_pre_norm(const IhcW& w, bf16* R, const bf16* z, const bf16* zw, bf16* y, const float* post_in, int T,
                  float* ws, float* post_out, bf16* inp, cudaStream_t s);

// out [T, n] = RMSNorm_w(bf16(a + b)) (b == nullptr: x = a); n % 8 == 0, n ≤ 8192. sum_out (optional) = bf16(a + b).
void rmsnorm(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
             cudaStream_t s);

}  // namespace hy4
