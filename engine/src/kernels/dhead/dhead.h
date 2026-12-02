// dhead.h — DFly drafting kernels (model/dfly.cc): P3206's argmax keys and pick, P3201's draft q rows, P3207's EXL3
// k-group partials and their finish, P753's paced L2 prefetch.
#pragma once
#include <cstdint>

#include "core/common.h"

namespace hy4 {

// out[b] = the token of the max key of both [b][w] (both ranks' parts, P3206 below)
void dhead_pick(const uint64_t* both, int B, int w, int* out, cudaStream_t s);

// P3201 prob_draft: qs[(slot[b] · kDflyLayers + step) · V …] = lg[b · V …] for b < B (a drafting step's fp32 rows into
// each slot's draft rows, kept until that slot's verify; a plain copy). V % 4 == 0, 16-B aligned rows; slot: device [B]
void dhead_qrows(const float* lg, int B, int V, const int* slot, int step, float* qs, cudaStream_t s);

// P3206 draft_argmax: part[b · kArgParts + g] = the largest argmax key of CTA g's slice of row b of lg (row stride ld,
// Vh values, token ids off … off + Vh − 1) — key(v, t) = ord(v) << 32 | (0xffffffff − t), ord the order-preserving
// fp32 bits with −0 as +0 and every NaN above +inf: the max key over both ranks' parts (dhead_pick) is torch.argmax of
// the full row (sample_rows' greedy token: the first maximum, a NaN the maximum). Integer max: any grid, same token.
constexpr int kArgParts = 8;
void dhead_argpart(const float* lg, int B, int ld, int Vh, int off, uint64_t* part, cudaStream_t s);

// P3207 draft_hpre — exl3_linear split by its k groups (S = exl3_split: the chain of exl3.h): dhead_groups writes the
// fp32 partial of groups g0 … g1 − 1 for rows x [M ≤ 8][ldx] (each group's MMA chain from +0 over its k tiles, the A
// fragments rot128 of those rows — P1301's partial rows) to z[((g − g0)·zM + zr + m)·out …]; dhead_gfinish sums all S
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

// P753 draft_l2pf: L2 prefetch (cp.async.bulk.prefetch, one block, paced at gbps GB/s; 0: at once) of up to `bytes`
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

}  // namespace hy4
