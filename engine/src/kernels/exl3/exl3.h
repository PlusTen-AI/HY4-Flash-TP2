// exl3.h — dense EXL3 linear (mul1 codebook, K 4 / 6 / 8 bits) for one rank's slice: docs/model.md "Linear layers".
//
//   xh = fp16( H128(fp32(x) · fp32(suh)) · 0.088388347648 )      per 128-block of k (tools/ref/exl3_ref.py rotate_in)
//   y  = H128( xh @ W' ) · 0.088388347648 · fp32(svh)              per 128-block of n, fp32
// W' (fp16, [in, out]) is decoded from the trellis in registers (exl3_dq.cuh lane_frag); the MMA is
// mma.m16n8k16 f16 × f16 → f32. Butterflies: fp32, strides 1, 2, … 64 ascending (the reference's order).
//
// Numerics contract (batch invariance, bitwise): a row's output depends only on that row and the shape. The k tiles
// are cut into S contiguous groups (S = exl3_split(in, out): shape only, never M); each group is one fp32 MMA chain
// over its k16 tiles ascending, starting from +0; the groups combine as v = G0, v += G1, … in order; then the output
// transform. Every path below runs exactly that chain:
//   M ≤ kExl3Fused·4 (decode, verify) or no workspace: fused kernel — rotation in the prologue, a thread-block cluster
//      of S CTAs along k (one group each), groups summed through distributed shared memory (no workspace, no atomics);
//   M > kExl3Fused·4 with a workspace: exl3_rotate into ws, then a tiled GEMM (128 × 128 tiles, the S groups folded in
//      registers at their boundaries).
// No float atomics anywhere; no global state. Calls may run concurrently on any streams (each with its own ws).
//
// TP slices: an input split (rows of the trellis, suh) is a pointer offset into the stored tensors (in / 16 tiles
// per k block are contiguous); an output split (trellis dim 1, svh) is not contiguous: copy it at load into its own
// [in/16, out_rank/16, 16K] buffer. Cuts at multiples of 128.
//
// P182 exl3_pdl: the fused kernel is launched as a programmatic dependent — its first k tiles' weights are requested
// before griddepcontrol.wait (they do not depend on the previous kernel), x is read and y written after it.
// P185 exl3_nocl (M ≤ 16, S > 1, ws given): no cluster — each CTA stores its group's fp32 partial rows in ws, a finish
// kernel (programmatic dependent) sums them v = G0, v += G1, … and runs the output transform: the same chain, same bits.
// The fused path then writes ws too, so calls that may run concurrently need their own ws (or nullptr: the cluster).
// P300 exl3_deep (with P185, M ≤ 8, K 8, ≤ 48 CTAs, ≤ 24 k tiles a group): the whole group in registers before the
// wait. P301 exl3_fin: the finish kernel's S loads unrolled and its dependents let launch at once. Loads / launch
// order only: same bits.
//
// P320 exl3_pf (M > 64, ws given): the tiled path as p320_pf.cuh — 64-row CTAs (2 an SM), the rotation in row slabs
// each under the previous slab's GEMM (programmatic dependents, completion chained) — same chain, same bits.
// Requirements: in, out multiples of 128; x 16-byte aligned, ldx % 4 == 0; y contiguous [M, out]; trellis 16-byte
// aligned; M ≤ 65535 · 16.
#pragma once
#include "core/common.h"

namespace hy4 {

constexpr int kExl3Fused = 16;  // rows of one fused-kernel CTA (the M side of the MMA)

// Groups S of a shape (1, 2, 3, 4, 6 or 8; the K-split of the chain — part of the numerics, see above)
int exl3_split(int in, int out);
// Bytes of the workspace for any call of up to M rows: the tiled path's xh (M · in fp16, M > 64) and P185's partials
// (S · min(M, 16) · out fp32, split shapes)
size_t exl3_ws_bytes(const Exl3Mat& w, int M);

// y [M, out] fp32 = …   (ws: exl3_ws_bytes(w, M) bytes or nullptr — then the cluster kernel runs at any M, same bits)
void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);
// y [M, out] bf16 = bf16(…)  (one rounding of the fp32 result)
void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws = nullptr);
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws = nullptr);
// y [M, out] fp32 += …      (y_new = y_old + v, one fp32 add: partial sums, shared + routed)
void exl3_linear_acc(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);
void exl3_linear_acc(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);

// The MMA operand xh [M, in] fp16 (row stride in), as every path computes it
void exl3_rotate(const Exl3Mat& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t s);
void exl3_rotate(const Exl3Mat& w, const float* x, int M, int ldx, half* xh, cudaStream_t s);
// W' [in, out] fp16 row-major (tests). how: 0 lane_frag (the GEMMs' decode), 1 state<K>, 2 dq4<K> (exl3_dq.cuh)
void exl3_reconstruct(const Exl3Mat& w, half* wp, cudaStream_t s, int how = 0);

// Shared-memory opt-ins for every kernel instantiation; call once before any graph capture (calls do it lazily too)
void exl3_init();

}  // namespace hy4
