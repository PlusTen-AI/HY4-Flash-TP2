// exl3.h — dense EXL3 linear (mul1 codebook, integer K 4…8 bits) for one rank's slice: docs/model.md "Linear layers".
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
// P300 exl3_deep (with P185, M ≤ 8, K 7 / 8, ≤ 48 CTAs, ≤ 24 k tiles a group): the whole group in registers before the
// wait. P301 exl3_fin: the finish kernel's S loads unrolled and its dependents let launch at once. Loads / launch
// order only: same bits.
//
// P320 exl3_pf (M > 64, ws given): the tiled path as p320_pf.cuh — 64-row CTAs (2 an SM), the rotation in row slabs
// each under the previous slab's GEMM (programmatic dependents, completion chained) — same chain, same bits.
// P510 exl3_pf2 (M > 64, ws given; p510_pf2.cuh) — the prefill exception to the chain above (prefill rule 11-28): per
// output 64-k pieces, each one MMA chain from +0, summed in order in fp32 — batch-invariant and deterministic within
// prefill (any M > 64, any rows, any tiling) but not the decode bits.
// P540 exl3_mid (16 < M ≤ 128 in a decode step, ws given; p540_mid.cuh): by shape and M one of P540's K-split mid
// kernel, P320's kernel, the tiled kernel — all the decode chain: same bits. P543 exl3_mid_fr (p543_fr.cuh): the mid
// kernel with the rotation in its prologue (≤ 32 rows). P544 exl3_mid_pair: exl3_linear2 / _silu / _round /
// _acc_bf16 below at 17 … 128 rows through those kernels (pairs as one grid) + P400 / P401's finishes. P545
// exl3_mid_tk (p545_tk.cuh): narrow outputs at 33 … 128 rows by the tiled kernel split by k groups, partials + finish.
// P470 exl3_w2 (the P185 H8 path, M ≤ 8: K 5 / 7, K 8 not deep with ≥ 12 tiles a group; also inside P400 / P401's
// calls): 4-warp CTAs, each warp two adjacent tiles as one load (p470_w2.cuh) — the same chains, same bits.
// Requirements: in, out multiples of 128; x 16-byte aligned, ldx % 4 == 0; y contiguous [M, out]; trellis 16-byte
// aligned; M ≤ 65535 · 16.
#pragma once
#include "core/common.h"

namespace hy4 {

constexpr int kExl3Fused = 16;  // rows of one fused-kernel CTA (the M side of the MMA)

// Groups S of a shape (1, 2, 3, 4, 6 or 8; the K-split of the chain — part of the numerics, see above)
int exl3_split(int in, int out);
// Bytes of the workspace for any call of up to M rows: the tiled path's xh (M · in fp16, M > 64), P185's partials
// (S · min(M, 16) · out fp32, split shapes) and P540's A fragments (⌈min(M, 128) / 16⌉ · 16 · in fp16, M > 16)
size_t exl3_ws_bytes(const Exl3Mat& w, int M);
// Step kind (as attn_dec_step): on = a decode / verify step — every call runs the decode chain (the fused kernels,
// P540 at 17…128 rows) at any M, the decode bits; off (default) = M > 64 with a workspace runs the prefill kernels
// (P320 same chain, P510 its own: prefill rows batch-invariant over 65…8192). Process-wide, read at launch (graph
// capture): the engine sets it per step from its decode-kind flag.
void exl3_dec_step(bool on);
// Tests: P540's kernel forced (0 the shape / M table, 1 mid, 2 P320's, 3 tiled, 4 P545 tk — all the same bits)
void exl3_mid_variant(int v);
// P590 draft_bf16 (model/dfly_bf16.cc): a hook offered each bf16 → bf16 exl3_linear call first; true = it ran the call
// (a bf16 twin of w). Process-wide, nullptr (none) by default; set only around a drafting.
using Exl3Hook = bool (*)(const Exl3Mat& w, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s);
void exl3_set_hook(Exl3Hook h);

// y [M, out] fp32 = …   (ws: exl3_ws_bytes(w, M) bytes or nullptr — then the cluster kernel runs at any M, same bits)
void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);
// y [M, out] bf16 = bf16(…)  (one rounding of the fp32 result)
void exl3_linear(const Exl3Mat& w, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws = nullptr);
void exl3_linear(const Exl3Mat& w, const float* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws = nullptr);
// y [M, out] fp32 += …      (y_new = y_old + v, one fp32 add: partial sums, shared + routed)
void exl3_linear_acc(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);
void exl3_linear_acc(const Exl3Mat& w, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws = nullptr);

// P400 exl3_pair (K 8, split shapes, 1 ≤ M ≤ 16, ws, with P182 + P185; P544: also 17 … 128 rows of P540's mid / P545
// shapes, any K): a and b read the same x (same in, same S) —
// one fused launch over both matrices' CTAs and one finish launch, each output the base's bits (ws:
// exl3_ws_bytes2). false: not taken (the patch off or the shapes outside), nothing launched — run the base calls.
bool exl3_linear2(const Exl3Mat& a, const Exl3Mat& b, const bf16* x, int M, int ldx, bf16* ya, bf16* yb,
                  cudaStream_t s, void* ws);
size_t exl3_ws_bytes2(const Exl3Mat& a, const Exl3Mat& b, int M);
// P401 exl3_epi (shapes as P400) — the next elementwise kernel in the finish, same bits as the base pair of calls:
//   with P400: act = misc silu_mul(bf16(x @ gate), bf16(x @ up))         (gate.out == up.out)
//   y = fp32(bf16(x @ w))                                                 (exl3_linear fp32 + misc f32_round_bf16)
//   y += x @ w (fp32, stored), yb = bf16(y)                               (exl3_linear_acc + misc f32_to_bf16)
bool exl3_linear2_silu(const Exl3Mat& gate, const Exl3Mat& up, const bf16* x, int M, int ldx, bf16* act,
                       cudaStream_t s, void* ws);
bool exl3_linear_round(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws);
bool exl3_linear_acc_bf16(const Exl3Mat& w, const bf16* x, int M, int ldx, float* y, bf16* yb, cudaStream_t s,
                          void* ws);

// The MMA operand xh [M, in] fp16 (row stride in), as every path computes it
void exl3_rotate(const Exl3Mat& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t s);
void exl3_rotate(const Exl3Mat& w, const float* x, int M, int ldx, half* xh, cudaStream_t s);
// W' [in, out] fp16 row-major (tests). how: 0 lane_frag (the GEMMs' decode), 1 state<K>, 2 dq4<K> / dq2x2<7> (exl3_dq.cuh)
void exl3_reconstruct(const Exl3Mat& w, half* wp, cudaStream_t s, int how = 0);

// Shared-memory opt-ins for every kernel instantiation; call once before any graph capture (calls do it lazily too)
void exl3_init();

}  // namespace hy4
