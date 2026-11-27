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
// Layouts (P181 exl3_strips): w.strips = false reads the trellis as stored, [in/16][out/16][16K]; true reads it as
// strips [out/128][in/16][8][16K] (exl3_to_strips at load: a 128-column block's tiles in k order, so a CTA's k group
// is one contiguous run of DRAM). Same tiles, same operands, same chain: every path gives the same bits on either.
// P182 exl3_pdl: the fused kernel is launched as a programmatic dependent — its first kPf k tiles' weights are
// requested before griddepcontrol.wait (they do not depend on the previous kernel), x is read and y written after it.
//
// Requirements: in, out multiples of 128; x 16-byte aligned, ldx % 4 == 0; y contiguous [M, out]; trellis 16-byte
// aligned; M ≤ 65535 · 16.
#pragma once
#include "core/common.h"

namespace hy4 {

constexpr int kExl3Fused = 16;  // rows of one fused-kernel CTA (the M side of the MMA)

// Groups S of a shape (1, 2, 3, 4, 6 or 8; the K-split of the chain — part of the numerics, see above)
int exl3_split(int in, int out);
// Bytes of the workspace the tiled path wants at M rows (M · in fp16), 0 where the fused kernel runs anyway
size_t exl3_ws_bytes(const Exl3Mat& w, int M);

// y [M, out] fp32 = …   (ws: exl3_ws_bytes(w, M) bytes or nullptr — then the fused kernel runs at any M, same bits)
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

// Trellis bytes (in/16 · out/16 · 16K int16)
size_t exl3_trellis_bytes(const Exl3Mat& w);
// P181: relay w's trellis in place as strips and set w.strips (the loader owns the buffer; tmp: exl3_trellis_bytes(w)
// bytes of device memory, free again when the call's stream work is done)
void exl3_to_strips(Exl3Mat& w, void* tmp, cudaStream_t s);

// Shared-memory opt-ins for every kernel instantiation; call once before any graph capture (calls do it lazily too)
void exl3_init();

}  // namespace hy4
