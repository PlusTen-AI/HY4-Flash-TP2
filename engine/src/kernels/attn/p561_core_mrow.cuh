// p561_core_mrow.cuh — P2026 attn_mrow: the decode / verify attn_core of a step's rows (any B sequences, M ≤ 128) as
// row pieces that fill the GPU, selected by patch::on(attn_mrow). Included by attn.cu inside its anonymous namespace
// (CoreP, LatPol). The kernels are the latent library's chunk-fold skeleton (kernels/latent/dec.cuh latent::k_dec +
// latent::k_dec_fold) with this core's policy (attn.cu LatPol: natural exp, 576 dims as two halves of 288, the sink).
//
// Bitwise contract — every output element is the base's (attn.cu k_core): the same compacted key list and chunk starts,
// the same 32-key tiles, scores, online softmax per (head, tile) and P·V chain per (head, dim) as P2021 (whose per-tile
// code this is), the same chunk partials (m, l, o) — and their left fold in chunk order from the empty state (empty
// chunks skipped), then the same final / partial. Only the schedule differs: a row (32 heads, P2021's CTA) is cut into
// G pieces of consecutive chunks (cut by the row's key count; G by M only, ≤ the chunk count): piece 0 folds its
// chunks as it goes (the fold's prefix), pieces 1 … G − 1 store each chunk's partial; a second kernel (a programmatic
// dependent, one CTA per (row, head)) continues the left fold from piece 0's state over the stored partials in chunk
// order. A row's bits do not depend on G, on the cut, on M or on the other rows. G = 1: P2021's CTA with its output.
// Every round of the list compaction requested at once (P2021: one round after the other).
//   ws (attn_core_ws_bytes, at its kMrowOff): per (row, 32-head pair) nch + 1 slots of kMrowSlot floats — slot 0
//   piece 0's state [2 groups][16 heads o | m | l] + its end chunk (int), slot 1 + c chunk c's partial (m = −inf: empty).
#pragma once

namespace p561 {

constexpr int kSlot = latent::dec::kSlot;  // floats a slot (two 16-head groups + the header)
constexpr int kMaxRows = 23;               // rows that may be cut (the workspace holds them): M · 2 < kDecCtas
static_assert(kSlot == 2 * kAttnSlab + 4, "the workspace slot of the library's skeleton");

// pieces a row: one wave of 48 CTAs (one CTA an SM), G = ⌊48 / rows⌋ ≤ the chunks — only for kMinRows ≤ M ≤
// kMaxRows, where P2022's chunk CTAs ran (below: P2022 is as fast; from M = 24 P2021 runs, and cutting its rows costs
// more in stored partials than it gains — measured M = 24 G = 2 / 4 / 8: DSA 90 → 94 / 123 / 154 µs; an L2 prefetch
// of the keys 2 / 6 / 12 tiles ahead was slower too); HY4_MROW_G forces G (tests)
constexpr int kMinRows = 7;
inline int pieces(int M, int npr, int nch) {
  static int force = -1;
  if (force < 0) {
    const char* e = std::getenv("HY4_MROW_G");
    force = e && *e ? std::atoi(e) : 0;
  }
  if (force > 0) return std::min(force, nch);
  if (M < kMinRows || M > kMaxRows) return 0;  // not taken
  return std::max(1, std::min(nch, 48 / (M * npr)));
}

size_t ws_bytes(int nh, int ld) {
  const int nch = cdiv(ld > 0 ? ld : kWindow, kAttnChunk);
  return (size_t)kMaxRows * std::max(1, nh / 32) * (nch + 1) * kSlot * 4;
}

// false: not taken (the next path runs). ws: this patch's area of the workspace.
inline bool run(const CoreP& P, bool exact_p, float* ws, cudaStream_t s) {
  if (P.nhs % 2) return false;
  const int npr = P.nhs / 2, G = pieces(P.M, npr, P.nch);
  if (G < 1 || (G > 1 && P.M > kMaxRows)) return false;
  constexpr int smem0 = int(sizeof(latent::dec::Smem<LatPol, false>));
  constexpr int smem1 = int(sizeof(latent::dec::Smem<LatPol, true>));
  static int ok = -1;
  if (ok < 0) {
    ok = smem1 <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(latent::k_dec<LatPol, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem0));
      CUDA_CHECK(cudaFuncSetAttribute(latent::k_dec<LatPol, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1));
    }
  }
  if (!ok) return false;
  const dim3 grid(P.M * npr * G);
  auto k = exact_p ? latent::k_dec<LatPol, true> : latent::k_dec<LatPol, false>;
  const int smem = exact_p ? smem1 : smem0;
  if (p380::on(P.M)) p380::launch(k, grid, dim3(kT), smem, s, P, G, ws);  // P380
  else k<<<grid, kT, smem, s>>>(P, G, ws);
  CUDA_CHECK(cudaGetLastError());
  if (G == 1) return true;
  cudaLaunchConfig_t f = {};
  f.gridDim = dim3(P.M * npr * 32);
  f.blockDim = dim3(128);
  f.stream = s;
  cudaLaunchAttribute fa[1];
  fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  fa[0].val.programmaticStreamSerializationAllowed = 1;
  f.attrs = fa;
  f.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&f, latent::k_dec_fold<LatPol>, P, ws));
  return true;
}

}  // namespace p561
