// p290_core_dec.cuh — P290 attn_dec: the decode / verify attn_core (base: attn.cu k_core<true, XP>, M · head sets <
// kDecCtas: one CTA per (row, 16 heads, chunk), the row's last CTA folds the chunk partials), selected by
// patch::on(attn_dec). Included by attn.cu inside its anonymous namespace (CoreP, the constants, helpers and the fold
// formulas).
//
// Bitwise contract — every output element is the base's: a head's numbers never depend on the other heads, and every
// per-head operation is the base's: the same compacted keys of the chunk, the same 32-key tiles, the scores as the two
// k-halves' m16n8k16 chains Sᵀ = K·Qᵀ (dims 0…287 | 288…575, 18 k16 steps each from +0) added and × 1/16, the same
// online softmax per tile and head from a fresh state, the same P·V chain per (head, dim), the same chunk partial
// (m, l, o), then the same fold of the partials in chunk order (empty chunks skipped) and the same final / partial.
// Only the schedule differs:
//   · the chunk's first two key tiles are requested together (the base requested tile i + 1 only after tile i had
//     landed: one latency per tile), the next one as soon as a buffer is free; Q after the gather is requested;
//   · the fold runs in a second kernel (a programmatic dependent): one CTA per (row, head), every chunk's m / l and
//     o slice requested at once, the chain in registers — instead of one CTA per (row, head set) walking the chunks
//     one dependent L2 round trip after another.
#pragma once

namespace p290 {

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
struct Smem {
  bf16 k[2][kKT][kRS];
  float s[2][kNH][kKT + 1];
  bf16 p[kNH][kKT + 8];
  bf16 pl[kNH][kKT + 8];  // exact_p: p − bf16(p)
  float f[kNH];
  int key[kAttnChunk];
  int wcnt[8];
  int n;
};

// grid: (row, head set, chunk) row-major, 256 threads (the base's grid). Writes the chunk partial to P.wsp
// [(row · nhs + hs)][nch][kAttnSlab] (an empty chunk: m = −inf only).
template <bool XP, bool PDL = false>  // (PDL: P380 dec_pdl — launched as a programmatic dependent)
__global__ void __launch_bounds__(kT, 1) k_dec(CoreP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  if constexpr (PDL) pdl_wait();
  int b = blockIdx.x;
  const int c = b % P.nch;
  b /= P.nch;
  const int hs = b % P.nhs, r = b / P.nhs;
  const AttnRow rw = P.rows[r];
  const int wlen = P.list ? P.ld : kWindow;

  {  // compaction of entries [c·C, min(wlen, (c+1)·C)) in list order (C = 128 < 256 threads: one pass)
    const int e0 = c * kAttnChunk, e1 = min(wlen, e0 + kAttnChunk), i = e0 + tid;
    const int code = tid < kAttnChunk && i < e1 ? entry_code(P, rw, r, i) : -1;
    const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
    if (lane == 0) S.wcnt[warp] = __popc(bal);
    __syncthreads();
    int pre = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
    pre += __popc(bal & ((1u << lane) - 1));
    if (code >= 0) S.key[pre] = code;
    if (tid == 0) S.n = tot;
    __syncthreads();
  }
  const int nk = S.n, ntile = (nk + kKT - 1) / kKT;
  float* const w = P.wsp + ((size_t)b * P.nch + c) * kAttnSlab;
  if (nk == 0) {  // empty chunk: m = −inf (the fold skips it)
    if (tid < kNH) w[kNH * kKvLora + tid] = -INFINITY;
    return;
  }
  auto issue = [&](int ti, int buf) {
    const int o = ti * kKT, n = min(kKT, nk - o);
    for (int i = tid; i < kKT * 72; i += kT) {
      const int kk = i / 72, part = i - kk * 72;
      bf16* dst = &S.k[buf][kk][part * 8];
      if (kk < n) cp_async16(dst, key_ptr(P, rw, S.key[o + kk]) + part * 8, true);
      else cp_async16(dst, P.q, false);
    }
    cp_commit();
  };
  issue(0, 0);
  if (ntile > 1) issue(1, 1);

  // Q fragments (the base's): warp → keys 16·(w&1), heads 8·((w>>1)&1), k-half w>>2
  const int mt = warp & 1, nt = (warp >> 1) & 1, kh = warp >> 2;
  uint32_t qb[18][2];
  {
    const bf16* qr = P.q + ((size_t)r * P.H + P.h0 + kNH * hs + 8 * nt + g) * kKvRow + 288 * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 18; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // heads 2·warp, 2·warp + 1

  for (int ti = 0; ti < ntile; ti++) {
    const int buf = ti & 1, n = min(kKT, nk - ti * kKT);
    if (ti + 1 < ntile) cp_wait1();
    else cp_wait0();
    __syncthreads();  // (A) tile ti visible
    {  // Sᵀ partial (k-half kh) of keys 16mt … × heads 8nt …: the base's chain
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 18; kk++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][288 * kh + 16 * kk + (lane >> 4) * 8]);
        mma_bf16(acc, a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
      }
      const int hh = 8 * nt + 2 * t, key = 16 * mt + g;
      S.s[kh][hh][key] = acc[0], S.s[kh][hh + 1][key] = acc[1];
      S.s[kh][hh][key + 8] = acc[2], S.s[kh][hh + 1][key + 8] = acc[3];
    }
    __syncthreads();  // (B)
    const bool lastt = ti + 1 == ntile;
#pragma unroll
    for (int x = 0; x < 2; x++) {  // softmax: warp → heads 2·warp + x, lane → key
      const int h = 2 * warp + x;
      const float sc = lane < n ? __fmul_rn(__fadd_rn(S.s[0][h][lane], S.s[1][h][lane]), 0.0625f) : -INFINITY;
      const float mn = fmaxf(m[x], warp_max(sc));
      const float pj = expf(__fsub_rn(sc, mn));
      const float fac = expf(__fsub_rn(m[x], mn));
      l[x] = __fadd_rn(__fmul_rn(l[x], fac), warp_sum(pj));
      m[x] = mn;
      S.p[h][lane] = __float2bfloat16_rn(pj);
      if (XP) S.pl[h][lane] = __float2bfloat16_rn(__fsub_rn(pj, rbf(pj)));
      if (lane == 0) S.f[h] = fac;
      if (lastt && lane == 0) w[kNH * kKvLora + h] = m[x], w[kNH * kKvLora + kNH + h] = l[x];
    }
    __syncthreads();  // (C)
    {  // o = o·f + P·V: warp → dims 64·warp …
      const float f0 = S.f[g], f1 = S.f[g + 8];
#pragma unroll
      for (int j = 0; j < 8; j++) o[j][0] *= f0, o[j][1] *= f0, o[j][2] *= f1, o[j][3] *= f1;
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &S.p[lane & 15][16 * ks + (lane >> 4) * 8]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          uint32_t b0, b1;
          ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][64 * warp + 8 * j]);
          mma_bf16(o[j], a0, a1, a2, a3, b0, b1);
          if (XP) {
            uint32_t c0, c1, c2, c3;
            ldsm_x4(c0, c1, c2, c3, &S.pl[lane & 15][16 * ks + (lane >> 4) * 8]);
            mma_bf16(o[j], c0, c1, c2, c3, b0, b1);
          }
        }
      }
    }
    if (ti + 2 < ntile) {
      __syncthreads();  // (D) every warp's P·V of tile ti done: its buffer is free
      issue(ti + 2, buf);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int d = 64 * warp + 8 * j + 2 * t;
    *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(o[j][0], o[j][1]);
    *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(o[j][2], o[j][3]);
  }
}

// the fold of one (row, head): grid row · nhs · 16 (head fastest), 128 threads × 4 dims. The base's chain: fold_ml
// over the chunks in order from the empty state, fold_o of each dim in the same order, then final_ml / final_o (or
// the folded partial).
__global__ void __launch_bounds__(128) k_dec_fold(CoreP P) {
  pdl_wait();
  const int tid = threadIdx.x, h = blockIdx.x % kNH, b = blockIdx.x / kNH, hs = b % P.nhs, r = b / P.nhs;
  const int nch = P.nch;
  const float* wr = P.wsp + (size_t)b * nch * kAttnSlab;
  float mm[kMaxCh], ll[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c < nch) {
      mm[c] = __ldcg(wr + (size_t)c * kAttnSlab + kNH * kKvLora + h);
      ll[c] = __ldcg(wr + (size_t)c * kAttnSlab + kNH * kKvLora + kNH + h);
    }
  Fold fd[kMaxCh];
  float fm_ = -INFINITY, fl_ = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c < nch) fd[c] = fold_ml(fm_, fl_, mm[c], ll[c]);
  float4 x[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c < nch && fd[c].mode != 2)
      x[c] = __ldcg(reinterpret_cast<const float4*>(wr + (size_t)c * kAttnSlab + h * kKvLora + 4 * tid));
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c < nch && fd[c].mode != 2) {
      v.x = fold_o(v.x, x[c].x, fd[c]), v.y = fold_o(v.y, x[c].y, fd[c]);
      v.z = fold_o(v.z, x[c].z, fd[c]), v.w = fold_o(v.w, x[c].w, fd[c]);
    }
  const int d = 4 * tid;
  if (P.part) {
    float* pw = P.part + ((size_t)hs * P.M + r) * kAttnSlab;
    *reinterpret_cast<float4*>(pw + h * kKvLora + d) = v;
    if (tid == 0) pw[kNH * kKvLora + h] = fm_, pw[kNH * kKvLora + kNH + h] = fl_;
    return;
  }
  const int hb = kNH * hs;
  float a, den;
  final_ml(fm_, fl_, P.sink[hb + h], a, den);
  const float x0 = final_o(v.x, a, den), x1 = final_o(v.y, a, den), x2 = final_o(v.z, a, den), x3 = final_o(v.w, a, den);
  const size_t i = ((size_t)r * (P.nhs * kNH) + hb + h) * kKvLora + d;
  if (P.o) *reinterpret_cast<uint2*>(P.o + i) = make_uint2(pack2(x0, x1), pack2(x2, x3));
  if (P.o32) *reinterpret_cast<float4*>(P.o32 + i) = make_float4(x0, x1, x2, x3);
}

// false: not taken (the base runs). rs = M · nhs < kDecCtas.
inline bool run(const CoreP& P, int rs, bool exact_p, cudaStream_t s) {
  const int smem = int(sizeof(Smem));
  static int ok = -1;
  if (ok < 0) {
    ok = smem <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(k_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_dec<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_dec<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_dec<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
  }
  if (!ok) return false;
  if (p380::on(P.M))  // P380
    p380::launch(exact_p ? k_dec<true, true> : k_dec<false, true>, dim3(rs * P.nch), dim3(kT), smem, s, P);
  else if (exact_p) k_dec<true><<<rs * P.nch, kT, smem, s>>>(P);
  else k_dec<false><<<rs * P.nch, kT, smem, s>>>(P);
  CUDA_CHECK(cudaGetLastError());
  cudaLaunchConfig_t f = {};
  f.gridDim = dim3(rs * kNH);
  f.blockDim = dim3(128);
  f.stream = s;
  cudaLaunchAttribute fa[1];
  fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  fa[0].val.programmaticStreamSerializationAllowed = 1;
  f.attrs = fa;
  f.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&f, k_dec_fold, P));
  return true;
}

}  // namespace p290
