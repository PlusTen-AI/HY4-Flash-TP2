// p184_core_pf.cuh — P2020 attn_core_pf: the large-M attn_core (base: attn.cu k_core<false, XP>, one CTA per (row,
// 16-head set)) with one CTA per (row, 32 heads), selected by patch::on(attn_core_pf). Included by attn.cu inside its
// anonymous namespace (CoreP, the constants, helpers and the fold formulas).
//
// Bitwise contract — every output element is the base's: a head's numbers never depend on the other heads, and every
// per-head operation is the base's: the same compacted key list and chunk starts, the same 32-key tiles, the scores
// as the two k-halves' m16n8k16 chains Sᵀ = K·Qᵀ (dims 0…287 | 288…575, 18 k16 steps each from +0, keys on M, heads
// on N) added and × 1/16, the same online softmax per tile and head (max, f, p, P = bf16(p) [+ lo], l = l·f + Σp), the
// same P·V chain per (head, dim) (o·f, then the k16 MMAs of the tile in order), the same chunk folds and final /
// partial. Only the placement differs: the base's two CTAs of a row (heads 0–15 | 16–31) gathered every key tile
// twice; here one CTA gathers it once for all 32 heads (warp: heads 8·(w>>1) …, k-half w & 1, both key halves of the
// tile; softmax 4 heads a warp; P·V dims 64w … for both 16-head tiles).
#pragma once

namespace p184 {

constexpr int NH = 32;

struct Smem {
  bf16 k[2][kKT][kRS];
  float s[2][NH][kKT + 1];
  bf16 p[NH][kKT + 8];
  bf16 pl[NH][kKT + 8];
  float f[NH], fa[NH], fb[NH];
  int fm[NH];
  int key[kAttnMaxList];
  int cs[kMaxCh + 2];
  int wcnt[8];
};

// grid: (row, 32-head pair) row-major, P.nhs even. 256 threads.
template <bool XP>
__global__ void __launch_bounds__(kT, 1) k_core_pf(CoreP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int npr = P.nhs / 2, pr = blockIdx.x % npr, r = blockIdx.x / npr, nch = P.nch;
  const AttnRow rw = P.rows[r];
  const int wlen = P.list ? P.ld : kWindow;
  const int hb = NH * pr;  // first head of the CTA (relative to h0)

  const int nt = warp >> 1, kh = warp & 1;
  uint32_t qb[18][2];
  {
    const bf16* qr = P.q + ((size_t)r * P.H + P.h0 + hb + 8 * nt + g) * kKvRow + 288 * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 18; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  {  // compaction (the base's, chunks 0 … nch − 1)
    const int e1 = wlen;
    int base = 0;
    for (int bb = 0; bb < e1; bb += kT) {
      const int i = bb + tid;
      const int code = i < e1 ? entry_code(P, rw, r, i) : -1;
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.key[pre] = code;
      if (i < e1 && i % kAttnChunk == 0) S.cs[i / kAttnChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) {
      for (int c = (e1 + kAttnChunk - 1) / kAttnChunk; c < nch; c++) S.cs[c] = base;
      S.cs[nch] = base;
    }
    __syncthreads();
  }

  int cc = 0;
  while (cc < nch && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < nch ? S.cs[cc] : 0;
  auto issue = [&](int o, int n, int buf) {
    for (int i = tid; i < kKT * 72; i += kT) {
      const int kk = i / 72, part = i - kk * 72;
      bf16* dst = &S.k[buf][kk][part * 8];
      if (kk < n) cp_async16(dst, key_ptr(P, rw, S.key[o + kk]) + part * 8, true);
      else cp_async16(dst, P.q, false);
    }
    cp_commit();
  };
  if (cc < nch) issue(off, min(kKT, S.cs[cc + 1] - off), 0);

  float o[2][8][4], ac[2][8][4];
#pragma unroll
  for (int ht = 0; ht < 2; ht++)
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) o[ht][j][e] = 0.f, ac[ht][j][e] = 0.f;
  float m[4], l[4], am[4], al[4];
#pragma unroll
  for (int x = 0; x < 4; x++) m[x] = -INFINITY, l[x] = 0.f, am[x] = -INFINITY, al[x] = 0.f;

  for (int ti = 0; cc < nch; ti++) {
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < nch && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < nch ? S.cs[ncc] : 0;
    }
    cp_wait0();
    __syncthreads();
    if (ncc < nch) issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    {  // Sᵀ partials (k-half kh) of keys 0…31 (two m16 tiles) × heads 8nt …
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int kk = 0; kk < 18; kk++)
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][288 * kh + 16 * kk + (lane >> 4) * 8]);
          mma_bf16(acc[mt], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
        }
      const int hh = 8 * nt + 2 * t;
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int key = 16 * mt + g;
        S.s[kh][hh][key] = acc[mt][0], S.s[kh][hh + 1][key] = acc[mt][1];
        S.s[kh][hh][key + 8] = acc[mt][2], S.s[kh][hh + 1][key + 8] = acc[mt][3];
      }
    }
    __syncthreads();
#pragma unroll
    for (int x = 0; x < 4; x++) {  // softmax: warp → heads 4·warp + x, lane → key
      const int h = 4 * warp + x;
      const float sc = lane < n ? __fmul_rn(__fadd_rn(S.s[0][h][lane], S.s[1][h][lane]), 0.0625f) : -INFINITY;
      const float mn = fmaxf(m[x], warp_max(sc));
      const float pj = expf(__fsub_rn(sc, mn));
      const float fac = expf(__fsub_rn(m[x], mn));
      l[x] = __fadd_rn(__fmul_rn(l[x], fac), warp_sum(pj));
      m[x] = mn;
      S.p[h][lane] = __float2bfloat16_rn(pj);
      if (XP) S.pl[h][lane] = __float2bfloat16_rn(__fsub_rn(pj, rbf(pj)));
      if (lane == 0) S.f[h] = fac;
      if (lastt) {
        const Fold fd = fold_ml(am[x], al[x], m[x], l[x]);
        if (lane == 0) S.fa[h] = fd.fa, S.fb[h] = fd.fb, S.fm[h] = fd.mode;
        m[x] = -INFINITY, l[x] = 0.f;
      }
    }
    __syncthreads();
    {  // o = o·f + P·V: warp → dims 64·warp …, both 16-head tiles
#pragma unroll
      for (int ht = 0; ht < 2; ht++) {
        const float f0 = S.f[16 * ht + g], f1 = S.f[16 * ht + g + 8];
#pragma unroll
        for (int j = 0; j < 8; j++) o[ht][j][0] *= f0, o[ht][j][1] *= f0, o[ht][j][2] *= f1, o[ht][j][3] *= f1;
      }
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++) {
        uint32_t pa[2][4], pq[2][4];
#pragma unroll
        for (int ht = 0; ht < 2; ht++) {
          ldsm_x4(pa[ht][0], pa[ht][1], pa[ht][2], pa[ht][3], &S.p[16 * ht + (lane & 15)][16 * ks + (lane >> 4) * 8]);
          if (XP) ldsm_x4(pq[ht][0], pq[ht][1], pq[ht][2], pq[ht][3], &S.pl[16 * ht + (lane & 15)][16 * ks + (lane >> 4) * 8]);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          uint32_t b0, b1;
          ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][64 * warp + 8 * j]);
#pragma unroll
          for (int ht = 0; ht < 2; ht++) {
            mma_bf16(o[ht][j], pa[ht][0], pa[ht][1], pa[ht][2], pa[ht][3], b0, b1);
            if (XP) mma_bf16(o[ht][j], pq[ht][0], pq[ht][1], pq[ht][2], pq[ht][3], b0, b1);
          }
        }
      }
    }
    if (lastt) {
#pragma unroll
      for (int ht = 0; ht < 2; ht++) {
        const int h0_ = 16 * ht + g, h1_ = h0_ + 8;
        const Fold f0 = {S.fa[h0_], S.fb[h0_], S.fm[h0_]}, f1 = {S.fa[h1_], S.fb[h1_], S.fm[h1_]};
#pragma unroll
        for (int j = 0; j < 8; j++) {
          ac[ht][j][0] = fold_o(ac[ht][j][0], o[ht][j][0], f0), ac[ht][j][1] = fold_o(ac[ht][j][1], o[ht][j][1], f0);
          ac[ht][j][2] = fold_o(ac[ht][j][2], o[ht][j][2], f1), ac[ht][j][3] = fold_o(ac[ht][j][3], o[ht][j][3], f1);
          o[ht][j][0] = o[ht][j][1] = o[ht][j][2] = o[ht][j][3] = 0.f;
        }
      }
    }
    cc = ncc, off = noff;
  }

  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int x = 0; x < 4; x++) {
      const int h = 4 * warp + x;
      if (P.part) {
        float* w = P.part + ((size_t)(2 * pr + h / kNH) * P.M + r) * kAttnSlab;
        w[kNH * kKvLora + h % kNH] = am[x], w[kNH * kKvLora + kNH + h % kNH] = al[x];
      } else {
        final_ml(am[x], al[x], P.sink[hb + h], S.fa[h], S.fb[h]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int ht = 0; ht < 2; ht++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int d = 64 * warp + 8 * j + 2 * t;
      if (P.part) {
        float* w = P.part + ((size_t)(2 * pr + ht) * P.M + r) * kAttnSlab;
        *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(ac[ht][j][0], ac[ht][j][1]);
        *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(ac[ht][j][2], ac[ht][j][3]);
      } else {
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const int h = 16 * ht + g + 8 * hf;
          const float a = S.fa[h], den = S.fb[h];
          const float x0 = final_o(ac[ht][j][2 * hf], a, den), x1 = final_o(ac[ht][j][2 * hf + 1], a, den);
          const size_t i = ((size_t)r * (P.nhs * kNH) + hb + h) * kKvLora + d;
          if (P.o) *reinterpret_cast<uint32_t*>(P.o + i) = pack2(x0, x1);
          if (P.o32) *reinterpret_cast<float2*>(P.o32 + i) = make_float2(x0, x1);
        }
      }
    }
}

// false: not taken (odd head sets, shared memory short): the base runs
inline bool run(const CoreP& P, int rs, bool exact_p, cudaStream_t s) {
  if (P.nhs % 2) return false;
  const int smem = int(sizeof(Smem));
  static int ok = -1;
  if (ok < 0) {
    ok = smem <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(k_core_pf<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_core_pf<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
  }
  if (!ok) return false;
  if (exact_p) k_core_pf<true><<<rs / 2, kT, smem, s>>>(P);
  else k_core_pf<false><<<rs / 2, kT, smem, s>>>(P);
  return true;
}

}  // namespace p184
