// p280_core_pf.cuh — P280 attn_pf2: the large-M attn_core after P184 (one CTA per (row, 32 heads)), selected by
// patch::on(attn_pf2). Included by attn.cu inside its anonymous namespace (CoreP, the constants, helpers, fold formulas).
//
// Bitwise contract — every output element is the base's (attn.cu k_core<false, XP>): the same compacted key list and
// chunk starts, the same 32-key tiles, the scores as the two k-halves' m16n8k16 chains (dims 0…287 | 288…575, 18 k16
// steps each from +0) added and × 1/16, the same online softmax and fold per (head, tile), the same P·V chain per
// (head, dim) (o·f, then the tile's two k16 MMAs in order), the same final / partial. Scheduling only:
//  - two groups of 4 warps (heads 0–15 | 16–31) take turns on the tensor cores — G0 QK, G1 QK, G0 P·V, G1 P·V, … (named
//    barriers 1 | 2) — so each group's softmax and fold run under the other group's MMAs (P184: all 8 warps in step,
//    tensor cores idle during the softmax)
//  - softmax: 8 lanes per head (4 heads a warp at once); lane λ holds keys λ, λ+8, λ+16, λ+24, so the base's
//    xor-butterfly sum over 32 lanes (pairs j|j+16, j|j+8, j|j+4, j|j+2, j|j+1) is the same adds: the first two levels
//    in the thread, the last three by shuffles xor 4, 2, 1; the max is order-free
//  - tile loads by group 1 (cp.async, rows past the tile zero-filled as the base), completion on an mbarrier
//  - a tile of ≤ 16 keys skips the QK MMAs of keys 16…31 (padding: their scores are never read)
// P420 attn_pv16 (PV = true): a tile of ≤ 16 keys also skips the P·V k16 step of keys 16…31 — there P = +0 (e^−inf)
//    and the key rows are the zero fill, so the base's MMA is D = C + Σ(+0·+0); measured on GB10 (lc_probe: ±0,
//    every subnormal class, normals, ±inf, NaN) that is bitwise C + 0.0f (−0 → +0, all else unchanged), so the skip
//    adds +0.0f instead (same bits; also for exact_p's lo MMA: (C + 0) + 0 = C + 0)
#pragma once
#ifdef P280_PROF
#define PT(v) { long long _t = clock64(); v += _t - T0; T0 = _t; }
#else
#define PT(v)
#endif

namespace p280 {

constexpr int NH = 32;

// mbarriers (sm_80+ cp.async arrive, sm_90 try_wait) and named barriers
__device__ __forceinline__ void mb_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sm(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sm(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\n"
               "DONE:\n}\n" ::"r"(sm(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

struct Smem {
  bf16 k[2][kKT][kRS];
  float s[2][2][16][kKT + 1];  // [group][k-half][head][key]
  bf16 p[2][16][kKT + 8];
  bf16 pl[2][16][kKT + 8];
  float f[2][16], fa[2][16], fb[2][16];
  int fm[2][16];
  int key[kAttnMaxList];
  int cs[kMaxCh + 2];
  int wcnt[8];
  uint64_t full[2];  // tile buffer b loaded (TMA complete_tx); phase = use count of b & 1
};

// grid: (row, 32-head pair) row-major, P.nhs even. 256 threads = two groups of 4 warps (heads 0–15 | 16–31 of the CTA)
// that take turns on the tensor cores (token barriers 1 | 2): G0 QK, G1 QK, G0 P·V, G1 P·V, … — each group's softmax
// runs under the other group's MMAs.
template <bool XP, bool PV>
__global__ void __launch_bounds__(kT, 1) k_core_pf(CoreP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int npr = P.nhs / 2, pr = blockIdx.x % npr, r = blockIdx.x / npr, nch = P.nch;
  const AttnRow rw = P.rows[r];
  const int wlen = P.list ? P.ld : kWindow;
  const int hb = NH * pr + 16 * grp;  // the group's first head (relative to h0)

  const int nt = wg >> 1, kh = wg & 1;  // QK: heads 8nt … of the group, k-half kh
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
      mb_init(&S.full[0], 128), mb_init(&S.full[1], 128);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
  }

  int cc = 0;
  while (cc < nch && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < nch ? S.cs[cc] : 0;
  // tile load by group 1 (cp.async, 8 threads a key row: 4 rows × 128 B a warp instruction; rows n … 31 zero-filled as
  // the base), completion counted on full[buf] (cp.async.mbarrier.arrive.noinc: each thread's arrival once its copies
  // land)
  auto issue = [&](int o, int n, int buf) {
    const int p0 = (gt & 7) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int kk = (gt >> 3) + 16 * h;
      const bool ok = kk < n;
      const bf16* src = ok ? key_ptr(P, rw, S.key[o + kk]) + p0 : P.q;
      bf16* dst = &S.k[buf][kk][p0];
#pragma unroll
      for (int j = 0; j < 9; j++) cp_async16(dst + 64 * j, ok ? src + 64 * j : src, ok);
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sm(&S.full[buf])) : "memory");
  };
  if (cc < nch && grp == 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);

  float o[16][4], ac[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  // softmax lanes: head sh = wg + 4·(lane >> 3) of the group, keys sl + 8i (state replicated in the head's 8 lanes)
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;  // my turn, the other group's turn, my group
  if (cc < nch && grp == 1) bar_arrive(1, 256);        // G0 starts

#ifdef P280_PROF
  long long T0 = clock64(), t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0, t8 = 0, t9 = 0;
  int ntile = 0;
#endif
  for (int ti = 0; cc < nch; ti++) {
#ifdef P280_PROF
    ntile++;
#endif
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < nch && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < nch ? S.cs[ncc] : 0;
    }
    // group 1, all its warps past their P·V of tile ti − 1 (group 0's came before it): buffer buf ^ 1 is free for
    // tile ti + 1
    if (grp == 1 && ncc < nch) {
      if (ti > 0) bar_sync(bg, 128);
      issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    }
    PT(t1)
    bar_sync(bt, 256);  // my turn
    PT(t2)
    mb_wait(&S.full[buf], (ti >> 1) & 1);
    PT(t3)
    {  // Sᵀ partials (k-half kh) of keys 0…31 (two m16 tiles) × heads 8nt …
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      if (n > 16) {
#pragma unroll
        for (int kk = 0; kk < 18; kk++)
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][288 * kh + 16 * kk + (lane >> 4) * 8]);
            mma_bf16(acc[mt], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
          }
      } else {  // keys 16 … 31 are padding: their scores are never read (the softmax takes −inf there)
#pragma unroll
        for (int kk = 0; kk < 18; kk++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[buf][(lane & 15)][288 * kh + 16 * kk + (lane >> 4) * 8]);
          mma_bf16(acc[0], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
        }
      }
      const int hh = 8 * nt + 2 * t;
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int key = 16 * mt + g;
        S.s[grp][kh][hh][key] = acc[mt][0], S.s[grp][kh][hh + 1][key] = acc[mt][1];
        S.s[grp][kh][hh][key + 8] = acc[mt][2], S.s[grp][kh][hh + 1][key + 8] = acc[mt][3];
      }
    }
    PT(t4)
    bar_arrive(bo, 256);  // the other group's turn
    bar_sync(bg, 128);    // the group's scores complete
    PT(t5)
    {  // softmax of head sh over the tile (the base's operations; sums in the base's butterfly order)
      float sc[4], p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = sl + 8 * i;
        sc[i] = j < n ? __fmul_rn(__fadd_rn(S.s[grp][0][sh][j], S.s[grp][1][sh][j]), 0.0625f) : -INFINITY;
      }
      float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
      const float mn = fmaxf(m, mx);
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = expf(__fsub_rn(sc[i], mn));
      const float fac = expf(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));  // (j + j+16) + (j+8 + j+24)
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, x));
      l = __fadd_rn(__fmul_rn(l, fac), sum);
      m = mn;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        S.p[grp][sh][sl + 8 * i] = __float2bfloat16_rn(p[i]);
        if (XP) S.pl[grp][sh][sl + 8 * i] = __float2bfloat16_rn(__fsub_rn(p[i], rbf(p[i])));
      }
      if (sl == 0) S.f[grp][sh] = fac;
      if (lastt) {
        const Fold fd = fold_ml(am, al, m, l);
        if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        m = -INFINITY, l = 0.f;
      }
    }
    PT(t6)
    bar_sync(bt, 256);  // my turn again (and the group's P complete)
    PT(t7)
    {  // o = o·f + P·V: warp → dims 128·wg …, the group's 16 heads
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] *= f0, o[j][1] *= f0, o[j][2] *= f1, o[j][3] *= f1;
      uint32_t pa[2][4], pq[2][4];
      if (PV && n <= 16) {  // P420: k16 step 0 only, step 1 (P = 0, rows zero) as + 0.0f
        ldsm_x4(pa[0][0], pa[0][1], pa[0][2], pa[0][3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
        if (XP) ldsm_x4(pq[0][0], pq[0][1], pq[0][2], pq[0][3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
#pragma unroll
        for (int j = 0; j < 16; j++) {
          uint32_t b0, b1;
          ldsm_x2_t(b0, b1, &S.k[buf][(lane & 15)][128 * wg + 8 * j]);
          mma_bf16(o[j], pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
          if (XP) mma_bf16(o[j], pq[0][0], pq[0][1], pq[0][2], pq[0][3], b0, b1);
#pragma unroll
          for (int e = 0; e < 4; e++) o[j][e] = __fadd_rn(o[j][e], 0.f);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < kKT / 16; ks++) {
          ldsm_x4(pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], &S.p[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
          if (XP) ldsm_x4(pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], &S.pl[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
        }
#pragma unroll
        for (int jh = 0; jh < 2; jh++)  // dims in two halves (fewer live B fragments); each o[j]: k16 0 then 1
#pragma unroll
          for (int ks = 0; ks < kKT / 16; ks++)
#pragma unroll
            for (int j = 8 * jh; j < 8 * jh + 8; j++) {
              uint32_t b0, b1;
              ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][128 * wg + 8 * j]);
              mma_bf16(o[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
              if (XP) mma_bf16(o[j], pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], b0, b1);
            }
      }
    }
    PT(t8)
    if (!(grp == 1 && ncc >= nch)) bar_arrive(bo, 256);  // the other group's turn (G1's last one has no taker)
    if (lastt) {  // fold_o per head (mode 1 for the first chunk, else 0)
      const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]}, f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
      for (int j = 0; j < 16; j++) {
        ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
        ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
      }
    }
    PT(t9)
    cc = ncc, off = noff;
  }
#ifdef P280_PROF
  if (blockIdx.x == 2001 && lane == 0)
    printf("p280v3 warp %d tiles %d clk/tile: issue %lld turn1 %lld full %lld qk %lld gsync %lld smax %lld turn2 %lld pv %lld fold %lld\n",
           warp, ntile, t1 / ntile, t2 / ntile, t3 / ntile, t4 / ntile, t5 / ntile, t6 / ntile, t7 / ntile, t8 / ntile, t9 / ntile);
#endif

  bar_sync(bg, 128);  // the group's last fold factors read
  if (sl == 0) {
    if (P.part) {
      float* w = P.part + ((size_t)(2 * pr + grp) * P.M + r) * kAttnSlab;
      w[kNH * kKvLora + sh] = am, w[kNH * kKvLora + kNH + sh] = al;
    } else {
      final_ml(am, al, P.sink[hb + sh], S.fa[grp][sh], S.fb[grp][sh]);
    }
  }
  bar_sync(bg, 128);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    if (P.part) {
      float* w = P.part + ((size_t)(2 * pr + grp) * P.M + r) * kAttnSlab;
      *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(ac[j][0], ac[j][1]);
      *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(ac[j][2], ac[j][3]);
    } else {
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        const float a = S.fa[grp][h], den = S.fb[grp][h];
        const float x0 = final_o(ac[j][2 * hf], a, den), x1 = final_o(ac[j][2 * hf + 1], a, den);
        const size_t i = ((size_t)r * (P.nhs * kNH) + hb + h) * kKvLora + d;
        if (P.o) *reinterpret_cast<uint32_t*>(P.o + i) = pack2(x0, x1);
        if (P.o32) *reinterpret_cast<float2*>(P.o32 + i) = make_float2(x0, x1);
      }
    }
  }
}

#undef PT

// false: not taken (odd head sets, shared memory short): the next path runs
inline bool run(const CoreP& P, int rs, bool exact_p, cudaStream_t s) {
  if (P.nhs % 2) return false;
  const int smem = int(sizeof(Smem));
  static int ok = -1;
  if (ok < 0) {
    ok = smem <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(k_core_pf<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_core_pf<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_core_pf<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_core_pf<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
  }
  if (!ok) return false;
  const bool pv = patch::on(patch::attn_pv16);  // P420
  if (exact_p) (pv ? k_core_pf<true, true> : k_core_pf<true, false>)<<<rs / 2, kT, smem, s>>>(P);
  else (pv ? k_core_pf<false, true> : k_core_pf<false, false>)<<<rs / 2, kT, smem, s>>>(P);
  return true;
}

}  // namespace p280
