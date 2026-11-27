// p520_core_pf.cuh — P520 attn_pf3: the prefill attn_core (M ≥ 65; prefill rule 11-28: its own key tiling, not
// decode's), selected by patch::on(attn_pf3). Included by attn.cu inside its anonymous namespace (CoreP, the constants,
// helpers, fold / final formulas, and p280's barrier helpers).
//
// Arithmetic of a row (one fixed chain, whatever M and the other rows are): the row's keys in order — SWA the window
// max(0, pos − 511) … pos, DSA the list entries this rank owns (−1 and the other rank's skipped) — cut into tiles of 16;
// one online softmax over the tiles from m = −inf, l = 0, o = 0 (no 128-entry chunks, no fold), P rounded against the
// tile's own max (so every tile's max key enters the P·V MMA as exactly 1, as the base's chunk maxima do):
//   s = (Σ_q (Q·K)[dims 144q … 144q + 143]) · 1/16        four m16n8k16 chains of 9 k16 steps from +0, summed
//                                                          ((q0 + q1) + (q2 + q3)), fp32
//   mt = max_tile s;  mn = max(m, mt);  ref = mt, or mn when m − mt > 64
//   p = e^(s − ref);  lt = Σ p (lane sums ((p0 + p1) + (p2 + p3)) of 4 consecutive keys, then xor 1, xor 2)
//   l = l·e^(m − mn) + lt·e^(ref − mn);  m = mn
//   o = o·e^(ref' − ref) + bf16(p)·V   (ref' the previous tile's; o is kept against ref, ref' − ref ≤ 64: no overflow)
//                                       one k16 step (exact_p: + (p − bf16(p))·V)
//   end of the row: o = o·e^(ref − m)
// partial (m, l, o) as the base; final o·c with c = e^(ref − m)·(e^(m − M) / (l·e^(m − M) + e^(sink − M))) a head (one
// division a head instead of the base's (o·a) / den an element). vs fp64 (test_attn_pf) the error is at or below the base's.
// Scheduling (no effect on the bits): one CTA per (row, 32 heads) = two 16-head groups of 4 warps taking turns on the
// tensor cores (P280's G0 QK, G1 QK, G0 P·V, G1 P·V), and a producer warp: the key rows by TMA bulk copies (1152 B
// each, L2 evict_last) into 4 tile buffers (full / empty mbarriers, ~48 rows in flight); DSA lists compacted at the
// start by all threads (loads in flight together). QK warp = (dims quarter, 16 keys) × the group's 16 heads (each K
// fragment serves two MMAs); P·V warp = 128 dims × the group's 16 heads; K / V fragments loaded two steps ahead; o is
// the only accumulator state (64 registers); the softmax 4 lanes a head (2 + 2 shuffles).
#pragma once

namespace p520 {

constexpr int NH = 32, KT = 16, NB = 4;
constexpr int kThr = 288;  // 8 consumer warps + 1 producer warp

__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(sm(p)));
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sm(b)) : "memory");
}
// key rows kept in L2 (evict_last): the step's other rows read them too; Q / lists / outputs stream past (.cs)
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_row(void* dst, const void* src, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(sm(dst)), "l"(src), "n"(kKvRow * 2), "r"(sm(bar)), "l"(pol)
               : "memory");
}

struct Smem {
  bf16 k[NB][KT][kRS];         // key rows of the tile in buffer b
  float s[2][4][16][KT + 4];   // [group][dims quarter][head][key] (rows 16-B aligned)
  bf16 p[2][16][KT + 8];
  bf16 pl[2][16][KT + 8];      // exact_p: p − bf16(p)
  float f[2][16];              // the tile's e^(ref' − ref) per head
  float fin[2][16];            // final: the scale c per head
  int key[kAttnMaxList];       // DSA: the row's compacted codes
  int wcnt[9], nkey;
  int n[NB];                   // keys of the tile in buffer b (0: the row's end)
  uint64_t full[NB], empty[NB];
};

// grid: (row, 32-head pair) row-major, P.nhs even; 288 threads
template <bool XP>
__global__ void __launch_bounds__(kThr, 1) k_pf3(CoreP P) {
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int npr = P.nhs / 2, pr = blockIdx.x % npr, r = blockIdx.x / npr;
  const AttnRow rw = P.rows[r];
  const bool swa = !P.list;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) p280::mb_init(&S.full[b], 1), p280::mb_init(&S.empty[b], 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  // ---- consumers: Q fragments first (in flight during the list compaction)
  const int grp = (warp >> 2) & 1, wg = warp & 3, kq = wg;  // QK: dims 144·kq …, the tile's 16 keys
  const int hb = NH * pr + 16 * grp;                        // the group's first head (relative to h0)
  uint32_t qb[2][9][2];
  if (warp < 8) {
    const bf16* q0 = P.q + ((size_t)r * P.H + P.h0 + hb + g) * kKvRow + 144 * kq + 2 * t;
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int kk = 0; kk < 9; kk++)
        qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 8 * nt * kKvRow + 16 * kk)),
        qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 8 * nt * kKvRow + 16 * kk + 8));
  }

  if (!swa) {  // compaction of the list (all threads; each thread ≤ 8 consecutive entries, in list order)
    const int* lr = P.list + (size_t)r * P.ld;
    const int ept = (P.ld + kThr - 1) / kThr, e0 = tid * ept;
    int c[8], cnt = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int i = e0 + k;
      c[k] = -1;
      if (k < ept && i < P.ld) {
        const int tp = __ldcs(lr + i);
        c[k] = tp < 0 ? -1 : dsa_local(P.c, tp);
      }
      cnt += c[k] >= 0;
    }
    int inc = cnt;  // warp inclusive scan
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, x);
      if (lane >= x) inc += v;
    }
    if (lane == 31) S.wcnt[warp] = inc;
    __syncthreads();
    int pre = inc - cnt;
    for (int w = 0; w < warp; w++) pre += S.wcnt[w];
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (c[k] >= 0) S.key[pre++] = c[k];
    if (tid == kThr - 1) S.nkey = pre;
  }
  __syncthreads();

  if (warp == 8) {  // ---- producer: tile ti → buffer ti % NB, after the consumers released tile ti − NB
    const int st = swa ? max(0, rw.pos - (kWindow - 1)) : 0, nk = swa ? rw.pos - st + 1 : S.nkey;
    const uint64_t pol = pol_last();
    for (int ti = 0;; ti++) {
      const int b = ti % NB, e = ti * KT;
      const int n = max(0, min(KT, nk - e));
      const int code = lane < n ? (swa ? st + e + lane : S.key[e + lane]) : -1;
      if (ti >= NB) p280::mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
      if (n > 0 && n < KT) {  // the row's last tile: rows n … 15 zero (read by the MMAs, P = 0 there)
        for (int i = lane; i < (KT - n) * 72; i += 32) {
          const int kk = n + i / 72, part = i % 72;
          *reinterpret_cast<uint4*>(&S.k[b][kk][part * 8]) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      __syncwarp();
      if (lane == 0) {
        S.n[b] = n;
        p280::mb_expect(&S.full[b], uint32_t(n) * (kKvRow * 2));
      }
      __syncwarp();
      if (lane < n) bulk_row(&S.k[b][lane][0], key_ptr(P, rw, code), &S.full[b], pol);
      if (n == 0) return;
    }
  }

  // ---- consumers
  float o[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const int sh = 4 * wg + ((lane >> 2) & 3), kg = lane & 3;  // softmax (lanes 0…15): head sh, keys 4·kg …
  float m = -INFINITY, l = 0.f, rp = -INFINITY;  // softmax state: max, sum (against m), o's reference
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;  // my turn, the other group's turn, my group
  if (grp == 1) p280::bar_arrive(1, 256);             // G0 starts

  for (int ti = 0;; ti++) {
    const int b = ti % NB;
    p280::bar_sync(bt, 256);  // my turn (QK)
    p280::mb_wait(&S.full[b], (ti / NB) & 1);
    const int n = S.n[b];
    if (n == 0) {
      if (grp == 0) p280::bar_arrive(bo, 256);  // G1's turn to see the end
      break;
    }
    {  // Sᵀ partial (dims 144·kq …) of the tile's keys × the group's heads; K fragments two k16 steps ahead
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      const bf16* kr = &S.k[b][lane & 15][144 * kq + (lane >> 4) * 8];
      uint32_t a[3][4];
      ldsm_x4(a[0][0], a[0][1], a[0][2], a[0][3], kr);
      ldsm_x4(a[1][0], a[1][1], a[1][2], a[1][3], kr + 16);
#pragma unroll
      for (int kk = 0; kk < 9; kk++) {
        if (kk + 2 < 9) {
          uint32_t* an = a[(kk + 2) % 3];
          ldsm_x4(an[0], an[1], an[2], an[3], kr + 16 * (kk + 2));
        }
        const uint32_t* ac = a[kk % 3];
        mma_bf16(acc[0], ac[0], ac[1], ac[2], ac[3], qb[0][kk][0], qb[0][kk][1]);
        mma_bf16(acc[1], ac[0], ac[1], ac[2], ac[3], qb[1][kk][0], qb[1][kk][1]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const int hh = 8 * nt + 2 * t;
        S.s[grp][kq][hh][g] = acc[nt][0], S.s[grp][kq][hh + 1][g] = acc[nt][1];
        S.s[grp][kq][hh][g + 8] = acc[nt][2], S.s[grp][kq][hh + 1][g + 8] = acc[nt][3];
      }
    }
    p280::bar_arrive(bo, 256);  // the other group's turn
    p280::bar_sync(bg, 128);    // the group's scores complete
    if (lane < 16) {            // online softmax: head sh of the group, keys 4·kg … 4·kg + 3 (4 lanes a head)
      float sc[4], p[4];
      {
        const float4 a0 = *reinterpret_cast<const float4*>(&S.s[grp][0][sh][4 * kg]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.s[grp][1][sh][4 * kg]);
        const float4 a2 = *reinterpret_cast<const float4*>(&S.s[grp][2][sh][4 * kg]);
        const float4 a3 = *reinterpret_cast<const float4*>(&S.s[grp][3][sh][4 * kg]);
        const float x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
        const float x2[4] = {a2.x, a2.y, a2.z, a2.w}, x3[4] = {a3.x, a3.y, a3.z, a3.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
          sc[i] = 4 * kg + i < n ? __fmul_rn(__fadd_rn(__fadd_rn(x0[i], x1[i]), __fadd_rn(x2[i], x3[i])), 0.0625f)
                                 : -INFINITY;
      }
      float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 2));
      const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = expf(__fsub_rn(sc[i], ref));
      const float up = expf(__fsub_rn(rp, ref)), dn = expf(__fsub_rn(ref, mn)), fac = expf(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 2));
      l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
      m = mn, rp = ref;
      *reinterpret_cast<uint2*>(&S.p[grp][sh][4 * kg]) = make_uint2(pack2(p[0], p[1]), pack2(p[2], p[3]));
      if (XP)
        *reinterpret_cast<uint2*>(&S.pl[grp][sh][4 * kg]) =
            make_uint2(pack2(__fsub_rn(p[0], rbf(p[0])), __fsub_rn(p[1], rbf(p[1]))),
                       pack2(__fsub_rn(p[2], rbf(p[2])), __fsub_rn(p[3], rbf(p[3]))));
      if (kg == 0) S.f[grp][sh] = up;
    }
    p280::bar_sync(bt, 256);  // my turn again (P·V; the group's P complete)
    {
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[4], pq[4];
      ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
      if (XP) ldsm_x4(pq[0], pq[1], pq[2], pq[3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
      const bf16* vr = &S.k[b][lane & 15][128 * wg + (lane >> 4) * 8];
      uint32_t v[3][4];
      ldsm_x4_t(v[0][0], v[0][1], v[0][2], v[0][3], vr);
      ldsm_x4_t(v[1][0], v[1][1], v[1][2], v[1][3], vr + 16);
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        if (jj + 2 < 8) {
          uint32_t* vn = v[(jj + 2) % 3];
          ldsm_x4_t(vn[0], vn[1], vn[2], vn[3], vr + 16 * (jj + 2));
        }
        const uint32_t* vc = v[jj % 3];
        mma_bf16(o[2 * jj], pa[0], pa[1], pa[2], pa[3], vc[0], vc[1]);
        mma_bf16(o[2 * jj + 1], pa[0], pa[1], pa[2], pa[3], vc[2], vc[3]);
        if (XP) {
          mma_bf16(o[2 * jj], pq[0], pq[1], pq[2], pq[3], vc[0], vc[1]);
          mma_bf16(o[2 * jj + 1], pq[0], pq[1], pq[2], pq[3], vc[2], vc[3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&S.empty[b]);  // this warp is done with buffer b
    p280::bar_arrive(bo, 256);              // the other group's turn
  }

  // ---- output: the group's partial (m, l, o·e^(ref − m)) or final with the sink
  if (lane < 16 && kg == 0) {
    const float e = m == -INFINITY ? 0.f : expf(__fsub_rn(rp, m));  // o against m
    if (P.part) {
      float* w = P.part + ((size_t)(2 * pr + grp) * P.M + r) * kAttnSlab;
      __stcs(w + kNH * kKvLora + sh, m), __stcs(w + kNH * kKvLora + kNH + sh, l);
      S.fin[grp][sh] = e;
    } else {  // c = e^(ref − m)·e^(m − M) / (l·e^(m − M) + e^(sink − M)), M = max(m, sink); no keys: 0
      float a, den;
      final_ml(m, l, P.sink[hb + sh], a, den);
      S.fin[grp][sh] = a < 0.f ? 0.f : __fmul_rn(e, __fdiv_rn(a, den));
    }
  }
  p280::bar_sync(bg, 128);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    const float c0 = S.fin[grp][g], c1 = S.fin[grp][g + 8];
    if (P.part) {
      float* w = P.part + ((size_t)(2 * pr + grp) * P.M + r) * kAttnSlab;
      __stcs(reinterpret_cast<float2*>(w + g * kKvLora + d), make_float2(__fmul_rn(o[j][0], c0), __fmul_rn(o[j][1], c0)));
      __stcs(reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d),
             make_float2(__fmul_rn(o[j][2], c1), __fmul_rn(o[j][3], c1)));
    } else {
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        const float c = hf ? c1 : c0;
        const float x0 = __fmul_rn(o[j][2 * hf], c), x1 = __fmul_rn(o[j][2 * hf + 1], c);
        const size_t i = ((size_t)r * (P.nhs * kNH) + hb + h) * kKvLora + d;
        if (P.o) __stcs(reinterpret_cast<unsigned int*>(P.o + i), pack2(x0, x1));
        if (P.o32) __stcs(reinterpret_cast<float2*>(P.o32 + i), make_float2(x0, x1));
      }
    }
  }
}

// false: not taken (odd head sets, shared memory short): the next path runs
inline bool run(const CoreP& P, int rs, bool exact_p, cudaStream_t s) {
  if (P.nhs % 2) return false;
  const int smem = int(sizeof(Smem));
  static int ok = -1;
  if (ok < 0) {
    ok = smem <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(k_pf3<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_pf3<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
  }
  if (!ok) return false;
  if (exact_p) k_pf3<true><<<rs / 2, kThr, smem, s>>>(P);
  else k_pf3<false><<<rs / 2, kThr, smem, s>>>(P);
  return true;
}

}  // namespace p520
