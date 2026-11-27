// p561_core_mrow.cuh — P561 attn_mrow: the decode / verify attn_core of a step's rows (any B sequences, M ≤ 128) as
// row pieces that fill the GPU, selected by patch::on(attn_mrow). Included by attn.cu inside its anonymous namespace
// after p280_core_pf.cuh (CoreP, the constants, helpers, fold formulas, P280's barriers).
//
// Bitwise contract — every output element is the base's (attn.cu k_core): the same compacted key list and chunk starts,
// the same 32-key tiles, scores, online softmax per (head, tile) and P·V chain per (head, dim) as P280 (whose per-tile
// code this is), the same chunk partials (m, l, o) — and their left fold in chunk order from the empty state (empty
// chunks skipped), then the same final / partial. Only the schedule differs: a row (32 heads, P280's CTA) is cut into
// G pieces of consecutive chunks (cut by the row's key count; G by M only, ≤ the chunk count): piece 0 folds its
// chunks as it goes (the fold's prefix), pieces 1 … G − 1 store each chunk's partial; a second kernel (a programmatic
// dependent, one CTA per (row, head)) continues the left fold from piece 0's state over the stored partials in chunk
// order. A row's bits do not depend on G, on the cut, on M or on the other rows. G = 1: P280's CTA with its output.
// Every round of the list compaction requested at once (P280: one round after the other).
//   ws (attn_core_ws_bytes, at its kMrowOff): per (row, 32-head pair) nch + 1 slots of kMrowSlot floats — slot 0
//   piece 0's state [2 groups][16 heads o | m | l] + its end chunk (int), slot 1 + c chunk c's partial (m = −inf: empty).
#pragma once

namespace p561 {

using p280::bar_arrive;
using p280::bar_sync;
using p280::mb_init;
using p280::mb_wait;

constexpr int kSlot = 2 * kAttnSlab + 4;  // floats a slot (two 16-head groups + the header)
constexpr int kMaxRows = 23;              // rows that may be cut (the workspace holds them): M · 2 < kDecCtas

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }

// grid: (row, 32-head pair, piece) row-major, 256 threads = two groups of 4 warps (heads 0–15 | 16–31), P280's turns
template <bool XP, bool PDL>
__global__ void __launch_bounds__(kT, 1) k_mrow(CoreP P, int G, float* ws) {
  extern __shared__ __align__(16) uint8_t smraw[];
  p280::Smem& S = *reinterpret_cast<p280::Smem*>(smraw);
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  if constexpr (PDL) pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int npr = P.nhs / 2, pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % npr, r = rp / npr, nch = P.nch;
  const AttnRow rw = P.rows[r];
  const int wlen = P.list ? P.ld : kWindow;
  const int hb = 32 * pr + 16 * grp;  // the group's first head (relative to h0)
  float* const wrow = ws + (size_t)rp * (nch + 1) * kSlot;

  const int nt = wg >> 1, kh = wg & 1;
  uint32_t qb[18][2];
  {
    const bf16* qr = P.q + ((size_t)r * P.H + P.h0 + hb + 8 * nt + g) * kKvRow + 288 * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 18; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  {  // compaction (the base's, chunks 0 … nch − 1); every round's list entries requested at once
    const int e1 = wlen;
    int base = 0;
    constexpr int kR = (kAttnMaxList + kT - 1) / kT;
    int codes[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) codes[k] = k * kT + tid < e1 ? entry_code(P, rw, r, k * kT + tid) : -1;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * kT;
      if (bb >= e1) break;
      const int i = bb + tid;
      const int code = codes[k];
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
  // the piece: chunks [cb, ce) — piece j starts at the first chunk whose keys start at ≥ ⌈j · total / G⌉; the last
  // piece ends at nch (so every chunk, empty ones too, is in exactly one piece)
  const int total = S.cs[nch];
  auto start = [&](int j) {
    if (j == 0) return 0;
    if (j >= G) return nch;
    const int k = (j * total + G - 1) / G;
    int c = 0;
    while (c < nch && S.cs[c] < k) c++;
    return c;
  };
  const int cb = start(pc), ce = start(pc + 1);
  if (pc > 0 && tid < 32)  // the piece's empty chunks: m = −inf (the fold skips them)
    for (int c = cb; c < ce; c++)
      if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (tid >> 4) * kAttnSlab + kNH * kKvLora + (tid & 15)] = -INFINITY;

  int cc = cb;
  while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < ce ? S.cs[cc] : 0;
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
  if (cc < ce && grp == 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);

  float o[16][4], ac[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;
  if (cc < ce && grp == 1) bar_arrive(1, 256);  // G0 starts

  for (int ti = 0; cc < ce; ti++) {
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < ce && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < ce ? S.cs[ncc] : 0;
    }
    if (grp == 1 && ncc < ce) {
      if (ti > 0) bar_sync(bg, 128);
      issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    }
    bar_sync(bt, 256);  // my turn
    mb_wait(&S.full[buf], (ti >> 1) & 1);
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
      } else {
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
    bar_arrive(bo, 256);
    bar_sync(bg, 128);
    {  // softmax of head sh over the tile (P280's: the base's operations and butterfly order)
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
      float sum = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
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
        if (pc == 0) {
          const Fold fd = fold_ml(am, al, m, l);
          if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        } else if (sl == 0) {  // the chunk's partial m, l
          float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kAttnSlab;
          w[kNH * kKvLora + sh] = m, w[kNH * kKvLora + kNH + sh] = l;
        }
        m = -INFINITY, l = 0.f;
      }
    }
    bar_sync(bt, 256);  // my turn again (and the group's P complete)
    {  // o = o·f + P·V: warp → dims 128·wg …, the group's 16 heads
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] *= f0, o[j][1] *= f0, o[j][2] *= f1, o[j][3] *= f1;
      uint32_t pa[2][4], pq[2][4];
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++) {
        ldsm_x4(pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], &S.p[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
        if (XP) ldsm_x4(pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], &S.pl[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
      }
#pragma unroll
      for (int jh = 0; jh < 2; jh++)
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
    if (!(grp == 1 && ncc >= ce)) bar_arrive(bo, 256);
    if (lastt) {
      if (pc == 0) {  // fold_o per head (mode 1 for the first chunk, else 0)
        const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]}, f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
        for (int j = 0; j < 16; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        }
      } else {  // the chunk's partial o
        float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kAttnSlab;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int d = 128 * wg + 8 * j + 2 * t;
          *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(o[j][0], o[j][1]);
          *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(o[j][2], o[j][3]);
        }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    }
    cc = ncc, off = noff;
  }
  if (pc > 0) return;
  if (G == 1) {  // the whole row: P280's output (the folded partial, or the final with the sink)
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
    return;
  }
  // piece 0: its state (the fold's prefix over chunks 0 … ce − 1) and ce
  float* w = wrow + grp * kAttnSlab;
  if (sl == 0) w[kNH * kKvLora + sh] = am, w[kNH * kKvLora + kNH + sh] = al;
  if (tid == 0) reinterpret_cast<int*>(wrow)[2 * kAttnSlab] = ce;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(ac[j][0], ac[j][1]);
    *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(ac[j][2], ac[j][3]);
  }
}

// the fold's rest of one (row, head): grid (row · npr) · 32 heads, 128 threads × 4 dims — from piece 0's state, fold_ml
// over the stored chunks in order, fold_o of each dim in the same order, then final_ml / final_o (or the partial)
__global__ void __launch_bounds__(128) k_mrow_fold(CoreP P, float* ws) {
  pdl_wait();
  const int tid = threadIdx.x, h32 = blockIdx.x % 32, rp = blockIdx.x / 32, grp = h32 >> 4, h = h32 & 15;
  const int npr = P.nhs / 2, pr = rp % npr, r = rp / npr, nch = P.nch;
  const float* wrow = ws + (size_t)rp * (nch + 1) * kSlot;
  const int ce = __ldcg(reinterpret_cast<const int*>(wrow) + 2 * kAttnSlab);
  const float* w0 = wrow + grp * kAttnSlab;
  float fm_ = __ldcg(w0 + kNH * kKvLora + h), fl_ = __ldcg(w0 + kNH * kKvLora + kNH + h);
  float4 v = __ldcg(reinterpret_cast<const float4*>(w0 + h * kKvLora + 4 * tid));
  float mm[kMaxCh], ll[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch) {
      const float* wc = wrow + (size_t)(1 + c) * kSlot + grp * kAttnSlab;
      mm[c] = __ldcg(wc + kNH * kKvLora + h);
      ll[c] = __ldcg(wc + kNH * kKvLora + kNH + h);
    }
  Fold fd[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch) fd[c] = fold_ml(fm_, fl_, mm[c], ll[c]);
  float4 x[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch && fd[c].mode != 2)
      x[c] = __ldcg(reinterpret_cast<const float4*>(wrow + (size_t)(1 + c) * kSlot + grp * kAttnSlab + h * kKvLora + 4 * tid));
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch && fd[c].mode != 2) {
      v.x = fold_o(v.x, x[c].x, fd[c]), v.y = fold_o(v.y, x[c].y, fd[c]);
      v.z = fold_o(v.z, x[c].z, fd[c]), v.w = fold_o(v.w, x[c].w, fd[c]);
    }
  const int d = 4 * tid, hs = 2 * pr + grp;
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

// pieces a row: one wave of 48 CTAs (one CTA an SM), G = ⌊48 / rows⌋ ≤ the chunks — only for kMinRows ≤ M ≤
// kMaxRows, where P290's chunk CTAs ran (below: P290 is as fast; from M = 24 P280 runs, and cutting its rows costs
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
  const int smem = int(sizeof(p280::Smem));
  static int ok = -1;
  if (ok < 0) {
    ok = smem <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(k_mrow<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_mrow<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_mrow<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k_mrow<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
  }
  if (!ok) return false;
  const dim3 grid(P.M * npr * G);
  if (p380::on(P.M))  // P380
    p380::launch(exact_p ? k_mrow<true, true> : k_mrow<false, true>, grid, dim3(kT), smem, s, P, G, ws);
  else if (exact_p) k_mrow<true, false><<<grid, kT, smem, s>>>(P, G, ws);
  else k_mrow<false, false><<<grid, kT, smem, s>>>(P, G, ws);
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
  CUDA_CHECK(cudaLaunchKernelEx(&f, k_mrow_fold, P, ws));
  return true;
}

}  // namespace p561
