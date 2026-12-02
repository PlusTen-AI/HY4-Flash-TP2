// p470_w2.cuh — P1307 exl3_w2 (included by exl3.cu after the base kernels): the P1301 H8 path (M ≤ 8, S > 1, ws) with
// two adjacent tiles a warp load. The decode stream is bound by the count of warp loads, not bytes (tests/k57_probe.cu,
// gate_swa loads only: one 224-B / 256-B load a tile (K 7 / 8) 109 / 107 µs, two tiles a load 99 / 104). Each warp of a
// 4-warp CTA takes tiles 2w, 2w + 1 of the CTA's column block, loads both as one v4 request (2 · 32K B, 4K lanes),
// stages them in shared memory and decodes each with lane_load + lane_frag.
// Everything else is the base fused_kernel's NOCL CTA (exl3.cu): the same rotation into the same A fragments, per
// column one fp32 MMA chain over the group's k16 tiles ascending from +0 with the same operands, the same partial rows
// in ws, summed by the same finish kernels — only the warp ↔ column placement differs: same bits.
// Deep (with P1302's switch and shape rule): the whole group (≤ 24 tile pairs) requested before griddepcontrol.wait.
// pair: P1305's two-matrix grid (exl3_linear2 / _silu) with these CTAs, finished by P1305's fin2 — same bits.
#pragma once

namespace hy4 {
namespace {
namespace w2 {

constexpr int kWarps = 4, kThreads = 32 * kWarps, kPf = 4, kDeep = 24;

template <int K>
__device__ __forceinline__ void load2(const uint32_t* p, int lane, uint4& r) {
  constexpr int ACT = 4 * K;  // 16 B a lane: 2 · 8K words
  r = make_uint4(0u, 0u, 0u, 0u);
  if (ACT >= 32 || lane < ACT)
    asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p + 4 * lane));
}

// CTA bx (column block bx / S, group bx % S) of matrix a, rows blockIdx.y · 16 … (≤ 8 real: the H8 A fragments)
template <int K, class XT, bool PDL, int PF>
__device__ __forceinline__ void cta(const FArgs& a, int bx) {
  constexpr int TW = 8 * K, LW = lane_words<K>(), RT = 8;
  extern __shared__ uint4 sm[];  // [T][32 lanes] A fragments {a0, a2} (uint2), then [4 warps][2 TW] staged words
  const int S = a.S, T = a.T, s = bx % S, nb = bx / S, m0 = int(blockIdx.y) * kExl3Fused;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int R = min(kExl3Fused, a.M - m0), kbeg = s * T * 16, kend = kbeg + T * 16;
  const size_t kstride = size_t(a.ks);

  const uint32_t* tp = a.t + size_t(s * T) * kstride + size_t(nb) * a.bs + size_t(2 * warp) * TW;
  uint4 buf[PF];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) load2<K>(tp + d * kstride, lane, buf[d]);
  if constexpr (PDL) pdl_wait();

  {  // the base's H8 prologue (warps stride 4)
    uint32_t* A = reinterpret_cast<uint32_t*>(sm);
    const int b0 = kbeg / 128, nbk = (kend + 127) / 128 - b0;
    for (int u = warp; u < RT * nbk; u += kWarps) {
      const int r = u / nbk, k0 = (b0 + u % nbk) * 128, k = k0 + 4 * lane;
      uint32_t h[2] = {0u, 0u};
      if (r < R) rot128(static_cast<const XT*>(a.x) + size_t(m0 + r) * a.ldx, a.suh, k0, lane, h);
      if (k >= kbeg && k < kend) {
        const int kl = k - kbeg, kt = kl >> 4, kk = kl & 15;
        const int ln = (r & 7) * 4 + ((kk & 7) >> 1), reg = 2 * (kk >> 3);
        A[(kt * 32 + ln) * 2 + (reg >> 1)] = h[0];
        A[(kt * 32 + ln + 1) * 2 + (reg >> 1)] = h[1];
      }
    }
  }
  __syncthreads();

  uint32_t* stg = reinterpret_cast<uint32_t*>(sm) + T * 64 + warp * 2 * TW;
  float acc[4][4] = {};  // n8 blocks: tile 2w columns 0–7, 8–15, tile 2w + 1 columns 0–7, 8–15
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        if (4 * K >= 32 || lane < 4 * K) reinterpret_cast<uint4*>(stg)[lane] = buf[d];
        __syncwarp();
        if (i + PF < T) load2<K>(tp + (i + PF) * kstride, lane, buf[d]);
        uint32_t w0[LW], w1[LW], b[4][2];
        lane_load<K>(stg, lane, w0);
        lane_load<K>(stg + TW, lane, w1);
        __syncwarp();  // the staging row is free again
        lane_frag<K>(w0, lane, b[0], b[1]);
        lane_frag<K>(w1, lane, b[2], b[3]);
        const uint2 av = reinterpret_cast<const uint2*>(sm)[i * 32 + lane];
        const uint32_t af[4] = {av.x, 0u, av.y, 0u};
#pragma unroll
        for (int n = 0; n < 4; ++n) mma(acc[n], af, b[n]);
      }
    }
  }
  pdl_launch();
  float* Z = a.z + (size_t(s) * a.M + m0) * a.out + nb * 128 + warp * 32 + 2 * t4;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    if (g < R) *reinterpret_cast<float2*>(Z + size_t(g) * a.out + 8 * n) = make_float2(acc[n][0], acc[n][1]);
    if (g + 8 < R) *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out + 8 * n) = make_float2(acc[n][2], acc[n][3]);
  }
}

template <int K, class XT, bool PDL, int PF, int MB>
__global__ void __launch_bounds__(kThreads, MB) kernel(FArgs a) {
  cta<K, XT, PDL, PF>(a, int(blockIdx.x));
}
// P1305's grid: CTAs [0, n0) of matrix a0, the rest of a1 (both PDL dependents of the previous kernel)
template <int K>
__global__ void __launch_bounds__(kThreads, 8) pair_kernel(FArgs a0, FArgs a1, int n0) {
  if (int(blockIdx.x) < n0) cta<K, bf16, true, kPf>(a0, int(blockIdx.x));
  else cta<K, bf16, true, kPf>(a1, int(blockIdx.x) - n0);
}

constexpr int smem(int T, int K) { return T * 256 + kWarps * 2 * 32 * K; }

// Taken (shape only, all paths give the same bits) at M ≤ 8 within the default 48 KB of shared memory: K 5 / 7
// always (deep too); K 8 when not deep and ≥ 12 k tiles a group (the 4.0 step's K 8 shapes µs M 1 / 6: q_b 38.1 / 39.1
// → 36.2 / 36.9, lat_up 24.3 / 24.7 → 23.1 / 23.7, but kv_a / sh_gate deep 13.4 / 14.3 → 14.6 / 15.9, sh_down (6 tiles)
// 13.3 / 13.9 → 13.7 / 14.4); P1305's pairs (no deep there) by the same tile rule. K 6 not (dense ±1 µs, lm_head +2%).
template <int K>
bool fits(int T, int M, int out, bool deep) {
  if (M > 8 || smem(T, K) > 48 * 1024) return false;
  if constexpr (K == 5 || K == 7) return true;
  else if constexpr (K == 8) return !deep && T >= 12;
  else return out < 0;  // K 4 / 6: never
}

// cfg: the base launch (grid, stream, PDL attribute); deep: P1302's rule held
template <int K, class XT>
void launch(cudaLaunchConfig_t cfg, const FArgs& a, bool deep, bool pdl) {
  if constexpr (K == 5 || K == 7 || K == 8) {
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = smem(a.T, K);
    if (deep && pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, XT, true, kDeep, 1>, a));
    else if (deep) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, XT, false, kDeep, 1>, a));
    else if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, XT, true, kPf, 8>, a));
    else CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, XT, false, kPf, 8>, a));
  }
}

// P1305 + P1307: the pair grid with these CTAs (a0, a1 of the same K; partials as P1305's launch2)
template <int K>
void launch_pair(const FArgs& a0, const FArgs& a1, int M, cudaStream_t st) {
  if constexpr (K == 5 || K == 7 || K == 8) {
    const int n0 = a0.out / 128 * a0.S, n1 = a1.out / 128 * a1.S;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(n0 + n1, cdiv(M, kExl3Fused));
    c.blockDim = dim3(kThreads);
    c.dynamicSmemBytes = smem(std::max(a0.T, a1.T), K);
    c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&c, pair_kernel<K>, a0, a1, n0));
  }
}

// P1305 + P1307: one matrix as p400::launch1 (PDL, P1302's deep rule) with these CTAs
template <int K>
void launch1(const FArgs& a, int M, cudaStream_t st) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(a.out / 128 * a.S, cdiv(M, kExl3Fused));
  c.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at;
  c.numAttrs = 1;
  const bool deep = a.T <= kDeepPf && int(c.gridDim.x) <= kDeepCtas && patch::on(patch::exl3_deep);
  launch<K, bf16>(c, a, deep, true);
}
// whether P1307 takes matrix w at M rows on the P1301 partial path: alone (P1302's deep rule applies) or in a P1305 pair
inline bool take(const Exl3Mat& w, int M, bool pair = false) {
  if (!patch::on(patch::exl3_w2)) return false;
  const int S = exl3_split(w.in, w.out), T = w.in / 16 / S;
  const bool deep = !pair && M <= 8 && T <= kDeepPf && w.out / 128 * S <= kDeepCtas && patch::on(patch::exl3_deep);
  return w.K == 5 ? fits<5>(T, M, w.out, deep) : w.K == 7 ? fits<7>(T, M, w.out, deep)
                                                          : w.K == 8 && fits<8>(T, M, w.out, deep);
}

}  // namespace w2
}  // namespace
}  // namespace hy4
