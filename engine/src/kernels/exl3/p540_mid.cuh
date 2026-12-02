// p540_mid.cuh — P1309 exl3_mid (included by exl3.cu after p470_w2.cuh): decode / verify calls of 17 … 128 rows
// (kNoclRows < M ≤ kMaxRows) with a workspace, in a decode step (exl3_dec_step) or at M ≤ 64. The base runs the fused
// cluster kernel there: one CTA per (column block, k group, 16-row tile), so every 16 rows stream the whole matrix
// again from DRAM. exl3.cu's mid_variant picks per shape class and M one of three kernels that all run the decode
// chain: P1304's 64-row kernel, the tiled 128-row kernel, or this one (narrow outputs, where those have few CTAs):
//   1. rot_kernel: xh of the M rows (rows past M up to the 16-row tile: zeros), stored in ws as the fused kernel's
//      shared A fragments, [k tile][row tile][32 lanes] uint4 (rot128, the same fp16 values);
//   2. kernel: grid (NB · RB · S), 8 warps; row blocks of ≤ 4 row tiles (≤ 64 rows), more of them for grids of few
//      CTAs (the blocks of a column block run side by side: their weight reads after the first hit L2); warp w streams
//      tile column nb · 8 + w over the group's k tiles (the base's tile_vload / tile_words / lane_frag, PF tiles ahead
//      in registers) while the A fragments come through a cp.async ring in shared memory (CK k tiles a stage); per row
//      tile one fp32 MMA chain from +0 over the k tiles ascending (the same mma.m16n8k16 with the same A and B
//      registers as the base); each group's fp32 partial rows to ws;
//   3. P1301's finish_kernel (P1303 form, a programmatic dependent): v = G0, v += G1, … in order, the output transform.
// Same chain, same order: same bits as every decode path (exl3.h). (A thread-block cluster sum through distributed
// shared memory instead of 3 measured 1.3–2× slower for the narrow shapes; the GEMM as a programmatic dependent of the
// rotation, its CTAs taken early, measured slower too.) PDL (P1300 on): rot_kernel is a programmatic dependent (its
// launch under the previous kernel's tail).
#pragma once

namespace hy4 {
namespace {
namespace mid {

using tiled::cp16;
using tiled::cp_commit;
using tiled::cp_wait;

constexpr int kMaxRows = 128, NTH = 256, NW = 8, CK = 2, ST = 4, MTX = 4;  // MTX: row tiles a CTA (≤ 64 rows)

struct MArgs {
  const uint32_t* t;  // trellis words
  const uint4* xf;    // A fragments [in/16][mt][32]
  const half* svh;
  void* y;
  float* z;           // the groups' partials [S][M][out]
  int M, mt, mtc, RB, out, S, T;  // mt = row tiles (⌈M/16⌉), mtc = row tiles a row block, RB row blocks, T = k tiles a group
  long long ks, bs;
};

constexpr int kSmem = ST * CK * MTX * 32 * 16;  // the A ring

// CTA x = ((nb · RB) + rb) · S + s: column block nb, row block rb (row tiles rb · mtc …), k group s; the row blocks of
// a column block run side by side (their weight reads after the first hit L2). Each CTA stores its group's fp32
// partial rows to a.z [S][M][out]; P1301's finish_kernel sums them v = G0, v += G1, … and finishes.
template <int K, int PF>
__device__ __forceinline__ void cta(const MArgs& a, int bx) {
  static_assert(PF % CK == 0, "chunks align with the prefetch window");
  constexpr int VW = Vec<K>::VW, LW = lane_words<K>(), TW = 8 * K;
  extern __shared__ uint4 sm[];
  const int S = a.S, T = a.T, s = bx % S, rb = bx / S % a.RB, nb = bx / S / a.RB;
  const int t0 = rb * a.mtc, mt = min(a.mtc, a.mt - t0);  // this CTA's row tiles
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t kstride = size_t(a.ks);

  // the weight stream first (it does not depend on x)
  const uint32_t* tp = a.t + size_t(s * T) * kstride + size_t(nb) * a.bs + size_t(warp) * TW;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) tile_vload<K>(tp + d * kstride, lane, buf[d]);

  const int per = mt * 32, nch = (T + CK - 1) / CK;  // uint4 a k tile here, stages of the group
  const uint4* xa = a.xf + (size_t(s) * T * a.mt + t0) * 32;
  auto load = [&](int c) {
    const int n = min(CK, T - c * CK) * per;
    uint4* d = sm + (c % ST) * CK * per;
    for (int i = threadIdx.x; i < n; i += NTH) {
      const int kk = i / per, j = i % per;
      cp16(d + i, xa + (size_t(c * CK + kk) * a.mt) * 32 + j);
    }
  };
#pragma unroll
  for (int c = 0; c < ST - 1; ++c) {
    if (c < nch) load(c);
    cp_commit();
  }

  float acc[MTX][2][4];
#pragma unroll
  for (int r = 0; r < MTX; ++r)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[r][0][e] = 0.f, acc[r][1][e] = 0.f;

#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        if (d % CK == 0) {  // a new stage: its fragments landed, the oldest stage's slot is free again
          const int c = i / CK;
          cp_wait<ST - 2>();
          __syncthreads();
          if (c + ST - 1 < nch) load(c + ST - 1);
          cp_commit();
        }
        uint32_t w[LW];
        tile_words<K>(buf[d], lane, w);
        if (i + PF < T) tile_vload<K>(tp + (i + PF) * kstride, lane, buf[d]);
        uint32_t b0[2], b1[2];
        lane_frag<K>(w, lane, b0, b1);
        const uint4* A = sm + ((i / CK) % ST) * CK * per + (d % CK) * per + lane;
#pragma unroll
        for (int r = 0; r < MTX; ++r)
          if (r < mt) {
            const uint4 av = A[r * 32];
            const uint32_t af[4] = {av.x, av.y, av.z, av.w};
            mma(acc[r][0], af, b0);
            mma(acc[r][1], af, b1);
          }
      }
    }
  }
  pdl_launch();  // the finish kernel (a programmatic dependent) may launch; it reads z after this grid completes
#pragma unroll
  for (int r = 0; r < MTX; ++r)  // this group's partial rows, straight from the fragments
    if (r < mt) {
      const int m = (t0 + r) * 16 + g;
      float* Zp = a.z + (size_t(s) * a.M + m) * a.out + nb * 128 + warp * 16 + 2 * t4;
      if (m < a.M) {
        *reinterpret_cast<float2*>(Zp) = make_float2(acc[r][0][0], acc[r][0][1]);
        *reinterpret_cast<float2*>(Zp + 8) = make_float2(acc[r][1][0], acc[r][1][1]);
      }
      if (m + 8 < a.M) {
        *reinterpret_cast<float2*>(Zp + 8 * a.out) = make_float2(acc[r][0][2], acc[r][0][3]);
        *reinterpret_cast<float2*>(Zp + 8 * a.out + 8) = make_float2(acc[r][1][2], acc[r][1][3]);
      }
    }
}

constexpr int MB = 3, PF = 8;
template <int K>
__global__ void __launch_bounds__(NTH, MB) k1(MArgs a) {
  cta<K, PF>(a, int(blockIdx.x));
}
// P1311 pairs: matrix 0's CTAs, then matrix 1's
template <int K>
__global__ void __launch_bounds__(NTH, MB) k2(MArgs a0, MArgs a1, int n0) {
  if (int(blockIdx.x) < n0) cta<K, PF>(a0, int(blockIdx.x));
  else cta<K, PF>(a1, int(blockIdx.x) - n0);
}

struct RArgs {  // one matrix's rotation
  const void* x;
  const half* suh;
  uint32_t* xf;
  int ldx, in, M, mt;
};
// xf (A fragments) of rows [0, 16 mt) over all k: warp item u = (row, 128-block); items of matrix 0, then matrix 1's
template <class XT, bool PDL>
__global__ void __launch_bounds__(NTH) rot_kernel(RArgs r0, RArgs r1, int n0) {
  if constexpr (PDL) pdl_wait();
  const int lane = threadIdx.x & 31, n1 = r1.mt * 16 * (r1.in / 128);
  for (int u = int(blockIdx.x) * NW + (threadIdx.x >> 5); u < n0 + n1; u += int(gridDim.x) * NW) {
    const RArgs& q = u < n0 ? r0 : r1;
    const int v = u < n0 ? u : u - n0, nbk = q.in / 128, r = v / nbk, blk = v % nbk;
    uint32_t h[2] = {0u, 0u};
    if (r < q.M) rot128(static_cast<const XT*>(q.x) + size_t(r) * q.ldx, q.suh, blk * 128, lane, h);
    const int k = blk * 128 + 4 * lane, kt = k >> 4, kk = k & 15, rr = r & 15;
    const int ln = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    uint32_t* f = q.xf + (size_t(kt) * q.mt + (r >> 4)) * 128;
    f[ln * 4 + reg] = h[0];        // k, k+1
    f[(ln + 1) * 4 + reg] = h[1];  // k+2, k+3
  }
}

bool fits(const Exl3Mat& w, int M) { return M > kNoclRows && M <= kMaxRows; }
size_t xf_bytes(const Exl3Mat& w, int M) { return size_t(cdiv(M, 16)) * 16 * w.in * sizeof(half); }
size_t ws_bytes(const Exl3Mat& w, int M, bool partials) {  // xf (the other variants: xh), then the partials
  M = std::min(M, kMaxRows);
  if (M <= kNoclRows) return 0;
  return xf_bytes(w, M) + (partials ? size_t(exl3_split(w.in, w.out)) * M * w.out * sizeof(float) : 0);
}

// Row tiles a row block (rows only — never the k split): ≤ MTX, fewer while the grid has < kCtas CTAs
constexpr int kCtas = 144;
int block_tiles(int ncta, int mt) {
  int c = std::min(mt, MTX);
  while (c > 1 && ncta * cdiv(mt, c) < kCtas) --c;
  return c;
}

// The call's rotation args and GEMM args (xf at xfp, partials at z); ncta_other: a pair's other matrix's CTAs
template <class XT>
void prep(const Exl3Mat& w, const XT* x, int M, int ldx, uint32_t* xfp, float* z, RArgs& r, MArgs& a,
          int ncta_other = 0) {
  const int S = exl3_split(w.in, w.out), T = w.in / 16 / S, mt = cdiv(M, 16), NB = w.out / 128;
  r = RArgs{x, w.suh, xfp, ldx, w.in, M, mt};
  const int mtc = block_tiles(NB * S + ncta_other, mt);
  a = MArgs{reinterpret_cast<const uint32_t*>(w.trellis), reinterpret_cast<const uint4*>(xfp), w.svh, nullptr, z, M,
            mt, mtc, cdiv(mt, mtc), w.out, S, T, 0, 0};
  strides(w, a.ks, a.bs);
}
int ctas(const MArgs& a) { return a.out / 128 * a.RB * a.S; }
int items(const RArgs& r) { return r.mt * 16 * (r.in / 128); }

// rot_kernel (one or two matrices: n1 items of r1), then the GEMM grid as an ordinary launch (as a programmatic
// dependent of the rotation, its CTAs taken early measured slower)
template <int K, class XT>
void launch(const RArgs& r0, const MArgs& a0, const RArgs* r1, const MArgs* a1, cudaStream_t st) {
  const bool pdl = patch::on(patch::exl3_pdl);
  const int n0 = items(r0), n = n0 + (r1 ? items(*r1) : 0);
  cudaLaunchConfig_t r = {};
  r.gridDim = dim3(std::min(cdiv(n, NW), 4 * pf::sms()));
  r.blockDim = dim3(NTH);
  r.stream = st;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  r.attrs = &at;
  r.numAttrs = pdl ? 1 : 0;
  RArgs e = r0;
  e.mt = 0;  // no items
  if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&r, rot_kernel<XT, true>, r0, r1 ? *r1 : e, n0));
  else CUDA_CHECK(cudaLaunchKernelEx(&r, rot_kernel<XT, false>, r0, r1 ? *r1 : e, n0));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas(a0) + (a1 ? ctas(*a1) : 0));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = st;
  if (a1) CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2<K>, a0, *a1, ctas(a0)));
  else CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1<K>, a0));
}

template <int K, class XT, int OUT>
void run(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  RArgs r;
  MArgs a;
  prep(w, x, M, ldx, static_cast<uint32_t*>(ws), reinterpret_cast<float*>(static_cast<char*>(ws) + xf_bytes(w, M)), r,
       a);
  launch<K, XT>(r, a, nullptr, nullptr, st);
  const int S = a.S;
  float* zp = a.z;
  cudaLaunchConfig_t f = {};  // P1301's finish (P1303 form), a programmatic dependent
  f.gridDim = dim3(w.out / 128, cdiv(M, 4));
  f.blockDim = dim3(128);
  f.stream = st;
  cudaLaunchAttribute fa[1];
  fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  fa[0].val.programmaticStreamSerializationAllowed = 1;
  f.attrs = fa;
  f.numAttrs = 1;
  if (S == 2) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 2>, zp, w.svh, y, M, w.out, S));
  else if (S == 3) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 3>, zp, w.svh, y, M, w.out, S));
  else if (S == 4) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 4>, zp, w.svh, y, M, w.out, S));
  else if (S == 6) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 6>, zp, w.svh, y, M, w.out, S));
  else if (S == 8) CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT, 8>, zp, w.svh, y, M, w.out, S));
  else CUDA_CHECK(cudaLaunchKernelEx(&f, finish_kernel<OUT>, zp, w.svh, y, M, w.out, S));
}

}  // namespace mid
}  // namespace
}  // namespace hy4
