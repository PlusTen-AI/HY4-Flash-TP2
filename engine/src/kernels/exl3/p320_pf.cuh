// p320_pf.cuh — P1304 exl3_pf (included by exl3.cu after exl3_tiled.cuh): the large-M path of exl3_linear, the same
// chain as tiled::kernel (so the same bits as every other path):
//   per output the S groups' chains over ascending k16 tiles from +0 (mma.m16n8k16 with the same operands: A by
//   ldmatrix of xh, B by lane_frag of the trellis), folded v = G0, v += G1, …, then the output transform.
// Differences in work placement only:
//   - CTA 64 rows × 128 columns, 4 warps of 64 × 32, 3-stage cp.async ring of 64-k chunks (48 KB), 2 CTAs an SM
//     (the base: 128 × 128, 8 warps, 1 CTA an SM — one CTA's barrier, prologue and epilogue now run under the other's
//     MMAs); CTAs ordered in groups of GM row blocks (concurrent CTAs share xh rows and trellis columns in L2);
//   - the group fold at a chunk's end when groups are whole chunks (Tg % 4 == 0), else after the k16 step (the base's
//     placement);
//   - the input rotation in row slabs (≤ 8, only as many as keep the GEMM's wave count): slab i + 1's rotation is a
//     programmatic dependent of slab i's GEMM (it runs on the SMs beside it: the rotation is DRAM-bound, the GEMM is
//     not), each GEMM a programmatic dependent of its rotation; rotation CTA (0, 0) waits for the previous GEMM before
//     it exits, so a GEMM's completion implies every earlier slab's (a dependent of the call sees all of y).
// Tiling after ExLlamaV3 quant/exl3_gemm_inner.cuh (MIT, Copyright (c) 2025 Turboderp) and TensorFold exl3_prompt.cuh
// (Apache-2.0).
#pragma once

namespace hy4 {
namespace {
namespace pf {

using tiled::TArgs;
using tiled::cp16;
using tiled::cp_commit;
using tiled::cp_wait;
using tiled::ldsm4;

constexpr int BM = 64, BK = 64, KT = BK / 16, ST = 3, NTH = 128, GM = 8, PS = 132, kMaxSlabs = 8;

template <int K>
struct Lay {
  static constexpr int A_ST = BM * BK * 2, B_ST = KT * 8 * 8 * K * 4, STAGE = A_ST + B_ST;
  static constexpr int SMEM = ST * STAGE > BM * PS * 4 ? ST * STAGE : BM * PS * 4;
};

// FOLD: S > 1; KF: groups end inside a chunk (fold checked after each k16 step); PDL: slab mode
template <int K, int OUT, bool FOLD, bool KF, bool PDL>
__global__ void __launch_bounds__(NTH, 2) kernel(TArgs a) {
  if constexpr (PDL) pdl_wait(), pdl_launch();  // this slab's xh is complete; the next slab's rotation may start
  using C = Lay<K>;
  constexpr int A_ST = C::A_ST, STAGE = C::STAGE, TW = 8 * K, LW = lane_words<K>(), CH = 8 * TW / 4;
  extern __shared__ __align__(128) unsigned char sm[];
  const int NB = a.out / 128, MB = (a.M + BM - 1) / BM, bid = blockIdx.x;
  const int grp = bid / (GM * NB), fm = grp * GM, gm = min(MB - fm, GM), ig = bid % (GM * NB);
  const int nb = ig / gm, m0 = (fm + ig % gm) * BM;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nkc = a.in / BK;
  const uint32_t* tb = a.t + size_t(nb) * a.bs;  // this column block's 8 tiles of a k tile are contiguous

  auto load = [&](int c, int slot) {
    unsigned char* st = sm + slot * STAGE;
    for (int idx = threadIdx.x; idx < BM * 8; idx += NTH) {
      const int r = idx >> 3, ch = idx & 7, row = min(m0 + r, a.M - 1);  // rows past M: computed, dropped
      cp16(st + r * 128 + ((ch ^ (r & 7)) << 4), a.xh + size_t(row) * a.in + c * BK + ch * 8);
    }
    unsigned char* sb = st + A_ST;
    for (int idx = threadIdx.x; idx < KT * CH; idx += NTH) {
      const int kk = idx / CH, p = idx % CH;
      cp16(sb + (kk * 8 * TW + p * 4) * 4, tb + size_t(c * KT + kk) * size_t(a.ks) + p * 4);
    }
  };

  float acc[4][4][4], tot[FOLD ? 4 : 1][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[i][n][e] = 0.f;
        if constexpr (FOLD) tot[i][n][e] = 0.f;
      }
  int left = a.Tg, gi = 0;  // k tiles left in the current group, its index
  auto fold = [&] {         // group boundary: v = G0, then v += G_gi
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          tot[FOLD ? i : 0][n][e] = gi ? __fadd_rn(tot[FOLD ? i : 0][n][e], acc[i][n][e]) : acc[i][n][e];
          acc[i][n][e] = 0.f;
        }
    left = a.Tg;
    ++gi;
  };

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < nkc) load(s, s);
    cp_commit();
  }
#pragma unroll 1
  for (int c = 0; c < nkc; ++c) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (c + ST - 1 < nkc) load(c + ST - 1, (c + ST - 1) % ST);
    cp_commit();
    const unsigned char* st = sm + (c % ST) * STAGE;
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
      uint32_t b[4][2];  // n8 block 2·jt + h of this warp's 32 columns
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        uint32_t w[LW];
        lane_load<K>(reinterpret_cast<const uint32_t*>(st + A_ST) + (kk * 8 + warp * 2 + jt) * TW, lane, w);
        lane_frag<K>(w, lane, b[2 * jt], b[2 * jt + 1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t af[4];
        const int r = i * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
        ldsm4(af, st + r * 128 + ((ch ^ (r & 7)) << 4));
#pragma unroll
        for (int n = 0; n < 4; ++n) mma(acc[i][n], af, b[n]);
      }
      if constexpr (FOLD && KF)
        if (--left == 0) fold();
    }
    if constexpr (FOLD && !KF) {
      left -= KT;
      if (left == 0) fold();
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const float* v = FOLD ? tot[FOLD ? i : 0][n] : acc[i][n];
      const int row = i * 16 + g, col = warp * 32 + n * 8 + 2 * t4;
      *reinterpret_cast<float2*>(P + row * PS + col) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(P + (row + 8) * PS + col) = make_float2(v[2], v[3]);
    }
  __syncthreads();
  const int col = nb * 128 + 4 * lane;
  for (int r = warp; r < BM && m0 + r < a.M; r += NTH / 32) {
    const float4 u = *reinterpret_cast<const float4*>(P + r * PS + 4 * lane);
    float v[4] = {u.x, u.y, u.z, u.w};
    finish_store<OUT>(v, lane, a.svh, col, a.y, size_t(m0 + r) * a.out + col);
  }
}

// xh of rows [0, gridDim.y) (exl3_rotate's values). In slab mode (launched as a programmatic dependent of the previous
// slab's GEMM; x is older than both) it lets its GEMM launch at once and CTA (0, 0) exits only after the previous GEMM.
template <class XT>
__global__ void __launch_bounds__(128) rot_kernel(const XT* x, int ldx, const half* suh, half* xh, int in) {
  pdl_launch();
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (blk * 128 < in) {
    uint32_t h[2];
    rot128(x + size_t(row) * ldx, suh, blk * 128, lane, h);
    *reinterpret_cast<uint2*>(xh + size_t(row) * in + blk * 128 + 4 * lane) = make_uint2(h[0], h[1]);
  }
  if (blockIdx.x == 0 && blockIdx.y == 0) pdl_wait();
}

template <int K, int OUT, bool FOLD, bool KF>
void set_smem() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, FOLD, KF, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, FOLD, KF, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Lay<K>::SMEM));
}
template <int K, int OUT>
void init_o() {
  set_smem<K, OUT, false, false>(), set_smem<K, OUT, true, false>(), set_smem<K, OUT, true, true>();
}
template <int K>
void init_k() {
  init_o<K, kF32>(), init_o<K, kBF16>(), init_o<K, kAcc>();
}
void init() {
  static std::once_flag once;
  std::call_once(once, [] { init_k<4>(), init_k<5>(), init_k<6>(), init_k<7>(), init_k<8>(); });
}

int sms() {
  static const int n = [] {
    int d = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  return n;
}
// Rotation slabs (shape only): the most, ≤ kMaxSlabs and dividing the row blocks, that keep the GEMM's wave count
int slabs(int M, int out) {
  const int mb = cdiv(M, BM), nb = out / 128, slots = 2 * sms(), waves = cdiv(mb * nb, slots);
  for (int n = kMaxSlabs; n > 1; --n)
    if (mb % n == 0 && n * cdiv(mb / n * nb, slots) <= waves) return n;
  return 1;
}

template <int K, int OUT, bool PDL>
void gemm(const TArgs& a, int S, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((a.out / 128) * cdiv(a.M, BM));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = Lay<K>::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &at;
  cfg.numAttrs = PDL ? 1 : 0;
  if (S == 1) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, false, false, PDL>, a));
  else if (a.Tg % KT) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, true, true, PDL>, a));
  else CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, true, false, PDL>, a));
}

// The call (M > 64, ws = xh [M, in] fp16)
template <int K, class XT, int OUT>
void run(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  init();
  half* xh = static_cast<half*>(ws);
  const int S = exl3_split(w.in, w.out);
  TArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, w.in / 16 / S, 0, 0};
  strides(w, a.ks, a.bs);
  const int ns = slabs(M, w.out), rs = cdiv(cdiv(M, BM), ns) * BM;
  for (int i = 0; i < ns; ++i) {
    const int r0 = i * rs, rows = std::min(rs, M - r0);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cdiv(w.in / 128, 4), rows);
    cfg.blockDim = dim3(128);
    cfg.stream = st;
    cudaLaunchAttribute at;
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &at;
    cfg.numAttrs = i > 0 ? 1 : 0;  // the first waits for x as an ordinary launch
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, rot_kernel<XT>, x + size_t(r0) * ldx, ldx, w.suh, xh + size_t(r0) * w.in, w.in));
    TArgs b = a;
    b.xh = xh + size_t(r0) * w.in, b.M = rows;
    b.y = OUT == kBF16 ? static_cast<void*>(static_cast<bf16*>(y) + size_t(r0) * w.out)
                       : static_cast<void*>(static_cast<float*>(y) + size_t(r0) * w.out);
    if (ns > 1) gemm<K, OUT, true>(b, S, st);
    else gemm<K, OUT, false>(b, S, st);
  }
}

}  // namespace pf
}  // namespace
}  // namespace hy4
