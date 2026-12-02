// p510_pf2.cuh — P1308 exl3_pf2 (included by exl3.cu after p320_pf.cuh): the prefill (M > 64) EXL3 linear with its
// own accumulation order (the prefill rule of 11-28: prefill need not match decode's S-group fold):
//   per output and 64-k piece (FG = 4 k16 tiles, ascending) one MMA chain from +0 (mma.m16n8k16, A = xh by ldmatrix,
//   B = lane_frag of the trellis — the same operands as every path), the pieces' sums added in order in fp32
//   (v = +0, v += C0, v += C1, …), then the same output transform (H · kHad · svh). Short tensor-core chains: the
//   error vs fp64 is 2–6× below the S-group fold's (a single full-K chain was 3–8× above it: the MMA's accumulator
//   alignment truncates, so long chains drift).
// A row's bits depend only on that row and the shape: each output is the same instruction sequence on the same
// operands whatever M, the other rows or the tiling (any M 65 …, any slab cut, any row order give the same row).
// Work placement (any of it gives the same bits): CTA BM rows × 128 columns, 4 warps of BM rows × 32 columns (a warp
// decodes its 2 column tiles once a k16 step for all BM rows: BM 128 halves P1304's decode per MMA), 2 CTAs an SM,
// k chunks of 64 through a 2-stage (BM 128) / 3-stage (BM 64) cp.async ring, CTAs in groups of GM row blocks;
// epilogue in 64-row passes through shared memory. BM 64 where the 128-row grid fills the GPU badly (few or
// ragged waves). The input rotation stays P1304's (pf::rot_kernel in row slabs, each a programmatic dependent of the
// previous slab's GEMM).
// Tiling after ExLlamaV3 quant/exl3_gemm_inner.cuh (MIT, Copyright (c) 2025 Turboderp) and TensorFold exl3_prompt.cuh
// (Apache-2.0).
#pragma once

namespace hy4 {
namespace {
namespace pf2 {

using tiled::TArgs;
using tiled::cp16;
using tiled::cp_commit;
using tiled::cp_wait;
using tiled::ldsm4;

constexpr int GM = 8, RP = 64, kMaxSlabs = 8;
constexpr int FG = 4;                                    // k16 tiles a chain (the numerics: fixed)
constexpr int NW = 4, BK = 64, MINB = 2, NTH = 32 * NW;  // warps, k a chunk, CTAs an SM

template <int K, int BM>
struct Lay {
  static constexpr int ST = BM == 128 ? 2 : 3, MI = BM / 16;  // stages, m16 tiles a warp
  static constexpr int TW = 8 * K, NT = 2 * NW, KT = BK / 16;
  static constexpr int A_ST = BM * BK * 2, B_ST = KT * NT * TW * 4, STAGE = A_ST + B_ST;
  static constexpr int PS = 128 + 4;  // epilogue fp32 row stride
  static constexpr int SMEM = ST * STAGE > RP * PS * 4 ? ST * STAGE : RP * PS * 4;
};

// byte offset of xh piece (row r, 16-B piece ch) in a stage: ldmatrix's 8 rows hit 8 distinct 16-B bank groups
__device__ __forceinline__ int aoff(int r, int ch) { return r * 128 + ((ch ^ (r & 7)) << 4); }
// d = (C = +0) + A·B: the chain's first MMA (C as RZ: no zeroing moves; the same value as zeroed registers)
__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.f));
}

template <int K, int OUT, int BM, bool PDL>
__global__ void __launch_bounds__(NTH, MINB) kernel(TArgs a) {
  if constexpr (PDL) pdl_wait(), pdl_launch();  // this slab's xh is complete; the next slab's rotation may start
  using C = Lay<K, BM>;
  constexpr int TW = C::TW, NT = C::NT, KT = C::KT, ST = C::ST, MI = C::MI, LW = lane_words<K>();
  constexpr int ACH = BK / 8, BCH = NT * TW / 4;  // 16-B pieces: a row's chunk of xh / a k tile's NT trellis tiles
  extern __shared__ __align__(128) unsigned char sm[];
  const int NB = a.out / 128, MB = (a.M + BM - 1) / BM, bid = blockIdx.x;
  const int grp = bid / (GM * NB), fm = grp * GM, gm = min(MB - fm, GM), ig = bid % (GM * NB);
  const int nb = ig / gm, m0 = (fm + ig % gm) * BM;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nkc = a.in / BK;
  const uint32_t* tb = a.t + size_t(nb) * a.bs;  // this column block's 8 tiles of a k tile are contiguous

  auto load = [&](int c, int slot) {
    unsigned char* st = sm + slot * C::STAGE;
#pragma unroll
    for (int j = 0; j < BM * ACH / NTH; ++j) {
      const int idx = threadIdx.x + j * NTH, r = idx / ACH, ch = idx % ACH, row = min(m0 + r, a.M - 1);
      cp16(st + aoff(r, ch), a.xh + size_t(row) * a.in + c * BK + ch * 8);  // rows past M: computed, dropped
    }
    unsigned char* sb = st + C::A_ST;
#pragma unroll
    for (int j = 0; j < (KT * BCH + NTH - 1) / NTH; ++j) {
      const int idx = threadIdx.x + j * NTH;
      if ((KT * BCH) % NTH == 0 || idx < KT * BCH) {
        const int kk = idx / BCH, p = idx % BCH;
        cp16(sb + (kk * NT * TW + p * 4) * 4, tb + size_t(c * KT + kk) * size_t(a.ks) + p * 4);
      }
    }
  };

  float acc[MI][4][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;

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
    const unsigned char* st = sm + (c % ST) * C::STAGE;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(st + C::A_ST);
#pragma unroll
    for (int k0 = 0; k0 < KT; k0 += FG) {
      uint32_t b[FG][4][2];  // per k16 step: n8 block 2·jt + h of this warp's 32 columns
#pragma unroll
      for (int j = 0; j < FG; ++j)
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
          uint32_t w[LW];
          lane_load<K>(sb + ((k0 + j) * NT + warp * 2 + jt) * TW, lane, w);
          lane_frag<K>(w, lane, b[j][2 * jt], b[j][2 * jt + 1]);
        }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        uint32_t af[FG][4];
#pragma unroll
        for (int j = 0; j < FG; ++j) ldsm4(af[j], st + aoff(i * 16 + (lane & 15), (k0 + j) * 2 + (lane >> 4)));
#pragma unroll
        for (int n = 0; n < 4; ++n) {  // the FG k16 tiles' chain from +0, then one fp32 add into the output's sum
          float t[4];
          mma0(t, af[0], b[0][n]);
#pragma unroll
          for (int j = 1; j < FG; ++j) mma(t, af[j], b[j][n]);
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[i][n][e] = __fadd_rn(acc[i][n][e], t[e]);
        }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int p = 0; p < BM / RP; ++p) {
    if (p) __syncthreads();
#pragma unroll
    for (int ii = 0; ii < RP / 16; ++ii)
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float* v = acc[p * (RP / 16) + ii][n];
        const int row = ii * 16 + g, col = warp * 32 + n * 8 + 2 * t4;
        *reinterpret_cast<float2*>(P + row * C::PS + col) = make_float2(v[0], v[1]);
        *reinterpret_cast<float2*>(P + (row + 8) * C::PS + col) = make_float2(v[2], v[3]);
      }
    __syncthreads();
    const int col = nb * 128 + 4 * lane;
    for (int r = warp; r < RP; r += NW) {
      const int row = m0 + p * RP + r;
      if (row < a.M) {
        const float4 q = *reinterpret_cast<const float4*>(P + r * C::PS + 4 * lane);
        float v[4] = {q.x, q.y, q.z, q.w};
        finish_store<OUT>(v, lane, a.svh, col, a.y, size_t(row) * a.out + col);
      }
    }
  }
}

template <int K, int OUT, int BM>
void set1() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, BM, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Lay<K, BM>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, BM, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Lay<K, BM>::SMEM));
}
template <int K>
void init_k() {
  set1<K, kF32, 128>(), set1<K, kBF16, 128>(), set1<K, kAcc, 128>();
  set1<K, kF32, 64>(), set1<K, kBF16, 64>(), set1<K, kAcc, 64>();
}
void init() {
  static std::once_flag once;
  std::call_once(once, [] { init_k<4>(), init_k<5>(), init_k<6>(), init_k<7>(), init_k<8>(); });
}

// CTA rows (shape and M; the bits do not depend on it): 128 unless 64-row CTAs (~1.15× the time a row block at half
// the rows, measured) finish in fewer wave-times: few or ragged waves of the 128-row grid
int rows_cta(int M, int out) {
  if (const char* e = getenv("HY4_PF2_BM")) return atoi(e) == 64 ? 64 : 128;  // tests: force one (test_exl3_pf --exact)
  const int slots = MINB * pf::sms(), nb = out / 128;
  const double w128 = cdiv(cdiv(M, 128) * nb, slots), w64 = 0.575 * cdiv(cdiv(M, 64) * nb, slots);
  return w64 < w128 ? 64 : 128;
}
// Rotation slabs as P1304 (shape only): the most, ≤ kMaxSlabs and dividing the row blocks, keeping the wave count
int slabs(int M, int nb, int BM) {
  const int mb = cdiv(M, BM), slots = MINB * pf::sms(), waves = cdiv(mb * nb, slots);
  for (int n = kMaxSlabs; n > 1; --n)
    if (mb % n == 0 && n * cdiv(mb / n * nb, slots) <= waves) return n;
  return 1;
}

template <int K, int OUT, int BM, bool PDL>
void gemm(const TArgs& a, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((a.out / 128) * cdiv(a.M, BM));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = Lay<K, BM>::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &at;
  cfg.numAttrs = PDL ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, BM, PDL>, a));
}

template <int K, class XT, int OUT, int BM>
void run_bm(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  half* xh = static_cast<half*>(ws);
  TArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, w.in / 16, 0, 0};
  strides(w, a.ks, a.bs);
  const int ns = slabs(M, w.out / 128, BM), rs = cdiv(cdiv(M, BM), ns) * BM;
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
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, pf::rot_kernel<XT>, x + size_t(r0) * ldx, ldx, w.suh, xh + size_t(r0) * w.in,
                                  w.in));
    TArgs b = a;
    b.xh = xh + size_t(r0) * w.in, b.M = rows;
    b.y = OUT == kBF16 ? static_cast<void*>(static_cast<bf16*>(y) + size_t(r0) * w.out)
                       : static_cast<void*>(static_cast<float*>(y) + size_t(r0) * w.out);
    if (ns > 1) gemm<K, OUT, BM, true>(b, st);
    else gemm<K, OUT, BM, false>(b, st);
  }
}

// The shapes P1308 takes (shape only, never M: a shape's prefill rows keep one chain at every chunk size): in and out
// both ≥ 3072 (attention gate / o_proj, dense FFN) — where it beats P1304 with the rotation included; the narrow or
// short-k shapes (q_a, kv_a, q_b, indexer q, shared expert, latent down / up) expose more rotation here: P1304
bool takes(const Exl3Mat& w) { return w.in >= 3072 && w.out >= 3072; }

// The call (M > 64, ws = xh [M, in] fp16)
template <int K, class XT, int OUT>
void run(const Exl3Mat& w, const XT* x, int M, int ldx, void* y, cudaStream_t st, void* ws) {
  init();
  if (rows_cta(M, w.out) == 64) run_bm<K, XT, OUT, 64>(w, x, M, ldx, y, st, ws);
  else run_bm<K, XT, OUT, 128>(w, x, M, ldx, y, st, ws);
}

}  // namespace pf2
}  // namespace
}  // namespace hy4
