// p550_moe_quad_ld.cuh — P2713 moe_quad_ld (included by moe.cu inside its anonymous namespace, after p410 / p270):
// routed experts packed as tile quads, one 16-byte load a lane where P2712 makes two 8-byte ones.
// Why: a warp request of P2712's pair is 256 B at K 4 but 224 B at K 3.5 / 192 B at K 3, and GB10's read rate follows
// the requests, not the bytes (single GPU stream microbenchmark, 16 warps an SM: 224 B requests 202 GB/s whatever the
// depth 4 … 16, 448 B 230, 256 B 226, 512 B 233) — K 3.5 experts took K 4's µs for 12 % fewer bytes.
// Layout (moe_quad_pack, at load, from P2712's interleaved pairs): tgu and td are both [kt][48 pairs][2W] (tgu pair j =
// gate | up of column tile j, td pair j = down tiles 2j, 2j + 1); a quad = pair j at k tiles 2r and 2r + 1:
//   quad (r, j) at (48 r + j)·4W words, word 4i + 2 kl + m = word i of tile m at k tile 2r + kl
// so lane L's 16 bytes at quad + 4·word(L) are its words of both tiles at both k tiles: a warp request is 448 B (K 3.5),
// 512 B (K 4), 384 B (K 3).
// Kernels: copies of the paths' kernels with only the weight loads changed (two k tiles a load; P2709's ring loads a quad
// at odd steps, when both its slots are consumed) — P2711's queue (gu_unit, dn_unit, k_dq, rotation units, k_prep with a
// multi-chunk plan; its own counters sized for 128 rows) for every T ≤ 128 (T = 1 too: the layout is the model's),
// P2709's gate/up and k_dn_pf for T > 128 (then k_comb). Measured: P2709's gate/up on quads is ~14 % slower than on pairs
// at 48 … 128 rows (8-byte loads from quads ~4 %), hence the queue there; at ≥ 1024 rows it is level / faster. K 4 is
// not packed (model.cc). The same words reach Tile<K2>::dec in the same chains and epilogues: same bits as P2711 / P2709 /
// k_dn_pf / k_comb, which are bitwise the base's.
#pragma once

namespace p550 {

__device__ __forceinline__ uint4 ldw4(const uint32_t* p) {  // weight stream: read once, no L1 allocation
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
template <int K2>
struct Quad {
  using TL = Tile<K2>;
  static constexpr int kQW = 4 * TL::kW;                 // words a quad
  static constexpr size_t kRow = size_t(48) * kQW;       // words a quad row (k tiles 2r, 2r + 1 of 48 pairs)
  // q = pair j's quad in row 0; lane's words: x / y = tiles 0 / 1 at k tile 2r, z / w = at 2r + 1
  __device__ static __forceinline__ uint4 load(const uint32_t* q, int r, int lane) {
    return ldw4(q + size_t(r) * kRow + 4 * TL::word(lane));
  }
};
static_assert(kNtGU == 48 && kNtD / 2 == 48 && kKtGU % 2 == 0 && kKtD % 2 == 0, "48 pairs a k tile row");

// ---- T ≤ 128: P2711's queue ----------------------------------------------------------------------------------------
// P2711 up to kTMax rows (its 16-row items; its own counters and fp32 scratch, sized for 128 rows: MoeScratch q_c, q_s):
// at 33 … 128 rows the experts carry ~2 … 5 rows each, decode work — P2709's 64-row CTAs read the same bytes slower
constexpr int kTMax = 128;
constexpr int kPMax = kTMax * kTopK;                    // 2048 pairs
constexpr int kItemsMax = kPMax / kRowsDec + kExperts;  // ≥ items (moe_experts' bound)
struct Ctr {                    // p410::Ctr at 128 rows (all 0 between calls)
  unsigned q, ready;
  unsigned it[kItemsMax];
  unsigned gu[kItemsMax * 6];
  unsigned dn[kItemsMax * 12];
  unsigned cb[kTMax * 12];
  unsigned rc[2][kPMax];
};
struct Args {  // p410::Args with this Ctr
  ExpArgs a;
  const int* ids;
  int* hist;
  int4* items;
  int* info;
  int* members;
  half* xh;
  float* sgu;  // [2][P][768]
  float* sdn;  // [P][1536]
  Ctr* c;
  bf16* yl;
  int T;
};

// p410::k_prep with the plan of any P ≤ 2048 in one block: k_hist / k_scan / k_place's steps chunk by chunk (the same
// counts, scan and member order as the base's plan)
__global__ void __launch_bounds__(kChunk) k_prep(const Args A) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, P = A.a.P, nch = (P + kChunk - 1) / kChunk;
  if (threadIdx.x == 0) A.c->q = 0u, A.c->ready = 0u;
  __threadfence();
  __syncthreads();
  p410::pdl_launch();  // k_dq reads nothing of this kernel before `ready`
  __shared__ int c[kExperts];
  for (int ch = 0; ch < nch; ++ch) {
    c[threadIdx.x] = 0;
    __syncthreads();
    const int i = ch * kChunk + threadIdx.x;
    if (i < P && valid_e(A.ids[i])) atomicAdd(&c[A.ids[i]], 1);
    __syncthreads();
    A.hist[ch * kExperts + threadIdx.x] = c[threadIdx.x];
    __syncthreads();
  }
  plan_scan(A.hist, nch, kRowsDec, A.items, A.info);
  __syncthreads();
  for (int ch = 0; ch < nch; ++ch) {
    plan_place(A.ids, P, ch, A.hist + ch * kExperts, A.members);
    __syncthreads();
  }
  // a token without a valid slot: yl = bf16(0) (k_comb's empty sum)
  for (int t = warp; t < A.T; t += kChunk / 32) {
    const bool v = lane < kTopK && valid_e(A.ids[t * kTopK + lane]);
    if (__ballot_sync(0xffffffffu, v)) continue;
    for (int i = lane; i < kLatent / 2; i += 32)
      reinterpret_cast<__nv_bfloat162*>(A.yl + size_t(t) * kLatent)[i] = __floats2bfloat162_rn(0.f, 0.f);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(&A.c->ready), "r"(1u) : "memory");
}

// p410::rot_unit on this Args
__device__ __forceinline__ void rot_unit(const Args& A, int p, int m, int h, int lane) {
  const int e = A.ids[p];
  if (!valid_e(e)) return;
  const bf16* x = A.a.xl + size_t(p / kTopK) * kLatent;
  constexpr int kB = kLatent / 128 / 2;
#pragma unroll
  for (int i = 0; i < kB; ++i) {
    const int b = h * kB + i;
    const uint2 v = rot4(x + b * 128, A.a.W.suh_gu + (size_t(e) * 2 + m) * kLatent + b * 128, lane);
    *reinterpret_cast<uint2*>(A.xh + (size_t(m) * A.a.P + p) * kLatent + b * 128 + 4 * lane) = v;
  }
  p410::ticket(&A.c->rc[m][p], lane);
}

// p410::gu_unit<K2, true, 2> with quad loads (m0 = 0)
template <int K2>
__device__ __forceinline__ void gu_unit(const Args& A, int j, int nt, int lane, unsigned& nx) {
  using TL = Tile<K2>;
  using Q = Quad<K2>;
  constexpr int G = p410::kG / 2;  // k tiles a lane loads ahead (2 quads)
  static_assert(G % 2 == 0, "quads");
  const int4 it = __ldcg(A.a.items + j);
  const int e = it.x, g = lane >> 2, t = lane & 3, P = A.a.P;
  const uint32_t* wq = A.a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nt) * Q::kQW;
  uint32_t wn[G][2], an[G][2][4];
  auto loadw = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G; i += 2) {
      const uint4 v = Q::load(wq, (k0 + i) >> 1, lane);
      wn[i][0] = v.x, wn[i][1] = v.y, wn[i + 1][0] = v.z, wn[i + 1][1] = v.w;
    }
  };
  loadw(0);  // weights: no wait needed
  const int r0 = g < it.z ? __ldcg(A.a.members + it.y + g) : -1;
  const int r1 = g + 8 < it.z ? __ldcg(A.a.members + it.y + g + 8) : -1;
  p410::wait_until([&] {  // the rows' rotated inputs of both matrices
    bool ok = true;
#pragma unroll
    for (int m = 0; m < 2; ++m)
      ok = ok && (r0 < 0 || p410::ld_rlx(&A.c->rc[m][r0]) >= 2) && (r1 < 0 || p410::ld_rlx(&A.c->rc[m][r1]) >= 2);
    return ok;
  }, 200);
  const half* x0 = A.xh + size_t(max(r0, 0)) * kLatent + 2 * t;
  const half* x1 = A.xh + size_t(max(r1, 0)) * kLatent + 2 * t;
  const size_t up = size_t(P) * kLatent;
  auto loadx = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const size_t k = (k0 + i) * 16 + m * up;
        an[i][m][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
        an[i][m][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
        an[i][m][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
        an[i][m][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
      }
  };
  loadx(0);
  float acc[2][2][4] = {};
  for (int k0 = 0; k0 < kKtGU; k0 += G) {
    uint32_t wc[G][2], ac[G][2][4];
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        wc[i][m] = wn[i][m];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) ac[i][m][q4] = an[i][m][q4];
      }
    if (k0 + G < kKtGU) {
      loadw(k0 + G);
      loadx(k0 + G);
    }
    if (k0 == kKtGU - 2 * G && lane == 0) nx = atomicAdd(&A.c->q, 1u);  // the next unit, under the last groups
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][m], lane, b0, b1);
        exl3::mma(acc[m][0], ac[i][m], b0);
        exl3::mma(acc[m][1], ac[i][m], b1);
      }
  }
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    float* S = A.sgu + size_t(m) * P * kMoeInterR;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = nt * 16 + h * 8 + 2 * t;
      if (r0 >= 0) *reinterpret_cast<float2*>(S + size_t(r0) * kMoeInterR + c) = make_float2(acc[m][h][0], acc[m][h][1]);
      if (r1 >= 0) *reinterpret_cast<float2*>(S + size_t(r1) * kMoeInterR + c) = make_float2(acc[m][h][2], acc[m][h][3]);
    }
  }
  const int nb = nt >> 3;
  if (p410::ticket(&A.c->gu[j * 6 + nb], lane) != 8 - 1) return;
  __threadfence();  // the block's last unit: k_gu_dec's epilogue on the stored sums
  if (lane == 0) A.c->gu[j * 6 + nb] = 0u;
  const half* svg = A.a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * 128;
  const half* sud = A.a.W.suh_d + size_t(e) * kMoeInterR + nb * 128;
  for (int r = 0; r < it.z; ++r) {
    const int p = __ldcg(A.a.members + it.y + r);
    float gv[4], uv[4];
    p410::ldcg4(A.sgu + size_t(p) * kMoeInterR + nb * 128 + 4 * lane, gv);
    p410::ldcg4(A.sgu + (size_t(P) + p) * kMoeInterR + nb * 128 + 4 * lane, uv);
    gu_finish(gv, uv, lane, svg, svg + kMoeInterR, sud, A.a.xd + size_t(p) * kMoeInterR + nb * 128);
  }
  if (p410::ticket(&A.c->it[j], lane) != 6 - 1) return;
  // the item's 6th block: every gate/up unit of it has read its rows' rotation counters
  for (int r = lane; r < it.z; r += 32) {
    const int p = __ldcg(A.a.members + it.y + r);
    A.c->rc[0][p] = 0u, A.c->rc[1][p] = 0u;
  }
}

// p410::dn_unit<K2, true, 2> with quad loads (t0 even: down tiles t0, t0 + 1 = pair t0 / 2)
template <int K2>
__device__ __forceinline__ void dn_unit(const Args& A, int j, int t0, int lane, unsigned& nx) {
  using TL = Tile<K2>;
  using Q = Quad<K2>;
  constexpr int G = p410::kG / 2;
  const int4 it = __ldcg(A.a.items + j);
  const int e = it.x, g = lane >> 2, t = lane & 3;
  const uint32_t* wq = A.a.W.td + size_t(e) * moe_td_words(K2) + size_t(t0 >> 1) * Q::kQW;
  uint32_t wn[G][2], an[G][4];
  auto loadw = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G; i += 2) {
      const uint4 v = Q::load(wq, (k0 + i) >> 1, lane);
      wn[i][0] = v.x, wn[i][1] = v.y, wn[i + 1][0] = v.z, wn[i + 1][1] = v.w;
    }
  };
  loadw(0);  // weights: no wait needed
  const int r0 = g < it.z ? __ldcg(A.a.members + it.y + g) : -1;
  const int r1 = g + 8 < it.z ? __ldcg(A.a.members + it.y + g + 8) : -1;
  if (p410::ld_rlx(&A.c->it[j]) < 6) {  // the item's xd not complete yet: its weight lines into L2 meanwhile
    for (int r = lane; r < kKtD / 2; r += 32) {
      const uint32_t* q = wq + size_t(r) * Q::kRow;
      for (int o = 0; o < Q::kQW; o += 32) p410::pf_l2(q + o);
      p410::pf_l2(q + Q::kQW - 1);
    }
  }
  p410::wait_until([&] { return p410::ld_rlx(&A.c->it[j]) >= 6; }, 500);
  const half* x0 = A.a.xd + size_t(max(r0, 0)) * kMoeInterR + 2 * t;
  const half* x1 = A.a.xd + size_t(max(r1, 0)) * kMoeInterR + 2 * t;
  auto loadx = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
      const int k = (k0 + i) * 16;
      an[i][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
      an[i][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
      an[i][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
      an[i][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
    }
  };
  loadx(0);
  float acc[2][2][4] = {};
  for (int k0 = 0; k0 < kKtD; k0 += G) {
    uint32_t wc[G][2], ac[G][4];
#pragma unroll
    for (int i = 0; i < G; ++i) {
#pragma unroll
      for (int n = 0; n < 2; ++n) wc[i][n] = wn[i][n];
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) ac[i][q4] = an[i][q4];
    }
    if (k0 + G < kKtD) {
      loadw(k0 + G);
      loadx(k0 + G);
    }
    if (k0 == kKtD - 2 * G && lane == 0) nx = atomicAdd(&A.c->q, 1u);
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][n], lane, b0, b1);
        exl3::mma(acc[n][0], ac[i], b0);
        exl3::mma(acc[n][1], ac[i], b1);
      }
  }
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (t0 + n) * 16 + h * 8 + 2 * t;
      if (r0 >= 0) *reinterpret_cast<float2*>(A.sdn + size_t(r0) * kLatent + c) = make_float2(acc[n][h][0], acc[n][h][1]);
      if (r1 >= 0) *reinterpret_cast<float2*>(A.sdn + size_t(r1) * kLatent + c) = make_float2(acc[n][h][2], acc[n][h][3]);
    }
  const int b = t0 >> 3;
  if (p410::ticket(&A.c->dn[j * 12 + b], lane) != 4 - 1) return;
  __threadfence();  // the block's last unit: dn_finish on the stored sums → o
  if (lane == 0) A.c->dn[j * 12 + b] = 0u;
  const half* svd = A.a.W.svh_d + size_t(e) * kLatent + b * 128;
  for (int r = 0; r < it.z; ++r) {
    const int p = __ldcg(A.a.members + it.y + r);
    float v[4];
    p410::ldcg4(A.sdn + size_t(p) * kLatent + b * 128 + 4 * lane, v);
    dn_finish(v, lane, svd, A.a.wts[p], A.a.o + size_t(p) * kLatent + b * 128);
  }
  // each row's slot done for (token, block); the token's last valid slot runs k_comb's sum of that block
  for (int r = 0; r < it.z; ++r) {
    const int p = __ldcg(A.a.members + it.y + r), tok = p / kTopK;
    const unsigned vm = __ballot_sync(0xffffffffu, lane < kTopK && valid_e(A.ids[tok * kTopK + lane]));
    if (p410::ticket(&A.c->cb[tok * 12 + b], lane) != unsigned(__popc(vm)) - 1) continue;
    __threadfence();
    if (lane == 0) A.c->cb[tok * 12 + b] = 0u;
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < kTopK; ++k) {
      if (!((vm >> k) & 1u)) continue;
      float v[4];
      p410::ldcg4(A.a.o + size_t(tok * kTopK + k) * kLatent + b * 128 + 4 * lane, v);
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) acc4[q4] = __fadd_rn(acc4[q4], v[q4]);
    }
    *reinterpret_cast<uint2*>(A.yl + size_t(tok) * kLatent + b * 128 + 4 * lane) = pack_b4(acc4);
  }
  // the item's last down block: its counter back to 0 (every down unit of it is past its wait)
  if (p410::ticket(&A.c->it[j], lane) == 6 + 12 - 1 && lane == 0) A.c->it[j] = 0u;
}

// p410::k_dq<K2, true, 2> on the quad units
template <int K2>
__global__ void __launch_bounds__(p410::kThreads, p410::kMinB) k_dq(const Args A) {
  constexpr unsigned kGU = kNtGU, kD = kNtD / 2;  // units an item
  const int lane = threadIdx.x & 31;
  const unsigned nr = p410::kUnitsR * A.a.P;  // rotation units [0, nr), then gate/up [nr, ngu), down [ngu, n)
  unsigned ngu = 0, n = 0;
  bool known = false;
  unsigned u = 0;
  if (lane == 0) u = atomicAdd(&A.c->q, 1u);
  u = __shfl_sync(0xffffffffu, u, 0);
  for (;;) {
    unsigned nx = 0;
    if (u < nr) {
      if (lane == 0) nx = atomicAdd(&A.c->q, 1u);
      rot_unit(A, u / p410::kUnitsR, (u / 2) % 2, u % 2, lane);
    } else {
      if (!known) {
        p410::wait_until([&] { return p410::ld_rlx(&A.c->ready) != 0u; }, 500);
        const unsigned nit = __ldcg(A.info);
        ngu = nr + nit * kGU, n = ngu + nit * kD, known = true;
      }
      if (u >= n) break;
      if (u < ngu) gu_unit<K2>(A, (u - nr) / kGU, (u - nr) % kGU, lane, nx);
      else dn_unit<K2>(A, (u - ngu) / kD, 2 * ((u - ngu) % kD), lane, nx);
    }
    u = __shfl_sync(0xffffffffu, nx, 0);
  }
  p410::pdl_launch();
}

template <int K2>
void run_dec(const Args& A, cudaStream_t s) {
  k_prep<<<1, kChunk, 0, s>>>(A);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{dim3(p410::sms() * p410::kMinB), dim3(p410::kThreads), 0, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dq<K2>, A));
}

// ---- T > 32: P2709's gate/up, k_dn_pf -------------------------------------------------------------------------------
// p270::run<K2, true, NM> with quad loads: the 8-slot ring refilled a quad at odd steps (slots i − 1, i both consumed)
template <int K2, int NM>
__device__ __forceinline__ void gu_run(const ExpArgs& a, const int4 it, unsigned char* smem, const int* rows,
                                       const int* xo) {
  using TL = Tile<K2>;
  using Q = Quad<K2>;
  constexpr int kD = p270::kD, kRows = p270::kRows, kAS = p270::kAS, kES = p270::kES, kKB = p270::kKB;
  constexpr int kBuf = p270::kBuf, kN = p270::kN;
  static_assert(kD == 8, "the ring is one 128-wide k block");
  half* As = reinterpret_cast<half*>(smem);
  float* eg = reinterpret_cast<float*>(smem);  // epilogue [16][260] gate, then up
  float* eu = eg + 16 * kES;
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint32_t* wq = a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nb * 16 + warp) * Q::kQW;
  const half* suh = a.W.suh_gu + size_t(e) * 2 * kLatent + 4 * lane;
  const int* xw = xo + 4 * warp;
  const bf16* xl = a.xl + 4 * lane;
  auto ldx = [&](int q, int k) {
    const int o = xw[q];
    return o >= 0 ? *reinterpret_cast<const uint2*>(xl + o + k) : make_uint2(0u, 0u);
  };
  auto rot_store = [&](half* buf, int q, int mat, uint2 x, uint2 sm) {
    const uint2 h = p270::rot_raw(x, sm, lane);
    *reinterpret_cast<uint2*>(buf + (mat * kRows + 4 * warp + q) * kAS + 4 * lane) = h;
  };
  uint32_t wb[kD][2];
#pragma unroll
  for (int d = 0; d < kD; d += 2) {
    const uint4 v = Q::load(wq, d >> 1, lane);
    wb[d][0] = v.x, wb[d][1] = v.y, wb[d + 1][0] = v.z, wb[d + 1][1] = v.w;
  }
  {  // block 0
    const uint2 s0 = *reinterpret_cast<const uint2*>(suh), s1 = *reinterpret_cast<const uint2*>(suh + kLatent);
    uint2 x[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) x[q] = ldx(q, 0);
#pragma unroll
    for (int q = 0; q < 4; ++q) rot_store(As, q, 0, x[q], s0), rot_store(As, q, 1, x[q], s1);
  }
  __syncthreads();
  float acc[4][2][2][4] = {};  // [m][mat][n8 half][4]
  for (int b = 0; b < kKB; ++b) {
    const bool more = b + 1 < kKB;
    uint2 s[2], x[2];
    const int k1 = (b + 1) * 128;
    if (more) {
      s[0] = *reinterpret_cast<const uint2*>(suh + k1);
      s[1] = *reinterpret_cast<const uint2*>(suh + kLatent + k1);
      x[0] = ldx(0, k1);
    }
    const half* A0 = As + (b & 1) * kBuf;
    half* An = As + ((b + 1) & 1) * kBuf;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int kt = b * 8 + i;
      const uint32_t wc[2] = {wb[i][0], wb[i][1]};
      if ((i & 1) && kt + kD < kKtGU) {  // k tiles kt + 7, kt + 8 into slots i − 1, i
        const uint4 v = Q::load(wq, (kt + kD - 1) >> 1, lane);
        wb[i - 1][0] = v.x, wb[i - 1][1] = v.y, wb[i][0] = v.z, wb[i][1] = v.w;
      }
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[mat], lane, b0, b1);
#pragma unroll
        for (int m = 0; m < 4; ++m)
          if (m < NM) {
            uint32_t af[4];
            ldsm4(af, A0 + (mat * kRows + m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
            exl3::mma(acc[m][mat][0], af, b0);
            exl3::mma(acc[m][mat][1], af, b1);
          }
      }
      if (more) {
        if ((i & 1) == 0 && i + 2 < 8) x[((i >> 1) + 1) & 1] = ldx((i >> 1) + 1, k1);
        rot_store(An, i >> 1, i & 1, x[(i >> 1) & 1], s[i & 1]);
      }
    }
    __syncthreads();
  }
  const half* svg = a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * kN;
  const half* sud = a.W.suh_d + size_t(e) * kMoeInterR + nb * kN;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    if (m < NM) {
      if (m) __syncthreads();
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = warp * 16 + h * 8 + 2 * t;
        eg[g * kES + c] = acc[m][0][h][0], eg[g * kES + c + 1] = acc[m][0][h][1];
        eg[(g + 8) * kES + c] = acc[m][0][h][2], eg[(g + 8) * kES + c + 1] = acc[m][0][h][3];
        eu[g * kES + c] = acc[m][1][h][0], eu[g * kES + c + 1] = acc[m][1][h][1];
        eu[(g + 8) * kES + c] = acc[m][1][h][2], eu[(g + 8) * kES + c + 1] = acc[m][1][h][3];
      }
      __syncthreads();
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int r = warp, cb = q, p = rows[m * 16 + r];
        float gv[4], uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) gv[j] = eg[r * kES + cb * 128 + 4 * lane + j], uv[j] = eu[r * kES + cb * 128 + 4 * lane + j];
        p270::gu_fin(gv, uv, lane, svg + cb * 128, svg + kMoeInterR + cb * 128, sud + cb * 128,
               a.xd + size_t(max(p, 0)) * kMoeInterR + nb * kN + cb * 128, p >= 0);
      }
    }
  }
}

template <int K2>
__global__ void __launch_bounds__(p270::kThreads, 1) k_gu(const ExpArgs a) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int rows[p270::kRows], xo[p270::kRows];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if (threadIdx.x < p270::kRows) {
    const int p = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
    rows[threadIdx.x] = p;
    xo[threadIdx.x] = p >= 0 ? (p / kTopK) * kLatent : -1;
  }
  __syncthreads();
  switch ((it.z + 15) >> 4) {
    case 1: gu_run<K2, 1>(a, it, smem, rows, xo); break;
    case 2: gu_run<K2, 2>(a, it, smem, rows, xo); break;
    case 3: gu_run<K2, 3>(a, it, smem, rows, xo); break;
    default: gu_run<K2, 4>(a, it, smem, rows, xo); break;
  }
}

// k_dn_pf<K2, true> with quad loads
template <int K2>
__global__ void __launch_bounds__(256, 2) k_dn(const ExpArgs a) {
  using TL = Tile<K2>;
  using Q = Quad<K2>;
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = reinterpret_cast<half*>(smem);  // [2][64][136]
  float* ey = reinterpret_cast<float*>(smem);  // epilogue [32][260]
  __shared__ int rows[64];
  const int4 it = a.items[blockIdx.y];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int e = it.x, nb = blockIdx.x;
  if (threadIdx.x < 64) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int nm = (it.z + 15) >> 4;
  const uint32_t* wq = a.W.td + size_t(e) * moe_td_words(K2) + size_t(nb * 8 + warp) * Q::kQW;  // pair 8 nb + warp
  auto stage = [&](int c, int buf) {  // 64 rows × 256 B: 4 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int s = q * 256 + threadIdx.x, r = s >> 4, seg = s & 15;
      const int p = rows[r];
      cp16(As + (buf * 64 + r) * kAS + seg * 8, a.xd + size_t(max(p, 0)) * kMoeInterR + c * 128 + seg * 8, p >= 0);
    }
    cp_commit();
  };
  float acc[4][2][2][4] = {};  // [m][tile][half][4]
  uint32_t wn[8][2];
  auto loadw = [&](int c) {  // k tiles 8c … 8c + 7
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const uint4 v = Q::load(wq, (c * 8 + i) >> 1, lane);
      wn[i][0] = v.x, wn[i][1] = v.y, wn[i + 1][0] = v.z, wn[i + 1][1] = v.w;
    }
  };
  loadw(0);
  stage(0, 0);
  for (int c = 0; c < kMoeInterR / 128; ++c) {
    if (c + 1 < kMoeInterR / 128) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    uint32_t wc[8][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) wc[i][0] = wn[i][0], wc[i][1] = wn[i][1];
    if (c + 1 < kMoeInterR / 128) loadw(c + 1);
    const half* A = As + (c & 1) * 64 * kAS;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t b[2][2][2];
      TL::dec(wc[i][0], lane, b[0][0], b[0][1]);
      TL::dec(wc[i][1], lane, b[1][0], b[1][1]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        uint32_t af[4];
        ldsm4(af, A + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          exl3::mma(acc[m][n][0], af, b[n][0]);
          exl3::mma(acc[m][n][1], af, b[n][1]);
        }
      }
    }
    __syncthreads();
  }
  const half* svd = a.W.svh_d + size_t(e) * kLatent + nb * 256;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m = 2 * hf + mm;
          ey[r * 260 + c] = acc[m][n][h][0], ey[r * 260 + c + 1] = acc[m][n][h][1];
          ey[(r + 8) * 260 + c] = acc[m][n][h][2], ey[(r + 8) * 260 + c + 1] = acc[m][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, p = rows[hf * 32 + r];
      if (p < 0) continue;
      const float wk = a.wts[p];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = ey[r * 260 + b * 128 + 4 * lane + j];
        dn_finish(v, lane, svd + b * 128, wk, a.o + size_t(p) * kLatent + nb * 256 + b * 128);
      }
    }
  }
}

template <int K2>
void run_pf(const ExpArgs& a, int items, cudaStream_t s) {
  k_gu<K2><<<dim3(kMoeInterR / p270::kN, items), p270::kThreads, p270::kSmem, s>>>(a);
  k_dn<K2><<<dim3(kLatent / 256, items), 256, kPfSmemD, s>>>(a);
}

inline void attrs() {  // dynamic shared memory of the prefill kernels (moe_scratch, once)
  for (auto f : {k_gu<8>, k_gu<7>, k_gu<6>})
    CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, p270::kSmem));
  for (auto f : {k_dn<8>, k_dn<7>, k_dn<6>})
    CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmemD));
}

}  // namespace p550
