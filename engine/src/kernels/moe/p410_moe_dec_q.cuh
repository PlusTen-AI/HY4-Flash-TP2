// p410_moe_dec_q.cuh — P410 moe_dec_q (included by moe.cu inside its anonymous namespace): decode / verify experts
// (2 ≤ T ≤ 32) as two launches instead of five, the expert streams cut into warp-sized units from an integer work queue.
//   k_prep   one CTA: lets k_dq launch at once (programmatic dependent), k_plan1's plan (16-row items), then `ready`
//            (fence + flag) — k_dq never waits for k_prep to end
//   k_dq     persistent warps (2 CTAs an SM), each pulling units from one integer counter, in this order:
//            rotation unit (pair, matrix, 6 blocks of 128) = k_rot's rot4 → xh (needs only ids: runs under the plan)
//            gate/up unit (item, column tile) = k_gu_dec's warp: the gate and up MMA chains of that tile over the 96 k
//              tiles (after `ready` and its rows' rotations), stored fp32 to scratch; the 8th unit of an (item,
//              128-column block) (integer ticket after a fence) runs k_gu_dec's epilogue (gu_finish) on them → xd
//            down unit (item, two column tiles) = k_dn_dec's warp: waits until the item's 6 xd blocks are done (its
//              weight lines prefetched into L2 meanwhile), the chains over 48 k tiles → fp32 scratch; the 4th unit of an
//              (item, 128-column block) runs dn_finish → o; a (token, block)'s last valid slot runs k_comb's
//              slot-order sum → yl
//   Units of the 128-column blocks finish in any order (no wave quantization at the kernels' ends: the down units fill
//   the gate/up tail, and the last ones are 12 KB); k_plan1 / k_rot / k_comb's launches and gaps are gone.
// Every counter is back at 0 when the call ends (each reset by its last user; q / ready by k_prep before k_dq starts).
// Same MMA chains (same A / B fragments, k ascending from 0), fp32 sums through memory unchanged, the same rotation,
// epilogue and combine code: same bits. Scheduling is dynamic, arithmetic is not (integer tickets, no float atomics).
#pragma once

namespace p410 {

constexpr int kPMax = kDecMax * kTopK;                  // 512 pairs
constexpr int kItemsMax = kPMax / kRowsDec + kExperts;  // ≥ items at T ≤ 32 (moe_experts' bound)
constexpr int kThreads = 256, kMinB = 2;
constexpr int kG = 8;                                   // weight words a lane loads ahead (kG / NM k tiles)
constexpr int kNM = 2;  // tiles a unit: gate + up of a column tile / two down tiles (measured: 1 is not faster at T ≤ 6)
constexpr int kUnitsR = 4;                              // rotation units a pair: (matrix, half of the 12 blocks)
constexpr int kTMin = 2;  // T = 1 keeps the base: its one-wave kernels leave gaps the shared expert's side stream uses
                          // (verify step 1 row: +0.18 ms with P410; 2 rows −0.14)

struct Ctr {                    // all 0 between calls
  unsigned q;                   // work queue (k_prep: 0)
  unsigned ready;               // plan written (k_prep: 0, then 1)
  unsigned it[kItemsMax];       // item's epilogues: 6 gate/up blocks (xd complete), then 12 down blocks (→ 0 at 18)
  unsigned gu[kItemsMax * 6];   // (item, block) gate/up units done (16 → 0)
  unsigned dn[kItemsMax * 12];  // (item, block) down units done (8 → 0)
  unsigned cb[kDecMax * 12];    // (token, block) slots done (→ 0)
  unsigned rc[2][kPMax];        // (matrix, pair) rotation units done (2; → 0 with the item's 6th gate/up block)
};

__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ unsigned ld_rlx(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void ldcg4(const float* p, float (&v)[4]) {
  const float4 f = __ldcg(reinterpret_cast<const float4*>(p));
  v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
}
__device__ __forceinline__ void ldcg4(const bf16* p, float (&v)[4]) {
  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
// warp-wide ticket (the last-block pattern per warp): every lane's stores fenced, one integer add, the old count to
// all lanes; the caller that is last fences again before reading the others' stores
__device__ __forceinline__ unsigned ticket(unsigned* c, int lane) {
  __threadfence();
  __syncwarp();
  unsigned old = 0;
  if (lane == 0) old = atomicAdd(c, 1u);
  return __shfl_sync(0xffffffffu, old, 0);
}

struct Args {
  ExpArgs a;      // the base's views (W, xl, xh, xd, o, wts, P; items / info / members read after `ready`)
  const int* ids;
  int* hist;      // k_prep's plan: the base's buffers
  int4* items;
  int* info;
  int* members;
  half* xh;
  float* sgu;     // [2][P][768] gate / up fp32 sums
  float* sdn;     // [P][1536] down fp32 sums
  Ctr* c;
  bf16* yl;
  int T;
};

// waits: relaxed polls, then one fence (the acquire side of the writers' fence + ticket); activations written in this
// kernel are read after it
template <class F>
__device__ __forceinline__ void wait_until(F ok, int ns) {
  while (!__all_sync(0xffffffffu, ok())) __nanosleep(ns);
  __threadfence();
}

template <int K2>
__global__ void __launch_bounds__(kChunk) k_prep(const Args A) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, P = A.a.P;
  if (threadIdx.x == 0) A.c->q = 0u, A.c->ready = 0u;
  __threadfence();
  __syncthreads();
  pdl_launch();  // k_dq reads nothing of this kernel before `ready`
  // k_plan1 (P ≤ 512). No L2 prefetch here: the fence before `ready` would wait for it (in the step, under the shared
  // expert's stream, k_prep took 72 µs with one)
  __shared__ int c[kExperts];
  c[threadIdx.x] = 0;
  __syncthreads();
  if ((int)threadIdx.x < P && valid_e(A.ids[threadIdx.x])) atomicAdd(&c[A.ids[threadIdx.x]], 1);
  __syncthreads();
  A.hist[threadIdx.x] = c[threadIdx.x];
  __syncthreads();
  plan_scan(A.hist, 1, kRowsDec, A.items, A.info);
  __syncthreads();
  plan_place(A.ids, P, 0, A.hist, A.members);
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

// rotation unit: pair p, matrix m, blocks 6h … 6h + 5 (k_rot's rot4 each)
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
  ticket(&A.c->rc[m][p], lane);
}

// gate/up unit: item j, column tile nt, matrices m0 … m0 + NM − 1 (k_gu_dec's warp nt % 8 of block nt / 8)
template <int K2, bool IL, int NM>
__device__ __forceinline__ void gu_unit(const Args& A, int j, int m0, int nt, int lane, unsigned& nx) {
  using TL = Tile<K2>;
  constexpr int G = kG / NM;  // k tiles a lane loads ahead
  constexpr size_t kS = size_t(kNtGU) * 2 * TL::kW;
  const int4 it = __ldcg(A.a.items + j);
  const int e = it.x, g = lane >> 2, t = lane & 3, P = A.a.P;
  const uint32_t* wt = A.a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nt) * (2 * TL::kW);  // the pair (P480: Pair<K2, IL>)
  uint32_t wn[G][NM], an[G][NM][4];
#pragma unroll
  for (int i = 0; i < G; ++i)
    load_tiles<K2, IL, NM>(wt + i * kS, m0, lane, wn[i]);  // weights: no wait needed
  const int r0 = g < it.z ? __ldcg(A.a.members + it.y + g) : -1;
  const int r1 = g + 8 < it.z ? __ldcg(A.a.members + it.y + g + 8) : -1;
  wait_until([&] {  // the rows' rotated inputs of these matrices
    bool ok = true;
#pragma unroll
    for (int m = 0; m < NM; ++m)
      ok = ok && (r0 < 0 || ld_rlx(&A.c->rc[m0 + m][r0]) >= 2) && (r1 < 0 || ld_rlx(&A.c->rc[m0 + m][r1]) >= 2);
    return ok;
  }, 200);
  const half* x0 = A.xh + (size_t(m0) * P + max(r0, 0)) * kLatent + 2 * t;
  const half* x1 = A.xh + (size_t(m0) * P + max(r1, 0)) * kLatent + 2 * t;
  const size_t up = size_t(P) * kLatent;
  auto loadx = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        const size_t k = (k0 + i) * 16 + m * up;
        an[i][m][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
        an[i][m][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
        an[i][m][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
        an[i][m][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
      }
  };
  loadx(0);
  float acc[NM][2][4] = {};
  for (int k0 = 0; k0 < kKtGU; k0 += G) {
    uint32_t wc[G][NM], ac[G][NM][4];
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        wc[i][m] = wn[i][m];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) ac[i][m][q4] = an[i][m][q4];
      }
    if (k0 + G < kKtGU) {
#pragma unroll
      for (int i = 0; i < G; ++i)
        load_tiles<K2, IL, NM>(wt + (k0 + G + i) * kS, m0, lane, wn[i]);
      loadx(k0 + G);
    }
    if (k0 == kKtGU - 2 * G && lane == 0) nx = atomicAdd(&A.c->q, 1u);  // the next unit, under the last groups
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][m], lane, b0, b1);
        mma16816(acc[m][0], ac[i][m], b0);
        mma16816(acc[m][1], ac[i][m], b1);
      }
  }
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    float* S = A.sgu + size_t(m0 + m) * P * kMoeInterR;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = nt * 16 + h * 8 + 2 * t;
      if (r0 >= 0) *reinterpret_cast<float2*>(S + size_t(r0) * kMoeInterR + c) = make_float2(acc[m][h][0], acc[m][h][1]);
      if (r1 >= 0) *reinterpret_cast<float2*>(S + size_t(r1) * kMoeInterR + c) = make_float2(acc[m][h][2], acc[m][h][3]);
    }
  }
  const int nb = nt >> 3;
  if (ticket(&A.c->gu[j * 6 + nb], lane) != 2 * 8 / NM - 1) return;
  __threadfence();  // the block's last unit: k_gu_dec's epilogue on the stored sums
  if (lane == 0) A.c->gu[j * 6 + nb] = 0u;
  const half* svg = A.a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * 128;
  const half* sud = A.a.W.suh_d + size_t(e) * kMoeInterR + nb * 128;
  for (int r = 0; r < it.z; ++r) {
    const int p = __ldcg(A.a.members + it.y + r);
    float gv[4], uv[4];
    ldcg4(A.sgu + size_t(p) * kMoeInterR + nb * 128 + 4 * lane, gv);
    ldcg4(A.sgu + (size_t(P) + p) * kMoeInterR + nb * 128 + 4 * lane, uv);
    gu_finish(gv, uv, lane, svg, svg + kMoeInterR, sud, A.a.xd + size_t(p) * kMoeInterR + nb * 128);
  }
  if (ticket(&A.c->it[j], lane) != 6 - 1) return;
  // the item's 6th block: every gate/up unit of it has read its rows' rotation counters
  for (int r = lane; r < it.z; r += 32) {
    const int p = __ldcg(A.a.members + it.y + r);
    A.c->rc[0][p] = 0u, A.c->rc[1][p] = 0u;
  }
}

// down unit: item j, column tiles t0 … t0 + NM − 1 (k_dn_dec's tiles t0 % 16 … of block t0 / 16)
template <int K2, bool IL, int NM>
__device__ __forceinline__ void dn_unit(const Args& A, int j, int t0, int lane, unsigned& nx) {
  using TL = Tile<K2>;
  constexpr int G = kG / NM;
  constexpr size_t kS = size_t(kNtD) * TL::kW;
  const int4 it = __ldcg(A.a.items + j);
  const int e = it.x, g = lane >> 2, t = lane & 3;
  const uint32_t* wt = A.a.W.td + size_t(e) * moe_td_words(K2) + size_t(t0 & ~1) * TL::kW;  // the pair of tile t0
  const int m0 = t0 & 1;
  uint32_t wn[G][NM], an[G][4];
#pragma unroll
  for (int i = 0; i < G; ++i)
    load_tiles<K2, IL, NM>(wt + i * kS, m0, lane, wn[i]);  // weights: no wait needed
  const int r0 = g < it.z ? __ldcg(A.a.members + it.y + g) : -1;
  const int r1 = g + 8 < it.z ? __ldcg(A.a.members + it.y + g + 8) : -1;
  if (ld_rlx(&A.c->it[j]) < 6) {  // the item's xd not complete yet: its weight lines into L2 meanwhile
    const uint32_t* w0 = A.a.W.td + size_t(e) * moe_td_words(K2) + size_t(t0) * TL::kW;
    for (int kt = lane; kt < kKtD; kt += 32)
#pragma unroll
      for (int n = 0; n < NM; ++n) pf_l2(w0 + kt * kS + n * TL::kW);
  }
  wait_until([&] { return ld_rlx(&A.c->it[j]) >= 6; }, 500);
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
  float acc[NM][2][4] = {};
  for (int k0 = 0; k0 < kKtD; k0 += G) {
    uint32_t wc[G][NM], ac[G][4];
#pragma unroll
    for (int i = 0; i < G; ++i) {
#pragma unroll
      for (int n = 0; n < NM; ++n) wc[i][n] = wn[i][n];
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) ac[i][q4] = an[i][q4];
    }
    if (k0 + G < kKtD) {
#pragma unroll
      for (int i = 0; i < G; ++i)
        load_tiles<K2, IL, NM>(wt + (k0 + G + i) * kS, m0, lane, wn[i]);
      loadx(k0 + G);
    }
    if (k0 == kKtD - 2 * G && lane == 0) nx = atomicAdd(&A.c->q, 1u);
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
      for (int n = 0; n < NM; ++n) {
        uint32_t b0[2], b1[2];
        TL::dec(wc[i][n], lane, b0, b1);
        mma16816(acc[n][0], ac[i], b0);
        mma16816(acc[n][1], ac[i], b1);
      }
  }
#pragma unroll
  for (int n = 0; n < NM; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (t0 + n) * 16 + h * 8 + 2 * t;
      if (r0 >= 0) *reinterpret_cast<float2*>(A.sdn + size_t(r0) * kLatent + c) = make_float2(acc[n][h][0], acc[n][h][1]);
      if (r1 >= 0) *reinterpret_cast<float2*>(A.sdn + size_t(r1) * kLatent + c) = make_float2(acc[n][h][2], acc[n][h][3]);
    }
  const int b = t0 >> 3;
  if (ticket(&A.c->dn[j * 12 + b], lane) != 8 / NM - 1) return;
  __threadfence();  // the block's last unit: dn_finish on the stored sums → o
  if (lane == 0) A.c->dn[j * 12 + b] = 0u;
  const half* svd = A.a.W.svh_d + size_t(e) * kLatent + b * 128;
  for (int r = 0; r < it.z; ++r) {
    const int p = __ldcg(A.a.members + it.y + r);
    float v[4];
    ldcg4(A.sdn + size_t(p) * kLatent + b * 128 + 4 * lane, v);
    dn_finish(v, lane, svd, A.a.wts[p], A.a.o + size_t(p) * kLatent + b * 128);
  }
  // each row's slot done for (token, block); the token's last valid slot runs k_comb's sum of that block
  for (int r = 0; r < it.z; ++r) {
    const int p = __ldcg(A.a.members + it.y + r), tok = p / kTopK;
    const unsigned vm = __ballot_sync(0xffffffffu, lane < kTopK && valid_e(A.ids[tok * kTopK + lane]));
    if (ticket(&A.c->cb[tok * 12 + b], lane) != unsigned(__popc(vm)) - 1) continue;
    __threadfence();
    if (lane == 0) A.c->cb[tok * 12 + b] = 0u;
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < kTopK; ++k) {
      if (!((vm >> k) & 1u)) continue;
      float v[4];
      ldcg4(A.a.o + size_t(tok * kTopK + k) * kLatent + b * 128 + 4 * lane, v);
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) acc4[q4] = __fadd_rn(acc4[q4], v[q4]);
    }
    *reinterpret_cast<uint2*>(A.yl + size_t(tok) * kLatent + b * 128 + 4 * lane) = pack_b4(acc4);
  }
  // the item's last down block: its counter back to 0 (every down unit of it is past its wait)
  if (ticket(&A.c->it[j], lane) == 6 + 12 - 1 && lane == 0) A.c->it[j] = 0u;
}

// NM = 1: units of one 16-column tile of one matrix; NM = 2: gate + up of a tile, two down tiles (half the units)
template <int K2, bool IL, int NM>
__global__ void __launch_bounds__(kThreads, kMinB) k_dq(const Args A) {
  constexpr unsigned kGU = 2 * kNtGU / NM, kD = kNtD / NM;  // units an item
  const int lane = threadIdx.x & 31;
  const unsigned nr = kUnitsR * A.a.P;  // rotation units [0, nr), then gate/up [nr, ngu), down [ngu, n)
  unsigned ngu = 0, n = 0;
  bool known = false;  // the plan's ranges read (after `ready`)
  unsigned u = 0;
  if (lane == 0) u = atomicAdd(&A.c->q, 1u);
  u = __shfl_sync(0xffffffffu, u, 0);
  for (;;) {
    unsigned nx = 0;
    if (u < nr) {
      if (lane == 0) nx = atomicAdd(&A.c->q, 1u);
      rot_unit(A, u / kUnitsR, (u / 2) % 2, u % 2, lane);
    } else {
      if (!known) {
        wait_until([&] { return ld_rlx(&A.c->ready) != 0u; }, 500);
        const unsigned nit = __ldcg(A.info);
        ngu = nr + nit * kGU, n = ngu + nit * kD, known = true;
      }
      if (u >= n) break;
      if (u < ngu) {
        const unsigned r = (u - nr) % kGU;
        gu_unit<K2, IL, NM>(A, (u - nr) / kGU, NM == 1 ? r % 2 : 0, NM == 1 ? r / 2 : r, lane, nx);
      } else {
        dn_unit<K2, IL, NM>(A, (u - ngu) / kD, NM * ((u - ngu) % kD), lane, nx);
      }
    }
    u = __shfl_sync(0xffffffffu, nx, 0);
  }
  pdl_launch();
}

inline int sms() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  }
  return n;
}

template <int K2, bool IL = false>
void run(const Args& A, cudaStream_t s) {
  k_prep<K2><<<1, kChunk, 0, s>>>(A);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{dim3(sms() * kMinB), dim3(kThreads), 0, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dq<K2, IL, kNM>, A));
}

}  // namespace p410
