// engram.cu — embedding, n-gram hash, Engram lookup + head norm, gated update (contract: engram.h).
#include "kernels/engram/engram.h"

#include "core/log.h"
#include "kernels/expert/fmt_exl3.cuh"

namespace hy4 {
namespace {

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float fold32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ void unpack8h(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 p = __half22float2(*reinterpret_cast<const half2*>(&w[i]));
    f[2 * i] = p.x, f[2 * i + 1] = p.y;
  }
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    w[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]))) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// ---- embedding: grid (T, 12), 256 threads (one per element of the group) ----
__global__ void __launch_bounds__(256) k_embed(const uint16_t* __restrict__ tr, const half* __restrict__ signs,
                                               const int* __restrict__ ids, bf16* __restrict__ R,
                                               half* __restrict__ e16) {
  const int t = blockIdx.x, g = blockIdx.y, i = threadIdx.x;
  __shared__ uint16_t w[98];  // scale + 96 words + 1 zero word (the last symbol's second byte)
  __shared__ float v[256];
  const uint16_t* row = tr + size_t(ids[t]) * kEmbedWords + g * 97;
  if (i < 97) w[i] = row[i];
  if (i == 97) w[97] = 0;
  __syncthreads();
  const uint8_t* b = reinterpret_cast<const uint8_t*>(w + 1);
  auto sym = [&](int j) -> uint32_t {
    const int bit = 6 * j, by = bit >> 3;
    return ((uint32_t(b[by]) | (uint32_t(b[by + 1]) << 8)) >> (bit & 7)) & 63u;
  };
  const uint32_t st = (sym(i) | (sym((i + 255) & 255) << 6) | (sym((i + 254) & 255) << 12)) & 0xffffu;
  const float scale = __half2float(__ushort_as_half(w[0]));
  v[i] = __fmul_rn(__half2float(exl3::mul1(st)), scale);
  for (int s = 1; s < 256; s <<= 1) {
    __syncthreads();
    const float lo = v[i & ~s], hi = v[i | s];
    const float nv = (i & s) ? __fsub_rn(lo, hi) : __fadd_rn(lo, hi);
    __syncthreads();
    v[i] = nv;
  }
  const float x = __fmul_rn(__fmul_rn(v[i], 0.0625f), __half2float(signs[g * 256 + i]));
  const half e = __float2half_rn(x);
  const bf16 o = __float2bfloat16_rn(__half2float(e));
  const size_t h = size_t(g) * 256 + i;
  if (e16) e16[size_t(t) * kHidden + h] = e;
#pragma unroll
  for (int j = 0; j < 4; j++) R[(size_t(t) * 4 + j) * kHidden + h] = o;
}

// ---- hash: one thread a (token, layer, column); the int64 modulo is the cost ----
__global__ void k_hash(const int* __restrict__ tm, const int64_t* __restrict__ par, int pad_c,
                       const int* __restrict__ ids, int T, const int* __restrict__ starts, int nreq,
                       const int* __restrict__ look, int* __restrict__ out) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= T * 64) return;
  const int t = gid >> 6, l = (gid >> 4) & 3, k = gid & 15;
  int lo = 0, hi = nreq - 1;  // last request with starts[r] <= t
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (starts[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  const int r = lo, i = t - starts[r];
  const int own = ids[t];
  int* dst = out + (size_t(l) * T + t) * 16 + k;
  if (own < 0 || own >= kVocab || own == kPad) {
    *dst = -1;
    return;
  }
  const int64_t* m = par + l * 3;
  const int ns = k < 8 ? 2 : 3;
  int64_t hsh = 0;
  bool blocked = false;
  for (int s = 0; s < ns; s++) {
    const int id = i - s >= 0 ? ids[t - s] : look[r * 2 + (s - i - 1)];
    blocked |= id < 0 || id >= kVocab;
    hsh ^= (blocked ? int64_t(pad_c) : int64_t(tm[id])) * m[s];
  }
  const int64_t p = par[12 + l * 16 + k];
  int64_t bk = hsh % p;
  if (bk < 0) bk += p;
  *dst = int(bk + par[76 + l * 16 + k]);
}

// ---- lookup + head norm: grid T, 8 warps (one head each) ----
__global__ void __launch_bounds__(256) k_lookup(const uint16_t* __restrict__ rows, int64_t row0, int64_t row1,
                                                const half* __restrict__ hb, const half* __restrict__ hn,
                                                const int* __restrict__ hashes, int rank, bf16* __restrict__ X,
                                                half* __restrict__ rows_out) {
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = rank * 8 + warp;
  __shared__ uint16_t sm[8][50];
  const int64_t bk = hashes[t * 16 + k];
  const bool found = bk >= row0 && bk < row1;
  if (found) {
    const uint16_t* src = rows + size_t(bk - row0) * kEngramWords;
    sm[warp][lane] = src[lane];
    if (lane + 32 < kEngramWords) sm[warp][lane + 32] = src[lane + 32];
  }
  __syncwarp();
  const uint8_t* b = reinterpret_cast<const uint8_t*>(&sm[warp][1]);
  const float scale = found ? __half2float(__ushort_as_half(sm[warp][0])) : 0.f;
  float x[3], sq = 0.f;
#pragma unroll
  for (int u = 0; u < 3; u++) {
    const int i = lane + 32 * u;
    x[u] = 0.f;
    if (found) {
      const uint32_t st = uint32_t(b[i]) | (uint32_t(b[(i + 95) % 96]) << 8);
      const float v = __fadd_rn(__fmul_rn(__half2float(exl3::mul1(st)), scale), __half2float(hb[k * 96 + i]));
      x[u] = __half2float(__float2half_rn(v));
    }
    if (rows_out) rows_out[(size_t(t) * 8 + warp) * 96 + i] = __float2half_rn(x[u]);
    sq = fmaf(x[u], x[u], sq);
  }
  sq = fold32(sq);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(sq, 96.f), kEngramEps));
#pragma unroll
  for (int u = 0; u < 3; u++) {
    const int i = lane + 32 * u;
    X[size_t(t) * kEngramRankK + warp * 96 + i] =
        __float2bfloat16_rn(__fmul_rn(__fmul_rn(x[u], r), __half2float(hn[k * 96 + i])));
  }
}

// ---- gated update: one 384-thread CTA a token ----
template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N], float (*red)[12]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int n = 0; n < N; n++) v[n] = fold32(v[n]);
  __syncthreads();  // red may still be read from the previous call
  if (lane == 0) {
#pragma unroll
    for (int n = 0; n < N; n++) red[n][warp] = v[n];
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < N; n++) {
    float s = red[n][0];
#pragma unroll
    for (int w = 1; w < 12; w++) s = __fadd_rn(s, red[n][w]);
    v[n] = s;
  }
}

__global__ void __launch_bounds__(384) k_update(const half* __restrict__ nk, const half* __restrict__ nq,
                                                const half* __restrict__ bs, const bf16* __restrict__ gamma,
                                                bf16* __restrict__ R, const bf16* __restrict__ P,
                                                const int* __restrict__ hashes) {
  const int t = blockIdx.x, h = threadIdx.x * 8;
  __shared__ float red[9][12];
  __shared__ int live_s;
  if (threadIdx.x == 0) {
    int l = 0;
    for (int k = 0; k < 16; k++) l |= hashes[t * 16 + k] >= 0;
    live_s = l;
  }
  const bf16* pt = P + size_t(t) * kEngramProjN;
  bf16* rt = R + size_t(t) * kHcDim;
  float v[8], k[4][8], q[4][8];
  unpack8(*reinterpret_cast<const uint4*>(pt + 4 * kHidden + h), v);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    unpack8(*reinterpret_cast<const uint4*>(pt + c * kHidden + h), k[c]);
    unpack8(*reinterpret_cast<const uint4*>(rt + c * kHidden + h), q[c]);
  }
  float ss[9];
#pragma unroll
  for (int n = 0; n < 9; n++) ss[n] = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
#pragma unroll
    for (int c = 0; c < 4; c++) {
      ss[c] = fmaf(k[c][e], k[c][e], ss[c]);
      ss[4 + c] = fmaf(q[c][e], q[c][e], ss[4 + c]);
    }
    ss[8] = fmaf(v[e], v[e], ss[8]);
  }
  block_sum<9>(ss, red);
  float rs[9];
#pragma unroll
  for (int n = 0; n < 9; n++) rs[n] = rsqrtf(__fadd_rn(__fdiv_rn(ss[n], float(kHidden)), kEngramEps));
  float d[4];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float wk[8], wq[8];
    unpack8h(*reinterpret_cast<const uint4*>(nk + c * kHidden + h), wk);
    unpack8h(*reinterpret_cast<const uint4*>(nq + c * kHidden + h), wq);
    d[c] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float kn = rbf(__fmul_rn(__fmul_rn(k[c][e], rs[c]), wk[e]));
      const float qn = rbf(__fmul_rn(__fmul_rn(q[c][e], rs[4 + c]), wq[e]));
      d[c] = __fadd_rn(d[c], rbf(__fmul_rn(kn, qn)));
    }
  }
  block_sum<4>(d, red);
  float gm[8];
  unpack8(*reinterpret_cast<const uint4*>(gamma + h), gm);
  const float inv = 0.018042195912175804f;  // fp32(1/√3072)
  const bool live = live_s;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float dot = rbf(d[c]);
    dot = rbf(__fmul_rn(dot, inv));
    const float mag = rbf(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float g = rbf(__fdiv_rn(1.f, __fadd_rn(1.f, expf(-__fmul_rn(sg, mag)))));
    float sc[8], o[8];
    unpack8h(*reinterpret_cast<const uint4*>(bs + c * kHidden + h), sc);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float sig = __fmul_rn(__fmul_rn(gm[e], v[e]), rs[8]);
      const float upd = rbf(__fmul_rn(__fadd_rn(g, sc[e]), sig));
      o[e] = live ? __fadd_rn(q[c][e], upd) : q[c][e];
    }
    *reinterpret_cast<uint4*>(rt + c * kHidden + h) = pack8(o);
  }
}

}  // namespace

void embed(const uint16_t* trellis, const half* signs, const int* ids, int T, bf16* R, half* e16, cudaStream_t s) {
  if (T <= 0) return;
  k_embed<<<dim3(T, 12), 256, 0, s>>>(trellis, signs, ids, R, e16);
  CUDA_CHECK(cudaGetLastError());
}

EngramHash engram_hash_make(const int32_t* lookup, const int64_t (*mult)[3], const int64_t (*prime)[16],
                            const int64_t (*off)[16]) {
  EngramHash h;
  int64_t par[12 + 64 + 64];
  for (int l = 0; l < 4; l++) {
    for (int i = 0; i < 3; i++) par[l * 3 + i] = mult[l][i];
    for (int k = 0; k < 16; k++) par[12 + l * 16 + k] = prime[l][k], par[76 + l * 16 + k] = off[l][k];
  }
  CUDA_CHECK(cudaMalloc(&h.token_map, sizeof(int) * kVocab));
  CUDA_CHECK(cudaMalloc(&h.par, sizeof par));
  CUDA_CHECK(cudaMemcpy(h.token_map, lookup, sizeof(int) * kVocab, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(h.par, par, sizeof par, cudaMemcpyHostToDevice));
  h.pad_c = lookup[kPad];
  return h;
}
void engram_hash_free(EngramHash& h) {
  cudaFree(h.token_map), cudaFree(h.par);
  h = EngramHash{};
}
void engram_hash(const EngramHash& h, const int* ids, int T, const int* starts, int nreq, const int* look, int* out,
                 cudaStream_t s) {
  if (T <= 0) return;
  k_hash<<<cdiv(T * 64, 256), 256, 0, s>>>(h.token_map, h.par, h.pad_c, ids, T, starts, nreq, look, out);
  CUDA_CHECK(cudaGetLastError());
}

void engram_lookup(const EngramTable& tab, const half* head_norm, const int* hashes, int rank, int T, bf16* X,
                   half* rows_out, cudaStream_t s) {
  if (T <= 0) return;
  k_lookup<<<T, 256, 0, s>>>(tab.rows, tab.row0, tab.row1, tab.head_bias, head_norm, hashes, rank, X, rows_out);
  CUDA_CHECK(cudaGetLastError());
}

EngramGate engram_gate_make(const uint16_t* nk, const uint16_t* nq, const uint16_t* bs, const uint16_t* gamma) {
  EngramGate g;
  const size_t n = size_t(4) * kHidden * 2;
  CUDA_CHECK(cudaMalloc(&g.nk, n));
  CUDA_CHECK(cudaMalloc(&g.nq, n));
  CUDA_CHECK(cudaMalloc(&g.bs, n));
  CUDA_CHECK(cudaMalloc(&g.gamma, kHidden * 2));
  CUDA_CHECK(cudaMemcpy(g.nk, nk, n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.nq, nq, n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.bs, bs, n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.gamma, gamma, kHidden * 2, cudaMemcpyHostToDevice));
  return g;
}
void engram_gate_free(EngramGate& g) {
  cudaFree(g.nk), cudaFree(g.nq), cudaFree(g.bs), cudaFree(g.gamma);
  g = EngramGate{};
}
void engram_update(const EngramGate& g, bf16* R, const bf16* P, const int* hashes, int T, cudaStream_t s) {
  if (T <= 0) return;
  k_update<<<T, 384, 0, s>>>(g.nk, g.nq, g.bs, g.gamma, R, P, hashes);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy4
