// dhead.cu — the DFly draft head (contract: dhead.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

#include "core/comm.h"
#include "core/log.h"
#include "kernels/dhead/dhead.h"
#include "kernels/exl3/exl3.h"

namespace hy4 {
namespace {

constexpr int kWarps = 8, kT = kWarps * 32;
constexpr int kChunks = kHidden / (32 * 16);  // 16-byte loads a lane a token row (6)
static_assert(kHidden == kChunks * 32 * 16 && kDhGroup == 16 * 16, "a lane's 16 bytes sit in one k group");

__device__ __forceinline__ uint64_t key_of(float l, int t) {
  uint32_t u = __float_as_uint(l);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (uint64_t(u) << 32) | uint64_t(0xffffffffu - uint32_t(t));
}

// LG (P252): each token's logit to lg[b · ldl + j] (j: its index in list) instead of the CTA's max key
template <bool LG>
__global__ void __launch_bounds__(kT) k_part(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                             const int* __restrict__ list, int n, const bf16* __restrict__ x, int B,
                                             int ldx, uint64_t* __restrict__ part, float* __restrict__ lg, int ldl) {
  extern __shared__ __align__(16) uint8_t sm[];
  uint32_t* xs = reinterpret_cast<uint32_t*>(sm);  // [B][kHidden / 2] bf16 pairs
  constexpr int kV = kHidden / 8;                  // int4 a row
  for (int i = threadIdx.x; i < B * kV; i += kT) {
    const int b = i / kV, c = i - b * kV;
    reinterpret_cast<int4*>(xs)[i] = *reinterpret_cast<const int4*>(x + size_t(b) * ldx + c * 8);
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint64_t best[kDhRows];
#pragma unroll
  for (int b = 0; b < kDhRows; b++) best[b] = 0;
  const int per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = min(n, lo + per);
  for (int j = lo + warp; j < hi; j += kWarps) {
    const int t = list[j];
    const int4* p = reinterpret_cast<const int4*>(q + size_t(t) * kHidden);
    int4 w[kChunks];
    float s[kChunks];
#pragma unroll
    for (int i = 0; i < kChunks; i++) w[i] = __ldg(p + i * 32 + lane);
#pragma unroll
    for (int i = 0; i < kChunks; i++) s[i] = __ldg(sc + size_t(t) * kDhGroups + i * 2 + (lane >> 4));
    float acc[kDhRows];
#pragma unroll
    for (int b = 0; b < kDhRows; b++) acc[b] = 0.f;
#pragma unroll
    for (int i = 0; i < kChunks; i++) {
      const uint32_t wu[4] = {uint32_t(w[i].x), uint32_t(w[i].y), uint32_t(w[i].z), uint32_t(w[i].w)};
      float wf[16];
#pragma unroll
      for (int e = 0; e < 16; e++) wf[e] = float(int8_t(wu[e >> 2] >> (8 * (e & 3))));
      const int k2 = (i * 32 + lane) * 8;  // bf16 pairs offset of this lane's 16 k
#pragma unroll
      for (int b = 0; b < kDhRows; b++) {
        if (b < B) {
          const int4* xp = reinterpret_cast<const int4*>(xs + b * (kHidden / 2) + k2);
          const int4 a0 = xp[0], a1 = xp[1];
          const uint32_t xu[8] = {uint32_t(a0.x), uint32_t(a0.y), uint32_t(a0.z), uint32_t(a0.w),
                                  uint32_t(a1.x), uint32_t(a1.y), uint32_t(a1.z), uint32_t(a1.w)};
          float d = 0.f;
#pragma unroll
          for (int e = 0; e < 8; e++) {
            d = fmaf(__uint_as_float(xu[e] << 16), wf[2 * e], d);
            d = fmaf(__uint_as_float(xu[e] & 0xffff0000u), wf[2 * e + 1], d);
          }
          acc[b] = fmaf(s[i], d, acc[b]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < kDhRows; b++) {
      if (b < B) {
        float v = acc[b];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);  // (pairs commute: every lane the same)
        if (LG) {
          if (lane == 0) lg[size_t(b) * ldl + j] = v;
        } else {
          best[b] = max(best[b], key_of(v, t));
        }
      }
    }
  }
  if (LG) return;
  __syncthreads();  // xs done: its bytes take the warps' keys
  uint64_t* ks = reinterpret_cast<uint64_t*>(sm);
  if (lane == 0)
#pragma unroll
    for (int b = 0; b < kDhRows; b++)
      if (b < B) ks[warp * kDhRows + b] = best[b];
  __syncthreads();
  if (threadIdx.x < B) {
    uint64_t m = 0;
    for (int v = 0; v < kWarps; v++) m = max(m, ks[v * kDhRows + threadIdx.x]);
    part[size_t(threadIdx.x) * gridDim.x + blockIdx.x] = m;
  }
}

// P252: out[b][v] = pos[v] ≥ 0 ? both[b][pos[v]] : −inf
__global__ void k_qfill(const float* __restrict__ both, int ldb, const int* __restrict__ pos, int V,
                        float* __restrict__ out) {
  const int b = blockIdx.y;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x) {
    const int j = pos[v];
    out[size_t(b) * V + v] = j >= 0 ? both[size_t(b) * ldb + j] : -INFINITY;
  }
}

__global__ void k_pick(const uint64_t* __restrict__ both, int w, int* __restrict__ out) {
  const uint64_t* r = both + size_t(blockIdx.x) * w;
  uint64_t m = 0;
  for (int i = threadIdx.x; i < w; i += 32) m = max(m, r[i]);
  for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (threadIdx.x == 0) out[blockIdx.x] = m ? int(0xffffffffu - uint32_t(m)) : 0;
}

__global__ void k_quant(const float* __restrict__ w, int N, int g, int tok0, int8_t* __restrict__ q,
                        float* __restrict__ sc) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float a = 0.f;
  for (int i = 0; i < kDhGroup; i++) a = fmaxf(a, fabsf(w[size_t(i) * N + n]));
  const float s = __fdiv_rn(a, 127.f);
  sc[size_t(tok0 + n) * kDhGroups + g] = s;
  int4* d = reinterpret_cast<int4*>(q + size_t(tok0 + n) * kHidden + g * kDhGroup);
  for (int i = 0; i < kDhGroup; i += 16) {
    uint32_t u[4] = {0, 0, 0, 0};
    for (int e = 0; e < 16; e++) {
      const float v = s > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(__fdiv_rn(w[size_t(i + e) * N + n], s)))) : 0.f;
      u[e >> 2] |= uint32_t(uint8_t(int8_t(v))) << (8 * (e & 3));
    }
    d[i / 16] = make_int4(int(u[0]), int(u[1]), int(u[2]), int(u[3]));
  }
}

}  // namespace

int dhead_ctas() {
  static int n = 0;
  if (!n) {
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    n = 2 * std::max(sms, 1);
  }
  return n;
}

void dhead_quant(const float* w, int N, int g, int tok0, int8_t* q, float* sc, cudaStream_t s) {
  if (N <= 0) return;
  k_quant<<<cdiv(N, 256), 256, 0, s>>>(w, N, g, tok0, q, sc);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_part(const int8_t* q, const float* sc, const int* list, int n, const bf16* x, int B, int ldx,
                uint64_t* part, cudaStream_t s) {
  if (ldx % 8 || reinterpret_cast<uintptr_t>(x) % 16) qlog::fail("dhead", "x: ld %d, address not 16-byte aligned", ldx);
  const int G = dhead_ctas();
  for (int b0 = 0; b0 < B; b0 += kDhRows) {
    const int nb = std::min(kDhRows, B - b0);
    const size_t smem = std::max<size_t>(size_t(nb) * kHidden * 2, size_t(kWarps) * kDhRows * 8);
    k_part<false><<<G, kT, smem, s>>>(q, sc, list, n, x + size_t(b0) * ldx, nb, ldx, part + size_t(b0) * G, nullptr,
                                      0);
    CUDA_CHECK(cudaGetLastError());
  }
}

void dhead_logits(const int8_t* q, const float* sc, const int* list, int n, const bf16* x, int B, int ldx, float* lg,
                  int ldl, cudaStream_t s) {
  if (ldx % 8 || reinterpret_cast<uintptr_t>(x) % 16) qlog::fail("dhead", "x: ld %d, address not 16-byte aligned", ldx);
  const int G = dhead_ctas();
  for (int b0 = 0; b0 < B; b0 += kDhRows) {
    const int nb = std::min(kDhRows, B - b0);
    const size_t smem = std::max<size_t>(size_t(nb) * kHidden * 2, size_t(kWarps) * kDhRows * 8);
    k_part<true><<<G, kT, smem, s>>>(q, sc, list, n, x + size_t(b0) * ldx, nb, ldx, nullptr, lg + size_t(b0) * ldl,
                                     ldl);
    CUDA_CHECK(cudaGetLastError());
  }
}

void dhead_qfill(const float* both, int ldb, const int* pos, int B, float* out, cudaStream_t s) {
  if (B <= 0) return;
  k_qfill<<<dim3(64, B), 256, 0, s>>>(both, ldb, pos, kVocab, out);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_pick(const uint64_t* both, int B, int w, int* out, cudaStream_t s) {
  if (B <= 0) return;
  k_pick<<<B, 32, 0, s>>>(both, w, out);
  CUDA_CHECK(cudaGetLastError());
}

// ---- P250 prob_draft: a drafting step's q rows into the slots' rows ---------------------------------------------------
namespace {
__global__ void k_qrows(const float4* __restrict__ lg, int V4, const int* __restrict__ slot, int step,
                        float4* __restrict__ qs) {
  const int b = blockIdx.y;
  const float4* src = lg + size_t(b) * V4;
  float4* dst = qs + (size_t(slot[b]) * kDflyLayers + step) * V4;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V4; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
}  // namespace

void dhead_qrows(const float* lg, int B, int V, const int* slot, int step, float* qs, cudaStream_t s) {
  if (B <= 0) return;
  if (V % 4) qlog::fail("dhead", "qrows: V %d (multiple of 4)", V);
  k_qrows<<<dim3(32, B), 256, 0, s>>>(reinterpret_cast<const float4*>(lg), V / 4, slot, step,
                                      reinterpret_cast<float4*>(qs));
  CUDA_CHECK(cudaGetLastError());
}

// ---- DraftHead ------------------------------------------------------------------------------------------------------
namespace {
constexpr float kPromptW = 0.2f;          // exllamav3 prompt_weight
constexpr long kRebuild = 128, kDecay = 8192;  // exllamav3 rebuild_interval, decay_tokens
constexpr double kEma = 512;              // exllamav3 _MISS_EMA_TOKENS
constexpr int kFirstSpecial = 120000, kLastSpecial = 120043;  // the template's special tokens (… </arg_value>)
int sub_size() {
  const char* e = std::getenv("HY4_DFLY_SUB");
  const int v = e && *e ? std::atoi(e) : 32768;
  return std::max(1024, std::min(v, kVocab));
}
double sub_miss_max() {
  const char* e = std::getenv("HY4_DFLY_SUB_MISS");
  return e && *e ? std::atof(e) : 0.05;
}
}  // namespace

DraftHead::~DraftHead() {
  for (void* p : {static_cast<void*>(q_), static_cast<void*>(sc_), static_cast<void*>(list_),
                  static_cast<void*>(part_), static_cast<void*>(both_), static_cast<void*>(lc_),
                  static_cast<void*>(lb_), static_cast<void*>(pos_)})
    if (p) cudaFree(p);
}

void DraftHead::build(const Exl3Mat& lm, Comm& comm, int rank, int rows, cudaStream_t s) {
  if (built_) return;
  if (lm.in != kHidden || lm.out != kVocabHalf) qlog::fail("dhead", "lm_head %d × %d a rank", lm.in, lm.out);
  comm_ = &comm, rank_ = rank, rows_ = std::max(rows, 1);
  const int G = dhead_ctas();
  CUDA_CHECK(cudaMalloc(&q_, size_t(kVocab) * kHidden));
  CUDA_CHECK(cudaMalloc(&sc_, size_t(kVocab) * kDhGroups * 4));
  CUDA_CHECK(cudaMalloc(&list_, size_t(kVocab) * 4));
  CUDA_CHECK(cudaMalloc(&part_, size_t(rows_) * G * 8));
  CUDA_CHECK(cudaMalloc(&both_, size_t(rows_) * 2 * G * 8));
  constexpr int kH = (kVocab + 1) / 2;  // (P252) a rank's list half at most
  CUDA_CHECK(cudaMalloc(&lc_, size_t(rows_) * kH * 4));
  CUDA_CHECK(cudaMalloc(&lb_, size_t(rows_) * 2 * kH * 4));
  CUDA_CHECK(cudaMalloc(&pos_, size_t(kVocab) * 4));
  // this rank's half: lm_head on the identity rows of each k group, quantized
  constexpr int kStage = 1024;  // rows a gather call
  float* w = nullptr;
  bf16* eye = nullptr;
  int8_t* sq = nullptr;
  float* ss = nullptr;
  CUDA_CHECK(cudaMalloc(&w, size_t(kDhGroup) * kVocabHalf * 4));
  CUDA_CHECK(cudaMalloc(&eye, size_t(kDhGroup) * kHidden * 2));
  CUDA_CHECK(cudaMalloc(&sq, size_t(kStage) * kHidden));
  CUDA_CHECK(cudaMalloc(&ss, size_t(kStage) * kDhGroups * 4));
  std::vector<uint16_t> e(size_t(kDhGroup) * kHidden);
  const int t0 = rank * kVocabHalf;
  for (int g = 0; g < kDhGroups; g++) {
    std::fill(e.begin(), e.end(), uint16_t(0));
    for (int i = 0; i < kDhGroup; i++) e[size_t(i) * kHidden + g * kDhGroup + i] = 0x3f80;  // bf16 1.0
    CUDA_CHECK(cudaMemcpyAsync(eye, e.data(), e.size() * 2, cudaMemcpyHostToDevice, s));
    exl3_linear(lm, eye, kDhGroup, kHidden, w, s, nullptr);
    dhead_quant(w, kVocabHalf, g, t0, q_, sc_, s);
    CUDA_CHECK(cudaStreamSynchronize(s));  // (e is reused)
  }
  // both halves on both ranks
  for (int r0 = 0; r0 < kVocabHalf; r0 += kStage) {
    const int m = std::min(kStage, kVocabHalf - r0);
    CUDA_CHECK(cudaMemcpyAsync(sq, q_ + size_t(t0 + r0) * kHidden, size_t(m) * kHidden, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ss, sc_ + size_t(t0 + r0) * kDhGroups, size_t(m) * kDhGroups * 4,
                               cudaMemcpyDeviceToDevice, s));
    const AgPiece p[2] = {
        {sq, q_ + size_t(r0) * kHidden, kHidden, kHidden, 0, (long long)kVocabHalf * kHidden, kHidden},
        {ss, sc_ + size_t(r0) * kDhGroups, kDhGroups * 4, kDhGroups * 4, 0, (long long)kVocabHalf * kDhGroups * 4,
         kDhGroups * 4}};
    comm.all_gather_rows(p, 2, m, s);
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  for (void* p : {static_cast<void*>(w), static_cast<void*>(eye), static_cast<void*>(sq), static_cast<void*>(ss)})
    cudaFree(p);
  built_ = true;
  start();
  qlog::ok("dhead", "rank%d · draft head int8 [%d][%d] (%.0f MiB) · lists of S = %d (HY4_DFLY_SUB) · guard %.3f", rank,
           kVocab, kHidden, (double(kVocab) * kHidden + double(kVocab) * kDhGroups * 4) / (1 << 20), sub_size(),
           sub_miss_max());
}

void DraftHead::start() {
  cnt_.assign(kVocab, 0.f), mem_.assign(kVocab, 0), lst_.clear();
  dirty_ = mode_ = true, n_ = 0, S_ = sub_size(), since_ = since_decay_ = 0, miss_ = 0;
  looks_ = misses_ = rebuilds_ = sub_ = full_ = 0;
}

void DraftHead::state(bool on) {
  if (on && built_ && (!was_on_ || sub_size() != S_)) start();
  was_on_ = on;
}

void DraftHead::prompt(const std::vector<int>& toks) {
  if (!built_) return;
  for (int t : toks)
    if (t >= 0 && t < kVocab) cnt_[t] += kPromptW;
  dirty_ = true;
}

void DraftHead::emitted(const std::vector<int>& toks) {
  if (!built_) return;
  const double keep = std::exp(-1.0 / kEma);
  for (int t : toks) {
    if (t < 0 || t >= kVocab) continue;
    const bool m = !mem_[t];
    looks_++, misses_ += m;
    miss_ = miss_ * keep + (m ? 1.0 - keep : 0.0);
    cnt_[t] += 1.f;
  }
  since_ += long(toks.size()), since_decay_ += long(toks.size());
  if (since_decay_ >= kDecay) {
    for (float& c : cnt_) c *= 0.5f;
    since_decay_ = 0;
  }
  if (since_ >= kRebuild) dirty_ = true;
}

void DraftHead::rebuild(cudaStream_t s) {
  const int S = S_;
  std::vector<float> sc(kVocab);
  for (int t = 0; t < kVocab; t++)
    sc[t] = cnt_[t] + (t < kFirstSpecial ? 1e-3f * (1.f - float(t) / kFirstSpecial) : t <= kLastSpecial ? 1e9f : 0.f);
  std::vector<int> id(kVocab);
  std::iota(id.begin(), id.end(), 0);
  std::nth_element(id.begin(), id.begin() + S, id.end(),
                   [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
  id.resize(S);
  std::sort(id.begin(), id.end());
  CUDA_CHECK(cudaStreamSynchronize(s));  // (the last upload read lst_)
  lst_.swap(id), n_ = S;
  std::fill(mem_.begin(), mem_.end(), 0);
  for (int t : lst_) mem_[t] = 1;
  CUDA_CHECK(cudaMemcpyAsync(list_, lst_.data(), size_t(n_) * 4, cudaMemcpyHostToDevice, s));
  pos_h_.assign(kVocab, -1);  // (P252) token → list index
  for (int j = 0; j < n_; j++) pos_h_[lst_[j]] = j;
  CUDA_CHECK(cudaMemcpyAsync(pos_, pos_h_.data(), size_t(kVocab) * 4, cudaMemcpyHostToDevice, s));
  dirty_ = false, since_ = 0, rebuilds_++;
}

bool DraftHead::use(cudaStream_t s) {
  if (!built_) return false;
  if (dirty_) rebuild(s);
  const double mx = sub_miss_max();
  if (mode_ && miss_ > mx) mode_ = false;
  else if (!mode_ && miss_ < 0.8 * mx) mode_ = true;
  (mode_ ? sub_ : full_)++;
  return mode_;
}

void DraftHead::argmax(const bf16* x, int B, int ldx, int* out, cudaStream_t s) {
  if (B > rows_) qlog::fail("dhead", "%d rows > %d", B, rows_);
  const int G = dhead_ctas(), h = (n_ + 1) / 2;
  dhead_part(q_, sc_, list_ + (rank_ ? h : 0), rank_ ? n_ - h : h, x, B, ldx, part_, s);
  const AgPiece p{part_, both_, (long long)G * 8, (long long)G * 16, 0, (long long)G * 8, G * 8};
  comm_->all_gather_rows(&p, 1, B, s);
  dhead_pick(both_, B, 2 * G, out, s);
}

void DraftHead::logits(const bf16* x, int B, int ldx, float* out, cudaStream_t s) {
  if (B > rows_) qlog::fail("dhead", "%d rows > %d", B, rows_);
  const int h = (n_ + 1) / 2;
  dhead_logits(q_, sc_, list_ + (rank_ ? h : 0), rank_ ? n_ - h : h, x, B, ldx, lc_, h, s);
  const AgPiece p{lc_, lb_, (long long)h * 4, (long long)h * 8, 0, (long long)h * 4, h * 4};
  comm_->all_gather_rows(&p, 1, B, s);
  dhead_qfill(lb_, 2 * h, pos_, B, out, s);
}

std::string DraftHead::stats(bool reset) {
  char b[256];
  std::snprintf(b, sizeof b, "S %d · %ld rebuilds · emitted %ld, outside the list %ld (%.4f; EMA %.4f) · drafts by "
                "list %ld / full head %ld", n_, rebuilds_, looks_, misses_, looks_ ? double(misses_) / looks_ : 0.0,
                miss_, sub_, full_);
  if (reset) looks_ = misses_ = sub_ = full_ = 0;
  return b;
}

}  // namespace hy4
