// p243_moe_route_topk.cuh — P243 moe_route_topk (included by moe.cu inside its anonymous namespace): decode / verify
// routing (T ≤ 32) as one launch. k_logits_dec's CTAs compute the logits exactly as the base; the CTA that finishes
// last (integer ticket after a device fence — the classic last-block pattern, no float atomics) runs k_topk's code for
// every token on the complete logits and resets the ticket. Same logits, same top-k code → the same ids and weights.
#pragma once

namespace p243 {

// k_topk's body for token t (one warp; ss: this warp's 512 floats)
__device__ __forceinline__ void topk_row(const float* __restrict__ logits, const float* __restrict__ bias, int t,
                                         int* __restrict__ ids, float* __restrict__ wts, float* ss, int lane) {
  uint64_t key[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int e = lane + 32 * j;
    const float l = __ldcg(logits + size_t(t) * kExperts + e), b = bias[e];
    float s = 0.f, sel = -INFINITY;
    if (isfinite(l) && isfinite(b)) {
      s = 0.5f * tanhf(0.5f * l) + 0.5f;
      sel = __fadd_rn(s, b);
      if (sel == 0.f) sel = 0.f;
    }
    ss[e] = s;
    key[j] = topk_key(sel, e);
  }
  __syncwarp();
  uint64_t mine = 0;
  for (int k = 0; k < kTopK; ++k) {
    uint64_t best = key[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) best = key[j] > best ? key[j] : best;
    uint64_t top = best;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xffffffffu, top, m);
      top = o > top ? o : top;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (key[j] == top) key[j] = 0;
    if (lane == k) mine = top;
  }
  const int e = 65535 - int(mine & 0xFFFF);
  const bool fin = lane < kTopK && uint32_t(mine >> 32) != topk_key(-INFINITY, 0) >> 32;
  const float s = fin ? ss[e] : 0.f;
  const unsigned fmask = __ballot_sync(0xffffffffu, fin);
  const float sum = cg::reduce(cg::tiled_partition<32>(cg::this_thread_block()), s, cg::plus<float>());
  if (lane < kTopK) {
    float out = 0.f;
    if (fmask == 0) out = 1.0f / float(kTopK);
    else if (fin) out = s * (kRouteScale / (sum + 1e-20f));
    ids[t * kTopK + lane] = e;
    wts[t * kTopK + lane] = out;
  }
  __syncwarp();  // ss reused by the warp's next token
}

template <int TT>
__global__ void __launch_bounds__(128) k_route_dec(const bf16* __restrict__ x, const half* __restrict__ wr, int T,
                                                   float* __restrict__ logits, const float* __restrict__ bias,
                                                   int* __restrict__ ids, float* __restrict__ wts,
                                                   unsigned* __restrict__ ticket) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  {  // k_logits_dec<TT>
    const int e = blockIdx.x * 4 + warp, t0 = blockIdx.y * TT;
    const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * kHidden) + lane;
    const uint4* xr[TT];
#pragma unroll
    for (int r = 0; r < TT; ++r) xr[r] = reinterpret_cast<const uint4*>(x + size_t(min(t0 + r, T - 1)) * kHidden) + lane;
    float acc[TT] = {};
    uint4 wv[kRI];
#pragma unroll
    for (int i = 0; i < kRI; ++i) wv[i] = ldg16(w + 32 * i);
#pragma unroll
    for (int i = 0; i < kRI; ++i) {
      float wf[8];
      cvt8(wv[i], wf, false);
#pragma unroll
      for (int r = 0; r < TT; ++r) {
        float xf[8];
        cvt8(xr[r][32 * i], xf, true);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < TT; ++r) {
      const float v = lane_tree(acc[r]);
      if (lane == 0 && t0 + r < T) logits[size_t(t0 + r) * kExperts + e] = v;
    }
  }
  __shared__ bool last;
  __shared__ float ss[4][kExperts];
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(ticket, 1u) == gridDim.x * gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int t = warp; t < T; t += 4) topk_row(logits, bias, t, ids, wts, ss[warp], lane);
  if (threadIdx.x == 0) *ticket = 0u;
}

inline void route(const bf16* x, const half* wr, int T, float* logits, const float* bias, int* ids, float* w,
                  unsigned* ticket, cudaStream_t s) {
  if (T == 1) k_route_dec<1><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, wr, T, logits, bias, ids, w, ticket);
  else if (T == 2) k_route_dec<2><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, wr, T, logits, bias, ids, w, ticket);
  else if (T <= 4) k_route_dec<4><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, wr, T, logits, bias, ids, w, ticket);
  else k_route_dec<8><<<dim3(kExperts / 4, cdiv(T, 8)), 128, 0, s>>>(x, wr, T, logits, bias, ids, w, ticket);
}

}  // namespace p243
