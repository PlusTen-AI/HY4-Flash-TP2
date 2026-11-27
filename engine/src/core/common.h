// common.h — shared types and constants for the Hy4 flash engine (GB10, sm_121a, TP=2). Math: docs/model.md.
//
// Weight formats in the checkpoint (turboderp/Hy4-flash-exl3 sc_4.00bpw):
//   EXL3   : every large linear — trellis int16 [in/16, out/16, 16K] (K = 4 experts, 6 dense FFN / lm_head / DFly MLP,
//            8 attention / shared / latent / indexer q / DFly attention) + suh fp16 [in] + svh fp16 [out], mul1 codebook.
//            Decoded weights W' are fp16 values, so the MMA is f16 × f16 → fp32 with the rotated activation
//            xh = fp16(H128(x · suh) / √128) — the one format-imposed rounding point (docs/model.md).
//   ring   : token embedding (K 6, 256-wide rotated groups) and Engram tables (K 8, 96-wide rows + head bias).
//   fp16   : kv_b_proj, router gate, indexer token_key / head_weight projections, Engram projections and norms
//            (converted from the bf16 original). Products with them are exact: the weight is split into two bf16 parts
//            (hi + lo, exact) for bf16 MMAs, or run in fp32.
//   fp32   : iHC mixers, sinks, IndexPool pooling weights, router bias. bf16: norms.
// Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace hy4 {

using bf16 = __nv_bfloat16;

// ---- model constants (config.json text_config; checked against the config at load) --------------------------------
constexpr int kHidden = 3072, kLayers = 42, kStreams = 4, kHcDim = kStreams * kHidden, kHcMix = 8;
constexpr int kVocab = 120832, kVocabHalf = 60416;
constexpr int kBos = 120000, kEos = 120025, kPad = 120002, kMask = 120009;
// MLA (both kinds): q_lora 1024, kv_lora 512 + rope 64 (cache row 576), qk 192 nope + 64 rope, v 256
constexpr int kQLora = 1024, kKvLora = 512, kRope = 64, kKvRow = kKvLora + kRope, kNope = 192, kQkDim = 256, kVDim = 256;
constexpr int kDsaHeads = 32, kSwaHeads = 64, kWindow = 512;
constexpr float kDsaTheta = 1e7f, kSwaTheta = 1e4f;
// IndexPool (DSA layers): 16 heads × 128, groups of 4 tokens, 511 best complete groups + the own group (≤ 2048)
constexpr int kIdxHeads = 16, kIdxDim = 128, kIdxGroup = 4, kIdxGroups = 511, kIdxTop = 2048;
constexpr int kIdxKeyBytes = 132;  // 128 e4m3 + fp32 power-of-two scale, per complete group
// FFN
constexpr int kDenseInter = 13824, kExperts = 512, kTopK = 16, kLatent = 1536, kExpInter = 1536, kSharedInter = 1536;
constexpr float kRouteScale = 3.998f, kSwigluLimit = 10.f;
constexpr float kEps = 1e-5f;            // every RMSNorm and the iHC statistics
constexpr float kEngramEps = 1.1920929e-07f;  // Engram norms: fp32 machine epsilon
// Engram: decoder layers 1, 11, 21, 31 (config ids 2, 12, 22, 32), 16 hash heads × 96 (bigram 0–7, trigram 8–15)
constexpr int kEngramHeads = 16, kEngramDim = 96;
inline bool is_engram(int i) { return i == 1 || i == 11 || i == 21 || i == 31; }
// DSA at layers 0, 1, 5, 9, …, 41 (swa_pattern 0); SWA elsewhere (checked against config at load)
inline bool is_dsa(int i) { return i < 2 || i % 4 == 1; }
// DFly2: 5 layers over target layers 25, 29, 33, 37, 41; block 6 = anchor + 5 drafts
constexpr int kDflyLayers = 5, kDflyBlock = 6, kDflyInter = 9216;
constexpr int kDflyTarget[kDflyLayers] = {25, 29, 33, 37, 41};

// ---- number formats (device) -------------------------------------------------------------------------------------
__host__ __device__ inline float e4m3_to_float(uint8_t b) {
#ifdef __CUDA_ARCH__
  __nv_fp8_e4m3 x;
  x.__x = b;
  return float(x);
#else
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = (e == 0) ? (m / 8.f) * (1.f / 64.f) : (1.f + m / 8.f) * float(1 << e) / 128.f;  // bias 7
  if (e == 15 && m == 7) v = __builtin_nanf("");
  return s ? -v : v;
#endif
}
__host__ __device__ inline float ue8m0_to_float(uint8_t s) {  // 2^(s-127)
#ifdef __CUDA_ARCH__
  return __int_as_float(s == 0 ? 0x00400000 : (int(s) << 23));
#else
  union { uint32_t u; float f; } c;
  c.u = s == 0 ? 0x00400000u : (uint32_t(s) << 23);
  return c.f;
#endif
}

// ---- small helpers -----------------------------------------------------------------------------------------------
__host__ __device__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

// A bf16 / fp8 weight matrix resident on one rank (kernels/linear, carried over from the reference engine).
struct WMat {
  enum Fmt : int { BF16 = 0, MXFP8 = 1, NVFP4 = 2 } fmt = BF16;
  int n = 0, k = 0;              // logical rows (outputs) × cols (inputs) on this rank
  const void* w = nullptr;
  const uint8_t* s = nullptr;
  float g = 1.f;
};

// An EXL3 linear resident on one rank (kernels/exl3): this rank's slice, cut on 128 boundaries (the Hadamard blocks).
struct Exl3Mat {
  int in = 0, out = 0, K = 0;            // this rank's input / output width, bits per weight
  const uint16_t* trellis = nullptr;     // [in/16, out/16, 16K] as stored
  const half* suh = nullptr;             // [in]
  const half* svh = nullptr;             // [out]
  bool strips = false;                   // trellis relaid as [out/128][in/16][8][16K] (exl3_to_strips, P181)
};

}  // namespace hy4
