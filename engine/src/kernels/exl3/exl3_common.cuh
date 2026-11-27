// exl3_common.cuh — device helpers of the EXL3 linear kernels (exl3.cu, exl3_tiled.cuh): MMA, the 128-point
// Walsh–Hadamard butterflies, the input rotation and the output transform. Every product is __fmul_rn (never
// contracted into an FMA), so each step rounds exactly where tools/ref/exl3_ref.py does.
// fwht128 / rotation / finish after TensorFold zig/kernels/cuda/exl3_decode.cuh, exl3_linear.cu (@73acccd,
// Apache-2.0), themselves after ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp) quant/hadamard_inner.cuh.
#pragma once
#include "core/common.h"
#include "kernels/exl3/exl3_dq.cuh"

namespace hy4::exl3 {

constexpr float kHad = 0.088388347648f;  // 1/√128 as the reference writes it (same fp32 as 1/sqrt(128))
enum Out : int { kF32 = 0, kBF16 = 1, kAcc = 2 };

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Weight stream: read once, no L1 allocation
__device__ __forceinline__ uint32_t ldw(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Unnormalized WHT of 128 fp32 values held 4 a lane (lane l: elements 4l..4l+3): strides 1, 2 in-lane, then 4 … 64
// across lanes (xor 1 … 16). Element i with stride bit clear gets lo + hi, set gets lo − hi (the reference's order).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
  const float a = __fadd_rn(v[0], v[1]), b = __fsub_rn(v[0], v[1]), c = __fadd_rn(v[2], v[3]), d = __fsub_rn(v[2], v[3]);
  v[0] = __fadd_rn(a, c);
  v[1] = __fadd_rn(b, d);
  v[2] = __fsub_rn(a, c);
  v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? __fsub_rn(o, v[j]) : __fadd_rn(v[j], o);
    }
  }
}

// Coalesced tile load for a warp streaming tiles from global memory: the tile's 8K words are read once as VW-word
// vectors (lanes 0 .. 8K/VW − 1), then each lane collects its lane_words<K>() words (exl3_dq.cuh lane_start) by shuffles.
template <int K>
struct Vec {
  static constexpr int VW = K == 4 ? 1 : 2, ACT = 8 * K / VW;  // words a lane loads, lanes that load
};
template <int K>
__device__ __forceinline__ void tile_vload(const uint32_t* tile, int lane, uint32_t (&r)[Vec<K>::VW]) {
  if constexpr (Vec<K>::VW == 2) {
    uint32_t a = 0u, b = 0u;
    if (Vec<K>::ACT == 32 || lane < Vec<K>::ACT)
      asm("ld.global.nc.L1::no_allocate.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "l"(tile + 2 * lane));
    r[0] = a, r[1] = b;
  } else {
    r[0] = ldw(tile + lane);
  }
}
template <int K>
__device__ __forceinline__ void tile_words(const uint32_t (&r)[Vec<K>::VW], int lane, uint32_t (&w)[lane_words<K>()]) {
  if constexpr (K == 8) {  // lane L needs words 2L − 1, 2L, 2L + 1
    w[0] = __shfl_sync(0xffffffffu, r[1], (lane + 31) & 31), w[1] = r[0], w[2] = r[1];
  } else if constexpr (K == 5 || K == 7) {  // words word … word + 2 lie in the pairs of lanes word/2 and word/2 + 1
    int word, off;
    lane_start<K>(lane, word, off);
    const int p0 = word >> 1, p1 = (p0 + 1) % (4 * K);
    const uint32_t a0 = __shfl_sync(0xffffffffu, r[0], p0), b0 = __shfl_sync(0xffffffffu, r[1], p0);
    const uint32_t a1 = __shfl_sync(0xffffffffu, r[0], p1), b1 = __shfl_sync(0xffffffffu, r[1], p1);
    const bool odd = word & 1;
    w[0] = odd ? b0 : a0, w[1] = odd ? a1 : b0, w[2] = odd ? b1 : a1;
  } else {
    constexpr int VW = Vec<K>::VW;
    int word, off;
    lane_start<K>(lane, word, off);
#pragma unroll
    for (int q = 0; q < lane_words<K>(); ++q) {
      const int wi = (word + q) % (8 * K), src = wi / VW;
      const uint32_t a = __shfl_sync(0xffffffffu, r[0], src);
      if constexpr (VW == 2) {
        const uint32_t b = __shfl_sync(0xffffffffu, r[VW - 1], src);
        w[q] = (wi & 1) ? b : a;
      } else {
        w[q] = a;
      }
    }
  }
}

__device__ __forceinline__ void load4(const bf16* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
__device__ __forceinline__ void load4(const float* p, float (&v)[4]) {
  const float4 u = *reinterpret_cast<const float4*>(p);
  v[0] = u.x, v[1] = u.y, v[2] = u.z, v[3] = u.w;
}
__device__ __forceinline__ void load4(const half* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}

// xh of one row's 128-block k0..k0+127, this lane's 4 values (k0 + 4 lane ..): fp16(H(x·suh)·kHad) as two half2
// (elements 0,1 | 2,3)
template <class XT>
__device__ __forceinline__ void rot128(const XT* xrow, const half* suh, int k0, int lane, uint32_t (&h)[2]) {
  float v[4], s[4];
  load4(xrow + k0 + 4 * lane, v);
  load4(suh + k0 + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  h[0] = *reinterpret_cast<const uint32_t*>(&a);
  h[1] = *reinterpret_cast<const uint32_t*>(&b);
}

// Output transform of one row's 128 columns (4 a lane, columns col + 0..3): H · kHad · svh, then the store mode
template <int OUT>
__device__ __forceinline__ void finish_store(float (&v)[4], int lane, const half* svh, int col, void* y, size_t at) {
  fwht128(v, lane);
  float sv[4];
  load4(svh + col, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), sv[j]);
  if constexpr (OUT == kF32) {
    *reinterpret_cast<float4*>(static_cast<float*>(y) + at) = make_float4(v[0], v[1], v[2], v[3]);
  } else if constexpr (OUT == kAcc) {
    float4* p = reinterpret_cast<float4*>(static_cast<float*>(y) + at);
    float4 o = *p;
    o.x = __fadd_rn(o.x, v[0]), o.y = __fadd_rn(o.y, v[1]), o.z = __fadd_rn(o.z, v[2]), o.w = __fadd_rn(o.w, v[3]);
    *p = o;
  } else {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(static_cast<bf16*>(y) + at) = u;
  }
}

}  // namespace hy4::exl3
