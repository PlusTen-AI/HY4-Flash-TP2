// p242_moe_rot_gu.cuh — P242 moe_rot_gu (included by moe.cu inside its anonymous namespace, after the base kernels):
// prefill (T > 32) gate/up without the rotation buffer. The base's k_rot writes xh = fp16(H128(xl · suh) · 2^-3.5)
// for every (pair, matrix) — 2 × 16 · T rows of 1536 fp16 (400 MB at T = 4096) that k_gu_pf then reads back from
// DRAM. Here the gate/up CTA rotates its 64 member rows itself, one 128-wide Hadamard block (one k chunk) at a time,
// straight from the bf16 latent (L2-resident: T · 3 KB) into the shared-memory A tile, and runs the base's MMAs on it.
// Rotation: a lane owns 16 consecutive values (8 lanes a row): x · suh, butterfly strides 1, 2, 4, 8 in the lane and
// 16, 32, 64 by xor-shuffles 1, 2, 4 — each stage the base's own operation (lower lo + hi, upper lo − hi, fp32), then
// fp16(v · 2^-3.5): the same xh values. MMA chain per output: k tiles 0 … 95 ascending, as k_gu_pf; the epilogue is
// k_gu_pf's. → the same xd bits. Rows past the m-tiles in use are not rotated (never read).
#pragma once

namespace p242 {

constexpr int kAR = 136;                    // A row stride (halves) of a 128-wide chunk: 272 B, conflict-free ldmatrix
constexpr int kSmem = 2 * 64 * kAR * 2;     // A [2 mat][64][136] fp16 = 34816 B (epilogue 33792 B reuses it)
static_assert(2 * 32 * 132 * 4 <= kSmem, "epilogue fits in the A tile");

// lane's 16 values of one row (sub-lane sl = lane & 7 owns 16·sl … 16·sl + 15) → fp16 xh, as rot4 / fwht128
__device__ __forceinline__ void rot16(const uint4 (&xr)[2], const uint4 (&sr)[2], int sl, uint4 (&o)[2]) {
  float v[16];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t xw = q < 4 ? (&xr[0].x)[q] : (&xr[1].x)[q - 4], sw = q < 4 ? (&sr[0].x)[q] : (&sr[1].x)[q - 4];
    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw));
    const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sw));
    v[2 * q] = __fmul_rn(xf.x, sf.x), v[2 * q + 1] = __fmul_rn(xf.y, sf.y);
  }
#pragma unroll
  for (int st = 1; st < 16; st <<= 1)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (!(i & st)) {
        const float lo = v[i], hi = v[i + st];
        v[i] = __fadd_rn(lo, hi), v[i + st] = __fsub_rn(lo, hi);
      }
#pragma unroll
  for (int m = 1; m < 8; m <<= 1)
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, v[i], m);
      v[i] = (sl & m) ? __fsub_rn(p, v[i]) : __fadd_rn(v[i], p);
    }
  uint32_t w[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const half2 hh = __floats2half2_rn(__fmul_rn(v[2 * i], kHad), __fmul_rn(v[2 * i + 1], kHad));
    w[i] = *reinterpret_cast<const uint32_t*>(&hh);
  }
  o[0] = make_uint4(w[0], w[1], w[2], w[3]);
  o[1] = make_uint4(w[4], w[5], w[6], w[7]);
}

__global__ void __launch_bounds__(256, 2) k_gu_pfr(const ExpArgs a) {
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = reinterpret_cast<half*>(smem);    // [2 mat][64][kAR]
  float* eg = reinterpret_cast<float*>(smem);  // epilogue [32][132] gate, then up
  float* eu = eg + 32 * 132;
  __shared__ int rows[64];
  const int4 it = a.items[blockIdx.y];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int e = it.x, nb = blockIdx.x;
  if (threadIdx.x < 64) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2, sl = lane & 7;
  const int nm = (it.z + 15) >> 4;
  const uint32_t* wt = a.W.tgu + size_t(e) * kMoeTguWords + size_t(nb * 8 + warp) * 64 + lane;
  // rotation units of op o: U = 32·o + 4·warp + (lane >> 3) → row U >> 1, matrix U & 1 (op o covers rows 16o … 16o+15)
  auto rotate = [&](int b) {
#pragma unroll 1
    for (int o = 0; o < 4; ++o) {
      if (o >= nm) break;
      const int U = 32 * o + 4 * warp + (lane >> 3), r = U >> 1, mat = U & 1, p = rows[r];
      uint4 xr[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}, sr[2];
      const half* su = a.W.suh_gu + (size_t(e) * 2 + mat) * kLatent + b * 128 + 16 * sl;
      sr[0] = *reinterpret_cast<const uint4*>(su), sr[1] = *reinterpret_cast<const uint4*>(su + 8);
      if (p >= 0) {
        const bf16* x = a.xl + size_t(p / kTopK) * kLatent + b * 128 + 16 * sl;
        xr[0] = *reinterpret_cast<const uint4*>(x), xr[1] = *reinterpret_cast<const uint4*>(x + 8);
      }
      uint4 h[2];
      rot16(xr, sr, sl, h);
      if (p < 0) h[0] = h[1] = make_uint4(0, 0, 0, 0);
      uint4* d = reinterpret_cast<uint4*>(As + (mat * 64 + r) * kAR + 16 * sl);
      d[0] = h[0], d[1] = h[1];
    }
  };
  float acc[4][2][2][4] = {};  // [m][mat][half][4]
  uint32_t wn[8][2];
#pragma unroll
  for (int i = 0; i < 8; ++i) wn[i][0] = ldw(wt + size_t(i) * (kNtGU * 64)), wn[i][1] = ldw(wt + size_t(i) * (kNtGU * 64) + 32);
  constexpr int kB = kLatent / 128;
  for (int b = 0; b < kB; ++b) {
    if (b) __syncthreads();  // the previous chunk's ldmatrix reads are done
    rotate(b);
    __syncthreads();
    uint32_t wc[8][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) wc[i][0] = wn[i][0], wc[i][1] = wn[i][1];
    if (b + 1 < kB)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const size_t kt = size_t(b + 1) * 8 + i;
        wn[i][0] = ldw(wt + kt * (kNtGU * 64)), wn[i][1] = ldw(wt + kt * (kNtGU * 64) + 32);
      }
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        uint32_t b0[2], b1[2];
        dec4(wc[i][mat], lane, b0, b1);
        const half* A = As + mat * 64 * kAR;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (m >= nm) break;
          uint32_t af[4];
          ldsm4(af, A + (m * 16 + (lane & 15)) * kAR + i * 16 + (lane >> 4) * 8);
          mma16816(acc[m][mat][0], af, b0);
          mma16816(acc[m][mat][1], af, b1);
        }
      }
  }
  __syncthreads();
  // epilogue: k_gu_pf's
  const half* svg = a.W.svh_gu + size_t(e) * 2 * kMoeInterR + nb * 128;
  const half* sud = a.W.suh_d + size_t(e) * kMoeInterR + nb * 128;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = warp * 16 + h * 8 + 2 * t, r = mm * 16 + g;
        const int m = 2 * hf + mm;
        eg[r * 132 + c] = acc[m][0][h][0], eg[r * 132 + c + 1] = acc[m][0][h][1];
        eg[(r + 8) * 132 + c] = acc[m][0][h][2], eg[(r + 8) * 132 + c + 1] = acc[m][0][h][3];
        eu[r * 132 + c] = acc[m][1][h][0], eu[r * 132 + c + 1] = acc[m][1][h][1];
        eu[(r + 8) * 132 + c] = acc[m][1][h][2], eu[(r + 8) * 132 + c + 1] = acc[m][1][h][3];
      }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, p = rows[hf * 32 + r];
      if (p < 0) continue;
      float gv[4], uv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) gv[j] = eg[r * 132 + 4 * lane + j], uv[j] = eu[r * 132 + 4 * lane + j];
      gu_finish(gv, uv, lane, svg, svg + kMoeInterR, sud, a.xd + size_t(p) * kMoeInterR + nb * 128);
    }
  }
}

}  // namespace p242
