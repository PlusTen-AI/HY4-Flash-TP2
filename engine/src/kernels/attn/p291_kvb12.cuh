// p291_kvb12.cuh — P2023 attn_kvb12: attn_q_absorb (base: attn.cu k_bmm<MT, 0>) reads a lossless 12-bit copy of
// W_UK (kv_b_proj, fp16 in the checkpoint, every value exactly a bf16 here: lo all zero) instead of the bf16 hi
// copy, selected by patch::on(attn_kvb12) when the copy was built (attn_wkvb_pack12). Included by attn.cu inside its
// anonymous namespace (bf16 helpers, mma / ldmatrix wrappers, rope).
//
// Format (per head h, row n of W[h][N][K], groups of 8 k): P013's value code — bf16 = s · e[8] · m[7], the low byte
// (e & 1 · m) verbatim, the high byte as a nibble [s · c], c = (e >> 1) − b, one b per row = max(max_row(e >> 1) − 7,
// 0); a value with e >> 1 < b is an exception (nibble [s · 0], its high byte in the CTA tile's list). Tile-major, one
// 6 KiB block per (64-row tile t = h·N/64 + n/64, k64 step): [lo: 64 rows × 64 bytes | nib: 64 rows × 8 words], a
// group's lo = one uint2 (v0–3 | v4–7), its nib word byte j = nibble(v_j) | nibble(v_{j+4}) << 4.
//   lo = the blocks [H·N/64][K/64][6144] · base [H][N] bytes: b
//   xo [H·N/64 + 1], xe: tile t's exceptions xe[xo[t] … xo[t+1]), each (n & 63) << 24 | k << 8 | high byte
// The kernel brings each block in by one bulk copy (a ring of D in flight), rebuilds the exact bf16 operand (unpack8,
// then the exceptions' high bytes) and stores it to shared memory where the base stores the bf16 copy: the same MMAs on
// the same operands in the same order — every output the base's, bitwise, for every M.
#pragma once

namespace p291 {

// P013's unpack8 (kernels/linear/p013_pack12.cuh; that header needs linear.cu's helpers): 8 values of one row, lo / hi
// = low bytes of values 0–3 / 4–7, n = nibbles (byte j: value j | value j+4 << 4), bb = b · 0x01010101 → bf16 pairs
__device__ __forceinline__ void unpack8(uint32_t lo, uint32_t hi, uint32_t n, uint32_t bb, uint32_t* w) {
  const uint32_t x0 = n & 0x0F0F0F0Fu, x1 = (n >> 4) & 0x0F0F0F0Fu;
  const uint32_t h0 = (x0 & 0x08080808u) * 15u + x0 + bb, h1 = (x1 & 0x08080808u) * 15u + x1 + bb;
  w[0] = __byte_perm(lo, h0, 0x5140), w[1] = __byte_perm(lo, h0, 0x7362);
  w[2] = __byte_perm(hi, h1, 0x5140), w[3] = __byte_perm(hi, h1, 0x7362);
}

// bulk copies (TMA) completing on an mbarrier
__device__ __forceinline__ void bar_init(uint64_t* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm(b)));
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void bar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sm(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(sm(dst)),
               "l"(src), "r"(bytes), "r"(sm(b))
               : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, uint32_t phase) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(sm(b)), "r"(phase)
                 : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

constexpr int kMaxExc = 64;  // most exceptions of one 64-row tile (else no copy: the base runs)
constexpr int kBlk = 6144;   // bytes per (tile, k64 step)

// KS = K / 64 k64 steps (absorb 3), D blocks in flight (EPI 1 = attn_out's epilogue: not used, measured slower)
template <int MT, int EPI, int KS, int D>
__global__ void __launch_bounds__(128) k_bmm12(const bf16* __restrict__ x, long xm, long xh, AttnW12 w, int N, int K,
                                               int M, bf16* y, long ym, long yh, const bf16* __restrict__ gate, long gm,
                                               const AttnRow* __restrict__ rows, float theta) {
  const int h = blockIdx.x, m0 = blockIdx.z * MT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (EPI == 0 && blockIdx.y == N / 64) {  // q_pe RoPE: the base's
    for (int i = tid; i < MT * 32; i += 128) {
      const int m = m0 + i / 32, j = i % 32;
      if (m >= M) break;
      const uint32_t u = *reinterpret_cast<const uint32_t*>(x + m * xm + h * xh + kNope + 2 * j);
      float e = bf_lo(u), o = bf_hi(u), cs, sn;
      rope_cs(rows[m].pos, j, theta, cs, sn);
      rope_pair(e, o, cs, sn);
      *reinterpret_cast<uint32_t*>(y + m * ym + h * yh + kKvLora + 2 * j) = pack2(e, o);
    }
    return;
  }
  __shared__ __align__(128) uint8_t stg[D][kBlk];
  __shared__ __align__(16) bf16 sa[MT][72];
  __shared__ __align__(16) bf16 sb[64][72];
  __shared__ uint32_t sx[kMaxExc];
  __shared__ alignas(8) uint64_t bar[D];
  const int n0 = blockIdx.y * 64, tile = h * (N / 64) + blockIdx.y;
  const uint8_t* src = w.lo + (size_t)tile * KS * kBlk;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < D; i++) bar_init(&bar[i]);
#pragma unroll
    for (int i = 0; i < D && i < KS; i++) {
      bar_expect(&bar[i], kBlk);
      bulk_g2s(stg[i], src + (size_t)i * kBlk, kBlk, &bar[i]);
    }
  }
  const int x0 = int(w.xo[tile]), nx = int(w.xo[tile + 1]) - x0;
  if (tid < nx) sx[tid] = w.xe[x0 + tid];
  uint32_t bb[4];
#pragma unroll
  for (int j = 0; j < 4; j++) bb[j] = uint32_t(__ldg(w.base + (size_t)h * N + n0 + ((tid + 128 * j) >> 3))) * 0x01010101u;
  constexpr int NA = MT * 8 / 128;
  float acc[MT / 16][2][4];
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int b = 0; b < 2; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  uint4 ra[NA];
  auto xload = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7, m = m0 + rr;
      ra[j] = m < M ? *reinterpret_cast<const uint4*>(x + m * xm + h * xh + k0 + c8 * 8) : make_uint4(0, 0, 0, 0);
    }
  };
  xload(0);
#pragma unroll
  for (int ks = 0; ks < KS; ks++) {
    const int k0 = 64 * ks, sl = ks % D;
    __syncthreads();  // (ks = 0: bars, sx) the previous step's MMAs done
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j;
      *reinterpret_cast<uint4*>(&sa[i >> 3][(i & 7) * 8]) = ra[j];
    }
    bar_wait(&bar[sl], (ks / D) & 1);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7;
      const uint2 lo = *reinterpret_cast<const uint2*>(&stg[sl][rr * 64 + c8 * 8]);
      const uint32_t nb = *reinterpret_cast<const uint32_t*>(&stg[sl][4096 + (rr * 8 + c8) * 4]);
      uint32_t v[4];
      unpack8(lo.x, lo.y, nb, bb[j], v);
      const uint32_t key = uint32_t(rr) << 6 | uint32_t((k0 >> 3) + c8);  // row · k group
      for (int e = 0; e < nx; e++) {
        const uint32_t xv = sx[e];
        if (((xv >> 24) << 6 | ((xv >> 11) & 0x3F)) == key) {
          const int vs = (xv >> 8) & 7, sh = (vs & 1) ? 24 : 8;
#pragma unroll
          for (int q = 0; q < 4; q++)
            if (q == vs >> 1) v[q] = (v[q] & ~(0xFFu << sh)) | ((xv & 0xFFu) << sh);
        }
      }
      *reinterpret_cast<uint4*>(&sb[rr][c8 * 8]) = make_uint4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (tid == 0 && ks + D < KS) {  // the block's stage is free: the block D steps ahead
      fence_async();
      bar_expect(&bar[sl], kBlk);
      bulk_g2s(stg[sl], src + (size_t)(ks + D) * kBlk, kBlk, &bar[sl]);
    }
    if (ks + 1 < KS) xload(k0 + 64);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t b[2][2];
#pragma unroll
      for (int nb = 0; nb < 2; nb++)
        ldsm_x2(b[nb][0], b[nb][1], &sb[16 * warp + 8 * nb + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int a = 0; a < MT / 16; a++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &sa[16 * a + (lane & 15)][16 * kk + (lane >> 4) * 8]);
#pragma unroll
        for (int nb = 0; nb < 2; nb++) mma_bf16(acc[a][nb], a0, a1, a2, a3, b[nb][0], b[nb][1]);
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) {
      const int n = n0 + 16 * warp + 8 * nb + 2 * t;
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int m = m0 + 16 * a + g + 8 * half;
        if (m >= M) continue;
        float v0 = acc[a][nb][2 * half], v1 = acc[a][nb][2 * half + 1];
        if (EPI == 1) {
          const uint32_t gu = *reinterpret_cast<const uint32_t*>(gate + m * gm + h * yh + n);
          const float s0 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_lo(gu))));
          const float s1 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_hi(gu))));
          v0 = __fmul_rn(rbf(v0), s0), v1 = __fmul_rn(rbf(v1), s1);
        }
        *reinterpret_cast<uint32_t*>(y + m * ym + h * yh + n) = pack2(v0, v1);
      }
    }
}

// host: W[h][n][k] = get(h, n, k) (bf16 bits) → the blocks / bases / exceptions; false when a tile has > kMaxExc
template <class Get>
bool pack(int H, int N, int K, Get get, std::vector<uint8_t>& blk, std::vector<uint8_t>& base, std::vector<uint32_t>& xo,
          std::vector<uint32_t>& xe) {
  const int KS = K / 64;
  blk.assign((size_t)H * N * K * 3 / 2, 0), base.assign((size_t)H * N, 0);
  xo.assign((size_t)H * (N / 64) + 1, 0), xe.clear();
  std::vector<uint16_t> row(K);
  for (int h = 0; h < H; h++)
    for (int n = 0; n < N; n++) {
      int emax = 0;
      for (int k = 0; k < K; k++) row[k] = get(h, n, k), emax = std::max(emax, ((row[k] >> 7) & 0xFF) >> 1);
      const int b = std::max(emax - 7, 0), rr = n & 63;
      const size_t t = (size_t)h * (N / 64) + n / 64;
      base[(size_t)h * N + n] = uint8_t(b);
      for (int k = 0; k < K; k++) {
        const uint16_t u = row[k];
        int c = (((u >> 7) & 0xFF) >> 1) - b;
        if (c < 0) {
          c = 0;
          xe.push_back(uint32_t(rr) << 24 | uint32_t(k) << 8 | uint32_t(u >> 8));
        }
        uint8_t* B = blk.data() + (t * KS + k / 64) * kBlk;
        const int kk = k & 63, j = k & 7;
        B[rr * 64 + kk] = uint8_t(u & 0xFF);
        const uint8_t nb = uint8_t((u >> 15) << 3 | c);
        B[4096 + (rr * 8 + kk / 8) * 4 + (j & 3)] |= j < 4 ? nb : uint8_t(nb << 4);
      }
      if (rr == 63) {
        xo[t + 1] = uint32_t(xe.size());
        if (xo[t + 1] - xo[t] > uint32_t(kMaxExc)) return false;
      }
    }
  return true;
}

}  // namespace p291
