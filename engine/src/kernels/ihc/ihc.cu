// ihc.cu — Hy4 iHC entries (contract: ihc.h): the hyper-connection library's iHC skeleton (kernels/mhc/ihc_lib.cuh)
// with this model's policy, its schedules picked by T and the patches.
#include "kernels/ihc/ihc.h"

#include "core/log.h"
#include "model/patches.h"

#include "kernels/mhc/ihc_lib.cuh"

namespace hy4 {
namespace {
namespace L = ihclib;
constexpr int kQ = L::kQ;
const patch::Id kP241 = patch::ihc_onepass;  // P2410
bool use360(int T) { return T <= L::dec::kMaxT && patch::on(patch::ihc_pdl); }  // P2411
}

IhcW ihc_make(int nm, const float* fn, const float* base, const float* scale, const uint16_t* normw) {
  if (nm != 8 && nm != 4) qlog::fail("ihc", "nm %d (8 or 4)", nm);
  IhcW w;
  w.nm = nm;
  CUDA_CHECK(cudaMalloc(&w.fn, sizeof(float) * nm * kQ));
  CUDA_CHECK(cudaMalloc(&w.sb, sizeof(float) * (nm + 2)));
  CUDA_CHECK(cudaMalloc(&w.normw, sizeof(bf16) * kHidden));
  float sb[10] = {};
  for (int i = 0; i < nm; i++) sb[i] = base[i];
  sb[nm] = scale[0];
  sb[nm + 1] = nm == 8 ? scale[1] : 0.f;
  CUDA_CHECK(cudaMemcpy(w.fn, fn, sizeof(float) * nm * kQ, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w.sb, sb, sizeof(float) * (nm + 2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w.normw, normw, sizeof(bf16) * kHidden, cudaMemcpyHostToDevice));
  return w;
}

void ihc_free(IhcW& w) {
  cudaFree(w.fn), cudaFree(w.sb), cudaFree(w.normw);
  w = IhcW{};
}

void ihc_post(bf16* R, const bf16* y, const float* post, int T, cudaStream_t s) {
  if (T <= 0) return;
  if (use360(T)) return L::dec::post(R, y, post, T, s);
  const size_t n8 = size_t(T) * kQ / 8;
  L::k_post<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(R, y, post, T);
  CUDA_CHECK(cudaGetLastError());
}

void ihc_pre(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* inp,
             cudaStream_t s) {
  if (w.nm != 8) qlog::fail("ihc", "ihc_pre needs a sublayer mixer (nm 8)");
  if (T >= L::onepass::kMinT && patch::on(kP241)) return L::onepass::run<8, false>(w, R, y, post_in, T, ws, post_out, inp, s);
  if (use360(T)) return L::dec::run<8, false>(w, R, y, nullptr, nullptr, post_in, T, ws, post_out, inp, s);
  L::run<8, false>(w, R, y, post_in, T, ws, post_out, inp, s);
}

void ihc_pre_norm(const IhcW& w, bf16* R, const bf16* z, const bf16* zw, bf16* y, const float* post_in, int T,
                  float* ws, float* post_out, bf16* inp, cudaStream_t s) {
  if (w.nm != 8) qlog::fail("ihc", "ihc_pre_norm needs a sublayer mixer (nm 8)");
  if (use360(T) && patch::on(patch::ihc_norm))
    return L::dec::run<8, false>(w, R, z, zw, y, post_in, T, ws, post_out, inp, s);
  rmsnorm(z, nullptr, zw, T, kHidden, kEps, y, nullptr, s);
  ihc_pre(w, R, y, post_in, T, ws, post_out, inp, s);
}

void ihc_head(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, bf16* h, cudaStream_t s) {
  if (w.nm != 4) qlog::fail("ihc", "ihc_head needs the head mixer (nm 4)");
  if (T >= L::onepass::kMinT && patch::on(kP241)) return L::onepass::run<4, true>(w, R, y, post_in, T, ws, nullptr, h, s);
  if (use360(T)) return L::dec::run<4, true>(w, R, y, nullptr, nullptr, post_in, T, ws, nullptr, h, s);
  L::run<4, true>(w, R, y, post_in, T, ws, nullptr, h, s);
}

}  // namespace hy4
