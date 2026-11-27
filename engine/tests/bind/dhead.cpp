// Test binding for kernels/dhead (dhead.h): P394 argpart / pick against torch.argmax (tests/test_dhead.py). Built with
// the engine sources (dhead.cu links the collectives).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>

#include "kernels/dhead/dhead.h"
#include "kernels/exl3/exl3.h"

namespace {
using hy4::bf16;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
}  // namespace
void lindec_spin(long ns, cudaStream_t s);  // tests/bind/lindec_spin.cu
namespace {

hy4::Exl3Mat mat(const std::vector<torch::Tensor>& t) {  // [trellis, suh, svh]
  TORCH_CHECK(t[0].is_cuda() && t[0].is_contiguous() && t[0].scalar_type() == torch::kInt16 && t[0].dim() == 3, "trellis");
  hy4::Exl3Mat m;
  m.in = int(t[0].size(0)) * 16, m.out = int(t[0].size(1)) * 16, m.K = int(t[0].size(2)) / 16;
  TORCH_CHECK(t[1].numel() == m.in && t[2].numel() == m.out, "suh / svh sizes");
  m.trellis = reinterpret_cast<const uint16_t*>(t[0].data_ptr());
  m.suh = reinterpret_cast<const half*>(t[1].data_ptr());
  m.svh = reinterpret_cast<const half*>(t[2].data_ptr());
  return m;
}

// exl3_linear's bf16 output (with a workspace: the P185 path at these sizes)
torch::Tensor lin(std::vector<torch::Tensor> t, torch::Tensor x) {
  const auto w = mat(t);
  const int M = int(x.size(0));
  auto y = torch::empty({M, w.out}, x.options().dtype(torch::kBFloat16));
  auto ws = torch::empty({int64_t(hy4::exl3_ws_bytes(w, M)) + 16}, x.options().dtype(torch::kUInt8));
  hy4::exl3_linear(w, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)),
                   reinterpret_cast<bf16*>(y.data_ptr()), cur(), ws.data_ptr());
  return y;
}

// P395 paired (gate and up in one launch): y, y2 of rows X as hpre below
std::vector<torch::Tensor> hpre2(std::vector<torch::Tensor> t, torch::Tensor X, int B) {
  const auto w = mat({t[0], t[1], t[2]}), w2 = mat({t[3], t[4], t[5]});
  const int R = int(X.size(0)), S = hy4::dhead_groups_of(w), h = S / 2, ld = int(X.stride(0));
  auto o = X.options();
  auto zp = torch::empty({h, R, w.out}, o.dtype(torch::kFloat32)), zp2 = torch::empty_like(zp);
  auto zs = torch::empty({S - h, B, w.out}, zp.options()), zs2 = torch::empty_like(zs);
  auto y = torch::empty({R, w.out}, o.dtype(torch::kBFloat16)), y2 = torch::empty_like(y);
  const auto* x = reinterpret_cast<const bf16*>(X.data_ptr());
  for (int r0 = 0; r0 < R; r0 += 8)
    hy4::dhead_groups(w, &w2, x + size_t(r0) * ld, std::min(8, R - r0), ld, 0, h, zp.data_ptr<float>(),
                      zp2.data_ptr<float>(), R, r0, cur());
  for (int r = 0; r < R; r += B) {
    hy4::dhead_groups(w, &w2, x + size_t(r) * ld, B, ld, h, S, zs.data_ptr<float>(), zs2.data_ptr<float>(), B, 0, cur());
    hy4::dhead_gfinish(w, &w2, zp.data_ptr<float>(), zp2.data_ptr<float>(), R, r, h, zs.data_ptr<float>(),
                       zs2.data_ptr<float>(), B, B, reinterpret_cast<bf16*>(y.data_ptr()) + size_t(r) * w.out,
                       reinterpret_cast<bf16*>(y2.data_ptr()) + size_t(r) * w.out, cur());
  }
  return {y, y2};
}

// P395: rows X [R][in]: groups [0, S/2) of all rows ahead (chunks of ≤ 8 rows), then each row r: groups [S/2, S) and the
// finish → y [R][out] bf16 (the drafting's use: R = 5 · B, one step's rows at a time)
torch::Tensor hpre(std::vector<torch::Tensor> t, torch::Tensor X, int B) {
  const auto w = mat(t);
  const int R = int(X.size(0)), S = hy4::dhead_groups_of(w), h = S / 2, ld = int(X.stride(0));
  auto zp = torch::empty({h, R, w.out}, X.options().dtype(torch::kFloat32));
  auto zs = torch::empty({S - h, B, w.out}, zp.options());
  auto y = torch::empty({R, w.out}, X.options().dtype(torch::kBFloat16));
  const auto* x = reinterpret_cast<const bf16*>(X.data_ptr());
  for (int r0 = 0; r0 < R; r0 += 8)
    hy4::dhead_groups(w, nullptr, x + size_t(r0) * ld, std::min(8, R - r0), ld, 0, h, zp.data_ptr<float>(), nullptr, R,
                      r0, cur());
  for (int r = 0; r < R; r += B) {
    hy4::dhead_groups(w, nullptr, x + size_t(r) * ld, B, ld, h, S, zs.data_ptr<float>(), nullptr, B, 0, cur());
    hy4::dhead_gfinish(w, nullptr, zp.data_ptr<float>(), nullptr, R, r, h, zs.data_ptr<float>(), nullptr, B, B,
                       reinterpret_cast<bf16*>(y.data_ptr()) + size_t(r) * w.out, nullptr, cur());
  }
  return y;
}

// µs (CUDA events, median of runs, L2 read-flushed before each): how 0: per step exl3_linear of each matrix on x [B];
// 1: per step dhead_groups [S/2, S) + finish of each (the ahead part not included); 2: the ahead part alone (5B rows)
double bench(std::vector<torch::Tensor> t, torch::Tensor X, int B, int how, int runs) {
  std::vector<hy4::Exl3Mat> ws;
  for (size_t i = 0; i + 2 < t.size(); i += 3) ws.push_back(mat({t[i], t[i + 1], t[i + 2]}));
  const int R = int(X.size(0)), ld = int(X.stride(0));
  auto o = X.options();
  auto zp = torch::empty({8, R, ws[0].out}, o.dtype(torch::kFloat32)), zs = torch::empty({8, B, ws[0].out}, zp.options());
  auto y = torch::empty({R, ws[0].out}, o.dtype(torch::kBFloat16));
  auto wsb = torch::empty({int64_t(hy4::exl3_ws_bytes(ws[0], B)) + 16}, o.dtype(torch::kUInt8));
  auto fl = torch::ones({(256 << 20) / 4}, o.dtype(torch::kFloat32));
  torch::Tensor sink;
  const auto* x = reinterpret_cast<const bf16*>(X.data_ptr());
  auto* yb = reinterpret_cast<bf16*>(y.data_ptr());
  auto zp2 = torch::empty_like(zp), zs2 = torch::empty_like(zs);
  auto y2 = torch::empty_like(y);
  auto* yb2 = reinterpret_cast<bf16*>(y2.data_ptr());
  auto one = [&]() {  // (ws: gate, up)
    const auto& w = ws[0];
    const int S = hy4::dhead_groups_of(w), h = S / 2;
    if (how == 0) {
      for (auto& v : ws) hy4::exl3_linear(v, x, B, ld, yb, cur(), wsb.data_ptr());
    } else if (how == 1) {
      hy4::dhead_groups(w, &ws[1], x, B, ld, h, S, zs.data_ptr<float>(), zs2.data_ptr<float>(), B, 0, cur());
      hy4::dhead_gfinish(w, &ws[1], zp.data_ptr<float>(), zp2.data_ptr<float>(), R, 0, h, zs.data_ptr<float>(),
                         zs2.data_ptr<float>(), B, B, yb, yb2, cur());
    } else {
      for (int r0 = 0; r0 < R; r0 += 8)
        hy4::dhead_groups(w, &ws[1], x + size_t(r0) * ld, std::min(8, R - r0), ld, 0, h, zp.data_ptr<float>(),
                          zp2.data_ptr<float>(), R, r0, cur());
    }
  };
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<float> v;
  for (int q = 0; q <= runs; q++) {
    sink = fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(e0, cur()));
    one();
    C10_CUDA_CHECK(cudaEventRecord(e1, cur()));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (q) v.push_back(ms * 1e3f);
  }
  C10_CUDA_CHECK(cudaEventDestroy(e0));
  C10_CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// P394: the token of each row of lg [B][V] from two halves' parts (as two ranks would), argpart + pick
torch::Tensor argmax2(torch::Tensor lg) {
  const int B = int(lg.size(0)), V = int(lg.size(1)), Vh = V / 2;
  auto both = torch::empty({B, 2 * hy4::kArgParts}, lg.options().dtype(torch::kInt64));
  auto p0 = torch::empty({B, hy4::kArgParts}, both.options()), p1 = torch::empty_like(p0);
  auto* x = lg.data_ptr<float>();
  hy4::dhead_argpart(x, B, V, Vh, 0, reinterpret_cast<uint64_t*>(p0.data_ptr()), cur());
  hy4::dhead_argpart(x + Vh, B, V, Vh, Vh, reinterpret_cast<uint64_t*>(p1.data_ptr()), cur());
  both.narrow(1, 0, hy4::kArgParts).copy_(p0);
  both.narrow(1, hy4::kArgParts, hy4::kArgParts).copy_(p1);
  auto out = torch::empty({B}, lg.options().dtype(torch::kInt32));
  hy4::dhead_pick(reinterpret_cast<const uint64_t*>(both.data_ptr()), B, 2 * hy4::kArgParts, out.data_ptr<int>(), cur());
  return out;
}

// P396 proxy: after an L2 flush, an idle window of spin_us on the stream (a spin kernel, as a collective) with — pf > 0
// — a side stream prefetching pf MiB of the matrices (dhead_l2pf, 230 GB/s); then the work: mode 0 = the correction step
// part (t: gate, up, down; P395 groups S/2…S of gate + up and their finish on x, then down exl3_linear), mode 1 = the
// head (t: head) exl3_linear. µs of the work after the window (events), median of runs.
double pfbench(std::vector<torch::Tensor> t, torch::Tensor x, int mode, double pf, int ncb, double spin_us, int runs) {
  std::vector<hy4::Exl3Mat> ws;
  for (size_t i = 0; i + 2 < t.size(); i += 3) ws.push_back(mat({t[i], t[i + 1], t[i + 2]}));
  auto o = x.options();
  const int B = int(x.size(0));
  auto zp = torch::zeros({8, 5 * B, 4096}, o.dtype(torch::kFloat32)), zp2 = torch::zeros_like(zp);
  auto zs = torch::empty({8, B, 4096}, zp.options()), zs2 = torch::empty_like(zs);
  auto yb = torch::empty({B, 1 << 17}, o.dtype(torch::kBFloat16)), yb2 = torch::empty_like(yb);
  auto yf = torch::empty({B, 1 << 17}, o.dtype(torch::kFloat32));
  auto act = torch::randn({B, 1536}, o.dtype(torch::kFloat32)).to(torch::kBFloat16);
  auto wsb = torch::empty({8 << 20}, o.dtype(torch::kUInt8));
  auto fl = torch::ones({(256 << 20) / 4}, o.dtype(torch::kFloat32));
  torch::Tensor sink;
  cudaStream_t side;
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
  cudaEvent_t e0, e1, ef;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ef, cudaEventDisableTiming));
  const auto* xb = reinterpret_cast<const bf16*>(x.data_ptr());
  std::vector<float> v;
  for (int q = 0; q <= runs; q++) {
    sink = fl.sum();
    if (pf > 0) {
      C10_CUDA_CHECK(cudaEventRecord(ef, cur()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(side, ef, 0));
      std::vector<hy4::DhPf> m;
      size_t left = size_t(pf * (1 << 20));
      if (mode == 0) {
        const int h = hy4::dhead_groups_of(ws[0]) / 2;
        for (int i = 0; i < 3; i++) {
          const size_t b = std::min(left, size_t(ws[i].in) * ws[i].out * ws[i].K / 8 / (i < 2 ? 2 : 1));
          m.push_back(hy4::DhPf{&ws[i], b, 0, i < 2 ? h : 0});
          left -= b;
        }
      } else {
        m.push_back(hy4::DhPf{&ws[0], left, ncb, 0});
      }
      hy4::dhead_l2pf(m.data(), int(m.size()), 230.0, side);
    }
    lindec_spin(long(spin_us * 1e3), cur());
    C10_CUDA_CHECK(cudaEventRecord(e0, cur()));
    if (mode == 0) {
      const auto& g = ws[0];
      const int S = hy4::dhead_groups_of(g), h = S / 2;
      hy4::dhead_groups(g, &ws[1], xb, B, int(x.stride(0)), h, S, zs.data_ptr<float>(), zs2.data_ptr<float>(), B, 0, cur());
      hy4::dhead_gfinish(g, &ws[1], zp.data_ptr<float>(), zp2.data_ptr<float>(), 5 * B, 0, h, zs.data_ptr<float>(),
                         zs2.data_ptr<float>(), B, B, reinterpret_cast<bf16*>(yb.data_ptr()),
                         reinterpret_cast<bf16*>(yb2.data_ptr()), cur());
      hy4::exl3_linear(ws[2], reinterpret_cast<const bf16*>(act.data_ptr()), B, 1536,
                       reinterpret_cast<bf16*>(yb.data_ptr()), cur(), wsb.data_ptr());
    } else {
      hy4::exl3_linear(ws[0], xb, B, int(x.stride(0)), yf.data_ptr<float>(), cur(), wsb.data_ptr());
    }
    C10_CUDA_CHECK(cudaEventRecord(e1, cur()));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    C10_CUDA_CHECK(cudaStreamSynchronize(side));
    float ms = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (q) v.push_back(ms * 1e3f);
  }
  C10_CUDA_CHECK(cudaEventDestroy(e0));
  C10_CUDA_CHECK(cudaEventDestroy(e1));
  C10_CUDA_CHECK(cudaEventDestroy(ef));
  C10_CUDA_CHECK(cudaStreamDestroy(side));
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("argmax2", &argmax2);
  m.def("lin", &lin);
  m.def("hpre", &hpre);
  m.def("hpre2", &hpre2);
  m.def("pfbench", &pfbench);
  m.def("bench", &bench);
}
