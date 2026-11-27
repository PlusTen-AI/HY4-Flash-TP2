// Test binding for kernels/ihc (ihc.h): iHC pre / post / head and the RMSNorm on torch tensors, CUDA-event timing,
// and a CPU std::fmaf (correctly rounded) for the torch ports (tests/test_ihc.py, tests/test_engram.py).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>
#include <functional>
#include <vector>

#include "kernels/ihc/ihc.h"
#include "model/patches.h"

namespace {
using hy4::bf16;
std::vector<hy4::IhcW> g_w;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf16* B(const torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
const bf16* Bo(const c10::optional<torch::Tensor>& t) { return t ? B(*t) : nullptr; }
const float* Fo(const c10::optional<torch::Tensor>& t) { return t ? t->data_ptr<float>() : nullptr; }

int make(int nm, torch::Tensor fn, torch::Tensor base, torch::Tensor scale, torch::Tensor normw) {
  fn = fn.cpu().contiguous(), base = base.cpu().contiguous(), scale = scale.cpu().contiguous();
  normw = normw.cpu().contiguous();
  g_w.push_back(hy4::ihc_make(nm, fn.data_ptr<float>(), base.data_ptr<float>(), scale.data_ptr<float>(),
                              reinterpret_cast<const uint16_t*>(normw.data_ptr())));
  return int(g_w.size()) - 1;
}
// R updated in place (post step when y is given); returns (post_out, inp)
std::vector<torch::Tensor> pre(int h, torch::Tensor R, c10::optional<torch::Tensor> y, c10::optional<torch::Tensor> post) {
  const int T = int(R.size(0));
  auto ws = torch::empty({int64_t(hy4::ihc_ws_floats(T))}, R.options().dtype(torch::kFloat32));
  auto po = torch::empty({T, 4}, ws.options());
  auto inp = torch::empty({T, hy4::kHidden}, R.options());
  hy4::ihc_pre(g_w.at(h), B(R), Bo(y), Fo(post), T, ws.data_ptr<float>(), po.data_ptr<float>(), B(inp), cur());
  return {po, inp};
}
// rmsnorm(z) → y, then pre (P361 one launch); returns (post_out, inp, y)
std::vector<torch::Tensor> pre_norm(int h, torch::Tensor R, torch::Tensor z, torch::Tensor zw, torch::Tensor post,
                                    bool keep_y) {
  const int T = int(R.size(0));
  auto ws = torch::empty({int64_t(hy4::ihc_ws_floats(T))}, R.options().dtype(torch::kFloat32));
  auto po = torch::empty({T, 4}, ws.options());
  auto inp = torch::empty({T, hy4::kHidden}, R.options());
  auto y = torch::zeros({T, hy4::kHidden}, R.options());
  hy4::ihc_pre_norm(g_w.at(h), B(R), B(z), B(zw), B(y), post.data_ptr<float>(), T, ws.data_ptr<float>(),
                    po.data_ptr<float>(), B(inp), cur(), keep_y);
  return {po, inp, y};
}
torch::Tensor head(int h, torch::Tensor R, c10::optional<torch::Tensor> y, c10::optional<torch::Tensor> post) {
  const int T = int(R.size(0));
  auto ws = torch::empty({int64_t(hy4::ihc_ws_floats(T))}, R.options().dtype(torch::kFloat32));
  auto out = torch::empty({T, hy4::kHidden}, R.options());
  hy4::ihc_head(g_w.at(h), B(R), Bo(y), Fo(post), T, ws.data_ptr<float>(), B(out), cur());
  return out;
}
void post(torch::Tensor R, torch::Tensor y, torch::Tensor p) {
  hy4::ihc_post(B(R), B(y), p.data_ptr<float>(), int(R.size(0)), cur());
}
std::vector<torch::Tensor> rmsnorm(torch::Tensor a, c10::optional<torch::Tensor> b, torch::Tensor w, double eps) {
  auto out = torch::empty_like(a), sum = torch::empty_like(a);
  hy4::rmsnorm(B(a), Bo(b), B(w), int(a.size(0)), int(a.size(1)), float(eps), B(out), b ? B(sum) : nullptr, cur());
  return {out, sum};
}

// ms per call: median-ready list of `runs` timings of `iters` back-to-back calls each
std::vector<double> timeit(const std::function<void()>& f, int runs, int iters) {
  auto s = cur();
  f();
  std::vector<double> ms;
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  for (int r = 0; r < runs; r++) {
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; i++) f();
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float x;
    cudaEventElapsedTime(&x, a, b);
    ms.push_back(x / iters);
  }
  cudaEventDestroy(a), cudaEventDestroy(b);
  return ms;
}
// what: 0 pre (with post step), 1 pre (no post), 2 head (with post), 3 post alone, 4 rmsnorm(a + b), 5 rmsnorm(y) +
// pre (ihc_pre_norm), 6 the same with keep_y = false
std::vector<double> bench(int what, int h, torch::Tensor R, torch::Tensor y, torch::Tensor p, int runs) {
  const int T = int(R.size(0));
  auto ws = torch::empty({int64_t(hy4::ihc_ws_floats(T))}, R.options().dtype(torch::kFloat32));
  auto po = torch::empty({T, 4}, ws.options());
  auto inp = torch::empty({T, hy4::kHidden}, R.options());
  auto s = cur();
  std::function<void()> f;
  if (what == 0) f = [&] { hy4::ihc_pre(g_w.at(h), B(R), B(y), p.data_ptr<float>(), T, ws.data_ptr<float>(), po.data_ptr<float>(), B(inp), s); };
  if (what == 1) f = [&] { hy4::ihc_pre(g_w.at(h), B(R), nullptr, nullptr, T, ws.data_ptr<float>(), po.data_ptr<float>(), B(inp), s); };
  if (what == 2) f = [&] { hy4::ihc_head(g_w.at(h), B(R), B(y), p.data_ptr<float>(), T, ws.data_ptr<float>(), B(inp), s); };
  if (what == 3) f = [&] { hy4::ihc_post(B(R), B(y), p.data_ptr<float>(), T, s); };
  if (what == 4) f = [&] { hy4::rmsnorm(B(y), B(y), B(y), T, hy4::kHidden, 1e-5f, B(inp), nullptr, s); };
  auto yo = torch::empty_like(y);
  if (what == 5) f = [&] { hy4::ihc_pre_norm(g_w.at(h), B(R), B(y), B(y), B(yo), p.data_ptr<float>(), T, ws.data_ptr<float>(), po.data_ptr<float>(), B(inp), s); };
  if (what == 6) f = [&] { hy4::ihc_pre_norm(g_w.at(h), B(R), B(y), B(y), B(yo), p.data_ptr<float>(), T, ws.data_ptr<float>(), po.data_ptr<float>(), B(inp), s, false); };
  return timeit(f, runs, 20);
}

// correctly rounded fp32 fma on the CPU (broadcast by the caller), for the torch ports' FMA chains
torch::Tensor fma_cpu(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
  a = a.cpu().contiguous(), b = b.cpu().contiguous(), c = c.cpu().contiguous();
  TORCH_CHECK(a.numel() == b.numel() && a.numel() == c.numel());
  auto o = torch::empty_like(a);
  const float *x = a.data_ptr<float>(), *y = b.data_ptr<float>(), *z = c.data_ptr<float>();
  float* r = o.data_ptr<float>();
  const int64_t n = a.numel();
  at::parallel_for(0, n, 1 << 14, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; i++) r[i] = std::fmaf(x[i], y[i], z[i]);
  });
  return o;
}
void set_patch(const std::string& name, bool on) { hy4::patch::set(name, on); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("pre", &pre);
  m.def("head", &head);
  m.def("pre_norm", &pre_norm, py::arg("h"), py::arg("R"), py::arg("z"), py::arg("zw"), py::arg("post"),
        py::arg("keep_y") = true);
  m.def("post", &post);
  m.def("rmsnorm", &rmsnorm);
  m.def("bench", &bench);
  m.def("fma", &fma_cpu);
  m.def("set_patch", &set_patch);
}
