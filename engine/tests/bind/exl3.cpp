// Test binding for kernels/exl3 (exl3.h): reconstruct W', the rotation xh, the linear in its three output modes (fused
// or, with a workspace, tiled), and CUDA-event timing with an optional L2 flush between calls (tests/test_exl3.py).
// Patches switch by name (set_patch); bench_chain times back-to-back calls (where PDL acts).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/exl3/exl3.h"
#include "model/patches.h"


namespace {
using hy4::bf16;

hy4::Exl3Mat mat(const torch::Tensor& tr, const torch::Tensor& suh, const torch::Tensor& svh) {
  TORCH_CHECK(tr.is_cuda() && tr.is_contiguous() && tr.scalar_type() == torch::kInt16 && tr.dim() == 3, "trellis");
  TORCH_CHECK(suh.scalar_type() == torch::kHalf && svh.scalar_type() == torch::kHalf, "suh / svh fp16");
  hy4::Exl3Mat m;
  m.in = int(tr.size(0)) * 16, m.out = int(tr.size(1)) * 16, m.K = int(tr.size(2)) / 16;
  TORCH_CHECK(suh.numel() == m.in && svh.numel() == m.out, "suh / svh sizes");
  m.trellis = reinterpret_cast<const uint16_t*>(tr.data_ptr());
  m.suh = reinterpret_cast<const half*>(suh.data_ptr());
  m.svh = reinterpret_cast<const half*>(svh.data_ptr());
  return m;
}
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

int split(int in, int out) { return hy4::exl3_split(in, out); }

torch::Tensor reconstruct(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, int how) {
  const auto m = mat(tr, suh, svh);
  auto wp = torch::empty({m.in, m.out}, tr.options().dtype(torch::kHalf));
  hy4::exl3_reconstruct(m, reinterpret_cast<half*>(wp.data_ptr()), cur(), how);
  return wp;
}

torch::Tensor rotate(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x) {
  const auto m = mat(tr, suh, svh);
  const int M = int(x.size(0));
  auto xh = torch::empty({M, m.in}, x.options().dtype(torch::kHalf));
  auto* o = reinterpret_cast<half*>(xh.data_ptr());
  if (x.scalar_type() == torch::kFloat32) hy4::exl3_rotate(m, x.data_ptr<float>(), M, int(x.stride(0)), o, cur());
  else hy4::exl3_rotate(m, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), o, cur());
  return xh;
}

// mode 0: fp32 out · 1: bf16 out · 2: y += (y given). ws: use a workspace (tiled path at M > 64)
void call(const hy4::Exl3Mat& m, const torch::Tensor& x, int mode, torch::Tensor& y, void* ws, cudaStream_t st = nullptr) {
  const int M = int(x.size(0)), ld = int(x.stride(0));
  auto cur = [st] { return st ? st : c10::cuda::getCurrentCUDAStream().stream(); };
  const bool f = x.scalar_type() == torch::kFloat32;
  const auto* xb = reinterpret_cast<const bf16*>(x.data_ptr());
  const float* xf = f ? x.data_ptr<float>() : nullptr;
  if (mode == 0) {
    if (f) hy4::exl3_linear(m, xf, M, ld, y.data_ptr<float>(), cur(), ws);
    else hy4::exl3_linear(m, xb, M, ld, y.data_ptr<float>(), cur(), ws);
  } else if (mode == 1) {
    auto* yb = reinterpret_cast<bf16*>(y.data_ptr());
    if (f) hy4::exl3_linear(m, xf, M, ld, yb, cur(), ws);
    else hy4::exl3_linear(m, xb, M, ld, yb, cur(), ws);
  } else {
    if (f) hy4::exl3_linear_acc(m, xf, M, ld, y.data_ptr<float>(), cur(), ws);
    else hy4::exl3_linear_acc(m, xb, M, ld, y.data_ptr<float>(), cur(), ws);
  }
}

torch::Tensor linear(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int mode, bool use_ws,
                     c10::optional<torch::Tensor> y0) {
  const auto m = mat(tr, suh, svh);
  const int M = int(x.size(0));
  TORCH_CHECK(x.stride(1) == 1 && x.size(1) == m.in, "x [M, in]");
  torch::Tensor y = mode == 2 ? y0.value() : torch::empty({M, m.out}, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat32));
  torch::Tensor ws;
  if (use_ws) ws = torch::empty({int64_t(hy4::exl3_ws_bytes(m, M)) + 16}, x.options().dtype(torch::kUInt8));
  call(m, x, mode, y, use_ws ? ws.data_ptr() : nullptr);
  return y;
}

// ms per call (CUDA events around the call only), runs calls; flush > 0: read that many bytes first (L2 cold, and clean:
// a write flush would leave dirty lines whose write-back lands inside the timed call)
std::vector<double> bench(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int mode, bool use_ws,
                          int runs, int64_t flush) {
  const auto m = mat(tr, suh, svh);
  const int M = int(x.size(0));
  auto y = torch::zeros({M, m.out}, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat32));
  torch::Tensor ws, fl;
  if (use_ws) ws = torch::empty({int64_t(hy4::exl3_ws_bytes(m, M)) + 16}, x.options().dtype(torch::kUInt8));
  if (flush > 0) fl = torch::ones({flush / 4}, x.options().dtype(torch::kFloat32));
  void* wsp = use_ws ? ws.data_ptr() : nullptr;
  auto s = cur();
  call(m, x, mode, y, wsp);  // warm-up
  torch::Tensor sink;
  if (flush > 0) sink = fl.sum();
  std::vector<double> out;
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  for (int i = 0; i < runs; i++) {
    if (flush > 0) sink = fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(e0, s));
    call(m, x, mode, y, wsp);
    C10_CUDA_CHECK(cudaEventRecord(e1, s));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    out.push_back(ms);
  }
  C10_CUDA_CHECK(cudaEventDestroy(e0));
  C10_CUDA_CHECK(cudaEventDestroy(e1));
  return out;
}

// ms per call of a back-to-back chain (no event, flush or sync between calls): calls cycle over the weight copies trs
// (together larger than L2, so every call streams from DRAM), one workspace; median over runs of (chain time / calls)
std::vector<double> bench_chain(std::vector<torch::Tensor> trs, torch::Tensor suh, torch::Tensor svh, torch::Tensor x,
                                int mode, int calls, int runs) {
  std::vector<hy4::Exl3Mat> ms;
  for (auto& t : trs) ms.push_back(mat(t, suh, svh));
  const int M = int(x.size(0));
  auto y = torch::zeros({M, ms[0].out}, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat32));
  auto ws = torch::empty({int64_t(hy4::exl3_ws_bytes(ms[0], M)) + 16}, x.options().dtype(torch::kUInt8));
  auto s = cur();
  for (auto& m : ms) call(m, x, mode, y, ws.data_ptr());  // warm-up
  std::vector<double> out;
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  for (int r = 0; r < runs; r++) {
    C10_CUDA_CHECK(cudaEventRecord(e0, s));
    for (int i = 0; i < calls; i++) call(ms[i % ms.size()], x, mode, y, ws.data_ptr());
    C10_CUDA_CHECK(cudaEventRecord(e1, s));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    float t = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
    out.push_back(t / calls);
  }
  C10_CUDA_CHECK(cudaEventDestroy(e0));
  C10_CUDA_CHECK(cudaEventDestroy(e1));
  return out;
}

// bench_chain's calls captured as one CUDA graph (as the engine's step graph runs them: no CPU launch cost, PDL edges
// kept); median over runs of (graph time / calls). Patches are read at capture.
// pred: 1 = an ordinary (non-PDL) kernel before each call (exl3_rotate of x into a scratch: the model's predecessors —
// norms, attention pieces — do not trigger their dependents early); 2 = that kernel alone (to subtract)
std::vector<double> bench_graph(std::vector<torch::Tensor> trs, torch::Tensor suh, torch::Tensor svh, torch::Tensor x,
                                int mode, int calls, int runs, int pred) {
  std::vector<hy4::Exl3Mat> ms;
  for (auto& t : trs) ms.push_back(mat(t, suh, svh));
  const int M = int(x.size(0));
  auto y = torch::zeros({M, ms[0].out}, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat32));
  auto ws = torch::empty({int64_t(hy4::exl3_ws_bytes(ms[0], M)) + 16}, x.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  cudaStream_t s;
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto xh = torch::empty({M, ms[0].in}, x.options().dtype(torch::kHalf));
  auto one = [&](int i) {
    const auto& m = ms[i % ms.size()];
    if (pred) {
      auto* o = reinterpret_cast<half*>(xh.data_ptr());
      if (x.scalar_type() == torch::kFloat32) hy4::exl3_rotate(m, x.data_ptr<float>(), M, int(x.stride(0)), o, s);
      else hy4::exl3_rotate(m, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), o, s);
    }
    if (pred != 2) call(m, x, mode, y, ws.data_ptr(), s);
  };
  for (int i = 0; i < int(ms.size()); i++) one(i);  // warm-up (lazy setups outside the capture)
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  cudaGraph_t g;
  cudaGraphExec_t ge;
  C10_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < calls; i++) one(i);
  C10_CUDA_CHECK(cudaStreamEndCapture(s, &g));
  C10_CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  C10_CUDA_CHECK(cudaGraphLaunch(ge, s));
  std::vector<double> out;
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  for (int r = 0; r < runs; r++) {
    C10_CUDA_CHECK(cudaEventRecord(e0, s));
    C10_CUDA_CHECK(cudaGraphLaunch(ge, s));
    C10_CUDA_CHECK(cudaEventRecord(e1, s));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    float t = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
    out.push_back(t / calls);
  }
  C10_CUDA_CHECK(cudaEventDestroy(e0));
  C10_CUDA_CHECK(cudaEventDestroy(e1));
  C10_CUDA_CHECK(cudaGraphExecDestroy(ge));
  C10_CUDA_CHECK(cudaGraphDestroy(g));
  C10_CUDA_CHECK(cudaStreamDestroy(s));
  return out;
}

void set_patch(const std::string& name, bool on) { hy4::patch::set(name, on); }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("split", &split);
  mod.def("reconstruct", &reconstruct);
  mod.def("rotate", &rotate);
  mod.def("linear", &linear, pybind11::arg("tr"), pybind11::arg("suh"), pybind11::arg("svh"), pybind11::arg("x"),
          pybind11::arg("mode") = 0, pybind11::arg("use_ws") = false, pybind11::arg("y0") = pybind11::none());
  mod.def("bench", &bench);
  mod.def("bench_chain", &bench_chain);
  mod.def("bench_graph", &bench_graph);
  mod.def("set_patch", &set_patch);
  mod.def("init", &hy4::exl3_init);
}
