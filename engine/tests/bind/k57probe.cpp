// Test binding for tests/k57_probe.cu (diagnostic, k57 worker): µs per call of the cut-down EXL3 stream loop.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

void k57_probe_launch(const void* t, float* out, int in, int nout, int K, int mode, int pf, int S, cudaStream_t st);

namespace {
// median over runs of (time of `calls` back-to-back launches cycling over trs) / calls, in ms
double run(std::vector<torch::Tensor> trs, int K, int mode, int pf, int S, int calls, int runs) {
  const int in = int(trs[0].size(0)) * 16, nout = int(trs[0].size(1)) * 16;
  auto out = torch::zeros({nout / 128 * S * 256}, trs[0].options().dtype(torch::kFloat32));
  auto s = c10::cuda::getCurrentCUDAStream().stream();
  for (auto& t : trs) k57_probe_launch(t.data_ptr(), out.data_ptr<float>(), in, nout, K, mode, pf, S, s);
  std::vector<double> v;
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  for (int r = 0; r < runs; r++) {
    C10_CUDA_CHECK(cudaEventRecord(e0, s));
    for (int i = 0; i < calls; i++)
      k57_probe_launch(trs[i % trs.size()].data_ptr(), out.data_ptr<float>(), in, nout, K, mode, pf, S, s);
    C10_CUDA_CHECK(cudaEventRecord(e1, s));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    float t = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
    v.push_back(t / calls);
  }
  C10_CUDA_CHECK(cudaEventDestroy(e0));
  C10_CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) { mod.def("run", &run); }
