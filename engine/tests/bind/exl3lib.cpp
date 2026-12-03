// Test binding for the EXL3 format policy of the expert library (kernels/expert/fmt_exl3.cuh; kernels:
// tests/bind/exl3lib_k.cu), for engine/tests/lib_check.py: random trellis words in, every decoded / rotated / multiplied
// value out (outputs poisoned 0xFF before each call).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

namespace exl3t {
void rot(const void* x, const void* suh, int rows, int K, void* xh, cudaStream_t s);
int words(int k2);
void gemm(int k2, bool il, bool f32, const uint32_t* w, const void* xh, const void* svh, int K, int N, uint32_t* frag,
          void* y, cudaStream_t s);
void ref(int K, const uint32_t* tiles, int n, int form, uint16_t* out, cudaStream_t s);
}  // namespace exl3t

namespace {
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
torch::Tensor poison(torch::Tensor t) {
  C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  return t;
}
void chk(const torch::Tensor& t, at::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "tensor: cuda, contiguous, dtype");
}

// x bf16 [16, K], suh fp16 [K], svh fp16 [N], w int32 [K/16, N/32, 2 kW] (pairs; il: word-interleaved) →
// [xh fp16 [16, K], frag int32 [K/16, N/16, 32, 4], y fp32 | bf16 [16, N]]
std::vector<torch::Tensor> gemm(int k2, bool il, bool f32, torch::Tensor w, torch::Tensor x, torch::Tensor suh,
                                torch::Tensor svh) {
  chk(w, torch::kInt32), chk(x, torch::kBFloat16), chk(suh, torch::kHalf), chk(svh, torch::kHalf);
  const int K = int(x.size(1)), N = int(svh.numel());
  TORCH_CHECK(x.size(0) == 16 && K % 128 == 0 && N % 128 == 0 && suh.numel() == K, "x [16, K], K and N multiples of 128");
  TORCH_CHECK(w.numel() == int64_t(K / 16) * (N / 32) * 2 * exl3t::words(k2), "w: K/16 · N/32 tile pairs");
  auto xh = poison(torch::empty({16, K}, x.options().dtype(torch::kHalf)));
  auto frag = poison(torch::empty({K / 16, N / 16, 32, 4}, w.options()));
  auto y = poison(torch::empty({16, N}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16)));
  exl3t::rot(x.data_ptr(), suh.data_ptr(), 16, K, xh.data_ptr(), cur());
  exl3t::gemm(k2, il, f32, reinterpret_cast<const uint32_t*>(w.data_ptr()), xh.data_ptr(), svh.data_ptr(), K, N,
              reinterpret_cast<uint32_t*>(frag.data_ptr()), y.data_ptr(), cur());
  return {xh, frag, y};
}

// tiles int32 [n, 8K] (integer K 3 / 4) → fp16 bits int16 [n, 256] by ring position (form 0 state + mul1, 1 dq4, 2 dq2x2)
torch::Tensor ref(int K, torch::Tensor tiles, int form) {
  chk(tiles, torch::kInt32);
  TORCH_CHECK((K == 3 || K == 4) && tiles.size(-1) == 8 * K, "K 3 / 4, tiles [n, 8K]");
  const int n = int(tiles.numel() / (8 * K));
  auto out = poison(torch::empty({n, 256}, tiles.options().dtype(torch::kInt16)));
  exl3t::ref(K, reinterpret_cast<const uint32_t*>(tiles.data_ptr()), n, form,
             reinterpret_cast<uint16_t*>(out.data_ptr()), cur());
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("words", &exl3t::words);
  m.def("gemm", &gemm);
  m.def("ref", &ref);
}
