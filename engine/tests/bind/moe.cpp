// Test binding for kernels/moe (moe.h): pack one layer's experts for a rank, route, run the routed experts.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace {
hy4::MoeW g_w;
hy4::MoeScratch* g_s = nullptr;
std::vector<torch::Tensor> g_keep;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
const T* P(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }

// gate / up / down: CPU int16 [512, 96, 96, 8·k2] (the stored trellises; 64 = K 4, 56 = K 3.5, 48 = K 3) → (tgu, td) CPU int32
// for rank r
std::vector<torch::Tensor> pack(int rank, torch::Tensor gate, torch::Tensor up, torch::Tensor down) {
  TORCH_CHECK(gate.is_contiguous() && up.is_contiguous() && down.is_contiguous() && gate.dtype() == torch::kInt16);
  const int E = int(gate.size(0)), k2 = int(gate.size(3)) / 8;
  TORCH_CHECK(gate.size(3) % 8 == 0 && hy4::moe_k2_ok(k2) && up.sizes() == gate.sizes() && down.sizes() == gate.sizes());
  const size_t ngu = hy4::moe_tgu_words(k2), nd = hy4::moe_td_words(k2);
  auto tgu = torch::empty({E, int64_t(ngu)}, torch::kInt32);
  auto td = torch::empty({E, int64_t(nd)}, torch::kInt32);
  const size_t per = size_t(96) * 96 * 8 * k2;
  at::parallel_for(0, E, 1, [&](int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i)
      hy4::moe_pack_expert(rank, P<int16_t>(gate) + i * per, P<int16_t>(up) + i * per, P<int16_t>(down) + i * per,
                           reinterpret_cast<uint32_t*>(tgu.data_ptr()) + i * ngu,
                           reinterpret_cast<uint32_t*>(td.data_ptr()) + i * nd, k2);
  });
  return {tgu, td};
}

// P2712: a packed (tgu / td) CPU int32 tensor → pair-interleaved copy (moe_pair_interleave); set_il(True) for it
torch::Tensor interleave(torch::Tensor t, int k2) {
  TORCH_CHECK(!t.is_cuda() && t.dtype() == torch::kInt32 && hy4::moe_k2_ok(k2));
  auto o = t.contiguous().clone();
  const size_t pw = 2 * hy4::moe_tile_words(k2), n = size_t(o.numel()) / pw;
  TORCH_CHECK(n * pw == size_t(o.numel()));
  at::parallel_for(0, int64_t(n), 4096, [&](int64_t b, int64_t e) {
    hy4::moe_pair_interleave(reinterpret_cast<uint32_t*>(o.data_ptr()) + b * pw, size_t(e - b), k2);
  });
  return o;
}

// packed tiles (any tgu / td slice, CUDA int32, moe_tile_words(k2) a tile) → fp16 [n, 16, 16] as the kernels decode
torch::Tensor tile_dq(torch::Tensor tiles, int k2) {
  TORCH_CHECK(tiles.is_cuda() && tiles.is_contiguous() && hy4::moe_k2_ok(k2));
  const int n = int(tiles.numel() / hy4::moe_tile_words(k2));
  auto out = torch::empty({n, 16, 16}, tiles.options().dtype(torch::kFloat16));
  hy4::moe_tile_dequant(P<uint32_t>(tiles), n, k2, reinterpret_cast<half*>(out.data_ptr()), cur());
  return out;
}

// P2713: an interleaved packed tgu / td CPU int32 tensor [E, words] → quad copy (moe_quad_pack, `rows` k tile rows an expert)
torch::Tensor quad(torch::Tensor t, int k2, int rows) {
  TORCH_CHECK(!t.is_cuda() && t.dtype() == torch::kInt32 && hy4::moe_k2_ok(k2) && t.dim() == 2);
  auto o = t.contiguous().clone();
  at::parallel_for(0, o.size(0), 1, [&](int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i) hy4::moe_quad_pack(reinterpret_cast<uint32_t*>(o.data_ptr()) + i * o.size(1), rows, k2);
  });
  return o;
}
// swap the layer's expert tensors (same k2): P2712 pairs / P2713 quads
void set_w(torch::Tensor tgu, torch::Tensor td, bool il, bool q) {
  TORCH_CHECK(tgu.is_cuda() && td.is_cuda() && tgu.is_contiguous() && td.is_contiguous());
  g_keep.push_back(tgu), g_keep.push_back(td);
  g_w.tgu = P<uint32_t>(tgu), g_w.td = P<uint32_t>(td), g_w.il = il, g_w.quad = q;
}

void set_layer(torch::Tensor router, torch::Tensor bias, torch::Tensor tgu, torch::Tensor td, torch::Tensor suh_gu,
               torch::Tensor svh_gu, torch::Tensor suh_d, torch::Tensor svh_d) {
  g_keep = {router, bias, tgu, td, suh_gu, svh_gu, suh_d, svh_d};
  for (auto& t : g_keep) TORCH_CHECK(t.is_cuda() && t.is_contiguous());
  g_w.router = P<half>(router);
  g_w.bias = P<float>(bias);
  g_w.tgu = P<uint32_t>(tgu);
  g_w.td = P<uint32_t>(td);
  g_w.suh_gu = P<half>(suh_gu);
  g_w.svh_gu = P<half>(svh_gu);
  g_w.suh_d = P<half>(suh_d);
  g_w.svh_d = P<half>(svh_d);
  g_w.k2 = int(tgu.numel() / tgu.size(0) / int64_t(hy4::moe_tgu_words(1)));  // the tile format of pack() (8 / 7 / 6)
  TORCH_CHECK(hy4::moe_k2_ok(g_w.k2));
}

void scratch(int max_rows) {
  if (g_s) hy4::moe_scratch_free(g_s);
  g_s = hy4::moe_scratch(max_rows);
}

std::vector<torch::Tensor> route(torch::Tensor x) {
  const int T = int(x.size(0));
  auto ids = torch::empty({T, hy4::kTopK}, x.options().dtype(torch::kInt32));
  auto w = torch::empty({T, hy4::kTopK}, x.options().dtype(torch::kFloat32));
  hy4::moe_route(g_w, g_s, P<hy4::bf16>(x), T, ids.data_ptr<int>(), w.data_ptr<float>(), cur());
  return {ids, w};
}

torch::Tensor logits(int T) {
  auto l = torch::empty({T, hy4::kExperts}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cudaMemcpyAsync(l.data_ptr(), hy4::moe_logits(g_s), size_t(T) * hy4::kExperts * 4, cudaMemcpyDeviceToDevice, cur());
  return l;
}

torch::Tensor experts(torch::Tensor xl, torch::Tensor ids, torch::Tensor w) {
  const int T = int(xl.size(0));
  auto yl = torch::empty({T, hy4::kLatent}, xl.options());
  hy4::moe_experts(g_w, g_s, P<hy4::bf16>(xl), ids.data_ptr<int>(), w.data_ptr<float>(), T,
                   reinterpret_cast<hy4::bf16*>(yl.data_ptr()), cur());
  return yl;
}

int used() {
  int u = 0;
  cudaMemcpyAsync(&u, hy4::moe_used(g_s), 4, cudaMemcpyDeviceToHost, cur());
  cudaStreamSynchronize(cur());
  return u;
}
void set_patch(const std::string& name, bool on) { hy4::patch::set(name, on); }
void poison() { hy4::moe_scratch_poison(g_s, cur()); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack", &pack);
  m.def("tile_dq", &tile_dq);
  m.def("interleave", &interleave);
  m.def("set_il", [](bool v) { g_w.il = v; });
  m.def("quad", &quad);
  m.def("set_w", &set_w);
  m.def("set_layer", &set_layer);
  m.def("scratch", &scratch);
  m.def("route", &route);
  m.def("logits", &logits);
  m.def("experts", &experts);
  m.def("used", &used);
  m.def("set_patch", &set_patch);
  m.def("poison", &poison);
}
