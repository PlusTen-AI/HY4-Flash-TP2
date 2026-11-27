// Test binding for kernels/engram (engram.h): embedding, hash, table load + lookup, projection, gated update on torch
// tensors, and CUDA-event timing (tests/test_engram.py).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <functional>
#include <vector>

#include "kernels/engram/engram.h"
#include "model/patches.h"

namespace {
using hy4::bf16;
std::vector<hy4::EngramTable> g_tab;
std::vector<hy4::EngramProj> g_proj;
std::vector<hy4::EngramGate> g_gate;
std::vector<hy4::EngramHash> g_hash;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf16* B(const torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
half* H(const torch::Tensor& t) { return reinterpret_cast<half*>(t.data_ptr()); }
const uint16_t* U(const torch::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.data_ptr()); }
torch::Tensor cpu(torch::Tensor t) { return t.cpu().contiguous(); }

// ids int32 cuda [T]; returns (R [T,4,3072] bf16, e16 [T,3072] fp16)
std::vector<torch::Tensor> embed(torch::Tensor trellis, torch::Tensor signs, torch::Tensor ids) {
  const int T = int(ids.numel());
  auto R = torch::empty({T, 4, hy4::kHidden}, ids.options().dtype(torch::kBFloat16));
  auto e = torch::empty({T, hy4::kHidden}, ids.options().dtype(torch::kFloat16));
  hy4::embed(U(trellis), H(signs), ids.data_ptr<int>(), T, B(R), H(e), cur());
  return {R, e};
}

// lookup int32 [V]; mult [4,3], prime [4,16], off [4,16] int64 (CPU)
int hash_make(torch::Tensor lookup, torch::Tensor mult, torch::Tensor prime, torch::Tensor off) {
  lookup = cpu(lookup), mult = cpu(mult), prime = cpu(prime), off = cpu(off);
  g_hash.push_back(hy4::engram_hash_make(lookup.data_ptr<int32_t>(),
                                         reinterpret_cast<const int64_t(*)[3]>(mult.data_ptr<int64_t>()),
                                         reinterpret_cast<const int64_t(*)[16]>(prime.data_ptr<int64_t>()),
                                         reinterpret_cast<const int64_t(*)[16]>(off.data_ptr<int64_t>())));
  return int(g_hash.size()) - 1;
}
torch::Tensor hash(int h, torch::Tensor ids, torch::Tensor starts, torch::Tensor look) {
  const int T = int(ids.numel());
  auto out = torch::empty({4, T, 16}, ids.options());
  hy4::engram_hash(g_hash.at(h), ids.data_ptr<int>(), T, starts.data_ptr<int>(), int(starts.numel()) - 1,
                   look.data_ptr<int>(), out.data_ptr<int>(), cur());
  return out;
}

// returns handle; info: row0, row1, load seconds, O_DIRECT used
int table_load(const std::string& file, int layer, int rank, int mode) {
  g_tab.push_back(hy4::engram_table_load(file, layer, rank, mode));
  return int(g_tab.size()) - 1;
}
std::vector<double> table_info(int h) {
  const auto& t = g_tab.at(h);
  return {double(t.row0), double(t.row1), t.load_s, t.direct ? 1.0 : 0.0};
}
std::vector<torch::Tensor> table_meta(int h) {
  const auto& t = g_tab.at(h);
  auto o = torch::TensorOptions().dtype(torch::kInt64);
  return {torch::from_blob((void*)t.mult, {3}, o).clone(), torch::from_blob((void*)t.prime, {16}, o).clone(),
          torch::from_blob((void*)t.off, {16}, o).clone()};
}
void table_free(int h) { hy4::engram_table_free(g_tab.at(h)); }
// hashes int32 cuda [T,16]; head_norm fp16 cuda [16,96]; returns (X [T,768] bf16, rows [T,8,96] fp16)
std::vector<torch::Tensor> lookup(int h, torch::Tensor head_norm, torch::Tensor hashes, int rank) {
  const int T = int(hashes.size(0));
  auto X = torch::empty({T, hy4::kEngramRankK}, hashes.options().dtype(torch::kBFloat16));
  auto rows = torch::empty({T, 8, 96}, hashes.options().dtype(torch::kFloat16));
  hy4::engram_lookup(g_tab.at(h), H(head_norm), hashes.data_ptr<int>(), rank, T, B(X), H(rows), cur());
  return {X, rows};
}

int proj_make(torch::Tensor kw, torch::Tensor vw, torch::Tensor kb, torch::Tensor vb, int rank) {
  kw = cpu(kw), vw = cpu(vw), kb = cpu(kb), vb = cpu(vb);
  g_proj.push_back(hy4::engram_proj_make(U(kw), U(vw), U(kb), U(vb), rank));
  return int(g_proj.size()) - 1;
}
torch::Tensor proj(int h, torch::Tensor X) {
  const int T = int(X.size(0));
  auto P = torch::empty({T, hy4::kEngramProjN}, X.options());
  hy4::engram_proj(g_proj.at(h), B(X), T, B(P), cur());
  return P;
}

int gate_make(torch::Tensor nk, torch::Tensor nq, torch::Tensor bs, torch::Tensor gamma) {
  nk = cpu(nk), nq = cpu(nq), bs = cpu(bs), gamma = cpu(gamma);
  g_gate.push_back(hy4::engram_gate_make(U(nk), U(nq), U(bs), U(gamma)));
  return int(g_gate.size()) - 1;
}
void update(int h, torch::Tensor R, torch::Tensor P, torch::Tensor hashes) {
  hy4::engram_update(g_gate.at(h), B(R), B(P), hashes.data_ptr<int>(), int(R.size(0)), cur());
}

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
// what: 0 embed(ids) · 1 hash(ids, starts, look) · 2 lookup(table h, hashes) · 3 proj(h, X) · 4 update(h, R, P, hashes)
std::vector<double> bench(int what, int h, std::vector<torch::Tensor> a, int runs) {
  auto s = cur();
  std::function<void()> f;
  torch::Tensor o1, o2;
  if (what == 0) {  // a: trellis, signs, ids
    const int T = int(a[2].numel());
    o1 = torch::empty({T, 4, hy4::kHidden}, a[2].options().dtype(torch::kBFloat16));
    f = [&, T] { hy4::embed(U(a[0]), H(a[1]), a[2].data_ptr<int>(), T, B(o1), nullptr, s); };
  } else if (what == 1) {  // a: ids, starts, look
    const int T = int(a[0].numel());
    o1 = torch::empty({4, T, 16}, a[0].options());
    f = [&, T] {
      hy4::engram_hash(g_hash.at(h), a[0].data_ptr<int>(), T, a[1].data_ptr<int>(), int(a[1].numel()) - 1,
                       a[2].data_ptr<int>(), o1.data_ptr<int>(), s);
    };
  } else if (what == 2) {  // a: head_norm, hashes; h = table, rank in a[2][0]
    const int T = int(a[1].size(0)), rank = int(a[2].item<int>());
    o1 = torch::empty({T, hy4::kEngramRankK}, a[1].options().dtype(torch::kBFloat16));
    f = [&, T, rank] { hy4::engram_lookup(g_tab.at(h), H(a[0]), a[1].data_ptr<int>(), rank, T, B(o1), nullptr, s); };
  } else if (what == 3) {  // a: X
    const int T = int(a[0].size(0));
    o1 = torch::empty({T, hy4::kEngramProjN}, a[0].options());
    f = [&, T] { hy4::engram_proj(g_proj.at(h), B(a[0]), T, B(o1), s); };
  } else {  // a: R, P, hashes
    const int T = int(a[0].size(0));
    f = [&, T] { hy4::engram_update(g_gate.at(h), B(a[0]), B(a[1]), a[2].data_ptr<int>(), T, s); };
  }
  return timeit(f, runs, 10);
}
void set_patch(const std::string& name, bool on) { hy4::patch::set(name, on); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("embed", &embed);
  m.def("hash_make", &hash_make);
  m.def("hash", &hash);
  m.def("table_load", &table_load);
  m.def("table_info", &table_info);
  m.def("table_meta", &table_meta);
  m.def("table_free", &table_free);
  m.def("lookup", &lookup);
  m.def("proj_make", &proj_make);
  m.def("proj", &proj);
  m.def("gate_make", &gate_make);
  m.def("update", &update);
  m.def("bench", &bench);
  m.def("set_patch", &set_patch);
}
