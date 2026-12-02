// Test binding for the MLA attention family (engine/src/kernels/attn/attn.cu): every entry point of attn.h on
// caller-owned tensors (empty tensor = null pointer), and an L2 flush for cold timing.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <functional>
#include <memory>

#include "core/kv_pool.h"
#include "kernels/attn/attn.h"
#include "model/patches.h"

namespace {
using hy4::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf16* B(const torch::Tensor& t) { return t.defined() && t.numel() ? reinterpret_cast<bf16*>(t.data_ptr()) : nullptr; }
float* F(const torch::Tensor& t) { return t.defined() && t.numel() ? t.data_ptr<float>() : nullptr; }
const hy4::AttnRow* R(const torch::Tensor& m) {
  TORCH_CHECK(m.dtype() == torch::kInt32 && m.dim() == 2 && m.size(1) == 5 && m.is_contiguous());
  return reinterpret_cast<const hy4::AttnRow*>(m.data_ptr<int>());
}
// cache [slots, rows, 576] bf16 (or empty)
hy4::AttnCache C(const torch::Tensor& kv, int ring, int split, int rank) {
  hy4::AttnCache c;
  if (kv.numel()) {
    TORCH_CHECK(kv.dim() == 3 && kv.size(2) == hy4::kKvRow && kv.is_contiguous());
    c.kv = B(kv), c.rows = kv.size(1);
  }
  c.ring = ring, c.split = split, c.rank = rank;
  return c;
}
hy4::AttnWkvb W(const torch::Tensor& uk_hi, const torch::Tensor& uk_lo, const torch::Tensor& uv_hi,
                const torch::Tensor& uv_lo, int heads) {
  hy4::AttnWkvb w;
  w.uk_hi = B(uk_hi), w.uk_lo = B(uk_lo), w.uv_hi = B(uv_hi), w.uv_lo = B(uv_lo), w.heads = heads;
  return w;
}

// kvb fp16 [H·448, 512] → uk_hi, uk_lo [H, 512, 192], uv_hi, uv_lo [H, 256, 512], any lo non-zero
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool> wkvb_prep(torch::Tensor kvb) {
  TORCH_CHECK(kvb.dtype() == torch::kFloat16 && kvb.size(1) == 512 && kvb.size(0) % 448 == 0 && kvb.is_contiguous());
  const int H = int(kvb.size(0) / 448);
  auto o = kvb.options().dtype(torch::kBFloat16);
  auto uk_hi = torch::empty({H, 512, 192}, o), uk_lo = torch::empty({H, 512, 192}, o);
  auto uv_hi = torch::empty({H, 256, 512}, o), uv_lo = torch::empty({H, 256, 512}, o);
  const bool lo = hy4::attn_wkvb_prep(reinterpret_cast<const half*>(kvb.data_ptr()), H, B(uk_hi), B(uk_lo), B(uv_hi),
                                      B(uv_lo), st());
  return {uk_hi, uk_lo, uv_hi, uv_lo, lo};
}

void prep(torch::Tensor cq, torch::Tensor wq, torch::Tensor cq_out, torch::Tensor kv, torch::Tensor wkv,
          torch::Tensor rows, double theta, torch::Tensor cache, int ring, int split, int rank, torch::Tensor krow) {
  hy4::attn_prep(B(cq), cq.numel() ? int(cq.stride(0)) : 0, B(wq), B(cq_out), cq_out.numel() ? int(cq_out.stride(0)) : 0,
                 B(kv), int(kv.stride(0)), B(wkv), R(rows), int(rows.size(0)), float(theta), C(cache, ring, split, rank),
                 B(krow), st());
}

torch::Tensor q_absorb(torch::Tensor q, torch::Tensor uk_hi, torch::Tensor uk_lo, torch::Tensor rows, double theta) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 256 && q.is_contiguous());
  const int M = int(q.size(0)), H = int(q.size(1));
  auto q576 = torch::empty({M, H, 576}, q.options());
  hy4::attn_q_absorb(B(q), W(uk_hi, uk_lo, {}, {}, H), R(rows), M, float(theta), B(q576), st());
  return q576;
}

torch::Tensor g_ws;
constexpr int64_t kCanary = int64_t(1) << 20;  // bytes past the workspace, 0xA5: an overflow shows there
size_t g_ws_n = 0;
// mode 0: o bf16 [M, nh, 512] · 1: o and o32 · 2: part fp32 [nh/16, M, slab]
std::vector<torch::Tensor> core(torch::Tensor q576, int h0, int nh, torch::Tensor sink, torch::Tensor list,
                                torch::Tensor krow, torch::Tensor rows, torch::Tensor cache, int ring, int split,
                                int rank, int mode, bool exact_p) {
  const int M = int(rows.size(0)), H = int(q576.size(1));
  const int ld = list.numel() ? int(list.size(1)) : 0;
  if (!g_ws.defined()) {  // the engine's way (model.cc aws_): sized once, with the patches as they are now
    g_ws_n = hy4::attn_core_ws_bytes(64, 64, hy4::kAttnMaxList);
    g_ws = torch::zeros({int64_t(g_ws_n) + kCanary}, q576.options().dtype(torch::kUInt8));
    g_ws.narrow(0, int64_t(g_ws_n), kCanary).fill_(0xA5);
  }
  auto fo = q576.options().dtype(torch::kFloat32);
  torch::Tensor o, o32, part;
  if (mode == 2) part = torch::empty({nh / 16, M, hy4::kAttnSlab}, fo);
  else o = torch::empty({M, nh, 512}, q576.options());
  if (mode == 1) o32 = torch::empty({M, nh, 512}, fo);
  hy4::attn_core(B(q576), H, h0, nh, F(sink), list.numel() ? list.data_ptr<int>() : nullptr, ld, B(krow), R(rows), M,
                 C(cache, ring, split, rank), mode == 2 ? nullptr : B(o), mode == 1 ? F(o32) : nullptr,
                 mode == 2 ? F(part) : nullptr, g_ws.data_ptr(), st(), exact_p);
  if (mode == 2) return {part};
  if (mode == 1) return {o, o32};
  return {o};
}

std::vector<torch::Tensor> merge2(torch::Tensor pa, torch::Tensor pb, torch::Tensor sink) {
  const int M = int(pa.size(0));
  auto o = torch::empty({M, 16, 512}, pa.options().dtype(torch::kBFloat16));
  auto o32 = torch::empty({M, 16, 512}, pa.options());
  hy4::attn_merge2(F(pa), F(pb), F(sink), M, B(o), F(o32), st());
  return {o, o32};
}

torch::Tensor out(torch::Tensor o, torch::Tensor uv_hi, torch::Tensor uv_lo, torch::Tensor gate) {
  const int M = int(o.size(0)), H = int(o.size(1));
  auto y = torch::empty({M, H * 256}, o.options());
  hy4::attn_out(B(o), W({}, {}, uv_hi, uv_lo, H), B(gate), int(gate.stride(0)), M, B(y), H * 256, st());
  return y;
}

void ring_store(torch::Tensor krow, torch::Tensor rows, torch::Tensor cache, int ring) {
  hy4::attn_ring_store(B(krow), R(rows), int(rows.size(0)), C(cache, ring, 1, 0), st());
}

// a big cache [arrays, rows, 576] bf16, zeroed: kind 0 cudaMalloc · 1 cudaMallocManaged (preferred location + accessed
// by this GPU) · 2 KvPool (VMM 2 MiB chunks, one reservation of `arrays` arrays, as the engine's slots × layers)
std::unique_ptr<hy4::KvPool> g_pool;
torch::Tensor big_cache(int64_t arrays, int64_t rows, int kind) {
  const size_t per = size_t(rows) * hy4::kKvRow * 2, tot = per * arrays;
  int dev = 0;
  cudaGetDevice(&dev);
  void* p = nullptr;
  std::function<void(void*)> del = [](void*) {};
  if (kind == 0) {
    TORCH_CHECK(cudaMalloc(&p, tot) == cudaSuccess, "cudaMalloc");
    del = [](void* q) { cudaFree(q); };
  } else if (kind == 1) {
    TORCH_CHECK(cudaMallocManaged(&p, tot) == cudaSuccess, "cudaMallocManaged");
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice, loc.id = dev;
    TORCH_CHECK(cudaMemAdvise(p, tot, cudaMemAdviseSetPreferredLocation, loc) == cudaSuccess, "advise");
    TORCH_CHECK(cudaMemAdvise(p, tot, cudaMemAdviseSetAccessedBy, loc) == cudaSuccess, "advise");
    del = [](void* q) { cudaFree(q); };
  } else {
    TORCH_CHECK(per % hy4::KvPool::kChunk == 0, "rows × 1152 B must be whole chunks");
    g_pool = std::make_unique<hy4::KvPool>(tot / hy4::KvPool::kChunk);
    const int a0 = g_pool->add(per, int(arrays));
    for (int i = 0; i < arrays; i++) TORCH_CHECK(g_pool->grow(a0 + i, per, st()), "pool grow");
    p = g_pool->ptr(a0);
  }
  TORCH_CHECK(cudaMemsetAsync(p, 0, tot, st()) == cudaSuccess, "memset");
  return torch::from_blob(p, {arrays, rows, hy4::kKvRow}, del,
                          torch::dtype(torch::kBFloat16).device(torch::kCUDA, dev));
}
void pool_free() {
  cudaDeviceSynchronize();
  g_pool.reset();
}

void set_patch(const std::string& n, bool on) { hy4::patch::set(n, on); }
int64_t ws_bytes(int M, int nh, int ld) { return int64_t(hy4::attn_core_ws_bytes(M, nh, ld)); }
// true: nothing written past core's workspace since it was allocated
bool ws_intact() { return !g_ws.defined() || bool(g_ws.narrow(0, int64_t(g_ws_n), kCanary).eq(0xA5).all().item<bool>()); }
void dec_step(bool on) { hy4::attn_dec_step(on); }

// L2 flush by reading 256 MB (clean: a write flush leaves dirty lines whose write-back lands in the timed call)
torch::Tensor g_flush, g_sink;
void flush() {
  if (!g_flush.defined()) g_flush = torch::ones({int64_t(64) << 20}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  g_sink = g_flush.sum();
}

// P2023 attn_kvb12: the 12-bit copy of a kv_b's W_UK (fp16 [H·448, 512]) → a handle (−1: not built); q_absorb on it
std::vector<hy4::AttnWkvb> g_w12;
int wkvb_pack12(torch::Tensor kvb) {
  TORCH_CHECK(kvb.dtype() == torch::kFloat16 && kvb.size(1) == 512 && kvb.size(0) % 448 == 0 && kvb.is_contiguous());
  auto h = kvb.cpu();
  hy4::AttnWkvb w;
  auto alloc = [](void*, size_t n) {
    void* p = nullptr;
    TORCH_CHECK(cudaMalloc(&p, n) == cudaSuccess, "cudaMalloc");
    return p;
  };
  if (!hy4::attn_wkvb_pack12(reinterpret_cast<const uint16_t*>(h.data_ptr()), int(kvb.size(0) / 448), w, alloc, nullptr))
    return -1;
  g_w12.push_back(w);
  return int(g_w12.size()) - 1;
}
torch::Tensor q_absorb12(torch::Tensor q, torch::Tensor uk_hi, torch::Tensor rows, double theta, int hd) {
  const int M = int(q.size(0)), H = int(q.size(1));
  auto q576 = torch::empty({M, H, 576}, q.options());
  auto w = W(uk_hi, {}, {}, {}, H);
  if (hd >= 0) w.uk12 = g_w12.at(hd).uk12;
  hy4::attn_q_absorb(B(q), w, R(rows), M, float(theta), B(q576), st());
  return q576;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wkvb_prep", &wkvb_prep);
  m.def("prep", &prep);
  m.def("q_absorb", &q_absorb);
  m.def("core", &core);
  m.def("merge2", &merge2);
  m.def("out", &out);
  m.def("ring_store", &ring_store);
  m.def("flush", &flush);
  m.def("set_patch", &set_patch);
  m.def("ws_bytes", &ws_bytes);
  m.def("ws_intact", &ws_intact);
  m.def("dec_step", &dec_step);
  m.def("big_cache", &big_cache);
  m.def("pool_free", &pool_free);
  m.def("wkvb_pack12", &wkvb_pack12);
  m.def("q_absorb12", &q_absorb12);
}
