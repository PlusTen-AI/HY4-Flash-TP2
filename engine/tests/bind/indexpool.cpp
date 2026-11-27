// Test binding for the IndexPool family (engine/src/kernels/indexpool/indexpool.cu): every stage on caller-owned
// tensors (projection, pooling + tail ring, query RFQ, scores, local selection, rank merge + expand), and a key cache
// placed in KvPool (VMM 2 MiB chunks) memory as the engine allocates it, for timing (tests/test_indexpool.py).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <memory>
#include <vector>

#include "core/kv_pool.h"
#include "kernels/indexpool/indexpool.h"
#include "model/patches.h"

namespace {
using hy4::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
T* P(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

const hy4::IdxSeq* S(const torch::Tensor& s) {
  TORCH_CHECK(s.dtype() == torch::kInt32 && s.dim() == 2 && s.size(1) == 4 && s.is_contiguous());
  return P<const hy4::IdxSeq>(s);
}
// w: [proj (fp16 [3072,144]), tk_norm (bf16), pool (fp32 packed), ape, key_norm, inv, proj_nk (fp16 [144,3072])]
hy4::IdxW W(const std::vector<torch::Tensor>& w) {
  hy4::IdxW r;
  r.proj = P<const half>(w[0]), r.tk_norm = P<const bf16>(w[1]), r.pool = P<const float>(w[2]);
  r.ape = P<const float>(w[3]), r.key_norm = P<const float>(w[4]), r.inv = P<const float>(w[5]);
  r.proj_nk = P<const half>(w[6]);
  return r;
}
// pool uint8 [slots, pages, 8448], tail bf16 [slots, 16, 128]
hy4::IdxCache C(torch::Tensor pool, torch::Tensor tail, int rank, int nrank) {
  TORCH_CHECK(pool.dim() == 3 && pool.size(2) == hy4::kIdxPage && tail.size(1) == hy4::kIdxRing);
  hy4::IdxCache c;
  c.pool = P<uint8_t>(pool), c.tail = P<bf16>(tail), c.slot_pages = pool.size(1), c.rank = rank, c.nrank = nrank;
  return c;
}

torch::Tensor rope_inv(double theta) {
  auto v = torch::empty({32}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  hy4::idx_rope_inv(P<float>(v), float(theta), st());
  return v;
}
std::vector<torch::Tensor> pack(torch::Tensor tk, torch::Tensor hwp, torch::Tensor wv, torch::Tensor wg) {
  auto proj = torch::empty({hy4::kHidden, hy4::kIdxProjN}, tk.options());
  auto proj_nk = torch::empty({hy4::kIdxProjN, hy4::kHidden}, tk.options());
  auto pool = torch::empty({128, 32, 8}, wv.options());
  hy4::idx_pack(P<const half>(tk), P<const half>(hwp), P<const float>(wv), P<const float>(wg), P<half>(proj),
                P<half>(proj_nk), P<float>(pool), st());
  return {proj, pool, proj_nk};
}
std::vector<torch::Tensor> proj(torch::Tensor x, std::vector<torch::Tensor> w) {
  const int M = int(x.size(0));
  auto y = torch::empty({M, hy4::kIdxProjN}, x.options().dtype(torch::kFloat32));
  auto kt = torch::empty({M, 128}, x.options());
  auto hw = torch::empty({M, 16}, x.options());
  hy4::idx_proj(P<const bf16>(x), M, W(w), P<float>(y), P<bf16>(kt), P<bf16>(hw), st());
  return {kt, hw, y};
}
void pool(torch::Tensor kt, torch::Tensor seqs, std::vector<torch::Tensor> w, torch::Tensor pl, torch::Tensor tail,
          int rank, int nrank) {
  hy4::idx_pool(P<const bf16>(kt), S(seqs), int(seqs.size(0)), int(kt.size(0)), W(w), C(pl, tail, rank, nrank), st());
}
std::vector<torch::Tensor> query(torch::Tensor qi, torch::Tensor hw, torch::Tensor seqs, std::vector<torch::Tensor> w) {
  const int M = int(qi.size(0));
  auto q8 = torch::empty({M, 16, 128}, qi.options().dtype(torch::kUInt8));
  auto wq = torch::empty({M, 16}, qi.options().dtype(torch::kFloat32));
  hy4::idx_query(P<const bf16>(qi), P<const bf16>(hw), S(seqs), int(seqs.size(0)), M, W(w), P<uint8_t>(q8),
                 P<float>(wq), st());
  return {q8, wq};
}
torch::Tensor score(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int r0, int rows, int max_pos,
                    torch::Tensor pl, torch::Tensor tail, int rank, int nrank) {
  const int ldl = hy4::idx_score_ld(max_pos, rank, nrank);
  auto L = torch::full({rows, ldl}, std::nan(""), wq.options());
  hy4::idx_score(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), r0, rows, max_pos,
                 C(pl, tail, rank, nrank), P<float>(L), ldl, st());
  return L;
}
void score_into(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int r0, int rows, int max_pos, torch::Tensor pl,
                torch::Tensor tail, int rank, int nrank, torch::Tensor L) {
  hy4::idx_score(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), r0, rows, max_pos,
                 C(pl, tail, rank, nrank), P<float>(L), int(L.size(1)), st());
}
void score2_into(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int r0, int rows, int max_pos, torch::Tensor pl,
                 torch::Tensor tail, int rank, int nrank, torch::Tensor L) {
  hy4::idx_score_p330(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), r0, rows, max_pos,
                      C(pl, tail, rank, nrank), P<float>(L), int(L.size(1)), st());
}
void set_patch(const std::string& name, bool on) { hy4::patch::set(name, on); }
void p330_st(int st, int rows, int min_n) { hy4::idx_p330_st(st, rows, min_n); }
std::vector<double> p330_prof(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, torch::Tensor pl,
                              torch::Tensor tail, int rank, int nrank, torch::Tensor cand, torch::Tensor ws) {
  float ms[5];
  hy4::idx_p330_prof(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), int(q8.size(0)), max_pos,
                     C(pl, tail, rank, nrank), P<hy4::IdxCand>(cand), ws.data_ptr(), size_t(ws.numel()), st(), ms);
  return std::vector<double>(ms, ms + 5);
}
int64_t ws_bytes(int rows, int max_pos, int nrank) { return int64_t(hy4::idx_ws_bytes(rows, max_pos, nrank)); }
// cand [M, 512, 2] int32 (key bits, g)
void select_local(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, torch::Tensor pl, torch::Tensor tail,
            int rank, int nrank, torch::Tensor cand, torch::Tensor ws) {
  hy4::idx_select(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), int(q8.size(0)), max_pos,
                  C(pl, tail, rank, nrank), P<hy4::IdxCand>(cand), ws.data_ptr(), size_t(ws.numel()), st());
}
// cand [nrank, M, 512, 2] → idx [M, 2048]
void merge(torch::Tensor cand, torch::Tensor seqs, torch::Tensor idx) {
  hy4::idx_merge(P<const hy4::IdxCand>(cand), int(cand.size(0)), S(seqs), int(seqs.size(0)), int(cand.size(1)),
                 P<int>(idx), st());
}

// a uint8 [slots, pages, 8448] pool in KvPool memory (one array per slot in one reservation, all chunks mapped)
std::vector<std::unique_ptr<hy4::KvPool>> g_kv;
torch::Tensor vmm_pool(int64_t slots, int64_t pages) {
  const size_t bytes = size_t(pages) * hy4::kIdxPage;
  const size_t ch = hy4::KvPool::chunks_for(bytes) * slots;
  g_kv.push_back(std::make_unique<hy4::KvPool>(ch));
  hy4::KvPool& kv = *g_kv.back();
  const int a = kv.add(bytes, int(slots));
  for (int i = 0; i < slots; i++) TORCH_CHECK(kv.grow(a + i, bytes, st()));
  const size_t stride = hy4::KvPool::chunks_for(bytes) * hy4::KvPool::kChunk;
  TORCH_CHECK(stride == bytes || slots == 1, "slot range must be whole chunks of pages");
  return torch::from_blob(kv.ptr(a), {slots, pages, hy4::kIdxPage},
                          torch::dtype(torch::kUInt8).device(torch::kCUDA));
}
void vmm_free() { g_kv.clear(); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rope_inv", &rope_inv);
  m.def("pack", &pack);
  m.def("proj", &proj);
  m.def("pool", &pool);
  m.def("query", &query);
  m.def("score", &score);
  m.def("score_into", &score_into);
  m.def("ws_bytes", &ws_bytes);
  m.def("score2_into", &score2_into);
  m.def("set_patch", &set_patch);
  m.def("p330_prof", &p330_prof);
  m.def("p330_st", &p330_st);
  m.def("select", &select_local);
  m.def("merge", &merge);
  m.def("vmm_pool", &vmm_pool);
  m.def("vmm_free", &vmm_free);
}
