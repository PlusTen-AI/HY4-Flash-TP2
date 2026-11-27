// Binding of the whole engine (engine/src): init, step (logits copied out), reset, gate taps — and the server's calls
// (server/scheduler.py "Engine calls"): run (a step whose last row of each sequence is sampled on the GPU: penalties,
// temperature, min_p, top-k, top-p), penalty state per slot, Engram / DFly init, speculative rounds, P125 pool, P146
// checkpoints. Built by the server and the gate (tests/ext.py, family "engine": every source under src/). Every rank
// makes the same calls (the server mirrors rank 0's to rank 1, positional arguments only); rank 0's results are used.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "kernels/sample/sample.h"
#include "model/model.h"
#include "model/patches.h"

namespace {
std::unique_ptr<hy4::Engine> g_e;

// ---- sampling state --------------------------------------------------------------------------------------------
struct Samp {
  int cap = 0;  // sequences per call
  float *temp = nullptr, *top_p = nullptr, *min_p = nullptr, *prob = nullptr;
  int *top_k = nullptr, *tok = nullptr, *start = nullptr, *ids = nullptr;
  uint64_t *seed = nullptr, *ctr = nullptr;
  hy4::PenSeq* seqs = nullptr;
  int ids_cap = 0;
};
Samp g_s;
std::vector<hy4::PenSeen> g_pen;  // per slot; cnt == nullptr until the slot's first pen_begin
std::map<int, hy4::SpecSeq> g_sq;  // per slot: its speculative sequence

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

void samp_init(int cap) {
  g_s.cap = cap;
  g_s.temp = dalloc<float>(cap), g_s.top_p = dalloc<float>(cap), g_s.min_p = dalloc<float>(cap);
  g_s.prob = dalloc<float>(cap);
  g_s.top_k = dalloc<int>(cap), g_s.tok = dalloc<int>(cap), g_s.start = dalloc<int>(cap + 1);
  g_s.seed = dalloc<uint64_t>(cap), g_s.ctr = dalloc<uint64_t>(cap);
  g_s.seqs = dalloc<hy4::PenSeq>(cap);
  std::vector<int> st(cap + 1);
  for (int i = 0; i <= cap; i++) st[i] = i;
  CUDA_CHECK(cudaMemcpy(g_s.start, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
}
void samp_free() {
  for (void* p : {(void*)g_s.temp, (void*)g_s.top_p, (void*)g_s.min_p, (void*)g_s.prob, (void*)g_s.top_k,
                  (void*)g_s.tok, (void*)g_s.start, (void*)g_s.ids, (void*)g_s.seed, (void*)g_s.ctr, (void*)g_s.seqs})
    cudaFree(p);
  for (auto& p : g_pen) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
  g_pen.clear();
  g_s = Samp{};
}
const int* dev_ids(const std::vector<int>& v, cudaStream_t s) {  // device copy of host ids (grows)
  if (int(v.size()) > g_s.ids_cap) {
    cudaFree(g_s.ids);
    g_s.ids_cap = std::max<int>(v.size(), 4096);
    g_s.ids = dalloc<int>(g_s.ids_cap);
  }
  CUDA_CHECK(cudaMemcpyAsync(g_s.ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice, s));
  return g_s.ids;
}

// ---- calls -----------------------------------------------------------------------------------------------------
void init(const std::string& model, const std::string& table, int rank, const std::string& head_ip, int slots, int ctx,
          int max_rows, int logit_rows, int port, bool pool_warm) {
  hy4::EngineCfg c;
  c.model_dir = model, c.table = table, c.rank = rank, c.head_ip = head_ip, c.slots = slots, c.ctx = ctx;
  c.max_rows = std::max(max_rows, logit_rows), c.logit_rows = std::max(logit_rows, slots), c.port = port;
  (void)pool_warm;  // (the managed pool needs no warm-up room)
  g_e = std::make_unique<hy4::Engine>(c);
  samp_init(c.logit_rows);
  g_pen.assign(slots, hy4::PenSeen{nullptr, nullptr, nullptr});
}
void engine_close() {
  if (g_e) cudaStreamSynchronize(g_e->stream());
  g_sq.clear();
  samp_free();
  g_e.reset();
}

torch::Tensor rows_out(const float* lg, int R) {
  auto out = torch::empty({R, hy4::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  if (R) cudaMemcpyAsync(out.data_ptr<float>(), lg, size_t(R) * hy4::kVocab * 4, cudaMemcpyDeviceToDevice,
                         g_e->stream());
  cudaStreamSynchronize(g_e->stream());
  return out;
}

torch::Tensor step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows) {
  for (int s : slot) g_sq.erase(s);
  const float* lg = g_e->step(ids, pos, slot, seq_start, all_logits, rows);
  return rows_out(lg, g_e->logit_rows_last());
}

// A step that only fills caches (a prompt chunk before its last): its logits are not used.
void fill(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& seq_start) {
  for (int s : slot) g_sq.erase(s);
  g_e->step(ids, pos, slot, seq_start, false);
}

// A step, then one token per sequence from its last row. Per sequence b: temp (0 = greedy), top_k (0 = off), top_p,
// min_p, seed and ctr (Philox counter: the new token's position), penalties (rep, freq, pres; (1, 0, 0) = off — a
// penalised sequence needs pen_begin first, its sampled token is counted here). Returns the tokens (host).
std::vector<int> run(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& seq_start, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p,
                     const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                     const std::vector<double>& freq, const std::vector<double>& pres) {
  const int B = int(slot.size());
  if (B > g_s.cap) qlog::fail("run", "%d sequences > %d", B, g_s.cap);
  cudaStream_t s = g_e->stream();
  for (int x : slot) g_sq.erase(x);
  float* lg = const_cast<float*>(g_e->step(ids, pos, slot, seq_start, false));
  std::vector<float> t(B), tp(B), mp(B);
  std::vector<uint64_t> sd(B), ct(B);
  std::vector<hy4::PenSeq> pq(B);
  bool pen = false;
  for (int b = 0; b < B; b++) {
    t[b] = float(temp[b]), tp[b] = float(top_p[b]), mp[b] = float(min_p[b]);
    sd[b] = uint64_t(seed[b]), ct[b] = uint64_t(ctr[b]);
    const bool on = rep[b] != 1.0 || freq[b] != 0.0 || pres[b] != 0.0;
    if (on && !g_pen.at(slot[b]).cnt) qlog::fail("run", "slot %d: penalties without pen_begin", slot[b]);
    pq[b] = hy4::PenSeq{on ? g_pen[slot[b]] : hy4::PenSeen{nullptr, nullptr, nullptr}, float(rep[b]), float(freq[b]),
                        float(pres[b])};
    pen |= on;
  }
  CUDA_CHECK(cudaMemcpyAsync(g_s.temp, t.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.top_p, tp.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.min_p, mp.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.top_k, top_k.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.ctr, ct.data(), B * 8, cudaMemcpyHostToDevice, s));
  if (pen) {
    CUDA_CHECK(cudaMemcpyAsync(g_s.seqs, pq.data(), B * sizeof(hy4::PenSeq), cudaMemcpyHostToDevice, s));
    hy4::penalize_rows(lg, hy4::kVocab, 0, hy4::kVocab, hy4::kVocab, B, g_s.start, nullptr, nullptr, B, g_s.seqs, s);
  }
  std::vector<int> out(B);
  hy4::sample_rows(lg, B, hy4::kVocab, g_s.temp, g_s.top_k, g_s.top_p, g_s.min_p, g_s.seed, g_s.ctr, g_s.tok,
                   g_s.prob, s);
  if (pen) hy4::penalty_add(g_s.seqs, B, g_s.tok, g_s.start, nullptr, nullptr, hy4::kVocab, s);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), g_s.tok, B * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return out;
}

// Penalty state of a slot: the prompt's tokens marked, no generated tokens yet.
void pen_begin(int slot, const std::vector<int>& prompt) {
  auto& p = g_pen.at(slot);
  if (!p.cnt) p = hy4::PenSeen{dalloc<uint32_t>(hy4::kVocab), dalloc<int>(hy4::kVocab), dalloc<int>(1)};
  cudaStream_t s = g_e->stream();
  hy4::penalty_reset(p, hy4::kVocab, s);
  if (!prompt.empty()) hy4::penalty_prompt(p, dev_ids(prompt, s), int(prompt.size()), hy4::kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}
// Generated tokens the server put in itself (a forced </think>, tool_choice's forced call start) count as generated.
void pen_add(int slot, const std::vector<int>& toks) {
  auto& p = g_pen.at(slot);
  if (!p.cnt || toks.empty()) return;
  cudaStream_t s = g_e->stream();
  hy4::PenSeq q{p, 1.f, 0.f, 0.f};
  hy4::PenSeq* dq = dalloc<hy4::PenSeq>(1);
  int* st = dalloc<int>(2);
  const int h[2] = {0, int(toks.size())};
  CUDA_CHECK(cudaMemcpyAsync(dq, &q, sizeof q, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(st, h, 8, cudaMemcpyHostToDevice, s));
  hy4::penalty_add(dq, 1, dev_ids(toks, s), st, nullptr, nullptr, hy4::kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(dq), cudaFree(st);
}

// ---- DFly2 (model/dfly.cc; model.h SpecSeq) ----------------------------------------------------------------------
std::vector<hy4::SpecSeq*> seqs_of(const std::vector<int>& slots) {
  std::vector<hy4::SpecSeq*> v;
  for (int s : slots) {
    auto it = g_sq.find(s);
    if (it == g_sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
// the first token from the last step's logits row lrow (counter = its position); draft: the drafts from that row at once
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  hy4::SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k;
  q.top_p = float(top_p), q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  if (rep != 1.0 || freq != 0.0 || pres != 0.0) {
    if (!g_pen.at(slot).cnt) qlog::fail("spec", "slot %d: penalties without pen_begin", slot);
    q.pen = g_pen[slot];
  }
  g_sq[slot] = q;
  hy4::SpecSeq& r = g_sq[slot];
  const int tok = g_e->spec_first(r, lrow);
  if (draft) g_e->spec_draft({&r});
  return tok;
}
void spec_draft(const std::vector<int>& slots) { g_e->spec_draft(seqs_of(slots)); }
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = seqs_of(slots);
  if (!caps.empty()) {
    if (caps.size() != slots.size()) qlog::fail("spec", "spec_round: %zu caps for %zu slots", caps.size(), slots.size());
    for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps[i];
  }
  return g_e->spec_round(v, draft_next);
}
std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  return g_e->spec_copy(*v[0], copy, follow, draft_next);
}
torch::Tensor spec_logits() {
  int R = 0;
  const float* lg = g_e->spec_logits(&R);
  return rows_out(lg, R);
}
torch::Tensor draft_logits() {  // the last drafting's [5 · B, V] (draft-major)
  int R = 0;
  const float* lg = g_e->draft_logits(&R);
  return rows_out(lg, R);
}
std::map<std::string, double> spec_stats(bool reset) {
  const hy4::SpecStats s = g_e->spec_stats(reset);
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}

void sync_device() {
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) qlog::fail("engine", "sync: %s", cudaGetErrorString(e));
}
std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : hy4::prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
void reset(int slot) {
  g_sq.erase(slot);
  g_e->reset(slot);
}

// ---- P125: the server's paths once each before the pool takes the room left -------------------------------------
// (a prefill chunk of max_rows, a 100-row step, decode through run() greedy with penalties and sampled, a logit_rows-row
// all-logits step, every slot together, and with DFly a greedy and a sampled round over every slot), then every slot
// reset. Same calls on every rank.
void warm_up() {
  const hy4::EngineCfg& c = g_e->cfg();
  const int S = c.slots, LR = c.logit_rows, R = std::max(1, std::min(c.max_rows, c.ctx - 2 * LR - 64));
  auto ids = [](int n, int o) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = 1000 + int((long(o + i) * 7919) % 90000);
    return v;
  };
  auto seq = [](int a, int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = a + i;
    return v;
  };
  for (int s = 0; s < S; s++) reset(s), pen_begin(s, {});
  dev_ids(std::vector<int>(std::max(c.ctx, 4096)), g_e->stream());
  const int m = std::min(100, R);
  fill(ids(m, 0), seq(0, m), {0}, {0, m});
  reset(0);
  fill(ids(R, 0), seq(0, R), {0}, {0, R});
  int p = R;
  int t = run({ids(1, p)[0]}, {p}, {0}, {0, 1}, {0.0}, {0}, {1.0}, {0.0}, {1}, {p + 1}, {1.1}, {0.0}, {0.0})[0];
  p++;
  t = run({t}, {p}, {0}, {0, 1}, {1.0}, {0}, {1.0}, {0.0}, {2}, {p + 1}, {1.0}, {0.0}, {0.0})[0];
  p++;
  const int v = std::min(LR, R);
  g_e->step(ids(v, p), seq(p, v), {0}, {0, v}, true);
  p += v;
  std::vector<int> tk(S), ps(S), sl(S), st(S + 1);
  for (int s = 0; s < S; s++) tk[s] = 1000 + s, ps[s] = s ? 0 : p, sl[s] = s, st[s + 1] = s + 1;
  g_e->step(tk, ps, sl, st, false);
  if (g_e->dfly() && LR >= hy4::kDflyBlock * S) {
    for (int s = 0; s < S; s++) spec_begin(s, 0.0, s + 1, s, 0, 1.0, 0.0, 1.0, 0.0, 0.0, true);
    std::vector<int> all(S);
    for (int s = 0; s < S; s++) all[s] = s;
    spec_round(all, true, {});
    for (int s = 0; s < S; s++) g_sq.at(s).temp = 0.8f;
    spec_round(all, false, {});
  }
  for (int s = 0; s < S; s++) reset(s);
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
}
size_t kv_pool_init(double reserve_gib, double max_gib, bool warm) {
  if (!g_e->kv_pool()) return 0;
  if (warm) warm_up();
  return g_e->kv_pool_init(reserve_gib, max_gib);
}

// (resid [Ln, n, 4, H], attn [Ln, n, H], ffn [Ln, n, H], route [Ln, n, 16], engram [4, n, 4, H], sel [12, n, 2048],
// hidden [n, H]) copies of the taps (layers: the listed ones, empty = all 42)
std::vector<torch::Tensor> taps(const std::vector<int>& layers) {
  cudaStreamSynchronize(g_e->stream());
  const long n = g_e->ntaps();
  std::vector<int> ls = layers;
  if (ls.empty())
    for (int i = 0; i < hy4::kLayers; i++) ls.push_back(i);
  const long Ln = long(ls.size());
  auto bf = torch::dtype(torch::kBFloat16).device(torch::kCUDA);
  auto i32 = torch::dtype(torch::kInt32).device(torch::kCUDA);
  auto r = torch::empty({Ln, n, 4, hy4::kHidden}, bf), a = torch::empty({Ln, n, hy4::kHidden}, bf);
  auto f = torch::empty({Ln, n, hy4::kHidden}, bf), rt = torch::empty({Ln, n, hy4::kTopK}, i32);
  const size_t R = size_t(n) * hy4::kHcDim, H = size_t(n) * hy4::kHidden, K = size_t(n) * hy4::kTopK;
  for (long j = 0; j < Ln; j++) {
    const size_t L = size_t(ls[j]);
    cudaMemcpy((hy4::bf16*)r.data_ptr() + j * R, g_e->tap_resid() + L * R, R * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy((hy4::bf16*)a.data_ptr() + j * H, g_e->tap_attn() + L * H, H * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy((hy4::bf16*)f.data_ptr() + j * H, g_e->tap_ffn() + L * H, H * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy(rt.data_ptr<int>() + j * K, g_e->tap_route() + L * K, K * 4, cudaMemcpyDeviceToDevice);
  }
  auto e = torch::empty({4, n, 4, hy4::kHidden}, bf), sel = torch::empty({12, n, hy4::kIdxTop}, i32);
  auto h = torch::empty({n, hy4::kHidden}, bf);
  cudaMemcpy(e.data_ptr(), g_e->tap_engram(), 4 * R * 2, cudaMemcpyDeviceToDevice);
  cudaMemcpy(sel.data_ptr(), g_e->tap_sel(), size_t(12) * n * hy4::kIdxTop * 4, cudaMemcpyDeviceToDevice);
  cudaMemcpy(h.data_ptr(), g_e->tap_hidden(), H * 2, cudaMemcpyDeviceToDevice);
  return {r, a, f, rt, e, sel, h};
}
}  // namespace

// Engine work runs without the GIL (arguments are converted before, results after), so the server's HTTP threads keep
// reading bodies and streaming while a step, a prompt chunk or the load is in flight. Nothing here calls into Python.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("model"), py::arg("table"), py::arg("rank"), py::arg("head_ip"), py::arg("slots"),
        py::arg("ctx"), py::arg("max_rows"), py::arg("logit_rows"), py::arg("port"), py::arg("pool_warm") = false, nogil());
  m.def("close", &engine_close, nogil());
  m.def("step", &step, py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"), py::arg("all_logits"),
        py::arg("rows") = std::vector<int>{}, nogil());
  m.def("fill", &fill, nogil());
  m.def("run", &run, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  m.def("sync_mode", [](int x) { hy4::set_sync_mode(x); });
  m.def("sync", &sync_device);
  m.def("prof", &prof);
  m.def("reset", &reset, nogil());
  m.def("history", [](int s) { return g_e->history(s); });
  m.def("set_history", [](int s, int n) { g_sq.erase(s), g_e->set_history(s, n); });
  m.def("test_verify", [](bool v) { g_e->test_verify(v); });  // tests: step() as a verify step (step kind)
  m.def("engram_init", []() { g_e->engram_init(); }, nogil());
  m.def("dfly_init", []() { g_e->dfly_init(); }, nogil());
  // P146 prefix_ckpt (model.h): a restored or copied slot's speculative sequence starts again (spec_begin)
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_cap", []() { return g_e->ckpt_cap(); });
  m.def("ckpt_save", [](int s, int k) { return g_e->ckpt_save(s, k); }, nogil());
  m.def("ckpt_restore", [](int s, int k) { g_sq.erase(s), g_e->ckpt_restore(s, k); }, nogil());
  m.def("ckpt_copy", [](int d, int s, int k) { g_sq.erase(d); return g_e->ckpt_copy(d, s, k); }, nogil());
  m.def("ckpt_drop", [](int s, int k) { g_e->ckpt_drop(s, k); }, nogil());
  m.def("ckpt_pos", [](int s, int k) { return g_e->ckpt_pos(s, k); });
  m.def("ckpt_bytes", [](long pos) { return g_e->ckpt_bytes(pos); });
  m.def("ckpt_need", [](long pos) { return g_e->ckpt_need(pos); });
  m.def("ckpt_held", [](int s) { return g_e->ckpt_held(s); });
  m.def("set_taps", [](const std::vector<int>& rows) { g_e->set_taps(rows); });
  m.def("taps", &taps, py::arg("layers") = std::vector<int>{});
  m.def("dbg_layer", [](int L) { g_e->dbg_layer = L; });
  // gate diagnostics: {name: uint8 [n, bytes a row]} of the last step's layer dbg_layer (this rank's view)
  m.def("dbg", []() {
    cudaStreamSynchronize(g_e->stream());
    std::map<std::string, torch::Tensor> out;
    const long n = g_e->ntaps();
    for (auto& d : g_e->dbg()) {
      auto t = torch::empty({n, d.width}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
      cudaMemcpy(t.data_ptr(), d.p, size_t(n) * d.width, cudaMemcpyDeviceToDevice);
      out[d.name] = t;
    }
    return out;
  });
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow"),
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_draft", &spec_draft, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{},
        nogil());
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true, nogil());
  m.def("spec_logits", &spec_logits, nogil());
  m.def("draft_logits", &draft_logits, nogil());
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // per draft: the confidence head's logit (or empty)
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  // the server put token in place of the last one: no target row produced it — its drafts go, the next round verifies none
  m.def("spec_last", [](int s, int tok) {
    auto& q = g_sq.at(s);
    if (tok != q.last) q.src_ok = false;
    q.last = tok, q.drafts.clear(), q.conf.clear();
  }, py::arg("slot"), py::arg("token"));
  m.def("patch", [](const std::string& n, bool on) { hy4::patch::set(n, on); });  // tests: A / B in one process
  m.def("patch_on", [](const std::string& n) { return hy4::patch::on(n); });
  // test: greedy drafts at anchor (last, pos) of slot from its kept source (the last row of its last step, position
  // pos − 1) → the 5 drafts
  m.def("draft_at", [](int s, int last, int pos) {
    hy4::SpecSeq q;
    q.slot = s, q.last = last, q.pos = pos, q.src_ok = true;
    g_e->spec_draft({&q});
    return q.drafts;
  }, nogil());
  // P125 kv_pool: the pool (both ranks, the server mirrors it) and its accounting (rank 0's queries, not mirrored)
  m.def("kv_pool_init", &kv_pool_init, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = true, nogil());
  m.def("kv_on", []() { return g_e->kv_pool(); });
  m.def("kv_need", [](long tokens) { return g_e->kv_need(tokens); });
  m.def("kv_held", [](int slot) { return g_e->kv_held(slot); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
  m.def("mem_free", []() { return g_e->mem_free_gib(); }, nogil());  // [rank0, rank1] MemFree GiB (collective)
}
