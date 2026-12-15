// Binding of the whole engine (engine/src) — iface 1 (common/docs/iface.md: init(cfg) → facts, fill / step / run by
// kind, draft_init(kind, args), speculative rounds, P125 pool books, P146 checkpoints in one pool all slots share) for
// the common server, plus the model's own test calls (gate taps, draft_at, the pre-iface init / step / fill / run forms
// the model's engine/tests use). Built by the server and the tests (tests/ext.py, family "engine": every source under
// src/). Every rank makes the same calls (the server mirrors rank 0's to the others, positional arguments only); rank
// 0's results are used.
//
// Kind table (iface 1 §1.3) — Hy4 keeps its 0.2.2 rule: the engine picks the kernels by the step's shape, not by the
// kind (model.cc step: dec_kind = a verify, or M == B). A verify step, or one row a sequence, is a decode step:
// the decode chain at any M (attn_dec_step / exl3_dec_step on). Any other step runs the decode chain up to 64 rows and
// the prefill kernels from 65 (kernels/attn: M ≤ 64 decode bits; kernels/exl3: the prefill paths from 65 rows). So
// PROMPT / LAST / INJECT / DECODE all take that rule — a prompt's last row as a step of its own (the server's P146
// point before it) is a decode-bits row, as 0.2.2's scheduler ran it with checkpoints on. Because a row's bits follow
// the step's rows, server.prefill_pack (rows of several prompts in one step, §1.3) stays off for Hy4, as the optional
// fill_ckpt / spec_round_copy (server.checkpoint_inside, decode.copy_shared) are not bound here.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "core/iface.h"
#include "core/log.h"
#include "iface_bind.h"
#include "kernels/sample/sample.h"
#include "model/model.h"
#include "model/patches.h"
#include "spec_bind.h"

namespace {
std::unique_ptr<hy4::Engine> g_e;

// ---- sampling state (spec_bind.h) --------------------------------------------------------------------------------
hy4::spb::Samp g_s;                // run()'s, sequences per call: logit_rows
hy4::spb::Pens g_pen;              // per slot; cnt == nullptr until the slot's first pen_begin
std::map<int, hy4::SpecSeq> g_sq;  // per slot: its speculative sequence

// ---- calls -----------------------------------------------------------------------------------------------------
void init(const std::string& model, const std::string& table, int rank, const std::string& head_ip, int slots, int ctx,
          int max_rows, int logit_rows, int port, bool pool_warm) {
  hy4::EngineCfg c;
  c.model_dir = model, c.table = table, c.rank = rank, c.head_ip = head_ip, c.slots = slots, c.ctx = ctx;
  c.max_rows = std::max(max_rows, logit_rows), c.logit_rows = std::max(logit_rows, slots), c.port = port;
  (void)pool_warm;  // (the managed pool needs no warm-up room)
  g_e = std::make_unique<hy4::Engine>(c);
  g_s.init(c.logit_rows);
  g_pen.init(slots, hy4::kVocab);
}
// iface 1 init(cfg) → facts (iface_bind.h). The pool and the drafter are the patches' (P125 kv_pool, draft_init):
// cfg.pool / cfg.draft only checked; world 2 only (the model's TP2 layout); links (world > 2) and extra unused.
py::dict init_cfg(const py::dict& d) {
  const hy4::ifb::Cfg c = hy4::ifb::read_cfg(d);
  if (c.world != 2) qlog::fail("init", "world %d — this engine builds for 2 ranks (server/model.py WORLDS)", c.world);
  if (c.draft && c.draft_kind != "dfly") qlog::fail("init", "drafter %s (this engine: dfly)", c.draft_kind.c_str());
  {
    py::gil_scoped_release nogil;
    init(c.model, c.table, c.rank, c.head_ip, c.slots, int(c.ctx), c.max_rows, c.logit_rows, c.port, c.pool);
  }
  // verify_rows: a copy round's rows of one sequence (the penalty kernels count ≤ kPenMaxX extra tokens a row)
  py::dict f = hy4::ifb::facts(c.world, hy4::kVocab, std::min(g_e->cfg().logit_rows, hy4::kPenMaxX + 1),
                               hy4::kDflyBlock - 1);
  f["drafter"] = "dfly";
  return f;
}

void engine_close() {
  if (g_e) cudaStreamSynchronize(g_e->stream());
  g_sq.clear();
  g_s.free_all(), g_pen.free_all();
  g_e.reset();
}

torch::Tensor rows_out(const float* lg, int R) { return hy4::spb::rows_out(lg, R, hy4::kVocab, g_e->stream()); }

torch::Tensor step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows) {
  for (int s : slot) g_sq.erase(s);
  const float* lg = g_e->step(ids, pos, slot, seq_start, all_logits, rows);
  return rows_out(lg, g_e->logit_rows_last());
}
// iface 1 step: kind VERIFY = a verify step (test_verify), the others the shape rule (the kind table above)
torch::Tensor step_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  hy4::ifb::check_kind(kind, hy4::ifb::kStepKinds, "step");
  if (kind != hy4::kVerify) return step(ids, pos, slot, ss, all_logits, rows);
  g_e->test_verify(true);
  try {
    torch::Tensor t = step(ids, pos, slot, ss, all_logits, rows);
    g_e->test_verify(false);
    return t;
  } catch (...) {
    g_e->test_verify(false);
    throw;
  }
}

// A step that only fills caches (a prompt chunk before its last): its logits are not used.
void fill(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& seq_start) {
  for (int s : slot) g_sq.erase(s);
  g_e->step(ids, pos, slot, seq_start, false);
}
// iface 1 fill (PROMPT / INJECT): nxt (the token after the chunk) is not needed — the drafter's source is the last row
// of the step that gives the first token (each sequence's last row of every step is kept as it runs)
void fill_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
            const std::vector<int>& ss, const std::vector<int>& nxt) {
  (void)nxt;
  hy4::ifb::check_kind(kind, hy4::ifb::kFillKinds, "fill");
  fill(ids, pos, slot, ss);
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
  const bool pen = g_s.put(g_pen, slot, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres, s);
  return g_s.draw(lg, B, hy4::kVocab, pen, s);
}

// iface 1 run (LAST / DECODE): the shape rule, then the sampling as run()
std::vector<int> run_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                       const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                       const std::vector<double>& top_p, const std::vector<double>& min_p,
                       const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr,
                       const std::vector<double>& rep, const std::vector<double>& freq,
                       const std::vector<double>& pres) {
  hy4::ifb::check_kind(kind, hy4::ifb::kRunKinds, "run");
  return run(ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres);
}

// Penalty state of a slot: the prompt's tokens marked, no generated tokens yet.
void pen_begin(int slot, const std::vector<int>& prompt) { g_pen.begin(slot, prompt, g_e->stream()); }
// Generated tokens the server put in itself (a forced </think>, tool_choice's forced call start) count as generated.
void pen_add(int slot, const std::vector<int>& toks) { g_pen.add(slot, toks, g_e->stream()); }

// ---- DFly2 (model/dfly.cc; model.h SpecSeq) ----------------------------------------------------------------------
std::vector<hy4::SpecSeq*> seqs_of(const std::vector<int>& slots) { return hy4::spb::seqs_of(g_sq, slots); }
// the first token from the last step's logits row lrow (counter = its position); draft: the drafts from that row at once
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  g_sq[slot] = hy4::spb::seq_of(g_pen, slot, temp, seed, top_k, top_p, min_p, rep, freq, pres, "spec");
  hy4::SpecSeq& r = g_sq[slot];
  const int tok = g_e->spec_first(r, lrow);
  if (draft) g_e->spec_draft({&r});
  return tok;
}
void spec_draft(const std::vector<int>& slots) { g_e->spec_draft(seqs_of(slots)); }
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = hy4::spb::round_seqs(g_sq, slots, caps, hy4::spb::kCapsKeep);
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
  g_pen.put(std::vector<int>(std::max(c.ctx, 4096)), g_e->stream());  // pen_begin's prompt copies (≤ ctx ids)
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

// iface 1 draft_init(kind, args) → facts: the DFly2 drafter (model.dfly_layers.*) on every rank. args (server/model.py
// draft_args): "gate" (P803's threshold) and "head" (P3203's draft head file) — the engine reads them as HY4_DFLY_GATE /
// HY4_DFLY_HEAD (a key left out keeps the environment's / the default)
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (kind != "dfly") qlog::fail("engine", "draft_init: drafter %s (this engine: dfly)", kind.c_str());
  for (const auto& kv : args) {
    const std::string k = kv.first.cast<std::string>();
    std::string v;
    if (k == "gate") v = std::to_string(kv.second.cast<double>());
    else if (k == "head") v = kv.second.cast<std::string>();
    else qlog::fail("engine", "draft_init: unknown argument %s", k.c_str());
    if (!v.empty()) setenv(k == "gate" ? "HY4_DFLY_GATE" : "HY4_DFLY_HEAD", v.c_str(), 1);
  }
  {
    py::gil_scoped_release nogil;
    g_e->dfly_init();
  }
  py::dict f;
  f["drafts"] = hy4::kDflyBlock - 1;
  f["drafter"] = "dfly";
  return f;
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
  // ---- iface 1 (common/docs/iface.md §1.2; registered first: the pre-iface forms below are overloads) ----------------
  m.def("init", &init_cfg, py::arg("cfg"));
  m.def("close", &engine_close, nogil());
  m.def("fill", &fill_k, nogil());
  m.def("step", &step_k, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("ss"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{}, nogil());
  m.def("run", &run_k, nogil());
  m.def("reset", &reset, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  m.def("draft_init", &draft_init, py::arg("kind"), py::arg("args"));
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow"),
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{},
        nogil());
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true, nogil());
  m.def("spec_draft", &spec_draft, nogil());
  // the server put token in place of the last one: no target row produced it — its drafts go, the next round verifies none
  m.def("spec_last", [](int s, int tok) {
    auto& q = g_sq.at(s);
    if (tok != q.last) q.src_ok = false;
    q.last = tok, q.drafts.clear(), q.conf.clear();
  }, py::arg("slot"), py::arg("token"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // per draft: the confidence head's logit (or empty)
  m.def("spec_verified", []() { return g_e->spec_verified(); });
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  // P146 prefix_ckpt (model.h): n buffers all slots share; a restored or shared slot's speculative sequence starts again
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return g_e->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) { g_sq.erase(s); return g_e->ckpt_restore(s, id); }, nogil());
  m.def("ckpt_share", [](int d, int id) { g_sq.erase(d); return g_e->ckpt_share(d, id); }, nogil());
  m.def("ckpt_drop", [](int id) { g_e->ckpt_drop(id); }, nogil());
  m.def("ckpt_need", [](long pos) { return g_e->ckpt_need(pos); });
  m.def("ckpt_chunks", [](int id) { return g_e->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return g_e->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return g_e->ckpt_slot(id); });
  // P125 kv_pool: the pool (every rank, the server mirrors it) and its books (rank 0's queries, not mirrored). Nothing
  // is mapped twice here (a share copies the rows): a slot's chunks are all its own
  m.def("kv_pool_init", &kv_pool_init, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = true, nogil());
  m.def("kv_on", []() { return g_e->kv_pool(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_need", [](long tokens) { return g_e->kv_need(tokens); });
  m.def("kv_held", [](int slot) { return g_e->kv_held(slot); });
  m.def("kv_sole", [](int slot) { return g_e->kv_held(slot); });
  m.def("kv_shared", [](long) { return size_t(0); });
  m.def("kv_copies", [](long) { return size_t(0); });
  m.def("mem_free", []() { return g_e->mem_free_gib(); }, nogil());  // [rank0, rank1] MemAvailable GiB (collective)
  m.def("history", [](int s) { return g_e->history(s); });
  m.def("set_history", [](int s, int n) { g_sq.erase(s), g_e->set_history(s, n); });
  m.def("patch", [](const std::string& n, bool on) { hy4::patch::set(n, on); });  // tests: A / B in one process
  m.def("patch_on", [](const std::string& n) { return hy4::patch::on(n); });
  m.def("sync", &sync_device);
  m.def("sync_mode", [](int x) { hy4::set_sync_mode(x); });
  m.def("prof", &prof);
  m.def("spec_logits", &spec_logits, nogil());
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });

  // ---- the model's own tests --------------------------------------------------------------------------------------
  // pre-iface forms (engine/tests: gate, step_prof, conc_prof, …): init(model, table, rank, head_ip, slots, ctx,
  // max_rows, logit_rows, port), step / fill / run without a kind (the shape rule), dfly_init()
  m.def("init", &init, py::arg("model"), py::arg("table"), py::arg("rank"), py::arg("head_ip"), py::arg("slots"),
        py::arg("ctx"), py::arg("max_rows"), py::arg("logit_rows"), py::arg("port"), py::arg("pool_warm") = false, nogil());
  m.def("step", &step, py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"), py::arg("all_logits"),
        py::arg("rows") = std::vector<int>{}, nogil());
  m.def("fill", &fill, nogil());
  m.def("run", &run, nogil());
  m.def("engram_init", []() { g_e->engram_init(); }, nogil());
  m.def("dfly_init", []() { g_e->dfly_init(); }, nogil());
  m.def("test_verify", [](bool v) { g_e->test_verify(v); });  // tests: step() as a verify step (step kind)
  m.def("ckpt_cap", []() { return g_e->ckpt_cap(); });
  m.def("ckpt_bytes", [](long pos) { return g_e->ckpt_bytes(pos); });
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
  m.def("draft_logits", &draft_logits, nogil());
  // test: greedy drafts at anchor (last, pos) of slot from its kept source (the last row of its last step, position
  // pos − 1) → the 5 drafts
  m.def("draft_at", [](int s, int last, int pos) {
    hy4::SpecSeq q;
    q.slot = s, q.last = last, q.pos = pos, q.src_ok = true;
    g_e->spec_draft({&q});
    return q.drafts;
  }, nogil());
}
