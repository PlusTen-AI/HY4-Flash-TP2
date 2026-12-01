// model.cc — the Hy4 flash step on this rank (contract: model.h). TP=2 placement: tools/tensor_table.py; math and
// rounding points: docs/model.md (the reference forward tools/ref/hy4_ref.py follows the same points).
#include "model/model.h"

#include <malloc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/log.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace hy4 {

namespace {
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
// managed memory, preferred location + accessed by this GPU (the growing caches, checkpoints)
void* mmalloc(size_t bytes) {
  void* p = nullptr;
  int d = 0;
  CUDA_CHECK(cudaGetDevice(&d));
  CUDA_CHECK(cudaMallocManaged(&p, std::max<size_t>(bytes, 1)));
  cudaMemLocation loc{};
  loc.type = cudaMemLocationTypeDevice, loc.id = d;
  CUDA_CHECK(cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, loc));
  CUDA_CHECK(cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, loc));
  return p;
}
template <typename T>
std::vector<T> host_as(const Weights& W, const std::string& n, size_t expect) {
  std::vector<int64_t> sh;
  auto b = W.slice(n, &sh);
  if (b.size() != expect * sizeof(T)) qlog::fail("load", "%s: %zu B, expected %zu", n.c_str(), b.size(), expect * sizeof(T));
  std::vector<T> v(expect);
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
// P125 kv_pool: positions taken past what a call writes (kKvSlack; also covers a DFly block written at the new anchor
// right after a verify)
constexpr long kKvSlack = 256;
constexpr long kRowsAlign = 16384;  // DSA rows a slot stride rounds to (× 1152 B = 9 × 2 MiB)
constexpr long kPagesAlign = 8192;  // IndexPool pages likewise (× 8448 B = 33 × 2 MiB)
constexpr size_t kRowB = size_t(kKvRow) * 2;
constexpr int kSlab = kAttnSlab;
constexpr int kVh = kVocabHalf;
constexpr int kDflyLayerIdx[kDflyLayers] = {25, 29, 33, 37, 41};
constexpr int kDecRowsMax = 128;  // P530 conc_rows: decode / verify steps take the decode path up to this many rows
int dfly_k(int L) {
  for (int k = 0; k < kDflyLayers; k++)
    if (kDflyLayerIdx[k] == L) return k;
  return -1;
}

// HY4_SYNC (debugging, also set_sync_mode): 1 = synchronize after every stage of a step and name the first stage whose
// kernel failed; 2 = that, and add each stage's wall time (since the previous stage) to a per-line table (prof_take)
int g_sync = [] { const char* e = std::getenv("HY4_SYNC"); return e ? std::atoi(e) : 0; }();
int g_layer = -1;
// P361 ihc_norm (forward, decode / verify): the sublayer's post-all-reduce RMSNorm left to the next ihc_pre_norm
bool g_defer_a = false, g_defer_f = false;
struct ProfEnt {
  const char* what = "";
  double ms = 0;
  long n = 0;
};
std::vector<ProfEnt> g_prof(8192);  // by source line (model.cc and dfly.cc: dfly.cc lines + 4096)
std::chrono::steady_clock::time_point g_t;
// HY4_EXACT_P=1 (gate diagnostics only, not a serving option): attention P as bf16 hi + lo instead of bf16 (attn.h
// exact_p) — separates FlashMLA's P rounding point from everything else when comparing with the fp32 reference
bool exact_p() {
  static const bool on = [] { const char* e = std::getenv("HY4_EXACT_P"); return e && *e == '1'; }();
  return on;
}
}  // namespace

void chk_stage(cudaStream_t s, const char* what, int line) {
  if (!g_sync) return;
  cudaError_t e = cudaStreamSynchronize(s);
  if (e == cudaSuccess) e = cudaGetLastError();
  if (e != cudaSuccess) qlog::fail("sync", "layer %d · %s (line %d): %s", g_layer, what, line, cudaGetErrorString(e));
  if (g_sync == 2) {
    const auto now = std::chrono::steady_clock::now();
    auto& p = g_prof.at(line);
    p.what = what, p.ms += std::chrono::duration<double, std::milli>(now - g_t).count(), p.n++;
    g_t = now;
  }
}
void chk_begin(cudaStream_t s) {
  if (g_sync == 2) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    g_t = std::chrono::steady_clock::now();
  }
}
void chk_layer(int L) { g_layer = L; }
#define CHK(what) chk_stage(s_, what, __LINE__)

void set_sync_mode(int m) { g_sync = m; }
int sync_mode() { return g_sync; }  // (dfly.cc P251: no graph while stages synchronize)
std::vector<ProfLine> prof_take() {
  std::vector<ProfLine> out;
  for (int i = 0; i < int(g_prof.size()); i++)
    if (g_prof[i].n) out.push_back(ProfLine{g_prof[i].what, i, g_prof[i].ms, g_prof[i].n});
  g_prof.assign(8192, ProfEnt{});
  return out;
}

// ---- loading ---------------------------------------------------------------------------------------------------------
void* Engine::dev_alloc(size_t bytes) {
  bytes = (bytes + 255) & ~size_t(255);
  if (bytes >= (size_t(64) << 20)) {  // big tensors: their own allocation
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    arena_.push_back(p);
    return p;
  }
  if (bytes > ar_left_) {
    constexpr size_t kBlock = size_t(256) << 20;
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, kBlock));
    arena_.push_back(p);
    ar_ptr_ = static_cast<uint8_t*>(p), ar_left_ = kBlock;
  }
  void* p = ar_ptr_;
  ar_ptr_ += bytes, ar_left_ -= bytes;
  return p;
}

void Engine::flush() {
  if (lq_.empty()) return;
  std::vector<size_t> off(lq_.size()), n(lq_.size());
  size_t tot = 0;
  for (size_t i = 0; i < lq_.size(); i++) {
    n[i] = w_->local_bytes(lq_[i].first);
    off[i] = tot;
    tot += (n[i] + 255) & ~size_t(255);
  }
  std::vector<uint8_t> host(tot);
  std::vector<Weights::Job> jobs;
  for (size_t i = 0; i < lq_.size(); i++) jobs.push_back({lq_[i].first, host.data() + off[i]});
  w_->read_many(jobs);
  for (size_t i = 0; i < lq_.size(); i++) {
    void* p = dev_alloc(n[i]);
    CUDA_CHECK(cudaMemcpy(p, host.data() + off[i], n[i], cudaMemcpyHostToDevice));
    *lq_[i].second = p;
  }
  lq_.clear();
}

void Engine::want_exl3(Exl3Mat& m, const std::string& key) {
  const auto sh = w_->local_shape(key + ".trellis");
  if (sh.size() != 3 || sh[2] % 16) qlog::fail("load", "%s.trellis: not an EXL3 trellis", key.c_str());
  m.in = int(sh[0] * 16), m.out = int(sh[1] * 16), m.K = int(sh[2] / 16);
  const auto su = w_->local_shape(key + ".suh"), sv = w_->local_shape(key + ".svh");
  if (su.at(0) != m.in || sv.at(0) != m.out) qlog::fail("load", "%s: suh %lld / svh %lld for %d × %d", key.c_str(),
                                                        (long long)su[0], (long long)sv[0], m.in, m.out);
  want(key + ".trellis", &m.trellis);
  want(key + ".suh", &m.suh);
  want(key + ".svh", &m.svh);
}

// kv_b_proj (fp16, [H·448, 512] for H heads, per head [W_UK 192 | W_UV 256]) → the absorbed operands of all H heads
static void prep_wkvb(Engine* e, const std::vector<uint8_t>& kvb, int H, AttnWkvb& uk, void* (*alloc)(Engine*, size_t),
                      cudaStream_t s) {
  half* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, kvb.size()));
  CUDA_CHECK(cudaMemcpy(d, kvb.data(), kvb.size(), cudaMemcpyHostToDevice));
  const size_t nk = size_t(H) * kKvLora * kNope, nv = size_t(H) * kVDim * kKvLora;
  bf16* ukh = static_cast<bf16*>(alloc(e, nk * 2));
  bf16* ukl = static_cast<bf16*>(alloc(e, nk * 2));
  bf16* uvh = static_cast<bf16*>(alloc(e, nv * 2));
  bf16* uvl = static_cast<bf16*>(alloc(e, nv * 2));
  const bool lo = attn_wkvb_prep(d, H, ukh, ukl, uvh, uvl, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(d);
  uk.uk_hi = ukh, uk.uk_lo = lo ? ukl : nullptr, uk.uv_hi = uvh, uk.uv_lo = lo ? uvl : nullptr, uk.heads = H;
}

void Engine::load_attn(AttnW& a, const std::string& p, bool dsa, bool indexer) {
  a.dsa = dsa;
  a.hq = 32, a.ho = dsa ? 16 : 32;
  const std::string q = p + "self_attn.";
  want_exl3(a.qa, q + "q_a_proj");
  want_exl3(a.kva, q + "kv_a_proj_with_mqa");
  want_exl3(a.qb, q + "q_b_proj");
  want_exl3(a.gate, q + "linear_gate");
  want_exl3(a.o, q + "o_proj");
  want(q + "q_a_layernorm.weight", &a.qan);
  want(q + "kv_a_layernorm.weight", &a.kvan);
  want(q + "post_proj_norm.weight", &a.ppn);
  want(q + "learnable_sink_param", &a.sink);
  // kv_b: DSA all 32 heads (W_UK of every head; W_UV of this rank's 16 used), SWA this rank's 32 (d0 slice)
  auto kvb = dsa ? w_->raw(q + "kv_b_proj.weight") : w_->slice(q + "kv_b_proj.weight");
  if (kvb.size() != size_t(32) * 448 * kKvLora * 2) qlog::fail("load", "%skv_b_proj: %zu B", q.c_str(), kvb.size());
  AttnWkvb all;
  prep_wkvb(this, kvb, 32, all, [](Engine* e, size_t n) { return e->dev_alloc(n); }, s_);
  if (patch::on(patch::attn_kvb12) && !all.uk_lo)  // P291: a 12-bit copy of W_UK (absorb)
    attn_wkvb_pack12(reinterpret_cast<const uint16_t*>(kvb.data()), 32, all,
                     [](void* e, size_t n) { return static_cast<Engine*>(e)->dev_alloc(n); }, this);
  a.uk = all;
  a.uv = all;
  if (dsa) {
    const size_t h0 = size_t(16) * c_.rank;
    a.uv.uv_hi = all.uv_hi + h0 * kVDim * kKvLora;
    a.uv.uv_lo = all.uv_lo ? all.uv_lo + h0 * kVDim * kKvLora : nullptr;
    a.uv.heads = 16;
  }
  if (dsa && indexer) {  // IndexPool (replicated)
    const std::string ip = q + "compressed_indexer.";
    want_exl3(a.iq, ip + "query_projection");
    auto tk = w_->slice(ip + "token_key_projection.weight"), hwp = w_->slice(ip + "head_weight_projection.weight");
    auto wv = w_->slice(ip + "key_value_projection.weight"), wg = w_->slice(ip + "key_gate_projection.weight");
    if (tk.size() != size_t(128) * kHidden * 2 || hwp.size() != size_t(16) * kHidden * 2 ||
        wv.size() != size_t(128) * 128 * 4 || wg.size() != wv.size())
      qlog::fail("load", "%s: indexer shapes", ip.c_str());
    void *dtk, *dhw, *dwv, *dwg;
    CUDA_CHECK(cudaMalloc(&dtk, tk.size()));
    CUDA_CHECK(cudaMalloc(&dhw, hwp.size()));
    CUDA_CHECK(cudaMalloc(&dwv, wv.size()));
    CUDA_CHECK(cudaMalloc(&dwg, wg.size()));
    CUDA_CHECK(cudaMemcpy(dtk, tk.data(), tk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dhw, hwp.data(), hwp.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwv, wv.data(), wv.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
    half* proj = static_cast<half*>(dev_alloc(size_t(kHidden) * kIdxProjN * 2));
    half* proj_nk = static_cast<half*>(dev_alloc(size_t(kHidden) * kIdxProjN * 2));
    float* pool = static_cast<float*>(dev_alloc(size_t(128) * 32 * 8 * 4));
    float* inv = static_cast<float*>(dev_alloc(32 * 4));
    idx_pack(static_cast<half*>(dtk), static_cast<half*>(dhw), static_cast<float*>(dwv), static_cast<float*>(dwg), proj,
             proj_nk, pool, s_);
    idx_rope_inv(inv, kDsaTheta, s_);
    CUDA_CHECK(cudaStreamSynchronize(s_));
    cudaFree(dtk), cudaFree(dhw), cudaFree(dwv), cudaFree(dwg);
    a.idx.proj = proj, a.idx.proj_nk = proj_nk, a.idx.pool = pool, a.idx.inv = inv;
    want(ip + "token_key_norm.weight", &a.idx.tk_norm);
    want(ip + "intra_group_ape", &a.idx.ape);
    want(ip + "key_norm.weight", &a.idx.key_norm);
  }
}

// every routed expert's rank-r half, packed as moe.h MoeW describes (gate / up out-split slices [96][48][8·k2] int16,
// down in-split slices [48][96][8·k2]: tile (kt, nt) of a slice = tile (kt, 48r + nt) / (48r + kt, nt) of the stored
// one). k2 = 2·K from the trellis width (64 int16 a tile: K 4, 56: K 3.5, 48: K 3), the same for all 512 × 3 of the layer.
void Engine::load_experts(FfnW& f, const std::string& p) {
  const auto sh0 = w_->local_shape(p + "mlp.experts.0.gate_proj.trellis");
  const int k2 = sh0.size() == 3 && sh0[2] % 8 == 0 ? int(sh0[2] / 8) : 0;
  if (!moe_k2_ok(k2) || w_->local_shape(p + "mlp.experts.0.down_proj.trellis").back() != sh0[2])
    qlog::fail("load", "%smlp.experts: trellis width %lld (K %.1f) — the expert kernels take K 4, 3.5 and 3", p.c_str(),
               sh0.empty() ? 0LL : (long long)sh0.back(), sh0.empty() ? 0.0 : sh0.back() / 16.0);
  const size_t kTW = moe_tile_words(k2), kTgu = moe_tgu_words(k2), kTd = moe_td_words(k2);
  const size_t kTrB = size_t(96) * 48 * kTW * 4;  // one slice's bytes (gate, up, down alike)
  std::vector<uint8_t> gu(size_t(kExperts) * 2 * kTrB);
  std::vector<uint32_t> td(size_t(kExperts) * kTd), tgu(size_t(kExperts) * kTgu);
  std::vector<uint16_t> suh_gu(size_t(kExperts) * 2 * kLatent), svh_gu(size_t(kExperts) * 2 * kMoeInterR);
  std::vector<uint16_t> suh_d(size_t(kExperts) * kMoeInterR), svh_d(size_t(kExperts) * kLatent);
  std::vector<Weights::Job> jobs;
  for (int e = 0; e < kExperts; e++) {
    const std::string x = p + "mlp.experts." + std::to_string(e) + ".";
    for (int j = 0; j < 2; j++) {
      const std::string k = x + (j ? "up_proj." : "gate_proj.");
      if (w_->local_bytes(k + "trellis") != kTrB || w_->local_bytes(k + "suh") != size_t(kLatent) * 2 ||
          w_->local_bytes(k + "svh") != size_t(kMoeInterR) * 2)
        qlog::fail("load", "%s: expert slice shapes", k.c_str());
      jobs.push_back({k + "trellis", gu.data() + (size_t(e) * 2 + j) * kTrB});
      jobs.push_back({k + "suh", suh_gu.data() + (size_t(e) * 2 + j) * kLatent});
      jobs.push_back({k + "svh", svh_gu.data() + (size_t(e) * 2 + j) * kMoeInterR});
    }
    const std::string k = x + "down_proj.";
    if (w_->local_bytes(k + "trellis") != kTd * 4 || w_->local_bytes(k + "suh") != size_t(kMoeInterR) * 2 ||
        w_->local_bytes(k + "svh") != size_t(kLatent) * 2)
      qlog::fail("load", "%s: expert slice shapes", k.c_str());
    jobs.push_back({k + "trellis", td.data() + size_t(e) * kTd});
    jobs.push_back({k + "suh", suh_d.data() + size_t(e) * kMoeInterR});
    jobs.push_back({k + "svh", svh_d.data() + size_t(e) * kLatent});
  }
  w_->read_many(jobs);
  // gate / up slices → tgu [e][96 kt][48 nt][2][kTW words]; P480: then every tile pair (tgu: gate | up, td: 2j | 2j + 1)
  // word-interleaved for the kernels' 8-byte loads (moe_pair_interleave)
  const bool il = patch::on(patch::moe_pair_ld);
  // P550: then the pairs as quads (moe_quad_pack) — K 3.5 / K 3 experts only (K 4's 256 B pairs read at the full rate)
  const bool quad = il && k2 != 8 && patch::on(patch::moe_quad_ld);
  auto pack = [&](int e0, int e1) {
    for (int e = e0; e < e1; e++)
      for (int kt = 0; kt < 96; kt++)
        for (int nt = 0; nt < 48; nt++) {
          uint32_t* d = tgu.data() + size_t(e) * kTgu + (size_t(kt) * 48 + nt) * 2 * kTW;
          const size_t so = (size_t(kt) * 48 + nt) * kTW * 4;
          std::memcpy(d, gu.data() + (size_t(e) * 2 + 0) * kTrB + so, kTW * 4);
          std::memcpy(d + kTW, gu.data() + (size_t(e) * 2 + 1) * kTrB + so, kTW * 4);
        }
    if (il)
      for (int e = e0; e < e1; e++) {
        moe_pair_interleave(tgu.data() + size_t(e) * kTgu, kTgu / (2 * kTW), k2);
        moe_pair_interleave(td.data() + size_t(e) * kTd, kTd / (2 * kTW), k2);
        if (quad) moe_quad_pack(tgu.data() + size_t(e) * kTgu, 96, k2), moe_quad_pack(td.data() + size_t(e) * kTd, 48, k2);
      }
  };
  const int nth = load_threads();
  std::vector<std::thread> th;
  for (int t = 0; t < nth; t++) th.emplace_back(pack, kExperts * t / nth, kExperts * (t + 1) / nth);
  for (auto& x : th) x.join();
  auto upv = [&](const void* src, size_t n) {
    void* d = dev_alloc(n);
    CUDA_CHECK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
    return d;
  };
  f.moe.tgu = static_cast<const uint32_t*>(upv(tgu.data(), tgu.size() * 4));
  f.moe.td = static_cast<const uint32_t*>(upv(td.data(), td.size() * 4));
  f.moe.k2 = k2;
  f.moe.il = il;
  f.moe.quad = quad;
  f.moe.suh_gu = static_cast<const half*>(upv(suh_gu.data(), suh_gu.size() * 2));
  f.moe.svh_gu = static_cast<const half*>(upv(svh_gu.data(), svh_gu.size() * 2));
  f.moe.suh_d = static_cast<const half*>(upv(suh_d.data(), suh_d.size() * 2));
  f.moe.svh_d = static_cast<const half*>(upv(svh_d.data(), svh_d.size() * 2));
}

void Engine::load_layer(int i) {
  auto& l = *L_[i];
  const std::string p = "model.layers." + std::to_string(i) + ".";
  for (int k = 0; k < 2; k++) {
    const std::string h = p + (k ? "hc_mlp_layer" : "hc_attn_layer") + ".hc_pre.";
    auto fn = host_as<float>(*w_, h + "hc_fn", size_t(kHcMix) * kHcDim);
    auto base = host_as<float>(*w_, h + "hc_base", kHcMix);
    auto sc = host_as<float>(*w_, h + "hc_scale", 2);
    auto nw = host_as<uint16_t>(*w_, p + (k ? "post_attention_layernorm.weight" : "input_layernorm.weight"), kHidden);
    (k ? l.hf : l.ha) = ihc_make(kHcMix, fn.data(), base.data(), sc.data(), nw.data());
  }
  load_attn(l.a, p, is_dsa(i));
  FfnW& f = l.f;
  f.dense = i == 0;
  if (f.dense) {
    want_exl3(f.gate, p + "mlp.gate_proj");
    want_exl3(f.up, p + "mlp.up_proj");
    want_exl3(f.down, p + "mlp.down_proj");
    want(p + "mlp.post_fc2_norm.weight", &f.norm);
  } else {
    want_exl3(f.gate, p + "mlp.shared_experts.gate_proj");
    want_exl3(f.up, p + "mlp.shared_experts.up_proj");
    want_exl3(f.down, p + "mlp.shared_experts.down_proj");
    want_exl3(f.ldown, p + "mlp.routed_expert_down_proj");
    want_exl3(f.lup, p + "mlp.routed_expert_up_proj");
    want(p + "mlp.combine_output_norm.weight", &f.norm);
    want(p + "mlp.gate.weight", &f.moe.router);
    want(p + "mlp.gate.e_score_correction_bias", &f.moe.bias);
  }
  flush();
  if (!f.dense) load_experts(f, p);
  for (const Exl3Mat* m : {&l.a.qa, &l.a.kva, &l.a.qb, &l.a.gate, &l.a.o, &l.a.iq, &f.gate, &f.up, &f.down, &f.ldown,
                           &f.lup})
    if (m->trellis) {
      xws_bytes_ = std::max(xws_bytes_, exl3_ws_bytes(*m, c_.max_rows));
      xws_side_ = std::max(xws_side_, exl3_ws_bytes(*m, std::min(c_.logit_rows, kDecRowsMax)));  // (P530: ≤ 128)
    }
  if (l.a.qa.trellis && f.gate.trellis) {  // P400 / P544 pairs (q_a + kv_a, shared gate + up): both partials in one ws
    const int pr = std::min(c_.logit_rows, kDecRowsMax);  // (P544: up to 128 rows)
    const size_t p = std::max(exl3_ws_bytes2(l.a.qa, l.a.kva, pr), exl3_ws_bytes2(f.gate, f.up, pr));
    xws_bytes_ = std::max(xws_bytes_, p), xws_side_ = std::max(xws_side_, p);
  }
}

void Engine::grow_xws() {
  if (xws_ && xws_have_ >= xws_bytes_) return;
  if (xws_) {
    CUDA_CHECK(cudaStreamSynchronize(s_));
    cudaFree(xws_);
  }
  CUDA_CHECK(cudaMalloc(&xws_, std::max<size_t>(xws_bytes_, 256)));
  xws_have_ = xws_bytes_;
}

Engine::Engine(const EngineCfg& c) : c_(c) {
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s2_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s3_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s4_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s5_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s6_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_pfj_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_cut_, cudaEventDisableTiming));
  for (auto& e : ev_side_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  for (auto& e : in_ev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < c_.slots)
    qlog::fail("engine", "config: slots %d ctx %d max_rows %d logit_rows %d", c_.slots, c_.ctx, c_.max_rows,
               c_.logit_rows);
  qlog::info("engine", "rank%d · patches: %s", c_.rank, patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank);
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port);
  exl3_init();
  const int MR = c_.max_rows, LR = c_.logit_rows, S = c_.slots;

  // ---- weights ----
  for (int i = 0; i < kLayers; i++) L_.push_back(std::make_unique<Layer>());
  for (int i = 0; i < kLayers; i++) {
    load_layer(i);
    w_->drop_cache();
    if (i % 7 == 6) qlog::info("load", "rank%d · layers 0–%d · %.0f s", c_.rank, i,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  for (int e = 0, i = 0; i < kLayers; i++)
    if (is_engram(i)) L_[i]->engram = e++;
  {
    auto fn = host_as<float>(*w_, "model.hc_head.hc_head_fn", size_t(4) * kHcDim);
    auto base = host_as<float>(*w_, "model.hc_head.hc_head_base", 4);
    auto sc = host_as<float>(*w_, "model.hc_head.hc_head_scale", 1);
    auto nw = host_as<uint16_t>(*w_, "model.norm.weight", kHidden);
    head_ = ihc_make(4, fn.data(), base.data(), sc.data(), nw.data());
  }
  want_exl3(lm_, "lm_head");
  want("model.embed_tokens.trellis", &emb_);
  want("model.embed_tokens.signs", &emb_signs_);
  flush();
  w_->drop_cache();
  if (lm_.out != kVh) qlog::fail("load", "lm_head: %d vocabulary rows a rank, expected %d", lm_.out, kVh);
  xws_bytes_ = std::max(xws_bytes_, exl3_ws_bytes(lm_, std::max(LR, kDflyBlock * S)));
  grow_xws();
  // the side streams' own EXL3 workspaces (P185's decode partials; side work only at M ≤ 64)
  CUDA_CHECK(cudaMalloc(&xws2_, std::max<size_t>(xws_side_, 256)));
  CUDA_CHECK(cudaMalloc(&xws4_, std::max<size_t>(xws_side_, 256)));

  // ---- caches ----
  cap_pos_ = long(c_.ctx) + kKvSlack;
  drows_ = (rows_for(cap_pos_) + kRowsAlign - 1) / kRowsAlign * kRowsAlign;
  dpages_ = (pages_for(cap_pos_) + kPagesAlign - 1) / kPagesAlign * kPagesAlign;
  ring_ = kWindow + std::max(LR, kDflyBlock + 2);
  for (int i = 0, d = 0, w = 0; i < kLayers; i++) {
    dsa_of_[i] = is_dsa(i) ? d++ : -1;
    swa_of_[i] = is_dsa(i) ? -1 : w++;
  }
  for (int i = 0; i < kLayers; i++) {
    if (is_dsa(i)) {
      dkv_.push_back(static_cast<bf16*>(mmalloc(size_t(S) * drows_ * kRowB)));
      IdxCache ic;
      ic.pool = static_cast<uint8_t*>(mmalloc(size_t(S) * dpages_ * kIdxPage));
      ic.tail = dmalloc<bf16>(size_t(S) * kIdxRing * kIdxDim);
      ic.slot_pages = dpages_, ic.rank = c_.rank, ic.nrank = 2;
      ic_.push_back(ic);
    } else {
      skv_.push_back(dmalloc<bf16>(size_t(S) * ring_ * kKvRow));
    }
  }
  hist_.assign(S, 0);
  toks_.assign(S, {});
  kv_cover_.assign(S, 0);
  src_pos_.assign(S, -1);
  pool_on_ = patch::on(patch::kv_pool);
  kv_total_ = size_t(S) * kv_need(c_.ctx);  // until kv_pool_init: every slot's whole context

  // ---- activations ----
  moe_ = moe_scratch(MR);
  R_ = dmalloc<bf16>(size_t(MR) * kHcDim);
  inp_ = dmalloc<bf16>(size_t(MR) * kHidden), aout_ = dmalloc<bf16>(size_t(MR) * kHidden);
  fout_ = dmalloc<bf16>(size_t(MR) * kHidden), zb_ = dmalloc<bf16>(size_t(MR) * kHidden);
  cqr_ = dmalloc<bf16>(size_t(MR) * kQLora), cq_ = dmalloc<bf16>(size_t(MR) * kQLora);
  kvr_ = dmalloc<bf16>(size_t(MR) * 640), krow_ = dmalloc<bf16>(size_t(MR) * kKvRow);
  q_ = dmalloc<bf16>(size_t(MR) * 32 * kQkDim), q576_ = dmalloc<bf16>(size_t(MR) * 32 * kKvRow);
  o_ = dmalloc<bf16>(size_t(MR) * 32 * kKvLora), g_ = dmalloc<bf16>(size_t(MR) * 32 * kVDim);
  y_ = dmalloc<bf16>(size_t(MR) * 32 * kVDim);
  kt_ = dmalloc<bf16>(size_t(MR) * kIdxDim), hw_ = dmalloc<bf16>(size_t(MR) * kIdxHeads);
  qi_ = dmalloc<bf16>(size_t(MR) * kIdxHeads * kIdxDim), q8_ = dmalloc<uint8_t>(size_t(MR) * kIdxHeads * kIdxDim);
  ex_ = dmalloc<bf16>(size_t(MR) * kEngramRankK), ep_ = dmalloc<bf16>(size_t(MR) * kEngramProjN);
  g1_ = dmalloc<bf16>(size_t(MR) * kDenseInter / 2), u1_ = dmalloc<bf16>(size_t(MR) * kDenseInter / 2);
  a1_ = dmalloc<bf16>(size_t(MR) * kDenseInter / 2);
  xl_ = dmalloc<bf16>(size_t(MR) * kLatent), yl_ = dmalloc<bf16>(size_t(MR) * kLatent);
  post_a_ = dmalloc<float>(size_t(MR) * 4), post_f_ = dmalloc<float>(size_t(MR) * 4);
  ihc_ws_ = dmalloc<float>(ihc_ws_floats(MR));
  part_ = dmalloc<float>(size_t(2) * MR * kSlab), recv_ = dmalloc<float>(size_t(2) * MR * kSlab);
  idx_y_ = dmalloc<float>(size_t(MR) * kIdxProjN), wq_ = dmalloc<float>(size_t(MR) * kIdxHeads);
  z32_ = dmalloc<float>(size_t(MR) * kHidden), mw_ = dmalloc<float>(size_t(MR) * kTopK);
  cand_ = dmalloc<IdxCand>(size_t(MR) * kIdxList), cand2_ = dmalloc<IdxCand>(size_t(2) * MR * kIdxList);
  d_idx_ = dmalloc<int>(size_t(MR) * kIdxTop), d_hash_ = dmalloc<int>(size_t(4) * MR * 16);
  d_mids_ = dmalloc<int>(size_t(MR) * kTopK);
  d_lseq_ = dmalloc<IdxSeq>(kPfMaxLanes);
  {  // the step's host inputs in one block (P201: one copy up to the end of the rows used)
    size_t o = 0;
    auto at = [&](size_t n) { const size_t a = o; o += (n + 15) & ~size_t(15); return a; };
    const size_t oi = at(size_t(S) * sizeof(IdxSeq)), os = at(size_t(S + 1) * 4), ol = at(size_t(S) * 8),
                 olr = at(size_t(LR) * 4), ost = at(size_t(LR) * 4), oid = at(size_t(MR) * 4),
                 oar = at(size_t(MR) * sizeof(AttnRow));
    in_d_ = dmalloc<uint8_t>(o);
    for (auto& h : in_h_) CUDA_CHECK(cudaHostAlloc(&h, o, cudaHostAllocDefault));
    d_iseq_ = reinterpret_cast<IdxSeq*>(in_d_ + oi), d_starts_ = reinterpret_cast<int*>(in_d_ + os);
    d_look_ = reinterpret_cast<int*>(in_d_ + ol), d_lrows_ = reinterpret_cast<int*>(in_d_ + olr);
    d_st_ = reinterpret_cast<int*>(in_d_ + ost), d_ids_ = reinterpret_cast<int*>(in_d_ + oid);
    d_arow_ = reinterpret_cast<AttnRow*>(in_d_ + oar);  // (last: a copy ends at its row M)
  }
  ep4_ = dmalloc<bf16>(size_t(4) * LR * kEngramProjN);
  {
    const size_t aw = attn_core_ws_bytes(MR, 32, kAttnMaxList);
    aws_ = dmalloc<uint8_t>(aw);  // zeroed once (its counters return to zero after every call)
    iws_bytes_ = std::max(idx_ws_bytes(1, int(std::min<long>(cap_pos_, INT32_MAX)), 2),
                          std::min(idx_ws_bytes(std::min(MR, 256), int(std::min<long>(cap_pos_, INT32_MAX)), 2),
                                   size_t(512) << 20));
    iws_ = dmalloc<uint8_t>(iws_bytes_);
  }
  Rg_ = dmalloc<bf16>(size_t(LR) * kHcDim), fg_ = dmalloc<bf16>(size_t(LR) * kHidden);
  hbuf_ = dmalloc<bf16>(size_t(LR) * kHidden), pg_ = dmalloc<float>(size_t(LR) * 4);
  lgh_ = dmalloc<float>(size_t(LR) * kVh), lg_ = dmalloc<float>(size_t(LR) * kVocab);
  src_h_ = dmalloc<bf16>(size_t(S) * kHidden), src_sel_ = dmalloc<int>(size_t(S) * kDflyLayers * kIdxTop);
  sel_st_ = dmalloc<int>(size_t(kDflyLayers) * LR * kIdxTop);
  kt_st_ = dmalloc<bf16>(size_t(12) * LR * kIdxDim);
  CUDA_CHECK(cudaDeviceSynchronize());
  malloc_trim(0);
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  qlog::ok("engine", "rank%d · loaded in %.0f s · %d slots × %d positions (DSA %ld rows / %ld IndexPool pages a slot, "
           "SWA ring %d) · max_rows %d · logit_rows %d · GPU free %.1f GiB", c_.rank,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), S, c_.ctx, drows_, dpages_,
           ring_, MR, LR, fr / 1073741824.0);
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  for (auto& l : L_) ihc_free(l->ha), ihc_free(l->hf);
  ihc_free(head_);
  for (auto& e : eng_) {
    engram_table_free(e->tab);
    engram_proj_free(e->proj);
    engram_gate_free(e->gate);
  }
  if (eng_ready_) engram_hash_free(ehash_);
  dfl_.reset();
  if (moe_) moe_scratch_free(moe_);
  for (void* p : arena_) cudaFree(p);
  for (auto* p : dkv_) cudaFree(p);
  for (auto& ic : ic_) cudaFree(ic.pool), cudaFree(ic.tail);
  for (auto* p : skv_) cudaFree(p);
  for (auto& v : ck_)
    for (auto& e : v) cudaFree(e.buf);
  for (void* p : std::initializer_list<void*>{R_, inp_, aout_, fout_, zb_, cqr_, cq_, kvr_, krow_, q_, q576_, o_, g_,
                                              y_, kt_, hw_, qi_, q8_, ex_, ep_, g1_, u1_, a1_, xl_, yl_, post_a_,
                                              post_f_, ihc_ws_, part_, recv_, idx_y_, wq_, z32_, mw_, cand_, cand2_,
                                              in_d_, ep4_, xws2_, xws4_, d_lseq_, d_idx_, d_hash_, d_mids_, xws_, aws_, iws_, Rg_, fg_,
                                              hbuf_, pg_, lgh_, lg_, src_h_, src_sel_, sel_st_, kt_st_, mem_d_,
                                              d_taps_, tap_r_, tap_a_, tap_f_, tap_e_, tap_h_, tap_route_, tap_sel_})
    if (p) cudaFree(p);
  for (auto* h : in_h_)
    if (h) cudaFreeHost(h);
  for (auto& g : graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
    for (cudaGraphExec_t x : g.more) cudaGraphExecDestroy(x);
  }
  for (cudaEvent_t e : ev_side_)
    if (e) cudaEventDestroy(e);
  for (cudaEvent_t e : {ev_fork_, ev_cut_, ev_pfj_, in_ev_[0], in_ev_[1]})
    if (e) cudaEventDestroy(e);
  comm_.reset();
  for (cudaStream_t x : {s2_, s3_, s4_, s5_, s6_, s_})
    if (x) cudaStreamDestroy(x);
}

// ---- Engram ---------------------------------------------------------------------------------------------------------
void Engine::engram_init() {
  if (eng_ready_) return;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> lookup;
  int64_t mult[4][3], prime[4][16], off[4][16];
  double load_s = 0;
  bool direct = true;
  for (int i = 0, e = 0; i < kLayers; i++) {
    if (!is_engram(i)) continue;
    const std::string p = "model.layers." + std::to_string(i) + ".engram_layer.";
    auto E = std::make_unique<EngramL>();
    const std::string tr = p + "multi_head_embedding.embedding.trellis";
    E->tab = engram_table_load(c_.model_dir + "/" + w_->info(tr).file, i, c_.rank, 2);
    load_s += E->tab.load_s, direct = direct && E->tab.direct;
    auto lk = host_as<int32_t>(*w_, p + "lookup_table", kVocab);
    if (lookup.empty()) lookup = lk;
    else if (lk != lookup) qlog::fail("engram", "layer %d: lookup_table differs from layer 1's", i);
    std::memcpy(mult[e], E->tab.mult, sizeof mult[e]);
    std::memcpy(prime[e], E->tab.prime, sizeof prime[e]);
    std::memcpy(off[e], E->tab.off, sizeof off[e]);
    auto hn = host_as<uint16_t>(*w_, p + "head_norm.weight", size_t(kEngramHeads) * kEngramDim);
    CUDA_CHECK(cudaMalloc(&E->head_norm, hn.size() * 2));
    CUDA_CHECK(cudaMemcpy(E->head_norm, hn.data(), hn.size() * 2, cudaMemcpyHostToDevice));
    auto kw = w_->raw(p + "key_proj.weight"), vw = w_->raw(p + "value_proj.weight");
    auto kb = w_->raw(p + "key_proj.bias"), vb = w_->raw(p + "value_proj.bias");
    if (kw.size() != size_t(4) * kHidden * 1536 * 2 || vw.size() != size_t(kHidden) * 1536 * 2)
      qlog::fail("engram", "layer %d: projection shapes", i);
    E->proj = engram_proj_make(reinterpret_cast<const uint16_t*>(kw.data()), reinterpret_cast<const uint16_t*>(vw.data()),
                               reinterpret_cast<const uint16_t*>(kb.data()), reinterpret_cast<const uint16_t*>(vb.data()),
                               c_.rank);
    auto nk = host_as<uint16_t>(*w_, p + "norm_key.weight", size_t(4) * kHidden);
    auto nq = host_as<uint16_t>(*w_, p + "norm_query.weight", size_t(4) * kHidden);
    auto bs = host_as<uint16_t>(*w_, p + "branch_scales", size_t(4) * kHidden);
    auto gm = host_as<uint16_t>(*w_, p + "unified_pre_gamma", kHidden);
    E->gate = engram_gate_make(nk.data(), nq.data(), bs.data(), gm.data());
    eng_.push_back(std::move(E));
    e++;
  }
  ehash_ = engram_hash_make(lookup.data(), mult, prime, off);
  w_->drop_cache();
  CUDA_CHECK(cudaDeviceSynchronize());
  eng_ready_ = true;
  int64_t rows = 0;
  for (auto& e : eng_) rows += e->tab.row1 - e->tab.row0;
  qlog::ok("engram", "rank%d · heads %d–%d of 4 layers · %.1f GiB managed · read %.0f s%s · %.0f s", c_.rank,
           8 * c_.rank, 8 * c_.rank + 7, rows * double(kEngramWords * 2) / 1073741824.0, load_s,
           direct ? " (O_DIRECT)" : "", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// ---- P125 kv_pool (accounting) -------------------------------------------------------------------------------------
namespace {
double mem_free_local() {  // MemFree (GiB): GB10's CUDA allocations come from free pages only, not the page cache
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("kv pool", "cannot read /proc/meminfo");
  char k[64], u[16];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %15s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemFree:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("kv pool", "no MemFree in /proc/meminfo");
  return v / 1048576.0;
}
size_t chunks(size_t b) { return (b + Engine::kChunk - 1) / Engine::kChunk; }
bool g_discard = true;  // cudaMemDiscardBatchAsync works here (off after its first failure)
}  // namespace

long Engine::rows_for(long tokens) const {
  const long pages = (tokens + 255) / 256;
  return (pages + 1) / 2 * 256;  // rank 0's count (rank 1 holds the same or 256 fewer): both ranks count alike
}
long Engine::pages_for(long tokens) const { return ((tokens + 255) / 256 + 1) / 2; }

size_t Engine::kv_need(long tokens) const {
  const long t = std::min(cap_pos_, tokens + kKvSlack);
  return size_t(12) * (chunks(size_t(rows_for(t)) * kRowB) + chunks(size_t(pages_for(t)) * kIdxPage));
}
size_t Engine::kv_held(int slot) const {
  const long c = kv_cover_.at(slot);
  return c ? size_t(12) * (chunks(size_t(rows_for(c)) * kRowB) + chunks(size_t(pages_for(c)) * kIdxPage)) : 0;
}
size_t Engine::kv_free() const {
  if (!pool_on_) return 0;
  size_t used = 0;
  for (int s = 0; s < c_.slots; s++) used += kv_held(s) + ckpt_held(s);
  return used >= kv_total_ ? 0 : kv_total_ - used;
}

void Engine::kv_ensure(const std::vector<int>& slot, const std::vector<long>& end) {
  for (size_t b = 0; b < slot.size(); b++)
    if (end[b] > c_.ctx) qlog::fail("engine", "slot %d: positions up to %ld past the context %d", slot[b], end[b] - 1,
                                    c_.ctx);
  if (!pool_on_) return;
  size_t need = 0;
  const size_t fr = kv_free();
  for (size_t b = 0; b < slot.size(); b++) {
    const int s = slot[b];
    const long cov = std::min(cap_pos_, end[b] + kKvSlack);
    if (cov <= kv_cover_[s]) continue;
    const size_t want = kv_need(end[b]), have = kv_held(s);
    const size_t n = want > have ? want - have : 0;
    if (need + n > fr) {
      char m[240];
      std::snprintf(m, sizeof m, "KV pool full: slot %d needs %zu more chunks for %ld tokens, %zu of %zu free%s", s, n,
                    end[b], fr - need, kv_total_, need ? " after the step's other sequences" : "");
      qlog::warn("kv pool", "%s", m);
      throw KvFull(s, m);
    }
    need += n;
  }
  for (size_t b = 0; b < slot.size(); b++)
    kv_cover_[slot[b]] = std::max(kv_cover_[slot[b]], std::min(cap_pos_, end[b] + kKvSlack));
}

void Engine::kv_discard(int slot, long from_tokens) {
  if (!g_discard) return;
  std::vector<void*> p;
  std::vector<size_t> n;
  auto add = [&](uint8_t* base, size_t keep, size_t total) {
    keep = (keep + kChunk - 1) / kChunk * kChunk;
    if (keep < total) p.push_back(base + keep), n.push_back(total - keep);
  };
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  for (size_t d = 0; d < dkv_.size(); d++) {
    add(reinterpret_cast<uint8_t*>(dkv_[d]) + size_t(slot) * rb, size_t(rows_for(from_tokens)) * kRowB, rb);
    add(ic_[d].pool + size_t(slot) * pb, size_t(pages_for(from_tokens)) * kIdxPage, pb);
  }
  if (p.empty()) return;
  const cudaError_t e = cudaMemDiscardBatchAsync(p.data(), n.data(), p.size(), 0, s_);
  if (e != cudaSuccess) {
    cudaGetLastError();
    g_discard = false;
    qlog::warn("kv pool", "cudaMemDiscardBatchAsync: %s — pages of reset slots stay taken", cudaGetErrorString(e));
  }
}

void Engine::reset(int slot) {
  hist_.at(slot) = 0;
  toks_.at(slot).clear();
  src_pos_.at(slot) = -1;
  if (kv_cover_[slot]) kv_discard(slot, 0);
  kv_cover_[slot] = 0;
  if (!ck_.empty())  // P146: the slot's checkpoints go with its caches
    for (int k = 0; k < ckpt_cap(); k++) ckpt_drop(slot, k);
}

void Engine::set_history(int slot, int n) {
  hist_.at(slot) = n;
  toks_.at(slot).resize(n, kPad);
  kv_cover_.at(slot) = std::max(kv_cover_[slot], std::min(cap_pos_, long(n) + kKvSlack));
}

std::vector<double> Engine::mem_free_gib() {
  if (!mem_d_) mem_d_ = dmalloc<float>(8);
  const float v[2] = {float(mem_free_local()), 0.f};
  CUDA_CHECK(cudaMemcpyAsync(mem_d_, v, 8, cudaMemcpyHostToDevice, s_));
  comm_->all_gather_f32(mem_d_, mem_d_ + 4, 2, s_);  // [rank0 ‖ rank1], 2 floats each
  float h[4];
  CUDA_CHECK(cudaMemcpyAsync(h, mem_d_ + 4, 16, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return {double(h[0]), double(h[2])};
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  if (!pool_on_) return 0;
  for (int s = 0; s < c_.slots; s++) reset(s);
  CUDA_CHECK(cudaDeviceSynchronize());
  malloc_trim(0);
  const auto f = mem_free_gib();  // both ranks: the same numbers, so the same chunk count
  const double room = std::min(f[0], f[1]) - reserve_gib;
  long want = long(std::floor(std::max(0.0, room) * 1073741824.0 / kChunk));
  if (max_gib > 0) want = std::min(want, long(max_gib * 1073741824.0 / kChunk));
  const size_t least = kv_need(std::min<long>(c_.ctx, c_.max_rows + c_.logit_rows));
  if (want < long(least))
    qlog::fail("kv pool", "room for %.2f GiB of caches (MemFree rank0 %.1f, rank1 %.1f GiB, %.1f GiB kept free%s) — not "
               "even one %d-token sequence", want * double(kChunk) / 1073741824.0, f[0], f[1], reserve_gib,
               max_gib > 0 ? ", capped" : "", c_.max_rows + c_.logit_rows);
  kv_total_ = size_t(want);
  long lo = 0, hi = c_.ctx;  // the longest sequence the whole pool holds (≤ ctx)
  while (lo < hi) {
    const long m = (lo + hi + 1) / 2;
    if (kv_need(m) <= size_t(want)) lo = m;
    else hi = m - 1;
  }
  const double per_tok = 12.0 * (double(kRowB) / 2 + double(kIdxPage) / 512);
  qlog::ok("kv pool", "rank%d · %ld chunks · %.2f GiB · ≈ %.2fM tokens (%.0f B a token a rank; one request ≤ %ld) · "
           "MemFree rank0 %.2f, rank1 %.2f GiB (%.1f kept free%s)", c_.rank, want, want * double(kChunk) / 1073741824.0,
           want * double(kChunk) / per_tok / 1e6, per_tok, lo, f[0], f[1], reserve_gib, max_gib > 0 ? ", capped" : "");
  return size_t(want);
}

// ---- P146 prefix_ckpt -------------------------------------------------------------------------------------------------
bool Engine::ckpt_on() const { return pool_on_ && patch::on(patch::prefix_ckpt); }
size_t Engine::ckpt_bytes(long) const {
  return skv_.size() * size_t(ring_) * kRowB + ic_.size() * size_t(kIdxRing) * kIdxDim * 2;
}
size_t Engine::ckpt_held(int slot) const {
  size_t n = 0;
  if (!ck_.empty())
    for (auto& e : ck_.at(slot))
      if (e.pos >= 0) n += ckpt_need(e.pos);
  return n;
}
void Engine::ckpt_init(int per_slot) {
  if (!ckpt_on() || per_slot < 1) return;
  if (ck_.empty()) {
    ck_.assign(c_.slots, std::vector<Ckpt>(per_slot));
    for (auto& v : ck_)
      for (auto& e : v) e.buf = static_cast<uint8_t*>(mmalloc(ckpt_bytes(0)));
  } else if (ckpt_cap() != per_slot) {
    qlog::fail("ckpt", "%d entries a slot asked, %d made", per_slot, ckpt_cap());
  }
  for (int s = 0; s < c_.slots; s++)
    for (int k = 0; k < per_slot; k++) ckpt_drop(s, k);
}
void Engine::ckpt_move(int slot, uint8_t* p, bool save) {
  auto cp = [&](void* ck, const void* live, size_t n) {
    CUDA_CHECK(cudaMemcpyAsync(save ? ck : const_cast<void*>(live), save ? live : ck, n, cudaMemcpyDeviceToDevice, s_));
  };
  const size_t rb = size_t(ring_) * kRowB, tb = size_t(kIdxRing) * kIdxDim * 2;
  for (size_t i = 0; i < skv_.size(); i++) cp(p + i * rb, reinterpret_cast<uint8_t*>(skv_[i]) + size_t(slot) * rb, rb);
  p += skv_.size() * rb;
  for (size_t d = 0; d < ic_.size(); d++) cp(p + d * tb, reinterpret_cast<uint8_t*>(ic_[d].tail) + size_t(slot) * tb, tb);
}
bool Engine::ckpt_save(int slot, int k) {
  auto& e = ck_.at(slot).at(k);
  const long q = hist_.at(slot);
  if (e.pos >= 0) ckpt_drop(slot, k);
  if (ckpt_need(q) > kv_free()) return false;
  ckpt_move(slot, e.buf, true);
  e.pos = q;
  return true;
}
void Engine::ckpt_restore(int slot, int k) {
  auto& e = ck_.at(slot).at(k);
  const long q = e.pos;
  if (q < 0 || q > hist_.at(slot)) qlog::fail("ckpt", "slot %d entry %d at %ld: history %d", slot, k, q, hist_.at(slot));
  ckpt_move(slot, e.buf, false);
  hist_[slot] = int(q);
  toks_[slot].resize(q);
  src_pos_[slot] = -1;
  for (int j = 0; j < ckpt_cap(); j++)  // the slot rewrites its rows from q on
    if (ck_[slot][j].pos > q) ckpt_drop(slot, j);
  kv_cover_[slot] = std::min(cap_pos_, q + kKvSlack);
  kv_discard(slot, kv_cover_[slot]);
}
bool Engine::ckpt_copy(int dst, int src, int k) {
  const auto& e = ck_.at(src).at(k);
  const long q = e.pos;
  if (dst == src || q < 0 || q > hist_.at(src)) qlog::fail("ckpt", "copy to slot %d from slot %d entry %d at %ld", dst,
                                                          src, k, q);
  if (kv_need(q) > kv_free() + kv_held(dst) + ckpt_held(dst)) return false;
  reset(dst);
  kv_ensure({dst}, {q});
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  for (size_t d = 0; d < dkv_.size(); d++) {
    uint8_t* kv = reinterpret_cast<uint8_t*>(dkv_[d]);
    CUDA_CHECK(cudaMemcpyAsync(kv + dst * rb, kv + src * rb, size_t(rows_for(q)) * kRowB, cudaMemcpyDeviceToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(ic_[d].pool + dst * pb, ic_[d].pool + src * pb, size_t(pages_for(q)) * kIdxPage,
                               cudaMemcpyDeviceToDevice, s_));
  }
  ckpt_move(dst, e.buf, false);
  hist_[dst] = int(q);
  toks_[dst].assign(toks_[src].begin(), toks_[src].begin() + q);
  return true;
}
void Engine::ckpt_drop(int slot, int k) {
  auto& e = ck_.at(slot).at(k);
  if (e.pos >= 0 && g_discard) {
    void* p = e.buf;
    size_t n = ckpt_bytes(0) / kChunk * kChunk;
    if (n && cudaMemDiscardBatchAsync(&p, &n, 1, 0, s_) != cudaSuccess) cudaGetLastError(), g_discard = false;
  }
  e.pos = -1;
}

// ---- taps -----------------------------------------------------------------------------------------------------------
void Engine::set_taps(const std::vector<int>& rows) {
  for (void* p : std::initializer_list<void*>{d_taps_, tap_r_, tap_a_, tap_f_, tap_e_, tap_h_, tap_route_, tap_sel_})
    if (p) cudaFree(p);
  d_taps_ = nullptr, tap_r_ = tap_a_ = tap_f_ = tap_e_ = tap_h_ = nullptr, tap_route_ = tap_sel_ = nullptr;
  taps_ = rows;
  for (auto& x : dbg_) cudaFree(x.p);
  dbg_.clear();
  const size_t n = rows.size();
  if (!n) return;
  d_taps_ = dmalloc<int>(n);
  CUDA_CHECK(cudaMemcpy(d_taps_, rows.data(), n * 4, cudaMemcpyHostToDevice));
  tap_r_ = dmalloc<bf16>(size_t(kLayers) * n * kHcDim);
  tap_a_ = dmalloc<bf16>(size_t(kLayers) * n * kHidden), tap_f_ = dmalloc<bf16>(size_t(kLayers) * n * kHidden);
  tap_e_ = dmalloc<bf16>(size_t(4) * n * kHcDim), tap_h_ = dmalloc<bf16>(n * kHidden);
  tap_route_ = dmalloc<int>(size_t(kLayers) * n * kTopK), tap_sel_ = dmalloc<int>(size_t(12) * n * kIdxTop);
  CUDA_CHECK(cudaMemset(tap_route_, 0xff, size_t(kLayers) * n * kTopK * 4));
}
void Engine::dbg_keep(const char* name, const void* src, int width) {
  if (!dbg_on_ || taps_.empty()) return;
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, taps_.size() * size_t(width)));
  gather_rows(src, width, d_taps_, int(taps_.size()), p, width, width, s_);
  dbg_.push_back(Dbg{name, p, width});
}
void Engine::tap(void* dst, const void* src, long ld, int width) {
  gather_rows(src, ld, d_taps_, int(taps_.size()), dst, width, width, s_);
}

// ---- side streams (P203–P205) ---------------------------------------------------------------------------------------
void Engine::side_fork(cudaStream_t t) {
  CUDA_CHECK(cudaEventRecord(ev_fork_, s_));
  CUDA_CHECK(cudaStreamWaitEvent(t, ev_fork_, 0));
}
void Engine::side_mark(cudaStream_t t, int k) { CUDA_CHECK(cudaEventRecord(ev_side_[k], t)); }
// In a captured graph (P201 step, P251 draft): an external event record on t (an event-record node, not a kernel) as
// t's last node, so a programmatic launch that depends on t's work takes an ordinary edge from it instead of a second
// programmatic edge beside its own stream's predecessor's — with two programmatic in-edges a kernel read rows its
// predecessors had not finished in some replays (the DSA gate → attn_out join: cold prefill of 33–35 rows, 6 different
// last rows in 6 runs; engine/tests/sched_exact.py). The rule (base core/program's Sides::cut): a cut at the end of
// every side chain joined right before a programmatic launch (P380 attention / IndexPool kernels, P182 EXL3, P360 iHC,
// P077 collectives), and on t before a fork whose first launch is programmatic while t's last node is a kernel. A cut
// delays its join by up to ~10 µs when the side work ends after the main work. Eager: nothing.
void Engine::side_cut(cudaStream_t t) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(t, &st));
  if (st == cudaStreamCaptureStatusActive) CUDA_CHECK(cudaEventRecordWithFlags(ev_cut_, t, cudaEventRecordExternal));
}
void Engine::side_wait(int k) { CUDA_CHECK(cudaStreamWaitEvent(s_, ev_side_[k], 0)); }

// P350 l2pf: called on s_ right before a collective — s5_ forks there and prefetches, paced, the weights read next
// (window kPfFfn: layer pf_L_ + 1's first ones, after the last layer the head; kPfAttn: layer pf_L_'s FFN; kPfCand /
// kPfPart: its DSA attention output), up to the window's budget. Loads into L2 only. s_ joins s5_ at the forward's end.
void Engine::l2pf(int w) {
  if (!l2pf_ || pf_L_ < 0 || l2pf_cfg_[w] <= 0) return;
  if (w == kPfFfn && pf_L_ + 1 == part_L1_ && part_L1_ < kLayers) return;  // (P383: the part ends — it would wait)
  Layer& l = *L_[pf_L_];
  L2Range r[kL2pfMax];
  int n = 0;
  auto add = [&](const void* p, size_t b) {
    if (p && n < kL2pfMax) r[n++] = L2Range{p, b};
  };
  auto mat = [&](const Exl3Mat& m) { add(m.trellis, size_t(m.in) * m.out * m.K / 8); };
  if (w == kPfFfn && pf_L_ + 1 < kLayers) {
    Layer& x = *L_[pf_L_ + 1];
    add(x.ha.fn, size_t(x.ha.nm) * kHcDim * 4);
    mat(x.a.qa), mat(x.a.kva);
    if (x.a.dsa) add(x.a.idx.proj_nk, size_t(kHidden) * kIdxProjN * 2), mat(x.a.iq);
    mat(x.a.qb);
  } else if (w == kPfFfn) {
    add(head_.fn, size_t(head_.nm) * kHcDim * 4), mat(lm_);
  } else if (w == kPfAttn) {
    add(l.hf.fn, size_t(l.hf.nm) * kHcDim * 4);
    if (!l.f.dense) mat(l.f.ldown), add(l.f.moe.router, size_t(kExperts) * kHidden * 2);
    mat(l.f.gate), mat(l.f.up), mat(l.f.down), mat(l.f.lup);
  } else {
    const size_t uv = size_t(l.a.uv.heads) * kVDim * kKvLora * 2;
    if (w == kPfCand) add(l.a.uv.uv_hi, uv), add(l.a.uv.uv_lo, uv);
    mat(l.a.o);
  }
  side_fork(s5_);
  l2_prefetch(r, n, size_t(l2pf_cfg_[w] * double(1 << 20)), (long long)(l2pf_cfg_[4] * 1e3), l2pf_cfg_[5], s5_);
  CUDA_CHECK(cudaEventRecord(ev_pfj_, s5_));
  pf_out_ = true;
}

// ---- one layer --------------------------------------------------------------------------------------------------------
// IndexPool of DSA layer d over the step's rows (x = inp_, c_q = cq_) → d_idx_ [M][2048], the same on both ranks
void Engine::indexpool(AttnW& a, int d, int M, int B, int max_pos) {
  if (side_dec_) {  // P381: proj + pool issued on s6_ at the attention's start (attention())
    exl3_linear(a.iq, cq_, M, kQLora, qi_, s_, xws_);
    side_wait(9);
  } else {
    idx_proj(inp_, M, a.idx, idx_y_, kt_, hw_, s_);
    idx_pool(kt_, d_iseq_, B, M, a.idx, ic_[d], s_);
  }
  if (kt_keep_) CUDA_CHECK(cudaMemcpyAsync(kt_st_ + size_t(d) * c_.logit_rows * kIdxDim, kt_,
                                           size_t(M) * kIdxDim * 2, cudaMemcpyDeviceToDevice, s_));
  if (!side_dec_) exl3_linear(a.iq, cq_, M, kQLora, qi_, s_, xws_);
  idx_query(qi_, hw_, d_iseq_, B, M, a.idx, q8_, wq_, s_);
  idx_select(q8_, wq_, d_iseq_, B, M, max_pos, ic_[d], cand_, iws_, iws_bytes_, s_);
  CHK("idx score select");
  l2pf(kPfCand);
  comm_->all_gather_f32(reinterpret_cast<float*>(cand_), reinterpret_cast<float*>(cand2_), size_t(M) * kIdxList * 2,
                        s_);
  CHK("idx cand gather");
  idx_merge(cand2_, 2, d_iseq_, B, M, d_idx_, s_);
  CHK("indexpool");
}

// DSA attention core of M rows (x the attention input, c_q in cq_, list [M][ld]) → out (after post_proj_norm). Rows'
// own keys are stored in the cache by attn_prep (this rank's positions); each rank attends with all 32 heads over its
// positions, the two ranks' partials are merged for this rank's 16 heads.
void Engine::attn_dsa(AttnW& a, int d, int M, const bf16* x, const int* list, int ld, const AttnRow* rows, bf16* out,
                      bool side) {
  const AttnCache c{dkv_[d], drows_, 0, 2, c_.rank};
  if (side) {
    side_wait(0);
  } else {
    exl3_linear(a.qb, cq_, M, kQLora, q_, s_, xws_);
    attn_q_absorb(q_, a.uk, rows, M, kDsaTheta, q576_, s_);
    CHK("dsa qb absorb");
  }
  dbg_keep("q", q_, 32 * kQkDim * 2);
  dbg_keep("q576", q576_, 32 * kKvRow * 2);
  attn_core(q576_, 32, 0, 32, a.sink, list, ld, nullptr, rows, M, c, nullptr, nullptr, part_, aws_, s_, exact_p());
  CHK("attn core");
  const int r = c_.rank;
  l2pf(kPfPart);
  comm_->all_gather_f32(part_ + size_t(1 - r) * M * kSlab, recv_, size_t(M) * kSlab, s_);
  CHK("dsa part gather");
  attn_merge2(part_ + size_t(r) * M * kSlab, recv_ + size_t(1 - r) * M * kSlab, a.sink + 16 * r, M, o_, nullptr, s_);
  CHK("attn merge");
  if (side) side_wait(1);
  else exl3_linear(a.gate, x, M, kHidden, g_, s_, xws_);
  attn_out(o_, a.uv, g_, 16 * kVDim, M, y_, 16 * kVDim, s_);
  exl3_linear(a.o, y_, M, 16 * kVDim, zb_, s_, xws_);
  CHK("dsa gate out o");
  dbg_keep("o", o_, 16 * kKvLora * 2);
  dbg_keep("g", g_, 16 * kVDim * 2);
  dbg_keep("y", y_, 16 * kVDim * 2);
  dbg_keep("zpart", zb_, kHidden * 2);
  l2pf(kPfAttn);
  comm_->all_reduce_bf16(zb_, size_t(M) * kHidden, s_);
  CHK("dsa o ar");
  dbg_keep("z", zb_, kHidden * 2);
  if (!g_defer_a) rmsnorm(zb_, nullptr, a.ppn, M, kHidden, kEps, out, nullptr, s_);
  CHK("attn out");
}

void Engine::attention(Layer& l, int L, int M, int B, int max_pos) {
  AttnW& a = l.a;
  // P203 attn_side: the pieces that do not wait for the attention core run on s2_ under the main chain — SWA: the
  // gate projection (input only) under q / kv / the core; DSA: q_b + absorb (c_q) under the IndexPool selection and
  // its candidate all-gather, then the gate under the core and the (o, lse) exchange. The same kernels on the same
  // operands: the same bits.
  const bool side = side_attn_;
  if (side && !a.dsa) {
    side_fork(s2_);
    exl3_linear(a.gate, inp_, M, kHidden, g_, s2_, xws2_);
    side_cut(s2_);  // (joined right before attn_out's programmatic launch)
    side_mark(s2_, 1);
  }
  if (side_dec_ && a.dsa) {  // P381 dec_side: IndexPool proj + pool (the layer input only) on s6_, joined in indexpool()
    side_fork(s6_);
    idx_proj(inp_, M, a.idx, idx_y_, kt_, hw_, s6_);
    idx_pool(kt_, d_iseq_, B, M, a.idx, ic_[dsa_of_[L]], s6_);
    side_cut(s6_);  // (joined right before idx_query's programmatic launch)
    side_mark(s6_, 9);
  }
  if (exl3_linear2(a.qa, a.kva, inp_, M, kHidden, cqr_, kvr_, s_, xws_)) {  // P400 exl3_pair: one launch, same bits
  } else if (side_kva_) {  // P207 kva_side: kv_a (input only) on s4_ beside q_a
    side_cut(s4_);  // (s4_ may end with P206's router kernel; kv_a's launch is programmatic)
    side_fork(s4_);
    exl3_linear(a.kva, inp_, M, kHidden, kvr_, s4_, xws4_);
    side_cut(s4_);  // (joined right before attn_prep's programmatic launch)
    side_mark(s4_, 7);
    exl3_linear(a.qa, inp_, M, kHidden, cqr_, s_, xws_);
    side_wait(7);
  } else {
    exl3_linear(a.qa, inp_, M, kHidden, cqr_, s_, xws_);
    exl3_linear(a.kva, inp_, M, kHidden, kvr_, s_, xws_);
  }
  if (a.dsa) CHK("dsa qa kva");
  else CHK("swa qa kva");
  if (a.dsa) {
    const int d = dsa_of_[L];
    const AttnCache c{dkv_[d], drows_, 0, 2, c_.rank};
    attn_prep(cqr_, kQLora, a.qan, cq_, kQLora, kvr_, 640, a.kvan, d_arow_, M, kDsaTheta, c, krow_, s_);
    CHK("dsa prep");
    if (side) {
      side_fork(s2_);
      exl3_linear(a.qb, cq_, M, kQLora, q_, s2_, xws2_);
      attn_q_absorb(q_, a.uk, d_arow_, M, kDsaTheta, q576_, s2_);
      side_cut(s2_);  // (joined right before attn_core's programmatic launch)
      side_mark(s2_, 0);
      exl3_linear(a.gate, inp_, M, kHidden, g_, s2_, xws2_);
      side_cut(s2_);  // (joined right before attn_out's programmatic launch)
      side_mark(s2_, 1);
    }
    dbg_keep("inp", inp_, kHidden * 2);
    dbg_keep("cqr", cqr_, kQLora * 2);
    dbg_keep("cq", cq_, kQLora * 2);
    dbg_keep("kvr", kvr_, 640 * 2);
    dbg_keep("krow", krow_, kKvRow * 2);
    indexpool(a, d, M, B, max_pos);
    if (!taps_.empty()) tap(tap_sel_ + size_t(d) * taps_.size() * kIdxTop, d_idx_, kIdxTop * 4, kIdxTop * 4);
    const int k = dfly_k(L);
    if (k >= 0 && n_st_)
      gather_rows(d_idx_, kIdxTop * 4, d_st_, n_st_, sel_st_ + size_t(k) * c_.logit_rows * kIdxTop, kIdxTop * 4,
                  kIdxTop * 4, s_);
    attn_dsa(a, d, M, inp_, d_idx_, kIdxTop, d_arow_, aout_, side);
  } else {
    const AttnCache c{skv_[swa_of_[L]], ring_, ring_, 1, 0};
    attn_prep(cqr_, kQLora, a.qan, cq_, kQLora, kvr_, 640, a.kvan, d_arow_, M, kSwaTheta, c, krow_, s_);
    if (side_dec_) {  // P381: the ring store on s6_ beside q_b … the core, joined after the o all-reduce (before the
      side_fork(s6_);  // next prep rewrites krow_). The core reads the step rows from krow_ and only older rows from the
      attn_ring_store(krow_, d_arow_, M, c, s6_);  // ring: 511 + M ≤ ring_ (M ≤ logit_rows), no slot written and read
      side_cut(s6_);  // (joined right before the next iHC pre's programmatic launch, P361)
      side_mark(s6_, 10);
    }
    exl3_linear(a.qb, cq_, M, kQLora, q_, s_, xws_);
    attn_q_absorb(q_, a.uk, d_arow_, M, kSwaTheta, q576_, s_);
    CHK("swa prep qb absorb");
    attn_core(q576_, 32, 0, 32, a.sink, nullptr, 0, krow_, d_arow_, M, c, o_, nullptr, nullptr, aws_, s_, exact_p());
    if (!side_dec_) attn_ring_store(krow_, d_arow_, M, c, s_);
    CHK("swa core");
    if (side) side_wait(1);
    else exl3_linear(a.gate, inp_, M, kHidden, g_, s_, xws_);
    attn_out(o_, a.uv, g_, 32 * kVDim, M, y_, 32 * kVDim, s_);
    exl3_linear(a.o, y_, M, 32 * kVDim, zb_, s_, xws_);
    CHK("swa gate out o");
    l2pf(kPfAttn);
    comm_->all_reduce_bf16(zb_, size_t(M) * kHidden, s_);
    if (side_dec_) side_wait(10);
    CHK("swa o ar");
    if (!g_defer_a) rmsnorm(zb_, nullptr, a.ppn, M, kHidden, kEps, aout_, nullptr, s_);
    CHK("swa out");
  }
}

void Engine::ffn(Layer& l, int M) {
  FfnW& f = l.f;
  if (f.dense) {
    exl3_linear(f.gate, inp_, M, kHidden, g1_, s_, xws_);
    exl3_linear(f.up, inp_, M, kHidden, u1_, s_, xws_);
    silu_mul(g1_, u1_, size_t(M) * f.gate.out, a1_, s_);
    exl3_linear(f.down, a1_, M, f.down.in, zb_, s_, xws_);
    CHK("dense mlp");
    dbg_keep("finp", inp_, kHidden * 2);
    dbg_keep("g1", g1_, f.gate.out * 2);
    dbg_keep("u1", u1_, f.gate.out * 2);
    dbg_keep("a1", a1_, f.gate.out * 2);
    dbg_keep("fzpart", zb_, kHidden * 2);
    l2pf(kPfFfn);
    comm_->all_reduce_bf16(zb_, size_t(M) * kHidden, s_);
    CHK("dense ar");
    dbg_keep("fz", zb_, kHidden * 2);
    if (!g_defer_f) rmsnorm(zb_, nullptr, f.norm, M, kHidden, kEps, fout_, nullptr, s_);
    dbg_keep("fout", fout_, kHidden * 2);
    CHK("dense ffn");
    return;
  }
  // shared expert (this rank's 768) + yl · latent_up: z = bf16(bf16(shared partial) + yl @ up), one rounding (addmm).
  // P204 shared_side: the shared expert (input only) on s2_ under the router, the latent down and the experts.
  // P400 + P401: gate + up as one launch, silu in its finish; P401: down's bf16 rounding in its finish (same bits)
  auto shared = [&](cudaStream_t t, void* ws) {
    if (!exl3_linear2_silu(f.gate, f.up, inp_, M, kHidden, a1_, t, ws)) {
      exl3_linear(f.gate, inp_, M, kHidden, g1_, t, ws);
      exl3_linear(f.up, inp_, M, kHidden, u1_, t, ws);
      silu_mul(g1_, u1_, size_t(M) * f.gate.out, a1_, t);
    }
    if (!exl3_linear_round(f.down, a1_, M, f.down.in, z32_, t, ws)) {
      exl3_linear(f.down, a1_, M, f.down.in, z32_, t, ws);
      f32_round_bf16(z32_, size_t(M) * kHidden, t);
    }
  };
  if (side_ffn_) {
    side_fork(s2_);
    shared(s2_, xws2_);
    side_cut(s2_);  // (joined right before the latent up's programmatic launch, P182)
    side_mark(s2_, 2);
  }
  if (side_route_) {  // P206 route_side: the router (input only) on s4_ beside the latent down
    side_fork(s4_);
    moe_route(f.moe, moe_, inp_, M, d_mids_, mw_, s4_);
    side_mark(s4_, 8);
    exl3_linear(f.ldown, inp_, M, kHidden, xl_, s_, xws_);
    side_wait(8);
  } else {
    moe_route(f.moe, moe_, inp_, M, d_mids_, mw_, s_);
    exl3_linear(f.ldown, inp_, M, kHidden, xl_, s_, xws_);
  }
  CHK("moe route latent");
  moe_experts(f.moe, moe_, xl_, d_mids_, mw_, M, yl_, s_);
  CHK("moe experts");
  if (side_ffn_) side_wait(2);
  else shared(s_, xws_);
  CHK("moe shared");
  if (!exl3_linear_acc_bf16(f.lup, yl_, M, kLatent, z32_, zb_, s_, xws_)) {  // P401: the bf16 copy in the finish
    exl3_linear_acc(f.lup, yl_, M, kLatent, z32_, s_, xws_);
    f32_to_bf16(z32_, size_t(M) * kHidden, zb_, s_);
  }
  CHK("moe latent up");
  l2pf(kPfFfn);
  comm_->all_reduce_bf16(zb_, size_t(M) * kHidden, s_);
  CHK("moe ar");
  if (!g_defer_f) rmsnorm(zb_, nullptr, f.norm, M, kHidden, kEps, fout_, nullptr, s_);
  CHK("moe combine norm");
}

void Engine::engram_layer(int e, int M) {
  EngramL& E = *eng_[e];
  const int* h = d_hash_ + size_t(e) * M * 16;
  if (eng_early_) {  // P205: this layer's projection made on s3_ at the step start
    bf16* p = ep4_ + size_t(e) * M * kEngramProjN;
    if (!eng_joined_) side_wait(3 + e);  // (P383: else s3_ was joined at the end of the graph's first part)
    comm_->all_reduce_bf16(p, size_t(M) * kEngramProjN, s_);
    engram_update(E.gate, R_, p, h, M, s_);
    CHK("engram");
    return;
  }
  engram_lookup(E.tab, E.head_norm, h, c_.rank, M, ex_, nullptr, s_);
  CHK("engram lookup");
  engram_proj(E.proj, ex_, M, ep_, s_);
  CHK("engram proj");
  comm_->all_reduce_bf16(ep_, size_t(M) * kEngramProjN, s_);
  CHK("engram ar");
  engram_update(E.gate, R_, ep_, h, M, s_);
  CHK("engram update");
}

// The step's device work (inputs on the device): embed … the logits all-gather into lg_. Every launch is sized by
// (M, B, R, n_st_, max_pos) and the step's patch flags only, so a captured graph replays it for any step of that shape.
void Engine::forward(int M, int B, int R, int max_pos, int L0, int L1) {
  const size_t nt = taps_.size();
  part_L1_ = L1;
  if (L0 == 0) {  // (P383: the step graph's first part)
    eng_joined_ = false;
    embed(emb_, emb_signs_, d_ids_, M, R_, nullptr, s_);
    engram_hash(ehash_, d_ids_, M, d_starts_, B, d_look_, d_hash_, s_);
    CHK("embed + hash");
  }
  if (eng_early_ && L0 == 0) {  // P205 engram_early: every Engram layer's lookup + projection (hashes only) on s3_
    side_fork(s3_);
    for (int e = 0; e < int(eng_.size()); e++) {
      EngramL& E = *eng_[e];
      engram_lookup(E.tab, E.head_norm, d_hash_ + size_t(e) * M * 16, c_.rank, M, ex_, nullptr, s3_);
      engram_proj(E.proj, ex_, M, ep4_ + size_t(e) * M * kEngramProjN, s3_);
      side_cut(s3_);  // (joined right before the layer's all-reduce, a programmatic launch with P077)
      side_mark(s3_, 3 + e);
    }
  }
  const bf16* fprev = L0 > 0 ? fout_ : nullptr;
  // P361 (decode / verify) · P440 (M ≥ 65): without taps — each sublayer's output norm done by the next iHC pre (not
  // before an Engram layer's post or the head; P440 does not store the norm's output: nothing reads it)
  const bool dn = !nt && (M <= 64 ? patch::on(patch::ihc_pdl) && patch::on(patch::ihc_norm)
                                  : patch::on(patch::ihc_pfnorm));
  if (L0 > 0) g_defer_f = dn && L_[L0]->engram < 0;  // (P383: as layer L0 − 1's FFN in the previous part left it)
  for (int L = L0; L < L1; L++) {
    chk_layer(L);
    pf_L_ = L;
    Layer& l = *L_[L];
    dbg_on_ = nt && L == dbg_layer;
    if (l.engram >= 0) {
      if (fprev) ihc_post(R_, fprev, post_f_, M, s_);
      if (nt && L > 0) tap(tap_r_ + size_t(L - 1) * nt * kHcDim, R_, kHcDim * 2, kHcDim * 2);
      engram_layer(l.engram, M);
      if (nt) tap(tap_e_ + size_t(l.engram) * nt * kHcDim, R_, kHcDim * 2, kHcDim * 2);
      ihc_pre(l.ha, R_, nullptr, nullptr, M, ihc_ws_, post_a_, inp_, s_);
    } else if (g_defer_f) {
      ihc_pre_norm(l.ha, R_, zb_, L_[L - 1]->f.norm, fout_, post_f_, M, ihc_ws_, post_a_, inp_, s_, false);
    } else {
      ihc_pre(l.ha, R_, fprev, post_f_, M, ihc_ws_, post_a_, inp_, s_);
      if (nt && L > 0) tap(tap_r_ + size_t(L - 1) * nt * kHcDim, R_, kHcDim * 2, kHcDim * 2);
    }
    CHK("ihc pre attn");
    g_defer_a = dn;
    attention(l, L, M, B, max_pos);
    g_defer_a = false;
    if (nt) tap(tap_a_ + size_t(L) * nt * kHidden, aout_, kHidden * 2, kHidden * 2);
    if (dn) ihc_pre_norm(l.hf, R_, zb_, l.a.ppn, aout_, post_a_, M, ihc_ws_, post_f_, inp_, s_, false);
    else ihc_pre(l.hf, R_, aout_, post_a_, M, ihc_ws_, post_f_, inp_, s_);
    CHK("ihc pre ffn");
    g_defer_f = dn && L + 1 < kLayers && L_[L + 1]->engram < 0;
    ffn(l, M);
    if (nt) {
      tap(tap_f_ + size_t(L) * nt * kHidden, fout_, kHidden * 2, kHidden * 2);
      if (!l.f.dense) tap(tap_route_ + size_t(L) * nt * kTopK, d_mids_, kTopK * 4, kTopK * 4);
    }
    if (dbg_on_) dbg_keep("aout", aout_, kHidden * 2);
    dbg_on_ = false;
    fprev = fout_;
  }
  g_defer_f = false;
  if (L1 < kLayers) {  // P383: a part of the step graph ends here — every side stream joined back into s_
    if (eng_early_ && !eng_joined_) side_wait(3 + int(eng_.size()) - 1), eng_joined_ = true;  // (s3_'s last event)
    if (pf_out_) {
      CUDA_CHECK(cudaStreamWaitEvent(s_, ev_pfj_, 0));
      pf_out_ = false;
    }
    pf_L_ = -1, part_L1_ = kLayers;
    return;
  }
  chk_layer(kLayers);
  // head: the logit rows only (hc_head → model.norm → lm_head, fp32)
  if (nt) {
    ihc_post(R_, fout_, post_f_, M, s_);
    tap(tap_r_ + size_t(kLayers - 1) * nt * kHcDim, R_, kHcDim * 2, kHcDim * 2);
    gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, s_);
    ihc_head(head_, Rg_, nullptr, nullptr, R, ihc_ws_, hbuf_, s_);
  } else {
    gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, s_);
    gather_rows(fout_, kHidden * 2, d_lrows_, R, fg_, kHidden * 2, kHidden * 2, s_);
    gather_rows(post_f_, 16, d_lrows_, R, pg_, 16, 16, s_);
    ihc_head(head_, Rg_, fg_, pg_, R, ihc_ws_, hbuf_, s_);
  }
  exl3_linear(lm_, hbuf_, R, kHidden, lgh_, s_, xws_);
  const AgPiece pc{lgh_, lg_, (long long)kVh * 4, (long long)kVocab * 4, 0, (long long)kVh * 4, kVh * 4};
  comm_->all_gather_rows(&pc, 1, R, s_);
  CHK("head + lm_head");
  if (pf_out_) {  // P350: s5_ joined
    CUDA_CHECK(cudaStreamWaitEvent(s_, ev_pfj_, 0));
    pf_out_ = false;
  }
  pf_L_ = -1;
}

// P201 step_graph: the step's forward as a CUDA graph per shape. idx_select's grids are sized by max_pos (any value ≥
// every row's position gives the same lists: each row selects among its own groups), so the graph takes max_pos
// rounded up to a bucket of kGraphBucket positions — one capture per shape and bucket.
namespace {
constexpr int kGraphs = 32, kGraphBucket = 2048;
constexpr int kGraphsBig = 256;  // P531 graph_cache
// P383 graph_split: the step graph in parts cut before these layers (HY4_GRAPH_SPLIT "a,b,…", read each step: tests
// switch it in-process). cudaGraphLaunch of the whole ~2000-node step costs ~1.2 ms of host time before its first
// kernel starts (measured, torch.profiler); in parts only the first (≈100 nodes) is exposed, the later launches run
// on the host under the earlier parts. Part ends join every side stream (s3_'s Engram work at the first one's end).
std::vector<int> graph_cuts() {
  std::vector<int> c;
  if (!patch::on(patch::graph_split)) return c;
  const char* e = std::getenv("HY4_GRAPH_SPLIT");
  std::string t = e && *e ? e : "2,10,24";
  for (size_t i = 0; i <= t.size();) {
    const size_t j = std::min(t.find(',', i), t.size());
    const int L = j > i ? std::atoi(t.substr(i, j - i).c_str()) : 0;
    if (L > (c.empty() ? 0 : c.back()) && L < kLayers) c.push_back(L);
    i = j + 1;
  }
  return c;
}
}  // namespace
void Engine::run_graph(int M, int B, int R, int max_pos) {
  const int mp = int(std::min<long>(long(max_pos) | (kGraphBucket - 1), cap_pos_ - 1));
  // (patches switched in-process: tests; P350 budgets too)
  const long pid = long(std::hash<std::string>{}(patch::active() + (l2pf_ ? l2pf_env_ : std::string())));
  const long fl = side_attn_ | side_ffn_ << 1 | eng_early_ << 2 | side_route_ << 3 | side_kva_ << 4 | kt_keep_ << 5 |
                 long(l2pf_) << 6 | long(side_dec_) << 7;
  const std::vector<int> cuts = graph_cuts();  // P383
  std::vector<long> key{M, B, R, n_st_, fl, mp, pid};
  for (int L : cuts) key.push_back(L);
  auto it = std::find_if(graphs_.begin(), graphs_.end(), [&](const GraphEnt& g) { return g.key == key; });
  if (it == graphs_.end()) {  // first time: eagerly (one-time setups of the kernels happen outside a capture)
    if (int(graphs_.size()) >= (patch::on(patch::graph_cache) ? kGraphsBig : kGraphs)) {
      auto lru = std::min_element(graphs_.begin(), graphs_.end(),
                                  [](const GraphEnt& a, const GraphEnt& b) { return a.used < b.used; });
      if (lru->exec) CUDA_CHECK(cudaGraphExecDestroy(lru->exec));  // (a launch in flight completes first)
      for (cudaGraphExec_t x : lru->more) CUDA_CHECK(cudaGraphExecDestroy(x));
      graphs_.erase(lru);
    }
    graphs_.push_back(GraphEnt{key, nullptr, {}, ++graph_tick_, false});
    forward(M, B, R, max_pos);
    return;
  }
  it->used = ++graph_tick_;
  if (!it->made) {
    const auto t0 = std::chrono::steady_clock::now();
    size_t nodes = 0;
    std::vector<int> b{0};  // P383: the parts' first layers (one part without the patch)
    b.insert(b.end(), cuts.begin(), cuts.end());
    b.push_back(kLayers);
    for (size_t p = 0; p + 1 < b.size(); p++) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t x = nullptr;
      comm_->graph_seq(true);  // P382 (its patch decides): the part's small calls counted from its first one
      CUDA_CHECK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
      forward(M, B, R, mp, b[p], b[p + 1]);
      CUDA_CHECK(cudaStreamEndCapture(s_, &g));
      comm_->graph_seq(false);
      CUDA_CHECK(cudaGraphInstantiate(&x, g, 0));
      size_t n = 0;
      CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
      CUDA_CHECK(cudaGraphDestroy(g));
      nodes += n;
      if (p == 0) it->exec = x;
      else it->more.push_back(x);
    }
    it->made = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    graph_ms_ += ms, graph_n_++;
    if ((graph_n_ & (graph_n_ - 1)) == 0)
      qlog::info("graph", "rank%d · step graph %ld (M %d, B %d, R %d, max_pos ≤ %d): %zu nodes, %.1f ms (%.0f ms in all)",
                 c_.rank, graph_n_, M, B, R, mp, nodes, ms, graph_ms_);
  }
  CUDA_CHECK(cudaGraphLaunch(it->exec, s_));
  for (cudaGraphExec_t x : it->more) CUDA_CHECK(cudaGraphLaunch(x, s_));
}

// ---- P260 pf_lanes ----------------------------------------------------------------------------------------------------
// A one-sequence prefill step (M ≥ kPfLaneMin rows) in lanes lane_[k] … lane_[k + 1] − 1, each a sub-step of the chunk
// as a later prefill chunk would run it (d_arow_ holds lane-relative AttnRows, d_lseq_ the lanes' IdxSeqs): it writes
// its keys / IndexPool pages / tail and ring rows before the next lane attends. Every collective is asynchronous (P075
// tickets on the comm stream, in issue order) and joined only where its rows are read. Per layer:
//   A (lane by lane): join the previous FFN's all-reduce, its norm; Engram layers: iHC post, lookup, projection →
//     all-reduce (all lanes first, then each lane joins it: update); iHC pre; q_a, kv_a, prep; SWA: the whole attention
//     → o_proj all-reduce; DSA: the indexer → the candidates' all-gather
//   DSA B (lane by lane): join the candidates, merge, q_b, absorb, core → the partials' all-gather
//   DSA C (lane by lane): join the partials, merge2, gate, W_UV, o_proj → all-reduce
//   D (lane by lane): join the attention all-reduce, post_proj_norm, iHC pre of the FFN
//   E: the FFN front on all rows (dense gate / up; MoE router, latent down, experts, shared expert — the experts read
//     their weights once a chunk), then lane by lane the dense down / latent up → all-reduce (joined in the next A).
// The same kernels on the same operands as forward() (row-wise, batch-invariant): the same bits.
namespace {
constexpr int kPfLaneMin = 1024, kPfLaneRows = 1024;
}
int Engine::ag_async(const void* send, void* recv, size_t bytes) {  // (Comm::ag_flat's rows of ≤ 1 MiB)
  size_t w = bytes;
  int m = 1;
  while (w > (size_t(1) << 20) && w % 32 == 0) w /= 2, m *= 2;
  const AgPiece q{send, recv, (long long)w, (long long)w, 0, (long long)bytes, int(w)};
  return comm_->all_gather_rows_async(&q, 1, m, s_);
}

void Engine::forward_lanes(int M, int R, int max_pos) {
  const int nl = int(lane_.size()) - 1, r = c_.rank;
  int tf[kPfMaxLanes], te[kPfMaxLanes], tc[kPfMaxLanes], tp[kPfMaxLanes], ta[kPfMaxLanes];
  int tq[kPfMaxLanes], tg[kPfMaxLanes];
  std::fill(tf, tf + kPfMaxLanes, -1);
  // P261 pf_sp: the replicated per-row projections (q_a, kv_a; router, latent down) for this rank's half of each lane
  // (rows o + r·h … o + r·h + h − 1, h = n / 2), the halves all-gathered in place (the owner's bytes)
  bool sp = patch::on(patch::pf_sp);
  for (int k = 0; k < nl; k++) sp = sp && (lane_[k + 1] - lane_[k]) % 2 == 0;
  // P440 ihc_pfnorm: the sublayer output norms (post_proj_norm in D, the previous FFN's in A) done by the next iHC pre
  // (ihc_pre_norm, the norm's output not stored); not before an Engram layer's post or the head
  const bool pfn = patch::on(patch::ihc_pfnorm);
  auto half = [&](int k) { return (lane_[k + 1] - lane_[k]) / 2; };
  auto own = [&](int k) { return size_t(lane_[k]) + size_t(r) * half(k); };  // this rank's first row of lane k
  auto sp_gather = [&](int k, std::initializer_list<std::pair<void*, int>> parts) {  // (buffer, bytes a row)
    AgPiece pc[kAgMaxPieces];
    int np = 0;
    const int h = half(k);
    for (const auto& [buf, w] : parts) {
      uint8_t* b = static_cast<uint8_t*>(buf) + size_t(lane_[k]) * w;
      pc[np++] = AgPiece{b + size_t(r) * h * w, b, w, w, 0, (long long)h * w, w};
    }
    return comm_->all_gather_rows_async(pc, np, h, s_);
  };
  embed(emb_, emb_signs_, d_ids_, M, R_, nullptr, s_);
  engram_hash(ehash_, d_ids_, M, d_starts_, 1, d_look_, d_hash_, s_);
  CHK("embed + hash");
  const bf16* fnorm = nullptr;  // the previous layer's FFN norm weight (its output all-reduces: tf)
  auto tail = [&](int k) {      // the previous FFN's output of lane k → fout_
    if (!fnorm) return;
    const size_t o = lane_[k];
    comm_->join(tf[k], s_), tf[k] = -1;
    rmsnorm(zb_ + o * kHidden, nullptr, fnorm, lane_[k + 1] - lane_[k], kHidden, kEps, fout_ + o * kHidden, nullptr, s_);
  };
  for (int L = 0; L < kLayers; L++) {
    chk_layer(L);
    Layer& l = *L_[L];
    AttnW& a = l.a;
    FfnW& f = l.f;
    const bool first = L == 0;
    const int d = a.dsa ? dsa_of_[L] : -1;
    const AttnCache c = a.dsa ? AttnCache{dkv_[d], drows_, 0, 2, c_.rank} : AttnCache{skv_[swa_of_[L]], ring_, ring_, 1, 0};
    const float theta = a.dsa ? kDsaTheta : kSwaTheta;
    const int qn = a.qb.out, gn = a.gate.out, ho = a.dsa ? 16 : 32;
    EngramL* E = l.engram >= 0 ? eng_[l.engram].get() : nullptr;
    const int* hs = E ? d_hash_ + size_t(l.engram) * M * 16 : nullptr;
    if (E) {  // (the lookups + projections and their all-reduces were issued in the previous layer's FFN: engram_at)
      for (int k = 0; k < nl; k++) {
        const size_t o = lane_[k];
        const int n = lane_[k + 1] - lane_[k];
        tail(k);
        if (!first) ihc_post(R_ + o * kHcDim, fout_ + o * kHidden, post_f_ + o * 4, n, s_);
      }
      CHK("pl engram");
    }
    // A (a1: up to q_a / kv_a, a2: the rest; P261: a1 of lane k + 1 before a2 of lane k, under the halves' gather)
    auto a1 = [&](int k) {
      const size_t o = lane_[k];
      const int n = lane_[k + 1] - lane_[k];
      bf16* x = inp_ + o * kHidden;
      if (E) {
        comm_->join(te[k], s_);
        engram_update(E->gate, R_ + o * kHcDim, ep_ + o * kEngramProjN, hs + o * 16, n, s_);
        ihc_pre(l.ha, R_ + o * kHcDim, nullptr, nullptr, n, ihc_ws_, post_a_ + o * 4, x, s_);
      } else if (pfn && fnorm) {  // P440
        comm_->join(tf[k], s_), tf[k] = -1;
        ihc_pre_norm(l.ha, R_ + o * kHcDim, zb_ + o * kHidden, fnorm, fout_ + o * kHidden, post_f_ + o * 4, n, ihc_ws_,
                     post_a_ + o * 4, x, s_, false);
      } else {
        tail(k);
        ihc_pre(l.ha, R_ + o * kHcDim, first ? nullptr : fout_ + o * kHidden, post_f_ + o * 4, n, ihc_ws_,
                post_a_ + o * 4, x, s_);
      }
      if (sp) {
        const size_t q0 = own(k);
        exl3_linear(a.qa, inp_ + q0 * kHidden, half(k), kHidden, cqr_ + q0 * kQLora, s_, xws_);
        exl3_linear(a.kva, inp_ + q0 * kHidden, half(k), kHidden, kvr_ + q0 * 640, s_, xws_);
        tq[k] = sp_gather(k, {{cqr_, kQLora * 2}, {kvr_, 640 * 2}});
      } else {
        exl3_linear(a.qa, x, n, kHidden, cqr_ + o * kQLora, s_, xws_);
        exl3_linear(a.kva, x, n, kHidden, kvr_ + o * 640, s_, xws_);
      }
    };
    auto a2 = [&](int k) {
      const size_t o = lane_[k];
      const int n = lane_[k + 1] - lane_[k];
      const AttnRow* ar = d_arow_ + o;
      bf16* x = inp_ + o * kHidden;
      if (sp) comm_->join(tq[k], s_);
      attn_prep(cqr_ + o * kQLora, kQLora, a.qan, cq_ + o * kQLora, kQLora, kvr_ + o * 640, 640, a.kvan, ar, n, theta, c,
                krow_ + o * kKvRow, s_);
      if (a.dsa) {
        const IdxSeq* sq = d_lseq_ + k;
        idx_proj(x, n, a.idx, idx_y_ + o * kIdxProjN, kt_ + o * kIdxDim, hw_ + o * kIdxHeads, s_);
        idx_pool(kt_ + o * kIdxDim, sq, 1, n, a.idx, ic_[d], s_);
        bf16* qi = qi_ + o * kIdxHeads * kIdxDim;
        exl3_linear(a.iq, cq_ + o * kQLora, n, kQLora, qi, s_, xws_);
        idx_query(qi, hw_ + o * kIdxHeads, sq, 1, n, a.idx, q8_ + o * kIdxHeads * kIdxDim, wq_ + o * kIdxHeads, s_);
        idx_select(q8_ + o * kIdxHeads * kIdxDim, wq_ + o * kIdxHeads, sq, 1, n, max_pos, ic_[d], cand_ + o * kIdxList,
                   iws_, iws_bytes_, s_);
        tc[k] = ag_async(cand_ + o * kIdxList, cand2_ + 2 * o * kIdxList, size_t(n) * kIdxList * sizeof(IdxCand));
      } else {
        bf16 *q = q_ + o * qn, *q576 = q576_ + o * 32 * kKvRow, *ob = o_ + o * 32 * kKvLora, *g = g_ + o * gn;
        bf16 *y = y_ + o * 32 * kVDim, *z = zb_ + o * kHidden;
        exl3_linear(a.qb, cq_ + o * kQLora, n, kQLora, q, s_, xws_);
        attn_q_absorb(q, a.uk, ar, n, kSwaTheta, q576, s_);
        attn_core(q576, 32, 0, 32, a.sink, nullptr, 0, krow_ + o * kKvRow, ar, n, c, ob, nullptr, nullptr, aws_, s_,
                  exact_p());
        attn_ring_store(krow_ + o * kKvRow, ar, n, c, s_);
        exl3_linear(a.gate, x, n, kHidden, g, s_, xws_);
        attn_out(ob, a.uv, g, 32 * kVDim, n, y, 32 * kVDim, s_);
        exl3_linear(a.o, y, n, 32 * kVDim, z, s_, xws_);
        ta[k] = comm_->all_reduce_bf16_async(z, size_t(n) * kHidden, s_);
      }
    };
    if (sp)  // every lane's front first: the halves' gathers (queued behind the previous FFN's) run under it
      for (int k = 0; k < nl; k++) a1(k);
    for (int k = 0; k < nl; k++) {
      if (!sp) a1(k);
      a2(k);
    }
    CHK("pl attn A");
    if (a.dsa) {
      for (int k = 0; k < nl; k++) {  // B
        const size_t o = lane_[k];
        const int n = lane_[k + 1] - lane_[k];
        const AttnRow* ar = d_arow_ + o;
        bf16 *q = q_ + o * qn, *q576 = q576_ + o * 32 * kKvRow;
        float* pb = part_ + 2 * o * kSlab;
        comm_->join(tc[k], s_);
        idx_merge(cand2_ + 2 * o * kIdxList, 2, d_lseq_ + k, 1, n, d_idx_ + o * kIdxTop, s_);
        exl3_linear(a.qb, cq_ + o * kQLora, n, kQLora, q, s_, xws_);
        attn_q_absorb(q, a.uk, ar, n, kDsaTheta, q576, s_);
        attn_core(q576, 32, 0, 32, a.sink, d_idx_ + o * kIdxTop, kIdxTop, nullptr, ar, n, c, nullptr, nullptr, pb, aws_,
                  s_, exact_p());
        tp[k] = ag_async(pb + size_t(1 - r) * n * kSlab, recv_ + 2 * o * kSlab, size_t(n) * kSlab * 4);
      }
      const int kd = dfly_k(L);
      if (kd >= 0 && n_st_)
        gather_rows(d_idx_, kIdxTop * 4, d_st_, n_st_, sel_st_ + size_t(kd) * c_.logit_rows * kIdxTop, kIdxTop * 4,
                    kIdxTop * 4, s_);
      CHK("pl dsa B");
      for (int k = 0; k < nl; k++) {  // C
        const size_t o = lane_[k];
        const int n = lane_[k + 1] - lane_[k];
        const float* pb = part_ + 2 * o * kSlab;
        const float* rb = recv_ + 2 * o * kSlab;
        bf16 *ob = o_ + o * ho * kKvLora, *g = g_ + o * gn, *y = y_ + o * ho * kVDim, *z = zb_ + o * kHidden;
        comm_->join(tp[k], s_);
        attn_merge2(pb + size_t(r) * n * kSlab, rb + size_t(1 - r) * n * kSlab, a.sink + 16 * r, n, ob, nullptr, s_);
        exl3_linear(a.gate, inp_ + o * kHidden, n, kHidden, g, s_, xws_);
        attn_out(ob, a.uv, g, 16 * kVDim, n, y, 16 * kVDim, s_);
        exl3_linear(a.o, y, n, 16 * kVDim, z, s_, xws_);
        ta[k] = comm_->all_reduce_bf16_async(z, size_t(n) * kHidden, s_);
      }
      CHK("pl dsa C");
    }
    for (int k = 0; k < nl; k++) {  // D
      const size_t o = lane_[k];
      const int n = lane_[k + 1] - lane_[k];
      comm_->join(ta[k], s_);
      if (pfn) {  // P440
        ihc_pre_norm(l.hf, R_ + o * kHcDim, zb_ + o * kHidden, a.ppn, aout_ + o * kHidden, post_a_ + o * 4, n, ihc_ws_,
                     post_f_ + o * 4, inp_ + o * kHidden, s_, false);
      } else {
        rmsnorm(zb_ + o * kHidden, nullptr, a.ppn, n, kHidden, kEps, aout_ + o * kHidden, nullptr, s_);
        ihc_pre(l.hf, R_ + o * kHcDim, aout_ + o * kHidden, post_a_ + o * 4, n, ihc_ws_, post_f_ + o * 4,
                inp_ + o * kHidden, s_);
      }
      if (sp && !f.dense) {  // P261: router + latent down of this rank's half, gathered under the next lanes
        const size_t q0 = own(k);
        moe_route(f.moe, moe_, inp_ + q0 * kHidden, half(k), d_mids_ + q0 * kTopK, mw_ + q0 * kTopK, s_);
        exl3_linear(f.ldown, inp_ + q0 * kHidden, half(k), kHidden, xl_ + q0 * kLatent, s_, xws_);
        tg[k] = sp_gather(k, {{d_mids_, kTopK * 4}, {mw_, kTopK * 4}, {xl_, kLatent * 2}});
      }
    }
    CHK("pl attn D");
    // E (next layer Engram: its lookups + projections — hashes only — and their all-reduces under this FFN)
    if (L + 1 < kLayers && L_[L + 1]->engram >= 0) {
      EngramL& X = *eng_[L_[L + 1]->engram];
      const int* hx = d_hash_ + size_t(L_[L + 1]->engram) * M * 16;
      for (int k = 0; k < nl; k++) {
        const size_t o = lane_[k];
        const int n = lane_[k + 1] - lane_[k];
        engram_lookup(X.tab, X.head_norm, hx + o * 16, r, n, ex_ + o * kEngramRankK, nullptr, s_);
        engram_proj(X.proj, ex_ + o * kEngramRankK, n, ep_ + o * kEngramProjN, s_);
        te[k] = comm_->all_reduce_bf16_async(ep_ + o * kEngramProjN, size_t(n) * kEngramProjN, s_);
      }
    }
    if (f.dense) {
      exl3_linear(f.gate, inp_, M, kHidden, g1_, s_, xws_);
      exl3_linear(f.up, inp_, M, kHidden, u1_, s_, xws_);
      silu_mul(g1_, u1_, size_t(M) * f.gate.out, a1_, s_);
    } else if (sp) {  // P261: the shared expert first (under the last halves' gather), then the experts
      exl3_linear(f.gate, inp_, M, kHidden, g1_, s_, xws_);
      exl3_linear(f.up, inp_, M, kHidden, u1_, s_, xws_);
      silu_mul(g1_, u1_, size_t(M) * f.gate.out, a1_, s_);
      exl3_linear(f.down, a1_, M, f.down.in, z32_, s_, xws_);
      f32_round_bf16(z32_, size_t(M) * kHidden, s_);
      for (int k = 0; k < nl; k++) comm_->join(tg[k], s_);
      moe_experts(f.moe, moe_, xl_, d_mids_, mw_, M, yl_, s_);
    } else {  // (ffn()'s order: router, latent down, experts, shared expert)
      moe_route(f.moe, moe_, inp_, M, d_mids_, mw_, s_);
      exl3_linear(f.ldown, inp_, M, kHidden, xl_, s_, xws_);
      moe_experts(f.moe, moe_, xl_, d_mids_, mw_, M, yl_, s_);
      exl3_linear(f.gate, inp_, M, kHidden, g1_, s_, xws_);
      exl3_linear(f.up, inp_, M, kHidden, u1_, s_, xws_);
      silu_mul(g1_, u1_, size_t(M) * f.gate.out, a1_, s_);
      exl3_linear(f.down, a1_, M, f.down.in, z32_, s_, xws_);
      f32_round_bf16(z32_, size_t(M) * kHidden, s_);
    }
    CHK("pl ffn front");
    for (int k = 0; k < nl; k++) {
      const size_t o = lane_[k];
      const int n = lane_[k + 1] - lane_[k];
      bf16* z = zb_ + o * kHidden;
      if (f.dense) {
        exl3_linear(f.down, a1_ + o * f.down.in, n, f.down.in, z, s_, xws_);
      } else {
        exl3_linear_acc(f.lup, yl_ + o * kLatent, n, kLatent, z32_ + o * kHidden, s_, xws_);
        f32_to_bf16(z32_ + o * kHidden, size_t(n) * kHidden, z, s_);
      }
      tf[k] = comm_->all_reduce_bf16_async(z, size_t(n) * kHidden, s_);
    }
    CHK("pl ffn out");
    fnorm = f.norm;
  }
  chk_layer(kLayers);
  for (int k = 0; k < nl; k++) tail(k);
  gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, s_);
  gather_rows(fout_, kHidden * 2, d_lrows_, R, fg_, kHidden * 2, kHidden * 2, s_);
  gather_rows(post_f_, 16, d_lrows_, R, pg_, 16, 16, s_);
  ihc_head(head_, Rg_, fg_, pg_, R, ihc_ws_, hbuf_, s_);
  exl3_linear(lm_, hbuf_, R, kHidden, lgh_, s_, xws_);
  const AgPiece pc{lgh_, lg_, (long long)kVh * 4, (long long)kVocab * 4, 0, (long long)kVh * 4, kVh * 4};
  comm_->all_gather_rows(&pc, 1, R, s_);
  CHK("head + lm_head");
}

// ---- the step ---------------------------------------------------------------------------------------------------------
const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  const int M = int(ids.size()), B = int(slot.size());
  if (!eng_ready_) qlog::fail("engine", "step before engram_init");
  if (B < 1 || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M || int(pos.size()) != M || M > c_.max_rows)
    qlog::fail("engine", "step: %d rows, %d sequences (max_rows %d)", M, B, c_.max_rows);
  std::vector<AttnRow> ar(M);
  std::vector<IdxSeq> is(B);
  std::vector<int> look(size_t(B) * 2);
  std::vector<long> end(B);
  int max_pos = 0;
  for (int b = 0; b < B; b++) {
    const int s = slot[b], r0 = ss[b], r1 = ss[b + 1];
    if (r1 <= r0 || s < 0 || s >= c_.slots) qlog::fail("engine", "step: sequence %d (slot %d) has no rows", b, s);
    for (int j = 0; j < b; j++)
      if (slot[j] == s) qlog::fail("engine", "step: slot %d twice", s);
    if (pos[r0] != hist_[s]) qlog::fail("engine", "slot %d: rows from %d, history %d", s, pos[r0], hist_[s]);
    for (int i = r0; i < r1; i++) {
      if (pos[i] != pos[r0] + (i - r0)) qlog::fail("engine", "slot %d: positions not consecutive", s);
      ar[i] = AttnRow{pos[i], s, r0, pos[r0], pos[r1 - 1]};
    }
    is[b] = IdxSeq{s, pos[r0], r0, r1 - r0};
    end[b] = pos[r1 - 1] + 1;
    max_pos = std::max(max_pos, pos[r1 - 1]);
    const auto& tk = toks_[s];
    const int p0 = pos[r0];
    look[2 * b] = p0 >= 1 && p0 - 1 < int(tk.size()) ? tk[p0 - 1] : -1;
    look[2 * b + 1] = p0 >= 2 && p0 - 2 < int(tk.size()) ? tk[p0 - 2] : -1;
  }
  kv_ensure(slot, end);  // (KvFull: nothing changed)
  // logit rows; the stashed rows (DFly sources: verify — every row; else each sequence's last row)
  std::vector<int> lr;
  if (!rows.empty()) lr = rows;
  else if (all_logits) for (int i = 0; i < M; i++) lr.push_back(i);
  else for (int b = 0; b < B; b++) lr.push_back(ss[b + 1] - 1);
  const int R = int(lr.size());
  if (R > c_.logit_rows) qlog::fail("engine", "step: %d logit rows > logit_rows %d", R, c_.logit_rows);
  std::vector<int> st;
  if (verify_) for (int i = 0; i < M; i++) st.push_back(i);
  else for (int b = 0; b < B; b++) st.push_back(ss[b + 1] - 1);
  if (int(st.size()) > c_.logit_rows) st.clear();  // (a verify never has more rows than logit_rows)
  n_st_ = int(st.size());
  const size_t nt = taps_.size();
  // speed patches for decode / verify steps (M ≤ 64: the EXL3 linears need no workspace, so streams can share it)
  // (P530 conc_rows: decode / verify steps — by step kind, never a prefill chunk — up to min(logit_rows, 128) rows;
  // the side streams' workspaces are sized for that many. Steps of ≤ 64 rows as before, whatever their kind)
  const bool dec_kind = verify_ || M == B;  // a verify (spec_round / spec_copy) or one row a sequence
  const bool small = (M <= std::min(c_.logit_rows, 4 * kExl3Fused) ||
                      (patch::on(patch::conc_rows) && dec_kind && M <= std::min(c_.logit_rows, kDecRowsMax))) &&
                     !g_sync;
  side_attn_ = small && patch::on(patch::attn_side);
  side_ffn_ = small && patch::on(patch::shared_side);
  eng_early_ = small && patch::on(patch::engram_early);
  side_route_ = small && patch::on(patch::route_side);
  side_kva_ = small && patch::on(patch::kva_side);
  side_dec_ = small && patch::on(patch::dec_side);
  l2pf_ = small && patch::on(patch::l2pf);
  if (l2pf_) {  // HY4_L2PF "ffn,attn,cand,part MiB[,delay µs[,GB/s]]" (read each step: tests switch it in-process)
    const char* e = std::getenv("HY4_L2PF");
    if (e && l2pf_env_ != e) {
      l2pf_env_ = e;
      std::string t(e);
      size_t i = 0;
      for (int k = 0; k < 6 && i <= t.size(); k++) {
        const size_t j = std::min(t.find(',', i), t.size());
        if (j > i) l2pf_cfg_[k] = std::atof(t.substr(i, j - i).c_str());
        i = j + 1;
      }
    }
  }
  const bool graph = small && !nt && patch::on(patch::step_graph);
  // P260 pf_lanes: one prefill sequence of ≥ kPfLaneMin rows in lanes (multiples of 256 rows): lane-relative AttnRows
  // (each lane a sub-step: r0 0, p0 / pend its first / last position) and one IdxSeq a lane
  lane_.clear();
  std::vector<IdxSeq> lsq;
  if (B == 1 && M >= kPfLaneMin && !nt && !kt_keep_ && !verify_ && patch::on(patch::pf_lanes)) {
    const char* e = std::getenv("HY4_PF_LANES");
    const int want = std::clamp(e && *e ? std::atoi(e) : std::clamp(M / kPfLaneRows, 2, 4), 1, kPfMaxLanes);
    const int w = (M / want + 255) / 256 * 256;
    for (int o = 0; o < M; o += w) lane_.push_back(o);
    lane_.push_back(M);
    if (lane_.size() < 3) lane_.clear();
    for (size_t k = 0; k + 1 < lane_.size(); k++) {
      const int a0 = lane_[k], a1 = lane_[k + 1];
      for (int i = a0; i < a1; i++) ar[i] = AttnRow{pos[i], slot[0], 0, pos[a0], pos[a1 - 1]};
      lsq.push_back(IdxSeq{slot[0], pos[a0], 0, a1 - a0});
    }
  }
  struct Up {
    void* d;
    const void* h;
    size_t n;
  };
  const Up up[] = {{d_ids_, ids.data(), size_t(M) * 4},          {d_arow_, ar.data(), size_t(M) * sizeof(AttnRow)},
                   {d_iseq_, is.data(), size_t(B) * sizeof(IdxSeq)}, {d_starts_, ss.data(), size_t(B + 1) * 4},
                   {d_look_, look.data(), size_t(B) * 8},            {d_lrows_, lr.data(), size_t(R) * 4},
                   {d_st_, st.data(), size_t(n_st_) * 4}};
  if (graph) {  // P201: one copy from pinned memory
    const int k = in_k_;
    in_k_ ^= 1;
    CUDA_CHECK(cudaEventSynchronize(in_ev_[k]));  // (that buffer's previous copy: two steps ago)
    for (const Up& u : up)
      if (u.n) std::memcpy(in_h_[k] + (static_cast<uint8_t*>(u.d) - in_d_), u.h, u.n);
    const size_t n = size_t(reinterpret_cast<uint8_t*>(d_arow_) - in_d_) + size_t(M) * sizeof(AttnRow);
    CUDA_CHECK(cudaMemcpyAsync(in_d_, in_h_[k], n, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaEventRecord(in_ev_[k], s_));
  } else {
    for (const Up& u : up)
      if (u.n) CUDA_CHECK(cudaMemcpyAsync(u.d, u.h, u.n, cudaMemcpyHostToDevice, s_));
  }
  // Step kind → the kernels' numerics class (11-28 rule: by kind, never by M): a decode / verify step keeps the decode
  // bits at any M (attn_core without P520, EXL3 without P320 / P510); a prefill chunk takes the prefill-rule
  // kernels from 65 rows as before. Host state read at launch (a captured graph keeps it: only decode-kind steps are
  // captured, and their key holds M).
  attn_dec_step(dec_kind);
  exl3_dec_step(dec_kind);
  chk_begin(s_);
  chk_layer(-1);
  if (!lsq.empty())
    CUDA_CHECK(cudaMemcpyAsync(d_lseq_, lsq.data(), lsq.size() * sizeof(IdxSeq), cudaMemcpyHostToDevice, s_));
  if (graph) run_graph(M, B, R, max_pos);
  else if (!lane_.empty()) forward_lanes(M, R, max_pos);
  else forward(M, B, R, max_pos);
  if (nt) {  // hidden of the tapped rows that got logits
    std::vector<int> hi;
    for (int t : taps_) {
      int k = int(std::find(lr.begin(), lr.end(), t) - lr.begin());
      hi.push_back(k < R ? k : -1);
    }
    for (size_t j = 0; j < nt; j++)
      if (hi[j] >= 0)
        CUDA_CHECK(cudaMemcpyAsync(tap_h_ + j * kHidden, hbuf_ + size_t(hi[j]) * kHidden, kHidden * 2,
                                   cudaMemcpyDeviceToDevice, s_));
  }
  // histories, token histories, and (plain steps) each sequence's last row as its slot's draft source
  for (int b = 0; b < B; b++) {
    const int s = slot[b], r0 = ss[b], r1 = ss[b + 1];
    hist_[s] = pos[r1 - 1] + 1;
    auto& tk = toks_[s];
    tk.resize(pos[r0], kPad);
    tk.insert(tk.end(), ids.begin() + r0, ids.begin() + r1);
    src_pos_[s] = -1;
    if (!verify_ && n_st_) {
      const int k = int(std::find(lr.begin(), lr.end(), r1 - 1) - lr.begin());
      if (k < R) keep_source(s, k, b, pos[r1 - 1]);
    }
  }
  last_rows_ = R, last_M_ = M;
  last_lrows_ = lr;
  if (g_sync) CHK("step end");
  return lg_;
}

void Engine::keep_source(int slot, int li, int si, long pos) {
  CUDA_CHECK(cudaMemcpyAsync(src_h_ + size_t(slot) * kHidden, hbuf_ + size_t(li) * kHidden, kHidden * 2,
                             cudaMemcpyDeviceToDevice, s_));
  for (int k = 0; k < kDflyLayers; k++)
    CUDA_CHECK(cudaMemcpyAsync(src_sel_ + (size_t(slot) * kDflyLayers + k) * kIdxTop,
                               sel_st_ + (size_t(k) * c_.logit_rows + si) * kIdxTop, kIdxTop * 4,
                               cudaMemcpyDeviceToDevice, s_));
  src_pos_[slot] = pos;
}

}  // namespace hy4
