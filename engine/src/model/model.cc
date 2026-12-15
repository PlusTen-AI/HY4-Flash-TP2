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
// zeroed device array. The memset runs on the legacy stream, which does not order with the engine's non-blocking
// streams: wait for it, so work issued later on s_ (mem_free_gib's first copy into mem_d_, …) never races the zeroing.
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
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
constexpr int kDecRowsMax = 128;  // P530 conc_rows: decode / verify steps take the decode path up to this many rows

// HY4_SYNC (debugging, also the binding's sync_mode): core/stage.h's mode from the environment at load — 1 = synchronize
// after every stage of a step and name the first stage whose kernel failed; 2 = that, and add each stage's wall time
// (since the previous stage) to a per-line table (prof_take; model.cc lines, dfly.cc lines + 2048: core/stage.h's
// model region below kStageProg; core/program's ops and collectives above it)
[[maybe_unused]] const bool g_sync_env = [] {
  if (const char* e = std::getenv("HY4_SYNC")) set_sync_mode(std::atoi(e));
  return true;
}();
}  // namespace

// HY4_EXACT_P=1 (gate diagnostics only, not a serving option): attention P as bf16 hi + lo instead of bf16 (attn.h
// exact_p) — separates FlashMLA's P rounding point from everything else when comparing with the fp32 reference
bool exact_p() {
  static const bool on = [] { const char* e = std::getenv("HY4_EXACT_P"); return e && *e == '1'; }();
  return on;
}

#define CHK(what) chk_stage(s_, what, __LINE__)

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

// kv_b_proj (fp16, [H·448, 512] for H heads, per head [W_UK 192 | W_UV 256]) → the absorbed operands of all H heads.
// The lo halves are written to a temporary first and copied into the arena only when one is not zero: this
// checkpoint's are all zero (every fp16 value a bf16 — P2023's premise), and the arena never gives a block back, so
// allocating them there first held 14.7 MB a layer (47 layers with DFly's: ~690 MB a rank) for nothing.
static void prep_wkvb(Engine* e, const std::vector<uint8_t>& kvb, int H, AttnWkvb& uk, void* (*alloc)(Engine*, size_t),
                      cudaStream_t s) {
  half* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, kvb.size()));
  CUDA_CHECK(cudaMemcpy(d, kvb.data(), kvb.size(), cudaMemcpyHostToDevice));
  const size_t nk = size_t(H) * kKvLora * kNope, nv = size_t(H) * kVDim * kKvLora;
  bf16* ukh = static_cast<bf16*>(alloc(e, nk * 2));
  bf16* uvh = static_cast<bf16*>(alloc(e, nv * 2));
  bf16* tl = nullptr;  // the lo halves: [nk] W_UK, then [nv] W_UV
  CUDA_CHECK(cudaMalloc(&tl, (nk + nv) * 2));
  const bool lo = attn_wkvb_prep(d, H, ukh, tl, uvh, tl + nk, s);  // (synchronizes s: its flag read back)
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(d);
  bf16 *ukl = nullptr, *uvl = nullptr;
  if (lo) {
    ukl = static_cast<bf16*>(alloc(e, nk * 2));
    uvl = static_cast<bf16*>(alloc(e, nv * 2));
    CUDA_CHECK(cudaMemcpy(ukl, tl, nk * 2, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(uvl, tl + nk, nv * 2, cudaMemcpyDeviceToDevice));
  }
  cudaFree(tl);
  uk.uk_hi = ukh, uk.uk_lo = ukl, uk.uv_hi = uvh, uk.uv_lo = uvl, uk.heads = H;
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
  if (patch::on(patch::attn_kvb12) && !all.uk_lo)  // P2023: a 12-bit copy of W_UK (absorb)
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
  // gate / up slices → tgu [e][96 kt][48 nt][2][kTW words]; P2712: then every tile pair (tgu: gate | up, td: 2j | 2j + 1)
  // word-interleaved for the kernels' 8-byte loads (moe_pair_interleave)
  const bool il = patch::on(patch::moe_pair_ld);
  // P2713: then the pairs as quads (moe_quad_pack) — K 3.5 / K 3 experts only (K 4's 256 B pairs read at the full rate)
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
  if (l.a.qa.trellis && f.gate.trellis) {  // P1305 / P1311 pairs (q_a + kv_a, shared gate + up): both partials in one ws
    const int pr = std::min(c_.logit_rows, kDecRowsMax);  // (P1311: up to 128 rows)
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
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < c_.slots)
    qlog::fail("engine", "config: slots %d ctx %d max_rows %d logit_rows %d", c_.slots, c_.ctx, c_.max_rows,
               c_.logit_rows);
  qlog::info("engine", "rank%d · patches: %s", c_.rank, patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank);
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port);
  pc_ = std::make_unique<CommP>(*comm_);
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
  // the side streams' own EXL3 workspaces (P1301's decode partials; side work only on the decode path)
  for (int k = 1; k <= kSides; k++) CUDA_CHECK(cudaMalloc(&sws_[k], std::max<size_t>(xws_side_, 256)));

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
  // the step's host inputs in one block (core/step.h StepInputs; P201: one copy up to the end of the rows used)
  si_.init({size_t(S) * sizeof(IdxSeq), size_t(S + 1) * 4, size_t(S) * 8, size_t(LR) * 4, size_t(LR) * 4,
            size_t(kPfMaxLanes) * sizeof(IdxSeq), size_t(MR) * 4, size_t(MR) * sizeof(AttnRow)});
  d_iseq_ = reinterpret_cast<IdxSeq*>(si_.at(0)), d_starts_ = reinterpret_cast<int*>(si_.at(1));
  d_look_ = reinterpret_cast<int*>(si_.at(2)), d_lrows_ = reinterpret_cast<int*>(si_.at(3));
  d_st_ = reinterpret_cast<int*>(si_.at(4)), d_lseq_ = reinterpret_cast<IdxSeq*>(si_.at(5));
  d_ids_ = reinterpret_cast<int*>(si_.at(6));
  d_arow_ = reinterpret_cast<AttnRow*>(si_.at(7));  // (last: a copy ends at its row M)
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
  build_program();
  prog_.init(pc_.get(), s_, {16, 16, 8, 12, 3, 230});  // P350 windows (MiB): FFN, attention o, DSA candidates, DSA
  CUDA_CHECK(cudaDeviceSynchronize());                // partials; delay µs; GB/s (HY4_L2PF)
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
  spec_.reset();
  prog_.destroy();
  graphs_.clear();
  si_.destroy();
  if (moe_) moe_scratch_free(moe_);
  for (void* p : arena_) cudaFree(p);
  for (auto* p : dkv_) cudaFree(p);
  for (auto& ic : ic_) cudaFree(ic.pool), cudaFree(ic.tail);
  for (auto* p : skv_) cudaFree(p);
  for (auto& e : ck_) cudaFree(e.buf);
  for (void* p : std::initializer_list<void*>{R_, inp_, aout_, fout_, zb_, cqr_, cq_, kvr_, krow_, q_, q576_, o_, g_,
                                              y_, kt_, hw_, qi_, q8_, ex_, ep_, g1_, u1_, a1_, xl_, yl_, post_a_,
                                              post_f_, ihc_ws_, part_, recv_, idx_y_, wq_, z32_, mw_, cand_, cand2_,
                                              ep4_, sws_[1], sws_[2], sws_[3], sws_[4], d_idx_, d_hash_, d_mids_, xws_, aws_, iws_, Rg_, fg_,
                                              hbuf_, pg_, lgh_, lg_, src_h_, src_sel_, sel_st_, kt_st_, mem_d_,
                                              d_taps_, tap_r_, tap_a_, tap_f_, tap_e_, tap_h_, tap_route_, tap_sel_})
    if (p) cudaFree(p);
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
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
double mem_free_local() {  // MemAvailable (GiB): GB10's driver takes page cache back for CUDA memory
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("kv pool", "cannot read /proc/meminfo");
  char k[64], u[16];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %15s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("kv pool", "no MemAvailable in /proc/meminfo");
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
  for (int k = 0; k < ckpt_cap(); k++)  // P146: the slot's checkpoints go with its caches
    if (ck_[k].slot == slot) ckpt_drop(k);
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
    qlog::fail("kv pool", "room for %.2f GiB of caches (MemAvailable rank0 %.1f, rank1 %.1f GiB, %.1f GiB kept free%s) — not "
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
           "MemAvailable rank0 %.2f, rank1 %.2f GiB (%.1f kept free%s)", c_.rank, want, want * double(kChunk) / 1073741824.0,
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
  for (auto& e : ck_)
    if (e.pos >= 0 && e.slot == slot) n += ckpt_need(e.pos);
  return n;
}
void Engine::ckpt_init(int n) {
  if (!ckpt_on() || n < 1) return;
  if (ck_.empty()) {
    ck_.assign(n, Ckpt{});
    for (auto& e : ck_) e.buf = static_cast<uint8_t*>(mmalloc(ckpt_bytes(0)));
  } else if (ckpt_cap() != n) {
    qlog::fail("ckpt", "%d buffers asked, %d made", n, ckpt_cap());
  }
  for (int k = 0; k < n; k++) ckpt_drop(k);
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
bool Engine::ckpt_save(int slot, int id) {
  auto& e = ck_.at(id);
  const long q = hist_.at(slot);
  if (e.pos >= 0) ckpt_drop(id);  // (another slot's too: its pages discarded, the count taken again below)
  if (ckpt_need(q) > kv_free()) return false;
  ckpt_move(slot, e.buf, true);
  e.pos = q, e.slot = slot;
  return true;
}
long Engine::ckpt_restore(int slot, int id) {
  auto& e = ck_.at(id);
  const long q = e.pos;
  if (e.slot != slot || q < 0 || q > hist_.at(slot))
    qlog::fail("ckpt", "slot %d buffer %d (slot %d) at %ld: history %d", slot, id, e.slot, q, hist_.at(slot));
  ckpt_move(slot, e.buf, false);
  hist_[slot] = int(q);
  toks_[slot].resize(q);
  src_pos_[slot] = -1;
  for (int j = 0; j < ckpt_cap(); j++)  // the slot rewrites its rows from q on
    if (ck_[j].slot == slot && ck_[j].pos > q) ckpt_drop(j);
  kv_cover_[slot] = std::min(cap_pos_, q + kKvSlack);
  kv_discard(slot, kv_cover_[slot]);
  return q;
}
long Engine::ckpt_share(int dst, int id) {
  const auto& e = ck_.at(id);
  const int src = e.slot;
  const long q = e.pos;
  if (src < 0 || dst == src || q < 0 || q > hist_.at(src))
    qlog::fail("ckpt", "share to slot %d of buffer %d (slot %d) at %ld", dst, id, src, q);
  if (kv_need(q) > kv_free() + kv_held(dst) + ckpt_held(dst)) return -1;
  reset(dst);
  kv_ensure({dst}, {q});
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  for (size_t d = 0; d < dkv_.size(); d++) {  // the positional rows below q copied (nothing is mapped twice here)
    uint8_t* kv = reinterpret_cast<uint8_t*>(dkv_[d]);
    CUDA_CHECK(cudaMemcpyAsync(kv + dst * rb, kv + src * rb, size_t(rows_for(q)) * kRowB, cudaMemcpyDeviceToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(ic_[d].pool + dst * pb, ic_[d].pool + src * pb, size_t(pages_for(q)) * kIdxPage,
                               cudaMemcpyDeviceToDevice, s_));
  }
  ckpt_move(dst, e.buf, false);
  hist_[dst] = int(q);
  toks_[dst].assign(toks_[src].begin(), toks_[src].begin() + q);
  return q;
}
void Engine::ckpt_drop(int id) {
  auto& e = ck_.at(id);
  if (e.pos >= 0 && g_discard) {
    void* p = e.buf;
    size_t n = ckpt_bytes(0) / kChunk * kChunk;
    if (n && cudaMemDiscardBatchAsync(&p, &n, 1, 0, s_) != cudaSuccess) cudaGetLastError(), g_discard = false;
  }
  e.pos = -1, e.slot = -1;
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
void Engine::dbg_keep(int layer, const char* name, const void* src, int width, cudaStream_t s) {
  if (taps_.empty() || layer != dbg_layer) return;
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, taps_.size() * size_t(width)));
  gather_rows(src, width, d_taps_, int(taps_.size()), p, width, width, s);
  dbg_.push_back(Dbg{name, p, width});
}
void Engine::tap(void* dst, const void* src, long ld, int width, cudaStream_t s) {
  gather_rows(src, ld, d_taps_, int(taps_.size()), dst, width, width, s);
}

// ---- the step ---------------------------------------------------------------------------------------------------------
namespace {
constexpr int kGraphs = 32, kGraphsBig = 256;  // P201 step graphs kept (P531 graph_cache: kGraphsBig)
constexpr int kGraphBucket = 2048;
constexpr int kPfLaneMin = 1024, kPfLaneRows = 1024;
}  // namespace

bf16* Engine::ep_of(int e) const {  // (decode-path steps: each layer its own rows, so the lookups may run early)
  return M_ <= c_.logit_rows ? ep4_ + size_t(e) * M_ * kEngramProjN : ep_;
}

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
  // the scheduling (core/step.h decode_path; P530 conc_rows: decode / verify steps — by step kind, never a prefill
  // chunk — up to min(logit_rows, 128) rows, the side streams' workspaces sized for that many; ≤ 64 rows whatever the
  // kind): the decode path's side streams, prefetches and step graph; else one prefill sequence in lanes; else eager
  const bool dec_kind = verify_ || M == B;  // a verify (spec_round / spec_copy) or one row a sequence
  PMode pm;
  bool graph = false;
  lanes_.clear();
  if (!nt && decode_path(M, dec_kind, std::min(c_.logit_rows, 4 * kExl3Fused), patch::on(patch::conc_rows),
                         std::min(c_.logit_rows, kDecRowsMax))) {
    pm.sides = true, pm.nside = kSides;
    pm.l2pf = patch::on(patch::l2pf);
    if (pm.l2pf) prog_.l2().configure(std::getenv("HY4_L2PF"));  // "ffn,attn,cand,part MiB[,delay µs[,GB/s]]"
    if (patch::on(patch::graph_split)) {  // P383: parts cut before these layers (read each step: tests switch it)
      const char* e = std::getenv("HY4_GRAPH_SPLIT");
      pm.cuts = parse_cuts(e && *e ? e : "2,10,24", kLayers);
    }
    graph = patch::on(patch::step_graph);
  } else if (B == 1 && M >= kPfLaneMin && !nt && !kt_keep_ && !verify_ && !sync_mode() && patch::on(patch::pf_lanes)) {
    // P260 pf_lanes: one prefill sequence of ≥ kPfLaneMin rows in lanes (multiples of 256 rows): lane-relative AttnRows
    // (each lane a sub-step: r0 0, p0 / pend its first / last position) and one IdxSeq a lane
    const char* e = std::getenv("HY4_PF_LANES");
    const int want = std::clamp(e && *e ? std::atoi(e) : std::clamp(M / kPfLaneRows, 2, 4), 1, kPfMaxLanes);
    lanes_.plan(M, want, 256);
    if (!lanes_.empty()) {
      pm.lanes = &lanes_, pm.sp = patch::on(patch::pf_sp);
      for (int k = 0; k < lanes_.n(); k++) {
        const int a0 = lanes_.off(k), a1 = a0 + lanes_.rows(k);
        for (int i = a0; i < a1; i++) ar[i] = AttnRow{pos[i], slot[0], 0, pos[a0], pos[a1 - 1]};
      }
    }
  }
  std::vector<IdxSeq> lsq;
  for (int k = 0; k < lanes_.n(); k++)
    lsq.push_back(IdxSeq{slot[0], pos[lanes_.off(k)], 0, lanes_.rows(k)});
  // idx_select's grids are sized by max_pos (any value ≥ every row's position gives the same lists: each row selects
  // among its own groups), so a graph takes max_pos rounded up to a bucket of kGraphBucket positions
  if (graph) max_pos = int(std::min<long>(long(max_pos) | (kGraphBucket - 1), cap_pos_ - 1));
  M_ = M, B_ = B, NR_ = R, maxpos_ = max_pos;
  // P2412 (decode / verify, no taps): each sublayer's output norm done by the next iHC pre (not before an Engram layer's
  // post or the head)
  dn_ = !nt && M <= 64 && patch::on(patch::ihc_pdl) && patch::on(patch::ihc_norm);
  const StepInputs::Up up[] = {{d_iseq_, is.data(), size_t(B) * sizeof(IdxSeq)},
                               {d_starts_, ss.data(), size_t(B + 1) * 4},
                               {d_look_, look.data(), size_t(B) * 8},
                               {d_lrows_, lr.data(), size_t(R) * 4},
                               {d_st_, st.data(), size_t(n_st_) * 4},
                               {d_lseq_, lsq.data(), lsq.size() * sizeof(IdxSeq)},
                               {d_ids_, ids.data(), size_t(M) * 4},
                               {d_arow_, ar.data(), size_t(M) * sizeof(AttnRow)}};
  if (graph)  // P201: one copy from pinned memory, up to the end of the step's rows
    si_.send_pinned(up, 8, size_t(reinterpret_cast<uint8_t*>(d_arow_) - si_.base()) + size_t(M) * sizeof(AttnRow), s_);
  else
    si_.send(up, 8, s_);
  // Step kind → the kernels' numerics class (11-28 rule: by kind, never by M): a decode / verify step keeps the decode
  // bits at any M (attn_core without P2025, EXL3 without P1304 / P1308); a prefill chunk takes the prefill-rule
  // kernels from 65 rows as before. Host state read at launch (a captured graph keeps it: only decode-kind steps are
  // captured, and their key holds M).
  attn_dec_step(dec_kind);
  exl3_dec_step(dec_kind);
  chk_begin(s_);
  chk_layer(-1);
  const auto& P = prog_.plan(M, pm);
  if (graph) {
    const long pid = long(std::hash<std::string>{}(pm.l2pf ? prog_.l2().env() : std::string()));  // (P350 budgets)
    const size_t nodes =
        graphs_.run({M, B, R, n_st_, long(kt_keep_), max_pos, pid, prog_.key(P)}, prog_.parts(P),
                    patch::on(patch::graph_cache) ? kGraphsBig : kGraphs, s_, [&] { prog_.exec(P); },
                    [&](int q) { prog_.exec(P, q); });
    if (nodes && (graphs_.made() & (graphs_.made() - 1)) == 0)
      qlog::info("graph", "rank%d · step graph %ld (M %d, B %d, R %d, max_pos ≤ %d): %zu nodes, %.1f ms (%.0f ms in all)",
                 c_.rank, graphs_.made(), M, B, R, max_pos, nodes, graphs_.last_ms(), graphs_.all_ms());
  } else {
    prog_.exec(P);
  }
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
  if (sync_mode()) CHK("step end");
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
