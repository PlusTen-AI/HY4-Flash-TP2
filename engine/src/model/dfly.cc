// dfly.cc — DFly2 speculative decoding of Hy4 flash (contract: model.h; math: docs/model.md "DFly2 draft", the
// reference tools/ref/dfly_ref.py; vLLM @c58be70 hy_v4/nvidia/dfly.py, common/dfly_speculator.py).
// One drafting = one pass of the block (anchor + 5 mask rows) through the 5 draft layers — DSA-shaped MLA over the
// target layer 25 / 29 / 33 / 37 / 41's position-split cache at that layer's IndexPool selection of the source row plus
// the block's own rows (written into the target's cache at anchor … anchor + 5: the next verify overwrites them) — then
// 5 sequential hidden-correction + target lm_head + greedy steps. Verification: one target step over [last, drafts…],
// standard speculative sampling with the greedy drafts' one-hot q (spec_accept; temp 0: argmax matching).
// P250 prob_draft: a sampling sequence draws its drafts from the draft rows q (its own sampling) and spec_accept gets
// those rows. P251 draft_graph: the drafting as one CUDA graph per shape. Drafting speed (dfast, same bits): P390
// side streams, P391 in-place rows (B = 1), P394 greedy argmax keys, P395 correction hidden half ahead, P396 L2
// prefetch in the collective windows.
// Each draft also gets the checkpoint's confidence head (SpecSeq::conf, host fp32) for the server's verify lengths.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <unistd.h>

#include "core/log.h"
#include "kernels/dhead/dhead.h"
#include "kernels/glue/glue.h"  // dfly_lists
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/model.h"
#include "model/patches.h"

namespace hy4 {

// P590 draft_bf16 (dfly_bf16.cc)
void dfly_bf16_load(const std::vector<std::pair<const Exl3Mat*, std::string>>& mats, const std::string& model_dir,
                    int rank);
void dfly_bf16_scope(bool on);
#define CHK(what) chk_stage(s_, what, 4096 + __LINE__)

namespace {
// zeroed device array. The memset runs on the legacy stream, which does not order with the engine's non-blocking
// streams: wait for it, so work issued later on s_ (P250's lazily made q rows: the drafter writes them at once) never races the zeroing.
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}
constexpr int kLd = 2056;  // draft key list width (2048 selected + 6 block rows, rounded)
constexpr int kHcI = 1536; // hidden_correction intermediate a rank
// P253 draft_gate: the gate on Π σ(conf) (HY4_DFLY_GATE, read at each round). Default 0.25 ≈ a verify row's ms (~4)
// over an emitted token's (~15–18), σ(conf) running ~0.05–0.08 above the drawn drafts' acceptance (measured; the best
// of 0.1 / 0.15 / 0.25 on code_think at T 0.9)
float dfly_gate() {
  const char* e = std::getenv("HY4_DFLY_GATE");
  return e && *e ? float(std::atof(e)) : 0.25f;
}
// P254 draft_head: the standalone EXL3 lm_head copy for drafting (HY4_DFLY_HEAD; default next to the model directory)
std::string dfly_head_path(const std::string& model_dir) {
  const char* e = std::getenv("HY4_DFLY_HEAD");
  return e && *e ? std::string(e)
                 : model_dir + "/../Hy4-flash-draft-head-EXL3/draft-head-lm_head-k4.safetensors";
}
// One tensor's entry of a safetensors header: dtype, shape ("AxB", "-" for a scalar), absolute offset, bytes
struct StEnt {
  std::string dtype, shape;
  uint64_t off = 0, len = 0;
};
StEnt st_entry(const std::string& hdr, uint64_t base, const std::string& name) {
  const size_t k = hdr.find("\"" + name + "\"");
  if (k == std::string::npos) qlog::fail("dfly", "draft head: no %s", name.c_str());
  const size_t e = hdr.find('}', k);
  const std::string o = hdr.substr(k, e - k);
  auto field = [&](const char* f) {
    const size_t a = o.find(f);
    if (a == std::string::npos) qlog::fail("dfly", "draft head: %s has no %s", name.c_str(), f);
    return a + std::strlen(f);
  };
  StEnt t;
  size_t a = o.find('"', field("\"dtype\"") + 1);
  t.dtype = o.substr(a + 1, o.find('"', a + 1) - a - 1);
  a = o.find('[', field("\"shape\""));
  const std::string sh = o.substr(a + 1, o.find(']', a) - a - 1);
  std::string out;
  for (char c : sh)
    if (c != ' ') out += c == ',' ? 'x' : c;
  t.shape = out.empty() ? "-" : out;
  a = o.find('[', field("\"data_offsets\""));
  unsigned long long b0 = 0, b1 = 0;
  if (std::sscanf(o.c_str() + a, "[%llu , %llu]", &b0, &b1) != 2 &&
      std::sscanf(o.c_str() + a, "[%llu,%llu]", &b0, &b1) != 2)
    qlog::fail("dfly", "draft head: %s offsets", name.c_str());
  t.off = base + b0, t.len = b1 - b0;
  return t;
}
}  // namespace


struct DflyLayer {
  bf16 *in_ln = nullptr, *post_ln = nullptr;
  Engine::AttnW a;
  Exl3Mat gate, up, down;
};

struct Engine::Dfly {
  DflyLayer L[kDflyLayers];
  Exl3Mat eh, hg, hu, hd;
  bf16 *enorm = nullptr, *hnorm = nullptr, *fnorm = nullptr, *hidn = nullptr, *embn = nullptr, *gate = nullptr;
  // drafting buffers (MD = 6 · slots rows)
  bf16 *E, *X1, *X2, *A, *Y, *D, *H, *z, *zt, *hs, *eb, *hp, *fz, *hgo, *huo, *hact;
  AttnRow* arow;
  int *slot, *anchor, *tok, *list, *hrow, *drafts;
  float *dlg, *prob, *temp0, *topp1;
  int* topk0;
  uint64_t *seed0, *ctr0;
  int last_B = 0;
  // verify / accept (logit_rows)
  float *q, *a_temp, *a_topp, *a_minp, *s_prob;
  int *a_topk, *a_next, *a_nacc, *a_pst, *a_qst, *a_dr, *a_ntok;
  uint64_t *a_seed, *a_ctr;
  PenSeq* a_pen;
  bf16* tail_snap;  // P168 long copies: the slot's IndexPool tail rings before the step [12][16][128]
  // confidence_head.proj (fp16 in the checkpoint, exact in fp32) on the host: SpecSeq::conf; empty: no head
  std::vector<float> cw;
  float cb = 0.f;
  cudaEvent_t ev[5];
  DraftHead sub;  // P210 draft_subhead (kernels/dhead)
  Exl3Mat dh;     // P254 draft_head: the standalone head (this rank's vocabulary half)
  bool dh_ok = false;
  SpecStats stats;
  // P250 prob_draft: how each slot's current drafts were drawn (prob: from q with these parameters, q rows in qs)
  struct QDraw {
    bool prob = false;
    float t = 0.f, tp = 1.f, mp = 0.f;
    int tk = 0;
  };
  std::vector<QDraw> qd;
  float* qs = nullptr;  // [slots][5][V] fp32: the q rows of each slot's drafts (allocated on first use)
  float *p_temp = nullptr, *p_topp = nullptr, *p_minp = nullptr;  // the draws' parameters [slots]
  int* p_topk = nullptr;
  uint64_t *p_seed = nullptr, *p_ctr = nullptr;  // [slots], [5][slots]
  int* r6 = nullptr;                             // P251: 6b (the blocks' anchor rows) [slots]
  // P251 draft_graph: one graph per (B, P250 rows, patches)
  struct Graph {
    std::vector<long> key;
    cudaGraphExec_t exec = nullptr;
    long used = 0;
    bool made = false;
  };
  std::vector<Graph> graphs;
  long gtick = 0, gn = 0;
  // P390 draft_side: side streams (0: attention gate / MLP up / correction up, 1: kv_a, key lists), their EXL3
  // workspaces, fork / join events
  cudaStream_t ss[3] = {};  // (2: P396's prefetches)
  void* sws[2] = {};
  cudaEvent_t fe[5] = {};  // 0 fork, 1 key lists, 2 kv_a, 3 side 0 done, 4 prefetches done
  int qdir_slot = -1;      // P391: the last drafting's logits are this slot's q rows (draft_logits)
  // P394: each step's half rows [5][slots][kVocabHalf], the argmax parts / both ranks' parts; lazy: dlg not gathered yet
  float* lgh5 = nullptr;
  uint64_t *apart = nullptr, *aboth = nullptr;
  bool lazy = false;
  // P395: the 5 steps' RMS_hid rows / H rows [5][slots][3072], gate / up group partials ahead [S/2][5·slots][kHcI]
  // and a step's [S/2][slots][kHcI]
  bf16 *zh5 = nullptr, *hs5 = nullptr;
  float *zgp = nullptr, *zup = nullptr, *zgs = nullptr, *zus = nullptr;
};

void Engine::dfly_delete(Dfly* d) {
  if (!d) return;
  for (void* p : std::initializer_list<void*>{d->E, d->X1, d->X2, d->A, d->Y, d->D, d->H, d->z, d->zt, d->hs, d->eb,
                                              d->hp, d->fz, d->hgo, d->huo, d->hact, d->arow, d->slot, d->anchor,
                                              d->tok, d->list, d->hrow, d->drafts, d->dlg, d->prob, d->temp0,
                                              d->topp1, d->topk0, d->seed0, d->ctr0, d->q, d->a_temp, d->a_topp,
                                              d->a_minp, d->s_prob, d->a_topk, d->a_next, d->a_nacc, d->a_pst,
                                              d->a_qst, d->a_dr, d->a_ntok, d->a_seed, d->a_ctr, d->a_pen,
                                              d->tail_snap, d->qs, d->p_temp, d->p_topp, d->p_minp, d->p_topk,
                                              d->p_seed, d->p_ctr, d->r6, d->sws[0], d->sws[1], d->lgh5, d->apart,
                                              d->aboth, d->zh5, d->hs5, d->zgp, d->zup, d->zgs, d->zus})
    if (p) cudaFree(p);
  for (auto& g : d->graphs)
    if (g.exec) cudaGraphExecDestroy(g.exec);
  for (auto e : d->ev) cudaEventDestroy(e);
  for (auto e : d->fe)
    if (e) cudaEventDestroy(e);
  for (auto t : d->ss)
    if (t) cudaStreamDestroy(t);
  delete d;
}

void Engine::dfly_init() {
  if (dfl_) return;
  Dfly* d = new Dfly();
  dfl_.reset(d);
  const std::string P = "model.dfly_layers.";
  for (int l = 0; l < kDflyLayers; l++) {
    DflyLayer& y = d->L[l];
    const std::string p = P + std::to_string(l) + ".";
    load_attn(y.a, p, true, false);
    want_exl3(y.gate, p + "mlp.gate_proj");
    want_exl3(y.up, p + "mlp.up_proj");
    want_exl3(y.down, p + "mlp.down_proj");
    want(p + "input_layernorm.weight", &y.in_ln);
    want(p + "post_attention_layernorm.weight", &y.post_ln);
  }
  want_exl3(d->eh, P + "mtp_fusion.eh_proj");
  want_exl3(d->hg, P + "hidden_correction.gate_proj");
  want_exl3(d->hu, P + "hidden_correction.up_proj");
  want_exl3(d->hd, P + "hidden_correction.down_proj");
  want(P + "mtp_fusion.enorm.weight", &d->enorm);
  want(P + "mtp_fusion.hnorm.weight", &d->hnorm);
  want(P + "final_norm.weight", &d->fnorm);
  want(P + "hidden_correction.hidden_norm.weight", &d->hidn);
  want(P + "hidden_correction.embed_norm.weight", &d->embn);
  flush();
  {  // mtp_fusion.gate: fp32 in the checkpoint, bf16-exact (vLLM holds it as a bf16 parameter)
    auto g = w_->slice(P + "mtp_fusion.gate");
    if (g.size() != size_t(kHidden) * 4) qlog::fail("dfly", "mtp_fusion.gate: %zu B", g.size());
    std::vector<uint16_t> b(kHidden);
    for (int i = 0; i < kHidden; i++) {
      uint32_t u;
      std::memcpy(&u, g.data() + 4 * i, 4);
      if (u & 0xffff) qlog::fail("dfly", "mtp_fusion.gate[%d] is not bf16-exact", i);
      b[i] = uint16_t(u >> 16);
    }
    d->gate = static_cast<bf16*>(dev_alloc(kHidden * 2));
    CUDA_CHECK(cudaMemcpy(d->gate, b.data(), kHidden * 2, cudaMemcpyHostToDevice));
  }
  if (w_->has(P + "confidence_head.proj.weight") && w_->has(P + "confidence_head.proj.bias")) {
    auto f16 = [](const uint8_t* b) {  // IEEE half → float (exact)
      const uint32_t h = uint32_t(b[0]) | uint32_t(b[1]) << 8, sg = (h & 0x8000u) << 16, e = (h >> 10) & 31,
                     m = h & 1023;
      float v = e == 0 ? std::ldexp(float(m), -24)
                       : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), int(e) - 25);
      uint32_t u;
      std::memcpy(&u, &v, 4);
      u |= sg;
      std::memcpy(&v, &u, 4);
      return v;
    };
    auto w = w_->slice(P + "confidence_head.proj.weight"), b = w_->slice(P + "confidence_head.proj.bias");
    if (w.size() != size_t(kHidden) * 2 || b.size() != 2)
      qlog::fail("dfly", "confidence_head: %zu / %zu B (want fp16 [1, %d] + [1])", w.size(), b.size(), kHidden);
    d->cw.resize(kHidden);
    for (int i = 0; i < kHidden; i++) d->cw[i] = f16(w.data() + 2 * i);
    d->cb = f16(b.data());
  }
  w_->drop_cache();
  if (d->hg.out != kHcI || d->L[0].gate.out * 2 != kDflyInter) qlog::fail("dfly", "shapes: correction %d, mlp %d a rank",
                                                                          d->hg.out, d->L[0].gate.out);
  const int S = c_.slots, MD = kDflyBlock * S, LR = c_.logit_rows;
  for (int l = 0; l < kDflyLayers; l++)
    for (const Exl3Mat* m : {&d->L[l].a.qa, &d->L[l].a.kva, &d->L[l].a.qb, &d->L[l].a.gate, &d->L[l].a.o,
                             &d->L[l].gate, &d->L[l].up, &d->L[l].down})
      xws_bytes_ = std::max(xws_bytes_, exl3_ws_bytes(*m, MD));
  for (const Exl3Mat* m : {&d->eh, &d->hg, &d->hu, &d->hd}) xws_bytes_ = std::max(xws_bytes_, exl3_ws_bytes(*m, MD));
  for (int l = 0; l < kDflyLayers; l++)  // (P390 with P400 / P401: the pairs' workspaces)
    xws_bytes_ = std::max({xws_bytes_, exl3_ws_bytes2(d->L[l].a.qa, d->L[l].a.kva, MD),
                           exl3_ws_bytes2(d->L[l].gate, d->L[l].up, MD)});
  grow_xws();
  {  // P390: the side streams' workspaces (the matrices they run: kv_a, the gate, MLP up, correction up)
    size_t sb = 0;
    for (int l = 0; l < kDflyLayers; l++)
      for (const Exl3Mat* m : {&d->L[l].a.kva, &d->L[l].a.gate, &d->L[l].up}) sb = std::max(sb, exl3_ws_bytes(*m, MD));
    sb = std::max(sb, exl3_ws_bytes(d->hu, S));
    for (auto& w : d->sws) w = dmalloc<uint8_t>(sb);
    for (auto& t : d->ss) CUDA_CHECK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
    for (auto& e : d->fe) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
  d->E = dmalloc<bf16>(size_t(MD) * kHidden), d->X1 = dmalloc<bf16>(size_t(MD) * kHidden);
  d->X2 = dmalloc<bf16>(size_t(MD) * kHidden), d->A = dmalloc<bf16>(size_t(MD) * kHidden);
  d->Y = dmalloc<bf16>(size_t(MD) * kHidden), d->D = dmalloc<bf16>(size_t(MD) * kHidden);
  d->H = dmalloc<bf16>(size_t(MD) * kHidden);
  d->z = dmalloc<bf16>(size_t(S) * 2 * kHidden), d->zt = dmalloc<bf16>(size_t(S) * kHidden);
  d->hs = dmalloc<bf16>(size_t(S) * kHidden), d->eb = dmalloc<bf16>(size_t(S) * kHidden);
  d->hp = dmalloc<bf16>(size_t(kDflyLayers) * S * kHidden), d->fz = dmalloc<bf16>(size_t(S) * kHidden);  // h' a step
  d->hgo = dmalloc<bf16>(size_t(S) * kHcI), d->huo = dmalloc<bf16>(size_t(S) * kHcI);
  d->hact = dmalloc<bf16>(size_t(S) * kHcI);
  d->arow = dmalloc<AttnRow>(MD), d->slot = dmalloc<int>(S), d->anchor = dmalloc<int>(S), d->tok = dmalloc<int>(MD);
  d->list = dmalloc<int>(size_t(kDflyLayers) * MD * kLd), d->hrow = dmalloc<int>(size_t(kDflyLayers) * S);  // (P390: 5)
  d->drafts = dmalloc<int>(size_t(kDflyLayers) * S);
  d->dlg = dmalloc<float>(size_t(kDflyLayers) * S * kVocab), d->prob = dmalloc<float>(S);
  d->temp0 = dmalloc<float>(S), d->topp1 = dmalloc<float>(S), d->topk0 = dmalloc<int>(S);
  d->seed0 = dmalloc<uint64_t>(S), d->ctr0 = dmalloc<uint64_t>(S);
  {
    std::vector<float> one(S, 1.f);
    CUDA_CHECK(cudaMemcpy(d->topp1, one.data(), S * 4, cudaMemcpyHostToDevice));
  }
  d->q = dmalloc<float>(size_t(LR) * kVocab);
  d->a_temp = dmalloc<float>(LR), d->a_topp = dmalloc<float>(LR), d->a_minp = dmalloc<float>(LR);
  d->s_prob = dmalloc<float>(LR), d->a_topk = dmalloc<int>(LR), d->a_next = dmalloc<int>(LR);
  d->a_nacc = dmalloc<int>(LR), d->a_pst = dmalloc<int>(LR + 1), d->a_qst = dmalloc<int>(LR + 1);
  d->a_dr = dmalloc<int>(LR), d->a_ntok = dmalloc<int>(LR), d->a_seed = dmalloc<uint64_t>(LR);
  d->a_ctr = dmalloc<uint64_t>(LR), d->a_pen = dmalloc<PenSeq>(LR);
  d->tail_snap = dmalloc<bf16>(size_t(12) * kIdxRing * kIdxDim);
  d->qd.assign(S, Dfly::QDraw{});
  d->p_temp = dmalloc<float>(S), d->p_topp = dmalloc<float>(S), d->p_minp = dmalloc<float>(S);
  d->p_topk = dmalloc<int>(S), d->p_seed = dmalloc<uint64_t>(S), d->p_ctr = dmalloc<uint64_t>(size_t(kDflyLayers) * S);
  d->r6 = dmalloc<int>(S);
  d->lgh5 = dmalloc<float>(size_t(kDflyLayers) * S * kVocabHalf);  // P394
  d->apart = dmalloc<uint64_t>(size_t(S) * kArgParts), d->aboth = dmalloc<uint64_t>(size_t(S) * 2 * kArgParts);
  {  // P395
    const size_t h = size_t(std::max(1, dhead_groups_of(d->hg) / 2));
    d->zh5 = dmalloc<bf16>(size_t(kDflyLayers) * S * kHidden), d->hs5 = dmalloc<bf16>(size_t(kDflyLayers) * S * kHidden);
    d->zgp = dmalloc<float>(h * kDflyLayers * S * kHcI), d->zup = dmalloc<float>(h * kDflyLayers * S * kHcI);
    d->zgs = dmalloc<float>(h * S * kHcI), d->zus = dmalloc<float>(h * S * kHcI);
  }
  {
    std::vector<int> r6(S);
    for (int b = 0; b < S; b++) r6[b] = kDflyBlock * b;
    CUDA_CHECK(cudaMemcpy(d->r6, r6.data(), S * 4, cudaMemcpyHostToDevice));
  }
  for (auto& e : d->ev) CUDA_CHECK(cudaEventCreate(&e));
  if (patch::on(patch::draft_subhead) || patch::on(patch::draft_subq)) d->sub.build(lm_, *comm_, c_.rank, S, s_);
  CUDA_CHECK(cudaDeviceSynchronize());
  qlog::ok("dfly", "rank%d · DFly2 drafter · 5 layers over target layers 25 … 41 · block %d", c_.rank, kDflyBlock);
}

// P254: load the draft head file as the target's lm_head is loaded (a 4-row tensor table with lm_head's rules: the
// trellis' vocabulary tiles and svh split by rank, suh replicated) through Weights; the codebook must be the target's.
void Engine::dfly_load_head() {
  Dfly& d = *dfl_;
  if (d.dh_ok) return;
  const std::string path = dfly_head_path(c_.model_dir);
  std::ifstream f(path, std::ios::binary);
  if (!f) qlog::fail("dfly", "draft head: cannot open %s (HY4_DFLY_HEAD)", path.c_str());
  uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  std::string hdr(n, '\0');
  f.read(hdr.data(), std::streamsize(n));
  if (!f || n > (64u << 20)) qlog::fail("dfly", "draft head: bad header in %s", path.c_str());
  const size_t sl = path.rfind('/');
  const std::string dir = sl == std::string::npos ? "." : path.substr(0, sl), file = path.substr(sl + 1);
  const std::string tsv = "/tmp/hy4-dhead-" + std::to_string(c_.rank) + "-" + std::to_string(getpid()) + ".tsv";
  {
    std::ofstream t(tsv);
    t << "name\tfile\toffset\tnbytes\tdtype\tshape\tlayer\tblock\tpart\ttp\tlin\n";
    for (const char* part : {"suh", "svh", "mul1", "trellis"}) {
      const StEnt e = st_entry(hdr, 8 + n, std::string("lm_head.") + part);
      const char* tp = !std::strcmp(part, "svh") ? "d0" : !std::strcmp(part, "trellis") ? "d1" : "rep";
      t << "lm_head." << part << '\t' << file << '\t' << e.off << '\t' << e.len << '\t' << e.dtype << '\t' << e.shape
        << "\t-1\tlm_head\t" << part << '\t' << tp << "\tout\n";
    }
  }
  Weights W(dir, tsv, c_.rank);
  std::remove(tsv.c_str());
  if (W.raw("lm_head.mul1") != w_->raw("lm_head.mul1")) qlog::fail("dfly", "draft head: mul1 is not the target's");
  const auto sh = W.local_shape("lm_head.trellis");
  Exl3Mat& m = d.dh;
  m.in = int(sh.at(0) * 16), m.out = int(sh.at(1) * 16), m.K = int(sh.at(2) / 16);
  if (m.in != kHidden || m.out != kVocabHalf || (m.K != 4 && m.K != 6 && m.K != 8))
    qlog::fail("dfly", "draft head: %d × %d a rank, K %d (want %d × %d, K 4 / 6 / 8)", m.in, m.out, m.K, kHidden,
               kVocabHalf);
  if (exl3_ws_bytes(m, kDflyBlock * c_.slots) > xws_bytes_) qlog::fail("dfly", "draft head: workspace");
  auto up = [&](const char* name) {
    const auto b = W.slice(name);
    void* p = dev_alloc(b.size());
    CUDA_CHECK(cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice));
    return p;
  };
  m.trellis = static_cast<const uint16_t*>(up("lm_head.trellis"));
  m.suh = static_cast<const half*>(up("lm_head.suh"));
  m.svh = static_cast<const half*>(up("lm_head.svh"));
  W.drop_cache();
  d.dh_ok = true;
  qlog::ok("dfly", "rank%d · draft head %s: EXL3 K %d, %d × %d a rank", c_.rank, file.c_str(), m.K, m.in, m.out);
}

// ---- the draft forward ---------------------------------------------------------------------------------------------
void Engine::dfly_forward(const std::vector<SpecSeq*>& seqs) {
  Dfly& d = *dfl_;
  const int B = int(seqs.size()), M = kDflyBlock * B;
  // a drafting is a decode-kind step (model.cc step()): decode-bit kernels at any B (drafts batch-invariant)
  attn_dec_step(true);
  exl3_dec_step(true);
  chk_begin(s_);
  // P250 prob_draft: the drafts of a sampling sequence are drawn from q with its own sampling (else: argmax)
  const bool pon = patch::on(patch::prob_draft);
  std::vector<char> pr(B);
  bool any = false;
  for (int b = 0; b < B; b++) pr[b] = pon && seqs[b]->temp > 0.f, any |= bool(pr[b]);
  // P251 draft_graph: the fusion's per-sequence norms by device-indexed gathers (graph-capturable)
  const bool gv = patch::on(patch::draft_graph);
  std::vector<AttnRow> ar(M);
  std::vector<int> tok(M), sl(B), an(B), hr(size_t(kDflyLayers) * B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    sl[b] = q.slot, an[b] = q.pos;
    for (int j = 0; j < kDflyBlock; j++) {
      tok[kDflyBlock * b + j] = j ? kMask : q.last;
      ar[kDflyBlock * b + j] = AttnRow{q.pos + j, q.slot, kDflyBlock * b, q.pos, q.pos + kDflyBlock - 1};
    }
    for (int s = 0; s < kDflyLayers; s++) hr[size_t(s) * B + b] = kDflyBlock * b + s + 1;
  }
  CUDA_CHECK(cudaMemcpyAsync(d.arow, ar.data(), M * sizeof(AttnRow), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.tok, tok.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.slot, sl.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.anchor, an.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.hrow, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice, s_));
  // the bonus tokens sit in the last draft slot until draft 4 overwrites them (draft 0 … 3 read them only before)
  std::vector<int> b0(B);
  for (int b = 0; b < B; b++) b0[b] = seqs[b]->last;
  CUDA_CHECK(cudaMemcpyAsync(d.drafts + size_t(kDflyLayers - 1) * B, b0.data(), B * 4, cudaMemcpyHostToDevice, s_));
  if (any) {  // P250: per row its sampling (temp 0: argmax) and the draws' counters 2^63 | anchor · 8 | draft
    if (!d.qs) d.qs = dmalloc<float>(size_t(c_.slots) * kDflyLayers * kVocab);
    std::vector<float> t(B), tp(B), mp(B);
    std::vector<int> tk(B);
    std::vector<uint64_t> sd(B), ct(size_t(kDflyLayers) * B);
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *seqs[b];
      t[b] = pr[b] ? q.temp : 0.f, tp[b] = q.top_p, mp[b] = q.min_p, tk[b] = q.top_k, sd[b] = q.seed;
      for (int s = 0; s < kDflyLayers; s++) ct[size_t(s) * B + b] = 1ull << 63 | uint64_t(q.pos) << 3 | uint64_t(s);
    }
    CUDA_CHECK(cudaMemcpyAsync(d.p_temp, t.data(), B * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_topp, tp.data(), B * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_minp, mp.data(), B * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_topk, tk.data(), B * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_ctr, ct.data(), ct.size() * 8, cudaMemcpyHostToDevice, s_));
  }
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    d.qd[sl[b]] = pr[b] ? Dfly::QDraw{true, q.temp, q.top_p, q.min_p, q.top_k} : Dfly::QDraw{};
  }
  // P210 draft_subhead: the drafts' argmax over a token list (built here on the first use when switched on); not for
  // P250's drawn drafts (their q is the full head's row)
  // P252 draft_subq: P250's q rows from P210's int8 head over its list (−inf elsewhere) instead of the EXL3 head
  const bool sub_on = patch::on(patch::draft_subhead), sq_on = patch::on(patch::draft_subq);
  d.sub.state(sub_on || sq_on);
  if ((sub_on || sq_on) && !d.sub.built()) d.sub.build(lm_, *comm_, c_.rank, c_.slots, s_);
  const bool sub = sub_on && !any && d.sub.use(s_);
  const bool subq = sq_on && any && d.sub.use(s_);
  const bool dhead = patch::on(patch::draft_head) && !sub && !subq;  // P254: the draft head's logits
  if (dhead) dfly_load_head();
  const Exl3Mat& head = dhead ? d.dh : lm_;
  const size_t HB = size_t(kHidden) * 2;
  // P390 draft_side: pieces that read only what is ready run on side streams under the main chain (not while stages
  // synchronize: those time s_ alone) — the 5 layers' key lists at the start; a layer's attention gate projection under
  // q_a … the core and its partial gather, kv_a beside q_a, MLP up beside gate; a correction's up beside its gate.
  // Same kernels on the same inputs (own EXL3 workspaces): same bits.
  // P590 draft_bf16: the linears' bf16 twins (dfly_bf16.cc's exl3_linear hook) — the base path below (no trellis reads)
  const bool bf = patch::on(patch::draft_bf16);
  if (bf) {
    std::vector<std::pair<const Exl3Mat*, std::string>> m{{&d.eh, "mtp_fusion.eh_proj"},
      {&d.hg, "hidden_correction.gate_proj"}, {&d.hu, "hidden_correction.up_proj"}, {&d.hd, "hidden_correction.down_proj"}};
    for (int l = 0; l < kDflyLayers; l++) {
      const DflyLayer& y = d.L[l];
      const std::string p = std::to_string(l) + ".";
      m.insert(m.end(), {{&y.a.qa, p + "self_attn.q_a_proj"}, {&y.a.kva, p + "self_attn.kv_a_proj_with_mqa"},
                         {&y.a.qb, p + "self_attn.q_b_proj"}, {&y.a.gate, p + "self_attn.linear_gate"},
                         {&y.a.o, p + "self_attn.o_proj"}, {&y.gate, p + "mlp.gate_proj"}, {&y.up, p + "mlp.up_proj"},
                         {&y.down, p + "mlp.down_proj"}});
    }
    dfly_bf16_load(m, c_.model_dir, c_.rank);
  }
  const bool side = patch::on(patch::draft_side) && !sync_mode() && !bf;
  // P391 draft_rows (one sequence): its block / hidden rows read and written in place — no row gathers or row copies
  const bool rows1 = patch::on(patch::draft_rows) && B == 1;
  const bool qdir = rows1 && any && !sub && !subq;  // P391: a drawn sequence's rows gathered into its q rows
  // P394 draft_argmax: greedy drafts (no drawn row) by the halves' argmax keys instead of the logits gather
  const bool amx = patch::on(patch::draft_argmax) && !any && !sub && !subq;
  // P395 draft_hpre: the correction gate / up's hidden-half k groups of all 5 steps ahead (one pass over that half of
  // their weights), each step only the embedding half's groups + the in-order group sum
  // P396 draft_l2pf: paced L2 prefetches (kernels/dhead l2pf, stream 2) of the weights read next, issued right before
  // the drafting's collectives (DRAM idle while they run): before a correction's logits gather the next correction's
  // gate / up (P395: their embedding half) + down, before its all-reduce the head's first wave, before a layer's MLP
  // all-reduce the next layer's q_a / kv_a / q_b (the last layer: P395's hidden half or the first correction).
  // HY4_DFLY_L2PF "c,h,a MiB[,GB/s]" (',' or ':'; default 12,4,6,230; read each drafting). Loads only: same bits.
  const bool pf = patch::on(patch::draft_l2pf) && !sync_mode() && !bf;
  double pfc[4] = {12, 4, 6, 230};
  if (pf) {
    const char* e = std::getenv("HY4_DFLY_L2PF");
    if (e && *e) {
      std::string t(e);
      std::replace(t.begin(), t.end(), ':', ',');  // (either separator)
      size_t i = 0;
      for (int k = 0; k < 4 && i <= t.size(); k++) {
        const size_t j = std::min(t.find(',', i), t.size());
        if (j > i) pfc[k] = std::atof(t.substr(i, j - i).c_str());
        i = j + 1;
      }
    }
  }
  // (P532 draft_hpre16: also B > 8 — the step's embedding-half groups in launches of ≤ 8 rows)
  const bool hpre = !bf && patch::on(patch::draft_hpre) && (B <= 8 || patch::on(patch::draft_hpre16)) &&
                    dhead_groups_of(d.hg) % 2 == 0 &&
                    dhead_groups_of(d.hu) == dhead_groups_of(d.hg) && d.hg.in / dhead_groups_of(d.hg) <= 1536;
  auto fork = [&](cudaStream_t t) {  // t waits for what s_ queued so far
    CUDA_CHECK(cudaEventRecord(d.fe[0], s_));
    CUDA_CHECK(cudaStreamWaitEvent(t, d.fe[0], 0));
  };
  auto join = [&](cudaStream_t t, int e) {  // s_ waits for what t queued so far
    CUDA_CHECK(cudaEventRecord(d.fe[e], t));
    CUDA_CHECK(cudaStreamWaitEvent(s_, d.fe[e], 0));
  };
  bool pf_out = false;
  auto prefetch = [&](std::initializer_list<DhPf> ms, double mib) {  // P396: on stream 2, after what s_ queued
    if (!pf || mib <= 0) return;
    std::vector<DhPf> v(ms);
    size_t left = size_t(mib * double(1 << 20));
    for (auto& m : v) {  // the budget in order
      m.bytes = std::min(m.bytes, left);
      left -= m.bytes;
    }
    fork(d.ss[2]);
    dhead_l2pf(v.data(), int(v.size()), pfc[3], d.ss[2]);
    pf_out = true;
  };
  auto mbytes = [](const Exl3Mat& w) { return size_t(w.in) * w.out * w.K / 8; };
  auto work = [&]() {  // the device work (inputs above), the same in a graph
    pf_out = false;
    if (side) {  // P390: the key lists of all 5 layers (the source row's selections + the block's own rows)
      fork(d.ss[1]);
      for (int l = 0; l < kDflyLayers; l++)
        dfly_lists(src_sel_, kDflyLayers, l, d.slot, d.anchor, B, d.list + size_t(l) * M * kLd, kLd, d.ss[1]);
      side_cut(d.ss[1]);  // (joined at layer 0 right before attn_core's programmatic launch: model.cc side_cut)
      CUDA_CHECK(cudaEventRecord(d.fe[1], d.ss[1]));
    }
    // embeddings (stream 0 of embed's residual rows) and the slot-0 fusion with the source row's final hidden
    embed(emb_, emb_signs_, d.tok, M, R_, nullptr, s_);
    CUDA_CHECK(cudaMemcpy2DAsync(d.E, HB, R_, size_t(kHcDim) * 2, HB, M, cudaMemcpyDeviceToDevice, s_));
    if (rows1) {  // P391: the anchor row is E's first; the norms straight into z
      rmsnorm(d.E, nullptr, d.enorm, 1, kHidden, kEps, d.z, nullptr, s_);
      if (gv) {
        gather_rows(src_h_, long(HB), d.slot, 1, d.hs, long(HB), int(HB), s_);
        rmsnorm(d.hs, nullptr, d.hnorm, 1, kHidden, kEps, d.z + kHidden, nullptr, s_);
      } else {
        rmsnorm(src_h_ + size_t(sl[0]) * kHidden, nullptr, d.hnorm, 1, kHidden, kEps, d.z + kHidden, nullptr, s_);
      }
    } else if (gv) {  // P251: the anchor rows / source rows gathered, each norm once over the B rows (row-wise: same bits)
      gather_rows(d.E, long(HB), d.r6, B, d.hs, long(HB), int(HB), s_);
      rmsnorm(d.hs, nullptr, d.enorm, B, kHidden, kEps, d.zt, nullptr, s_);
      CUDA_CHECK(cudaMemcpy2DAsync(d.z, 2 * HB, d.zt, HB, HB, B, cudaMemcpyDeviceToDevice, s_));
      gather_rows(src_h_, long(HB), d.slot, B, d.hs, long(HB), int(HB), s_);
      rmsnorm(d.hs, nullptr, d.hnorm, B, kHidden, kEps, d.zt, nullptr, s_);
      CUDA_CHECK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(d.z) + HB, 2 * HB, d.zt, HB, HB, B,
                                   cudaMemcpyDeviceToDevice, s_));
    } else {
      for (int b = 0; b < B; b++) {
        rmsnorm(d.E + size_t(kDflyBlock) * b * kHidden, nullptr, d.enorm, 1, kHidden, kEps,
                d.z + size_t(b) * 2 * kHidden, nullptr, s_);
        rmsnorm(src_h_ + size_t(sl[b]) * kHidden, nullptr, d.hnorm, 1, kHidden, kEps,
                d.z + size_t(b) * 2 * kHidden + kHidden, nullptr, s_);
      }
    }
    exl3_linear(d.eh, d.z, B, 2 * kHidden, d.fz, s_, xws_);
    gate_add(d.E, long(kDflyBlock) * kHidden, d.gate, d.fz, kHidden, B, kHidden, s_);
    CHK("dfly embed + fusion");
    // 5 layers: x_l → a = RMS_in(x_l) → attention y → x' = bf16(y + x_l), m = RMS_post(x') → MLP → x_{l+1} = bf16(mlp + x')
    bf16* xin = d.E;
    rmsnorm(d.E, nullptr, d.L[0].in_ln, M, kHidden, kEps, d.A, nullptr, s_);
    for (int l = 0; l < kDflyLayers; l++) {
      DflyLayer& y = d.L[l];
      const int dd = dsa_of_[kDflyTarget[l]];
      const AttnCache c{dkv_[dd], drows_, 0, 2, c_.rank};
      if (side) {  // P390: gate (→ g_, attn_dsa's side event 1) and kv_a on the side streams, q_b + absorb here
        fork(d.ss[0]);
        exl3_linear(y.a.gate, d.A, M, kHidden, g_, d.ss[0], d.sws[0]);
        side_cut(d.ss[0]);  // (joined right before attn_out's programmatic launch)
        side_mark(d.ss[0], 1);
        if (!exl3_linear2(y.a.qa, y.a.kva, d.A, M, kHidden, cqr_, kvr_, s_, xws_)) {  // (P400 exl3_pair: one launch)
          fork(d.ss[1]);
          exl3_linear(y.a.kva, d.A, M, kHidden, kvr_, d.ss[1], d.sws[1]);
          exl3_linear(y.a.qa, d.A, M, kHidden, cqr_, s_, xws_);
          side_cut(d.ss[1]);  // (joined right before attn_prep's programmatic launch)
          join(d.ss[1], 2);
        }
        attn_prep(cqr_, kQLora, y.a.qan, cq_, kQLora, kvr_, 640, y.a.kvan, d.arow, M, kDsaTheta, c, nullptr, s_);
        exl3_linear(y.a.qb, cq_, M, kQLora, q_, s_, xws_);
        attn_q_absorb(q_, y.a.uk, d.arow, M, kDsaTheta, q576_, s_);
        side_mark(s_, 0);
        if (l == 0) CUDA_CHECK(cudaStreamWaitEvent(s_, d.fe[1], 0));  // the key lists
        attn_dsa(y.a, dd, M, d.A, d.list + size_t(l) * M * kLd, kLd, d.arow, d.Y, true);
      } else {
        exl3_linear(y.a.qa, d.A, M, kHidden, cqr_, s_, xws_);
        exl3_linear(y.a.kva, d.A, M, kHidden, kvr_, s_, xws_);
        attn_prep(cqr_, kQLora, y.a.qan, cq_, kQLora, kvr_, 640, y.a.kvan, d.arow, M, kDsaTheta, c, nullptr, s_);
        dfly_lists(src_sel_, kDflyLayers, l, d.slot, d.anchor, B, d.list, kLd, s_);
        attn_dsa(y.a, dd, M, d.A, d.list, kLd, d.arow, d.Y);
      }
      bf16* x2 = xin == d.X1 ? d.X2 : d.X1;
      rmsnorm(d.Y, xin, y.post_ln, M, kHidden, kEps, d.A, x2, s_);
      if (side && exl3_linear2_silu(y.gate, y.up, d.A, M, kHidden, a1_, s_, xws_)) {  // (P400 + P401: one launch)
      } else if (side) {  // P390: up on side stream 0 beside gate
        fork(d.ss[0]);
        exl3_linear(y.up, d.A, M, kHidden, u1_, d.ss[0], d.sws[0]);
        exl3_linear(y.gate, d.A, M, kHidden, g1_, s_, xws_);
        side_cut(d.ss[0]);  // (ss[0]'s next fork is a programmatic launch: the next gate / correction up)
        join(d.ss[0], 3);
        silu_mul(g1_, u1_, size_t(M) * y.gate.out, a1_, s_);
      } else {
        exl3_linear(y.gate, d.A, M, kHidden, g1_, s_, xws_);
        exl3_linear(y.up, d.A, M, kHidden, u1_, s_, xws_);
        silu_mul(g1_, u1_, size_t(M) * y.gate.out, a1_, s_);
      }
      exl3_linear(y.down, a1_, M, y.down.in, d.D, s_, xws_);
      if (l + 1 < kDflyLayers) {  // P396: the next layer's first projections
        const DflyLayer& z = d.L[l + 1];
        prefetch({{&z.a.qa, mbytes(z.a.qa)}, {&z.a.kva, mbytes(z.a.kva)}, {&z.a.qb, mbytes(z.a.qb)}}, pfc[2]);
      } else if (hpre) {
        prefetch({{&d.hg, mbytes(d.hg) / 2}, {&d.hu, mbytes(d.hu) / 2}}, pfc[2]);
      } else {
        prefetch({{&d.hg, mbytes(d.hg)}, {&d.hu, mbytes(d.hu)}, {&d.hd, mbytes(d.hd)}}, pfc[2]);
      }
      comm_->all_reduce_bf16(d.D, size_t(M) * kHidden, s_);
      if (l + 1 < kDflyLayers) {
        bf16* xn = x2 == d.X1 ? (xin == d.X2 ? d.E : d.X2) : (xin == d.X1 ? d.E : d.X1);
        rmsnorm(d.D, x2, d.L[l + 1].in_ln, M, kHidden, kEps, d.A, xn, s_);
        xin = xn;
      } else {
        rmsnorm(d.D, x2, d.fnorm, M, kHidden, kEps, d.H, nullptr, s_);
      }
      CHK("dfly layer");
    }
    // 5 sequential corrections, each through the target lm_head (fp32 logits) and argmax (P250: or a draw from q)
    const int hh = dhead_groups_of(d.hg) / 2;  // (P395: the groups of the hidden half)
    if (hpre) {  // P395: all 5 steps' hidden halves (RMS_hid of H rows 6b + s + 1, row s·B + b) through their groups
      if (B == 1) {
        rmsnorm(d.H + kHidden, nullptr, d.hidn, kDflyLayers, kHidden, kEps, d.zh5, nullptr, s_);
      } else {
        gather_rows(d.H, long(HB), d.hrow, kDflyLayers * B, d.hs5, long(HB), int(HB), s_);
        rmsnorm(d.hs5, nullptr, d.hidn, kDflyLayers * B, kHidden, kEps, d.zh5, nullptr, s_);
      }
      const int R5 = kDflyLayers * B;
      for (int r0 = 0; r0 < R5; r0 += 8)  // (gate and up in one launch)
        dhead_groups(d.hg, &d.hu, d.zh5 + size_t(r0) * kHidden, std::min(8, R5 - r0), kHidden, 0, hh, d.zgp, d.zup,
                     R5, r0, s_);
    }
    auto pf_next = [&]() {  // P396: the next correction's gate / up (P395: the embedding half) and down
      const int g = hpre ? hh : 0;
      const size_t f = hpre ? 2 : 1;
      prefetch({{&d.hg, mbytes(d.hg) / f, 0, g}, {&d.hu, mbytes(d.hu) / f, 0, g}, {&d.hd, mbytes(d.hd)}}, pfc[0]);
    };
    const int* prev = d.drafts + size_t(kDflyLayers - 1) * B;
    for (int s = 0; s < kDflyLayers; s++) {
      const bf16* hs = d.hs;  // this step's rows of H
      if (hpre) {  // P395: the embedding half only (into z's second half)
        hs = B == 1 ? d.H + size_t(s + 1) * kHidden : d.hs5 + size_t(s) * B * kHidden;
        embed(emb_, emb_signs_, prev, B, R_, nullptr, s_);
        if (B == 1) {
          rmsnorm(R_, nullptr, d.embn, 1, kHidden, kEps, d.z + kHidden, nullptr, s_);
        } else {
          CUDA_CHECK(cudaMemcpy2DAsync(d.eb, HB, R_, size_t(kHcDim) * 2, HB, B, cudaMemcpyDeviceToDevice, s_));
          rmsnorm(d.eb, nullptr, d.embn, B, kHidden, kEps, d.zt, nullptr, s_);
          CUDA_CHECK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(d.z) + HB, 2 * HB, d.zt, HB, HB, B,
                                       cudaMemcpyDeviceToDevice, s_));
        }
      } else if (rows1) {  // P391: H's row s + 1 in place, the norms straight into z
        hs = d.H + size_t(s + 1) * kHidden;
        rmsnorm(hs, nullptr, d.hidn, 1, kHidden, kEps, d.z, nullptr, s_);
        embed(emb_, emb_signs_, prev, 1, R_, nullptr, s_);
        rmsnorm(R_, nullptr, d.embn, 1, kHidden, kEps, d.z + kHidden, nullptr, s_);
      } else {
        gather_rows(d.H, long(HB), d.hrow + size_t(s) * B, B, d.hs, long(HB), int(HB), s_);
        rmsnorm(d.hs, nullptr, d.hidn, B, kHidden, kEps, d.zt, nullptr, s_);
        CUDA_CHECK(cudaMemcpy2DAsync(d.z, 2 * HB, d.zt, HB, HB, B, cudaMemcpyDeviceToDevice, s_));
        embed(emb_, emb_signs_, prev, B, R_, nullptr, s_);
        CUDA_CHECK(cudaMemcpy2DAsync(d.eb, HB, R_, size_t(kHcDim) * 2, HB, B, cudaMemcpyDeviceToDevice, s_));
        rmsnorm(d.eb, nullptr, d.embn, B, kHidden, kEps, d.zt, nullptr, s_);
        CUDA_CHECK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(d.z) + HB, 2 * HB, d.zt, HB, HB, B,
                                     cudaMemcpyDeviceToDevice, s_));
      }
      if (hpre) {  // P395: the embedding half's groups (gate and up in one launch), every group summed in order
        for (int r0 = 0; r0 < B; r0 += 8)  // (P532: 8 rows a launch, the kernel's limit)
          dhead_groups(d.hg, &d.hu, d.z + size_t(r0) * 2 * kHidden, std::min(8, B - r0), 2 * kHidden, hh, 2 * hh, d.zgs,
                       d.zus, B, r0, s_);
        dhead_gfinish(d.hg, &d.hu, d.zgp, d.zup, kDflyLayers * B, s * B, hh, d.zgs, d.zus, B, B, d.hgo, d.huo, s_);
      } else if (side) {  // P390: up beside gate
        fork(d.ss[0]);
        exl3_linear(d.hu, d.z, B, 2 * kHidden, d.huo, d.ss[0], d.sws[0]);
        exl3_linear(d.hg, d.z, B, 2 * kHidden, d.hgo, s_, xws_);
        side_cut(d.ss[0]);  // (ss[0]'s next fork is a programmatic launch: the next correction's up)
        join(d.ss[0], 3);
      } else {
        exl3_linear(d.hg, d.z, B, 2 * kHidden, d.hgo, s_, xws_);
        exl3_linear(d.hu, d.z, B, 2 * kHidden, d.huo, s_, xws_);
      }
      silu_mul(d.hgo, d.huo, size_t(B) * kHcI, d.hact, s_);
      exl3_linear(d.hd, d.hact, B, kHcI, d.fz, s_, xws_);
      if (!sub && !subq) prefetch({{&head, mbytes(head), 80}}, pfc[1]);  // P396: the head's first wave
      comm_->all_reduce_bf16(d.fz, size_t(B) * kHidden, s_);
      bf16* hp = d.hp + size_t(s) * B * kHidden;  // (each step's own rows: the confidence head reads all 5 below)
      add_bf16(hs, d.fz, size_t(B) * kHidden, hp, s_);
      int* out = d.drafts + size_t(s) * B;
      if (sub) {
        d.sub.argmax(hp, B, kHidden, out, s_);  // P210: over the list
      } else if (amx) {  // P394: this rank's half kept (draft_logits gathers it), its argmax keys exchanged
        float* lh = d.lgh5 + size_t(s) * B * kVocabHalf;
        exl3_linear(head, hp, B, kHidden, lh, s_, xws_);
        if (s + 1 < kDflyLayers) pf_next();
        dhead_argpart(lh, B, kVocabHalf, kVocabHalf, c_.rank * kVocabHalf, d.apart, s_);
        const AgPiece pc{d.apart, d.aboth, kArgParts * 8, 2 * kArgParts * 8, 0, kArgParts * 8, kArgParts * 8};
        comm_->all_gather_rows(&pc, 1, B, s_);
        dhead_pick(d.aboth, B, 2 * kArgParts, out, s_);
      } else {
        // (P391, a drawn sequence: its logits rows gathered straight into its q rows — no copy)
        float* lg = qdir ? d.qs + (size_t(sl[0]) * kDflyLayers + s) * kVocab : d.dlg + size_t(s) * B * kVocab;
        if (subq) {
          d.sub.logits(hp, B, kHidden, lg, s_);  // P252: the list's int8-head logits, −inf elsewhere
        } else {
          exl3_linear(head, hp, B, kHidden, lgh_, s_, xws_);
          if (s + 1 < kDflyLayers) pf_next();
          const AgPiece pc{lgh_, lg, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                           kVocabHalf * 4};
          comm_->all_gather_rows(&pc, 1, B, s_);
        }
        if (any) {  // P250: each row drawn with its sampling (both ranks the same rows: the same draws), q kept
          sample_rows(lg, B, kVocab, d.p_temp, d.p_topk, d.p_topp, d.p_minp, d.p_seed, d.p_ctr + size_t(s) * B, out,
                      d.prob, s_);
          if (!qdir) dhead_qrows(lg, B, kVocab, d.slot, s, d.qs, s_);
        } else {
          sample_rows(lg, B, kVocab, d.temp0, d.topk0, d.topp1, d.seed0, d.ctr0, out, d.prob, s_);  // temp 0: argmax
        }
      }
      prev = out;
      CHK("dfly correction + head");
    }
    if (pf_out) join(d.ss[2], 4);  // (P396: the capture's prefetches end in s_)
  };
  dfly_bf16_scope(bf);  // (P590: the hook while the drafting is queued / captured)
  if (gv && !sub && !sync_mode()) {  // P251: one graph per (B, P250 rows, patches); the first call of a key eagerly
    const char* pe = pf ? std::getenv("HY4_DFLY_L2PF") : nullptr;  // (P396's budgets are baked into the graph)
    const long pid = long(std::hash<std::string>{}(patch::active() + (pe ? pe : "")));
    const std::vector<long> key{B, long(any), long(subq), subq ? long(d.sub.size()) : 0L, pid, qdir ? sl[0] : -1L};
    auto it = std::find_if(d.graphs.begin(), d.graphs.end(), [&](const Dfly::Graph& g) { return g.key == key; });
    if (it == d.graphs.end()) {
      if (d.graphs.size() >= 16) {
        auto lru = std::min_element(d.graphs.begin(), d.graphs.end(),
                                    [](const Dfly::Graph& a, const Dfly::Graph& b) { return a.used < b.used; });
        if (lru->exec) CUDA_CHECK(cudaGraphExecDestroy(lru->exec));
        d.graphs.erase(lru);
      }
      d.graphs.push_back(Dfly::Graph{key, nullptr, ++d.gtick, false});
      work();
    } else {
      it->used = ++d.gtick;
      if (!it->made) {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
        work();
        CUDA_CHECK(cudaStreamEndCapture(s_, &g));
        CUDA_CHECK(cudaGraphInstantiate(&it->exec, g, 0));
        size_t nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
        CUDA_CHECK(cudaGraphDestroy(g));
        it->made = true;
        if ((++d.gn & (d.gn - 1)) == 0)
          qlog::info("graph", "rank%d · draft graph %ld (B %d%s): %zu nodes", c_.rank, d.gn, B, any ? ", drawn" : "",
                     nodes);
      }
      CUDA_CHECK(cudaGraphLaunch(it->exec, s_));
    }
  } else {
    work();
  }
  dfly_bf16_scope(false);
  std::vector<int> dr(size_t(kDflyLayers) * B);
  std::vector<uint16_t> hh(d.cw.empty() ? 0 : size_t(kDflyLayers) * B * kHidden);
  CUDA_CHECK(cudaMemcpyAsync(dr.data(), d.drafts, dr.size() * 4, cudaMemcpyDeviceToHost, s_));
  if (!hh.empty()) CUDA_CHECK(cudaMemcpyAsync(hh.data(), d.hp, hh.size() * 2, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (int b = 0; b < B; b++) {
    auto& v = seqs[b]->drafts;
    v.resize(kDflyLayers);
    for (int s = 0; s < kDflyLayers; s++) v[s] = dr[size_t(s) * B + b];
    auto& c = seqs[b]->conf;  // the confidence head: fp32, index order (the same on both ranks: h' is)
    c.assign(hh.empty() ? 0 : kDflyLayers, 0.f);
    for (int s = 0; s < int(c.size()); s++) {
      const uint16_t* h = hh.data() + (size_t(s) * B + b) * kHidden;
      float a = d.cb;
      for (int i = 0; i < kHidden; i++) {
        const uint32_t u = uint32_t(h[i]) << 16;
        float x;
        std::memcpy(&x, &u, 4);
        a += d.cw[i] * x;
      }
      c[s] = a;
    }
  }
  d.last_B = B;
  d.qdir_slot = qdir ? sl[0] : -1;
  d.lazy = amx;
}

void Engine::spec_draft(const std::vector<SpecSeq*>& seqs) {
  if (!dfl_) qlog::fail("dfly", "spec_draft before dfly_init");
  std::vector<SpecSeq*> go;
  for (SpecSeq* q : seqs) {
    q->drafts.clear(), q->conf.clear();
    if (hist_.at(q->slot) != q->pos) qlog::fail("dfly", "slot %d: anchor at %d, history %d", q->slot, q->pos,
                                                 hist_[q->slot]);
    if (!q->src_ok || src_pos_[q->slot] != q->pos - 1)
      qlog::fail("dfly", "slot %d: no target row produced its anchor — the drafts cannot start there", q->slot);
    if (q->pos + kDflyBlock > c_.ctx) continue;  // the block would pass the cache rows: none (vLLM's rule)
    go.push_back(q);
  }
  if (!go.empty()) dfly_forward(go);
}

// ---- first token, rounds -------------------------------------------------------------------------------------------
int Engine::spec_first(SpecSeq& q, int lrow) {
  Dfly& d = *dfl_;
  if (lrow < 0 || lrow >= last_rows_) qlog::fail("dfly", "spec_first: logits row %d of %d", lrow, last_rows_);
  q.pos = hist_.at(q.slot);
  float* row = lg_ + size_t(lrow) * kVocab;
  if (q.penal()) {
    PenSeq ps{q.pen, q.rep, q.freq, q.pres};
    const int st[2] = {0, 1};
    CUDA_CHECK(cudaMemcpyAsync(d.a_pen, &ps, sizeof ps, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.a_pst, st, 8, cudaMemcpyHostToDevice, s_));
    penalize_rows(row, kVocab, 0, kVocab, kVocab, 1, d.a_pst, nullptr, nullptr, 1, d.a_pen, s_);
  }
  const float t = q.temp, tp = q.top_p, mp = q.min_p;
  const uint64_t sd = q.seed, ct = uint64_t(q.pos);
  CUDA_CHECK(cudaMemcpyAsync(d.a_temp, &t, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_topp, &tp, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_minp, &mp, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_topk, &q.top_k, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_seed, &sd, 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_ctr, &ct, 8, cudaMemcpyHostToDevice, s_));
  sample_rows(row, 1, kVocab, d.a_temp, d.a_topk, d.a_topp, d.a_minp, d.a_seed, d.a_ctr, d.a_next, d.s_prob, s_);
  int tok = 0;
  CUDA_CHECK(cudaMemcpyAsync(&tok, d.a_next, 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  q.last = tok;
  if (patch::on(patch::draft_subhead) || patch::on(patch::draft_subq)) {  // P210 / P252: history counts for the lists
    d.sub.state(true);
    if (!d.sub.built()) d.sub.build(lm_, *comm_, c_.rank, c_.slots, s_);
    d.sub.prompt(toks_[q.slot]);
  } else {
    d.sub.state(false);
  }
  q.drafts.clear(), q.conf.clear();
  q.src_ok = src_pos_[q.slot] == q.pos - 1;
  return tok;
}

// keep[b] rows of the last verify step's sequences (rows p0[b] … p0[b] + n[b] − 1): the history, the token history,
// the draft source (row keep − 1) and — a P168 copy round of more than 13 rows that rejected some — the IndexPool tail
// rings (the step wrote its last 16 raw keys over positions the kept history still needs)
void Engine::spec_commit(const std::vector<SpecSeq*>& seqs, const std::vector<int>& p0, const std::vector<int>& n,
                         const std::vector<int>& keep) {
  Dfly& d = *dfl_;
  int r = 0;
  for (size_t b = 0; b < seqs.size(); b++) {
    const int s = seqs[b]->slot, q = p0[b] + keep[b];
    if (keep[b] < 1 || keep[b] > n[b]) qlog::fail("dfly", "commit: keep %d of %d rows", keep[b], n[b]);
    hist_[s] = q;
    toks_[s].resize(q);
    keep_source(s, r + keep[b] - 1, r + keep[b] - 1, q - 1);
    if (kt_keep_ && keep[b] < n[b] && n[b] > kIdxRing - 3) {
      const size_t tb = size_t(kIdxRing) * kIdxDim;
      for (size_t dd = 0; dd < ic_.size(); dd++)
        for (int p = std::max(0, q - kIdxRing); p < q; p++) {
          const bf16* src = p >= p0[b] ? kt_st_ + (size_t(dd) * c_.logit_rows + (p - p0[b])) * kIdxDim
                                       : d.tail_snap + dd * tb + size_t(p % kIdxRing) * kIdxDim;
          CUDA_CHECK(cudaMemcpyAsync(ic_[dd].tail + size_t(s) * tb + size_t(p % kIdxRing) * kIdxDim, src, kIdxDim * 2,
                                     cudaMemcpyDeviceToDevice, s_));
        }
    }
    r += n[b];
  }
}

std::vector<std::vector<int>> Engine::spec_round(const std::vector<SpecSeq*>& seqs, bool draft_next) {
  if (!dfl_) qlog::fail("dfly", "spec_round before dfly_init");
  Dfly& d = *dfl_;
  const int B = int(seqs.size());
  if (B < 1 || B > c_.slots) qlog::fail("dfly", "spec_round: %d sequences", B);
  std::vector<int> ids, pos, slot, ss{0}, qst{0}, dr, kv(B), p0(B), nr(B);
  std::vector<float> tmp, tpp, mpp;
  std::vector<int> tpk;
  std::vector<uint64_t> sd, ct;
  std::vector<PenSeq> pen(B);
  std::vector<long> end(B);
  bool sampled = false, penal = false, anyq = false;
  const bool gon = patch::on(patch::draft_gate);
  const float gate = gon ? dfly_gate() : 0.f;
  std::vector<char> qp(B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    if (hist_.at(q.slot) != q.pos) qlog::fail("dfly", "slot %d: last at %d, history %d", q.slot, q.pos, hist_[q.slot]);
    int k = q.src_ok ? int(q.drafts.size()) : 0;
    // P250: drafts drawn from q are verified with that q — all of them: a verify length chosen from their content (the
    // server's cap at a drafted end token) would bias them; the cap then cuts the emitted tokens only (below), which is
    // lossless (a cut at a drafted end token only bites after that token was emitted). Drawn with other parameters
    // than the round's (a changed sequence): none verified.
    const Dfly::QDraw& w = d.qd[q.slot];
    qp[b] = k > 0 && w.prob;
    if (qp[b] && !(w.t == q.temp && w.tp == q.top_p && w.mp == q.min_p && w.tk == q.top_k)) k = 0, qp[b] = false;
    anyq |= bool(qp[b]);
    if (q.cap > 0 && !qp[b]) k = std::min(k, q.cap - 1);
    // P253 draft_gate: draft s verified only while Π_{j≤s} σ(conf_j) ≥ the gate. conf_j is the head on h'_j, which
    // depends on the drafts before j only — the choice for d_s never looks at d_s (a stopping time of the drafts), so
    // it stays exact for drawn drafts (P016 too: P(τ ≥ i | x_1…i) = c_i whatever follows). Host fp32 on the same
    // confidences: both ranks the same k.
    if (gon && k > 0 && q.conf.size() >= size_t(k)) {
      float pr = 1.f;
      int g = 0;
      while (g < k && (pr *= 1.f / (1.f + std::exp(-q.conf[g]))) >= gate) g++;
      k = g;
    }
    kv[b] = k, p0[b] = q.pos, nr[b] = k + 1;
    for (int j = 0; j <= k; j++) ids.push_back(j ? q.drafts[j - 1] : q.last), pos.push_back(q.pos + j);
    for (int j = 0; j < k; j++) dr.push_back(q.drafts[j]);
    slot.push_back(q.slot);
    ss.push_back(int(ids.size()));
    qst.push_back(int(dr.size()));
    end[b] = q.pos + k + 1;
    tmp.push_back(q.temp), tpp.push_back(q.top_p), mpp.push_back(q.min_p), tpk.push_back(q.top_k);
    sd.push_back(q.seed), ct.push_back(uint64_t(q.pos));
    pen[b] = PenSeq{q.penal() ? q.pen : PenSeen{nullptr, nullptr, nullptr}, q.rep, q.freq, q.pres};
    sampled |= q.temp > 0.f;
    penal |= q.penal();
  }
  const int M = int(ids.size()), ND = int(dr.size());
  if (M > c_.logit_rows) qlog::fail("dfly", "verify of %d rows > logit_rows %d", M, c_.logit_rows);
  kv_ensure(slot, end);  // (KvFull: the round did not happen)
  CUDA_CHECK(cudaEventRecord(d.ev[0], s_));
  if (penal) {  // the round's `last` counts as generated before its rows are penalised
    std::vector<int> lasts(B);
    for (int b = 0; b < B; b++) lasts[b] = seqs[b]->last;
    CUDA_CHECK(cudaMemcpyAsync(d.a_pen, pen.data(), B * sizeof(PenSeq), cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.a_next, lasts.data(), B * 4, cudaMemcpyHostToDevice, s_));
    penalty_add(d.a_pen, B, nullptr, nullptr, nullptr, d.a_next, kVocab, s_);
  }
  verify_ = true;
  try {
    step(ids, pos, slot, ss, true);
  } catch (...) {
    verify_ = false;
    throw;
  }
  verify_ = false;
  verified_ = kv;  // (iface 1 spec_verified: the drafts each sequence verified — caps, P250, P253 applied)
  CUDA_CHECK(cudaEventRecord(d.ev[1], s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_pst, ss.data(), (B + 1) * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_qst, qst.data(), (B + 1) * 4, cudaMemcpyHostToDevice, s_));
  if (ND) CUDA_CHECK(cudaMemcpyAsync(d.a_dr, dr.data(), ND * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_temp, tmp.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_topp, tpp.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_minp, mpp.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_topk, tpk.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_ctr, ct.data(), B * 8, cudaMemcpyHostToDevice, s_));
  if (penal) penalize_rows(lg_, kVocab, 0, kVocab, kVocab, M, d.a_pst, d.a_qst, d.a_dr, B, d.a_pen, s_);
  const float* qrows = d.q;
  if (sampled && ND && !anyq) {
    onehot_rows(d.q, kVocab, d.a_dr, ND, s_);  // greedy drafts: q one-hot at the draft
  } else if (sampled && ND) {  // P250: the drawn drafts' own rows (one sequence: in place), one-hot for greedy drafts
    const size_t QB = size_t(kDflyLayers) * kVocab;
    if (B == 1) qrows = d.qs + size_t(seqs[0]->slot) * QB;
    else
      for (int b = 0; b < B; b++) {
        if (!kv[b]) continue;
        float* dst = d.q + size_t(qst[b]) * kVocab;
        if (qp[b])
          CUDA_CHECK(cudaMemcpyAsync(dst, d.qs + size_t(seqs[b]->slot) * QB, size_t(kv[b]) * kVocab * 4,
                                     cudaMemcpyDeviceToDevice, s_));
        else
          onehot_rows(dst, kVocab, d.a_dr + qst[b], kv[b], s_);
      }
  }
  // (P250: q_min_p = the sequences' min_p, the drafts' draws; a one-hot row stays itself under any truncation)
  spec_accept(lg_, d.a_pst, qrows, d.a_qst, d.a_dr, B, kVocab, d.a_temp, d.a_topk, d.a_topp, d.a_minp,
              anyq ? d.a_minp : nullptr, d.a_seed, d.a_ctr, d.a_nacc, d.a_next, s_);
  std::vector<int> nacc(B), next(B);
  CUDA_CHECK(cudaMemcpyAsync(nacc.data(), d.a_nacc, B * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaMemcpyAsync(next.data(), d.a_next, B * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaEventRecord(d.ev[2], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  std::vector<std::vector<int>> out(B);
  std::vector<int> keep(B), ntok(B);
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    if (nacc[b] < 0 || nacc[b] > kv[b]) qlog::fail("dfly", "spec_accept: n_acc %d of %d drafts", nacc[b], kv[b]);
    std::vector<int> t(q.drafts.begin(), q.drafts.begin() + nacc[b]);
    t.push_back(next[b]);
    const int kp = q.cap > 0 ? std::min<int>(q.cap, int(t.size())) : int(t.size());
    t.resize(kp);
    keep[b] = kp, ntok[b] = kp - 1;
    out[b] = t;
    d.stats.verified += kv[b], d.stats.accepted += nacc[b], d.stats.emitted += kp;
  }
  if (patch::on(patch::draft_subhead) || patch::on(patch::draft_subq))
    for (const auto& t : out) d.sub.emitted(t);  // P210 / P252
  spec_commit(seqs, p0, nr, keep);
  if (penal) {  // the kept drafts count now; the last emitted token counts with its round
    CUDA_CHECK(cudaMemcpyAsync(d.a_ntok, ntok.data(), B * 4, cudaMemcpyHostToDevice, s_));
    penalty_add(d.a_pen, B, d.a_dr, d.a_qst, d.a_ntok, nullptr, kVocab, s_);
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    q.pos += keep[b];
    q.last = out[b].back();
    q.drafts.clear(), q.conf.clear();
    q.src_ok = true;
  }
  CUDA_CHECK(cudaEventRecord(d.ev[3], s_));
  if (draft_next) spec_draft(seqs);
  CUDA_CHECK(cudaEventRecord(d.ev[4], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  float ms[4];
  for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventElapsedTime(&ms[i], d.ev[i], d.ev[i + 1]));
  d.stats.ms_verify += ms[0], d.stats.ms_accept += ms[1], d.stats.ms_commit += ms[2], d.stats.ms_draft += ms[3];
  d.stats.rounds++, d.stats.seqs += B, d.stats.rows += M;
  return out;
}

const float* Engine::spec_logits(int* rows) const {
  if (rows) *rows = last_rows_;
  return lg_;
}
const float* Engine::draft_logits(int* rows) const {
  if (rows) *rows = dfl_ ? kDflyLayers * dfl_->last_B : 0;
  if (dfl_ && dfl_->qdir_slot >= 0) return dfl_->qs + size_t(dfl_->qdir_slot) * kDflyLayers * kVocab;  // (P391)
  if (dfl_ && dfl_->lazy) {  // P394: the halves gathered now (tests: both ranks call this; a collective)
    Dfly& d = *dfl_;
    const AgPiece pc{d.lgh5, d.dlg, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                     kVocabHalf * 4};
    comm_->all_gather_rows(&pc, 1, kDflyLayers * d.last_B, s_);
    CUDA_CHECK(cudaStreamSynchronize(s_));
    d.lazy = false;
  }
  return dfl_ ? dfl_->dlg : nullptr;
}
SpecStats Engine::spec_stats(bool reset) {
  if (!dfl_) return SpecStats{};
  SpecStats s = dfl_->stats;
  if (dfl_->sub.built() && reset && s.rounds) qlog::ok("dhead", "%s", dfl_->sub.stats(true).c_str());  // P210
  if (reset) dfl_->stats = SpecStats{};
  return s;
}

// ---- P168 copy_draft: copy rounds (server/copy_draft.py) -------------------------------------------------------------
// One sequence's round whose drafts are the caller's c_1 … c_k: one target step over [last, c_1 … c_k], every row drawn
// as plain decoding draws that position (sample_rows, the drawn token's position as the Philox counter, penalties with
// the row's copied tokens before it as extras), c_i kept while row i − 1's draw equals it — the tokens of plain
// decoding itself. Then the DFly drafts (draft_next) unless the copy goes on (every c_i kept and next == follow ≥ 0).
std::vector<int> Engine::spec_copy(SpecSeq& q, const std::vector<int>& copy, int follow, bool draft_next) {
  if (!dfl_) qlog::fail("dfly", "spec_copy before dfly_init");
  Dfly& d = *dfl_;
  const int k = int(copy.size()), M = k + 1;
  if (!patch::on(patch::copy_draft)) qlog::fail("dfly", "spec_copy with P168 copy_draft off");
  if (k < 1 || M > c_.logit_rows || k > kPenMaxX)
    qlog::fail("dfly", "spec_copy: %d copied tokens (1 … %d)", k, std::min(c_.logit_rows - 1, kPenMaxX));
  if (q.cap > 0 && k > q.cap - 1) qlog::fail("dfly", "spec_copy: %d copied tokens, cap %d", k, q.cap);
  if (hist_.at(q.slot) != q.pos) qlog::fail("dfly", "slot %d: last at %d, history %d", q.slot, q.pos, hist_[q.slot]);
  std::vector<int> ids(M), pos(M);
  ids[0] = q.last;
  for (int i = 0; i < M; i++) pos[i] = q.pos + i;
  for (int i = 0; i < k; i++) ids[i + 1] = copy[i];
  kv_ensure({q.slot}, {long(q.pos) + M});  // (KvFull: the round did not happen)
  verified_.assign(1, k);
  CUDA_CHECK(cudaEventRecord(d.ev[0], s_));
  const bool pen = q.penal();
  if (pen) {
    const PenSeq ps{q.pen, q.rep, q.freq, q.pres};
    CUDA_CHECK(cudaMemcpyAsync(d.a_pen, &ps, sizeof ps, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.a_next, &q.last, 4, cudaMemcpyHostToDevice, s_));
    penalty_add(d.a_pen, 1, nullptr, nullptr, nullptr, d.a_next, kVocab, s_);
  }
  const bool longc = M > kIdxRing - 3;  // (rejected rows could overwrite tail-ring keys the kept history needs)
  if (longc) {
    const size_t tb = size_t(kIdxRing) * kIdxDim;
    for (size_t dd = 0; dd < ic_.size(); dd++)
      CUDA_CHECK(cudaMemcpyAsync(d.tail_snap + dd * tb, ic_[dd].tail + size_t(q.slot) * tb, tb * 2,
                                 cudaMemcpyDeviceToDevice, s_));
  }
  verify_ = true, kt_keep_ = longc;
  try {
    step(ids, pos, {q.slot}, {0, M}, true);
  } catch (...) {
    verify_ = kt_keep_ = false;
    throw;
  }
  verify_ = false;
  CUDA_CHECK(cudaEventRecord(d.ev[1], s_));
  std::vector<float> tmp(M, q.temp), tpp(M, q.top_p), mpp(M, q.min_p);
  std::vector<int> tpk(M, q.top_k), drawn(M);
  std::vector<uint64_t> sd(M, q.seed), ct(M);
  for (int i = 0; i < M; i++) ct[i] = uint64_t(q.pos) + 1 + i;  // row i draws position q.pos + 1 + i
  CUDA_CHECK(cudaMemcpyAsync(d.a_temp, tmp.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_topp, tpp.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_minp, mpp.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_topk, tpk.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_seed, sd.data(), M * 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.a_ctr, ct.data(), M * 8, cudaMemcpyHostToDevice, s_));
  if (pen) {
    const int st[2] = {0, M}, qst[2] = {0, k};
    CUDA_CHECK(cudaMemcpyAsync(d.a_pst, st, 8, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.a_qst, qst, 8, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.a_dr, copy.data(), k * 4, cudaMemcpyHostToDevice, s_));
    penalize_rows(lg_, kVocab, 0, kVocab, kVocab, M, d.a_pst, d.a_qst, d.a_dr, 1, d.a_pen, s_);
  }
  sample_rows(lg_, M, kVocab, d.a_temp, d.a_topk, d.a_topp, d.a_minp, d.a_seed, d.a_ctr, d.a_next, d.s_prob, s_);
  CUDA_CHECK(cudaMemcpyAsync(drawn.data(), d.a_next, M * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaEventRecord(d.ev[2], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  int nacc = 0;
  while (nacc < k && drawn[nacc] == copy[nacc]) nacc++;
  std::vector<int> t(copy.begin(), copy.begin() + nacc);
  t.push_back(drawn[nacc]);
  const int kp = q.cap > 0 ? std::min<int>(q.cap, int(t.size())) : int(t.size());
  t.resize(kp);
  d.stats.verified += k, d.stats.accepted += nacc, d.stats.emitted += kp;
  if (patch::on(patch::draft_subhead) || patch::on(patch::draft_subq)) d.sub.emitted(t);  // P210 / P252
  spec_commit({&q}, {q.pos}, {M}, {kp});
  kt_keep_ = false;
  if (pen && kp > 1) {
    const int nt = kp - 1;
    CUDA_CHECK(cudaMemcpyAsync(d.a_ntok, &nt, 4, cudaMemcpyHostToDevice, s_));
    penalty_add(d.a_pen, 1, d.a_dr, d.a_qst, d.a_ntok, nullptr, kVocab, s_);
  }
  q.pos += kp;
  q.last = t.back();
  q.drafts.clear(), q.conf.clear();
  q.src_ok = true;
  CUDA_CHECK(cudaEventRecord(d.ev[3], s_));
  const bool on = follow >= 0 && nacc == k && kp == M && t.back() == follow;  // the copy goes on: no drafts
  if (draft_next && !on) spec_draft({&q});
  CUDA_CHECK(cudaEventRecord(d.ev[4], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  float ms[4];
  for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventElapsedTime(&ms[i], d.ev[i], d.ev[i + 1]));
  d.stats.ms_verify += ms[0], d.stats.ms_accept += ms[1], d.stats.ms_commit += ms[2], d.stats.ms_draft += ms[3];
  d.stats.rounds++, d.stats.seqs += 1, d.stats.rows += M;
  return t;
}

}  // namespace hy4
