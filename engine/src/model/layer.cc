// layer.cc — the Hy4 flash op table on core/program: per layer kind the kernel calls in forward order (docs/model.md;
// the eager plan is the forward), each with what it reads and writes, its row rule, the collective after it and the
// weights it reads. The derived plans move these calls only (core/program.h) — decode / verify: side streams (each
// side op gated by its patch: P754 attn_side, P755 shared_side, P756 engram_early, P757 route_side, P759 dec_side; the
// streams as hinted: 1 attention pieces and the shared expert, 2 the router, 3 P759, 4 the Engram lookups), P350
// prefetch windows (0 FFN all-reduce, 1 attention o all-reduce, 2 DSA candidates, 3 DSA partials), P383 graph parts;
// one prefill sequence: P260 lanes + P261 sequence parallel (q_a ‖ kv_a, router, latent down) — so each is bitwise the
// eager plan.
//
// Kinds: dsa / swa attention × dense / moe FFN, with or without the Engram update at the layer's start (1, 11, 21, 31;
// its lookups + all-reduce `hoist`ed in a prefill chunk's lanes under the previous FFN front).
// pre: embed + Engram hashes. post: hc_head → model.norm → lm_head (the logit rows) and the vocabulary halves' gather.
// A lane (PCtx::lane ≥ 0) is a sub-step of one prefill sequence: rows r0 … r0 + n − 1 with lane-relative AttnRows
// (step()) and its own IdxSeq (d_lseq_); row-wise calls only offset their rows.
#include <cstring>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace hy4 {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;  // (sequence parallel only where named: P261's projections)
  return o;
}
void mat(const Exl3Mat& m, std::vector<L2Range>& v) {
  if (m.trellis) v.push_back(L2Range{m.trellis, size_t(m.in) * m.out * m.K / 8});
}
void fn(const IhcW& w, std::vector<L2Range>& v) { v.push_back(L2Range{w.fn, size_t(w.nm) * kHcDim * 4}); }
// a launch the side streams' joins treat as a programmatic dependent (cut before it: P1300 EXL3, P380 attention /
// IndexPool, P2411 iHC, P077 collectives)
std::function<bool(int)> pdl() { return [](int) { return true; }; }
POp side(POp o, int stream, patch::Id gate) {
  o.side = true, o.stream = stream, o.gate = gate;
  return o;
}
// all-gather of a flat block of `bytes` a rank (as rows of ≤ 1 MiB), asynchronous: its ticket — the DSA candidates' and
// partials' gathers below. Hy4's own copy of core/lanes' ag_flat_async (Hy4 was its one user; it leaves the common
// frame), the same piece and call: the same bytes
int flat_gather_async(Comm& c, const void* send, void* recv, size_t bytes, cudaStream_t s) {
  size_t w = bytes;
  int m = 1;
  while (w > (size_t(1) << 20) && w % 32 == 0) w /= 2, m *= 2;
  const AgPiece q{send, recv, (long long)w, (long long)w, 0, (long long)bytes, int(w)};
  return c.all_gather_rows_async(&q, 1, m, s);
}
}  // namespace

void Engine::build_program() {
  Bufs& b = b_;
  Program& p = prog_;
  const long H2 = long(kHidden) * 2;
  // ---- buffers ([max_rows] rows; the head's logit rows, the hashes and the caches whole)
  b.R = p.buf("R", R_, long(kHcDim) * 2), b.INP = p.buf("INP", inp_, H2), b.AOUT = p.buf("AOUT", aout_, H2);
  b.FOUT = p.buf("FOUT", fout_, H2), b.ZB = p.buf("ZB", zb_, H2), b.PA = p.buf("PA", post_a_, 16);
  b.PF = p.buf("PF", post_f_, 16), b.CQR = p.buf("CQR", cqr_, kQLora * 2), b.KVR = p.buf("KVR", kvr_, 640 * 2);
  b.CQ = p.buf("CQ", cq_, kQLora * 2), b.KROW = p.buf("KROW", krow_, kKvRow * 2);
  b.Q = p.buf("Q", q_, 32 * kQkDim * 2), b.Q576 = p.buf("Q576", q576_, 32 * kKvRow * 2);
  b.O = p.buf("O", o_, 32 * kKvLora * 2), b.G = p.buf("G", g_, 32 * kVDim * 2), b.Y = p.buf("Y", y_, 32 * kVDim * 2);
  b.KT = p.buf("KT", kt_, kIdxDim * 2), b.HW = p.buf("HW", hw_, kIdxHeads * 2);
  b.QI = p.buf("QI", qi_, kIdxHeads * kIdxDim * 2), b.Q8 = p.buf("Q8", q8_, kIdxHeads * kIdxDim);
  b.WQ = p.buf("WQ", wq_, kIdxHeads * 4), b.CAND = p.buf("CAND", cand_, kIdxList * sizeof(IdxCand));
  b.CAND2 = p.buf("CAND2", cand2_, 2 * kIdxList * sizeof(IdxCand)), b.IDX = p.buf("IDX", d_idx_, kIdxTop * 4);
  b.PART = p.buf("PART", part_, 2L * kAttnSlab * 4), b.RECV = p.buf("RECV", recv_, 2L * kAttnSlab * 4);
  b.HASH = p.buf("HASH", d_hash_, 0), b.EP = p.buf("EP", nullptr, long(kEngramProjN) * 2, false, true);
  b.MIDS = p.buf("MIDS", d_mids_, kTopK * 4), b.MW = p.buf("MW", mw_, kTopK * 4), b.XL = p.buf("XL", xl_, kLatent * 2);
  b.YL = p.buf("YL", yl_, kLatent * 2), b.Z32 = p.buf("Z32", z32_, kHidden * 4);
  b.A1 = p.buf("A1", a1_, kDenseInter / 2 * 2), b.HEAD = p.buf("HEAD", lg_, 0);
  b.MLA = p.buf("mla", nullptr, 0, true, true), b.IDXC = p.buf("idxc", nullptr, 0, true, true);
  // the SWA ring: a decode-path step writes its rows (SWAN) where the core does not read (SWAO: the older rows) —
  // 511 + M ≤ ring_ (M ≤ logit_rows); larger steps run the store after the core (the eager order)
  b.SWAN = p.buf("swa.new", nullptr, 0, true, true), b.SWAO = p.buf("swa.old", nullptr, 0, true, true);

  // ---- step-time views
  auto W = [this](const PCtx& c) -> Layer& { return *L_[c.layer]; };
  auto iseq = [this](const PCtx& c) { return c.lane >= 0 ? d_lseq_ + c.lane : d_iseq_; };
  auto nseq = [this](const PCtx& c) { return c.lane >= 0 ? 1 : B_; };
  auto taps = [this](const PCtx& c) { return !taps_.empty() && c.lane < 0; };
  auto cache = [this](const PCtx& c) {
    const int L = c.layer;
    return is_dsa(L) ? AttnCache{dkv_[dsa_of_[L]], drows_, 0, 2, c_.rank} : AttnCache{skv_[swa_of_[L]], ring_, ring_, 1, 0};
  };
  auto ho = [](const PCtx& c) { return is_dsa(c.layer) ? 16 : 32; };  // heads this rank keeps for W_UV · gate · o
  auto dbg = [this](const PCtx& c, const char* n, const void* src, int w) { dbg_keep(c.layer, n, src, w, c.s); };

  // ---- the attention side's iHC pre (the previous FFN's post; P2412: its output norm folded in)
  auto ihc_attn = [&] {
    POp o = op("ihc.attn", {b.R, b.FOUT, b.PF, b.ZB}, {b.R, b.PA, b.INP, b.FOUT}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Layer& l = W(c);
      const int L = c.layer;
      bf16* R = R_ + size_t(c.r0) * kHcDim;
      float *pf = post_f_ + size_t(c.r0) * 4, *pa = post_a_ + size_t(c.r0) * 4;
      bf16* inp = inp_ + size_t(c.r0) * kHidden;
      if (l.engram >= 0) {
        ihc_pre(l.ha, R, nullptr, nullptr, c.n, ihc_ws_, pa, inp, c.s);
      } else if (L > 0 && dn_) {
        ihc_pre_norm(l.ha, R, zb_ + size_t(c.r0) * kHidden, L_[L - 1]->f.norm, fout_ + size_t(c.r0) * kHidden, pf, c.n,
                     ihc_ws_, pa, inp, c.s);
      } else {
        ihc_pre(l.ha, R, L ? fout_ + size_t(c.r0) * kHidden : nullptr, pf, c.n, ihc_ws_, pa, inp, c.s);
        if (taps(c) && L > 0) tap(tap_r_ + size_t(L - 1) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
      }
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { fn(L_[L]->ha, v); };
    o.pdl = pdl();
    return o;
  };
  // ---- Engram (layers 1, 11, 21, 31): the previous FFN's post, the lookups + projection (the hashes only: P756 early
  // on side stream 4 from the step start) and their all-reduce (prefill lanes: hoisted under the previous FFN front),
  // the update
  auto engram_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("ihc.post", {b.R, b.FOUT, b.PF}, {b.R}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        ihc_post(R_ + size_t(c.r0) * kHcDim, fout_ + size_t(c.r0) * kHidden, post_f_ + size_t(c.r0) * 4, c.n, c.s);
        if (taps(c)) tap(tap_r_ + size_t(c.layer - 1) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("engram.lookup", {b.HASH}, {b.EP}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        const int e = W(c).engram;
        EngramL& E = *eng_[e];
        bf16* x = ex_ + size_t(c.r0) * kEngramRankK;
        engram_lookup(E.tab, E.head_norm, d_hash_ + (size_t(e) * M_ + c.r0) * 16, c_.rank, c.n, x, nullptr, c.s);
        engram_proj(E.proj, x, c.n, ep_of(e) + size_t(c.r0) * kEngramProjN, c.s);
      };
      o.early = true, o.hoist = true;
      v.push_back(side(o, 4, patch::engram_early));
    }
    {
      POp o = op("engram.ar", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.EP}, o.coll.writes = {b.EP}, o.coll.window = 0;
      o.coll.custom = [=](const PCtx& c, PComm&, bool async) {
        bf16* ep = ep_of(W(c).engram) + size_t(c.r0) * kEngramProjN;
        if (async) return comm_->all_reduce_bf16_async(ep, size_t(c.n) * kEngramProjN, c.s);
        comm_->all_reduce_bf16(ep, size_t(c.n) * kEngramProjN, c.s);
        return -1;
      };
      o.pdl = pdl();
      o.hoist = true;
      v.push_back(o);
    }
    {
      POp o = op("engram.update", {b.R, b.EP, b.HASH}, {b.R}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        const int e = W(c).engram;
        engram_update(eng_[e]->gate, R_ + size_t(c.r0) * kHcDim, ep_of(e) + size_t(c.r0) * kEngramProjN,
                      d_hash_ + (size_t(e) * M_ + c.r0) * 16, c.n, c.s);
        if (taps(c)) tap(tap_e_ + size_t(e) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
      };
      v.push_back(o);
    }
  };

  // ---- attention, both kinds: q_a ‖ kv_a (P1305 one launch), the prep (norms, rope, DSA: this rank's keys stored)
  auto front_ops = [&](std::vector<POp>& v, bool dsa) {
    {
      POp o = op("attn.qkva", {b.INP}, {b.CQR, b.KVR}, Rows::kRep);
      o.sp = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const bf16* x = inp_ + size_t(c.r0) * kHidden;
        bf16 *cqr = cqr_ + size_t(c.r0) * kQLora, *kvr = kvr_ + size_t(c.r0) * 640;
        if (!exl3_linear2(a.qa, a.kva, x, c.n, kHidden, cqr, kvr, c.s, ws(c.sid))) {
          exl3_linear(a.qa, x, c.n, kHidden, cqr, c.s, ws(c.sid));
          exl3_linear(a.kva, x, c.n, kHidden, kvr, c.s, ws(c.sid));
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.qa, v), mat(L_[L]->a.kva, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      std::vector<int> wr{b.CQ, b.KROW};
      if (dsa) wr.push_back(b.MLA);
      POp o = op("attn.prep", {b.CQR, b.KVR}, wr, Rows::kRep);
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        attn_prep(cqr_ + size_t(c.r0) * kQLora, kQLora, a.qan, cq_ + size_t(c.r0) * kQLora, kQLora,
                  kvr_ + size_t(c.r0) * 640, 640, a.kvan, d_arow_ + c.r0, c.n, a.dsa ? kDsaTheta : kSwaTheta, cache(c),
                  krow_ + size_t(c.r0) * kKvRow, c.s);
        if (a.dsa) {
          dbg(c, "inp", inp_, kHidden * 2), dbg(c, "cqr", cqr_, kQLora * 2), dbg(c, "cq", cq_, kQLora * 2);
          dbg(c, "kvr", kvr_, 640 * 2), dbg(c, "krow", krow_, kKvRow * 2);
        }
      };
      o.pdl = pdl();
      v.push_back(o);
    }
  };
  // q_b + the absorption of W_UK: the query in the latent space
  auto q_op = [&](const char* n) {
    POp o = op(n, {b.CQ}, {b.Q, b.Q576}, Rows::kHeads);
    o.run = [=](const PCtx& c) {
      AttnW& a = W(c).a;
      bf16* q = q_ + size_t(c.r0) * a.qb.out;
      exl3_linear(a.qb, cq_ + size_t(c.r0) * kQLora, c.n, kQLora, q, c.s, ws(c.sid));
      attn_q_absorb(q, a.uk, d_arow_ + c.r0, c.n, a.dsa ? kDsaTheta : kSwaTheta, q576_ + size_t(c.r0) * 32 * kKvRow, c.s);
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.qb, v); };
    o.pdl = pdl();
    return o;
  };
  // the gate projection (the layer input only)
  auto gate_op = [&](std::vector<int> rd) {
    POp o = op("attn.gate", rd, {b.G}, Rows::kHeads);
    o.run = [=](const PCtx& c) {
      AttnW& a = W(c).a;
      exl3_linear(a.gate, inp_ + size_t(c.r0) * kHidden, c.n, kHidden, g_ + size_t(c.r0) * a.gate.out, c.s, ws(c.sid));
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.gate, v); };
    o.pdl = pdl();
    return side(o, 1, patch::attn_side);
  };
  // W_UV · gate, o_proj (this rank's heads: a partial) → all-reduce, post_proj_norm (P2412: left to the iHC pre)
  auto back_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("attn.out", {b.O, b.G}, {b.Y}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const int h = ho(c);
        attn_out(o_ + size_t(c.r0) * h * kKvLora, a.uv, g_ + size_t(c.r0) * a.gate.out, h * kVDim, c.n,
                 y_ + size_t(c.r0) * h * kVDim, h * kVDim, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const AttnWkvb& u = L_[L]->a.uv;
        const size_t n = size_t(u.heads) * kVDim * kKvLora * 2;
        v.push_back(L2Range{u.uv_hi, n});
        if (u.uv_lo) v.push_back(L2Range{u.uv_lo, n});
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("attn.o", {b.Y}, {b.ZB}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const int h = ho(c);
        exl3_linear(a.o, y_ + size_t(c.r0) * h * kVDim, c.n, h * kVDim, zb_ + size_t(c.r0) * kHidden, c.s, ws(c.sid));
        if (a.dsa) {
          dbg(c, "o", o_, 16 * kKvLora * 2), dbg(c, "g", g_, 16 * kVDim * 2), dbg(c, "y", y_, 16 * kVDim * 2);
          dbg(c, "zpart", zb_, kHidden * 2);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.o, v); };
      o.pdl = pdl();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.ZB, o.coll.window = 1;
      v.push_back(o);
    }
    {
      POp o = op("attn.norm", {b.ZB}, {b.AOUT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (W(c).a.dsa) dbg(c, "z", zb_, kHidden * 2);
        if (!dn_)
          rmsnorm(zb_ + size_t(c.r0) * kHidden, nullptr, W(c).a.ppn, c.n, kHidden, kEps, aout_ + size_t(c.r0) * kHidden,
                  nullptr, c.s);
        if (taps(c)) tap(tap_a_ + size_t(c.layer) * taps_.size() * kHidden, aout_, kHidden * 2, kHidden * 2, c.s);
        dbg(c, "aout", aout_, kHidden * 2);
      };
      v.push_back(o);
    }
  };
  auto swa_ops = [&](std::vector<POp>& v) {
    front_ops(v, false);
    v.push_back(q_op("swa.q"));
    {
      POp o = op("swa.core", {b.Q576, b.KROW, b.SWAO}, {b.O}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        attn_core(q576_ + size_t(c.r0) * 32 * kKvRow, 32, 0, 32, a.sink, nullptr, 0, krow_ + size_t(c.r0) * kKvRow,
                  d_arow_ + c.r0, c.n, cache(c), o_ + size_t(c.r0) * 32 * kKvLora, nullptr, nullptr, aws_, c.s,
                  exact_p());
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // P759: the step rows into the ring beside q_b … the core (they read the step rows from krow_)
      POp o = op("swa.ring", {b.KROW}, {b.SWAN}, Rows::kRep);
      o.run = [=](const PCtx& c) { attn_ring_store(krow_ + size_t(c.r0) * kKvRow, d_arow_ + c.r0, c.n, cache(c), c.s); };
      o.pdl = pdl();
      v.push_back(side(o, 3, patch::dec_side));
    }
    v.push_back(gate_op({b.INP}));
    back_ops(v);
  };
  auto dsa_ops = [&](std::vector<POp>& v) {
    front_ops(v, true);
    {  // P759: the IndexPool token keys + head weights (the layer input only) and the pool, beside q_a … the prep
      POp o = op("idx.proj", {b.INP, b.IDXC}, {b.KT, b.HW, b.IDXC}, Rows::kRep);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const int d = dsa_of_[c.layer];
        bf16* kt = kt_ + size_t(c.r0) * kIdxDim;
        idx_proj(inp_ + size_t(c.r0) * kHidden, c.n, a.idx, idx_y_ + size_t(c.r0) * kIdxProjN, kt,
                 hw_ + size_t(c.r0) * kIdxHeads, c.s);
        idx_pool(kt, iseq(c), nseq(c), c.n, a.idx, ic_[d], c.s);
        if (kt_keep_)  // P168 long copy rounds: the step's raw keys kept (spec_commit)
          CUDA_CHECK(cudaMemcpyAsync(kt_st_ + (size_t(d) * c_.logit_rows + c.r0) * kIdxDim, kt, size_t(c.n) * kIdxDim * 2,
                                     cudaMemcpyDeviceToDevice, c.s));
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        v.push_back(L2Range{L_[L]->a.idx.proj_nk, size_t(kHidden) * kIdxProjN * 2});
      };
      o.pdl = pdl();
      v.push_back(side(o, 3, patch::dec_side));
    }
    {
      POp o = op("idx.iq", {b.CQ}, {b.QI}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        exl3_linear(W(c).a.iq, cq_ + size_t(c.r0) * kQLora, c.n, kQLora, qi_ + size_t(c.r0) * kIdxHeads * kIdxDim, c.s,
                    ws(c.sid));
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.iq, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("idx.query", {b.QI, b.HW}, {b.Q8, b.WQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        idx_query(qi_ + size_t(c.r0) * kIdxHeads * kIdxDim, hw_ + size_t(c.r0) * kIdxHeads, iseq(c), nseq(c), c.n,
                  W(c).a.idx, q8_ + size_t(c.r0) * kIdxHeads * kIdxDim, wq_ + size_t(c.r0) * kIdxHeads, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // this rank's groups' best 511 → both ranks' candidates
      POp o = op("idx.select", {b.Q8, b.WQ, b.IDXC}, {b.CAND}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        idx_select(q8_ + size_t(c.r0) * kIdxHeads * kIdxDim, wq_ + size_t(c.r0) * kIdxHeads, iseq(c), nseq(c), c.n,
                   maxpos_, ic_[dsa_of_[c.layer]], cand_ + size_t(c.r0) * kIdxList, iws_, iws_bytes_, c.s);
      };
      o.pdl = pdl();
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.CAND}, o.coll.writes = {b.CAND2}, o.coll.window = 2;
      o.coll.custom = [this](const PCtx& c, PComm&, bool async) {
        IdxCand *s = cand_ + size_t(c.r0) * kIdxList, *r = cand2_ + size_t(2) * c.r0 * kIdxList;
        if (async) return flat_gather_async(*comm_, s, r, size_t(c.n) * kIdxList * sizeof(IdxCand), c.s);
        comm_->all_gather_f32(reinterpret_cast<float*>(s), reinterpret_cast<float*>(r), size_t(c.n) * kIdxList * 2, c.s);
        return -1;
      };
      v.push_back(o);
    }
    {  // the same global list on both ranks; DFly target layers keep the stashed rows' lists (keep_source)
      POp o = op("idx.merge", {b.CAND2}, {b.IDX}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        const int d = dsa_of_[c.layer], k = dfly_k(c.layer);
        idx_merge(cand2_ + size_t(2) * c.r0 * kIdxList, 2, iseq(c), nseq(c), c.n, d_idx_ + size_t(c.r0) * kIdxTop, c.s);
        if (taps(c)) tap(tap_sel_ + size_t(d) * taps_.size() * kIdxTop, d_idx_, kIdxTop * 4, kIdxTop * 4, c.s);
        if (k >= 0 && n_st_ && c.r0 + c.n == M_)  // (lanes: the stashed row is the chunk's last, in the last lane)
          gather_rows(d_idx_, kIdxTop * 4, d_st_, n_st_, sel_st_ + size_t(k) * c_.logit_rows * kIdxTop, kIdxTop * 4,
                      kIdxTop * 4, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    v.push_back(side(q_op("dsa.q"), 1, patch::attn_side));
    {  // all 32 heads over this rank's positions → fp32 partials; the peer's 16 heads' half goes to it
      POp o = op("dsa.core", {b.Q576, b.IDX, b.MLA}, {b.PART}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        dbg(c, "q", q_, 32 * kQkDim * 2), dbg(c, "q576", q576_, 32 * kKvRow * 2);
        attn_core(q576_ + size_t(c.r0) * 32 * kKvRow, 32, 0, 32, a.sink, d_idx_ + size_t(c.r0) * kIdxTop, kIdxTop,
                  nullptr, d_arow_ + c.r0, c.n, cache(c), nullptr, nullptr, part_ + size_t(2) * c.r0 * kAttnSlab, aws_,
                  c.s, exact_p());
      };
      o.pdl = pdl();
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.PART}, o.coll.writes = {b.RECV}, o.coll.window = 3;
      o.coll.custom = [this](const PCtx& c, PComm&, bool async) {
        const float* s = part_ + size_t(2) * c.r0 * kAttnSlab + size_t(1 - c.rank) * c.n * kAttnSlab;
        float* r = recv_ + size_t(2) * c.r0 * kAttnSlab;
        if (async) return flat_gather_async(*comm_, s, r, size_t(c.n) * kAttnSlab * 4, c.s);
        comm_->all_gather_f32(s, r, size_t(c.n) * kAttnSlab, c.s);
        return -1;
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.merge", {b.PART, b.RECV}, {b.O}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        const int r = c.rank;
        const float* pb = part_ + size_t(2) * c.r0 * kAttnSlab;
        const float* rb = recv_ + size_t(2) * c.r0 * kAttnSlab;
        attn_merge2(pb + size_t(r) * c.n * kAttnSlab, rb + size_t(1 - r) * c.n * kAttnSlab, W(c).a.sink + 16 * r, c.n,
                    o_ + size_t(c.r0) * 16 * kKvLora, nullptr, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    // (CQ: forked after the prep like q_b, behind it on stream 1 — under the selection, the core and the exchange)
    v.push_back(gate_op({b.INP, b.CQ}));
    back_ops(v);
  };

  // ---- FFN: the iHC pre (P2412: the attention's output norm folded in), dense (layer 0) or MoE, the output norm
  auto ihc_ffn = [&] {
    POp o = op("ihc.ffn", {b.R, b.AOUT, b.PA, b.ZB}, {b.R, b.PF, b.INP, b.AOUT}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Layer& l = W(c);
      bf16* R = R_ + size_t(c.r0) * kHcDim;
      bf16 *aout = aout_ + size_t(c.r0) * kHidden, *inp = inp_ + size_t(c.r0) * kHidden;
      float *pa = post_a_ + size_t(c.r0) * 4, *pf = post_f_ + size_t(c.r0) * 4;
      if (dn_) ihc_pre_norm(l.hf, R, zb_ + size_t(c.r0) * kHidden, l.a.ppn, aout, pa, c.n, ihc_ws_, pf, inp, c.s);
      else ihc_pre(l.hf, R, aout, pa, c.n, ihc_ws_, pf, inp, c.s);
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { fn(L_[L]->hf, v); };
    o.pdl = pdl();
    return o;
  };
  auto dense_ops = [&](std::vector<POp>& v) {
    {  // gate, up, SiLU on all rows (lanes: the weights read once a chunk)
      POp o = op("dense.gu", {b.INP}, {b.A1}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        exl3_linear(f.gate, inp_, c.n, kHidden, g1_, c.s, xws_);
        exl3_linear(f.up, inp_, c.n, kHidden, u1_, c.s, xws_);
        silu_mul(g1_, u1_, size_t(c.n) * f.gate.out, a1_, c.s);
        dbg(c, "finp", inp_, kHidden * 2), dbg(c, "g1", g1_, f.gate.out * 2), dbg(c, "u1", u1_, f.gate.out * 2);
        dbg(c, "a1", a1_, f.gate.out * 2);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.gate, v), mat(L_[L]->f.up, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("dense.down", {b.A1}, {b.ZB}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        exl3_linear(f.down, a1_ + size_t(c.r0) * f.down.in, c.n, f.down.in, zb_ + size_t(c.r0) * kHidden, c.s, ws(c.sid));
        dbg(c, "fzpart", zb_, kHidden * 2);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.down, v); };
      o.pdl = pdl();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.ZB, o.coll.window = 0;
      v.push_back(o);
    }
  };
  auto moe_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.route", {b.INP}, {b.MIDS, b.MW}, Rows::kRep);
      o.sp = true;
      o.run = [=](const PCtx& c) {
        moe_route(W(c).f.moe, moe_, inp_ + size_t(c.r0) * kHidden, c.n, d_mids_ + size_t(c.r0) * kTopK,
                  mw_ + size_t(c.r0) * kTopK, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        v.push_back(L2Range{L_[L]->f.moe.router, size_t(kExperts) * kHidden * 2});
      };
      v.push_back(side(o, 2, patch::route_side));
    }
    {
      POp o = op("moe.ldown", {b.INP}, {b.XL}, Rows::kRep);
      o.sp = true;
      o.run = [=](const PCtx& c) {
        exl3_linear(W(c).f.ldown, inp_ + size_t(c.r0) * kHidden, c.n, kHidden, xl_ + size_t(c.r0) * kLatent, c.s,
                    ws(c.sid));
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.ldown, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // the shared expert (this rank's 768): fp32(bf16(…)) for the latent up's sum (P1305 + P1306: pair, finishes)
      POp o = op("moe.shared", {b.INP}, {b.Z32, b.A1}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        void* w = ws(c.sid);
        if (!exl3_linear2_silu(f.gate, f.up, inp_, c.n, kHidden, a1_, c.s, w)) {
          exl3_linear(f.gate, inp_, c.n, kHidden, g1_, c.s, w);
          exl3_linear(f.up, inp_, c.n, kHidden, u1_, c.s, w);
          silu_mul(g1_, u1_, size_t(c.n) * f.gate.out, a1_, c.s);
        }
        if (!exl3_linear_round(f.down, a1_, c.n, f.down.in, z32_, c.s, w)) {
          exl3_linear(f.down, a1_, c.n, f.down.in, z32_, c.s, w);
          f32_round_bf16(z32_, size_t(c.n) * kHidden, c.s);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        mat(L_[L]->f.gate, v), mat(L_[L]->f.up, v), mat(L_[L]->f.down, v);
      };
      o.pdl = pdl();
      v.push_back(side(o, 1, patch::shared_side));
    }
    {  // every routed expert's rank half on the latent rows (lanes: all rows, the weights read once a chunk)
      POp o = op("moe.experts", {b.XL, b.MIDS, b.MW}, {b.YL}, Rows::kWhole);
      o.run = [=](const PCtx& c) { moe_experts(W(c).f.moe, moe_, xl_, d_mids_, mw_, c.n, yl_, c.s); };
      v.push_back(o);
    }
    {  // z = bf16(shared + yl · latent_up): one rounding (P1306: the bf16 copy in the finish)
      POp o = op("moe.lup", {b.YL, b.Z32}, {b.ZB, b.Z32}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        const bf16* yl = yl_ + size_t(c.r0) * kLatent;
        float* z = z32_ + size_t(c.r0) * kHidden;
        bf16* zb = zb_ + size_t(c.r0) * kHidden;
        if (!exl3_linear_acc_bf16(f.lup, yl, c.n, kLatent, z, zb, c.s, ws(c.sid))) {
          exl3_linear_acc(f.lup, yl, c.n, kLatent, z, c.s, ws(c.sid));
          f32_to_bf16(z, size_t(c.n) * kHidden, zb, c.s);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.lup, v); };
      o.pdl = pdl();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.ZB, o.coll.window = 0;
      v.push_back(o);
    }
  };
  auto ffn_norm = [&] {  // post_fc2 / combine_output_norm (P2412: left to the next iHC pre — not before an Engram layer)
    POp o = op("ffn.norm", {b.ZB}, {b.FOUT}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      const int L = c.layer;
      FfnW& f = W(c).f;
      if (f.dense) dbg(c, "fz", zb_, kHidden * 2);
      if (!(dn_ && L + 1 < kLayers && L_[L + 1]->engram < 0))
        rmsnorm(zb_ + size_t(c.r0) * kHidden, nullptr, f.norm, c.n, kHidden, kEps, fout_ + size_t(c.r0) * kHidden,
                nullptr, c.s);
      if (f.dense) dbg(c, "fout", fout_, kHidden * 2);
      if (taps(c)) {
        tap(tap_f_ + size_t(L) * taps_.size() * kHidden, fout_, kHidden * 2, kHidden * 2, c.s);
        if (!f.dense) tap(tap_route_ + size_t(L) * taps_.size() * kTopK, d_mids_, kTopK * 4, kTopK * 4, c.s);
      }
    };
    return o;
  };

  auto make = [&](bool dsa, bool dense, bool engram) {
    std::vector<POp> v;
    if (engram) engram_ops(v);
    v.push_back(ihc_attn());
    if (dsa) dsa_ops(v);
    else swa_ops(v);
    v.push_back(ihc_ffn());
    if (dense) dense_ops(v);
    else moe_ops(v);
    v.push_back(ffn_norm());
    return v;
  };
  int kinds[2][2][2] = {};  // [dsa][dense][Engram]
  for (int d = 0; d < 2; d++)
    for (int f = 0; f < 2; f++)
      for (int e = 0; e < 2; e++)
        kinds[d][f][e] = p.kind(std::string(d ? "dsa" : "swa") + (f ? "_dense" : "_moe") + (e ? "_engram" : ""),
                                make(d, f, e));
  std::vector<int> ks(kLayers);
  for (int L = 0; L < kLayers; L++) ks[L] = kinds[is_dsa(L)][L_[L]->f.dense][L_[L]->engram >= 0];
  p.layers(ks);

  // ---- pre: the token embeddings (the 4 streams) and every Engram layer's hashes (the step's sequences)
  {
    POp o = op("embed", {}, {b.R, b.HASH}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      embed(emb_, emb_signs_, d_ids_, c.n, R_, nullptr, c.s);
      engram_hash(ehash_, d_ids_, c.n, d_starts_, B_, d_look_, d_hash_, c.s);
    };
    p.pre({o});
  }
  // ---- post: the head over the logit rows (taps: the residual tapped first) → this rank's vocabulary half → gathered
  {
    POp o = op("head", {b.R, b.FOUT, b.PF}, {b.HEAD}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      const int R = NR_;
      if (taps(c)) {
        ihc_post(R_, fout_, post_f_, c.n, c.s);
        tap(tap_r_ + size_t(kLayers - 1) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
        gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, c.s);
        ihc_head(head_, Rg_, nullptr, nullptr, R, ihc_ws_, hbuf_, c.s);
      } else {
        gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, c.s);
        gather_rows(fout_, kHidden * 2, d_lrows_, R, fg_, kHidden * 2, kHidden * 2, c.s);
        gather_rows(post_f_, 16, d_lrows_, R, pg_, 16, 16, c.s);
        ihc_head(head_, Rg_, fg_, pg_, R, ihc_ws_, hbuf_, c.s);
      }
      exl3_linear(lm_, hbuf_, R, kHidden, lgh_, c.s, xws_);
    };
    o.weights = [this](int, std::vector<L2Range>& v) { fn(head_, v), mat(lm_, v); };
    o.pdl = pdl();
    o.coll.kind = PColl::kCustom, o.coll.reads = {b.HEAD}, o.coll.writes = {b.HEAD}, o.coll.window = 0;
    o.coll.custom = [this](const PCtx& c, PComm&, bool async) {
      const AgPiece pc{lgh_, lg_, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                       kVocabHalf * 4};
      if (async) return comm_->all_gather_rows_async(&pc, 1, NR_, c.s);
      comm_->all_gather_rows(&pc, 1, NR_, c.s);
      return -1;
    };
    p.post({o});
  }
}

}  // namespace hy4
