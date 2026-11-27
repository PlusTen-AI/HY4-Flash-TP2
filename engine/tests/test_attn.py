#!/usr/bin/env python3
"""test_attn.py — the MLA attention family (engine/src/kernels/attn/attn.cu), rank-0 view of TP2, on one GPU:
1. vs torch fp32 references: prep (norms, k_pe RoPE vs vLLM's GPU-built bf16 cos/sin table), absorb W_UK / W_UV + gate
   on the checkpoint's kv_b_proj (layer 0 DSA, layer 2 SWA), the core vs dense fp32 softmax over the same index set
   with the sink (DSA lists incl. −1 holes and rows < 2048; SWA ring + step rows, 64 heads)
2. DSA position split: rank 0 + rank 1 partials (caches written by prep with split 2) merged == single-rank (fp32), and
   attn_merge2(a, b) == attn_merge2(b, a) bitwise
3. batch invariance, bitwise: rows 1 / 6 / 4096 (prefill-path vs chunk-path CTAs) for the core (DSA final, DSA partial,
   SWA), absorb, out, prep
4. µs per layer (CUDA events, median; decode cold: L2 flushed by a 256 MB read before each call): decode 1 row at 1K / 128K / 1M (DSA,
   rank 0's half) and SWA; prefill 4096 rows at 32K — against the bytes floor (rows × 1152 B, weights) and FLOP floor
5. (--patches) each attn patch vs its base path: bitwise on its shapes, ms per call; kv_b's 12-bit (P013) fit
  tools/agent.sh attn --gpu python3 engine/tests/test_attn.py --model /models/Hy4-flash-EXL3-4bpw"""
import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--log", default="/tmp/build-attn.log")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--patches", action="store_true", help="sections 1-3, then 5 (patches: base vs on), no section 4")
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/core/kv_pool.cc", "src/model/patches.cc"], log=a.log, ldflags=["-lcuda"])
dev = "cuda"
BF, F32, I32 = torch.bfloat16, torch.float32, torch.int32
DSA_T, SWA_T, RING, SLAB = 1e7, 1e4, 520, 16 * 512 + 32
E = torch.empty(0, device=dev)
torch.manual_seed(0)
gen = torch.Generator().manual_seed(1)


def core(*args, xp=False):
    return m.core(*args, xp)


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# ---- checkpoint tensors -------------------------------------------------------------------------------------------
from safetensors import safe_open  # noqa: E402

wmap = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(a.model, wmap[name]), "pt") as fh:
        return fh.get_tensor(name).to(dev)


def layer(i):
    p = f"model.layers.{i}.self_attn."
    d = {k: get(p + n) for k, n in (("kvb", "kv_b_proj.weight"), ("sink", "learnable_sink_param"),
                                    ("wkv", "kv_a_layernorm.weight"), ("wq", "q_a_layernorm.weight"))}
    return d


LD, LS = layer(0), layer(2)
for nm, L in (("layer 0 (DSA)", LD), ("layer 2 (SWA)", LS)):
    say("weights", f"{nm}: " + ", ".join(f"{k} {tuple(v.shape)} {str(v.dtype)[6:]}" for k, v in L.items())
        + f" · sink range [{L['sink'].min():.3f}, {L['sink'].max():.3f}]")
for L in (LD, LS):
    L["sink"] = L["sink"].float().contiguous()
    L["wkv"], L["wq"] = L["wkv"].to(BF).contiguous(), L["wq"].to(BF).contiguous()


# ---- references (vLLM rounding points) ----------------------------------------------------------------------------
def cs_table(theta, pos):
    """vLLM RotaryEmbedding._compute_cos_sin_cache rows for positions pos (on the GPU, fp32, then bf16)."""
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float, device=dev) / 64))
    f = torch.einsum("i,j -> ij", pos.to(dev).float(), inv)
    return f.cos().to(BF), f.sin().to(BF)


def rope_ref(x, c, s):
    """interleaved pairs, bf16 cos/sin, fp32 math, bf16 out. x [..., 64], c / s broadcastable to [..., 32]"""
    xf, c, s = x.float(), c.float(), s.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x2 * c + x1 * s], -1).flatten(-2).to(BF)


def rms_ref(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)) * w.float()


def rel(got, ref):
    return ((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)).item()


def ulps(got, ref_bf):  # bf16 tensors: count of differing values, max difference in ulps
    g, r = got.view(torch.int16).int(), ref_bf.view(torch.int16).int()
    d = (g - r).abs()
    return int((d != 0).sum()), int(d.max())


def rows_t(rows):  # list of (pos, slot, r0, p0, pend)
    return torch.tensor(rows, dtype=I32, device=dev).view(-1, 5)


def dec_rows(pos, slot=0):  # independent decode rows
    return rows_t([(int(p), slot, i, int(p), int(p)) for i, p in enumerate(pos)])


def dsa_list(p, ld=2048, holes=0):
    if p < 2048:
        idx = torch.arange(p + 1)
    else:
        U = p // 4
        g = torch.randperm(U, generator=gen)[:511].sort().values
        idx = torch.cat([(g[:, None] * 4 + torch.arange(4)).flatten(), torch.arange(4 * U, p + 1)])
    out = torch.full((ld,), -1, dtype=I32)
    out[:len(idx)] = idx.to(I32)
    if holes:
        out[torch.randperm(len(idx), generator=gen)[:holes]] = -1
    return out


def local_rows(t, rank):  # split 2: positions of rank → local row
    own = ((t >> 8) & 1) == rank
    return t[own], ((t[own] >> 9) << 8) | (t[own] & 255)


def split_cache(full, rank):  # [1, T, 576] → that rank's [1, T/2, 576]
    T = full.shape[1]
    c = torch.zeros(1, (T + 511) // 512 * 256, 576, dtype=BF, device=dev)
    ts, lr = local_rows(torch.arange(T, device=dev), rank)
    c[0, lr] = full[0, ts]
    return c


def core_ref(q576, sink, keys_fn, rows):
    """dense fp32 softmax over each row's key set with the sink column; keys_fn(i) → K fp32 [n, 576]"""
    outs = []
    for i in range(rows):
        K = keys_fn(i)
        s = (q576[i].float() @ K.T) / 16.0
        p = torch.softmax(torch.cat([s, sink[:, None]], 1), 1)[:, :-1]
        outs.append(p @ K[:, :512])
    return torch.stack(outs)


def headwise_rel(got, ref):  # max over (row, head) of max|Δ| / max|ref|
    d = (got.float() - ref).abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)
    return d.max().item(), d.median().item()


ok_all = True


def check(tag, cond, msg):
    global ok_all
    ok_all &= bool(cond)
    say(tag, ("ok   " if cond else "FAIL ") + msg)


# ==== 1a. prep ========================================================================================================
M = 64
pos = torch.randint(0, 1 << 20, (M,), generator=gen)
cq = (torch.randn(M, 1024, device=dev) * 3).to(BF)
kvr = (torch.randn(M, 640, device=dev) * 2).to(BF)
for nm, L, th in (("DSA", LD, DSA_T), ("SWA", LS, SWA_T)):
    rw = dec_rows(pos)
    cqo = torch.empty(M, 1024, dtype=BF, device=dev)
    krow = torch.empty(M, 576, dtype=BF, device=dev)
    m.prep(cq, L["wq"], cqo, kvr, L["wkv"], rw, th, E, 0, 1, 0, krow)
    c, s = cs_table(th, pos)
    kpe_ref = rope_ref(kvr[:, 512:576], c, s)
    ckv, cq_ref = rms_ref(kvr[:, :512], L["wkv"]), rms_ref(cq, L["wq"])
    n1, u1 = ulps(krow[:, :512], ckv.to(BF))
    n2, u2 = ulps(cqo, cq_ref.to(BF))
    nb = int((krow[:, 512:].view(torch.int16) != kpe_ref.view(torch.int16)).sum())
    check("1 prep", nb == 0 and u1 <= 1 and u2 <= 1,
          f"{nm}: k_pe vs vLLM table {nb} bits differ (of {M * 64}); c_kv {n1}/{M * 512} values 1 ulp off (max {u1}), "
          f"max rel {rel(krow[:, :512], ckv):.2e}; c_q {n2}/{M * 1024} (max {u2}), max rel {rel(cqo, cq_ref):.2e}")

# ==== 1b. absorb on real kv_b_proj ===================================================================================
W = {}
for nm, L, th, H in (("DSA", LD, DSA_T, 32), ("SWA", LS, SWA_T, 32)):  # SWA: rank 0's 32 of 64 heads
    kvb = L["kvb"][:H * 448].to(torch.float16).contiguous()
    uk_hi, uk_lo, uv_hi, uv_lo, haslo = m.wkvb_prep(kvb)
    W[nm] = (uk_hi, uk_lo if haslo else E, uv_hi, uv_lo if haslo else E)
    w3 = kvb.float().view(H, 448, 512)
    q = torch.randn(M, H, 256, device=dev).to(BF)
    rw = dec_rows(pos)
    q576 = m.q_absorb(q, W[nm][0], W[nm][1], rw, th)
    ql_ref = torch.einsum("mhk,hkn->mhn", q[..., :192].float(), w3[:, :192])
    c, s = cs_table(th, pos)
    qpe_ref = rope_ref(q[..., 192:], c[:, None], s[:, None])
    nb = int((q576[..., 512:].view(torch.int16) != qpe_ref.view(torch.int16)).sum())
    n1, u1 = ulps(q576[..., :512].contiguous(), ql_ref.to(BF))
    o = (torch.randn(M, H, 512, device=dev) * 0.5).to(BF)
    gate = (torch.randn(M, H * 256, device=dev) * 2).to(BF)
    y = m.out(o, W[nm][2], W[nm][3], gate)
    v = torch.einsum("mhn,hvn->mhv", o.float(), w3[:, 192:]).to(BF).reshape(M, H * 256)
    y_ref = v.float() * torch.sigmoid(gate.float())
    n2, u2 = ulps(y, y_ref.to(BF))
    r1, r2 = rel(q576[..., :512], ql_ref), rel(y, y_ref)
    check("1 absorb", nb == 0 and r1 < 4e-3 and r2 < 4e-3,
          f"{nm} ({H} heads, lo {'non-zero' if haslo else 'all zero → hi only, exact'}): q_pe RoPE {nb} bits differ; "
          f"ql vs fp32 max rel {r1:.2e} (bf16 rounding; {n1}/{ql_ref.numel()} values ≠ bf16(fp32 ref), max {u1} ulp at "
          f"cancellation), out·gate max rel {r2:.2e} ({n2}/{y.numel()} ≠, max {u2} ulp)")


# ==== 1c / 2. core vs fp32 reference; DSA split ======================================================================
def realistic_q(Ksample, R, H, peaky=True):
    """q576 [R, H, 576] bf16: N(0, a) with score std ≈ 2.5 against the cache rows; every 4th head gets +8 on one key"""
    q = torch.randn(R, H, 576, device=dev)
    sd = ((q[:4].reshape(-1, 576) @ Ksample.T) / 16).std()
    q = q * (2.5 / sd)
    if peaky:
        j = torch.randint(0, Ksample.shape[0], (R,), generator=gen)
        kj = Ksample[j]  # [R, 576]
        q[:, ::4] += (kj * (8 * 16 / kj.pow(2).sum(-1, keepdim=True)))[:, None]
    return q.to(BF)


T = 8192
raw = (torch.randn(T, 640, device=dev) * 2).to(BF)
allrows = dec_rows(torch.arange(T))
full = torch.zeros(1, T, 576, dtype=BF, device=dev)
m.prep(E, E, E, raw, LD["wkv"], allrows, DSA_T, full, 0, 1, 0, E)
sp = [torch.zeros(1, T // 2, 576, dtype=BF, device=dev) for _ in range(2)]
for r in range(2):
    m.prep(E, E, E, raw, LD["wkv"], allrows, DSA_T, sp[r], 0, 2, r, E)
same = all(torch.equal(sp[r], split_cache(full, r)) for r in range(2))
check("1 prep", same, "DSA split 2: the caches prep wrote on rank 0 / 1 == the single-rank cache's rows at "
      "(t >> 8) & 1, (t >> 9)·256 + (t & 255)")

pos_d = [5, 100, 1500, 2047] + sorted(torch.randint(2048, T, (44,), generator=gen).tolist())
R = len(pos_d)
lists = torch.stack([dsa_list(p, holes=(7 if i in (3, 10) else 0)) for i, p in enumerate(pos_d)]).to(dev)
kf = full[0].float()
qd = realistic_q(kf[:4096], R, 32)
rw = dec_rows(pos_d)
o, o32 = core(qd, 0, 32, LD["sink"], lists, E, rw, full, 0, 1, 0, 1)


def dsa_keys(i):
    li = lists[i]
    return kf[li[li >= 0].long()]


ref = core_ref(qd, LD["sink"], dsa_keys, R)
mx, md = headwise_rel(o32, ref)
mxb, _ = headwise_rel(o, ref)
check("1 core", mx < 2e-2, f"DSA single rank, {R} rows (4 below 2048, 2 with −1 holes) × 32 heads vs dense fp32 "
      f"softmax + sink: max rel {mx:.2e} (median {md:.2e}) fp32 out, {mxb:.2e} bf16 out")

for xp in (False, True):
    o, o32 = core(qd, 0, 32, LD["sink"], lists, E, rw, full, 0, 1, 0, 1, xp=xp)
    if xp:
        mx, md = headwise_rel(o32, ref)
        check("1 core", mx < 2e-2, f"DSA single rank, exact_p: max rel {mx:.2e} (median {md:.2e}) vs dense fp32")
    parts = [core(qd, 0, 32, LD["sink"], lists, E, rw, sp[r], 0, 2, r, 2, xp=xp)[0] for r in range(2)]
    mg, sym = [], True
    for hs in range(2):
        ob, of = m.merge2(parts[0][hs], parts[1][hs], LD["sink"][16 * hs:16 * hs + 16].contiguous())
        ob2, of2 = m.merge2(parts[1][hs], parts[0][hs], LD["sink"][16 * hs:16 * hs + 16].contiguous())
        sym &= torch.equal(ob, ob2) and torch.equal(of.view(torch.int32), of2.view(torch.int32))
        mg.append((ob, of))
    om32 = torch.cat([x[1] for x in mg], 1)
    omb = torch.cat([x[0] for x in mg], 1)
    d1, d1m = headwise_rel(om32, o32.float())
    d2, _ = headwise_rel(om32, ref)
    neq = int((omb.view(torch.int16) != o.view(torch.int16)).sum())
    check("2 split", (d1 < 1e-5 or not xp) and sym,
          f"{'exact_p' if xp else 'bf16 P '}: rank 0 + rank 1 partials merged vs single rank (fp32): max rel {d1:.2e} "
          f"(median {d1m:.2e}); bf16 outputs differ in {neq}/{o.numel()}; vs fp32 ref {d2:.2e}; "
          f"merge2(a, b) == merge2(b, a) bitwise: {sym}")

# SWA: two sequences — a verify block of 6 at 9000 (ring holds < 9000) and 40 rows at 300 (window reaches position 0)
TS = 9006
raws = (torch.randn(TS, 640, device=dev) * 2).to(BF)
truth = torch.empty(TS, 576, dtype=BF, device=dev)
m.prep(E, E, E, raws, LS["wkv"], dec_rows(torch.arange(TS)), SWA_T, E, RING, 1, 0, truth)
ring = torch.zeros(2, RING, 576, dtype=BF, device=dev)
seqs = [(0, 9000, 6), (1, 300, 40)]
for slot, p0, n in seqs:  # history before p0 → ring (ring_store keeps the last R)
    m.ring_store(truth[:p0].contiguous(), rows_t([(p, slot, 0, 0, p0 - 1) for p in range(p0)]), ring, RING)
rws, krow = [], []
for slot, p0, n in seqs:
    r0 = len(rws)
    rws += [(p0 + j, slot, r0, p0, p0 + n - 1) for j in range(n)]
    krow.append(truth[p0:p0 + n])
rws, krow = rows_t(rws), torch.cat(krow).contiguous()
RS = rws.shape[0]
qs = realistic_q(truth[:4096].float(), RS, 64)
os_, os32 = core(qs, 0, 64, LS["sink"], E, krow, rws, ring, RING, 1, 0, 1)
tf = truth.float()
ref = core_ref(qs, LS["sink"], lambda i: tf[max(0, int(rws[i, 0]) - 511):int(rws[i, 0]) + 1], RS)
mx, md = headwise_rel(os32, ref)
check("1 core", mx < 2e-2, f"SWA (ring {RING} + step rows), {RS} rows × 64 heads vs dense fp32 softmax + sink: max rel "
      f"{mx:.2e} (median {md:.2e})")
m.ring_store(krow, rws, ring, RING)
okr = all(torch.equal(ring[0, p % RING], truth[p]) for p in range(9005 - 519, 9006))
check("1 ring", okr, "after ring_store of the verify block: ring holds positions 8486 … 9005 (the next windows intact)")

# ==== 3. batch invariance (and the prefill data for section 4) =======================================================
NP, CTX = 4096, 32768
P0 = CTX - NP
fullp = (torch.randn(1, CTX, 576, device=dev) * 0.7).to(BF)
sp0 = split_cache(fullp, 0)
posp = list(range(P0, CTX))
listp = torch.stack([dsa_list(p) for p in posp]).to(dev)
q32 = (torch.randn(NP, 32, 576, device=dev) * 0.15).to(BF)
rwp = dec_rows(posp)
SUB = {1: [0], 6: list(range(100, 106)), 4096: None}
ref_o = core(q32, 0, 32, LD["sink"], listp, E, rwp, fullp, 0, 1, 0, 1)
ref_p = core(q32, 0, 32, LD["sink"], listp, E, rwp, sp0, 0, 2, 0, 2)[0]
bad = []
for n, ids in SUB.items():
    for sel in ([0], [NP - 1]) if n == 1 else [ids] if ids else []:
        ix = torch.tensor(sel, device=dev)
        o_, o32_ = core(q32[ix].contiguous(), 0, 32, LD["sink"], listp[ix].contiguous(), E, dec_rows([posp[i] for i in sel]),
                          fullp, 0, 1, 0, 1)
        p_ = core(q32[ix].contiguous(), 0, 32, LD["sink"], listp[ix].contiguous(), E, dec_rows([posp[i] for i in sel]),
                    sp0, 0, 2, 0, 2)[0]
        if not (torch.equal(o_, ref_o[0][ix]) and torch.equal(o32_.view(I32), ref_o[1][ix].view(I32))):
            bad.append(f"DSA final M={n}")
        if not torch.equal(p_.view(I32), ref_p[:, ix].view(I32)):
            bad.append(f"DSA partial M={n}")
refx = core(q32, 0, 32, LD["sink"], listp, E, rwp, fullp, 0, 1, 0, 1, xp=True)
ix = torch.tensor(list(range(100, 106)) , device=dev)
o_, o32_ = core(q32[ix].contiguous(), 0, 32, LD["sink"], listp[ix].contiguous(), E, dec_rows([posp[i] for i in ix.tolist()]),
                fullp, 0, 1, 0, 1, xp=True)
if not torch.equal(o32_.view(I32), refx[1][ix].view(I32)):
    bad.append("DSA final exact_p M=6")
# SWA prefill chunk: 4096 step rows at P0, ring with the 520 positions before
truthp = (torch.randn(CTX, 576, device=dev) * 0.7).to(BF)
ringp = torch.zeros(1, RING, 576, dtype=BF, device=dev)
for p in range(P0 - RING, P0):
    ringp[0, p % RING] = truthp[p]
krowp = truthp[P0:].contiguous()
rwsp = rows_t([(p, 0, 0, P0, CTX - 1) for p in posp])
refs = core(q32, 0, 32, LS["sink"], E, krowp, rwsp, ringp, RING, 1, 0, 1)
for n, sel in ((1, [0]), (1, [NP - 1]), (6, list(range(2000, 2006)))):
    ix = torch.tensor(sel, device=dev)
    o_, o32_ = core(q32[ix].contiguous(), 0, 32, LS["sink"], E, krowp, rwsp[ix].contiguous(), ringp, RING, 1, 0, 1)
    if not (torch.equal(o_, refs[0][ix]) and torch.equal(o32_.view(I32), refs[1][ix].view(I32))):
        bad.append(f"SWA M={n}")
# absorb / out / prep
qq = torch.randn(NP, 32, 256, device=dev).to(BF)
gq = torch.randn(NP, 32 * 256, device=dev).to(BF)
ov = (torch.randn(NP, 32, 512, device=dev) * 0.5).to(BF)
kvq = (torch.randn(NP, 640, device=dev) * 2).to(BF)
cqq = (torch.randn(NP, 1024, device=dev) * 3).to(BF)
fa = m.q_absorb(qq, W["DSA"][0], W["DSA"][1], rwp, DSA_T)
fy = m.out(ov, W["DSA"][2], W["DSA"][3], gq)
fk, fc = torch.empty(NP, 576, dtype=BF, device=dev), torch.empty(NP, 1024, dtype=BF, device=dev)
m.prep(cqq, LD["wq"], fc, kvq, LD["wkv"], rwp, DSA_T, E, 0, 1, 0, fk)
for n, sel in ((1, [7]), (6, list(range(300, 306)))):
    ix = torch.tensor(sel, device=dev)
    if not torch.equal(m.q_absorb(qq[ix].contiguous(), W["DSA"][0], W["DSA"][1], rwp[ix].contiguous(), DSA_T), fa[ix]):
        bad.append(f"absorb M={n}")
    if not torch.equal(m.out(ov[ix].contiguous(), W["DSA"][2], W["DSA"][3], gq[ix].contiguous()), fy[ix]):
        bad.append(f"out M={n}")
    k_, c_ = torch.empty(n, 576, dtype=BF, device=dev), torch.empty(n, 1024, dtype=BF, device=dev)
    m.prep(cqq[ix].contiguous(), LD["wq"], c_, kvq[ix].contiguous(), LD["wkv"], rwp[ix].contiguous(), DSA_T, E, 0, 1, 0, k_)
    if not (torch.equal(k_, fk[ix]) and torch.equal(c_, fc[ix])):
        bad.append(f"prep M={n}")
check("3 invariance", not bad, "rows 1 / 6 vs the same rows inside M = 4096, bitwise: core DSA final (bf16 + fp32), "
      "DSA partial, SWA, absorb, out, prep" + (": " + ", ".join(bad) if bad else ""))

# ==== 5. patches: base vs patch, bitwise, ms per call ===============================================================
def patch_section():
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def tm(fn, n=5):
        ts = []
        for _ in range(n):
            m.flush()
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)

    def ab(name, fn, keys):
        """fn(key) → a call returning a list of tensors; bitwise base vs patch, ms base → patch"""
        res, same = [], True
        for key in keys:
            call = fn(key)
            r = {}
            for on in (False, True):
                m.set_patch(name, on)
                r[on] = [t.clone() for t in call()]
                r[(on, "t")] = tm(call)
            m.set_patch(name, True)
            eq = all(torch.equal(x.view(torch.int16) if x.element_size() == 2 else x.view(I32),
                                 y.view(torch.int16) if y.element_size() == 2 else y.view(I32))
                     for x, y in zip(r[False], r[True]))
            same &= eq
            res.append(f"{key} {'=' if eq else 'DIFF'} {r[(False, 't')]:.2f} → {r[(True, 't')]:.2f} ms")
        check("5 " + name, same, " · ".join(res))

    # P184 attn_core_pf: large-M attn_core, one CTA per (row, 32 heads) — section 3's prefill data, section 1c's SWA
    def fp(key):
        if key == "DSA part 4096@32K":
            return lambda: core(q32, 0, 32, LD["sink"], listp, E, rwp, sp0, 0, 2, 0, 2)
        if key == "DSA final 4096@32K":
            return lambda: core(q32, 0, 32, LD["sink"], listp, E, rwp, fullp, 0, 1, 0, 1)
        if key == "DSA final exact_p":
            return lambda: core(q32, 0, 32, LD["sink"], listp, E, rwp, fullp, 0, 1, 0, 1, xp=True)
        if key == "SWA 4096@32K":
            return lambda: core(q32, 0, 32, LS["sink"], E, krowp, rwsp, ringp, RING, 1, 0, 1)
        return lambda: core(qs, 0, 64, LS["sink"], E, krow, rws, ring, RING, 1, 0, 1)
    ab("attn_core_pf", fp, ("DSA part 4096@32K", "DSA final 4096@32K", "DSA final exact_p", "SWA 4096@32K",
                            "SWA 46 rows 64 heads"))
    # P280 attn_pf2: after P184, two 16-head groups taking turns on the tensor cores — the same shapes
    ab("attn_pf2", fp, ("DSA part 4096@32K", "DSA final 4096@32K", "DSA final exact_p", "SWA 4096@32K",
                        "SWA 46 rows 64 heads"))

    # P420 attn_pv16 (with P280): ≤ 16-key tiles skip the P·V k16 step of the padding keys — P280's shapes at 32K
    # (above) and 4096 rows ending at 4K (lists < 2048, SWA windows from 0) and at 128K
    def ctx_data(ctx):
        p0 = ctx - NP
        fl = (torch.randn(1, ctx, 576, device=dev) * 0.7).to(BF)
        ps = list(range(p0, ctx))
        li = torch.stack([dsa_list(p) for p in ps]).to(dev)
        kr = fl[0, p0:].contiguous()
        rg = torch.zeros(1, RING, 576, dtype=BF, device=dev)
        for p in range(max(0, p0 - RING), p0):
            rg[0, p % RING] = fl[0, p]
        return dict(full=fl, sp0=split_cache(fl, 0), list=li, rows=dec_rows(ps), krow=kr, ring=rg,
                    srows=rows_t([(p, 0, 0, p0, ctx - 1) for p in ps]))
    CD = {"4K": ctx_data(NP), "128K": ctx_data(131072)}

    def fp2(key):
        if key.endswith("@32K") or key in ("DSA final exact_p", "SWA 46 rows 64 heads"):
            return fp(key)
        kind, at = key.rsplit(" ", 1)
        d = CD[at.split("@")[1]]
        if kind == "DSA part" or kind == "DSA part exact_p":
            return lambda: core(q32, 0, 32, LD["sink"], d["list"], E, d["rows"], d["sp0"], 0, 2, 0, 2, xp="exact_p" in kind)
        if kind == "DSA final":
            return lambda: core(q32, 0, 32, LD["sink"], d["list"], E, d["rows"], d["full"], 0, 1, 0, 1)
        return lambda: core(q32, 0, 32, LS["sink"], E, d["krow"], d["srows"], d["ring"], RING, 1, 0, 1)
    m.set_patch("attn_pf2", True)
    ab("attn_pv16", fp2, ("DSA part 4096@4K", "DSA part 4096@32K", "DSA part 4096@128K", "DSA part exact_p 4096@128K",
                          "DSA final 4096@4K", "DSA final 4096@32K", "DSA final 4096@128K", "DSA final exact_p",
                          "SWA 4096@4K", "SWA 4096@32K", "SWA 46 rows 64 heads"))
    m.set_patch("attn_pv16", False)
    del CD

    # kv_b 12-bit fit (P013's format: per row a 16-exponent window at the row's top; values below it are exceptions)
    for nm in ("DSA", "SWA"):
        for tag, wt in (("W_UK", W[nm][0]), ("W_UV", W[nm][2])):
            u = wt.reshape(-1, wt.shape[-1]).view(torch.int16).int() & 0xFFFF
            e2 = ((u >> 7) & 0xFF) >> 1
            b = (e2.amax(1, keepdim=True) - 7).clamp_min(0)
            say("5 kv_b", f"{nm} {tag}: 12-bit window exceptions {(e2 < b).float().mean().item() * 100:.4f} % of values")


if a.patches:
    patch_section()
    say("attn", "ALL OK" if ok_all else "FAILURES above")
    sys.exit(0 if ok_all else 1)

if a.no_time:
    say("attn", "ALL OK" if ok_all else "FAILURES above")
    sys.exit(0 if ok_all else 1)

# ==== 4. timing ======================================================================================================
from torch.utils import cpp_extension  # noqa: E402

PEAK_SRC = r"""
#include <torch/extension.h>
__global__ void k_peak(float* out, int iters) {
  uint32_t a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
  float d[8][4] = {};
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int j = 0; j < 8; j++)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float s = 0.f;
  for (int j = 0; j < 8; j++) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
  if (s == 1234.5f) out[0] = s;
}
void peak(torch::Tensor out, int ctas, int iters) { k_peak<<<ctas, 256>>>(out.data_ptr<float>(), iters); }
"""
os.makedirs(os.path.join(ext.CACHE, "attn_peak"), exist_ok=True)
pk = cpp_extension.load_inline("hy4_attn_peak", cpp_sources="void peak(torch::Tensor out, int ctas, int iters);",
                               cuda_sources=PEAK_SRC, functions=["peak"], extra_cuda_cflags=ext.FLAGS,
                               build_directory=os.path.join(ext.CACHE, "attn_peak"))
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def tm(fn, n=15, cold=True):
    ts = []
    for _ in range(n):
        if cold:
            m.flush()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts) * 1e3  # µs


tmp = torch.zeros(1, device=dev)
pk.peak(tmp, 48 * 4, 10)
ITER = 20000
us = tm(lambda: pk.peak(tmp, 48 * 4, ITER), n=3, cold=False)
PEAK = 48 * 4 * 8 * 8 * ITER * 4096 / (us * 1e-6) / 1e12
fl = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
us = tm(lambda: fl.add_(1), n=5, cold=False)
BW = 2 * (256 << 20) / (us * 1e-6) / 1e9
del fl
say("4 floors", f"bf16 mma.sync m16n8k16 peak {PEAK:.0f} TFLOPS (measured), DRAM {BW:.0f} GB/s (256 MB read + write)")


def fl_us(byts=0, flops=0):
    return max(byts / (BW * 1e9), flops / (PEAK * 1e12)) * 1e6


def line(tag, parts):
    tot = sum(t for _, t, _ in parts)
    s = " · ".join(f"{n} {t:.1f} (floor {f:.1f})" for n, t, f in parts)
    say(tag, f"{tot:.1f} µs = {s}")


UKB = lambda H: H * 512 * 192 * 2  # noqa: E731  bytes of W_UK hi (lo all zero here)
UVB = lambda H: H * 256 * 512 * 2  # noqa: E731
# decode 1 row: DSA rank 0 (all 32 heads over its half of the keys, then its 16 heads), contexts 1K / 128K / 1M
CMAX = 1 << 20
big = (torch.randn(1, CMAX // 2, 576, device=dev) * 0.7).to(BF)
q1 = torch.randn(1, 32, 256, device=dev).to(BF)
kv1 = (torch.randn(1, 640, device=dev) * 2).to(BF)
cq1 = (torch.randn(1, 1024, device=dev) * 3).to(BF)
cqo1, krow1 = torch.empty(1, 1024, dtype=BF, device=dev), torch.empty(1, 576, dtype=BF, device=dev)
g1 = torch.randn(1, 32 * 256, device=dev).to(BF)
for ctx in (1 << 10, 1 << 17, 1 << 20):
    p = ctx - 1
    li = dsa_list(p).to(dev)[None]
    own = int((((li[li >= 0] >> 8) & 1) == 0).sum())
    rw1 = dec_rows([p])
    q576 = m.q_absorb(q1, W["DSA"][0], W["DSA"][1], rw1, DSA_T)
    part = core(q576, 0, 32, LD["sink"], li, E, rw1, big, 0, 2, 0, 2)[0]
    ol = torch.empty(1, 16, 512, dtype=BF, device=dev)
    line(f"4 decode DSA {ctx >> 10}K", [
        ("prep", tm(lambda: m.prep(cq1, LD["wq"], cqo1, kv1, LD["wkv"], rw1, DSA_T, big, 0, 2, 0, E)), fl_us(4000)),
        ("absorb", tm(lambda: m.q_absorb(q1, W["DSA"][0], W["DSA"][1], rw1, DSA_T)), fl_us(UKB(32))),
        (f"core({own} keys)", tm(lambda: core(q576, 0, 32, LD["sink"], li, E, rw1, big, 0, 2, 0, 2)), fl_us(own * 1152)),
        ("merge2", tm(lambda: m.merge2(part[0], part[0], LD["sink"][:16].contiguous())), fl_us(2 * SLAB * 4)),
        ("out", tm(lambda: m.out(ol, W["DSA"][2], W["DSA"][3], g1[:, :16 * 256].contiguous())), fl_us(UVB(16)))])
del big
# long-context DSA decode over an engine-sized cache: 3 slots × 12 DSA layers × 512K rows (rank 0's half of 1M) =
# 21.7 GB, one array per (slot, layer); each call reads another array (cold): cudaMalloc · managed · KvPool (VMM)
NARR = 36
for kind, kn in ((0, "cudaMalloc"), (1, "managed"), (2, "KvPool VMM")):
    bigc = m.big_cache(NARR, CMAX // 2, kind)
    torch.cuda.synchronize()
    res = []
    for ctx in (1 << 17, 1 << 20):
        p = ctx - 1
        lis = [dsa_list(p).to(dev)[None] for _ in range(8)]
        rw1 = dec_rows([p])
        q576 = m.q_absorb(q1, W["DSA"][0], W["DSA"][1], rw1, DSA_T)
        it = [0]

        def call():
            i = it[0] = it[0] + 1
            core(q576, 0, 32, LD["sink"], lis[i % 8], E, rw1, bigc[(7 * i) % NARR:(7 * i) % NARR + 1], 0, 2, 0, 2)
        call()
        res.append(f"{ctx >> 10}K {tm(call, n=21):.1f} µs")
    say("4 alloc", f"DSA core decode, {kn} {NARR * (CMAX // 2) * 1152 / 1e9:.1f} GB cache, a different (slot, layer) "
        f"array each call: " + " · ".join(res))
    del bigc
    if kind == 2:
        m.pool_free()
# decode 1 row SWA (32 local heads, ring)
rws1 = rows_t([(9000, 0, 0, 9000, 9000)])
q576 = m.q_absorb(q1, W["SWA"][0], W["SWA"][1], rws1, SWA_T)
o1 = torch.empty(1, 32, 512, dtype=BF, device=dev)
line("4 decode SWA", [
    ("prep", tm(lambda: m.prep(cq1, LS["wq"], cqo1, kv1, LS["wkv"], rws1, SWA_T, E, RING, 1, 0, krow1)), fl_us(4000)),
    ("absorb", tm(lambda: m.q_absorb(q1, W["SWA"][0], W["SWA"][1], rws1, SWA_T)), fl_us(UKB(32))),
    ("core(512 keys)", tm(lambda: core(q576, 0, 32, LS["sink"], E, krow1, rws1, ring, RING, 1, 0, 0)), fl_us(512 * 1152)),
    ("out", tm(lambda: m.out(o1, W["SWA"][2], W["SWA"][3], g1)), fl_us(UVB(32))),
    ("ring", tm(lambda: m.ring_store(krow1, rws1, ring, RING)), fl_us(1152))])

# prefill 4096 rows at 32K (hot, median of 5)
F2 = 2 * 1088  # flops per (row, head, key): 576 + 512 MACs
own = int((((listp[listp >= 0] >> 8) & 1) == 0).sum())
o16 = torch.empty(NP, 16, 512, dtype=BF, device=dev)
fk = torch.empty(NP, 576, dtype=BF, device=dev)
line("4 prefill DSA 4096@32K", [
    ("prep", tm(lambda: m.prep(cqq, LD["wq"], fc, kvq, LD["wkv"], rwp, DSA_T, sp0, 0, 2, 0, E), 5, False), fl_us(NP * 4000)),
    ("absorb", tm(lambda: m.q_absorb(qq, W["DSA"][0], W["DSA"][1], rwp, DSA_T), 5, False),
     fl_us(UKB(32), NP * 32 * 192 * 512 * 2)),
    (f"core({own / NP:.0f} keys/row)", tm(lambda: core(q32, 0, 32, LD["sink"], listp, E, rwp, sp0, 0, 2, 0, 2), 5, False),
     fl_us(0, own * 32 * F2)),
    ("merge2", tm(lambda: m.merge2(ref_p[0], ref_p[0], LD["sink"][:16].contiguous()), 5, False), fl_us(NP * SLAB * 8)),
    ("out", tm(lambda: m.out(o16, W["DSA"][2], W["DSA"][3], gq[:, :16 * 256].contiguous()), 5, False),
     fl_us(UVB(16), NP * 16 * 512 * 256 * 2))])
say("4 prefill DSA 4096@32K", f"core with exact_p {tm(lambda: core(q32, 0, 32, LD['sink'], listp, E, rwp, sp0, 0, 2, 0, 2, xp=True), 5, False):.1f} µs "
    f"(FLOP floor {fl_us(0, own * 32 * (F2 + 2 * 512)):.1f})")
nk = sum(min(p + 1, 512) for p in posp)
o32p = torch.empty(NP, 32, 512, dtype=BF, device=dev)
line("4 prefill SWA 4096@32K", [
    ("prep", tm(lambda: m.prep(cqq, LS["wq"], fc, kvq, LS["wkv"], rwsp, SWA_T, E, RING, 1, 0, fk), 5, False),
     fl_us(NP * 4000)),
    ("absorb", tm(lambda: m.q_absorb(qq, W["SWA"][0], W["SWA"][1], rwsp, SWA_T), 5, False),
     fl_us(UKB(32), NP * 32 * 192 * 512 * 2)),
    ("core(512 keys/row)", tm(lambda: core(q32, 0, 32, LS["sink"], E, krowp, rwsp, ringp, RING, 1, 0, 0), 5, False),
     fl_us(0, nk * 32 * F2)),
    ("out", tm(lambda: m.out(o32p, W["SWA"][2], W["SWA"][3], gq), 5, False), fl_us(UVB(32), NP * 32 * 512 * 256 * 2)),
    ("ring", tm(lambda: m.ring_store(krowp, rwsp, ringp, RING), 5, False), fl_us(RING * 1152 * 2))])
say("attn", "ALL OK" if ok_all else "FAILURES above")
sys.exit(0 if ok_all else 1)
