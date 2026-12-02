#!/usr/bin/env python3
"""test_attn_pf.py — prefill attn_core patches under the prefill rule (11-28: own key tiling, not decode's bits), rank-0
view of TP2 on one GPU. For each patch (vs the current default path):
 (a) accuracy vs an fp64 reference (dense softmax over the row's keys + sink): DSA final, DSA split (rank 0 + rank 1
     partials merged by attn_merge2), SWA (ring + step rows) — max / median over (row, head) of max|Δ| / max|ref|, the
     patch's next to the current kernel's (bf16 P: within 1.25× of it; exact_p, a gate diagnostic: < 3e-5); and a torch
     fp32 emulation of the three softmax forms (chunk-folded base, one online softmax, P2025's per-tile reference)
 (b) batch invariance: rows of an 8192-row call bitwise equal in calls of 65 / 100 (shuffled) / 1000 (shuffled) / 4096
 (c) determinism: the 8192-row call repeated, bitwise
 (d) ms per call (hot, median): 4096 rows @0 / 32K / 128K, DSA partials (rank 0) + SWA (32 heads), and a 4096-row
     chunk's sum 12 DSA + 30 SWA layers
  tools/agent.sh pfattn --gpu python3 engine/tests/test_attn_pf.py --model /models/Hy4-flash-EXL3-4bpw [--patch attn_pf3]"""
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
ap.add_argument("--patch", default="attn_pf3")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--time-only", action="store_true")
ap.add_argument("--emul-only", action="store_true")
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/core/kv_pool.cc", "src/model/patches.cc"], log=a.log, ldflags=["-lcuda"])
dev = "cuda"
BF, F32, I32 = torch.bfloat16, torch.float32, torch.int32
DSA_T, SWA_T, RING = 1e7, 1e4, 520
E = torch.empty(0, device=dev)
torch.manual_seed(0)
gen = torch.Generator().manual_seed(1)
ok_all = True


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def check(tag, cond, msg):
    global ok_all
    ok_all &= bool(cond)
    say(tag, ("ok   " if cond else "FAIL ") + msg)


from safetensors import safe_open  # noqa: E402

wmap = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(a.model, wmap[name]), "pt") as fh:
        return fh.get_tensor(name).to(dev)


SINK_D = get("model.layers.0.self_attn.learnable_sink_param").float().contiguous()
SINK_S = get("model.layers.2.self_attn.learnable_sink_param").float().contiguous()[:32].contiguous()
WKV_D = get("model.layers.0.self_attn.kv_a_layernorm.weight").to(BF).contiguous()
WKV_S = get("model.layers.2.self_attn.kv_a_layernorm.weight").to(BF).contiguous()


def core(q, sink, lst, krow, rows, cache, ring, split, rank, mode, xp=False):
    return m.core(q, 0, 32, sink, lst, krow, rows, cache, ring, split, rank, mode, xp)


def rows_t(rows):
    return torch.tensor(rows, dtype=I32, device=dev).view(-1, 5)


def dec_rows(pos):
    return rows_t([(int(p), 0, i, int(p), int(p)) for i, p in enumerate(pos)])


def dsa_list(p, prev=None, keep=0.0):
    """IndexPool-shaped list of position p (511 groups of 4 + the open group; all below 2048). prev / keep: reuse that
    fraction of the previous row's groups (neighbour-correlated selections)."""
    if p < 2048:
        idx = torch.arange(p + 1)
        g = None
    else:
        U = p // 4
        if prev is not None and keep > 0:
            kp = prev[torch.rand(len(prev), generator=gen) < keep]
            kp = kp[kp < U]
            pool = torch.ones(U, dtype=torch.bool)
            pool[kp] = False
            cand = pool.nonzero().flatten()
            new = cand[torch.randperm(len(cand), generator=gen)[:511 - len(kp)]]
            g = torch.cat([kp, new]).sort().values
        else:
            g = torch.randperm(U, generator=gen)[:511].sort().values
        idx = torch.cat([(g[:, None] * 4 + torch.arange(4)).flatten(), torch.arange(4 * U, p + 1)])
    out = torch.full((2048,), -1, dtype=I32)
    out[:len(idx)] = idx.to(I32)
    return out, g


def lists_for(pos, keep=0.0):
    out, prev = [], None
    for p in pos:
        li, prev = dsa_list(p, prev, keep)
        out.append(li)
    return torch.stack(out).to(dev)


def split_cache(full, rank):
    T = full.shape[1]
    c = torch.zeros(1, (T + 511) // 512 * 256, 576, dtype=BF, device=dev)
    t = torch.arange(T, device=dev)
    own = ((t >> 8) & 1) == rank
    c[0, ((t[own] >> 9) << 8) | (t[own] & 255)] = full[0, t[own]]
    return c


def make(ctx, NP, keep=0.0, real_rows=True):
    """one sequence: NP step rows ending at position ctx − 1; DSA cache (single rank + rank 0 / 1 split) and lists;
    SWA step rows + ring of the 520 positions before"""
    p0 = ctx - NP
    if real_rows:  # kv_a_layernorm'd latent rows + RoPE'd k_pe (attn_prep) of random raw kv
        raw = (torch.randn(ctx, 640, device=dev) * 2).to(BF)
        full = torch.zeros(1, ctx, 576, dtype=BF, device=dev)
        m.prep(E, E, E, raw, WKV_D, dec_rows(torch.arange(ctx)), DSA_T, full, 0, 1, 0, E)
    else:
        full = (torch.randn(1, ctx, 576, device=dev) * 0.7).to(BF)
    pos = list(range(p0, ctx))
    d = dict(full=full, sp=[split_cache(full, 0), split_cache(full, 1)], list=lists_for(pos, keep), rows=dec_rows(pos),
             pos=pos, p0=p0)
    ring = torch.zeros(1, RING, 576, dtype=BF, device=dev)
    for p in range(max(0, p0 - RING), p0):
        ring[0, p % RING] = full[0, p]
    d.update(krow=full[0, p0:].contiguous(), ring=ring, srows=rows_t([(p, 0, 0, p0, ctx - 1) for p in pos]))
    return d


def realistic_q(K, R, peaky=True):
    """q576 [R, 32, 576]: score std ≈ 2.5 against the rows; every 4th head +8 on one key (peaky softmax)"""
    q = torch.randn(R, 32, 576, device=dev)
    sd = ((q[:4].reshape(-1, 576) @ K[:4096].float().T) / 16).std()
    q = q * (2.5 / sd)
    if peaky:
        j = torch.randint(0, K.shape[0], (R,), generator=gen)
        kj = K[j].float()
        q[:, ::4] += (kj * (8 * 16 / kj.pow(2).sum(-1, keepdim=True)))[:, None]
    return q.to(BF)


def ref64(q, sink, keys_of, ids):
    """fp64 dense softmax + sink over each row's key set → [len(ids), 32, 512]"""
    out = []
    for i in ids:
        K = keys_of(i).double()
        s = (q[i].double() @ K.T) / 16.0
        p = torch.softmax(torch.cat([s, sink.double()[:, None]], 1), 1)[:, :-1]
        out.append(p @ K[:, :512])
    return torch.stack(out)


def hrel(got, ref):
    d = (got.double() - ref).abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)
    return d.max().item(), d.median().item()


def with_patch(on, fn):
    m.set_patch(a.patch, on)
    try:
        return fn()
    finally:
        m.set_patch(a.patch, False)


def bits(x):
    return x.view(torch.int16) if x.element_size() == 2 else x.view(I32)


def same(x, y):
    return torch.equal(bits(x), bits(y))


# ==== (a) accuracy vs fp64 ===========================================================================================
if not a.time_only:
    NA = 1024
    for ctx in ((32768,) if a.emul_only else (4096, 32768)):
        d = make(ctx, NA)
        q = realistic_q(d["full"][0], NA)
        ids = list(range(0, NA, NA // 64)) + [NA - 1]
        kf = d["full"][0]
        lst = d["list"]

        def dkeys(i):
            li = lst[i]
            return kf[li[li >= 0].long()]

        def skeys(i):
            p = d["pos"][i]
            return kf[max(0, p - 511):p + 1]
        rd, rs = ref64(q, SINK_D, dkeys, ids), ref64(q, SINK_S, skeys, ids)
        if ctx == 32768:  # torch emulation of the two arithmetics (bf16 P): chunk-folded (base) vs one online softmax
            torch.backends.cuda.matmul.allow_tf32 = False
            em = {}
            for chunk in (128, None, "tile"):
                outs = []
                for i in ids:
                    K = dkeys(i).float()
                    S_ = (q[i].float() @ K.T) * 0.0625
                    sink = SINK_D[:32]
                    cuts = list(range(0, K.shape[0], chunk if chunk == 128 else 1 << 30)) + [K.shape[0]]
                    am = torch.full((32,), -float("inf"), device=dev)
                    al = torch.zeros(32, device=dev)
                    ac = torch.zeros(32, 512, device=dev)
                    for c0, c1 in zip(cuts[:-1], cuts[1:]):
                        mm = torch.full((32,), -float("inf"), device=dev)
                        ll = torch.zeros(32, device=dev)
                        oo = torch.zeros(32, 512, device=dev)
                        rp_ = torch.full((32,), -float("inf"), device=dev)
                        TS = 16 if chunk == "tile" else 32
                        for t0 in range(c0, c1, TS):
                            st = S_[:, t0:min(t0 + TS, c1)]
                            mt_ = st.amax(1)
                            mn = torch.maximum(mm, mt_)
                            f = torch.exp(mm - mn)
                            if chunk == "tile":  # P against the tile's max (P2025): o kept against ref
                                ref_ = torch.where((mm - mt_) > 64, mn, mt_)
                                pl_ = torch.exp(st - ref_[:, None])
                                ll = ll * f + pl_.sum(1) * torch.exp(ref_ - mn)
                                oo = oo * torch.exp(rp_ - ref_)[:, None] + pl_.bfloat16().float() @ K[t0:min(t0 + TS, c1), :512]
                                rp_ = ref_
                            else:
                                pp = torch.exp(st - mn[:, None])
                                ll = ll * f + pp.sum(1)
                                oo = oo * f[:, None] + pp.bfloat16().float() @ K[t0:min(t0 + TS, c1), :512]
                            mm = mn
                        if chunk == "tile":
                            oo = oo * torch.exp(rp_ - mm)[:, None]
                        M_ = torch.maximum(am, mm)
                        fa, fb = torch.exp(am - M_), torch.exp(mm - M_)
                        ac = ac * fa[:, None] + oo * fb[:, None]
                        al = al * fa + ll * fb
                        am = M_
                    Mx = torch.maximum(am, sink)
                    aa = torch.exp(am - Mx)
                    outs.append(ac * aa[:, None] / (al * aa + torch.exp(sink - Mx))[:, None])
                em[chunk] = hrel(torch.stack(outs), rd)
            if a.emul_only:
                say("a emul", f"chunk128 {em[128]} · one {em[None]} · tile {em['tile']}")
                sys.exit(0)
            say("a emul", f"@32K DSA final, torch fp32 emulation vs fp64 (max/median): chunks of 128 folded "
                f"{em[128][0]:.2e}/{em[128][1]:.1e} · one online softmax {em[None][0]:.2e}/{em[None][1]:.1e} · "
                f"one softmax, P per 16-key tile max {em['tile'][0]:.2e}/{em['tile'][1]:.1e}")
        ix = torch.tensor(ids, device=dev)
        for xp in (False, True):
            res = {}
            for on in (False, True):
                o, o32 = with_patch(on, lambda: core(q, SINK_D, lst, E, d["rows"], d["full"], 0, 1, 0, 1, xp))
                parts = with_patch(on, lambda: [core(q, SINK_D, lst, E, d["rows"], d["sp"][r], 0, 2, r, 2, xp)[0]
                                                for r in range(2)])
                mg = torch.cat([m.merge2(parts[0][h], parts[1][h], SINK_D[16 * h:16 * h + 16].contiguous())[1]
                                for h in range(2)], 1)
                so, so32 = with_patch(on, lambda: core(q, SINK_S, E, d["krow"], d["srows"], d["ring"], RING, 1, 0, 1, xp))
                res[on] = (hrel(o32[ix], rd), hrel(mg[ix], rd), hrel(so32[ix], rs), hrel(o[ix].float(), rd))
            f = lambda v: f"{v[0]:.2e}/{v[1]:.1e}"  # noqa: E731
            worst = max(res[True][k][0] / max(res[False][k][0], 1e-12) for k in range(4))
            # bf16 P (serving): at the current kernel's level; exact_p (HY4_EXACT_P gate diagnostic): fp32 order
            check("a fp64", worst < 1.25 if not xp else max(res[True][k][0] for k in range(3)) < 3e-5,
                  f"@{ctx // 1024}K {NA} rows{' exact_p' if xp else ''}, max/median rel (current → {a.patch}): "
                  f"DSA final {f(res[False][0])} → {f(res[True][0])} · DSA split merged {f(res[False][1])} → "
                  f"{f(res[True][1])} · SWA {f(res[False][2])} → {f(res[True][2])} · DSA final bf16 "
                  f"{f(res[False][3])} → {f(res[True][3])}  (worst ratio {worst:.2f})")
        del d

# ==== (b) batch invariance, (c) determinism ==========================================================================
if not a.time_only:
    NB_ = 8192
    for ctx, keep in ((8192, 0.0), (40960, 0.0), (40960, 0.9)):
        d = make(ctx, NB_, keep, real_rows=False)
        q = (torch.randn(NB_, 32, 576, device=dev) * 0.15).to(BF)
        lst = d["list"]
        calls = {
            "DSA part": lambda q_, l_, r_, sr_: core(q_, SINK_D, l_, E, r_, d["sp"][0], 0, 2, 0, 2),
            "DSA part r1": lambda q_, l_, r_, sr_: core(q_, SINK_D, l_, E, r_, d["sp"][1], 0, 2, 1, 2),
            "DSA final": lambda q_, l_, r_, sr_: core(q_, SINK_D, l_, E, r_, d["full"], 0, 1, 0, 1),
            "DSA part xp": lambda q_, l_, r_, sr_: m.core(q_, 0, 32, SINK_D, l_, E, r_, d["sp"][0], 0, 2, 0, 2, True),
            "SWA": lambda q_, l_, r_, sr_: core(q_, SINK_S, E, d["krow"], sr_, d["ring"], RING, 1, 0, 1),
            "SWA xp": lambda q_, l_, r_, sr_: m.core(q_, 0, 32, SINK_S, E, d["krow"], sr_, d["ring"], RING, 1, 0, 1, True),
        }
        bad, n_ok = [], 0
        m.set_patch(a.patch, True)
        for name, fn in calls.items():
            full = [x.clone() for x in fn(q, lst, d["rows"], d["srows"])]
            again = fn(q, lst, d["rows"], d["srows"])
            if not all(same(x, y) for x, y in zip(full, again)):
                bad.append(f"{name} repeat")
            for nsub in (65, 100, 1000, 4096):
                if nsub in (100, 1000):  # shuffled rows
                    sel = torch.randperm(NB_, generator=gen)[:nsub].to(dev)
                else:
                    sel = torch.arange(1000, 1065, device=dev) if nsub == 65 else torch.arange(nsub, device=dev)
                sub = fn(q[sel].contiguous(), lst[sel].contiguous(), d["rows"][sel].contiguous(), d["srows"][sel].contiguous())
                for x, y in zip(sub, full):
                    yy = y[:, sel] if name.startswith("DSA part") else y[sel]
                    if not same(x, yy):
                        bad.append(f"{name} M={nsub}")
                        break
                else:
                    n_ok += 1
        m.set_patch(a.patch, False)
        check("b invariance", not bad, f"@{ctx // 1024}K{' lists 90% shared with the previous row' if keep else ''}: "
              f"rows of the 8192-row call == the same rows in calls of 65 / 100 (shuffled) / 1000 (shuffled) / 4096, "
              f"bitwise, and the 8192-row call repeated ({n_ok} of {4 * len(calls)} ok)" + (": " + ", ".join(bad) if bad else ""))
        del d

# ==== (d) ms per call =================================================================================================
if not a.no_time:
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def tm(fn, n=7):
        fn()
        ts = []
        for _ in range(n):
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)
    NP = 4096
    tot = {False: [], True: []}
    for ctx, keep, tag in ((4096, 0.0, "@0"), (32768, 0.0, "@32K"), (131072, 0.0, "@128K"), (131072, 0.9, "@128K corr")):
        d = make(ctx, NP, keep, real_rows=False)
        q = (torch.randn(NP, 32, 576, device=dev) * 0.15).to(BF)
        r = {}
        for on in (False, True):
            m.set_patch(a.patch, on)
            r[(on, "dsa")] = tm(lambda: core(q, SINK_D, d["list"], E, d["rows"], d["sp"][0], 0, 2, 0, 2))
            r[(on, "dsa1")] = tm(lambda: core(q, SINK_D, d["list"], E, d["rows"], d["sp"][1], 0, 2, 1, 2))
            r[(on, "swa")] = tm(lambda: core(q, SINK_S, E, d["krow"], d["srows"], d["ring"], RING, 1, 0, 0))
        m.set_patch(a.patch, False)
        own = int((((d["list"][d["list"] >= 0] >> 8) & 1) == 0).sum()) / NP
        say("d ms", f"4096 rows {tag}: DSA partials rank 0 ({own:.0f} keys/row) {r[(False, 'dsa')]:.2f} → "
            f"{r[(True, 'dsa')]:.2f} · rank 1 {r[(False, 'dsa1')]:.2f} → {r[(True, 'dsa1')]:.2f} · SWA "
            f"{r[(False, 'swa')]:.2f} → {r[(True, 'swa')]:.2f} ms")
        if keep == 0.0:
            for on in (False, True):
                tot[on].append(12 * max(r[(on, "dsa")], r[(on, "dsa1")]) + 30 * r[(on, "swa")])
        del d
    say("d ms", "4096-row chunk, 12 DSA (slower rank) + 30 SWA layers @0 / 32K / 128K: " +
        " · ".join(f"{x:.0f} → {y:.0f}" for x, y in zip(tot[False], tot[True])) + " ms")
say("attn_pf", "ALL OK" if ok_all else "FAILURES above")
sys.exit(0 if ok_all else 1)
