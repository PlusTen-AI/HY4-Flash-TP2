#!/usr/bin/env python3
"""test_attn_dec.py — decode / verify attn_core (M ≤ 64, the chunk path) and its patches (P29x), one GPU:
1. bitwise: each P29x patch on vs off (the base), M = 1 … 64, DSA partial (split 2, rank 0) / final (split 1, + o32,
   exact_p) at 8K / 128K, SWA (ring + step rows, + o32, exact_p)
2. µs per call (CUDA events, median of 15; L2 flushed, then a spin predecessor so the launch is hidden): M = 1 / 6,
   DSA partial at 8K / 128K and SWA, base → patches
  tools/agent.sh attndec --gpu python3 engine/tests/test_attn_dec.py"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-attn.log")
ap.add_argument("--patches", default="attn_dec,attn_kvb12,attn_mrow", help="comma list of patch names to compare with the base")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--model", default="", help="checkpoint dir: also the kv_b 12-bit fit (section 3)")
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/core/kv_pool.cc", "src/model/patches.cc"], log=a.log,
             ldflags=["-lcuda"])
dev = "cuda"
BF, F32, I32 = torch.bfloat16, torch.float32, torch.int32
DSA_T, SWA_T, RING = 1e7, 1e4, 520
E = torch.empty(0, device=dev)
m.dec_step(True)  # decode / verify rows at any M (M ≥ 65: never the prefill-rule P2025)
gen = torch.Generator().manual_seed(7)
torch.manual_seed(7)
PATCHES = [p for p in a.patches.split(",") if p]
ROWS128 = ("attn_mrow",)  # patches also checked at M = 65 … 128 (decode / verify steps up to 128 rows)


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def rows_t(rows):
    return torch.tensor(rows, dtype=I32, device=dev).view(-1, 5)


def verify_rows(p0, n, slot=0):  # one sequence's verify block p0 … p0 + n − 1
    return rows_t([(p0 + j, slot, 0, p0, p0 + n - 1) for j in range(n)])


def dsa_lists(p0, n, ld=2048):
    """rows p0 … p0+n−1 of one sequence: the same 511 groups (most of a verify block's selection), each row's own tail"""
    U = p0 // 4
    g = torch.randperm(U, generator=gen)[:511].sort().values
    sel = (g[:, None] * 4 + torch.arange(4)).flatten()
    out = torch.full((n, ld), -1, dtype=I32)
    for j in range(n):
        p = p0 + j
        idx = torch.cat([sel, torch.arange(4 * U, p + 1)])[:ld]
        out[j, :len(idx)] = idx.to(I32)
    return out.to(dev)


def mixed_lists(M, ctx, ld=2048):  # M rows of several sequences (bitwise tests): independent selections, some holes
    out, pos = [], []
    for i in range(M):
        p = int(torch.randint(2048, ctx - 8, (1,), generator=gen)) if i % 5 else int(torch.randint(1, 2047, (1,), generator=gen))
        li = dsa_lists(p, 1, ld)[0] if p >= 2048 else torch.cat([torch.arange(p + 1, dtype=I32),
                                                                   torch.full((ld - p - 1,), -1, dtype=I32)]).to(dev)
        if i % 7 == 3:
            li[torch.randperm(min(p + 1, ld), generator=gen)[:9].to(dev)] = -1
        out.append(li)
        pos.append(p)
    return torch.stack(out), rows_t([(p, i % 3, i, p, p) for i, p in enumerate(pos)])


def q_rand(M, H, scale):
    return (torch.randn(M, H, 576, device=dev) * scale).to(BF)


def core(*args, xp=False):
    return m.core(*args, xp)


ok_all = True


def check(tag, cond, msg):
    global ok_all
    ok_all &= bool(cond)
    say(tag, ("ok   " if cond else "FAIL ") + msg)


def bits(ts):
    return [t.view(torch.int16) if t.element_size() == 2 else t.view(I32) for t in ts]


def same(x, y):
    return all(torch.equal(u, v) for u, v in zip(bits(x), bits(y)))


# ---- data -------------------------------------------------------------------------------------------------------
CTXS = (8192, 131072)
caches = {}
for ctx in CTXS:  # rank 0's half (split 2), single-rank full (split 1, 8K only)
    caches[ctx] = (torch.randn(3, ctx // 2 + 256, 576, device=dev) * 0.7).to(BF)
full8 = (torch.randn(3, 8192, 576, device=dev) * 0.7).to(BF)
ring = (torch.randn(3, RING, 576, device=dev) * 0.7).to(BF)


def swa_case(M, nseq=1):
    """nseq sequences of verify blocks (M rows total), positions ≥ 600 (or one at 300: window reaches 0)"""
    rows, krow = [], []
    per = [M // nseq + (1 if i < M % nseq else 0) for i in range(nseq)]
    for s, n in enumerate(per):
        if n == 0:
            continue
        p0 = 300 if s == 1 else 9000 + 37 * s
        r0 = len(rows)
        rows += [(p0 + j, s % 3, r0, p0, p0 + n - 1) for j in range(n)]
        krow.append((torch.randn(n, 576, device=dev) * 0.7).to(BF))
    return rows_t(rows), torch.cat(krow).contiguous()


# ---- 1. bitwise: patch vs base ----------------------------------------------------------------------------------
SINK = (torch.randn(32, device=dev) * 2).float()
KVB = {}  # P2023: (uk_hi, uv_hi, handle) of a random fp16-as-bf16 kv_b with real-like exponents (or the checkpoint's)


def kvb_rand():
    if "rand" not in KVB:
        w = (torch.randn(32 * 448, 512, device=dev) * 0.02).to(BF)
        w[torch.rand(w.shape, device=dev) < 1e-4] = 0  # some exceptions (zeros below the window)
        w.view(-1)[::50000] *= 1e-4
        kvb = w.to(torch.float16).contiguous()
        uk_hi, uk_lo, uv_hi, uv_lo, haslo = m.wkvb_prep(kvb)
        assert not haslo
        KVB["rand"] = (uk_hi, uv_hi, m.wkvb_pack12(kvb))
    return KVB["rand"]


def calls(name, M, ctx, xp):
    """closures returning lists of output tensors on fixed inputs (made here once)"""
    out = []
    if name in ("attn_dec", "attn_mrow"):
        li, rw = mixed_lists(M, ctx)
        q = q_rand(M, 32, 0.15)
        out.append(lambda: core(q, 0, 32, SINK, li, E, rw, caches[ctx], 0, 2, 0, 2, xp=xp))  # DSA partial (engine)
        if ctx == 8192:
            out.append(lambda: core(q, 0, 32, SINK, li, E, rw, full8, 0, 1, 0, 1, xp=xp))  # DSA final + o32
        rs, kr = swa_case(M, 1 + M % 3)
        out.append(lambda: core(q, 0, 32, SINK, E, kr, rs, ring, RING, 1, 0, 1, xp=xp))  # SWA final + o32
    elif name == "attn_kvb12" and not xp and ctx == 8192:
        uk_hi, uv_hi, hd = kvb_rand()
        q = torch.randn(M, 32, 256, device=dev).to(BF)
        rw = verify_rows(9000, M)
        o = (torch.randn(M, 32, 512, device=dev) * 0.5).to(BF)
        gt = torch.randn(M, 32 * 256, device=dev).to(BF)
        out.append(lambda: [m.q_absorb12(q, uk_hi, rw, DSA_T, hd)])
    elif name == "dec_pdl" and not xp:  # P380: every decode attention kernel it launches as a programmatic dependent
        out += calls("attn_dec", M, ctx, xp)
        if ctx == 8192:
            uk_hi, uv_hi, _ = kvb_rand()
            q = torch.randn(M, 32, 256, device=dev).to(BF)
            rw = verify_rows(9000, M)
            o = (torch.randn(M, 32, 512, device=dev) * 0.5).to(BF)
            gt = torch.randn(M, 32 * 256, device=dev).to(BF)
            pa, pb = (torch.randn(M, 16 * 512 + 32, device=dev) for _ in range(2))
            pa[:, 16 * 512:] = pa[:, 16 * 512:].abs()
            pb[:, 16 * 512:] = pb[:, 16 * 512:].abs()
            cq, kv = torch.randn(M, 1024, device=dev).to(BF), torch.randn(M, 640, device=dev).to(BF)
            wq, wkv = torch.randn(1024, device=dev).to(BF), torch.randn(512, device=dev).to(BF)
            rs, kr = swa_case(M, 1 + M % 3)

            def prep():
                cqo, krow = torch.empty(M, 1024, device=dev, dtype=BF), torch.empty(M, 576, device=dev, dtype=BF)
                m.prep(cq, wq, cqo, kv, wkv, rw, DSA_T, E, 0, 1, 0, krow)
                return [cqo, krow]

            def store():
                c = ring.clone()
                m.ring_store(kr, rs, c, RING)
                return [c]
            out += [lambda: [m.q_absorb(q, uk_hi, E, rw, DSA_T)], lambda: [m.out(o, uv_hi, E, gt)],
                    lambda: m.merge2(pa, pb, SINK[:16].contiguous()), prep, store]
    return out


for name in PATCHES:
    res, good, n = [], True, 0
    for M in (1, 2, 3, 5, 6, 7, 11, 16, 17, 23, 24, 40, 64) + ((65, 96, 127, 128) if name in ROWS128 else ()):
        for ctx in CTXS:
            for xp in (False, True):
                if xp and (ctx != 8192 or M not in (1, 6, 23)):
                    continue
                for i, fn in enumerate(calls(name, M, ctx, xp)):
                    m.set_patch(name, False)
                    b = [t.clone() for t in fn()]
                    m.set_patch(name, True)
                    p = fn()
                    eq = same(b, p)
                    good &= eq
                    n += 1
                    if not eq:
                        res.append(f"M={M} {ctx >> 10}K{' xp' if xp else ''} call {i} DIFF")
    m.set_patch(name, False)
    check("1 " + name, good and n > 0, f"patch vs base bitwise, {n} calls, M = 1 … 64 (attn_dec: × 8K / 128K, DSA "
          "partial split 2, DSA final + o32, SWA + o32, exact_p at M = 1 / 6 / 23; attn_kvb12: absorb, out 32 heads "
          "and heads 16…31)" + (": " + ", ".join(res[:12]) if res else ""))

# ---- 3. kv_b 12-bit fit (P013's per-row window: 16 exponents at the row's top; below it = exceptions) ----------
if a.model:
    import json
    from safetensors import safe_open
    wmap = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    tot = {"W_UK": [0, 0, 0], "W_UV": [0, 0, 0]}
    for L in range(42):
        nm = f"model.layers.{L}.self_attn.kv_b_proj.weight"
        with safe_open(os.path.join(a.model, wmap[nm]), "pt") as fh:
            w = fh.get_tensor(nm).to(dev)
        assert w.dtype == torch.float16, w.dtype
        H = w.shape[0] // 448
        bfw = w.float().to(BF)
        lo_nz = int((bfw.float() != w.float()).sum())
        w3 = bfw.view(H, 448, 512)
        for tag, wt in (("W_UK", w3[:, :192].transpose(1, 2)), ("W_UV", w3[:, 192:])):  # [H][N][K] as k_bmm reads
            u = wt.contiguous().view(torch.int16).int() & 0xFFFF
            u = u.reshape(-1, u.shape[-1])
            e2 = ((u >> 7) & 0xFF) >> 1
            b = (e2.amax(1, keepdim=True) - 7).clamp_min(0)
            tot[tag][0] += int((e2 < b).sum())
            tot[tag][1] += u.numel()
            tot[tag][2] += lo_nz
    if "attn_kvb12" in PATCHES:  # the 12-bit copies of two real layers (DSA 0, SWA 2): patch vs base bitwise
        bad, nc = [], 0
        for L in (0, 2):
            nm = f"model.layers.{L}.self_attn.kv_b_proj.weight"
            with safe_open(os.path.join(a.model, wmap[nm]), "pt") as fh:
                kvb = fh.get_tensor(nm).to(dev)[:32 * 448].contiguous()
            uk_hi, _, uv_hi, _, _ = m.wkvb_prep(kvb)
            hd = m.wkvb_pack12(kvb)
            if hd < 0:
                bad.append(f"layer {L}: not packed")
                continue
            for M in (1, 6, 16, 17, 64):
                q = torch.randn(M, 32, 256, device=dev).to(BF)
                o = (torch.randn(M, 32, 512, device=dev) * 0.5).to(BF)
                gt = torch.randn(M, 32 * 256, device=dev).to(BF)
                rw = verify_rows(9000, M)
                for fn in (lambda: [m.q_absorb12(q, uk_hi, rw, DSA_T, hd)],):
                    m.set_patch("attn_kvb12", False)
                    b = [t.clone() for t in fn()]
                    m.set_patch("attn_kvb12", True)
                    nc += 1
                    if not same(b, fn()):
                        bad.append(f"layer {L} M={M}")
            m.set_patch("attn_kvb12", False)
        check("3 kv_b", not bad, f"attn_kvb12 on the checkpoint's kv_b (layers 0, 2): {nc} absorb calls patch vs "
              "base bitwise" + (": " + ", ".join(bad) if bad else ""))
    for tag, (x, n, lz) in tot.items():
        say("3 kv_b", f"{tag} 42 layers: fp16 values not exactly bf16 {lz} · 12-bit window exceptions {x} of {n} "
            f"({100 * x / n:.4f} %)")

if a.no_time:
    say("attn_dec", "ALL OK" if ok_all else "FAILURES above")
    sys.exit(0 if ok_all else 1)

# ---- 2. µs per call ---------------------------------------------------------------------------------------------
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def tm(fn, warm, n=15):
    """L2 flushed, the call's own inputs rewritten (as its predecessors in a step leave them in L2), then a spin
    predecessor so the call is enqueued behind it; events around the call only"""
    ts = []
    for _ in range(n):
        m.flush()
        for t in warm:
            t.add_(0)
        torch.cuda._sleep(200000)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts) * 1e3


cases = []  # (tag, fn, warm tensors, patch)
for M in (1, 6):
    for ctx in CTXS:
        p0 = ctx - 8
        li = dsa_lists(p0, M)
        own = int((((li[li >= 0] >> 8) & 1) == 0).sum()) // M
        rw = verify_rows(p0, M)
        q = q_rand(M, 32, 0.15)
        cases.append((f"DSA part M={M} {ctx >> 10}K ({own} keys/row, floor {own * 1152 / 273e3:.1f})",
                      (lambda q=q, li=li, rw=rw, ctx=ctx: core(q, 0, 32, SINK, li, E, rw, caches[ctx], 0, 2, 0, 2)),
                      [q, li, rw], "attn_dec"))
    rs, kr = swa_case(M)
    q = q_rand(M, 32, 0.15)
    cases.append((f"SWA M={M} (floor {512 * 1152 / 273e3:.1f})",
                  (lambda q=q, rs=rs, kr=kr: core(q, 0, 32, SINK, E, kr, rs, ring, RING, 1, 0, 0)), [q, rs, kr],
                  "attn_dec"))
if "attn_kvb12" in PATCHES:
    uk_hi, uv_hi, hd = kvb_rand()
    for M in (1, 6):
        q = torch.randn(M, 32, 256, device=dev).to(BF)
        rw = verify_rows(9000, M)
        o = (torch.randn(M, 32, 512, device=dev) * 0.5).to(BF)
        o16 = o[:, 16:].contiguous()
        gt = torch.randn(M, 32 * 256, device=dev).to(BF)
        g16 = gt[:, 16 * 256:].contiguous()
        cases.append((f"absorb 32 heads M={M} (floor 12-bit {32 * 512 * 192 * 1.5 / 273e3:.1f})",
                      (lambda q=q, rw=rw: m.q_absorb12(q, uk_hi, rw, DSA_T, hd)), [q, rw], "attn_kvb12"))
for tag, fn, warm, nm in cases:
    if nm not in PATCHES:
        continue
    fn()
    m.set_patch(nm, False)
    t0 = tm(fn, warm)
    m.set_patch(nm, True)
    t1 = tm(fn, warm)
    m.set_patch(nm, False)
    say("2 µs", f"{tag}: base {t0:.1f} → {nm} {t1:.1f}")
say("attn_dec", "ALL OK" if ok_all else "FAILURES above")
sys.exit(0 if ok_all else 1)
