#!/usr/bin/env python3
"""test_attn_conc.py — the attention side of a concurrent verify step (B sequences × ≤ 6 rows, each at its own length),
one GPU, rank 0's shapes of the TP2 split: DSA (IndexPool scores + local top-511 + merge, sparse MLA partial over this
rank's positions, merge2 of 16 heads, W_UV 16 heads), SWA (32 heads, window 512, W_UV 32 heads), the absorb (W_UK, 32
heads), prep (+ DSA cache rows) and the ring store. Patches 56x (attnmid).
1. bitwise: every row of a B-sequence step (B = 2 … 21, mixed lengths, 1…6 rows a sequence, holes) equals the same row
   computed in its own sequence's step alone (the current decode path), patches on; attn_core DSA partial (split 2) /
   final + o32 (split 1), SWA + o32, exact_p; idx_select + idx_merge on random e4m3 pools (both ranks).
2. µs per call (CUDA events, median; L2 flushed, a spin predecessor) at B = 1 / 4 / 8 / 16 × 6 rows, contexts mixed
   2K…32K and all at 8K, and the step estimate 12 × DSA + 30 × SWA pieces, against the bytes floor.
  tools/agent.sh attnmid --gpu python3 engine/tests/test_attn_conc.py"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-attn-conc.log")
ap.add_argument("--patches", default="", help="comma list: patches compared with the defaults (timing: off → on)")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--no-bits", action="store_true")
ap.add_argument("--bs", default="1,4,8,16")
ap.add_argument("--n", type=int, default=15)
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/core/kv_pool.cc", "src/model/patches.cc"], log=a.log,
             ldflags=["-lcuda"])
mi = ext.load("indexpool", ["src/kernels/indexpool/indexpool.cu", "src/core/kv_pool.cc", "src/model/patches.cc"],
              log=a.log, ldflags=["-lcuda"])
dev = "cuda"
BF, F32, I32 = torch.bfloat16, torch.float32, torch.int32
DSA_T, SWA_T, RING = 1e7, 1e4, 520
E = torch.empty(0, device=dev)
gen = torch.Generator().manual_seed(11)
torch.manual_seed(11)
PATCHES = [p for p in a.patches.split(",") if p]
IDX_P = {"idx_mdec"}  # patches of the IndexPool module (the rest: attn)
m.dec_step(True)  # every step here is a decode / verify step (M ≥ 65: never the prefill-rule P2025)


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def setp(name, on):
    (mi if name in IDX_P else m).set_patch(name, on)


ok_all = True


def check(tag, cond, msg):
    global ok_all
    ok_all &= bool(cond)
    say(tag, ("ok   " if cond else "FAIL ") + msg)


def bits(t):
    return t.contiguous().view(torch.uint8)


# ---- a step: B sequences (p0, n rows) -----------------------------------------------------------------------------
class Step:
    def __init__(self, seqs, slots=None, holes=False):
        self.seqs = seqs  # [(p0, n)]
        self.B = len(seqs)
        self.slots = slots or list(range(self.B))
        self.M = sum(n for _, n in seqs)
        rows, isq, r0 = [], [], 0
        for b, (p0, n) in enumerate(seqs):
            rows += [(p0 + j, self.slots[b], r0, p0, p0 + n - 1) for j in range(n)]
            isq.append((self.slots[b], p0, r0, n))
            r0 += n
        self.rows = torch.tensor(rows, dtype=I32, device=dev).view(-1, 5)
        self.isq = torch.tensor(isq, dtype=I32, device=dev).view(-1, 4)
        self.max_pos = max(p0 + n - 1 for p0, n in seqs)
        lists = []
        for p0, n in seqs:  # DSA lists: one 511-group selection a sequence (a verify block's), each row's own tail
            U = p0 // 4
            g = torch.randperm(U, generator=gen)[:511].sort().values
            sel = (g[:, None] * 4 + torch.arange(4)).flatten()
            for j in range(n):
                li = torch.full((2048,), -1, dtype=I32)
                idx = torch.cat([sel, torch.arange(4 * U, p0 + j + 1)])[:2048]
                li[:len(idx)] = idx.to(I32)
                if holes and j % 3 == 1:
                    li[torch.randperm(len(idx), generator=gen)[:7]] = -1
                lists.append(li)
        self.list = torch.stack(lists).to(dev)

    def sub(self, b):
        """sequence b alone: (row slice, its own Step-like rows / lists)"""
        r0 = sum(n for _, n in self.seqs[:b])
        n = self.seqs[b][1]
        p0 = self.seqs[b][0]
        rows = torch.tensor([(p0 + j, self.slots[b], 0, p0, p0 + n - 1) for j in range(n)], dtype=I32,
                            device=dev).view(-1, 5)
        isq = torch.tensor([(self.slots[b], p0, 0, n)], dtype=I32, device=dev).view(-1, 4)
        return slice(r0, r0 + n), rows, isq, self.list[r0:r0 + n].contiguous(), p0 + n - 1


def ctx_mix(B, kind):
    if kind == "8k":
        return [8192 + 3 * b for b in range(B)]
    if B == 1:
        return [8192]
    return [int(2048 * 16 ** (b / (B - 1))) // 4 * 4 + b for b in range(B)]  # 2K … 32K, geometric


MAXCTX = 32768 + 64
SINK = (torch.randn(32, device=dev) * 2).float()


def caches(B):
    dsa2 = (torch.randn(B, MAXCTX // 2 + 512, 576, device=dev) * 0.7).to(BF)  # rank 0 of the position split
    ring = (torch.randn(B, RING, 576, device=dev) * 0.7).to(BF)
    return dsa2, ring


def core(q, li, kr, rows, cache, ring, split, mode, xp=False):
    return m.core(q, 0, 32, SINK, li, kr, rows, cache, ring, split, 0, mode, xp)


# IndexPool: random e4m3 pools of both ranks, B slots
def idx_pools(B, maxpos):
    out = []
    for rk in range(2):
        U = (maxpos + 1) // 4 + 1
        P, rem = U >> 6, U & 63
        ul = 64 * ((P - rk + 1) // 2 if P > rk else 0) + (rem if P % 2 == rk else 0)
        pages = (ul + 63) // 64 + 1
        pl = torch.empty(B, pages, 64 * 132, dtype=torch.uint8, device=dev)
        k = torch.randint(0, 0x7F, (B, pages, 8192), dtype=torch.uint8, device=dev)
        k |= torch.randint(0, 2, k.shape, device=dev, dtype=torch.uint8) << 7
        pl[:, :, :8192] = k
        sc = torch.exp2(torch.randint(-12, -6, (B, pages, 64), device=dev).float())
        pl[:, :, 8192:] = sc.view(torch.uint8).view(B, pages, 256)
        out.append(dict(pool=pl, tail=torch.zeros(B, 16, 128, dtype=BF, device=dev), rank=rk))
    return out


def idx_q(M):
    q8 = torch.randint(0, 0x7F, (M, 16, 128), dtype=torch.uint8, device=dev)
    q8 |= torch.randint(0, 2, q8.shape, device=dev, dtype=torch.uint8) << 7
    wq = (torch.rand(M, 16, device=dev) * 0.05).float()
    return q8, wq


IWS = None


def idx_sel(pl, q8, wq, isq, max_pos):
    global IWS
    M = q8.shape[0]
    if IWS is None:
        IWS = torch.empty(max(mi.ws_bytes(1, 1048575, 2), min(mi.ws_bytes(256, 1048575, 2), 512 << 20)),
                          dtype=torch.uint8, device=dev)  # the engine's (model.cc iws_bytes_)
    cand = torch.empty(M, 512, 2, dtype=I32, device=dev)
    mi.select(q8, wq, isq, max_pos, pl["pool"], pl["tail"], pl["rank"], 2, cand, IWS)
    return cand


def idx_mrg(c0, c1, isq):
    idx = torch.empty(c0.shape[0], 2048, dtype=I32, device=dev)
    mi.merge(torch.stack([c0, c1]), isq, idx)
    return idx


# ---- 1. bitwise: rows of a B-sequence step == the same rows in their own sequence's step ---------------------------
def bit_steps():
    out = []
    for B, kind in ((2, "mix"), (4, "mix"), (8, "8k"), (16, "mix"), (21, "mix")):
        ctx = ctx_mix(B, kind)
        ns = [(6, 1, 4, 6, 2, 5, 6, 3)[b % 8] for b in range(B)]
        if B == 21:
            ns = [6] * 21  # 126 rows
        ctx[0] = 700 if B == 4 else ctx[0]  # a sequence below 2048 (all groups, short list)
        out.append(Step(list(zip(ctx, ns)), slots=[(7 * b + 3) % B for b in range(B)], holes=B in (4, 16)))
    return out


if not a.no_bits:
    # 0. the workspace sized with P2026 off (the engine's load with the defaults), P2026 switched on afterwards (a
    # step_prof variant): B = 4 × 5 rows (M 20, the 11-28 integration crash: P2026 wrote past the workspace)
    m.set_patch("attn_mrow", False)
    wsz = (m.ws_bytes(64, 64, 2304), m.ws_bytes(128, 32, 2304))
    m.set_patch("attn_mrow", True)
    wsz += (m.ws_bytes(64, 64, 2304), m.ws_bytes(128, 32, 2304))
    m.set_patch("attn_mrow", False)
    check("0 ws", wsz[0] == wsz[2] and wsz[1] == wsz[3], f"attn_core_ws_bytes the same with attn_mrow off / on {wsz}")
    S = Step([(8192 + 3 * b, 5) for b in range(4)], slots=[3, 0, 2, 1])
    dsa2, ring = caches(4)
    q = (torch.randn(S.M, 32, 576, device=dev) * 0.15).to(BF)
    kr = (torch.randn(S.M, 576, device=dev) * 0.7).to(BF)
    base = [core(q, S.list, E, S.rows, dsa2, 0, 2, 2)[0], core(q, E, kr, S.rows, ring, RING, 1, 1)]  # allocates ws
    m.set_patch("attn_mrow", True)
    mrow = [core(q, S.list, E, S.rows, dsa2, 0, 2, 2)[0], core(q, E, kr, S.rows, ring, RING, 1, 1)]
    torch.cuda.synchronize()
    m.set_patch("attn_mrow", False)
    same = torch.equal(bits(base[0]), bits(mrow[0])) and all(torch.equal(bits(u), bits(v))
                                                                for u, v in zip(base[1], mrow[1]))
    check("0 ws", m.ws_intact() and same, f"B=4 M={S.M} attn_mrow on after the workspace: nothing past it written "
          f"({m.ws_intact()}), DSA part + SWA bits = base ({same})")
    del dsa2, ring
    for name in PATCHES:
        setp(name, True)
    bad, ncall = [], 0
    for S in bit_steps():
        B, M = S.B, S.M
        dsa2, ring = caches(B)
        full = (torch.randn(B, MAXCTX, 576, device=dev) * 0.7).to(BF)
        q = (torch.randn(M, 32, 576, device=dev) * 0.15).to(BF)
        kr = (torch.randn(M, 576, device=dev) * 0.7).to(BF)
        tag = f"B={B} M={M}"
        for xp in (False, True):
            if xp and B not in (4, 16):
                continue
            allp = core(q, S.list, E, S.rows, dsa2, 0, 2, 2, xp)[0]  # [2, M, slab]
            allf = core(q, S.list, E, S.rows, full, 0, 1, 1, xp)
            alls = core(q, E, kr, S.rows, ring, RING, 1, 1, xp)
            for b in range(B):
                sl, rows, isq, li, _ = S.sub(b)
                qq, kk = q[sl].contiguous(), kr[sl].contiguous()
                one = core(qq, li, E, rows, dsa2, 0, 2, 2, xp)[0]
                ncall += 3
                if not torch.equal(bits(one), bits(allp[:, sl])):
                    bad.append(f"{tag} seq {b} DSA part{' xp' if xp else ''}")
                f1 = core(qq, li, E, rows, full, 0, 1, 1, xp)
                if not all(torch.equal(bits(u), bits(v[sl])) for u, v in zip(f1, allf)):
                    bad.append(f"{tag} seq {b} DSA final{' xp' if xp else ''}")
                s1 = core(qq, E, kk, rows, ring, RING, 1, 1, xp)
                if not all(torch.equal(bits(u), bits(v[sl])) for u, v in zip(s1, alls)):
                    bad.append(f"{tag} seq {b} SWA{' xp' if xp else ''}")
        # absorb / out / merge2 / prep / ring store: row-wise kernels, B-step vs alone
        w = (torch.randn(32 * 448, 512, device=dev) * 0.02).to(torch.float16)
        uk_hi, uk_lo, uv_hi, uv_lo, haslo = m.wkvb_prep(w)
        lo = (uk_lo, uv_lo) if haslo else (E, E)
        qb = torch.randn(M, 32, 256, device=dev).to(BF)
        o = (torch.randn(M, 32, 512, device=dev) * 0.5).to(BF)
        gt = torch.randn(M, 32 * 256, device=dev).to(BF)
        pa, pb = (torch.randn(M, 16 * 512 + 32, device=dev) for _ in range(2))
        pa[:, 16 * 512:] = pa[:, 16 * 512:].abs()
        pb[:, 16 * 512:] = pb[:, 16 * 512:].abs()
        A_abs = m.q_absorb(qb, uk_hi, lo[0], S.rows, DSA_T)
        A_out32 = m.out(o, uv_hi, lo[1], gt)
        A_out16 = m.out(o[:, 16:].contiguous(), uv_hi[16:].contiguous(), lo[1][16:].contiguous() if haslo else E,
                        gt[:, 16 * 256:].contiguous())
        A_mg = m.merge2(pa, pb, SINK[:16].contiguous())
        for b in range(B):
            sl, rows, isq, li, _ = S.sub(b)
            ncall += 4
            if not torch.equal(bits(m.q_absorb(qb[sl].contiguous(), uk_hi, lo[0], rows, DSA_T)), bits(A_abs[sl])):
                bad.append(f"{tag} seq {b} absorb")
            if not torch.equal(bits(m.out(o[sl].contiguous(), uv_hi, lo[1], gt[sl].contiguous())), bits(A_out32[sl])):
                bad.append(f"{tag} seq {b} out32")
            if not torch.equal(bits(m.out(o[sl, 16:].contiguous(), uv_hi[16:].contiguous(),
                                          lo[1][16:].contiguous() if haslo else E, gt[sl, 16 * 256:].contiguous())),
                               bits(A_out16[sl])):
                bad.append(f"{tag} seq {b} out16")
            mg = m.merge2(pa[sl].contiguous(), pb[sl].contiguous(), SINK[:16].contiguous())
            if not all(torch.equal(bits(u), bits(v[sl])) for u, v in zip(mg, A_mg)):
                bad.append(f"{tag} seq {b} merge2")
        # IndexPool select (both ranks) + merge
        pls = idx_pools(B, S.max_pos)
        q8, wq = idx_q(M)
        ca = [idx_sel(pls[rk], q8, wq, S.isq, S.max_pos) for rk in range(2)]
        ia = idx_mrg(ca[0], ca[1], S.isq)
        for name in PATCHES:  # the defaults' lists too (patch vs base)
            setp(name, False)
        cb = [idx_sel(pls[rk], q8, wq, S.isq, S.max_pos) for rk in range(2)]
        for name in PATCHES:
            setp(name, True)
        ncall += 2
        for rk in range(2):
            if not torch.equal(bits(cb[rk]), bits(ca[rk])):
                bad.append(f"{tag} idx cand rank {rk} patches vs defaults")
        for b in range(B):
            sl, rows, isq, li, mp = S.sub(b)
            isq1 = isq.clone()
            c1 = [idx_sel(pls[rk], q8[sl].contiguous(), wq[sl].contiguous(), isq1, mp) for rk in range(2)]
            i1 = idx_mrg(c1[0], c1[1], isq1)
            ncall += 3
            for rk in range(2):
                if not torch.equal(bits(c1[rk]), bits(ca[rk][sl])):
                    bad.append(f"{tag} seq {b} idx cand rank {rk}")
            if not torch.equal(bits(i1), bits(ia[sl])):
                bad.append(f"{tag} seq {b} idx merge")
        del dsa2, ring, full
    check("1 bits", not bad, f"rows of B-sequence steps (B = 2 / 4 / 8 / 16 / 21, M up to 126) vs their sequence alone, "
          f"{ncall} comparisons, patches on: {PATCHES or 'defaults'}" + (": " + ", ".join(bad[:10]) if bad else ""))
    for name in PATCHES:
        setp(name, False)

if a.no_time:
    say("conc", "ALL OK" if ok_all else "FAILURES above")
    sys.exit(0 if ok_all else 1)

# ---- 2. µs per call ---------------------------------------------------------------------------------------------
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def tm(fn, warm, n=a.n):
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


w = (torch.randn(32 * 448, 512, device=dev) * 0.02).to(torch.float16)
uk_hi, _, uv_hi, _, _ = m.wkvb_prep(w)
uv16 = uv_hi[16:].contiguous()
modes = [("defaults", [])] + [(p, [p]) for p in PATCHES] + ([("all", PATCHES)] if len(PATCHES) > 1 else [])
for kind in ("mix", "8k"):
    for B in (int(v) for v in a.bs.split(",")):
        if kind == "8k" and B == 1:
            continue
        S = Step([(c, 6) for c in ctx_mix(B, kind)])
        M = S.M
        dsa2, ring = caches(B)
        q = (torch.randn(M, 32, 576, device=dev) * 0.15).to(BF)
        kr = (torch.randn(M, 576, device=dev) * 0.7).to(BF)
        qb = torch.randn(M, 32, 256, device=dev).to(BF)
        o = (torch.randn(M, 32, 512, device=dev) * 0.5).to(BF)
        o16 = o[:, 16:].contiguous()
        gt = torch.randn(M, 32 * 256, device=dev).to(BF)
        g16 = gt[:, 16 * 256:].contiguous()
        pa, pb = (torch.randn(M, 16 * 512 + 32, device=dev).abs() for _ in range(2))
        cq, kvr = torch.randn(M, 1024, device=dev).to(BF), torch.randn(M, 640, device=dev).to(BF)
        wq_, wkv = torch.randn(1024, device=dev).to(BF), torch.randn(512, device=dev).to(BF)
        cqo, krow = torch.empty(M, 1024, device=dev, dtype=BF), torch.empty(M, 576, device=dev, dtype=BF)
        pls = idx_pools(B, S.max_pos)
        q8, wq = idx_q(M)
        c1 = idx_sel(pls[1], q8, wq, S.isq, S.max_pos)
        c0 = idx_sel(pls[0], q8, wq, S.isq, S.max_pos)
        cand = torch.stack([c0, c1])
        idx = torch.empty(M, 2048, dtype=I32, device=dev)
        # floors (bytes this rank reads): DSA union of a sequence's rows' own keys, SWA window union
        own = 0
        for b in range(B):
            sl = S.sub(b)[0]
            li = S.list[sl]
            u = torch.unique(li[li >= 0])
            own += int((((u >> 8) & 1) == 0).sum())
        ul = 0
        for p0, n in S.seqs:
            U = (p0 + n - 1) // 4
            P_, rem = U >> 6, U & 63
            ul += 64 * ((P_ + 1) // 2) + (rem if P_ % 2 == 0 else 0)
        fl = {"dsa": own * 1152 / 273e3, "swa": B * (511 + 6) * 1152 / 273e3, "idx": ul * 132 / 273e3,
              "uk": 32 * 512 * 192 * 2 / 273e3, "uv32": 32 * 256 * 512 * 2 / 273e3, "uv16": 16 * 256 * 512 * 2 / 273e3}
        pieces = [  # (name, fn, warm, per-step count, floor key)
            ("idx select", lambda: mi.select(q8, wq, S.isq, S.max_pos, pls[0]["pool"], pls[0]["tail"], 0, 2, c0, IWS),
             [q8, wq], 12, "idx"),
            ("idx merge", lambda: mi.merge(cand, S.isq, idx), [cand], 12, None),
            ("absorb", lambda: m.q_absorb(qb, uk_hi, E, S.rows, DSA_T), [qb], 42, "uk"),
            ("DSA core", lambda: core(q, S.list, E, S.rows, dsa2, 0, 2, 2), [q, S.list], 12, "dsa"),
            ("merge2", lambda: m.merge2(pa, pb, SINK[:16].contiguous()), [pa, pb], 12, None),
            ("W_UV 16", lambda: m.out(o16, uv16, E, g16), [o16, g16], 12, "uv16"),
            ("SWA core", lambda: core(q, E, kr, S.rows, ring, RING, 1, 0), [q, kr], 30, "swa"),
            ("W_UV 32", lambda: m.out(o, uv_hi, E, gt), [o, gt], 30, "uv32"),
            ("prep", lambda: m.prep(cq, wq_, cqo, kvr, wkv, S.rows, DSA_T, dsa2, 0, 2, 0, krow), [cq, kvr], 42, None),
            ("ring store", lambda: m.ring_store(kr, S.rows, ring, RING), [kr], 30, None),
        ]
        res = {}
        for mn, on in modes:
            for p in on:
                setp(p, True)
            res[mn] = [tm(fn, wm) for _, fn, wm, _, _ in pieces]
            for p in on:
                setp(p, False)
        ctxs = [p0 for p0, _ in S.seqs]
        say("2 µs", f"{kind} B={B} M={M} ctx {min(ctxs)}…{max(ctxs)} — " + " · ".join(
            f"{nm} {' → '.join(f'{res[k][i]:.1f}' for k, _ in modes)}"
            + (f" (fl {fl[fk]:.1f})" if fk else "") for i, (nm, _, _, _, fk) in enumerate(pieces)))
        for k, _ in modes:
            step = sum(res[k][i] * cnt for i, (_, _, _, cnt, _) in enumerate(pieces)) / 1e3
            flo = sum(fl[fk] * cnt for (_, _, _, cnt, fk) in pieces if fk) / 1e3
            say("2 step", f"{kind} B={B} {k}: attention pieces Σ (12 DSA + 30 SWA + 42 absorb/prep) {step:.2f} ms "
                f"(bytes floor {flo:.2f} ms); per row-round {step / B:.3f} ms a sequence")
        del dsa2, ring, pls
        torch.cuda.empty_cache()
say("conc", "ALL OK" if ok_all else "FAILURES above")
sys.exit(0 if ok_all else 1)
