#!/usr/bin/env python3
"""test_idxsel.py — kernels/idxsel, the indexer's selection (no model, no checkpoint: random order keys, heavy ties):
every path's per-rank lists and the merged token lists against a reference of the rule in Python — the top K pools by
(okey desc, g asc), sorted by g, unused entries g = INT_MAX (a count-last rule: the count in entry 511), then the tokens
4g … 4g+3, the tail 4U … p, −1 (and the count) — for two rules (idxsel_k.cu): 0 like GLM's indexer (top 512, the open
pool as the tail, dense short rows, the count), 1 like Hy4's IndexPool (top 511, the own group as the tail, count in
the last entry). Two ranks; rows: one past two 8192-pool chunks (the merge tree), one mid, one short (rule 0: dense),
a padding row; keys: all equal (the > cap and 32-bit tie branches), a few values, the full range (finite scores).
Paths: dense (fp32 scores → k_sel0 + merge tree), prefix (k_dsel, default cap / cap 16 / first level given), sampled
(k_t0 and k_t0s, app 0 / 1 → candidates ≥ T0 → k_csel and k_csels), final merge (k_merge<final> and k_merge2).
Rule 2 (tests/bind/idxsel_tok*.cpp/.cu, its own binding — the lib_check base cannot build it): like GLM-5.3's indexer —
the top 2048 single tokens (kPool 1: no tail), lists of 2048, 256-token pages over 4 ranks, dense short rows, the count:
the same paths on 4 ranks (dense with a two-level k_mergew tree, k_dsel with 4 entries a thread, sampled, csel / csels),
the final k_mergew of the 4 rank lists, and the all-short step (no lists: cand null).
  python3 engine/tests/test_idxsel.py [--rules 0,1,2]"""
import argparse
import functools
import os
import random
import sys

import torch

print = functools.partial(print, flush=True)  # noqa: A001
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rules", default="0,1,2", help="rules to run (0: GLM-5.3-Flash-like, 1: Hy4-like, 2: GLM-5.3-like)")
SEL = {int(x) for x in ap.parse_args().rules.split(",") if x}
m = ext.load("idxsel", ["tests/bind/idxsel_k.cu"], log=os.environ.get("IDXSEL_BUILD_LOG")) if SEL & {0, 1} else None
dev = "cuda"
random.seed(0)
torch.manual_seed(0)
NR, LIST, IMAX = 2, 512, 0x7FFFFFFF
RULES = {0: dict(top=512, own=False, last=False, dense=True, count=True, ld=2056),
         1: dict(top=511, own=True, last=True, dense=False, count=False, ld=2048)}
SEQS = [(0, 70000, 0, 3), (1, 5000, 3, 2), (2, 1500, 5, 1)]  # slot, pos0, row0, n; row 6: padding
M = 7
FAIL = []


def glob(i, r):
    return (((i >> 6) * NR + r) << 6) | (i & 63)


def lcount(U, r):
    P, rem = U >> 6, U & 63
    return 64 * ((P - r + NR - 1) // NR if P > r else 0) + (rem if P % NR == r else 0)


def pos(row):
    for _, p0, r0, n in SEQS:
        if r0 <= row < r0 + n:
            return p0 + row - r0
    return -1


def pools(R, p):
    return 0 if p < 0 else (p if R["own"] else p + 1) // 4


def ul(R, p, r):
    U = pools(R, p)
    return 0 if R["dense"] and U <= R["top"] else lcount(U, r)


def k64(k, g):
    return (k << 32) | (~g & 0xFFFFFFFF)


def topk(R, items):  # items (key, g) → the top K by key64, sorted by g
    sel = sorted(items, key=lambda t: -k64(*t))[:R["top"]]
    return sorted(sel, key=lambda t: t[1])


def ref_list(R, sel):
    out = [(k, g) for k, g in sel] + [(0, IMAX)] * (LIST - len(sel))
    if R["last"]:
        out[LIST - 1] = (len(sel), IMAX)
    return out


def got(t):  # int32 [rows, 512, 2] → per row [(key, g)]
    a = t.cpu().tolist()
    return [[(e[0] & 0xFFFFFFFF, e[1]) for e in row] for row in a]


def same(name, x, y):
    if x != y:
        FAIL.append(name)
        print(f"[idxsel] FAIL {name}")


def okey_to_float(k):  # the fp32 bits whose okey is k (k ≠ 0x7FFFFFFF: that is −0, which ranks as +0)
    return (k ^ 0x80000000) if k & 0x80000000 else (~k & 0xFFFFFFFF)


# keys: per row, a global okey for each pool g < U (pools(p) of the longer tail rule covers both)
UMAX = max(pools(RULES[0], pos(r)) for r in range(M)) + 1
KEYS = []
for row in range(M):
    mode = row % 3
    if mode == 0:
        ks = [0xC0000000] * UMAX
    elif mode == 1:
        ks = [0x80000000 + random.randrange(40) for _ in range(UMAX)]
    else:
        ks = []
        while len(ks) < UMAX:  # okeys of finite scores (a NaN's payload is not kept through the −0 fold), not −0's
            k = random.randrange(1 << 32)
            if k != 0x7FFFFFFF and (okey_to_float(k) >> 23) & 0xFF != 0xFF:
                ks.append(k)
    KEYS.append(ks)


def local_keys(R, row, r):
    n = ul(R, pos(row), r)
    return [(KEYS[row][glob(i, r)], glob(i, r)) for i in range(n)]


seqs = torch.tensor([list(s) for s in SEQS], dtype=torch.int32, device=dev)


def i32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def keys_tensor(rows_keys, ld):
    t = torch.zeros(len(rows_keys), ld, dtype=torch.int64)
    for i, ks in enumerate(rows_keys):
        if ks:
            t[i, :len(ks)] = torch.tensor([i32(k) for k in ks], dtype=torch.int64)
    return t.to(torch.int32).to(dev)


def sample(n, st):  # the sample's local indices below local count n (idxsel.h sample_count / sample_lg)
    return [i for i in range(n) if (i >> 6) % st == 0]


for rule, R in RULES.items():
    if rule not in SEL:
        continue
    tag = f"rule {rule}"
    # the reference: each rank's list, then the merged token list
    rl = [[topk(R, local_keys(R, row, r)) for row in range(M)] for r in range(NR)]
    want = [[ref_list(R, rl[r][row]) for row in range(M)] for r in range(NR)]
    cands = {}
    for r in range(NR):
        lk = [[k for k, _ in local_keys(R, row, r)] for row in range(M)]
        nmax = max(len(x) for x in lk)
        ld = max(4, (nmax + 255) // 256 * 256)
        # dense: fp32 scores whose okeys are the keys (no −0 among them)
        L = keys_tensor([[okey_to_float(k) for k in x] for x in lk], ld).view(torch.float32)
        nch = max(1, (nmax + 8191) // 8192)
        out = m.dense(rule, L, seqs, r, NR, nch)
        same(f"{tag} rank {r} dense (k_sel0 + {nch}-chunk merge tree)", got(out), want[r])
        cands[r] = out
        Lk = keys_tensor(lk, ld)
        for cap, hist in ((3072, False), (16, False), (3072, True)):
            gh = torch.empty(0, dtype=torch.int32, device=dev)
            if hist:
                gh = torch.zeros(M, 2048, dtype=torch.int32)
                for row, x in enumerate(lk):
                    for k in x:
                        gh[row, k >> 21] += 1
                gh = gh.to(dev)
            out = m.dsel(rule, Lk, seqs, r, NR, cap, gh)
            same(f"{tag} rank {r} prefix (k_dsel cap {cap}{', first level given' if hist else ''})", got(out), want[r])
        # sampled: stride 4 (the sample: local pages ≡ 0 mod 4)
        st = 4
        sk = [[x[i] for i in sample(len(x), st)] for x in lk]
        Ls = keys_tensor(sk, max(4, (max(len(x) for x in sk) + 3) // 4 * 4))
        ldc = (nmax + 3) // 4 * 4
        for prefix in (False, True):
            for app in (0, 1):
                ck = torch.zeros(M, ldc, dtype=torch.int32, device=dev)
                cg = torch.zeros(M, ldc, dtype=torch.int32, device=dev)
                T0, cnt = m.t0(rule, prefix, Ls, seqs, r, NR, st, ck, cg, app)
                T0, cnt = [v & 0xFFFFFFFFFFFFFFFF for v in T0.cpu().tolist()], cnt.cpu().tolist()
                ckh, cgh = ck.cpu().tolist(), cg.cpu().tolist()
                cand_k, cand_g = [], []
                ok = True
                for row in range(M):
                    items = local_keys(R, row, r)
                    kth = sorted((k64(*t) for t in items), reverse=True)[R["top"] - 1] if len(items) >= R["top"] else 0
                    ok &= T0[row] <= kth  # a lower bound of the row's K-th key64
                    smp = set(sample(len(items), st))
                    if app:  # the sample's keys ≥ T0 came from the kernel; the rest (the score pass's part) here
                        got_app = sorted(zip([k & 0xFFFFFFFF for k in ckh[row][:cnt[row]]], cgh[row][:cnt[row]]))
                        want_app = sorted((k, g) for i, (k, g) in enumerate(items) if i in smp and k64(k, g) >= T0[row])
                        ok &= got_app == want_app
                        rest = [(k, g) for i, (k, g) in enumerate(items) if i not in smp and k64(k, g) >= T0[row]]
                        c = got_app + rest
                    else:
                        ok &= cnt[row] == 0
                        c = [(k, g) for k, g in items if k64(k, g) >= T0[row]]
                    random.shuffle(c)  # any order (the score pass's atomics)
                    cand_k.append([k for k, _ in c]), cand_g.append([g for _, g in c])
                kname = "k_t0s" if prefix else "k_t0"
                same(f"{tag} rank {r} sampled {kname} app {app}: T0 bound, appended sample", ok, True)
                ck2 = keys_tensor(cand_k, ldc)
                cg2 = keys_tensor(cand_g, ldc)
                cn2 = torch.tensor([len(x) for x in cand_k], dtype=torch.int32, device=dev)
                for pc in (False, True):
                    out = m.csel(rule, pc, ck2, cg2, cn2, seqs, r, NR)
                    same(f"{tag} rank {r} sampled {kname} app {app} → {'k_csels' if pc else 'k_csel'}", got(out),
                         want[r])
    # the final merge of both ranks' lists
    idx_w, cnt_w = [], []
    for row in range(M):
        p, U = pos(row), pools(R, pos(row))
        if R["dense"] and U <= R["top"]:
            toks = list(range(p + 1))
        else:
            sel = topk(R, rl[0][row] + rl[1][row])
            toks = [4 * g + j for _, g in sel for j in range(4)] + list(range(4 * U, p + 1))
        idx_w.append(toks + [-1] * (R["ld"] - len(toks)))
        cnt_w.append(len(toks) if R["count"] else -7)
    cand = torch.stack([cands[0], cands[1]])
    for two in (False, True):
        idx, cnt = m.merge(rule, two, cand, seqs)
        same(f"{tag} merge ({'k_merge2' if two else 'k_merge final'}): token lists + counts",
             (idx.cpu().tolist(), cnt.cpu().tolist()), (idx_w, cnt_w))


# ---- rule 2: GLM-5.3's — top 2048 single tokens, lists of 2048, 256-token pages, 4 ranks ---------------------------------
def rule2():
    t = ext.load("idxsel_tok", ["tests/bind/idxsel_tok_k.cu"], log=os.environ.get("IDXSEL_BUILD_LOG"))
    rnd = random.Random(2)
    NR4, TOP2, LIST2, LD2 = 4, 2048, 2048, 2048
    SEQ2 = [(0, 140000, 0, 3), (1, 5000, 3, 2), (2, 1500, 5, 1)]  # rows 0–2: a 2-level tree; 3–4: all fit; 5: dense; 6 pad
    M2 = 7

    def pos2(row):
        return next((p0 + row - r0 for _, p0, r0, n in SEQ2 if r0 <= row < r0 + n), -1)

    def glob2(i, r):
        return (((i >> 8) * NR4 + r) << 8) | (i & 255)

    def lcount2(U, r):
        P, rem = U >> 8, U & 255
        return 256 * ((P - r + NR4 - 1) // NR4 if P > r else 0) + (rem if P % NR4 == r else 0)

    def ul2(p, r):
        U = p + 1 if p >= 0 else 0
        return 0 if U <= TOP2 else lcount2(U, r)

    def top2(items):
        return sorted(sorted(items, key=lambda x: -k64(*x))[:TOP2], key=lambda x: x[1])

    def ref2(sel):
        return [(k, g) for k, g in sel] + [(0, IMAX)] * (LIST2 - len(sel))

    def got2(x):
        return [[(e[0] & 0xFFFFFFFF, e[1]) for e in row] for row in x.cpu().tolist()]

    U2 = max(pos2(r) for r in range(M2)) + 2
    keys = []
    for row in range(M2):
        if row % 3 == 0:
            ks = [0xC0000000] * U2
        elif row % 3 == 1:
            ks = [0x80000000 + rnd.randrange(40) for _ in range(U2)]
        else:
            ks = []
            while len(ks) < U2:
                k = rnd.getrandbits(32)
                if k != 0x7FFFFFFF and (okey_to_float(k) >> 23) & 0xFF != 0xFF:
                    ks.append(k)
        keys.append(ks)
    seqs2 = torch.tensor([list(x) for x in SEQ2], dtype=torch.int32, device=dev)

    def lkeys(row, r):
        return [(keys[row][glob2(i, r)], glob2(i, r)) for i in range(ul2(pos2(row), r))]

    cap = t.cap()
    cands = []
    for r in range(NR4):
        tag = f"rule 2 rank {r}"
        items = [lkeys(row, r) for row in range(M2)]
        want = [ref2(top2(x)) for x in items]
        lk = [[k for k, _ in x] for x in items]
        nmax = max(len(x) for x in lk)
        ld = max(4, (nmax + 255) // 256 * 256)
        nch = max(1, (nmax + 8191) // 8192)
        out = t.dense(keys_tensor([[okey_to_float(k) for k in x] for x in lk], ld).view(torch.float32), seqs2, r, NR4, nch)
        same(f"{tag} dense (k_sel0 + {nch}-chunk k_mergew tree)", got2(out), want)
        cands.append(out)
        Lk = keys_tensor(lk, ld)
        for cp, hist in ((cap, False), (16, False), (cap, True)):
            gh = torch.empty(0, dtype=torch.int32, device=dev)
            if hist:
                gh = torch.zeros(M2, 2048, dtype=torch.int32)
                for row, x in enumerate(lk):
                    if x:
                        gh[row] = torch.bincount(torch.tensor([k >> 21 for k in x]), minlength=2048).to(torch.int32)
                gh = gh.to(dev)
            same(f"{tag} prefix (k_dsel cap {cp}{', first level given' if hist else ''})",
                 got2(t.dsel(Lk, seqs2, r, NR4, cp, gh)), want)
        st = 4
        sk = [[x[i] for i in sample(len(x), st)] for x in lk]
        Ls = keys_tensor(sk, max(4, (max(len(x) for x in sk) + 3) // 4 * 4))
        ldc = (nmax + 3) // 4 * 4
        for prefix in (False, True):
            for app in (0, 1):
                ck = torch.zeros(M2, ldc, dtype=torch.int32, device=dev)
                cg = torch.zeros(M2, ldc, dtype=torch.int32, device=dev)
                T0, cnt = t.t0(prefix, Ls, seqs2, r, NR4, st, ck, cg, app)
                T0, cnt = [v & 0xFFFFFFFFFFFFFFFF for v in T0.cpu().tolist()], cnt.cpu().tolist()
                ckh, cgh = ck.cpu().tolist(), cg.cpu().tolist()
                cand_k, cand_g, ok = [], [], True
                for row in range(M2):
                    it = items[row]
                    kth = sorted((k64(*x) for x in it), reverse=True)[TOP2 - 1] if len(it) >= TOP2 else 0
                    ok &= T0[row] <= kth
                    smp = set(sample(len(it), st))
                    if app:
                        ga = sorted(zip([k & 0xFFFFFFFF for k in ckh[row][:cnt[row]]], cgh[row][:cnt[row]]))
                        wa = sorted((k, g) for i, (k, g) in enumerate(it) if i in smp and k64(k, g) >= T0[row])
                        ok &= ga == wa
                        c = ga + [(k, g) for i, (k, g) in enumerate(it) if i not in smp and k64(k, g) >= T0[row]]
                    else:
                        ok &= cnt[row] == 0
                        c = [(k, g) for k, g in it if k64(k, g) >= T0[row]]
                    rnd.shuffle(c)
                    cand_k.append([k for k, _ in c]), cand_g.append([g for _, g in c])
                kname = "k_t0s" if prefix else "k_t0"
                same(f"{tag} sampled {kname} app {app}: T0 bound, appended sample", ok, True)
                ck2, cg2 = keys_tensor(cand_k, ldc), keys_tensor(cand_g, ldc)
                cn2 = torch.tensor([len(x) for x in cand_k], dtype=torch.int32, device=dev)
                for pc in (False, True):
                    same(f"{tag} sampled {kname} app {app} → {'k_csels' if pc else 'k_csel'}",
                         got2(t.csel(pc, ck2, cg2, cn2, seqs2, r, NR4)), want)
    # the final merge of the 4 ranks' lists (rank order)
    idx_w, cnt_w = [], []
    for row in range(M2):
        p = pos2(row)
        if p + 1 <= TOP2:
            toks = list(range(p + 1))
        else:
            sel = top2([e for c in cands for e in got2(c)[row] if e[1] != IMAX])
            toks = [g for _, g in sel]
        idx_w.append(toks + [-1] * (LD2 - len(toks)))
        cnt_w.append(len(toks))
    idx, cnt = t.merge(torch.stack(cands), M2, seqs2)
    same("rule 2 merge (k_mergew final, 4 rank lists): token lists + counts", (idx.cpu().tolist(), cnt.cpu().tolist()),
         (idx_w, cnt_w))
    # a step whose rows all list every token (p + 1 ≤ 2048): no lists, cand null
    sq = torch.tensor([[0, 100, 0, 2], [1, 2047, 2, 1]], dtype=torch.int32, device=dev)
    idx, cnt = t.merge(torch.empty(0, dtype=torch.int32, device=dev), 4, sq)
    wi = [[i if i <= p else -1 for i in range(LD2)] for p in (100, 101, 2047, -1)]
    same("rule 2 merge, every row short (no lists)", (idx.cpu().tolist(), cnt.cpu().tolist()), (wi, [101, 102, 2048, 0]))


if 2 in SEL:
    rule2()

print(f"[idxsel] {'FAIL: ' + ', '.join(FAIL) if FAIL else 'OK: every path == the reference, rules ' + ', '.join(map(str, sorted(SEL)))}")
sys.exit(1 if FAIL else 0)
