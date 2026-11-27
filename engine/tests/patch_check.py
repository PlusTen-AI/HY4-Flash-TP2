#!/usr/bin/env python3
"""patch_check.py — base vs patches, bitwise: one TP2 run of the engine per patch state; rank 0 saves the logits /
tokens of each stage to <out>/<label>.pt and, with --cmp, compares them bitwise to an earlier run's file.
  HY4_TREE=<t> tools/tp2.sh pc python3 engine/tests/patch_check.py --label base --base
  HY4_TREE=<t> tools/tp2.sh pc python3 engine/tests/patch_check.py --label all --cmp /work/results/patch-check/base.pt
--base: every patch of patches.def off (HY4_PATCHES set before the engine reads it); else HY4_PATCHES / the defaults.
Same calls in every run. Stages:
  long   slot 0: a 6000-row step (logits of 12 rows around 2048 / 4096 and the end)
  c1/c2  slot 1: a 4096-row chunk, then a 1000-row chunk (8 logit rows each)
  dec    slot 1: 12 greedy decode steps through step() (logits), then 4 through run() (greedy) → tokens
  r5     slot 1: one 5-row step, all logits · r16: slot 1 (10 rows) + slot 0 (6 rows) in one step, all logits
  dfly   greedy spec_begin + 3 spec_rounds on slot 1 (tokens, the last verify's logits), draft_at on slot 0
  vcost  (--vcost N; --vcost-only: this stage alone) P230 verify_cost on vs off in this one run (the patch is the
         server's VerifyCost, driven here as scheduler.py drives it): slot 0 generates N tokens from each prompt of
         --prompts-gen (its rows past prompts.json's prompt: the reference's generation, matched for information) by
         DFly rounds, every draft verified vs the cost lengths, greedy and at the serving default T 0.9 — greedy tokens
         must be identical; per run mean round ms (wall, the choice included), tokens / round, verify rows / round,
         the engine's phase ms; with the patch: round ms by verify rows (the cost table's check)"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29691)
ap.add_argument("--label", required=True)
ap.add_argument("--base", action="store_true")
ap.add_argument("--cmp", default="")
ap.add_argument("--out", default="/work/results/patch-check")
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--prompts-gen", default="/work/results/ref/prompts_gen.json")
ap.add_argument("--vcost", type=int, default=0)
ap.add_argument("--vcost-only", action="store_true")
a = ap.parse_args()
if a.base:
    defs = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "model", "patches.def")).read()
    os.environ["HY4_PATCHES"] = ",".join("-" + n for n in re.findall(r"^HY4_PATCH\(\d+,\s*(\w+),", defs, re.M))
import ext  # noqa: E402
import torch  # noqa: E402

R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-run{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
LONG = 6000
E.init(a.model, a.table, a.rank, a.head_ip, 2, 8192, LONG, 64, a.port)
E.engram_init()
E.dfly_init()
res = {}


def vcost_stage(N):
    """P230: fixed 5 vs the cost lengths (module docstring, stage vcost)"""
    import statistics
    import time
    import tomllib
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path[:0] = [os.path.join(root, "server"), os.path.join(root, "tools")]
    from scheduler import VerifyCost
    with open(os.path.join(root, "serve.toml"), "rb") as f:
        dec = tomllib.load(f)["decode"]
    gc = json.load(open(os.path.join(a.model, "generation_config.json")))
    eos = set(gc["eos_token_id"] if isinstance(gc["eos_token_id"], list) else [gc["eos_token_id"]])
    G, PR = json.load(open(a.prompts_gen)), json.load(open(a.prompts))
    names = [k[:-4] for k in G if k.endswith("_gen") and k[:-4] in PR]
    got = {}
    for temp in (0.0, 0.9):
        for mode in ("all", "cost"):
            vc = VerifyCost(5, dec["verify_ms"], dec["draft_ms"]) if mode == "cost" else None  # learns across prompts
            for nm in names:
                g, L = G[nm + "_gen"], len(PR[nm])
                E.reset(0)
                E.step(g[:L], list(range(L)), [0], [0, L], False)
                toks = [E.spec_begin(0, temp, 11, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
                E.spec_stats(True)
                wall, rows, byr = [], [], {}
                while len(toks) < N and toks[-1] not in eos:
                    t0 = time.perf_counter()
                    d = list(E.spec_drafts(0))
                    cap = N - len(toks)
                    for i, x in enumerate(d[:cap - 1]):
                        if x in eos:
                            cap = i + 1
                            break
                    if vc:
                        cf = list(E.spec_conf(0))
                        n = min(len(d), cap - 1)
                        cap = min(cap, vc.lengths([(n, vc.est(cf, n))])[0] + 1)
                    o = E.spec_round([0], True, [cap])[0]
                    k = min(len(d), cap - 1)
                    if vc:
                        vc.tick()
                        vc.learn(cf, d, k, o)
                    ms = (time.perf_counter() - t0) * 1e3
                    wall.append(ms), rows.append(k + 1), byr.setdefault(k + 1, []).append(ms)
                    toks += o
                for i, t in enumerate(toks):
                    if t in eos:
                        toks = toks[:i + 1]
                        break
                st = E.spec_stats(True)
                R = len(wall)
                ref = g[L:]
                same_ref = next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), min(len(toks), len(ref)))
                got[(temp, mode, nm)] = toks
                res[f"vcost_{temp}_{mode}_{nm}"] = torch.tensor(toks)
                say(f"[vcost] T {temp} {mode:4s} {nm:9s}: {len(toks)} tokens in {R} rounds · {sum(wall) / R:.2f} ms a "
                    f"round (median {statistics.median(wall):.2f}) · {(len(toks) - 1) / R:.2f} tokens / round · "
                    f"{sum(rows) / R:.2f} verify rows / round · {sum(wall) / (len(toks) - 1):.2f} ms / token · engine "
                    f"verify {st['ms_verify'] / R:.2f} accept {st['ms_accept'] / R:.2f} commit {st['ms_commit'] / R:.2f}"
                    f" draft {st['ms_draft'] / R:.2f} ms · = reference generation for {same_ref}/{len(ref)}")
                if vc:
                    say("[vcost]   round ms by verify rows: " + " · ".join(
                        f"{r}: {statistics.median(v):.2f} ({len(v)})" for r, v in sorted(byr.items())))
            if vc:
                say(f"[vcost]   T {temp}: sequence-rounds by verified drafts 0 … 5 {vc.k}")
    for nm in names:
        same = got[(0.0, "all", nm)] == got[(0.0, "cost", nm)]
        say(f"[vcost] greedy {nm}: tokens patch on = off {'IDENTICAL' if same else 'DIFFERENT'}")
        res[f"vcost_same_{nm}"] = torch.tensor([int(same)])


if a.vcost:
    vcost_stage(a.vcost)
if a.vcost_only:
    E.close()
    if R0:
        os.makedirs(a.out, exist_ok=True)
        torch.save(res, os.path.join(a.out, f"{a.label}.pt"))
    sys.exit(0)
P = json.load(open(a.prompts))
d, t = P["doc_long"], P["en_tools"]
T0 = (d * (LONG // len(d) + 2))[:LONG + 6]
T1 = (t * (8000 // len(t) + 2))[:8000]
sel = [0, 1, 2046, 2047, 2048, 2049, 4095, 4096, 4097, 5000, 5998, 5999]
E.reset(0)
res["long"] = E.step(T0[:LONG], list(range(LONG)), [0], [0, LONG], False, sel).cpu()
E.reset(1)
res["c1"] = E.step(T1[:4096], list(range(4096)), [1], [0, 4096], False, [0, 511, 512, 2047, 2048, 3071, 3072, 4095]).cpu()
res["c2"] = E.step(T1[4096:5096], list(range(4096, 5096)), [1], [0, 1000], False, [0, 1, 63, 64, 500, 997, 998, 999]).cpu()
p = 5096
tok = int(res["c2"][-1].argmax())
toks, dl = [tok], []
for i in range(16):
    if i < 12:
        lg = E.step([tok], [p], [1], [0, 1], False).cpu()
        dl.append(lg)
        tok = int(lg[0].argmax())
    else:
        tok = E.run([tok], [p], [1], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0], [0.0], [0.0])[0]
    toks.append(tok)
    p += 1
res["dec"] = torch.cat(dl)
res["dec_tokens"] = torch.tensor(toks)
say(f"[chk] greedy tokens {toks}")
res["r5"] = E.step(T1[p:p + 5], list(range(p, p + 5)), [1], [0, 5], True).cpu()
p += 5
res["r16"] = E.step(T1[p:p + 10] + T0[LONG:LONG + 6], list(range(p, p + 10)) + list(range(LONG, LONG + 6)), [1, 0],
                    [0, 10, 16], True).cpu()
p += 10
# DFly: slot 1's last row is the source; three greedy rounds
first = E.spec_begin(1, 0.0, 7, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
out = [first]
for _ in range(3):
    out += E.spec_round([1], True, [])[0]
res["dfly_tokens"] = torch.tensor(out)
res["dfly_logits"] = E.spec_logits().cpu()
res["dfly_draft0"] = torch.tensor(E.draft_at(0, int(res["r16"][-1].argmax()), LONG + 6))
say(f"[chk] dfly tokens {out} · drafts at slot 0 {res['dfly_draft0'].tolist()}")
# a long copy round on slot 1 (20 copied tokens: > 13 rows, the IndexPool tail-ring repair when some are rejected)
cp = []
if E.patch_on("copy_draft"):
    cp = E.spec_copy(1, T1[100:120], 0, -1, True)
    res["copy_tokens"] = torch.tensor(cp)
    res["copy_logits"] = E.spec_logits().cpu()
out = []
for _ in range(2):
    out += E.spec_round([1], True, [])[0]
res["after_copy"] = torch.tensor(out)
# sampled rounds on slot 0 (temp 0.9, its own seed)
p0 = E.history(0)
lg = E.step([int(res["r16"][-1].argmax())], [p0], [0], [0, 1], False)
s0 = [E.spec_begin(0, 0.9, 1234, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
for _ in range(3):
    s0 += E.spec_round([0], True, [])[0]
res["sampled_tokens"] = torch.tensor(s0)
# P146: a checkpoint of slot 1, ten rows, back to the checkpoint, the same ten rows again — bitwise the same logits
ck = E.ckpt_on()
if ck:
    E.ckpt_init(2)
    q = E.history(1)
    assert E.ckpt_save(1, 0)
    a1 = E.step(T1[q:q + 10], list(range(q, q + 10)), [1], [0, 10], True).cpu()
    E.ckpt_restore(1, 0)
    a2 = E.step(T1[q:q + 10], list(range(q, q + 10)), [1], [0, 10], True).cpu()
    res["ckpt"] = a1
    say(f"[chk] checkpoint restore: the same rows again bitwise {torch.equal(a1.view(torch.int32), a2.view(torch.int32))}")
say(f"[chk] copy {cp} · after {out} · sampled {s0}")
E.close()

if R0:
    os.makedirs(a.out, exist_ok=True)
    torch.save(res, os.path.join(a.out, f"{a.label}.pt"))
    say(f"[chk] saved {a.out}/{a.label}.pt (patches: {os.environ.get('HY4_PATCHES', 'defaults')[:60]}…): " +
        " · ".join(f"{k} {tuple(v.shape)}" for k, v in res.items()))
    if a.cmp:
        ref = torch.load(a.cmp)
        bad = 0
        for k, v in res.items():
            if k not in ref:
                say(f"[chk] {k}: not in {a.cmp} (that run had the path off)")
                continue
            w = ref[k]
            if v.dtype == torch.float32:
                same = v.shape == w.shape and torch.equal(v.view(torch.int32), w.view(torch.int32))
                if same:
                    say(f"[chk] {k}: bitwise identical ({v.shape[0]} rows)")
                elif v.shape != w.shape:  # e.g. P253's gate verifies fewer rows: the logits kept differ in count
                    bad += 1
                    say(f"[chk] {k}: DIFFERENT shape {tuple(v.shape)} vs {tuple(w.shape)}")
                else:
                    bad += 1
                    rows = (v.view(torch.int32) != w.view(torch.int32)).any(1).nonzero().flatten().tolist()
                    say(f"[chk] {k}: DIFFERENT rows {rows} · max |Δ| {(v - w).abs().max().item():.3g} · "
                        f"argmax equal {bool((v.argmax(1) == w.argmax(1)).all())}")
            else:
                same = torch.equal(v, w)
                bad += not same
                say(f"[chk] {k}: {'identical' if same else 'DIFFERENT'} {v.tolist()} vs {w.tolist()}")
        say(f"[chk] {'ALL BITWISE IDENTICAL' if not bad else f'{bad} stages differ'}")
