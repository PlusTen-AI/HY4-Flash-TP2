#!/usr/bin/env python3
"""dfly_bf16.py — P590 draft_bf16: the DFly2 drafter's EXL3 4-bit linears vs the original BF16 ones, one TP2 run
(rank 0 prints):
  HY4_GPU_LOCK=1 HY4_TREE=<t> tools/tp2.sh dbf16 python3 engine/tests/dfly_bf16.py [--n 512]
  gen     serving defaults (P250 drawn drafts, P251, P254 K4 head; T 0.9, top_k −1, top_p 1, min_p 0, seed 11) on
          dfly_prompts (code_think, ko_short, en_tools), --n tokens each, per config: q4 (EXL3), bf16 (P590), bf16+lm
          (P590, the target's 6-bit head instead of P254's), each gate off and +g (P253 at 0.25): tokens / round,
          verify rows / round, wall ms a round / a token, engine draft ms a round, per-position acceptance (accepted /
          verified at draft i), E Σmin(p, q) per position (own text); q4 / bf16 gate off also draft 0's Σmin(p, q)
          of the other drafter in the same context (paired)
  greedy  temp 0, each prompt: q4 vs bf16 tokens identical (verification is the target) and tokens / round
  draft   the drafting of a drawn sequence at --ctx + 2 (doc_long), median of --reps, q4 vs bf16 (alternating)"""
import argparse
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29653)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--cfgs", default="q4,bf16,bf16+lm,q4+g,bf16+g,bf16+lm+g")
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--bf16", default="/models/Hy4-flash-DFly2-BF16/model-00148-of-00148.safetensors")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
a = ap.parse_args()
os.environ["HY4_DFLY_BF16"] = a.bf16
os.environ["HY4_DFLY_GATE"] = "0.25"
import ext  # noqa: E402
import torch  # noqa: E402
import dfly_prompts  # noqa: E402

R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-dbf16{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, 2, a.ctx + 128, 4096, 64, a.port)
E.engram_init()
E.dfly_init()
gc = json.load(open(os.path.join(a.model, "generation_config.json")))
EOS = set(gc["eos_token_id"] if isinstance(gc["eos_token_id"], list) else [gc["eos_token_id"]])
PR = json.load(open(a.prompts))
P3 = dfly_prompts.load(a.model, a.prompts)
T = 0.9
say(f"[dbf16] patches: prob_draft {E.patch_on('prob_draft')} · draft_graph {E.patch_on('draft_graph')} · draft_head "
    f"{E.patch_on('draft_head')} · draft_gate {E.patch_on('draft_gate')} · draft_bf16 {E.patch_on('draft_bf16')}")
HEAD0 = E.patch_on("draft_head")


def cfg(c):
    E.patch("draft_bf16", c.startswith("bf16"))
    E.patch("draft_head", HEAD0 and "+lm" not in c)
    E.patch("draft_gate", c.endswith("+g"))


def begin(slot, ids, temp, seed=11):
    E.reset(slot)
    E.step(ids, list(range(len(ids))), [slot], [0, len(ids)], False)
    return E.spec_begin(slot, temp, seed, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)


res = {}
for c in a.cfgs.split(","):
    for nm, ids in P3.items():
        cfg(c)
        pair = c in ("q4", "bf16")
        toks, wall = [begin(0, ids, T)], []
        ver, acc, smin = [0] * 5, [0] * 5, [[] for _ in range(5)]
        own0, oth0 = [], []
        E.spec_stats(True)
        while len(toks) < a.n and toks[-1] not in EOS:
            if pair:  # the other drafter's draft 0 in the same context, then this one's again (the same draws)
                E.patch("draft_bf16", c == "q4")
                E.spec_draft([0])
                qo = E.draft_logits()[0].double()
                E.patch("draft_bf16", c == "bf16")
                E.spec_draft([0])
            dq = E.draft_logits().double()
            t = time.perf_counter()
            o = E.spec_round([0], True, [0])[0]
            wall.append((time.perf_counter() - t) * 1e3)
            lp = E.spec_logits().double()
            v, k = lp.shape[0] - 1, len(o) - 1  # verified drafts, accepted drafts
            for i in range(v):
                p, q = torch.softmax(lp[i] / T, 0), torch.softmax(dq[i] / T, 0)
                smin[i].append(torch.minimum(p, q).sum().item())
                if i <= k:
                    ver[i] += 1
                    acc[i] += int(k > i)
            if pair and v:
                p0 = torch.softmax(lp[0] / T, 0)
                own0.append(smin[0][-1])
                oth0.append(torch.minimum(p0, torch.softmax(qo / T, 0)).sum().item())
            toks += o
        st = E.spec_stats(True)
        R = st["rounds"]
        r = dict(tok=len(toks), tpr=st["emitted"] / R, rows=st["rows"] / R, ms_r=sum(wall) / R,
                 ms_t=sum(wall) / st["emitted"], draft=st["ms_draft"] / R,
                 pos=[acc[i] / max(1, ver[i]) for i in range(5)], ver=ver,
                 smin=[sum(x) / max(1, len(x)) for x in smin], own0=own0, oth0=oth0)
        res[(c, nm)] = r
        say(f"[gen] {c:10s} {nm:10s}: {len(toks)} tokens · {r['tpr']:.2f} tokens / round · {r['rows']:.2f} rows · "
            f"{r['ms_r']:.2f} ms a round, {r['ms_t']:.2f} a token · draft {r['draft']:.2f} ms · acceptance by draft "
            + " ".join(f"{x:.3f}" for x in r["pos"]) + f" (verified {ver}) · E Σmin by draft "
            + " ".join(f"{x:.3f}" for x in r["smin"])
            + (f" · draft 0 same context: own {sum(own0) / len(own0):.3f} / other {sum(oth0) / len(oth0):.3f}"
               f" ({len(own0)} rounds)" if own0 else ""))
# pooled paired draft-0 Σmin over both texts: q4 vs bf16 drafter in the same contexts
for nm in P3:
    q4c, bfc = [], []
    for c in ("q4", "bf16"):
        if (c, nm) in res:
            r = res[(c, nm)]
            (q4c, bfc)[0 if c == "q4" else 1].extend(r["own0"])
            (bfc, q4c)[0 if c == "q4" else 1].extend(r["oth0"])
    if q4c:
        d = [b - q for q, b in zip(q4c, bfc)]
        sd = statistics.pstdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0
        say(f"[pair] {nm:10s}: draft 0 E Σmin(p,q) same contexts ({len(d)}): q4 {sum(q4c) / len(q4c):.4f} · bf16 "
            f"{sum(bfc) / len(bfc):.4f} · bf16 − q4 {sum(d) / len(d):+.4f} ± {sd:.4f}")

# greedy: the drafter changes the drafts only
for nm, ids in P3.items():
    out = {}
    for c in ("q4", "bf16"):
        cfg(c)
        toks = [begin(0, ids, 0.0)]
        E.spec_stats(True)
        while len(toks) < a.n and toks[-1] not in EOS:
            toks += E.spec_round([0], True, [0])[0]
        st = E.spec_stats(True)
        out[c] = (toks, st["emitted"] / st["rounds"], st["accepted"] / max(1, st["verified"]))
    same = out["q4"][0] == out["bf16"][0]
    say(f"[greedy] {nm:10s}: tokens / round q4 {out['q4'][1]:.2f} · bf16 {out['bf16'][1]:.2f} · acceptance "
        f"{out['q4'][2]:.3f} / {out['bf16'][2]:.3f} · tokens ({len(out['q4'][0])}) {'IDENTICAL' if same else 'DIFFERENT'}")

# drafting ms of a drawn sequence at ctx + 2
d = PR["doc_long"]
ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
cfg("q4")
E.reset(0)
for c0 in range(0, a.ctx, 4096):
    n = min(4096, a.ctx - c0)
    E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
E.step([ids[a.ctx]], [a.ctx], [0], [0, 1], False)
E.spec_begin(0, T, 11, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)
ms = {"q4": [], "bf16": []}
for _ in range(2):
    for c in ("q4", "bf16"):
        cfg(c)
        f = lambda: E.spec_draft([0])  # noqa: E731
        f(), f()
        ts = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            E.sync()
            ts.append((time.perf_counter() - t) * 1e3)
        ms[c].append(statistics.median(ts))
for c in ms:
    say(f"[draft] drafting (T {T}, drawn, P251) @ {a.ctx + 2}: {c:5s} {statistics.median(ms[c]):.2f} ms "
        f"({'/'.join(f'{x:.2f}' for x in ms[c])}, medians of {a.reps})")
cfg("q4")
E.close()
