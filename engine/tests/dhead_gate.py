#!/usr/bin/env python3
"""dhead_gate.py — P210 draft_subhead against the full-head drafts: greedy DFly rounds from each prompt's end (TP=2):
  HY4_TREE=<t> tools/tp2.sh dhead python3 engine/tests/dhead_gate.py [--ref /work/results/ref] [--n 160]
Per prompt: base (patch off), then the patch at each S (HY4_DFLY_SUB; a cold start each: the counts start from the
prompt). Prints per run: tokens identical to base (they must be: verification is the full head), the first tokens
against prompts_gen.json (where present), draft acceptance, tokens a round, drafting ms a round (spec_stats)."""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/results/ref")
ap.add_argument("--names", default="ko_short,en_tools,doc_long")
ap.add_argument("--sizes", default="16384,32768,49152")
ap.add_argument("--n", type=int, default=160)
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
t0 = time.time()
prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
gp = os.path.join(a.ref, "prompts_gen.json")
gen = json.load(open(gp)) if os.path.exists(gp) else {}


def say(*x):
    if a.rank == 0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, 2, 8192, 4608, 512, a.port)
E.engram_init()
E.patch("draft_subhead", True)  # build the int8 head at init (memory before anything else)
E.dfly_init()
say(f"[dhead] loaded · {time.time() - t0:.0f} s")


def run(ids, on, S):
    E.patch("draft_subhead", on)
    if S:
        os.environ["HY4_DFLY_SUB"] = str(S)
    T = len(ids)
    E.reset(0)
    E.step(ids, list(range(T)), [0], [0, T], False)
    E.spec_stats(True)
    spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    while len(spec) < a.n:
        spec += E.spec_round([0], True, [])[0]
    torch.cuda.synchronize()
    return spec[:a.n], E.spec_stats(True)


rows = []
for name in a.names.split(","):
    ids = prompts[name]
    base = None
    for cfg in [0] + [int(x) for x in a.sizes.split(",")]:
        tok, st = run(ids, cfg > 0, cfg)
        if base is None:
            base = tok
        g = gen.get(name + "_gen")
        ref = ""
        if g:
            k = min(len(g) - len(ids), len(tok))
            ref = f" · vs prompts_gen first {k}: {tok[:k] == g[len(ids):len(ids) + k]}"
        acc = st["accepted"] / max(1, st["verified"])
        tpr = st["emitted"] / max(1, st["rounds"])
        md = st["ms_draft"] / max(1, st["rounds"])
        lab = "base" if not cfg else f"S={cfg}"
        say(f"[dhead] {name} {lab}: {len(tok)} tokens identical to base {tok == base}{ref} · acceptance {acc:.3f} · "
            f"{tpr:.2f} tokens a round · draft {md:.2f} ms a round · verify {st['ms_verify'] / max(1, st['rounds']):.2f}"
            f" ms · {st['rounds']} rounds")
E.close()
say(f"[dhead] done · {time.time() - t0:.0f} s")
