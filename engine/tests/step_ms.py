#!/usr/bin/env python3
"""step_ms.py — ms per decode / verify step, base vs the step speed patches (P201, P754–P758), in one TP2 process:
  HY4_TREE=<t> tools/tp2.sh ms python3 engine/tests/step_ms.py [--ctx 8192] [--rows 1,6] [--reps 12]
One sequence prefilled to --ctx (doc_long's tokens repeated); per patch set (--sets, ';'-separated, each a ','-list of
patch names switched on over the base = every name in PATCHES off; 'base' = none, 'all' = every one) and verify width n
in --rows: an n-row step with all logits, rewound to the same position each time (a DFly verify's target step), warmed
3 times (the first runs eagerly, the second captures P201's graph), then --reps calls:
  wall   median ms of sync → step → sync (the step as a speculative round sees it; the binding copies the logits out)
  bits   the logits bitwise equal to the base set's at that width
(nsys records no kernel activity of the engine module on these nodes, so there is no kernel-time sum here.)"""
import argparse
import os
import statistics
import sys
import time

PATCHES = ["step_graph", "attn_side", "shared_side", "engram_early", "route_side", "kva_side"]
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--rows", default="1,6")
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--sets", default="base;" + ";".join(PATCHES) + ";all")
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29651)
a = ap.parse_args()


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json  # noqa: E402

import ext  # noqa: E402
import torch  # noqa: E402

R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


ROWS = [int(x) for x in a.rows.split(",")]
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, 1, a.ctx + 64, 4096, 64, a.port)
E.engram_init()
d = json.load(open(a.prompts))["doc_long"]
ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
E.reset(0)
for c0 in range(0, a.ctx, 4096):
    n = min(4096, a.ctx - c0)
    E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
P = a.ctx


def verify(n):
    E.set_history(0, P)
    return E.step(ids[P:P + n], list(range(P, P + n)), [0], [0, n], True)


def use(names):
    for p in PATCHES:
        E.patch(p, p in names)


ref = {}
res = {}
for st in a.sets.split(";"):
    names = [] if st == "base" else PATCHES if st == "all" else st.split(",")
    use(names)
    for n in ROWS:
        for _ in range(3):
            lg = verify(n)
        ts = []
        for i in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            lg = verify(n)
            ts.append((time.perf_counter() - t) * 1e3)
        lb = lg.view(torch.int32).cpu()
        if n not in ref:
            ref[n] = lb
        same = torch.equal(lb, ref[n])
        res[(st, n)] = statistics.median(ts)
        say(f"[ms] {st:>12} · {n} row{'s' if n > 1 else ' '} @ {P}: wall {res[(st, n)]:.2f} ms (min {min(ts):.2f}) · "
            f"logits {'= base' if same else 'DIFFER from base'}")
use([])
for n in ROWS:
    b = res.get(("base", n))
    if b:
        say(f"[ms] {n} row(s): " + " · ".join(f"{s} {v:.2f} ({v - b:+.2f})" for (s, m), v in res.items() if m == n))
E.close()
