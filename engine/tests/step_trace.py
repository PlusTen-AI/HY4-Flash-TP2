#!/usr/bin/env python3
"""step_trace.py — where a graphed verify step's time goes, and patch A/B (TP=2; through tools/tp2.sh, which appends
--rank / --head-ip):
  HY4_TREE=<t> tools/tp2.sh tr bash engine/tests/step_trace.sh [--rows 1,4] [--reps 5] [--ab "a;b,c"] [--trace-on a,b]
One sequence prefilled to --ctx (doc_long's tokens repeated); per verify width n in --rows the n-row step (all logits,
rewound to the same position each time), warmed 3 times (eager, capture, replay):
  [wall]   median ms of 10 synchronized steps
  --trace  a torch.profiler (CUPTI) chrome trace of --reps steps per width (step_trace.sh then runs step_trace_an.py)
  --ab     "a,b;c": the wall ms of each --ab-rows width with every named patch off (base: the defaults with those off)
           and with each ';'-set on, --rounds alternating rounds of --reps-ab steps (median of each)
  --trace-on  with --trace: a second trace (<trace>-on.json) with these patches on
Without --trace / --ab: --reps steps per width inside cudaProfilerStart / Stop, each in an NVTX range "v<n>" (nsys)."""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--rows", default="1,4")
ap.add_argument("--reps", type=int, default=6)
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29613)
ap.add_argument("--ab", default="")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--trace", default="", help="a chrome trace file (torch.profiler) instead of the nsys range")
ap.add_argument("--trace-on", default="", help="with --trace: a second trace (<trace>-on.json) with these patches on")
ap.add_argument("--ab-rows", default="", help="--ab widths (default --rows)")
ap.add_argument("--reps-ab", type=int, default=8)
a = ap.parse_args()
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
    E.step(ids[P:P + n], list(range(P, P + n)), [0], [0, n], True)


def wall(n, k):
    ts = []
    for _ in range(k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        verify(n)
        E.sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def ab():
    sets = [[x for x in g.split(",") if x] for g in a.ab.split(";")]
    names = sorted({x for g in sets for x in g})
    was = {x: E.patch_on(x) for x in names}
    for n in [int(x) for x in (a.ab_rows or a.rows).split(",")]:
        res = {}
        for _ in range(a.rounds):
            for i, g in enumerate([[]] + sets):
                for x in names:
                    E.patch(x, x in g)
                for _ in range(3):  # (a new graph per patch set: eager, capture, replay)
                    verify(n)
                res.setdefault(i, []).append(wall(n, a.reps_ab))
        lab = ["base"] + ["+".join(g) for g in sets]
        say(f"[ab] verify {n} row{'s' if n > 1 else ''} @ {P}: " + " · ".join(
            f"{lab[i]} {statistics.median(v):.2f} ({'/'.join('%.2f' % y for y in v)})" for i, v in res.items()) + " ms")
    for x in names:
        E.patch(x, was[x])


def trace(path):
    """torch.profiler (CUPTI through Kineto; nsys records nothing of this process here): a chrome trace of --reps steps
    per width, 5 ms apart (step_trace_an.py splits them there)"""
    from torch.profiler import ProfilerActivity, profile
    for n in ROWS:
        for _ in range(3):
            verify(n)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for n in ROWS:
            for _ in range(a.reps):
                E.sync()
                verify(n)
                E.sync()
                time.sleep(0.005)
    if R0:
        prof.export_chrome_trace(path)
        say(f"[trace] {path} · rows {a.rows} × {a.reps} steps")


for n in ROWS:
    for _ in range(3):
        verify(n)
    say(f"[wall] verify {n} row{'s' if n > 1 else ''} @ {P}: {wall(n, 10):.2f} ms (median of 10)")
if a.trace:
    trace(a.trace)
if a.ab:
    ab()
if a.trace and a.trace_on:  # the same with --trace-on's patches switched on
    on = [x for x in a.trace_on.split(",") if x]
    was = {x: E.patch_on(x) for x in on}
    for x in on:
        E.patch(x, True)
    trace(a.trace.replace(".json", "-on.json"))
    for x in on:
        E.patch(x, was[x])
if not a.trace and not a.ab:
    torch.cuda.cudart().cudaProfilerStart()
    for n in ROWS:
        for _ in range(a.reps):
            E.sync()
            torch.cuda.nvtx.range_push(f"v{n}")
            verify(n)
            E.sync()
            torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
E.close()
