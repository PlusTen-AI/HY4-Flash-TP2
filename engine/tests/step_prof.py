#!/usr/bin/env python3
"""step_prof.py — where a verify step's time goes (TP=2; through tools/tp2.sh, which appends --rank and --head-ip):
  HY4_TREE=<t> tools/tp2.sh prof python3 engine/tests/step_prof.py [--ctx 8192] [--rows 1,2,4,6] [--reps 8]
One sequence prefilled to --ctx (doc_long's tokens repeated), then for each verify width n in --rows: an n-row step
(all logits, rewound to the same position each time — a DFly verify's target step), and one DFly drafting (draft_at:
the block's 5 layers + 5 corrections / lm_heads) at the end of the prompt:
  wall    median ms of --reps calls (synchronized at each end, nothing in between)
  parts   the same with every stage synchronized and timed (model.cc / dfly.cc chk, sync mode 2): ms per call of each
          stage. Synchronizing every stage adds ~tens of µs a stage, so the parts sum above the wall time.
Also each node's MemFree after load / Engram / DFly (memory). Rank 0 prints.

--seqs 1,4,8,16 (concurrency, conc): max(seqs) slots (logit_rows = 6 · slots, the server's rule), each slot prefilled
to --ctx with its own filler (doc_long rotated) + code_think, then DFly rounds (spec_round, sampled at the serving
default T 0.9, P250 drawn drafts + P253 gate as configured) over the first B slots for each B:
  rounds  --reps rounds after 6 warm ones per variant (--variants "name=+p,-q;…", HY4_PATCHES-like toggles on top
          of the defaults): round wall ms (host), the phases (spec_stats: verify / accept / commit / draft), verify
          rows and emitted tokens per round → tokens/s = B · tokens per round ÷ round ms
  parts   3 rounds with every stage synchronized (sync mode 2), ms a round per stage: verify (model.cc lines) and
          drafting (dfly.cc lines) apart, grouped (EXL3 linears, MoE experts, attention / indexer, collectives, iHC /
          Engram / norms, head)."""
import argparse
import collections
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
ap.add_argument("--rows", default="1,2,4,6")
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--reserve", type=float, default=15.0)
ap.add_argument("--ab", default="", help="a patch name (or a comma list, switched together): first, wall ms of each "
                "--rows width with it off / on, in two alternating rounds (A B … A B …)")
ap.add_argument("--seqs", default="", help="concurrency profile: B values (e.g. 1,4,8,16); the other modes are skipped")
ap.add_argument("--variants", default="base=", help="--seqs: 'name=+patch,-patch;…' (each on top of the defaults)")
ap.add_argument("--conc-ab", action="store_true", help="--seqs: A/B walls only (drafting variants, fixed-shape "
                "verify-kind steps P530 off / on, a mixed-shape verify sequence P531 off / on) instead of the rounds")
ap.add_argument("--staged-variant", default="", help="--seqs: also the staged parts under this variant at the largest B")
ap.add_argument("--ab-env", default="", help="VAR=v1/v2/…: the 'on' runs once per value of VAR")
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


ROWS = [int(x) for x in a.rows.split(",")]
if a.seqs:
    import conc_prof  # noqa: E402
    conc_prof.main(a, say)
    sys.exit(0)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, 1, a.ctx + 64, 4096, 64, a.port)
m0 = E.mem_free()
E.engram_init()
m1 = E.mem_free()
E.dfly_init()
m2 = E.mem_free()
say(f"[mem] MemFree GiB rank0/rank1 · after load {m0[0]:.1f}/{m0[1]:.1f} · after Engram {m1[0]:.1f}/{m1[1]:.1f} · "
    f"after DFly {m2[0]:.1f}/{m2[1]:.1f}")
d = json.load(open(a.prompts))["doc_long"]
ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
E.reset(0)
for c0 in range(0, a.ctx, 4096):
    n = min(4096, a.ctx - c0)
    E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
m3 = E.mem_free()
say(f"[mem] after a {a.ctx}-token prefill {m3[0]:.1f}/{m3[1]:.1f} GiB")
P = a.ctx
lg = E.step([ids[P]], [P], [0], [0, 1], False)  # the source row for the drafting (position P)
bonus = int(lg[0].argmax())
P += 1


def timed(f, n):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        E.sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def staged(f, n):
    E.sync_mode(2)
    E.prof()
    for _ in range(n):
        f()
    E.sync()
    pr = E.prof()
    E.sync_mode(0)
    g = collections.OrderedDict()
    for what, line, ms, cnt in sorted(pr, key=lambda x: x[1]):
        g[what] = g.get(what, 0.0) + ms / n
    return g


def verify(n):
    def f():
        E.set_history(0, P)
        E.step(ids[P:P + n], list(range(P, P + n)), [0], [0, n], True)
    return f


def draft():
    E.set_history(0, P)  # (the source: the step at P − 1 above; draft_at only writes rows ≥ P)
    E.draft_at(0, bonus, P)


E.set_history(0, P)
E.step(ids[P:P + 1], [P], [0], [0, 1], True)  # warm
if a.ab:  # --ab: the patch off vs on (each value of --ab-env), wall only
    var, vals = a.ab_env.split("=", 1) if a.ab_env else ("", "")
    vals = vals.split("/") if var else [""]
    abp = a.ab.split(",")
    was = [E.patch_on(p) for p in abp]
    for n in ROWS:
        res = collections.OrderedDict()
        for _ in range(2):
            for p in abp:
                E.patch(p, False)
            res.setdefault("off", []).append(timed(verify(n), a.reps))
            for v in vals:
                if var:
                    os.environ[var] = v
                for p in abp:
                    E.patch(p, True)
                res.setdefault(f"on {v}".strip(), []).append(timed(verify(n), a.reps))
        say(f"[ab] verify {n} row{'s' if n > 1 else ''} @ {P}, {a.ab} " +
            " · ".join(f"{k} {statistics.median(x):.2f} ({'/'.join(f'{y:.2f}' for y in x)})" for k, x in res.items()) +
            " ms")
    for p, w in zip(abp, was):
        E.patch(p, w)
for n in ROWS:
    w = timed(verify(n), a.reps)
    g = staged(verify(n), max(2, a.reps // 2))
    say(f"[prof] verify {n} row{'s' if n > 1 else ''} @ {P}: wall {w:.2f} ms · parts (synchronized, sum "
        f"{sum(g.values()):.2f}): " + " · ".join(f"{k} {v:.2f}" for k, v in g.items()))
# the source row at P − 1 again (the verifies above replaced it)
E.set_history(0, P - 1)
E.step([ids[P - 1]], [P - 1], [0], [0, 1], False)
w = timed(draft, a.reps)
g = staged(draft, max(2, a.reps // 2))
say(f"[prof] DFly drafting (5 drafts) @ {P}: wall {w:.2f} ms · parts (synchronized, sum {sum(g.values()):.2f}): " +
    " · ".join(f"{k} {v:.2f}" for k, v in g.items()))
# the KV pool the room left would give (P125; reserve as serve.toml's memory_free_gib default)
tot = E.kv_pool_init(a.reserve, 0.0, False)
per = 12 * (1152 / 2 + 8448 / 512)  # growing cache bytes a token on one rank (DSA rows + IndexPool pages, split)
say(f"[mem] KV pool with {a.reserve} GiB kept free: {tot} chunks = {tot * 2 / 1024:.1f} GiB a rank ≈ "
    f"{tot * 2 ** 21 / per / 1e6:.2f}M tokens ({per:.0f} B a token a rank)")
E.close()
