#!/usr/bin/env python3
"""pf_prof.py — where a prefill chunk's time goes (TP=2; through tools/tp2.sh, which appends --rank and --head-ip):
  HY4_TREE=<t> tools/tp2.sh pf python3 engine/tests/pf_prof.py [--sizes 4096,8192,16384] [--at 0,32768,131072]
One sequence (doc_long's tokens repeated) read in fresh --fill-rows chunks up to each position of --at (each fresh
chunk's wall ms kept: the cold curve, new KV pages included); at each position, for each chunk size N in --sizes, the
chunk at that position (rewound to it before every call, so its pages are there already):
  wall    median ms of --reps calls (synchronized at each end, nothing in between)
  parts   the same with every stage synchronized and timed (model.cc chk, sync mode 2), ms a call per stage, then by
          group (layer kind / sublayer / collectives). Synchronizing every stage adds ~tens of µs a stage (~700 stages
          a chunk), so the parts sum above the wall time; wall − Σ(compute parts) bounds what overlap could hide.
--variants off,2,4,4s (P260 pf_lanes A / B in one run): per shape the wall ms of each variant — off = the patch off,
n = on with HY4_PF_LANES=n, ns = that + P261 pf_sp, +name / -name = that one patch on / off; the variants of a shape add up, each shape (and the fill
chunks) from the loaded state — and the last row's logits compared bitwise with the first variant's; staged parts for the
first variant only. --md <file>: also the tables as markdown. Rank 0 prints."""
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
ap.add_argument("--sizes", default="4096,8192,16384")
ap.add_argument("--at", default="0,32768,131072")
ap.add_argument("--fill-rows", type=int, default=8192)
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--staged", type=int, default=1)
ap.add_argument("--md", default="")
ap.add_argument("--variants", default="")
ap.add_argument("--trace", default="", help="lanes (e.g. 4): HY4_COMM_TRACE of one chunk per size at the last "
                "position with P260 on — the ms the main stream waits at each join, by collective")
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29621)
a = ap.parse_args()
R0 = a.rank == 0
SIZES = [int(x) for x in a.sizes.split(",")]
AT = sorted(int(x) for x in a.at.split(","))
md = []


def say(*x):
    if R0:
        print(*x, flush=True)


TRF = "/tmp/pf_trace"
if a.trace:
    os.environ["HY4_COMM_TRACE_FILE"] = TRF
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
CTX = AT[-1] + max(SIZES) + 256
MR = max(max(SIZES), a.fill_rows)
E.init(a.model, a.table, a.rank, a.head_ip, 2, CTX, MR, 64, a.port)  # (2 slots: pool room for the checkpoint)
E.engram_init()
say(f"[pf] patches: {os.environ.get('HY4_PATCHES', '(defaults)')} · ctx {CTX} · max_rows {MR}")
d = json.load(open(a.prompts))["doc_long"]
ids = (d * (CTX // len(d) + 2))[:CTX]


def chunk(p, n):
    return E.step(ids[p:p + n], list(range(p, p + n)), [0], [0, n], False)


VAR = [v for v in a.variants.split(",") if v]


PF_NEW = ["pf_lanes", "pf_sp", "moe_pf_gu", "moe_route_pf", "attn_pf2", "exl3_pf", "idx_pf_sel", "idx_proj_pf",
          "idx_score_pf"]  # session3's prefill patches


# the loaded state (defaults / HY4_PATCHES, HY4_PF_LANES) of all the variants touch: every shape's variants start from
# it and the fill chunks run with it (variants are cumulative within a shape only)
LOADED = {x: E.patch_on(x) for x in ["pf_lanes", "pf_sp"] + PF_NEW + [v[1:] for v in VAR if v[0] in "+-"]}
LANES_ENV = os.environ.get("HY4_PF_LANES")


def loaded():
    for x, on in LOADED.items():
        E.patch(x, on)
    os.environ.pop("HY4_PF_LANES", None)
    if LANES_ENV is not None:
        os.environ["HY4_PF_LANES"] = LANES_ENV


def variant(v):  # off · n (P260, n lanes) · ns (P260 + P261 pf_sp) · old / new (session3's prefill patches off / on)
    if v[0] in "+-":  # +name / -name: that one patch on / off, the rest as loaded (defaults / HY4_PATCHES)
        E.patch(v[1:], v[0] == "+")
        return
    if v in ("old", "new"):
        for x in PF_NEW:
            E.patch(x, v == "new")
        return
    E.patch("pf_sp", v.endswith("s"))
    if v == "off":
        E.patch("pf_lanes", False)
    else:
        E.patch("pf_lanes", True)
        os.environ["HY4_PF_LANES"] = v.rstrip("s")


def wall(f):
    torch.cuda.synchronize()
    t = time.perf_counter()
    f()
    E.sync()
    return (time.perf_counter() - t) * 1e3


GROUP = [  # label → group (first match on the label)
    ("embed", "embed + hash"), ("ihc", "iHC (post + pre)"), ("engram ar", "all-reduce Engram"),
    ("engram", "Engram"), ("head", "head + lm_head"),
    ("dense ar", "all-reduce FFN"), ("dense", "dense FFN (layer 0)"),
    ("moe ar", "all-reduce FFN"), ("moe experts", "MoE routed experts"), ("moe shared", "MoE shared expert"),
    ("moe route", "MoE router + latent down"), ("moe latent", "MoE latent up"), ("moe combine", "norms"),
    ("idx cand gather", "gather indexer candidates"), ("idx", "DSA indexer (proj, pool, q, score, select)"),
    ("indexpool", "DSA indexer merge"), ("dsa part gather", "gather DSA partials"), ("dsa o ar", "all-reduce attn"),
    ("swa o ar", "all-reduce attn"), ("attn core", "DSA attn core"), ("attn merge", "DSA merge + gate/out/o"),
    ("dsa gate", "DSA merge + gate/out/o"), ("dsa", "DSA q/kv projections + prep"), ("attn out", "norms"),
    ("swa core", "SWA attn core"), ("swa out", "norms"), ("swa", "SWA projections (qa kva prep qb absorb gate out o)"),
]
COMM = ("all-reduce", "gather")


def group(lbl):
    for k, g in GROUP:
        if lbl.startswith(k):
            return g
    return lbl


def staged(f, n):
    E.sync_mode(2)
    E.prof()
    for _ in range(n):
        f()
    E.sync()
    pr = E.prof()
    E.sync_mode(0)
    g = collections.OrderedDict()
    cnt = 0
    for what, line, ms, c in sorted(pr, key=lambda x: x[1]):
        g[what] = g.get(what, 0.0) + ms / n
        cnt += c
    return g, cnt / n


E.ckpt_init(1)


def rewind(P):  # the slot as it was at P: SWA rings / IndexPool tail too (P146 checkpoint), not just the history
    if P:
        E.ckpt_restore(0, 0)
    else:
        E.set_history(0, 0)


E.reset(0)
hist, cold = 0, []
results = []
for P in AT:
    if VAR:
        loaded()  # (the fill chunks too)
    while hist < P:  # fresh chunks: new rows, new pages
        n = min(a.fill_rows, P - hist)
        cold.append((hist, n, wall(lambda: chunk(hist, n))))
        hist += n
    if P:
        assert E.ckpt_save(0, 0), "no pool room for the checkpoint"
    for N in SIZES:
        def f(P=P, N=N):
            rewind(P)
            chunk(P, N)
        if VAR:
            ws, ref = [], None
            loaded()
            for v in VAR:
                variant(v)
                rewind(P)
                lg = chunk(P, N)[0].clone()
                same = "ref" if ref is None else ("same" if torch.equal(lg, ref) else "DIFFERENT")
                ref = lg if ref is None else ref
                w = statistics.median(wall(f) for _ in range(a.reps))
                ws.append((v, w, same))
            say(f"[pf] {N} rows @ {P}: " + " · ".join(f"{v} {w:.1f} ms ({N / w * 1e3:.0f} tok/s, {sm})"
                                                       for v, w, sm in ws))
            md.append(f"| {P // 1024}K | {N} | " + " | ".join(f"{w:.0f} ({sm})" for v, w, sm in ws) + " |")
            loaded()
            variant(VAR[0])
            if not a.staged:
                continue
        f()  # warm (pages of the rows taken)
        w = statistics.median(wall(f) for _ in range(a.reps))
        g, nst = staged(f, a.staged)
        results.append((P, N, w, g, nst))
        say(f"[pf] {N} rows @ {P}: wall {w:.1f} ms ({w / N * 1e3:.1f} µs a row, {N / w * 1e3:.0f} tok/s) · staged sum "
            f"{sum(g.values()):.1f} ms over {nst:.0f} stages")
    rewind(P)
    hist = P

if a.trace:
    for N in SIZES:
        variant(a.trace)
        rewind(AT[-1])
        chunk(AT[-1], N)
        E.sync()
        os.environ["HY4_COMM_TRACE"] = f"c{N}"
        tw = wall(lambda: (rewind(AT[-1]), chunk(AT[-1], N)))
        os.environ["HY4_COMM_TRACE"] = ""
        say(f"[pf] traced chunk {N} rows @ {AT[-1]}: wall {tw:.1f} ms")
    variant(VAR[0] if VAR else "off")
if VAR:
    md.insert(0, "| at | rows | " + " | ".join(VAR) + " |\n|---:|---:|" + "---:|" * len(VAR))
# cold curve (fresh chunks while filling)
if cold:
    say("[pf] fresh chunks while filling (position: ms):  " +
        "  ".join(f"{p // 1024}K:{ms:.0f}" for p, n, ms in cold))
    md.append(f"### Fresh {a.fill_rows}-row chunks while filling (wall ms; new KV pages)\n")
    md.append("| from | rows | ms | tok/s |\n|---:|---:|---:|---:|")
    for p, n, ms in cold:
        md.append(f"| {p // 1024}K | {n} | {ms:.0f} | {n / ms * 1e3:.0f} |")
    md.append("")

for P, N, w, g, nst in results:
    gs = collections.OrderedDict()
    for k, v in g.items():
        gs[group(k)] = gs.get(group(k), 0.0) + v
    tot = sum(g.values())
    comm = sum(v for k, v in gs.items() if k.startswith(COMM))
    say(f"\n[pf] {N} rows @ {P}: wall {w:.1f} ms · staged Σ {tot:.1f} (compute {tot - comm:.1f}, collectives {comm:.1f})")
    for k, v in sorted(gs.items(), key=lambda x: -x[1]):
        say(f"    {k:52s} {v:8.1f} ms  {v / tot * 100:5.1f}%")
    say("    stages: " + " · ".join(f"{k} {v:.1f}" for k, v in g.items()))
    md.append(f"### {N} rows @ {P // 1024}K: wall {w:.0f} ms ({N / w * 1e3:.0f} tok/s) · staged Σ {tot:.0f} ms "
              f"(compute {tot - comm:.0f}, collectives {comm:.0f}; {nst:.0f} stages)\n")
    md.append("| group | ms | % |\n|---|---:|---:|")
    for k, v in sorted(gs.items(), key=lambda x: -x[1]):
        md.append(f"| {k} | {v:.1f} | {v / tot * 100:.1f} |")
    md.append("\nstages (ms a call): " + " · ".join(f"{k} {v:.1f}" for k, v in g.items()) + "\n")
if a.md and R0:
    os.makedirs(os.path.dirname(a.md), exist_ok=True)
    open(a.md, "w").write("\n".join(md) + "\n")
    say(f"[pf] wrote {a.md}")
E.close()
if a.trace:  # (each rank its own trace: rank 1's lines in its log)
    rec = [ln.rstrip("\n").split("\t") for ln in open(TRF + f".rank{a.rank}")]
    nl = int(a.trace.rstrip("s"))
    for N in SIZES:
        lab = f"c{N}"
        cls, run, prev = {}, 0, None  # collective record index → class
        for i, r in enumerate(rec):
            if r[1] != lab or r[0] == "J":
                continue
            k, b = r[0], int(r[3])
            if k == "A" and b % (15360 * 2) == 0 and b // (15360 * 2) * nl >= N // 2:
                c = "Engram all-reduce"
            elif k == "A":
                c = None
            elif k == "G":  # by bytes a lane row (lanes of N / nl rows)
                c = {4096: "candidates gather", 32896: "partials gather", 2176: "SP q_a/kv_a gather",
                     1600: "SP router/latent gather"}.get(b * nl // N, f"gather {b * nl // N} B/row")
            else:
                c = k
            if c is None:  # 3072-wide all-reduces: blocks of nl, attention then FFN in each layer
                c = "attn all-reduce" if run % 2 == 0 else "FFN all-reduce"
                prev = (prev or 0) + 1
                if prev == nl:
                    run, prev = run + 1, 0
            cls[i] = c
        wait, cnt, t0, t1 = collections.Counter(), collections.Counter(), None, None
        for r in rec:
            if r[1] != lab:
                continue
            e0, e1 = float(r[4]), float(r[5])
            t0 = e0 if t0 is None or (0 <= e0 < t0) else t0
            t1 = max(t1 or 0, float(r[6]), e1)
            if r[0] == "J" and e0 >= 0 and e1 >= 0:
                c = cls.get(int(r[3]), "?")
                wait[c] += e1 - e0
                cnt[c] += 1
        print(f"[pf] rank{a.rank} trace {N} rows, {nl} lanes: main stream waits at joins {sum(wait.values()):.1f} ms in all · " +
            " · ".join(f"{c} {w:.1f} ({cnt[c]})" for c, w in wait.most_common()) +
            f" · (first issue → last end {t1 - t0:.0f} ms)", flush=True)
