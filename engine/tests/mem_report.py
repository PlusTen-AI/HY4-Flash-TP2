#!/usr/bin/env python3
"""mem_report.py — where a rank's memory goes (TP = 2). Two modes:

table (no GPU, no engine; any machine with the TSV):  python3 engine/tests/mem_report.py --table <table.tsv>
  [--free 118 --reserve 15 --fixed 4 --slots 4]
  Per rank, the weight bytes per group from tools/tensor_table.py's rules (experts, Engram table rows, attention,
  …), then the KV pool those leave: free − weights − fixed (CUDA context, workspaces, per-slot state) − reserve
  (server.memory_free_gib), and the tokens it holds at Hy4's per-token cache bytes on one rank (DSA MLA rows and
  IndexPool keys are split by position: 12 × (1152 + 33) / 2 = 7,110 B a token; SWA rings are replicated, a fixed
  30 × 512 × 1152 B a slot).

live (the engine, through tools/tp2.sh, which appends --rank and --head-ip):
  tools/tp2.sh mem python3 /work/src/engine/tests/mem_report.py --live [--slots 4 --ctx 1048576 --chunk 8192]
Per rank, at each point: /proc/meminfo MemAvailable / MemFree / Cached and the CUDA free memory (GB10: one pool with the
host), this process's host RSS and the node's AnonPages (other processes on the node move MemFree too), as GiB and as
the change since the previous point: before init · after init (target weights incl. the Engram rows, fixed per-slot
state, workspaces) · after engram_init (this rank's Engram rows, managed) · after dfly_init (the draft) · after the pool (P125 kv_pool_init as
the server calls it: a warm-up of the serving paths, then the pool takes min MemFree of both nodes − --reserve) · after
one prefill chunk and one verify-shaped step, and (ctx > 78K) a chunk at position 70,000 (nothing should be allocated
any more) · after close (the engine destroyed, torch's cached blocks released: should be back at "before init"). With
P125 off (HY4_PATCHES=-kv_pool): every slot's ctx positions at init, no pool point."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--live", action="store_true", help="measure the engine (else: the table estimate)")
ap.add_argument("--slots", type=int, default=4)
ap.add_argument("--ctx", type=int, default=65536, help="tokens per request at most (P125: address ranges only)")
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--block", type=int, default=6, help="DFly2 block (anchor + 5): logit rows = slots × block")
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--reserve", type=float, default=15.0, help="GiB kept free (server.memory_free_gib)")
ap.add_argument("--free", type=float, default=118.0, help="table mode: GiB free on the node before start")
ap.add_argument("--fixed", type=float, default=4.0,
                help="table mode: GiB besides weights and pool (CUDA context, workspaces, per-slot state; assumed)")
ap.add_argument("--cap", type=float, default=0.0, help="pool GiB at most (server.kv_pool_gib; 0 = no cap)")
ap.add_argument("--log", default="", help="the engine build log (default /tmp/build<rank>.log)")
ap.add_argument("--rank", type=int)
ap.add_argument("--head-ip")
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
G = 1024 ** 3
prev = {}
TOKEN_B = 12 * (1152 + 33) / 2  # DSA MLA row + IndexPool key share, split by position over the two ranks
SWA_B = 30 * 512 * 1152         # SWA rings, replicated: per slot
GROUPS = [("experts", ("expert",)), ("Engram table rows", ("engram_rows",)),
          ("attention (DSA, SWA, indexer)", ("dsa", "swa", "dsa_indexer")),
          ("dense / shared / latent / router", ("dense", "shared", "latent", "router")),
          ("embed / lm_head / iHC / norms", ("embed", "lm_head", "head", "hc")), ("Engram projections", ("engram",)),
          ("DFly2 draft", ("dfly_attn", "dfly_mlp", "dfly_head"))]


def table_report():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
    import tensor_table as TT
    rows = []
    with open(a.table) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            r = dict(zip(hdr, ln.rstrip("\n").split("\t")))
            r["dims"] = [int(x) for x in r["shape"].split("x")] if r["shape"] != "-" else []
            r["nbytes"] = int(r["nbytes"])
            rows.append(r)
    B = TT.check(rows)
    seen = {b for _, bs in GROUPS for b in bs}
    extra = [b for b in B if b not in seen and b != "vit"]
    if extra:
        raise SystemExit(f"[mem] blocks without a group: {extra}")
    for rk in (0, 1):
        tot = sum(v[rk] for v in B.values())
        print(f"[mem] rank{rk} weights {tot / G:.2f} GiB ({tot / 1e9:.2f} GB): " + " · ".join(
            f"{n} {sum(B[b][rk] for b in bs if b in B) / G:.2f}" for n, bs in GROUPS))
    w = max(sum(v[rk] for v in B.values()) for rk in (0, 1)) / G
    pool = a.free - w - a.fixed - a.reserve
    if a.cap:
        pool = min(pool, a.cap)
    swa = a.slots * SWA_B / G
    tok = (pool - swa) * G / TOKEN_B
    print(f"[mem] pool = free {a.free:g} − weights {w:.2f} − fixed {a.fixed:g} (assumed: CUDA context, workspaces) − "
          f"reserve {a.reserve:g} = {pool:.2f} GiB a rank · − SWA rings {a.slots} × {SWA_B / 2**20:.1f} MiB → "
          f"{tok / 1e6:.2f}M tokens at {TOKEN_B:.0f} B a token a rank")


if not a.live:
    table_report()
    sys.exit(0)
import ext  # noqa: E402


def point(tag):
    import torch
    m = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":")
        m[k] = int(v.split()[0]) * 1024
    torch.cuda.synchronize()
    free, tot = torch.cuda.mem_get_info()
    rss = next(int(ln.split()[1]) * 1024 for ln in open("/proc/self/status") if ln.startswith("VmRSS:"))
    cur = {"avail": m["MemAvailable"], "free": m["MemFree"], "cached": m["Cached"], "cuda free": free, "rss": rss,
           "anon": m["AnonPages"]}
    d = " · ".join(f"{k} {v / G:.2f}" + (f" ({(v - prev[k]) / G:+.2f})" if k in prev else "") for k, v in cur.items())
    print(f"[mem] rank{a.rank} {tag:16s} {d}", flush=True)
    prev.update(cur)


import torch  # noqa: E402

torch.cuda.init()
point("before init")
E = ext.load("engine", ext.engine_sources(), log=(a.log or "/tmp/build{r}.log").format(r=a.rank),
             ldflags=ext.ENGINE_LDFLAGS)
lr = a.slots * a.block
pool = E.patch_on("kv_pool")
E.init(a.model, a.table, a.rank, a.head_ip, a.slots, a.ctx, max(a.chunk, lr), lr, a.port, pool)
point("after init")
E.engram_init()
point("after engram_init")
E.dfly_init()
point("after dfly")
if pool:
    n = E.kv_pool_init(a.reserve, a.cap, True)
    point("after pool")
    lo, hi = 0, a.ctx  # the longest single request the pool holds
    while lo < hi:
        m = (lo + hi + 1) // 2
        lo, hi = (m, hi) if E.kv_need(m) <= n else (lo, m - 1)
    per = TOKEN_B
    print(f"[mem] rank{a.rank} pool {n:,} chunks · {n * 2 / 1024:.2f} GiB · ≈ {n * 2**21 / per / 1e6:.2f}M tokens "
          f"({per:.0f} B a token) · one request ≤ {lo:,} tokens · free {E.kv_free():,} · MemFree "
          f"{prev['free'] / G:.2f} GiB vs reserve {a.reserve:g}", flush=True)
base = json.load(open(a.prompts))["doc_long"]
ids = (base * (a.chunk // len(base) + 2))[:a.chunk + a.block]
E.reset(0)
E.fill(ids[:a.chunk], list(range(a.chunk)), [0], [0, a.chunk])
E.step(ids[a.chunk:a.chunk + a.block], list(range(a.chunk, a.chunk + a.block)), [0], [0, a.block], True)
if a.ctx > 70000 + a.chunk:  # a chunk at position 70,000 too (DSA's long-context select; slot 1, history set)
    E.reset(1)
    E.set_history(1, 70000)
    E.fill(ids[:a.chunk], list(range(70000, 70000 + a.chunk)), [1], [0, a.chunk])
point("after steps")
if pool:
    print(f"[mem] rank{a.rank} slot 0 holds {E.kv_held(0):,} chunks ({a.chunk + a.block:,} tokens, need "
          f"{E.kv_need(a.chunk + a.block):,}) · slot 1 {E.kv_held(1):,} ({70000 + a.chunk:,} positions) · free "
          f"{E.kv_free():,} of {E.kv_total():,}", flush=True)
E.close()
torch.cuda.empty_cache()  # the step's returned logits (torch's caching allocator), not the engine's
point("after close")
