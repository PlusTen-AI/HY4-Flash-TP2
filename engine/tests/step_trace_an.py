#!/usr/bin/env python3
"""step_trace_an.py — tables from step_trace.py's nsys sqlite export (rank 0):
  python3 step_trace_an.py r0.sqlite [--top 40]
Per NVTX label (v<n>), the step with the median GPU span: span (first GPU start → last end), union busy of all streams,
and the main stream (the one that runs k_embed) walked in start order with each moment given to the kernel that ends
next (excl = end − max(start, previous end), so a programmatic dependent waiting in griddepcontrol.wait counts from
its predecessor's end), its gaps split into idle (nothing on the GPU) and side (another stream busy: a join). Tables:
by category and by kernel (count, excl ms, own duration ms), and the idle gaps by (previous → next) kernel."""
import argparse
import collections
import re
import sqlite3
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("db", help="nsys sqlite export, or a torch.profiler chrome trace (.json: steps split at GPU gaps ≥ --gap)")
ap.add_argument("--top", type=int, default=40)
ap.add_argument("--rows", default="1,4", help="(.json) the steps' widths in order, --reps each")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--gap", type=float, default=2.0, help="(.json) ms of GPU silence between two steps")
a = ap.parse_args()
JSON = a.db.endswith(".json") or a.db.endswith(".json.gz")
db = None if JSON else sqlite3.connect(a.db)


def has(t):
    return db.execute("select count(*) from sqlite_master where name=?", (t,)).fetchone()[0] > 0


def cols(t):
    return [r[1] for r in db.execute(f"pragma table_info({t})")]


def load_json(path):
    """kernels / memcpys of a chrome trace (µs → ns) grouped into steps at GPU gaps; labels v<rows> in order"""
    import gzip
    import json
    op = gzip.open if path.endswith(".gz") else open
    ev = json.load(op(path, "rt"))["traceEvents"]
    out = []
    for e in ev:
        if e.get("ph") != "X":
            continue
        c = str(e.get("cat", "")).lower()
        if c not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        s0, d = float(e["ts"]) * 1e3, float(e.get("dur", 0)) * 1e3
        st = int(e.get("args", {}).get("stream", e.get("tid", 0)) or 0)
        n = e.get("name", "?")
        out.append((s0, s0 + d, st, n if c == "kernel" else c.replace("gpu_", ""), n, "k" if c == "kernel" else "m"))
    out.sort()
    steps, cur, end = [], [], -1e30
    for x in out:
        if cur and x[0] - end > a.gap * 1e6:
            steps.append(cur)
            cur = []
        cur.append(x)
        end = max(end, x[1])
    if cur:
        steps.append(cur)
    labs = [f"v{r}" for r in a.rows.split(",") for _ in range(a.reps)]
    if len(steps) != len(labs):
        print(f"[an] {len(steps)} GPU clusters, expected {len(labs)} steps — labels by order, extras dropped")
    rng = [(st[0][0], max(x[1] for x in st), labs[i]) for i, st in enumerate(steps[:len(labs)])]
    return rng, {i: st for i, st in enumerate(steps[:len(labs)])}


if JSON:
    rng, acts = load_json(a.db)
S = {} if JSON else dict(db.execute("select id, value from StringIds"))
if not JSON:
    # NVTX ranges
    nc = cols("NVTX_EVENTS")
    txt = "coalesce(text, '')" if "textId" not in nc else "coalesce(text, (select value from StringIds where id = textId), '')"
    rng = [(s, e, t) for s, e, t in db.execute(f"select start, end, {txt} from NVTX_EVENTS where end is not null")
           if re.fullmatch(r"v\d+", t or "")]
    rng.sort()
    # runtime calls → the NVTX range their CPU start falls in
    rt = db.execute("select start, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
    rt.sort()
    corr = {}
    j = 0
    for s, c in rt:
        while j < len(rng) and rng[j][1] < s:
            j += 1
        if j < len(rng) and rng[j][0] <= s <= rng[j][1]:
            corr[c] = j
    acts = collections.defaultdict(list)  # range index → [(start, end, stream, name, kind)]
    kc = cols("CUPTI_ACTIVITY_KIND_KERNEL")
    nm = "demangledName" if "demangledName" in kc else "shortName"
    for s, e, st, n, sn, c in db.execute(f"select start, end, streamId, {nm}, shortName, correlationId "
                                         "from CUPTI_ACTIVITY_KIND_KERNEL"):
        if c in corr:
            acts[corr[c]].append((s, e, st, S.get(n, str(n)), S.get(sn, str(sn)), "k"))
    for t, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if has(t):
            for s, e, st, c in db.execute(f"select start, end, streamId, correlationId from {t}"):
                if c in corr:
                    acts[corr[c]].append((s, e, st, kind, kind, "m"))




def short(full, sn):
    """a readable kernel name: the demangled name without namespaces / argument lists, template args kept short"""
    x = re.sub(r"^void ", "", full.replace("(anonymous namespace)::", "").replace("hy4::", "")).rstrip()
    if x.endswith(")"):  # the argument list: back to its matching parenthesis
        d = 0
        for i in range(len(x) - 1, -1, -1):
            d += {")": 1, "(": -1}.get(x[i], 0)
            if d == 0:
                x = x[:i]
                break
    x = re.sub(r"\s+", "", x)
    return x[:70] if x else sn


CATS = [("exl3", r"fused_kernel|finish_kernel"), ("moe experts", r"k_gu_dec|k_dn_dec|k_plan1|k_comb|k_rot|k_hist|k_scan"),
        ("router", r"p243|k_logits|k_topk|route"), ("attn core", r"k_dec|k_core|k_merge2|fold"),
        ("attn bmm", r"k_bmm"), ("attn prep/store", r"k_prep|k_ring_store"),
        ("indexer", r"k_proj|k_pool|k_tail|k_query|k_score|k_sel|k_merge|p330|p331|p332"),
        ("comm", r"rdma|k_ll|k_fused|k_ag|_ar_|allreduce|gather_ll|k_wait|k_copy|k_add|nccl"),
        ("ihc/norm", r"k_stats|k_finish|k_post|ihc|rmsnorm|k_norm|p360|p361"),
        ("engram", r"k_embed|k_hash|k_lookup|k_update|engram|eproj|p245"),
        ("l2pf", r"l2|prefetch"), ("misc", r"k_silu|k_f2b|k_fround|k_gather|k_add|k_b2f"), ("memcpy", r"memcpy|memset")]


def cat(n):
    for c, p in CATS:
        if re.search(p, n):
            return c
    return "other"


def walk(v):
    v = sorted(v)
    t0, t1 = v[0][0], max(x[1] for x in v)
    emb = [x for x in v if "k_embed" in x[3]]
    ms = emb[0][2] if emb else collections.Counter(x[2] for x in v).most_common(1)[0][0]
    main = [x for x in v if x[2] == ms]
    side = [x for x in v if x[2] != ms]
    # union busy
    busy, cur = 0, t0
    for s, e, *_ in v:
        if e > cur:
            busy += e - max(s, cur)
            cur = e
    def side_cover(lo, hi):  # ns of [lo, hi) covered by side-stream work
        segs = sorted((max(lo, s), min(hi, e)) for s, e, *_ in side if s < hi and e > lo)
        c, x = 0, lo
        for s, e in segs:
            if e > x:
                c += e - max(s, x)
                x = e
        return c
    excl = collections.defaultdict(float)
    own = collections.defaultdict(float)
    cnt = collections.Counter()
    gaps = collections.defaultdict(float)
    gapn = collections.Counter()
    idle = sidew = 0.0
    cur = main[0][0]
    prev = "start"
    for s, e, st, full, sn, k in main:
        n = short(full, sn)
        if s > cur:
            sc = side_cover(cur, s)
            sidew += sc
            idle += (s - cur) - sc
            gaps[(prev, n)] += (s - cur) - sc
            gapn[(prev, n)] += 1
        excl[n] += max(0, e - max(cur, s))
        own[n] += e - s
        cnt[n] += 1
        cur = max(cur, e)
        prev = n
    sown = collections.defaultdict(float)
    scnt = collections.Counter()
    for s, e, st, full, sn, k in side:
        n = short(full, sn)
        sown[n] += e - s
        scnt[n] += 1
    return dict(span=t1 - t0, busy=busy, main_end=cur - main[0][0], idle=idle, side=sidew, excl=excl, own=own, cnt=cnt,
                gaps=gaps, gapn=gapn, sown=sown, scnt=scnt, nmain=len(main), nside=len(side),
                streams=len(set(x[2] for x in v)))


by = collections.defaultdict(list)
for i, (s, e, t) in enumerate(rng):
    if acts.get(i):
        by[t].append(walk(acts[i]))
for t in sorted(by, key=lambda x: int(x[1:])):
    w = sorted(by[t], key=lambda r: r["span"])
    r = w[len(w) // 2]
    ms = 1e-6
    allv = " ".join("%.2f" % (x["span"] * ms) for x in by[t])
    print(f"== {t}: {len(w)} steps · span median {r['span'] * ms:.3f} ms (all: "
          f"{allv}) · union busy {r['busy'] * ms:.3f} · main stream "
          f"{r['nmain']} launches, side {r['nside']} on {r['streams'] - 1} streams · main gaps: idle "
          f"{r['idle'] * ms:.3f} ms, waiting on a side stream {r['side'] * ms:.3f} ms")
    cs = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for n, x in r["excl"].items():
        c = cs[cat(n)]
        c[0] += r["cnt"][n]
        c[1] += x
        c[2] += r["own"][n]
    print("   by category (main stream): count · excl ms · own ms")
    for c, (k, x, o) in sorted(cs.items(), key=lambda z: -z[1][1]):
        print(f"     {c:16s} {k:5d} {x * ms:8.3f} {o * ms:8.3f}")
    print(f"     {'gaps idle':16s} {'':5s} {r['idle'] * ms:8.3f}\n     {'gaps side':16s} {'':5s} {r['side'] * ms:8.3f}")
    print("   by kernel (main stream): count · excl ms · own ms · excl µs a call")
    for n, x in sorted(r["excl"].items(), key=lambda z: -z[1])[:a.top]:
        print(f"     {n:70s} {r['cnt'][n]:5d} {x * ms:8.3f} {r['own'][n] * ms:8.3f} {x / r['cnt'][n] / 1e3:7.2f}")
    print("   side streams: count · own ms")
    for n, x in sorted(r["sown"].items(), key=lambda z: -z[1])[:20]:
        print(f"     {n:70s} {r['scnt'][n]:5d} {x * ms:8.3f}")
    print("   idle gaps on the main stream by (previous → next): count · ms · µs each")
    for (p, n), x in sorted(r["gaps"].items(), key=lambda z: -z[1])[:a.top]:
        print(f"     {p[:44]:44s} → {n[:44]:44s} {r['gapn'][(p, n)]:5d} {x * ms:7.3f} {x / r['gapn'][(p, n)] / 1e3:6.2f}")
