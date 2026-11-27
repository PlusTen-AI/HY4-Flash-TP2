#!/usr/bin/env python3
"""test_moe_dec.py — kernels/moe decode / verify experts (T ≤ 64) on one real layer's weights (rank 0):
  bits  T = 1 … 64, real routing (consecutive tokens of the reference dumps), random routing and one shared set of 16
        experts for every token (items of up to 32 rows), intermediates poisoned: yl of each decode patch bitwise vs
        the base (all of them off)
  time  the experts call as one CUDA graph replay (L2 flushed before each), real routing, T = 1 / 2 / 4 / 6: per window
        (the configs interleaved) µs, median and the median paired Δ vs the base; also a plain read of the same bytes
        (torch sum, L2 flushed); --dist N: N replays of one window (p10 / p50 / p90 / max)
  prof  (--prof) kernel timeline of graph replays (torch profiler): start offset and duration of each kernel
  tools/agent.sh moetail --gpu python3 engine/tests/test_moe_dec.py --model /models/Hy4-flash-EXL3-4bpw"""
import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--part", default="all", choices=["all", "bits", "time"])
ap.add_argument("--rows", default="1,2,4,6")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--prof", action="store_true")
ap.add_argument("--patches", default="moe_dec_q", help="decode expert patches, comma separated ('' = base only)")
ap.add_argument("--dist", type=int, default=0, help="time: also N replays of window 0 per config (p10 / p50 / p90 / max)")
ap.add_argument("--real", default="/work/results/ref/doc_long.safetensors,/work/results/ref/en_tools.safetensors,"
                "/work/results/ref/ko_short.safetensors")
a = ap.parse_args()
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log=a.log)
DEC = [p for p in a.patches.split(",") if p]
for p_ in DEC:
    m.set_patch(p_, False)
dev = torch.device("cuda")
E, TOPK, H, LAT, IR = 512, 16, 3072, 1536, 768

from safetensors import safe_open  # noqa: E402

idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
_fh = {}


def get(name):
    f = idx[name]
    if f not in _fh:
        _fh[f] = safe_open(os.path.join(a.model, f), "pt")
    return _fh[f].get_tensor(name)


pre = f"model.layers.{a.layer}."
router = get(pre + "mlp.gate.weight").to(dev).contiguous()
bias = get(pre + "mlp.gate.e_score_correction_bias").to(dev).contiguous()
norm_w = get(pre + "post_attention_layernorm.weight").to(dev)
X = {}
for mat in ("gate", "up", "down"):
    for k in ("trellis", "suh", "svh"):
        X[mat, k] = torch.stack([get(f"{pre}mlp.experts.{e}.{mat}_proj.{k}") for e in range(E)]).contiguous()
tgu, td = m.pack(0, X["gate", "trellis"], X["up", "trellis"], X["down", "trellis"])
tgu, td = tgu.to(dev), td.to(dev)
sl = slice(0, IR)
m.set_layer(router, bias, tgu, td, torch.stack([X["gate", "suh"], X["up", "suh"]], 1).to(dev).contiguous(),
            torch.stack([X["gate", "svh"][:, sl], X["up", "svh"][:, sl]], 1).to(dev).contiguous(),
            X["down", "suh"][:, sl].to(dev).contiguous(), X["down", "svh"].to(dev).contiguous())
del X
m.scratch(64)

g = torch.Generator(device=dev).manual_seed(0)
NX = 512
x = (torch.randn(NX, H, device=dev, generator=g) * norm_w.float()).to(torch.bfloat16).contiguous()
xl = (torch.randn(NX, LAT, device=dev, generator=g) * 0.5).to(torch.bfloat16).contiguous()
rid = torch.cat([safe_open(f, "pt").get_tensor("route")[a.layer].int() for f in a.real.split(",")]).to(dev)
_, rw = m.route(x[:64].contiguous())
NR = rid.shape[0]
print(f"[moedec] layer {a.layer}: {NR} real routing rows, patches {DEC or 'none'}", flush=True)


def window(T, i, src="real"):
    """(xl, ids, w) of window i: consecutive real rows, random-x routing, or one 16-expert set for all rows"""
    t0 = (i * 151) % (NR - T)
    ls = xl[(i * 37) % (NX - T):][:T].contiguous()
    if src == "real":
        w0 = (i * 7) % (65 - T)
        return ls, rid[t0:t0 + T].contiguous(), rw[w0:w0 + T].contiguous()
    if src == "rand":
        return (ls, *m.route(x[(i * 37) % (NX - T):][:T].contiguous()))
    ids = rid[t0:t0 + 1].repeat(T, 1).contiguous()
    return ls, ids, rw[:1].repeat(T, 1).contiguous()


def setp(names, on):
    for p_ in names:
        m.set_patch(p_, on)


ok = True
if a.part in ("all", "bits") and DEC:
    for pn in DEC + (["+".join(DEC)] if len(DEC) > 1 else []):
        bad = []
        for T in range(1, 65):
            for src, n in (("real", 3), ("rand", 1), ("same", 1)):
                for i in range(n):
                    ls, ids, w = window(T, i, src)
                    ys = []
                    for on in (False, True):
                        setp(pn.split("+"), on)
                        m.poison()
                        ys.append(m.experts(ls, ids, w).view(torch.int16).clone())
                    if not torch.equal(ys[0], ys[1]):
                        bad.append(f"{src}{i} T={T}: {(ys[0] != ys[1]).any(1).sum().item()} rows")
        setp(pn.split("+"), False)
        ok &= not bad
        print(f"[moedec] bits {pn}: T = 1 … 64 × (real ×3, random, shared set) " +
              ("bitwise identical to the base" if not bad else "DIFFERENT: " + "; ".join(bad[:12])), flush=True)

flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)  # 256 MB read: L2 clean
EXP_BYTES = (96 * 48 * 2 + 48 * 96) * 128 + (2 * LAT + 2 * IR + IR + LAT) * 2  # one expert's rank slice


def graph_of(T, names, on):
    setp(names, on)
    st = [torch.empty(T, LAT, dtype=torch.bfloat16, device=dev), torch.zeros(T, TOPK, dtype=torch.int32, device=dev),
          torch.zeros(T, TOPK, dtype=torch.float32, device=dev)]
    ls, ids, w = window(T, 0)
    for d_, s_ in zip(st, (ls, ids, w)):
        d_.copy_(s_)
    sm = torch.cuda.Stream()
    sm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sm):
        m.experts(*st)
    torch.cuda.current_stream().wait_stream(sm)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        m.experts(*st)
    setp(names, False)
    return gr, st


def timed_paired(T, graphs, reps):
    """per window i (the same routing for every config), configs interleaved: µs per (config, window)"""
    ts = [[] for _ in graphs]
    used = []
    for i in range(reps):
        ls, ids, w = window(T, i)
        used.append(ids.unique().numel())
        for c, (gr, st) in enumerate(graphs):
            flush.sum()
            for d_, s_ in zip(st, (ls, ids, w)):
                d_.copy_(s_)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            gr.replay()
            e.record()
            torch.cuda.synchronize()
            ts[c].append(s.elapsed_time(e) * 1e3)
    return ts, statistics.median(used)


if a.part in ("all", "time"):
    rows = [int(v) for v in a.rows.split(",")]
    for T in rows:
        cfgs = [(DEC, False)] + [([p_], True) for p_ in DEC] + ([(DEC, True)] if len(DEC) > 1 else [])
        graphs = [graph_of(T, names, on) for names, on in cfgs]
        ts, u = timed_paired(T, graphs, a.reps)
        if a.dist:
            dd = [[] for _ in graphs]
            for _ in range(a.dist):
                for c, (gr, st) in enumerate(graphs):
                    flush.sum()
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    gr.replay()
                    e.record()
                    torch.cuda.synchronize()
                    dd[c].append(s.elapsed_time(e) * 1e3)
            for (names, on), x in zip(cfgs, dd):
                x.sort()
                q = lambda f: x[min(len(x) - 1, int(f * len(x)))]  # noqa: E731
                print(f"[moedec] dist T={T} {'+'.join(names) if on else 'base'}: "
                      f"p10 {q(0.1):.1f} · p50 {q(0.5):.1f} · p90 {q(0.9):.1f} · max {x[-1]:.1f} µs", flush=True)
        del graphs
        res = []
        for (names, on), tc in zip(cfgs, ts):
            d = statistics.median([x - y for x, y in zip(tc, ts[0])])
            res.append((("+".join(names) if on else "base") + f" (Δ {d:+.1f})", statistics.median(tc), u))
        u = res[0][2]
        # practical floor: torch sum over the same number of contiguous expert bytes (gate/up + down), L2 flushed
        n_ = int(round(u))
        fl = []
        for _ in range(7):
            flush.sum()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            tgu[:n_].view(torch.float32).sum()
            td[:n_].view(torch.float32).sum()
            e.record()
            torch.cuda.synchronize()
            fl.append(s.elapsed_time(e) * 1e3)
        mb = u * EXP_BYTES / 1e6
        print(f"[moedec] time T={T} ({u:.0f} experts, {mb:.1f} MB; plain read {statistics.median(fl):.1f} µs): " +
              " · ".join(f"{k} {t:.1f} µs ({mb * 1e3 / t:.0f} GB/s)" for k, t, _ in res), flush=True)

if a.prof:
    from torch.profiler import ProfilerActivity, profile
    for T in [int(v) for v in a.rows.split(",")]:
        for names, on in [(DEC, False)] + [([p_], True) for p_ in DEC]:
            gr, st = graph_of(T, names, on)
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                for i in range(4):
                    flush.sum()
                    gr.replay()
                torch.cuda.synchronize()
            evs = []
            for ev in pr.events():
                if ev.device_type == torch.autograd.DeviceType.CUDA:
                    evs.append((ev.time_range.start, ev.time_range.end, ev.name))
            evs.sort()
            # group into replays: a replay starts after each flush (reduce) kernel
            lines, cur = [], None
            for s0, e0, nm in evs:
                if "reduce" in nm.lower() or "sum" in nm.lower():
                    if cur:
                        lines.append(cur)
                    cur = []
                    continue
                if cur is not None:
                    cur.append((s0, e0, nm))
            if cur:
                lines.append(cur)
            for ln in lines[-1:]:
                if not ln:
                    continue
                t0 = ln[0][0]
                print(f"[moedec] prof T={T} {'+'.join(names) if on else 'base'}: total {ln[-1][1] - t0:.1f} µs · " +
                      " · ".join(f"{nm.split('(')[0].split('::')[-1][:24]} @{s0 - t0:.1f}+{e0 - s0:.1f}"
                                 for s0, e0, nm in ln), flush=True)
            del gr
print(f"[moedec] gates: {'ok' if ok else 'FAIL'}")
