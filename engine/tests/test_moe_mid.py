#!/usr/bin/env python3
"""test_moe_mid.py — kernels/moe at concurrent verify sizes (T = 12 … 128 rows) on one real layer, rank 0, K 4 (or
--model of the 3.5 set), P480 packing (as loaded):
  bits  T = 1 … 128 × (real ×2, random, one shared 16-expert set), intermediates poisoned: yl of each --patches config
        bitwise vs the base (every MoE patch off) and vs the defaults
  time  router (route call) and the experts call, each one CUDA graph replay, L2 flushed before each, median over
        windows; real routing = runs of 6 consecutive reference rows from spread offsets (B sequences × a verify
        block); floor = experts touched × slice bytes (+ router 3.1 MB) at 273 GB/s, and a plain torch read
  tools/agent.sh moemid python3 engine/tests/test_moe_mid.py --part bits
  tools/agent.sh moemid --gpu python3 engine/tests/test_moe_mid.py --part time --no-build"""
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
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--part", default="bits,time")
ap.add_argument("--rows", default="12,24,48,96,128")
ap.add_argument("--brows", default="", help="bits: T list (default 1 … 128)")
ap.add_argument("--reps", type=int, default=11)
ap.add_argument("--patches", default="", help="configs to compare, ';' separated, each '+name,-name' over the defaults")
ap.add_argument("--no-build", action="store_true")
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--real", default="/work/results/ref/doc_long.safetensors,/work/results/ref/en_tools.safetensors,"
                "/work/results/ref/ko_short.safetensors")
a = ap.parse_args()
parts = set(a.part.split(","))
SRC = ["src/kernels/moe/moe.cu", "src/model/patches.cc"]
if a.no_build and ext.stale("moe", SRC):
    sys.exit(f"[moemid] module needs a build ({ext.stale('moe', SRC)}): build without the GPU lock first")
m = ext.load("moe", SRC, log=a.log)
dev = torch.device("cuda")
E, TOPK, H, LAT, IR = 512, 16, 3072, 1536, 768
MOE = ["moe_route_topk", "moe_pf_gu", "moe_pf_dncomb", "moe_route_pf", "moe_dec_q", "moe_quad_ld"]
from safetensors import safe_open  # noqa: E402

idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
_fh = {}


def get(n):
    f = idx[n]
    if f not in _fh:
        _fh[f] = safe_open(os.path.join(a.model, f), "pt")
    return _fh[f].get_tensor(n)


pre = f"model.layers.{a.layer}."
X = {(mat, k): torch.stack([get(f"{pre}mlp.experts.{e}.{mat}_proj.{k}") for e in range(E)]).contiguous()
     for mat in ("gate", "up", "down") for k in ("trellis", "suh", "svh")}
k2 = X["gate", "trellis"].shape[-1] // 8
tgu, td = m.pack(0, X["gate", "trellis"], X["up", "trellis"], X["down", "trellis"])
tgu, td = m.interleave(tgu, k2), m.interleave(td, k2)
QW = (m.quad(tgu, k2, 96).to(dev), m.quad(td, k2, 48).to(dev)) if "moe_quad_ld" in a.patches else None  # P550 layout
tgu, td = tgu.to(dev), td.to(dev)
sl = slice(0, IR)
m.set_layer(get(pre + "mlp.gate.weight").to(dev).contiguous(),
            get(pre + "mlp.gate.e_score_correction_bias").to(dev).contiguous(), tgu, td,
            torch.stack([X["gate", "suh"], X["up", "suh"]], 1).to(dev).contiguous(),
            torch.stack([X["gate", "svh"][:, sl], X["up", "svh"][:, sl]], 1).to(dev).contiguous(),
            X["down", "suh"][:, sl].to(dev).contiguous(), X["down", "svh"].to(dev).contiguous())
m.set_il(True)
del X
norm_w = get(pre + "post_attention_layernorm.weight").to(dev)
TMAX = 128
m.scratch(TMAX)
_pd = {}
for ln in open(os.path.join(HERE, "..", "src", "model", "patches.def")):
    if ln.startswith("HY4_PATCH("):
        f = [v.strip() for v in ln[10:].split(",", 3)[:3]]
        _pd[f[1]] = f[2] == "true"
DEF = {p_: _pd[p_] for p_ in MOE if p_ in _pd}
g = torch.Generator(device=dev).manual_seed(0)
NX = 1024
x = (torch.randn(NX, H, device=dev, generator=g) * norm_w.float()).to(torch.bfloat16).contiguous()
xl = (torch.randn(NX, LAT, device=dev, generator=g) * 0.5).to(torch.bfloat16).contiguous()
rid = torch.cat([safe_open(f, "pt").get_tensor("route")[a.layer].int() for f in a.real.split(",")]).to(dev)
_, rw = m.route(x[:TMAX].contiguous())
NR = rid.shape[0]
print(f"[moemid] layer {a.layer} k2 {k2}: {NR} real routing rows; defaults "
      + ", ".join(f"{k} {'on' if v else 'off'}" for k, v in DEF.items()), flush=True)


def window(T, i, src="real"):
    """(xl, ids, w): runs of 6 consecutive real rows from spread offsets / random-x routing / one 16-expert set"""
    ls = xl[(i * 37) % (NX - T):][:T].contiguous()
    w = rw[(i * 7) % (TMAX + 1 - T):][:T].contiguous()
    if src == "real":
        gg = torch.Generator().manual_seed(1000 * T + i)
        offs = torch.randint(0, NR - 6, ((T + 5) // 6,), generator=gg)
        ids = torch.cat([rid[o:o + 6] for o in offs.tolist()])[:T].contiguous()
        return ls, ids, w
    if src == "rand":
        return (ls, *m.route(x[(i * 37) % (NX - T):][:T].contiguous()))
    return ls, rid[i:i + 1].repeat(T, 1).contiguous(), w


def layout(q):
    """P550 moe_quad_ld is a load-time layout: the layer's quad copy while it is on"""
    m.set_w(*(QW if q else (tgu, td)), True, bool(q))


def apply(cfg):
    """cfg: '+a,-b' over the defaults"""
    cur = dict(DEF)
    for t in [t for t in cfg.split(",") if t]:
        cur[t[1:]] = t[0] == "+"
    for k, v in cur.items():
        m.set_patch(k, v)
    layout(cur.get("moe_quad_ld", False))


def base():
    for k in DEF:
        m.set_patch(k, False)
    layout(False)


CFGS = [c for c in a.patches.split(";") if c]
ok = True
if "bits" in parts and CFGS:
    Ts = [int(v) for v in a.brows.split(",")] if a.brows else list(range(1, TMAX + 1))
    for cfg in CFGS:
        bad = []
        for T in Ts:
            for src, n in (("real", 2), ("rand", 1), ("same", 1)):
                for i in range(n):
                    ls, ids, w = window(T, i, src)
                    ys = []
                    for st in ("base", "def", cfg):
                        base() if st == "base" else apply("" if st == "def" else st)
                        m.poison()
                        ys.append(m.experts(ls, ids, w).view(torch.int16).clone())
                    for j, nm in ((1, "defaults vs base"), (2, "vs base")):
                        if not torch.equal(ys[0], ys[j]):
                            bad.append(f"{nm} {src}{i} T={T}: {(ys[0] != ys[j]).any(1).sum().item()} rows")
        apply("")
        ok &= not bad
        print(f"[moemid] bits {cfg}: T = {Ts[0]} … {Ts[-1]} ({len(Ts)}) × (real ×2, random, shared set) " +
              ("bitwise identical to the base and the defaults" if not bad else "DIFFERENT: " + "; ".join(bad[:12])),
              flush=True)

if "time" in parts:
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)  # 256 MB: L2 clean
    SLICE = (3 * 4608 * 4 * (4 * k2)) + (2 * LAT + 2 * IR + IR + LAT) * 2  # one expert's rank slice, bytes
    RB = E * H * 2 + E * 4
    BW = 273e9

    def graph(fn, st):
        sm = torch.cuda.Stream()
        sm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(sm):
            fn(*st)
        torch.cuda.current_stream().wait_stream(sm)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn(*st)
        return gr

    def replay(gr):
        flush.sum()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        gr.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1e3

    for T in [int(v) for v in a.rows.split(",")]:
        res = []
        used = [window(T, i)[1].unique().numel() for i in range(a.reps)]
        u = statistics.median(used)
        for cfg in [""] + CFGS:
            apply(cfg)
            sx = [x[:T].clone()]
            gr_r = graph(lambda xx: m.route(xx), sx)
            st = [torch.empty(T, LAT, dtype=torch.bfloat16, device=dev),
                  torch.zeros(T, TOPK, dtype=torch.int32, device=dev),
                  torch.zeros(T, TOPK, dtype=torch.float32, device=dev)]
            for d_, s_ in zip(st, window(T, 0)):
                d_.copy_(s_)
            gr_e = graph(m.experts, st)
            tr, te = [], []
            for i in range(a.reps):
                tr.append(replay(gr_r))
                for d_, s_ in zip(st, window(T, i)):
                    d_.copy_(s_)
                te.append(replay(gr_e))
            del gr_r, gr_e
            res.append((cfg or "defaults", statistics.median(tr), statistics.median(te)))
        apply("")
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
        floor = (u * SLICE + RB) / BW * 1e6
        print(f"[moemid] time T={T}: {u:.0f} experts ({u * SLICE / 1e6:.0f} MB), floor {floor:.0f} µs "
              f"(plain read {statistics.median(fl):.0f}) · " +
              " · ".join(f"{c}: route {r:.0f} + experts {ex:.0f} = {r + ex:.0f} µs ({floor / (r + ex) * 100:.0f}% of floor)"
                         for c, r, ex in res), flush=True)
print(f"[moemid] {'all ok' if ok else 'FAIL'}")
