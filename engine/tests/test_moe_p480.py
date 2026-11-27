#!/usr/bin/env python3
"""test_moe_p480.py — P480 moe_pair_ld (kernels/moe: tile pairs word-interleaved at load, one 8-byte load a lane) on one
layer, K 4 (sc_4.00bpw), K 3.5 (sc_3.50bpw) and K 3 (K3: sc_3.00bpw; K3s: random 48-wide trellises with the K 4
layer's scales), rank 0:
  bits  yl with the interleaved packing vs the base packing, bitwise: T = 1 … 4096, real + random routing, decode base /
        P410, prefill P270 (default) / base / P271; intermediates poisoned
  time  the experts call base packing → P480: decode T = 1 / 4 / 6 (CUDA graph replay), prefill T = 4096 (one call),
        L2 flushed before each, median; real routing ids (reference dumps); decode also with P410; sets in turns
  tools/agent.sh k35 python3 engine/tests/test_moe_p480.py --part bits            (build + bits: no GPU lock)
  tools/agent.sh k35 --gpu python3 engine/tests/test_moe_p480.py --part time --no-build"""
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
ap.add_argument("--model4", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--model35", default="/models/Hy4-flash-EXL3-3.5bpw")
ap.add_argument("--model30", default="/models/Hy4-flash-EXL3-3.0bpw")
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--part", default="bits,time")
ap.add_argument("--sets", default="K4,K3.5")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--no-build", action="store_true", help="exit instead of compiling (timed runs under the GPU lock)")
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--real", default="/work/results/ref/doc_long.safetensors,/work/results/ref/en_tools.safetensors,"
                "/work/results/ref/ko_short.safetensors")
a = ap.parse_args()
parts = set(a.part.split(","))
SRC = ["src/kernels/moe/moe.cu", "src/model/patches.cc"]
if a.no_build and ext.stale("moe", SRC):
    sys.exit(f"[p480] module needs a build ({ext.stale('moe', SRC)}): build without the GPU lock first")
m = ext.load("moe", SRC, log=a.log)
dev = torch.device("cuda")
E, TOPK, H, LAT, IR = 512, 16, 3072, 1536, 768
from safetensors import safe_open  # noqa: E402

pre = f"model.layers.{a.layer}."


def layer(d, synth_w=0):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    fh = {}

    def get(n):
        f = idx[n]
        if f not in fh:
            fh[f] = safe_open(os.path.join(d, f), "pt")
        return fh[f].get_tensor(n)

    X = {(mat, k): torch.stack([get(f"{pre}mlp.experts.{e}.{mat}_proj.{k}") for e in range(E)]).contiguous()
         for mat in ("gate", "up", "down") for k in ("trellis", "suh", "svh")}
    for j, mat in enumerate(("gate", "up", "down") if synth_w else ()):
        g_ = torch.Generator().manual_seed(j + 1)
        X[mat, "trellis"] = torch.randint(-32768, 32768, (E, 96, 96, synth_w), dtype=torch.int32, generator=g_).to(torch.int16)
    k2 = X["gate", "trellis"].shape[-1] // 8
    tgu, td = m.pack(0, X["gate", "trellis"], X["up", "trellis"], X["down", "trellis"])
    sl = slice(0, IR)
    rest = [torch.stack([X["gate", "suh"], X["up", "suh"]], 1).to(dev).contiguous(),
            torch.stack([X["gate", "svh"][:, sl], X["up", "svh"][:, sl]], 1).to(dev).contiguous(),
            X["down", "suh"][:, sl].to(dev).contiguous(), X["down", "svh"].to(dev).contiguous()]
    r, b = get(pre + "mlp.gate.weight").to(dev).contiguous(), get(pre + "mlp.gate.e_score_correction_bias").to(dev)
    plain = [r, b, tgu.to(dev), td.to(dev)] + rest
    il = [r, b, m.interleave(tgu, k2).to(dev), m.interleave(td, k2).to(dev)] + rest
    return k2, plain, il


SETS = {}
for name in a.sets.split(","):
    SETS[name] = layer({"K4": a.model4, "K3.5": a.model35, "K3": a.model30, "K3s": a.model4}[name], 48 if name == "K3s" else 0)
    print(f"[p480] {name}: layer {a.layer} packed (k2 {SETS[name][0]}), base + interleaved", flush=True)


def use(name, il):
    k2, plain, ilw = SETS[name]
    m.set_layer(*(ilw if il else plain))
    m.set_il(il)


TMAX = 4096
m.scratch(TMAX)
g = torch.Generator(device=dev).manual_seed(0)
x = (torch.randn(TMAX, H, device=dev, generator=g) * 0.05).to(torch.bfloat16).contiguous()
xl = (torch.randn(TMAX, LAT, device=dev, generator=g) * 0.5).to(torch.bfloat16).contiguous()
rid = torch.cat([safe_open(f, "pt").get_tensor("route")[a.layer].int() for f in a.real.split(",")]).to(dev).contiguous()
NR = rid.shape[0]
use(next(iter(SETS)), False)
_, rw = m.route(x)
ok = True
DEC, PF = ["moe_dec_q"], ["moe_pf_gu", "moe_pf_dncomb"]


def setp(on):
    for p_, v in on.items():
        m.set_patch(p_, v)


if "bits" in parts:
    states = [("dec base", {"moe_dec_q": False}), ("dec P410", {"moe_dec_q": True}),
              ("pf P270", {"moe_pf_gu": True, "moe_pf_dncomb": False}), ("pf base", {"moe_pf_gu": False}),
              ("pf P271", {"moe_pf_gu": True, "moe_pf_dncomb": True})]
    cases = [(0, 1), (7, 2), (9, 4), (100, 6), (200, 8), (300, 16), (400, 32), (500, 33), (600, 64), (0, 1000), (0, 4096)]
    for name in SETS:
        bad = []
        for tag, st in states:
            setp(st)
            for (t0, T) in cases:
                if (T <= 32) != tag.startswith("dec"):
                    continue
                for src in ("real", "rand"):
                    if src == "real":
                        i2, w2 = rid[t0:t0 + T].contiguous(), rw[t0:t0 + T].contiguous()
                    else:
                        use(name, False)
                        i2, w2 = m.route(x[t0:t0 + T].contiguous())
                    ys = []
                    for il in (False, True):
                        use(name, il)
                        m.poison()
                        ys.append(m.experts(xl[t0:t0 + T].contiguous(), i2, w2).view(torch.int16).clone())
                    if not torch.equal(ys[0], ys[1]):
                        bad.append(f"{tag} {src} T={T}: {(ys[0] != ys[1]).any(1).sum().item()} rows")
            setp({"moe_dec_q": False, "moe_pf_gu": True, "moe_pf_dncomb": False})
        ok &= not bad
        print(f"[p480] bits {name}: P480 packing vs base packing, T = 1 … 4096 × (real, random) × (decode base, P410; "
              f"prefill P270, base, P271): " + ("bitwise identical" if not bad else "DIFFERENT: " + "; ".join(bad[:10])),
              flush=True)

if "time" in parts:
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def slice_bytes(k2):
        return 3 * 4608 * 4 * (4 * k2) + (2 * LAT + 2 * IR + IR + LAT) * 2

    def win(T, i):
        t0 = (i * 151) % (NR - T)
        return xl[(i * 37) % (TMAX - T):][:T].contiguous(), rid[t0:t0 + T].contiguous(), rw[:T].contiguous()

    def timed_graph(T, reps):
        st = [torch.empty(T, LAT, dtype=torch.bfloat16, device=dev), torch.zeros(T, TOPK, dtype=torch.int32, device=dev),
              torch.zeros(T, TOPK, dtype=torch.float32, device=dev)]
        for d_, s_ in zip(st, win(T, 0)):
            d_.copy_(s_)
        sm = torch.cuda.Stream()
        sm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(sm):
            m.experts(*st)
        torch.cuda.current_stream().wait_stream(sm)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            m.experts(*st)
        ts, used = [], []
        for i in range(reps):
            src = win(T, i)
            used.append(src[1].unique().numel())
            for d_, s_ in zip(st, src):
                d_.copy_(s_)
            flush.sum()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            gr.replay()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) * 1e3)
        return statistics.median(ts), statistics.median(used)

    def timed_pf(T, reps=9):
        xs, i2, w2 = xl[:T].contiguous(), rid[:T].contiguous(), rw[:T].contiguous()
        ts = []
        for _ in range(reps):
            flush.sum()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            m.experts(xs, i2, w2)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts), i2.unique().numel()

    fl = 2 * 4096 * TOPK * (2 * LAT * IR + IR * LAT)
    for rd in range(a.rounds):
        for name in SETS:
            k2 = SETS[name][0]
            for dq in (False, True):
                setp({"moe_dec_q": dq})
                out = []
                for T in (1, 4, 6):
                    r_ = []
                    for il in (False, True):
                        use(name, il)
                        t, u = timed_graph(T, a.reps)
                        r_.append((t, u))
                    mb = r_[0][1] * slice_bytes(k2) / 1e6
                    out.append(f"T={T} {r_[0][0]:.1f} → {r_[1][0]:.1f} µs ({mb * 1e3 / r_[0][0]:.0f} → "
                               f"{mb * 1e3 / r_[1][0]:.0f} GB/s, {r_[0][1]:.0f} experts)")
                if not dq:
                    r_ = []
                    for il in (False, True):
                        use(name, il)
                        r_.append(timed_pf(4096))
                    mb = r_[0][1] * slice_bytes(k2) / 1e6
                    out.append(f"T=4096 {r_[0][0]:.3f} → {r_[1][0]:.3f} ms ({fl / r_[0][0] / 1e9:.1f} → "
                               f"{fl / r_[1][0] / 1e9:.1f} TFLOPS)")
                print(f"[p480] time r{rd} {name} {'P410' if dq else 'base'}: " + " · ".join(out), flush=True)
            setp({"moe_dec_q": False})
print(f"[p480] {'all ok' if ok else 'FAIL'}")
