#!/usr/bin/env python3
"""test_moe_k35.py — kernels/moe routed experts at K 3.5 (Tile<7>, sc_3.50bpw: trellis [96, 96, 56]) or K 3 (Tile<6>,
sc_3.00bpw: [96, 96, 48]; --model …-3.0bpw, or --synth --synth-w 48) on one layer:
  tiles  every packed tile of sampled experts (both ranks, gate / up / down slots) decoded as the kernels do
         (moe_tile_dequant) vs tools/ref/exl3_ref.py wprime of the stored trellis slice: bitwise
  ref    rank 0 / 1 partials (T = 64) vs a torch reference on exl3_ref-dequantized experts (test_moe section 2)
  bits   decode kernels (T ≤ 32) vs the same rows inside T = 4096 (prefill kernels, current defaults), base prefill vs
         P270 / P271, T = 4096 twice: bitwise
  time   the experts call, K 3.5 vs the same layer at K 4 (--model4): decode T = 1 / 6 as a CUDA graph replay, prefill
         T = 4096 one call (L2 flushed before each, median), real routing ids (reference dumps' 'route'), GB/s of the
         distinct experts' rank slices (+ TFLOPS at 4096)
--synth: random --synth-w (56 / 48) wide trellises with the K 4 layer's scales (before the 3.5 download); a partial download is fine
(complete shards are used).
  tools/agent.sh k35 python3 engine/tests/test_moe_k35.py --model /models/Hy4-flash-EXL3-3.5bpw
Timed (--part time): build first without the lock (--part tiles), then tools/agent.sh k35 --gpu … --no-build."""
import argparse
import glob
import json
import os
import statistics
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import ext  # noqa: E402
import exl3_ref  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-3.5bpw")
ap.add_argument("--model4", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--synth", action="store_true")
ap.add_argument("--synth-w", type=int, default=56, help="--synth: trellis width (56 K 3.5, 48 K 3)")
ap.add_argument("--part", default="tiles,ref,bits,time")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--sets", default="new,K4", help="time: weight sets, measured in turns (new = this --model / --synth)")
ap.add_argument("--rounds", type=int, default=2, help="time: turns over the sets")
ap.add_argument("--tpatch", default="", help="time: also with these patches on (comma separated)")
ap.add_argument("--prof", action="store_true", help="time: µs per kernel (torch profiler) at T = 1 / 6 / 4096")
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--no-build", action="store_true", help="exit instead of compiling: timed runs under the GPU lock")
ap.add_argument("--real", default="/work/results/ref/doc_long.safetensors,/work/results/ref/en_tools.safetensors,"
                "/work/results/ref/ko_short.safetensors")
a = ap.parse_args()
parts = set(a.part.split(","))
SRC = ["src/kernels/moe/moe.cu", "src/model/patches.cc"]
if a.no_build and ext.stale("moe", SRC):
    sys.exit(f"[k35] module needs a build ({ext.stale('moe', SRC)}): build without the GPU lock first")
m = ext.load("moe", SRC, log=a.log)
dev = torch.device("cuda")
E, TOPK, H, LAT, IR = 512, 16, 3072, 1536, 768
from safetensors import safe_open  # noqa: E402


def index(d):
    f = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(f):
        return json.load(open(f))["weight_map"]
    idx = {}  # a download in progress: the complete shards
    for sh in sorted(glob.glob(os.path.join(d, "model-*.safetensors"))):
        with open(sh, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            try:
                hd = json.loads(fh.read(n))
            except ValueError:
                continue
        end = max(v["data_offsets"][1] for k, v in hd.items() if k != "__metadata__")
        if os.path.getsize(sh) >= 8 + n + end:
            idx.update({k: os.path.basename(sh) for k in hd if k != "__metadata__"})
    return idx


class Ckpt:
    def __init__(self, d):
        self.d, self.idx, self.fh = d, index(d), {}

    def get(self, name):
        f = self.idx[name]
        if f not in self.fh:
            self.fh[f] = safe_open(os.path.join(self.d, f), "pt")
        return self.fh[f].get_tensor(name)


pre = f"model.layers.{a.layer}."
C4 = Ckpt(a.model4)
C35 = None if a.synth else Ckpt(a.model)
if C35 is not None and pre + "mlp.experts.0.gate_proj.trellis" not in C35.idx:
    sys.exit(f"[k35] layer {a.layer}'s shard not complete in {a.model} (--synth, or wait)")


def layer(C, synth=False):
    """router, bias, X[(mat, part)] stacked over the 512 experts (CPU)"""
    X = {}
    for mat in ("gate", "up", "down"):
        for k in ("trellis", "suh", "svh"):
            X[mat, k] = torch.stack([C.get(f"{pre}mlp.experts.{e}.{mat}_proj.{k}") for e in range(E)]).contiguous()
        if synth:
            g = torch.Generator().manual_seed({"gate": 1, "up": 2, "down": 3}[mat])
            X[mat, "trellis"] = torch.randint(-32768, 32768, (E, 96, 96, a.synth_w), dtype=torch.int32, generator=g).to(torch.int16)
    return C.get(pre + "mlp.gate.weight").to(dev).contiguous(), C.get(pre + "mlp.gate.e_score_correction_bias").to(dev), X


def rank_weights(router, bias, X, r):
    tgu, td = m.pack(r, X["gate", "trellis"], X["up", "trellis"], X["down", "trellis"])
    sl = slice(IR * r, IR * r + IR)
    return [router, bias, tgu.to(dev), td.to(dev),
            torch.stack([X["gate", "suh"], X["up", "suh"]], 1).to(dev).contiguous(),
            torch.stack([X["gate", "svh"][:, sl], X["up", "svh"][:, sl]], 1).to(dev).contiguous(),
            X["down", "suh"][:, sl].to(dev).contiguous(), X["down", "svh"].to(dev).contiguous()]


router, bias, X = layer(C4 if a.synth else C35, a.synth)
K = exl3_ref.tile_k(X["gate", "trellis"].shape[-1])
K2 = X["gate", "trellis"].shape[-1] // 8
KN = f"K{K:g}"
print(f"[k35] layer {a.layer}: experts {tuple(X['gate', 'trellis'].shape)} (K {K}, "
      f"{'synthetic trellis, K 4 scales' if a.synth else a.model})", flush=True)
RW = [rank_weights(router, bias, X, 0), rank_weights(router, bias, X, 1)]
m.set_layer(*RW[0])
lut = exl3_ref.mul1_lut(dev)
ok = True

# ---- tiles: what the kernels multiply vs exl3_ref.wprime ---------------------------------------------------------
if "tiles" in parts:
    bad, n = 0, 0
    for r in (0, 1):
        tgu, td = RW[r][2], RW[r][3]
        for e in (0, 1, 7, 100, 255, 300, 511):
            dg = m.tile_dq(tgu[e].contiguous(), K2).view(96, 48, 2, 16, 16)  # [kt][nt][gate, up]
            dd = m.tile_dq(td[e].contiguous(), K2).view(48, 96, 16, 16)
            for j, mat in enumerate(("gate", "up")):
                wp = exl3_ref.wprime(X[mat, "trellis"][e][:, 48 * r:48 * r + 48].to(dev), lut)
                got = dg[:, :, j].permute(0, 2, 1, 3).reshape(1536, 768)
                bad += int((got.view(torch.int16) != wp.view(torch.int16)).sum())
            wp = exl3_ref.wprime(X["down", "trellis"][e][48 * r:48 * r + 48].to(dev), lut)
            bad += int((dd.permute(0, 2, 1, 3).reshape(768, 1536).view(torch.int16) != wp.view(torch.int16)).sum())
            n += 3
    ok &= bad == 0
    print(f"[k35] tiles: {n} expert slices (7 experts × gate / up / down × 2 ranks, {n * 4608} tiles) decoded as the "
          f"kernels do vs exl3_ref.wprime: {bad} values differ", flush=True)

# ---- inputs ---------------------------------------------------------------------------------------------------------
TMAX = 4096
m.scratch(TMAX)
norm_w = (C4 if a.synth else C35).get(pre + "post_attention_layernorm.weight").to(dev)
lat_key = pre + "mlp.routed_expert_down_proj."
lat_down = {k: (C4 if a.synth else C35).get(lat_key + k).to(dev) for k in ("trellis", "suh", "svh")}
g = torch.Generator(device=dev).manual_seed(0)
x = (torch.randn(TMAX, H, device=dev, generator=g) * norm_w.float()).to(torch.bfloat16).contiguous()
xl = exl3_ref.linear(x, lat_down).to(torch.bfloat16).contiguous()
ids, w = m.route(x)
bits = lambda t: t.contiguous().view(torch.int16)  # noqa: E731


def ref_partial(xl, ids, w, r):  # test_moe.py section 2 (exl3_ref-dequantized experts, the moe.h rounding points)
    T = xl.shape[0]
    sl, ts = slice(IR * r, IR * r + IR), slice(48 * r, 48 * r + 48)
    o = torch.zeros(T * TOPK, LAT, dtype=torch.bfloat16, device=dev)
    fid, fw = ids.flatten().long(), w.flatten()
    for e in fid.unique().tolist():
        pr = (fid == e).nonzero()[:, 0]
        xe = xl[pr // TOPK]
        gt = {"trellis": X["gate", "trellis"][e][:, ts].to(dev), "suh": X["gate", "suh"][e].to(dev),
              "svh": X["gate", "svh"][e][sl].to(dev)}
        ut = {"trellis": X["up", "trellis"][e][:, ts].to(dev), "suh": X["up", "suh"][e].to(dev),
              "svh": X["up", "svh"][e][sl].to(dev)}
        dt = {"trellis": X["down", "trellis"][e][ts].to(dev), "suh": X["down", "suh"][e][sl].to(dev),
              "svh": X["down", "svh"][e].to(dev)}
        gg = exl3_ref.linear(xe, gt).to(torch.bfloat16).float().clamp(max=10.0)
        uu = exl3_ref.linear(xe, ut).to(torch.bfloat16).float().clamp(-10.0, 10.0)
        act = (gg / (1.0 + torch.exp(-gg))).to(torch.bfloat16).float()
        y = exl3_ref.linear((act * uu).to(torch.bfloat16), dt)
        o[pr] = (y * fw[pr, None]).to(torch.bfloat16)
    acc = torch.zeros(T, LAT, device=dev)
    o = o.view(T, TOPK, LAT)
    for k in range(TOPK):
        acc = acc + o[:, k].float()
    return acc.to(torch.bfloat16)


if "ref" in parts:
    for r in (0, 1):
        m.set_layer(*RW[r])
        for T in (6, 64):
            y = m.experts(xl[:T], ids[:T], w[:T]).float()
            ref = ref_partial(xl[:T], ids[:T], w[:T], r).float()
            d = (y - ref).abs()
            rel = d.max().item() / ref.abs().max().item()
            ok &= rel < 1e-2
            print(f"[k35] ref rank {r} T={T}: max |Δ| {d.max().item():.3e} (max |ref| {ref.abs().max().item():.3f}, rel "
                  f"{rel:.2e}), {100 * (y == ref).float().mean().item():.2f}% elements equal", flush=True)
    m.set_layer(*RW[0])

PF = ["moe_pf_gu", "moe_pf_dncomb"]
if "bits" in parts:
    m.poison()
    full = bits(m.experts(xl, ids, w)).clone()  # current defaults (P270 on)
    again = bits(m.experts(xl, ids, w))
    rep = int((again != full).sum())
    bad = []
    for (t0, T) in ((7, 1), (100, 6), (300, 16), (1000, 32), (2000, 33), (3000, 64), (0, 1000)):
        s_ = slice(t0, t0 + T)
        i2, w2 = m.route(x[s_].contiguous())
        if not (torch.equal(i2, ids[s_]) and torch.equal(w2.view(torch.int32), w[s_].view(torch.int32))):
            bad.append(f"T={T} routing")
        m.poison()
        y2 = bits(m.experts(xl[s_].contiguous(), i2, w2))
        nb = int((y2 != full[s_]).any(1).sum())
        if nb:
            bad.append(f"T={T} {nb} rows")
    pv = []
    for st in ((False, False), (True, False), (False, True), (True, True)):
        for p_, on in zip(PF, st):
            m.set_patch(p_, on)
        m.poison()
        pv.append(int((bits(m.experts(xl, ids, w)) != full).any(1).sum()))
    for p_ in PF:
        m.set_patch(p_, p_ == "moe_pf_gu")  # back to the defaults
    ok &= rep == 0 and not bad and not any(pv)
    print(f"[k35] bits: T = 1, 6, 16, 32 (decode kernels), 33, 64, 1000 vs the same rows of T = {TMAX}: "
          f"{'identical' if not bad else 'DIFFERENT ' + '; '.join(bad)}; T = {TMAX} twice: {rep} differ; prefill base / "
          f"P270 / P271 / P270+P271 vs defaults: rows differing {pv}", flush=True)

if "time" in parts:
    rr = [safe_open(f, "pt").get_tensor("route")[a.layer].int() for f in a.real.split(",")]
    rid = torch.cat(rr).to(dev).contiguous()
    NR = rid.shape[0]
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    sets = {"new": (K2, RW[0])}
    if "K4" in a.sets.split(","):
        r4, b4, X4 = layer(C4)
        sets["K4"] = (8, rank_weights(r4, b4, X4, 0))
        del X4
    del X

    def slice_bytes(k2):  # one expert's rank slice: 3 × 4608 tiles + scales
        return 3 * 4608 * 4 * (4 * k2) + (2 * LAT + 2 * IR + IR + LAT) * 2

    def win(T, i):
        t0 = (i * 151) % (NR - T)
        return xl[(i * 37) % (TMAX - T):][:T].contiguous(), rid[t0:t0 + T].contiguous(), w[:T].contiguous()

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
        xs, i2, w2 = xl[:T].contiguous(), rid[:T].contiguous(), m.route(x[:T].contiguous())[1]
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

    def prof(T):
        import re
        from torch.profiler import ProfilerActivity, profile
        src = win(T, 0) if T < 64 else (xl[:T].contiguous(), rid[:T].contiguous(), w[:T].contiguous())
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            for _ in range(4):
                flush.sum()
                m.experts(*src)
            torch.cuda.synchronize()
        tot = {}
        for ev in pr.events():
            km = re.search(r"\b(k_\w+?)(<| |\(|$)", ev.name)
            if ev.device_type == torch.autograd.DeviceType.CUDA and km and "reduce" not in ev.name:
                tot[km.group(1)] = tot.get(km.group(1), 0) + ev.device_time / 4
        return ", ".join(f"{k} {v:.0f}" for k, v in tot.items())

    names = [n for n in a.sets.split(",") if n in sets]
    states = [[]] + ([a.tpatch.split(",")] if a.tpatch else [])
    for rd in range(a.rounds):
        for st in states:
            for p_ in st:
                m.set_patch(p_, True)
            tag = "+".join(st) or "defaults"
            for name in names:
                k2, rw_ = sets[name]
                m.set_layer(*rw_)
                out = []
                for T in (1, 6):
                    t, u = timed_graph(T, a.reps)
                    mb = u * slice_bytes(k2) / 1e6
                    out.append(f"T={T} {t:.1f} µs ({u:.0f} experts {mb:.1f} MB → {mb * 1e3 / t:.0f} GB/s)")
                t, u = timed_pf(4096)
                mb = u * slice_bytes(k2) / 1e6
                fl = 2 * 4096 * TOPK * (2 * LAT * IR + IR * LAT)
                out.append(f"T=4096 {t:.3f} ms ({fl / t / 1e9:.1f} TFLOPS, {u} experts {mb:.0f} MB → {mb / t:.0f} GB/s)")
                print(f"[k35] time r{rd} {tag} {KN if name == 'new' else name}: " + " · ".join(out), flush=True)
                if a.prof and rd == 0:
                    for T in (1, 6, 4096):
                        print(f"[k35]   prof {tag} {name} T={T} (µs): {prof(T)}", flush=True)
            for p_ in st:
                m.set_patch(p_, False)
    m.set_layer(*RW[0])
print(f"[k35] {'all ok' if ok else 'FAIL'}")
