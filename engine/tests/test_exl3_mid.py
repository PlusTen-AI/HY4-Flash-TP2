#!/usr/bin/env python3
"""test_exl3_mid.py — P1309 exl3_mid: the EXL3 dense linears of a decode / verify step at the row counts of concurrent
verify steps (M 12 … 128), real tensors of the sc_4.00bpw (K 8 / 6) and sc_3.50bpw (K 7 / 5) checkpoints.
1. bitwise (default): in a decode step (exl3_dec_step), P1309 (its table and each of its 3 kernels forced) and P1309 off
   (the cluster kernel past 64 rows) == the cluster kernel (no ws, patches off) at M 12, 17, 24, 31, 33, 48, 64, 65,
   96, 127, 128, three output modes (bf16 / acc at 24, 96, 128); rows 0…5 == the M = 6 defaults (P1301 / P1307 path)
2. --bench: µs per call (CUDA graph of back-to-back calls over weight copies > L2, median of 9, best of 3 interleaved
   rounds) at M 12 / 24 / 48 / 96 / 128: today (no decode step: P1301 ≤ 16, cluster 17–64, P1304 / P1308 > 64) · decode step
   without P1309 (cluster) · P1309 (its table) [· --variants: its kernels forced]; floor = max(bytes / 273 GB/s,
   FLOPs / 74 TF); step sums × calls a step
  tools/agent.sh exl3mid python3 engine/tests/test_exl3_mid.py --model /models/Hy4-flash-EXL3-4bpw \\
      --model35 /models/Hy4-flash-EXL3-3.5bpw
  tools/agent.sh exl3mid --gpu python3 engine/tests/test_exl3_mid.py --model … --bench"""
import argparse
import json
import os
import statistics
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--model35", default="")
ap.add_argument("--build-only", action="store_true")
ap.add_argument("--bench", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--ms", default="12,24,48,96,128")
ap.add_argument("--k35", action="store_true", help="with --bench: the 3.5 checkpoint's shapes instead")
ap.add_argument("--variants", action="store_true", help="with --bench: also P1309's three kernels forced")
a = ap.parse_args()
try:
    m = ext.load("exl3", ["src/kernels/exl3/exl3.cu", "src/kernels/misc/misc.cu", "src/model/patches.cc"],
                 log="/tmp/build-exl3.log")
except Exception:
    print(open("/tmp/build-exl3.log").read()[-6000:])
    raise
if a.build_only:
    print("[mid] built")
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
PATCHES = ("exl3_pdl", "exl3_nocl", "exl3_deep", "exl3_fin", "exl3_pf", "exl3_pf2", "exl3_w2", "exl3_pair",
           "exl3_epi", "exl3_mid", "exl3_mid_fr", "exl3_mid_pair", "exl3_mid_tk")
NEW = ("exl3_mid", "exl3_mid_fr", "exl3_mid_pair", "exl3_mid_tk")
DEF = {p: p not in NEW for p in PATCHES}  # patches.def defaults (P1309 / P1310 / P1311 off)
R1 = {"exl3_mid": True}  # round 1
R2 = {"exl3_mid": True, "exl3_mid_fr": True, "exl3_mid_pair": True, "exl3_mid_tk": True}  # round 2


def setp(dec=64, var=0, **kw):
    for n, v in DEF.items():
        m.set_patch(n, kw.get(n, v))
    m.mid_variant(var)
    m.set_dec_step(dec > 64)


def index(d):
    f = os.path.join(d, "model.safetensors.index.json")
    return json.load(open(f))["weight_map"] if d and os.path.exists(f) else {}


def get(d, idx, key, out=None, inp=None):
    with safe_open(os.path.join(d, idx[key + ".trellis"]), "pt", device="cuda") as f:
        tr, su, sv = (f.get_tensor(key + s) for s in (".trellis", ".suh", ".svh"))
    if out is not None:
        tr, sv = tr[:, :out // 16].contiguous(), sv[:out].contiguous()
    if inp is not None:
        tr, su = tr[:inp // 16].contiguous(), su[:inp].contiguous()
    return tr, su, sv


def same(x, y):
    v = torch.int16 if x.element_size() == 2 else torch.int32
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.view(v), y.view(v))


DEC = (  # tag, key, slice, calls a step (rank 0, model.cc's decode / verify linears; test_exl3_k57.py DEC4)
    ("q_a", "model.layers.2.self_attn.q_a_proj", {}, 42),
    ("kv_a", "model.layers.2.self_attn.kv_a_proj_with_mqa", {}, 42),
    ("q_b", "model.layers.2.self_attn.q_b_proj", {"out": 8192}, 42),
    ("gate_swa", "model.layers.2.self_attn.linear_gate", {"out": 8192}, 30),
    ("gate_dsa", "model.layers.1.self_attn.linear_gate", {"out": 4096}, 12),
    ("o_swa", "model.layers.2.self_attn.o_proj", {"inp": 8192}, 30),
    ("o_dsa", "model.layers.1.self_attn.o_proj", {"inp": 4096}, 12),
    ("idx_q", "model.layers.1.self_attn.compressed_indexer.query_projection", {}, 12),
    ("sh_gate", "model.layers.2.mlp.shared_experts.gate_proj", {"out": 768}, 41),
    ("sh_up", "model.layers.2.mlp.shared_experts.up_proj", {"out": 768}, 41),
    ("sh_down", "model.layers.2.mlp.shared_experts.down_proj", {"inp": 768}, 41),
    ("lat_down", "model.layers.2.mlp.routed_expert_down_proj", {}, 41),
    ("lat_up", "model.layers.2.mlp.routed_expert_up_proj", {}, 41),
    ("dense_gate", "model.layers.0.mlp.gate_proj", {"out": 6912}, 1),
    ("dense_up", "model.layers.0.mlp.up_proj", {"out": 6912}, 1),
    ("dense_down", "model.layers.0.mlp.down_proj", {"inp": 6912}, 1),
    ("lm_head", "lm_head", {"out": 60416}, 1),
)
SRC = [("4.0", a.model, index(a.model))]
if a.model35 and os.path.isdir(a.model35):
    SRC.append(("3.5", a.model35, index(a.model35)))
ok = True
torch.manual_seed(0)


def check():
    global ok
    MS = (12, 17, 24, 31, 33, 48, 64, 65, 96, 127, 128)
    print("[mid] 1. bitwise vs the cluster kernel (no ws, patches off), dec rows 128: P1309 on · off; rows 0…5 vs M 6 "
          "defaults")
    for name, d, idx in SRC:
        for tag, key, sl, _ in DEC:
            if a.only and tag not in a.only.split(","):
                continue
            if key + ".trellis" not in idx:
                continue
            tr, su, sv = get(d, idx, key, **sl)
            K = tr.shape[2] // 16
            bad = []
            x6 = None
            for M in MS:
                x = torch.randn(M, su.numel(), device="cuda").bfloat16()
                if x6 is None:
                    x6 = x[:6].contiguous()
                modes = ((0, None),) + (((1, None), (2, torch.randn(M, sv.numel(), device="cuda")))
                                        if M in (24, 96, 128) else ())
                setp(**{p: False for p in PATCHES})
                base = [m.linear(tr, su, sv, x, md, False, None if y0 is None else y0.clone()) for md, y0 in modes]
                for v in ({"exl3_mid": True, "var": 0}, {"exl3_mid": True, "var": 1}, {"exl3_mid": True, "var": 2},
                          {"exl3_mid": True, "var": 3}, {"exl3_mid": True, "var": 4}, R2, {}):
                    setp(dec=128, **v)
                    for (md, y0), b in zip(modes, base):
                        if not same(m.linear(tr, su, sv, x, md, True, None if y0 is None else y0.clone()), b):
                            bad.append(f"M{M} md{md} {v or 'off'}")
            setp(**{p: False for p in PATCHES})
            b6 = m.linear(tr, su, sv, x6, 0, False)
            setp()
            d6 = m.linear(tr, su, sv, x6, 0, True)
            setp(dec=128, exl3_mid=True)
            r6 = m.linear(tr, su, sv, torch.cat([x6, torch.randn(42, su.numel(), device="cuda").bfloat16()]), 0,
                          True)[:6]
            setp()
            if not (same(b6, d6) and same(b6, r6)):
                bad.append("rows 0-5 vs M 6")
            ok &= not bad
            print(f"  {name} {tag:10s} {su.numel():5d}->{sv.numel():5d} K{K} S={m.split(su.numel(), sv.numel())}: "
                  + ("bitwise =" if not bad else "DIFFERENT " + "; ".join(bad[:6])))
            del tr, su, sv


GRP = (  # tag, kind (bind/exl3.cpp group), a, slice, b, slice, calls a step (model.cc's P1305 / P1306 / P1311 calls)
    ("qa+kva", 0, "model.layers.2.self_attn.q_a_proj", {}, "model.layers.2.self_attn.kv_a_proj_with_mqa", {}, 42),
    ("sh_gate+up", 1, "model.layers.2.mlp.shared_experts.gate_proj", {"out": 768},
     "model.layers.2.mlp.shared_experts.up_proj", {"out": 768}, 41),
    ("sh_down", 2, "model.layers.2.mlp.shared_experts.down_proj", {"inp": 768}, None, None, 41),
    ("lat_up", 3, "model.layers.2.mlp.routed_expert_up_proj", {}, None, None, 41),
)
GSINGLE = {"qa+kva": ("q_a", "kv_a"), "sh_gate+up": ("sh_gate", "sh_up"), "sh_down": ("sh_down",), "lat_up": ("lat_up",)}


def gload(d, idx, ka, sa, kb, sb):
    tr0, su0, sv0 = get(d, idx, ka, **sa)
    tr1, su1, sv1 = get(d, idx, kb, **sb) if kb else (tr0, su0, sv0)
    return tr0, su0, sv0, tr1, su1, sv1


def gcheck():
    """P1305 / P1306 / P1311: the group calls (exl3_linear2 / _silu / _round / _acc_bf16) == the base sequence"""
    global ok
    print("[mid] 1b. group calls (P1305 / P1306 ≤ 16 rows, P1311 above) vs the base calls + misc kernels (patches off), "
          "decode step, M 1 … 128")
    for name, d, idx in SRC:
        for tag, kind, ka, sa, kb, sb, _ in GRP:
            tr0, su0, sv0, tr1, su1, sv1 = gload(d, idx, ka, sa, kb, sb)
            bad = []
            for M in (1, 6, 9, 12, 16, 17, 24, 33, 48, 64, 65, 96, 127, 128):  # (≤ 16: P1305 / P1306's own path)
                x = torch.randn(M, su0.numel(), device="cuda").bfloat16()
                y0 = torch.randn(M, sv0.numel(), device="cuda")
                setp(**{p: False for p in PATCHES})
                base = m.group(kind, tr0, su0, sv0, tr1, su1, sv1, x, y0.clone() if kind == 3 else None)
                for v in (R2, {**R1, "exl3_mid_pair": True}, {**R2, "exl3_mid_fr": False}):
                    setp(dec=128, **v)
                    out = m.group(kind, tr0, su0, sv0, tr1, su1, sv1, x, y0.clone() if kind == 3 else None)
                    if not all(same(u, w) for u, w in zip(out, base)):
                        bad.append(f"M{M}")
            setp()
            ok &= not bad
            print(f"  {name} {tag:10s} K{tr0.shape[2] // 16}: " + ("bitwise =" if not bad else "DIFFERENT " + " ".join(bad)))


def bench():
    DM = [int(v) for v in a.ms.split(",")]
    name, d, idx = SRC[1] if a.k35 and len(SRC) > 1 else SRC[0]
    VS = (("today", {}, 64), ("cluster", {}, 128), ("P1309", R1, 128), ("R2", R2, 128))
    if a.variants:  # P1309's three kernels forced
        VS += tuple((nm, {"exl3_mid": True, "var": v}, 128) for v, nm in ((1, "mid"), (2, "P320k"), (3, "tiled"),
                                                                           (4, "tk")))
    print(f"[mid] 2. {name}: µs per call M {' / '.join(map(str, DM))}: " + " · ".join(v[0] for v in VS)
          + " (graph, best of 3 rounds) — floor max(bytes / 273 GB/s, FLOPs / 74 TF)")
    tot = {M: [0.0] * (len(VS) + 1) for M in DM}
    global SUBS
    SUBS = {M: [0.0] * len(VS) for M in DM}
    for tag, key, sl, n in DEC:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv = get(d, idx, key, **sl)
        K = tr.shape[2] // 16
        nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
        nc = max(2, -(-(96 << 20) // nbytes))
        cp = [tr.clone() for _ in range(nc)]
        xs = {M: torch.randn(M, su.numel(), device="cuda").bfloat16() for M in DM}
        best = [[1e9] * len(DM) for _ in VS]
        for _ in range(3):
            for vi, (_, v, dec) in enumerate(VS):
                setp(dec=dec, **v)
                for j, M in enumerate(DM):
                    t = statistics.median(m.bench_graph(cp, su, sv, xs[M], 0, max(16, 2 * nc), 9, 0)) * 1e3
                    best[vi][j] = min(best[vi][j], t)
        setp()
        fl = []
        grouped = any(tag in v for v in GSINGLE.values())
        for j, M in enumerate(DM):
            f = max(nbytes / 273e3, 2 * M * su.numel() * sv.numel() / 74e6)
            fl.append(f)
            for vi in range(len(VS)):
                tot[M][vi] += n * best[vi][j]
                if grouped:
                    SUBS[M][vi] += n * best[vi][j]
            tot[M][-1] += n * f
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{K} S={m.split(su.numel(), sv.numel())} x{n:2d}: "
              + " · ".join(f"M{M} " + " / ".join(f"{best[vi][j]:.1f}" for vi in range(len(VS))) + f" ({fl[j]:.1f})"
                           for j, M in enumerate(DM)))
        del cp
    for M in DM:
        print(f"  step sum M={M} (ms): " + " · ".join(f"{VS[vi][0]} {tot[M][vi] / 1e3:.2f}" for vi in range(len(VS)))
              + f" (floor {tot[M][-1] / 1e3:.2f})")
    if a.only or a.variants:
        return
    # the four group calls as model.cc makes them (defaults: P1305 / P1306 on): today · P1309 · P1310 · P1310 + P1311
    GV = (("today", {}, 64), ("P1309", R1, 128), ("R2", R2, 128))
    print("[mid] 3. group calls µs M " + " / ".join(map(str, DM)) + ": " + " · ".join(v[0] for v in GV))
    single = {t: n for t, _, _, n in DEC}
    gsum = {M: [0.0] * len(GV) for M in DM}
    for tag, kind, ka, sa, kb, sb, n in GRP:
        tr0, su0, sv0, tr1, su1, sv1 = gload(d, idx, ka, sa, kb, sb)
        nbytes = sum(t.numel() * 2 for t in (tr0, su0, sv0)) + (sum(t.numel() * 2 for t in (tr1, su1, sv1)) if kb else 0)
        nc = max(2, -(-(96 << 20) // nbytes))
        cp0 = [tr0.clone() for _ in range(nc)]
        cp1 = [tr1.clone() for _ in range(nc)] if kb else cp0
        xs = {M: torch.randn(M, su0.numel(), device="cuda").bfloat16() for M in DM}
        best = [[1e9] * len(DM) for _ in GV]
        for _ in range(3):
            for vi, (_, v, dec) in enumerate(GV):
                setp(dec=dec, **v)
                for j, M in enumerate(DM):
                    t = statistics.median(m.group_graph(kind, cp0, su0, sv0, cp1, su1, sv1, xs[M], max(16, 2 * nc), 9,
                                                        0)) * 1e3
                    best[vi][j] = min(best[vi][j], t)
        setp()
        for j, M in enumerate(DM):
            for vi in range(len(GV)):
                gsum[M][vi] += n * best[vi][j]
        print(f"  {tag:10s} x{n}: " + " · ".join(f"M{M} " + " / ".join(f"{best[vi][j]:.1f}" for vi in range(len(GV)))
                                                for j, M in enumerate(DM)))
        del cp0, cp1
    for j, M in enumerate(DM):
        # singles' sums with their grouped shapes replaced by the group calls
        print(f"  step sum with groups M={M} (ms): " + " · ".join(
            f"{GV[gi][0]} {(tot[M][[0, 2, 3][gi]] - SUBS[M][[0, 2, 3][gi]] + gsum[M][gi]) / 1e3:.2f}"
            for gi in range(len(GV))) + f" (floor {tot[M][-1] / 1e3:.2f})")


if a.bench:
    bench()
else:
    check()
    gcheck()
print(f"[mid] {'all passed' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
