#!/usr/bin/env python3
"""test_exl3_pf.py — kernels/exl3 prefill (large-M) path: every non-expert EXL3 linear of a prefill chunk (rank-0
slices), ms per call at M = 4096 (rotate + GEMM, and the rotate alone), TFLOPS, floor = FLOPs / 85 TFLOPS; with --check
the P32x patches bitwise == the base tiled path (patches off) at M 65, 1000, 4096, 8192, the three output modes.
  tools/agent.sh exl3pf --gpu python3 engine/tests/test_exl3_pf.py --model /models/Hy4-flash-EXL3-4bpw"""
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
ap.add_argument("--build-only", action="store_true")
ap.add_argument("--check", action="store_true", help="bitwise patches vs base only (no timing)")
ap.add_argument("--only", default="", help="these tags only (comma list)")
ap.add_argument("--M", default="4096")
ap.add_argument("--exact", action="store_true", help="P51x proof: error vs fp64, row invariance, determinism")
ap.add_argument("--var", default="", help="patch sets to time, ';'-separated, each a comma list ('' = base)")
a = ap.parse_args()
try:
    m = ext.load("exl3", ["src/kernels/exl3/exl3.cu", "src/kernels/misc/misc.cu", "src/model/patches.cc"],
                 log="/tmp/build-exl3.log")
except Exception:
    print(open("/tmp/build-exl3.log").read()[-6000:])
    raise
if a.build_only:
    print("[exl3pf] built")
    sys.exit(0)
idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
MINE = ("exl3_pf", "exl3_pf2")


def get(key, out=None, inp=None):
    with safe_open(os.path.join(a.model, idx[key + ".trellis"]), "pt", device="cuda") as f:
        tr, su, sv = (f.get_tensor(key + s) for s in (".trellis", ".suh", ".svh"))
    if out is not None:
        tr, sv = tr[:, :out // 16].contiguous(), sv[:out].contiguous()
    if inp is not None:
        tr, su = tr[:inp // 16].contiguous(), su[:inp].contiguous()
    return tr, su, sv


def same(x, y):
    v = torch.int16 if x.element_size() == 2 else torch.int32
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.view(v), y.view(v))


PF = (  # tag, key, slice, calls a 4096-row chunk (rank 0)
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
)
ok = True
torch.manual_seed(0)
for p in MINE:
    m.set_patch(p, False)
if a.check:
    print("[exl3pf] patches vs base (bitwise, tiled path; P1304 only — P1308 has its own chain: --exact)")
    for tag, key, sl, n in PF:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv = get(key, **sl)
        x = torch.randn(8192, su.numel(), device="cuda").bfloat16()
        res = []
        for M in (65, 1000, 4096, 8192):
            xm = x[:M].contiguous()
            for mode in (0, 1, 2):
                y0 = torch.randn(M, sv.numel(), device="cuda") if mode == 2 else None
                for p in MINE:
                    m.set_patch(p, False)
                base = m.linear(tr, su, sv, xm, mode, True, None if y0 is None else y0.clone())
                e = True
                for q in range(1):  # P1304 (same chain); P1308 is checked by --exact
                    for pi, p in enumerate(MINE):
                        m.set_patch(p, pi <= q)
                    e &= same(m.linear(tr, su, sv, xm, mode, True, None if y0 is None else y0.clone()), base)
                ok &= e
                if mode == 0:
                    res.append(f"{M} {'=' if e else 'DIFF'}")
                elif not e:
                    res.append(f"{M} mode {mode} DIFF")
            for p in MINE:
                m.set_patch(p, False)
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{tr.shape[2] // 16} S={m.split(su.numel(), sv.numel())}: "
              + " · ".join(res))
        del x
    print(f"[exl3pf] {'all passed' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)

H128 = torch.ones(1, 1, dtype=torch.float64)
while H128.shape[0] < 128:  # Sylvester order = fwht128's butterflies (strides 1 … 64, lo + hi | lo − hi)
    H128 = torch.cat([torch.cat([H128, H128], 1), torch.cat([H128, -H128], 1)], 0)
H128 = H128.cuda()


def run(p_on, tr, su, sv, x, mode=0, y0=None):
    for p in MINE:
        m.set_patch(p, p in p_on)
    return m.linear(tr, su, sv, x, mode, True, None if y0 is None else y0.clone())


if a.exact:
    # (a) error vs fp64 (same xh / W' operands; exact sums, exact output transform) for P1304 and P1308;
    # (b) P1308 rows bitwise the same for M 65 … 8192 and shuffled rows; (c) repeated runs identical; modes 1 / 2 = 0
    print("[exl3pf] P1308 proof: error vs fp64 (rows 0..1023 of M 8192), invariance, determinism")
    NEW = ("exl3_pf2",)
    for tag, key, sl, n in PF:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv = get(key, **sl)
        x = torch.randn(8192, su.numel(), device="cuda").bfloat16()
        xh = m.rotate(tr, su, sv, x[:1024].contiguous()).double()
        wp = m.reconstruct(tr, su, sv, 0).double()
        z = xh @ wp
        ex = (z.view(1024, -1, 128) @ H128).view(1024, -1) * float(torch.tensor(0.088388347648, dtype=torch.float32)) \
            * sv.double()
        del xh, wp, z
        ys = {}
        for name, on in (("P1304", ("exl3_pf",)), ("P1308", NEW)):
            y = run(on, tr, su, sv, x)
            ys[name] = y
        rms = ex.pow(2).mean().sqrt().item()
        err = {k: ((v[:1024].double() - ex).pow(2).mean().sqrt().item() / rms,
                   (v[:1024].double() - ex).abs().max().item() / rms) for k, v in ys.items()}
        yn = ys["P1308"]
        inv = True
        for M in (65, 100, 1000, 4097, 8191):
            inv &= same(run(NEW, tr, su, sv, x[:M].contiguous()), yn[:M])
        perm = torch.randperm(8192, device="cuda")
        inv &= same(run(NEW, tr, su, sv, x[perm].contiguous()), yn[perm])
        det = all(same(run(NEW, tr, su, sv, x), yn) for _ in range(2))
        for bm in ("64", "128"):  # both CTA heights (dev switch read per call), any M: the same bits
            os.environ["HY4_PF2_BM"] = bm
            inv &= same(run(NEW, tr, su, sv, x), yn) and same(run(NEW, tr, su, sv, x[:1000].contiguous()), yn[:1000])
            del os.environ["HY4_PF2_BM"]
        y0 = torch.randn(8192, sv.numel(), device="cuda")
        md = same(run(NEW, tr, su, sv, x, 1), yn.bfloat16()) and same(run(NEW, tr, su, sv, x, 2, y0), y0 + yn)
        good = inv and det and md and err["P1308"][0] <= 1.25 * err["P1304"][0]
        ok &= good
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{tr.shape[2] // 16}: rel rms / max err P1304 "
              f"{err['P1304'][0]:.3e} / {err['P1304'][1]:.3e} · P1308 {err['P1308'][0]:.3e} / {err['P1308'][1]:.3e} · "
              f"rows M65…8191+shuffle+BM64/128 {'=' if inv else 'DIFF'} · repeat {'=' if det else 'DIFF'} · "
              f"modes {'=' if md else 'DIFF'}{'' if good else '  FAIL'}")
        del x, ys, yn, ex
    for p in MINE:
        m.set_patch(p, False)
    print(f"[exl3pf] {'all passed' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)

VARS = [v.split(",") if v else [] for v in a.var.split(";")] if a.var else [[]]
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for M in [int(v) for v in a.M.split(",")]:
    tot = [0.0] * len(VARS)
    totf = totr = 0.0
    print(f"[exl3pf] M = {M}: ms per call (min of 24, variants interleaved, L2 warm), TFLOPS; floor = FLOPs / 85 TFLOPS")
    for tag, key, sl, n in PF:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv = get(key, **sl)
        x = torch.randn(M, su.numel(), device="cuda").bfloat16()
        fl = 2.0 * M * su.numel() * sv.numel()
        ts = []
        for _ in range(20):
            e0.record(); m.rotate(tr, su, sv, x); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        rot = min(ts)
        cell = []
        tv = [[] for _ in VARS]
        for _ in range(3):  # variants interleaved (other GPU users come and go): min of 3 × 8 calls
            for vi, on in enumerate(VARS):
                for p in MINE:
                    m.set_patch(p, p in on)
                tv[vi] += m.bench(tr, su, sv, x, 0, True, 8, 0)
        for vi, on in enumerate(VARS):
            ms = min(tv[vi])
            tot[vi] += n * ms
            cell.append(f"{'+'.join(on) or 'base'} {ms:.3f} ({fl / ms / 1e9:.0f} TF)")
        for p in MINE:
            m.set_patch(p, False)
        totf += n * fl / 85e9
        totr += n * rot
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{tr.shape[2] // 16} S={m.split(su.numel(), sv.numel())} x{n:2d}"
              f" floor {fl / 85e9:.3f} · rot {rot:.3f} · " + " · ".join(cell))
        del x
    print(f"  chunk sum (ms, Σ calls): floor {totf:.1f} · rotate {totr:.1f} · "
          + " · ".join(f"{'+'.join(on) or 'base'} {t:.1f}" for on, t in zip(VARS, tot)))
print(f"[exl3pf] {'all passed' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
