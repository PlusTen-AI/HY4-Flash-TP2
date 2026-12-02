#!/usr/bin/env python3
"""test_exl3.py — kernels/exl3 (exl3.h) against tools/ref/exl3_ref.py on real checkpoint tensors (rank-0 slices):
1. W' (reconstruct, all three decoders of kernels/expert/fmt_exl3.cuh) == exl3_ref.wprime bitwise: an expert (K 4), dense gate (K 6),
   q_b (K 8)
2. xh (exl3_rotate) == exl3_ref.rotate_in bitwise, bf16 and fp32 x
3. y (fp32) vs exl3_ref.linear: max |Δ| / max |y| (fp32 sum order only); bf16 out == bf16(fp32 out), acc == y0 + out
4. batch invariance, bitwise: rows of M = 1, 6, 64, 4096 (and the fused kernel at 4096) == the same rows at M = 8192
5. ms per call (CUDA events, median of 20): M = 1, 6 L2-cold → GB/s; dense gate / up at M = 4096 → TFLOPS
6. patches (P1300 exl3_pdl, P1301 exl3_nocl) bitwise == base: y at M = 1, 6, 16 (fused path), the three output modes;
   then µs per call base vs patch at M = 1, 6: one L2-cold call, and a back-to-back chain over weight copies (> L2;
   where PDL acts)
7. --dec: every decode / verify linear shape of a step (rank 0), M = 1 / 6: µs one L2-cold call / a CUDA graph of
   back-to-back calls over weight copies (--pred 1: behind an ordinary kernel), per patch of MINE; floor = bytes /
   237 GB/s; --dec-check: current + MINE == base bitwise at M 1…64 (bf16 / acc modes at 1, 6, 16)
  tools/agent.sh exl3 --gpu python3 engine/tests/test_exl3.py --model /models/Hy4-flash-EXL3-4bpw"""
import argparse
import json
import os
import statistics
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import ext  # noqa: E402
import exl3_ref as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--build-only", action="store_true")
ap.add_argument("--bench-only", action="store_true", help="step 5 only")
ap.add_argument("--patches-only", action="store_true", help="step 6 only")
ap.add_argument("--dec", action="store_true", help="step 7 only: every decode / verify linear shape, µs and GB/s")
ap.add_argument("--pred", type=int, default=0, help="with --dec: graph calls behind an ordinary kernel (1)")
ap.add_argument("--only", default="", help="with --dec: these tags only (comma list)")
ap.add_argument("--dec-check", action="store_true", help="with --dec: also bitwise == the base (patches off) at M 1…16, 64")
ap.add_argument("--grp", action="store_true", help="step 8 only: P1305 / P1306 group calls, bitwise vs off at M 1…64, µs")
a = ap.parse_args()
try:
    m = ext.load("exl3", ["src/kernels/exl3/exl3.cu", "src/kernels/misc/misc.cu", "src/model/patches.cc"],
                 log="/tmp/build-exl3.log")
except Exception:
    print(open("/tmp/build-exl3.log").read()[-6000:])
    raise
if a.build_only:
    print("[exl3] built")
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(key, out=None, inp=None):
    """trellis, suh, svh of <key> on the GPU; out / inp: rank-0 slice (first out / in features)."""
    with safe_open(os.path.join(a.model, idx[key + ".trellis"]), "pt", device="cuda") as f:
        tr, su, sv = (f.get_tensor(key + s) for s in (".trellis", ".suh", ".svh"))
    if out is not None:
        tr, sv = tr[:, :out // 16].contiguous(), sv[:out].contiguous()
    if inp is not None:
        tr, su = tr[:inp // 16].contiguous(), su[:inp].contiguous()
    return tr, su, sv


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.view(torch.int16 if x.element_size() == 2 else torch.int32),
                                                                      y.view(torch.int16 if y.element_size() == 2 else torch.int32))


ok = True
torch.manual_seed(0)
lut = R.mul1_lut("cuda")
SH = {  # tag: key, slice, K
    "expert(K4)": ("model.layers.1.mlp.experts.7.gate_proj", {}),
    "dense_gate(K6)": ("model.layers.0.mlp.gate_proj", {"out": 6912}),
    "dense_down(K6)": ("model.layers.0.mlp.down_proj", {"inp": 6912}),
    "q_b_swa(K8)": ("model.layers.2.self_attn.q_b_proj", {"out": 8192}),
}
W = {k: get(v[0], **v[1]) for k, v in SH.items()}


def gates():
    """steps 1-4"""
    global ok
    print("[exl3] 1. W' reconstruct vs exl3_ref.wprime (bitwise; decoders lane_frag / state / dq4)")
    WP = {}
    for tag in ("expert(K4)", "dense_gate(K6)", "q_b_swa(K8)"):
        tr, su, sv = W[tag]
        ref = R.wprime(tr, lut)
        WP[tag] = ref
        res = []
        for how in (0, 1, 2):
            got = m.reconstruct(tr, su, sv, how)
            bad = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
            ok &= bad == 0
            res.append(f"{bad}")
        print(f"  {tag} {tr.shape[0] * 16}x{tr.shape[1] * 16}: mismatches {' / '.join(res)} of {ref.numel()}")
    WP["dense_down(K6)"] = R.wprime(W["dense_down(K6)"][0], lut)

    print("[exl3] 2. xh vs exl3_ref.rotate_in (bitwise, M 64)")
    for tag in ("dense_gate(K6)", "q_b_swa(K8)"):
        tr, su, sv = W[tag]
        for dt in (torch.bfloat16, torch.float32):
            x = (torch.randn(64, su.numel(), device="cuda") * 3).to(dt)
            e = same(m.rotate(tr, su, sv, x), R.rotate_in(x, su))
            ok &= e
            print(f"  {tag} x {str(dt)[6:]}: {'identical' if e else 'DIFFERENT'}")

    print("[exl3] 3. y vs exl3_ref.linear (fp32): max|Δ|/max|y| · bf16 / acc modes bitwise")
    for tag in ("dense_gate(K6)", "dense_down(K6)", "q_b_swa(K8)"):
        tr, su, sv = W[tag]
        t = {"wp": WP[tag], "suh": su, "svh": sv}
        for M, ws in ((6, False), (256, True)):
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            yr = R.linear(x, t)
            y = m.linear(tr, su, sv, x, 0, ws)
            rel = float((y - yr).abs().max() / yr.abs().max())
            yb = m.linear(tr, su, sv, x, 1, ws)
            y0 = torch.randn_like(y)
            ya = m.linear(tr, su, sv, x, 2, ws, y0.clone())
            eb, ea = same(yb, y.bfloat16()), same(ya, y0 + y)
            yf = m.linear(tr, su, sv, x.float(), 0, ws)  # fp32 x of bf16 values: same xh, same y
            ef = same(yf, y)
            ok &= rel < 1e-5 and eb and ea and ef
            print(f"  {tag} M={M} ({'tiled' if ws else 'fused'}): max rel {rel:.2e} · bf16 {'ok' if eb else 'DIFF'} · "
                  f"acc {'ok' if ea else 'DIFF'} · fp32 x {'ok' if ef else 'DIFF'}")

    # P1308 exl3_pf2 (prefill rule 11-28: its own accumulation order on in, out ≥ 3072, M > 64) is not the decode chain:
    # on those shapes the decode-chain rows are compared with M = 8192 under P1308 off, and P1308's own rows (4096) with
    # its M = 8192 (prefill batch invariance; its error level vs fp64: test_exl3_pf.py --exact)
    print("[exl3] 4. batch invariance (bitwise vs the rows at M = 8192, tiled; P1308 shapes: chain rows vs P1308 off)")
    for tag in ("dense_gate(K6)", "dense_down(K6)", "q_b_swa(K8)"):
        tr, su, sv = W[tag]
        p510 = su.numel() >= 3072 and sv.numel() >= 3072 and m.get_patch("exl3_pf2")
        x = torch.randn(8192, su.numel(), device="cuda").bfloat16()
        if p510:
            m.set_patch("exl3_pf2", False)
        full = m.linear(tr, su, sv, x, 0, True)
        if p510:
            m.set_patch("exl3_pf2", True)
            pf2 = m.linear(tr, su, sv, x, 0, True)
        res = []
        for M, ws in ((1, True), (6, True), (64, True), (4096, True), (4096, False)):
            if p510 and M == 4096 and ws:
                e = same(m.linear(tr, su, sv, x[:M].contiguous(), 0, ws), pf2[:M])
                ok &= e
                res.append(f"4096(P1308 vs P1308) {'=' if e else 'DIFF'}")
                m.set_patch("exl3_pf2", False)
            e = same(m.linear(tr, su, sv, x[:M].contiguous(), 0, ws), full[:M])
            if p510 and M == 4096 and ws:
                m.set_patch("exl3_pf2", True)
            ok &= e
            res.append(f"{M}{'' if ws else '(fused)'} {'=' if e else 'DIFF'}")
        print(f"  {tag} S={m.split(su.numel(), sv.numel())}: " + " · ".join(res))
        del full, x




def patches():
    """step 6"""
    global ok
    print("[exl3] 6. patches vs base (bitwise), then µs per call base → patch")
    PS = ("exl3_pdl", "exl3_nocl")

    def setp(*on):
        for n in PS:
            m.set_patch(n, n in on)
    VAR = (("base", ()), ("pdl", ("exl3_pdl",)), ("nocl", ("exl3_nocl",)), ("nocl+pdl", PS))
    for tag in ("q_b_swa(K8)", "dense_gate(K6)", "dense_down(K6)", "lm_head(K6)"):
        tr, su, sv = W[tag]
        res = []
        for M in (1, 6, 16):  # the fused path (ws given: P1301's partials)
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            modes = ((0, None), (1, None), (2, torch.ones(M, sv.numel(), device="cuda")))
            setp()
            base = [m.linear(tr, su, sv, x, mode, True, None if y0 is None else y0.clone()) for mode, y0 in modes]
            for name, on in VAR[1:]:
                setp(*on)
                e = all(same(m.linear(tr, su, sv, x, mode, True, None if y0 is None else y0.clone()), b)
                        for (mode, y0), b in zip(modes, base))
                ok &= e
                res.append(f"{name} M={M} {'=' if e else 'DIFF'}")
        setp()
        print(f"  {tag}: " + " · ".join(res))
    FLUSH = 256 << 20
    for tag in ("q_b_swa(K8)", "dense_gate(K6)", "lm_head(K6)"):
        tr, su, sv = W[tag]
        nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
        nc = max(2, -(-(96 << 20) // nbytes))
        cp = [tr.clone() for _ in range(nc)]
        calls = max(8, 2 * nc)
        for M in (1, 6):
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            res = []
            for name, on in VAR:
                setp(*on)
                one = statistics.median(m.bench(tr, su, sv, x, 0, True, 20, FLUSH))
                ch = statistics.median(m.bench_chain(cp, su, sv, x, 0, calls, 9))
                res.append(f"{name} {one * 1e3:.1f}/{ch * 1e3:.1f} us ({nbytes / one / 1e6:.0f}/{nbytes / ch / 1e6:.0f} GB/s)")
            setp()
            print(f"  {tag} M={M} one cold / chain: " + " · ".join(res))
        del cp


MINE = ()  # decode patches under test (names), switched on with --dec-check
DEC = (  # tag, key, slice, calls a step (rank 0's slice, the decode / verify shapes of model.cc)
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


DM = (1, 4, 6)  # --dec row counts


def dec():
    """step 7: µs per call at M 1 / 6 — one L2-cold call, and a CUDA graph of back-to-back calls over weight copies
    (> L2: DRAM, behind a predecessor as in the step graph); floor = bytes / 237 GB/s (GB10 streaming read)"""
    global ok
    fl = torch.ones((1 << 30) // 4, device="cuda")
    fl.sum()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(5):
        e0.record(); fl.sum(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    print(f"[exl3] 7. decode shapes (torch read 1 GiB: {(1 << 30) / statistics.median(ts) / 1e6:.0f} GB/s)")
    del fl
    VARS = [("cur", ())] + [(p, (p,)) for p in MINE] + ([("all", MINE)] if len(MINE) > 1 else [])
    tot = {M: [[0.0, 0.0] for _ in VARS] for M in DM}
    for tag, key, sl, n in DEC:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv = get(key, **sl)
        nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
        S = m.split(su.numel(), sv.numel())
        if a.dec_check:  # the current path (default patches + MINE, ws) == the base (no patches, cluster kernel)
            res = True
            for M in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33, 64):
                x = torch.randn(M, su.numel(), device="cuda").bfloat16()
                for p in ("exl3_pdl", "exl3_nocl") + MINE:
                    m.set_patch(p, True)
                cur = m.linear(tr, su, sv, x, 0, True)
                for p in ("exl3_pdl", "exl3_nocl") + MINE:
                    m.set_patch(p, False)
                res &= same(cur, m.linear(tr, su, sv, x, 0, False))
                if M in (1, 6, 16):  # bf16 out, acc
                    y0 = torch.randn(M, sv.numel(), device="cuda")
                    for p in ("exl3_pdl", "exl3_nocl") + MINE:
                        m.set_patch(p, True)
                    cb, ca = m.linear(tr, su, sv, x, 1, True), m.linear(tr, su, sv, x, 2, True, y0.clone())
                    for p in ("exl3_pdl", "exl3_nocl") + MINE:
                        m.set_patch(p, False)
                    res &= same(cb, m.linear(tr, su, sv, x, 1, False)) and same(ca, m.linear(tr, su, sv, x, 2, False, y0.clone()))
            m.set_patch("exl3_pdl", True), m.set_patch("exl3_nocl", True)
            ok &= res
        nc = max(2, -(-(96 << 20) // nbytes))
        cp = [tr.clone() for _ in range(nc)]
        calls = max(16, 2 * nc)
        line = []
        for M in DM:
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            cell = []
            pr = statistics.median(m.bench_graph(cp, su, sv, x, 0, calls, 9, 2)) * 1e3 if a.pred else 0.0
            if a.pred:
                cell.append(f"(pred {pr:.1f})")
            for vi, (vn, on) in enumerate(VARS):
                for p in MINE:
                    m.set_patch(p, p in on)
                one = statistics.median(m.bench(tr, su, sv, x, 0, True, 20, 256 << 20)) * 1e3
                gr = statistics.median(m.bench_graph(cp, su, sv, x, 0, calls, 9, a.pred)) * 1e3
                if a.pred:
                    gr -= pr
                tot[M][vi][0] += n * gr
                tot[M][vi][1] += n * (nbytes / 237e3)
                cell.append(f"{vn} {gr:.1f}" + (f" ({nbytes / gr / 1e3:.0f} GB/s)" if vi in (0, len(VARS) - 1) else "")
                            if a.pred else f"{vn} {one:.1f}/{gr:.1f}" + (f" ({nbytes / gr / 1e3:.0f} GB/s)" if vi in (0, len(VARS) - 1) else ""))
            for p in MINE:
                m.set_patch(p, False)
            line.append(f"M={M} " + " ".join(cell))
        fl_us = nbytes / 237e3
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} S={S} {nbytes / 1e6:6.2f} MB x{n:2d} floor {fl_us:6.1f} us · "
              + " · ".join(line) + (f" · bitwise {'=' if res else 'DIFF'}" if a.dec_check else ""))
        del cp
    for M in DM:
        print(f"  step sum M={M} (graph, ms; floor {tot[M][0][1] / 1e3:.2f}): "
              + " · ".join(f"{vn} {tot[M][vi][0] / 1e3:.2f}" for vi, (vn, _) in enumerate(VARS)))


GRP = (  # tag, kind (bind/exl3.cpp group), key a, slice a, key b, slice b, calls a step
    ("qa+kva", 0, "model.layers.2.self_attn.q_a_proj", {}, "model.layers.2.self_attn.kv_a_proj_with_mqa", {}, 42),
    ("sh_gate+up", 1, "model.layers.2.mlp.shared_experts.gate_proj", {"out": 768},
     "model.layers.2.mlp.shared_experts.up_proj", {"out": 768}, 41),
    ("sh_down", 2, "model.layers.2.mlp.shared_experts.down_proj", {"inp": 768}, None, None, 41),
    ("lat_up", 3, "model.layers.2.mlp.routed_expert_up_proj", {}, None, None, 41),
)
GP = {0: ("exl3_pair",), 1: ("exl3_pair", "exl3_epi"), 2: ("exl3_epi",), 3: ("exl3_epi",)}


def grp():
    """step 8: P1305 exl3_pair / P1306 exl3_epi — the model.cc call (patch, else the base calls + misc kernels): outputs
    bitwise on == off at M 1…64; µs per call, CUDA graph of back-to-back calls over weight copies behind an ordinary
    kernel (its time subtracted), off → on"""
    global ok
    print("[exl3] 8. group calls (P1305 / P1306): bitwise on == off, graph µs off → on")
    tot = {M: [0.0, 0.0] for M in DM}

    def setp(kind, on):
        for p in GP[kind]:
            m.set_patch(p, on)
    for tag, kind, ka, sa, kb, sb, n in GRP:
        tr0, su0, sv0 = get(ka, **sa)
        tr1, su1, sv1 = get(kb, **sb) if kb else (tr0, su0, sv0)
        res = True
        for M in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33, 64):
            x = torch.randn(M, su0.numel(), device="cuda").bfloat16()
            y0 = torch.randn(M, sv0.numel(), device="cuda")
            outs = []
            for on in (False, True):
                setp(kind, on)
                outs.append(m.group(kind, tr0, su0, sv0, tr1, su1, sv1, x, y0.clone() if kind == 3 else None))
            setp(kind, False)
            e = all(same(u, v) for u, v in zip(*outs))
            if not e:
                print(f"    {tag} M={M} DIFF")
            res &= e
        ok &= res
        nbytes = sum(t.numel() * 2 for t in (tr0, su0, sv0)) + (sum(t.numel() * 2 for t in (tr1, su1, sv1)) if kb else 0)
        nc = max(2, -(-(96 << 20) // nbytes))
        cp0 = [tr0.clone() for _ in range(nc)]
        cp1 = [tr1.clone() for _ in range(nc)] if kb else cp0
        calls = max(16, 2 * nc)
        line = []
        for M in DM:
            x = torch.randn(M, su0.numel(), device="cuda").bfloat16()
            pr = statistics.median(m.group_graph(kind, cp0, su0, sv0, cp1, su1, sv1, x, calls, 9, 2)) * 1e3
            t = []
            for on in (False, True):
                setp(kind, on)
                t.append(statistics.median(m.group_graph(kind, cp0, su0, sv0, cp1, su1, sv1, x, calls, 9, 1)) * 1e3 - pr)
            setp(kind, False)
            tot[M][0] += n * t[0]
            tot[M][1] += n * t[1]
            line.append(f"M={M} {t[0]:.1f} → {t[1]:.1f}")
        print(f"  {tag:10s} {nbytes / 1e6:5.2f} MB floor {nbytes / 237e3:5.1f} us x{n} · " + " · ".join(line) +
              f" · bitwise {'=' if res else 'DIFF'}")
        del cp0, cp1
    print("  step sum (ms, off → on): " + " · ".join(f"M={M} {tot[M][0] / 1e3:.3f} → {tot[M][1] / 1e3:.3f}" for M in DM))


if a.grp:
    grp()
    print(f"[exl3] {'all passed' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)
if a.dec:
    dec()
    print(f"[exl3] {'all passed' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)
if a.patches_only:
    W["lm_head(K6)"] = get("lm_head", out=60416)
    patches()
    print(f"[exl3] {'all passed' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)
if not a.bench_only:
    gates()
print("[exl3] 5. ms per call (median of 20)")
FLUSH = 256 << 20
W["lm_head(K6)"] = get("lm_head", out=60416)
for tag in ("q_b_swa(K8)", "dense_gate(K6)", "lm_head(K6)"):
    tr, su, sv = W[tag]
    nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
    res = []
    for M in (1, 6):
        x = torch.randn(M, su.numel(), device="cuda").bfloat16()
        ms = statistics.median(m.bench(tr, su, sv, x, 0, False, 20, FLUSH))
        res.append(f"M={M} {ms * 1e3:.1f} us {nbytes / ms / 1e6:.0f} GB/s")
    print(f"  {tag} {su.numel()}->{sv.numel()} S={m.split(su.numel(), sv.numel())} ({nbytes / 1e6:.1f} MB, L2 cold): "
          + " · ".join(res) + f" (peak 273 GB/s)")
for tag, key in (("dense_gate(K6)", "model.layers.0.mlp.gate_proj"), ("dense_up(K6)", "model.layers.0.mlp.up_proj")):
    tr, su, sv = W[tag] if tag in W else get(key, out=6912)
    M = 4096
    x = torch.randn(M, su.numel(), device="cuda").bfloat16()
    ms = statistics.median(m.bench(tr, su, sv, x, 0, True, 20, 0))
    print(f"  {tag} M={M}: {ms:.3f} ms · {2.0 * M * su.numel() * sv.numel() / ms / 1e9:.1f} TFLOPS (rotate + GEMM)")
if not a.bench_only:
    patches()
print(f"[exl3] {'all passed' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
