#!/usr/bin/env python3
"""test_exl3.py — kernels/exl3 (exl3.h) against tools/ref/exl3_ref.py on real checkpoint tensors (rank-0 slices):
1. W' (reconstruct, all three decoders of exl3_dq.cuh) == exl3_ref.wprime bitwise: an expert (K 4), dense gate (K 6),
   q_b (K 8)
2. xh (exl3_rotate) == exl3_ref.rotate_in bitwise, bf16 and fp32 x
3. y (fp32) vs exl3_ref.linear: max |Δ| / max |y| (fp32 sum order only); bf16 out == bf16(fp32 out), acc == y0 + out
4. batch invariance, bitwise: rows of M = 1, 6, 64, 4096 (and the fused kernel at 4096) == the same rows at M = 8192
5. ms per call (CUDA events, median of 20): M = 1, 6 L2-cold → GB/s; dense gate / up at M = 4096 → TFLOPS
6. patches (P181 exl3_strips, P182 exl3_pdl) bitwise == base: W' from strips, y at M = 1, 6 (fused), 256 (tiled), the
   three output modes; then µs per call base vs patch at M = 1, 6: one L2-cold call, and a back-to-back chain over
   weight copies (> L2; where PDL acts)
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
a = ap.parse_args()
m = ext.load("exl3", ["src/kernels/exl3/exl3.cu", "src/model/patches.cc"], log="/tmp/build-exl3.log")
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

    print("[exl3] 4. batch invariance (bitwise vs the rows at M = 8192, tiled)")
    for tag in ("dense_gate(K6)", "dense_down(K6)", "q_b_swa(K8)"):
        tr, su, sv = W[tag]
        x = torch.randn(8192, su.numel(), device="cuda").bfloat16()
        full = m.linear(tr, su, sv, x, 0, True)
        res = []
        for M, ws in ((1, True), (6, True), (64, True), (4096, True), (4096, False)):
            e = same(m.linear(tr, su, sv, x[:M].contiguous(), 0, ws), full[:M])
            ok &= e
            res.append(f"{M}{'' if ws else '(fused)'} {'=' if e else 'DIFF'}")
        print(f"  {tag} S={m.split(su.numel(), sv.numel())}: " + " · ".join(res))
        del full, x




def patches():
    """step 6"""
    global ok
    print("[exl3] 6. patches vs base (bitwise), then µs per call base → patch")
    m.set_patch("exl3_pdl", False)
    for tag in ("q_b_swa(K8)", "dense_gate(K6)", "dense_down(K6)", "lm_head(K6)"):
        tr, su, sv = W[tag]
        st = m.to_strips(tr, su, sv)
        e = same(m.reconstruct(st, su, sv, 0, True), m.reconstruct(tr, su, sv, 0, False))
        res = [f"W' {'=' if e else 'DIFF'}"]
        ok &= e
        for M, ws in ((1, False), (6, False), (256, True)):
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            base = [m.linear(tr, su, sv, x, mode, ws, y0) for mode, y0 in ((0, None), (1, None), (2, torch.ones(M, sv.numel(), device="cuda")))]
            for name, kw in (("strips", {"strips": True}), ("pdl", {})):
                if name == "pdl":
                    if ws:
                        continue
                    m.set_patch("exl3_pdl", True)
                got = [m.linear(st if kw else tr, su, sv, x, mode, ws, y0, **kw)
                       for mode, y0 in ((0, None), (1, None), (2, torch.ones(M, sv.numel(), device="cuda")))]
                m.set_patch("exl3_pdl", False)
                e = all(same(g, b) for g, b in zip(got, base))
                ok &= e
                res.append(f"{name} M={M} {'=' if e else 'DIFF'}")
        print(f"  {tag}: " + " · ".join(res))
    FLUSH = 256 << 20
    for tag in ("q_b_swa(K8)", "dense_gate(K6)", "lm_head(K6)"):
        tr, su, sv = W[tag]
        nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
        st = m.to_strips(tr, su, sv)
        nc = max(2, -(-(96 << 20) // nbytes))
        cp = {False: [tr.clone() for _ in range(nc)], True: [st.clone() for _ in range(nc)]}
        calls = max(8, 2 * nc)
        for M in (1, 6):
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            res = []
            for name, sp, pdl in (("base", False, False), ("strips", True, False), ("pdl", False, True), ("strips+pdl", True, True)):
                m.set_patch("exl3_pdl", pdl)
                one = statistics.median(m.bench(st if sp else tr, su, sv, x, 0, False, 20, FLUSH, sp))
                ch = statistics.median(m.bench_chain(cp[sp], su, sv, x, 0, calls, 9, sp))
                res.append(f"{name} {one * 1e3:.1f}/{ch * 1e3:.1f} us ({nbytes / one / 1e6:.0f}/{nbytes / ch / 1e6:.0f} GB/s)")
            m.set_patch("exl3_pdl", False)
            print(f"  {tag} M={M} one cold / chain: " + " · ".join(res))
        del cp
    tr, su, sv = W["dense_gate(K6)"]
    st = m.to_strips(tr, su, sv)
    x = torch.randn(4096, su.numel(), device="cuda").bfloat16()
    res = [f"{name} {statistics.median(m.bench(t, su, sv, x, 0, True, 20, 0, sp)):.3f} ms"
           for name, t, sp in (("base", tr, False), ("strips", st, True))]
    print("  dense_gate(K6) M=4096 (rotate + tiled GEMM): " + " · ".join(res))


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
