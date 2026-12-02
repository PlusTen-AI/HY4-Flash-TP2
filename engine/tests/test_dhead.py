#!/usr/bin/env python3
"""test_dhead.py — kernels/dhead on one GPU:
1. P3207 dhead_groups / dhead_gfinish (the correction gate / up: hidden-half groups of the 5 steps ahead, each step its
   embedding-half groups + the finish) == exl3_linear's bf16 output bitwise, real hidden_correction tensors (rank-0
   slices), B = 1, 2, 3; µs a step (--bench, GPU lock): exl3_linear gate + up vs the step part, and the ahead part
2. P3206 argpart + pick (two vocabulary halves, as two ranks) == torch.argmax on rows with ties across the halves,
   −0 / +0, NaN and all −inf rows
3. (--bench) P753 proxy: the correction step part / the K4 head after an idle window (a spin kernel, as a collective)
   with and without dhead_l2pf under it — µs
  tools/agent.sh <name> python3 engine/tests/test_dhead.py [--bench]"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--bench", action="store_true")
a = ap.parse_args()
m = ext.load("dhead", ext.engine_sources() + ["tests/bind/lindec_spin.cu"], log="/tmp/build-dhead.log",
             ldflags=ext.ENGINE_LDFLAGS)
bad = 0
from safetensors import safe_open  # noqa: E402
idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(key, out):
    f = safe_open(os.path.join(a.model, idx[key + ".trellis"]), "pt", device="cuda")
    tr, su, sv = (f.get_tensor(key + s) for s in (".trellis", ".suh", ".svh"))
    return [tr[:, :out // 16].contiguous(), su, sv[:out].contiguous()]


C = "model.dfly_layers.hidden_correction."
hg, hu = get(C + "gate_proj", 1536), get(C + "up_proj", 1536)
torch.manual_seed(0)
for B in (1, 2, 3):
    X = torch.randn(5 * B, 6144, device="cuda").bfloat16()
    for nm, t in (("gate", hg), ("up", hu)):
        ref, got = m.lin(t, X), m.hpre(t, X, B)
        same = torch.equal(ref.view(torch.int16), got.view(torch.int16))
        bad += not same
        print(f"[hpre] {nm} B {B} ({5 * B} rows): groups ahead + step groups + finish vs exl3_linear: "
              f"{'BITWISE' if same else 'DIFFERENT'}", flush=True)
    g2, u2 = m.hpre2(hg + hu, X, B)
    same = torch.equal(g2.view(torch.int16), m.lin(hg, X).view(torch.int16)) and \
        torch.equal(u2.view(torch.int16), m.lin(hu, X).view(torch.int16))
    bad += not same
    print(f"[hpre] gate + up paired B {B}: vs exl3_linear {'BITWISE' if same else 'DIFFERENT'}", flush=True)
if a.bench:
    for B in (1,):
        X = torch.randn(5 * B, 6144, device="cuda").bfloat16()
        us = [m.bench(hg + hu, X, B, how, 20) for how in (0, 1, 2)]
        print(f"[hpre] B {B} µs (L2 cold): gate + up exl3_linear {us[0]:.1f} · step part (2nd half groups + finish, paired) "
              f"{us[1]:.1f} · ahead part (1st half, {5 * B} rows) {us[2]:.1f}", flush=True)
if a.bench:  # P753 proxy: work after an idle window (spin) with / without the prefetch under it
    f = safe_open(os.path.join(a.model, idx[C + "down_proj.trellis"]), "pt", device="cuda")
    hd = [f.get_tensor(C + "down_proj.trellis")[:96].contiguous(), f.get_tensor(C + "down_proj.suh")[:1536].contiguous(),
          f.get_tensor(C + "down_proj.svh")]
    xz = torch.randn(1, 6144, device="cuda").bfloat16()
    for pf in (0, 6, 12):
        r = [m.pfbench(hg + hu + hd, xz, 0, pf, 0, sp, 20) for sp in (30, 50)]
        print(f"[l2pf] correction step part (P3207 gate + up half, finish, down) after a 30 / 50 µs window, prefetch "
              f"{pf} MiB: {r[0]:.1f} / {r[1]:.1f} µs", flush=True)
    hk = safe_open("/models/Hy4-flash-draft-head-EXL3/draft-head-lm_head-k4.safetensors", "pt", device="cuda")
    head = [hk.get_tensor("lm_head.trellis")[:, :3776].contiguous(), hk.get_tensor("lm_head.suh"),
            hk.get_tensor("lm_head.svh")[:60416].contiguous()]
    xh = torch.randn(1, 3072, device="cuda").bfloat16()
    for pf, ncb in ((0, 80), (4, 80), (8, 80), (8, 0)):
        r = [m.pfbench(head, xh, 1, pf, ncb, sp, 10) for sp in (15, 30)]
        print(f"[l2pf] K4 head after a 15 / 30 µs window, prefetch {pf} MiB (first {ncb or 'all'} column blocks): "
              f"{r[0]:.1f} / {r[1]:.1f} µs", flush=True)
# P3206 argmax
rows = [torch.randn(120832, device="cuda") for _ in range(6)]
rows[1][7] = rows[1].max() + 1
rows[1][60416 + 9] = rows[1][7]              # a tie across the halves → the lower id
rows[2][:] = 0.0
rows[2][100:] = -0.0                          # all zeros, −0 and +0 → id 0
rows[3][:] = float("-inf")                    # all −inf → id 0
rows[4][70000] = float("nan")                 # a NaN is the maximum
rows[4][90000] = float("nan")
rows[5][60415] = 50.0                         # the last id of half 0
lg = torch.stack(rows)
got = m.argmax2(lg).tolist()
want = torch.argmax(lg, 1).tolist()
bad += got != want
print(f"[argmax] P3206 argpart + pick {got} vs torch.argmax {want}: {'SAME' if got == want else 'DIFFERENT'}")
print(f"[dhead] {'all bitwise / same' if not bad else f'{bad} DIFFERENT'}")
