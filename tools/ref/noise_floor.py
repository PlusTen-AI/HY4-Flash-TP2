#!/usr/bin/env python3
"""noise_floor.py — distance between two lossless implementations at the gate's positions (logits_sel / pos_sel):
top-1 agreement, mean KL(ref ‖ x), residual relative error at layers 0 / 20 / 41, expert-set overlap at 1 / 20 / 41.
  python3 tools/ref/noise_floor.py <ref dir> <other dir> <suffix> [names]
<other dir>/<name><suffix> is a hy4_ref dump (suffix .safetensors) or an exl3_cross --sel-dump (.exl3sel.safetensors)."""
import os
import sys

import torch
from safetensors.torch import load_file


def main():
    rd, od, suf = sys.argv[1:4]
    names = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ko_short", "en_tools", "doc_long"]
    print(f"{'prompt':10} {'top-1':>6} {'KL':>8} {'rel L0':>9} {'rel L20':>9} {'rel L41':>9} {'exp L1/L20/L41':>18}")
    for n in names:
        R, O = load_file(os.path.join(rd, f"{n}.safetensors")), load_file(os.path.join(od, n + suf))
        a, b = R["logits_sel"].double(), O["logits_sel"].double()
        top1 = (a.argmax(-1) == b.argmax(-1)).double().mean().item()
        pa = torch.log_softmax(a, -1)
        kl = (pa.exp() * (pa - torch.log_softmax(b, -1))).sum(-1).mean().item()
        rel = []
        for L in (0, 20, 41):
            x = O["resid"][L] if "resid" in O else O[f"resid{L}"]
            y = R["resid"][L]
            rel.append(((x.float() - y.float()).norm() / y.float().norm()).item())
        ov = "—"
        if "route" in O:
            s = []
            for L in (1, 20, 41):
                ra, rb = R["route"][L].long(), O["route"][L].long()
                s.append((ra[:, :, None] == rb[:, None, :]).any(-1).float().mean().item())
            ov = "/".join(f"{v:.2f}" for v in s)
        print(f"{n:10} {top1:6.3f} {kl:8.4f} {rel[0]:9.2e} {rel[1]:9.2e} {rel[2]:9.2e} {ov:>18}")


if __name__ == "__main__":
    main()
