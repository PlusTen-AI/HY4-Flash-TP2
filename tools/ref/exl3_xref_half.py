#!/usr/bin/env python3
"""exl3_xref_half.py — exl3_ref.wprime at the half-integer bitrates (K 1.5 / 2.5 / 3.5, mul1) against ExLlamaV3's own
dequant (ext.reconstruct with K = KA + 0.5, dev @ 2d79ab5, MIT, built into the project cache) and the slow per-bit
decoder, bitwise: random trellis tiles at each half K, then (--model) whole routed-expert tensors of a checkpoint
(gate / up / down of the listed experts in the listed layers; the sc_3.50bpw experts are K 3.5, trellis [96, 96, 56]).
Integer K: tools/ref/exl3_xref.py.

  tools/agent.sh <name> env PYTHONPATH=/work/cache/exl3src:/work/cache/exl3stub TORCH_EXTENSIONS_DIR=/work/cache/exl3build \
    TORCH_CUDA_ARCH_LIST=12.1 python3 tools/ref/exl3_xref_half.py [--model /models/Hy4-flash-EXL3-3.5bpw]"""
import argparse
import glob
import json
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_ref as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="")
ap.add_argument("--layers", default="1,2,3,5,21,41", help="decoder layers whose experts are checked (complete shards only)")
ap.add_argument("--experts", default="0,7,255,511")
a = ap.parse_args()
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

lut = R.mul1_lut("cuda")
ok = True


def xr(tr):
    """ExLlamaV3's W' [in, out] fp16 of a trellis (mul1 codebook), K from the width (16K or 16K + 8)"""
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.float16, device="cuda")
    ext.reconstruct(w, tr, float(R.tile_k(tr.shape[2])), False, True)
    return w


def slow(tr, n=6):
    """mismatches of wprime vs the per-bit decoder on n random tiles"""
    wp = R.wprime(tr, lut).cpu()
    K, bad = R.tile_k(tr.shape[2]), 0
    lc = lut.cpu()
    for _ in range(n):
        ki, ni = int(torch.randint(tr.shape[0], ())), int(torch.randint(tr.shape[1], ()))
        ref = torch.tensor(R._slow_tile(tr[ki, ni].cpu().tolist(), K, lc)).view(16, 16)
        bad += int((ref != wp[ki * 16:ki * 16 + 16, ni * 16:ni * 16 + 16].float()).sum())
    return bad


res = []
for w16 in (24, 40, 56):
    K = R.tile_k(w16)
    g = torch.Generator(device="cuda").manual_seed(w16)
    tr = torch.randint(-32768, 32768, (16, 64, w16), dtype=torch.int32, device="cuda", generator=g).to(torch.int16)
    bad = int((R.wprime(tr, lut).view(torch.int16) != xr(tr).view(torch.int16)).sum())
    sb = slow(tr)
    ok &= bad == 0 and sb == 0
    res.append(f"K{K} {bad} (slow decoder {sb}/1536)")
print("[xref½] random 256x1024 (1024 tiles) a K: mismatches vs exllamav3 " + " · ".join(res), flush=True)

if a.model:
    from safetensors import safe_open
    f = os.path.join(a.model, "model.safetensors.index.json")
    if os.path.exists(f):
        idx = json.load(open(f))["weight_map"]
    else:  # a download in progress: the shards already complete
        idx = {}
        for sh in sorted(glob.glob(os.path.join(a.model, "model-*.safetensors"))):
            with open(sh, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                try:
                    hd = json.loads(fh.read(n))
                except ValueError:
                    continue
            end = max(v["data_offsets"][1] for k, v in hd.items() if k != "__metadata__")
            if os.path.getsize(sh) >= 8 + n + end:
                idx.update({k: os.path.basename(sh) for k in hd if k != "__metadata__"})
    n_t, n_bad, ks, seen = 0, 0, set(), []
    for L in a.layers.split(","):
        for e in a.experts.split(","):
            for mat in ("gate", "up", "down"):
                key = f"model.layers.{L}.mlp.experts.{e}.{mat}_proj.trellis"
                if key not in idx:
                    continue
                with safe_open(os.path.join(a.model, idx[key]), "pt", device="cuda") as fh:
                    tr = fh.get_tensor(key)
                ks.add(R.tile_k(tr.shape[2]))
                bad = int((R.wprime(tr, lut).view(torch.int16) != xr(tr).view(torch.int16)).sum())
                bad += slow(tr, 2) if n_t < 6 else 0
                n_t += 1
                n_bad += bad
                if L not in seen:
                    seen.append(L)
                if bad:
                    print(f"[xref½] {key}: {list(tr.shape)} mismatches {bad}")
    ok &= n_bad == 0
    print(f"[xref½] {a.model}: {n_t} expert tensors (layers {','.join(seen) or 'none complete'}, experts {a.experts}; "
          f"K {sorted(ks)}): mismatches {n_bad} (whole W' vs exllamav3, + the slow decoder on 2 tiles of the first 6)")
print(f"[xref½] {'all identical' if ok else 'DIFFERENT'}")
sys.exit(0 if ok else 1)
