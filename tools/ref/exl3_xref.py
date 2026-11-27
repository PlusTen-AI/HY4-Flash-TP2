#!/usr/bin/env python3
"""exl3_xref.py — exl3_ref.wprime (integer K 1…8) against ExLlamaV3's own dequant (ext.reconstruct, dev @ 2d79ab5, MIT,
built into the project cache), bitwise: random trellis tiles at every K, then (--model) every EXL3 linear of the listed
kinds in a checkpoint (whole tensors; half-integer K skipped — kernels/moe's; --experts N adds routed experts).

  tools/agent.sh <name> env PYTHONPATH=/work/cache/exl3src:/work/cache/exl3stub TORCH_EXTENSIONS_DIR=/work/cache/exl3build \
    TORCH_CUDA_ARCH_LIST=12.1 python3 tools/ref/exl3_xref.py [--model /models/Hy4-flash-EXL3-3.5bpw]"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_ref as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="")
ap.add_argument("--layers", default="0,1,2,41", help="decoder layers whose linears are checked")
ap.add_argument("--experts", type=int, default=0, help="also routed experts 0 … N−1 of those layers (integer K: sc_3.00bpw K 3)")
a = ap.parse_args()
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

lut = R.mul1_lut("cuda")
ok = True


def xr(tr):
    """ExLlamaV3's W' [in, out] fp16 of a trellis (mul1 codebook)"""
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.float16, device="cuda")
    ext.reconstruct(w, tr, tr.shape[2] // 16, False, True)
    return w


res = []
for K in range(1, 9):
    g = torch.Generator(device="cuda").manual_seed(K)
    tr = torch.randint(-32768, 32768, (16, 64, 16 * K), dtype=torch.int32, device="cuda", generator=g).to(torch.int16)
    bad = int((R.wprime(tr, lut).view(torch.int16) != xr(tr).view(torch.int16)).sum())
    ok &= bad == 0
    res.append(f"K{K} {bad}")
print("[xref] random 256x1024 (1024 tiles) a K: mismatches " + " · ".join(res))

if a.model:
    from safetensors import safe_open
    f = os.path.join(a.model, "model.safetensors.index.json")
    if os.path.exists(f):
        idx = json.load(open(f))["weight_map"]
    else:  # a download in progress: the shards already complete
        import glob
        import struct
        idx = {}
        for sh in sorted(glob.glob(os.path.join(a.model, "model-*.safetensors"))):
            with open(sh, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hd = json.loads(fh.read(n))
            end = max(v["data_offsets"][1] for k, v in hd.items() if k != "__metadata__")
            if os.path.getsize(sh) >= 8 + n + end:
                idx.update({k: os.path.basename(sh) for k in hd if k != "__metadata__"})
    layers = {f"model.layers.{i}." for i in a.layers.split(",")}
    exp = {f".experts.{e}." for e in range(a.experts)}
    keys = sorted(k[:-8] for k in idx if k.endswith(".trellis") and (".experts." not in k or any(x in k for x in exp))
                  and "engram" not in k
                  and "embed_tokens" not in k and (k.startswith("lm_head") or any(k.startswith(p) for p in layers)
                                                   or k.startswith("model.dfly_layers.") or k.startswith("model.mtp")))
    byk = {}
    for key in keys:
        with safe_open(os.path.join(a.model, idx[key + ".trellis"]), "pt", device="cuda") as f:
            tr = f.get_tensor(key + ".trellis")
        if tr.shape[2] % 16:
            byk.setdefault(tr.shape[2] / 16, []).append(0)
            continue
        K = tr.shape[2] // 16
        bad = 0
        for c in range(0, tr.shape[1], 512):  # column chunks keep the reference's int64 temporaries small
            t = tr[:, c:c + 512].contiguous()
            bad += int((R.wprime(t, lut).view(torch.int16) != xr(t).view(torch.int16)).sum())
        ok &= bad == 0
        byk.setdefault(K, []).append(bad)
        if bad:
            print(f"[xref] {key}: K {K} {list(tr.shape)} mismatches {bad}")
    print(f"[xref] {a.model} ({len(keys)} linears, layers {a.layers} + lm_head + drafter + {a.experts} experts a layer): " + " · ".join(
        f"K{k} {len(v)} tensors {'skipped (half-integer)' if k % 1 else f'mismatches {sum(v)}'}"
        for k, v in sorted(byk.items())))
print(f"[xref] {'all identical' if ok else 'DIFFERENT'}")
sys.exit(0 if ok else 1)
