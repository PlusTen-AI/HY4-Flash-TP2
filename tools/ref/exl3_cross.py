#!/usr/bin/env python3
"""exl3_cross.py — independent cross-check: run the checkpoint with exllamav3 itself (dev @ 2d79ab5, MIT, built into
the project cache) on the gate's prompt ids and report prompt NLL / top-1; optionally dump its hidden state after every
module (embedding, Engram layers, decoder blocks, hc head, final norm) and the logits.

  PYTHONPATH=/work/cache/exl3src:/work/cache/exl3stub TORCH_EXTENSIONS_DIR=/work/cache/exl3build TORCH_CUDA_ARCH_LIST=12.1 \
    python3 tools/ref/exl3_cross.py --model <ckpt> --prompts <prompts.json> [--names a,b] [--dump <dir>]

exllamav3 runs fp16 activations with fp32 iHC streams (its own numerics, not vLLM's), so it is a functional
reference: per-layer relative differences of ~1e-2 are expected, not bit equality."""
import argparse
import json
import math
import os
import time

import torch


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--dump", default="")
    ap.add_argument("--dump-names", default="ko_short")
    ap.add_argument("--full-dump", default="", help="dir: all-position logits [T, V] fp32 per prompt")
    ap.add_argument("--sel-dump", default="", help="dir: logits / residuals (blocks 0, 20, 41) at the gate's positions")
    a = ap.parse_args()
    from exllamav3 import Config, Model
    prompts = json.load(open(a.prompts))
    tmax = max(len(v) for v in prompts.values())
    t0 = time.time()
    config = Config.from_directory(a.model)
    model = Model.from_config(config)
    model.load(device="cuda:0", max_chunk_size=tmax + 64, max_output_size=tmax + 64, progressbar=False)
    print(f"[exl3] loaded in {time.time() - t0:.0f}s · free {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB", flush=True)
    for name, ids in prompts.items():
        if a.names and name not in a.names.split(","):
            continue
        t0 = time.time()
        inp = torch.tensor([ids], dtype=torch.long)
        params = {"attn_mode": "flash_attn_nc"}
        x = model.prepare_inputs(inp, params)
        taps, dump = {}, a.dump and name in a.dump_names.split(",")
        for i, (module, instance, idx) in enumerate(model.fwd_modules):
            params["layer_instance"] = instance
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
            if dump and not module.caps.get("logits_output"):
                taps[f"{i:03d}_{type(module).__name__}_{module.key}"] = x.detach().float().cpu()
            if a.sel_dump and type(module).__name__ == "TransformerBlock" and module.layer_idx in (0, 20, 41):
                taps[f"resid{module.layer_idx}"] = x.detach()[0].float()
        lg = x.float()[0]
        T = len(ids)
        if a.full_dump:
            from safetensors.torch import save_file
            os.makedirs(a.full_dump, exist_ok=True)
            save_file({"logits": lg.cpu().contiguous()}, os.path.join(a.full_dump, f"{name}.full.safetensors"))
        if a.sel_dump:
            from safetensors.torch import save_file
            sel = torch.tensor(sorted(set(range(0, T, 16)) | set(range(max(0, T - 32), T))), device=lg.device)
            out = {k: v[sel].cpu() for k, v in taps.items() if k.startswith("resid")}
            out["logits_sel"], out["top_ids"] = lg[sel].cpu(), lg.argmax(-1).int().cpu()
            os.makedirs(a.sel_dump, exist_ok=True)
            save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(a.sel_dump, f"{name}.exl3sel.safetensors"))
            taps = {k: v for k, v in taps.items() if not k.startswith("resid")}
        nxt = torch.tensor(ids[1:], device=lg.device)
        lp = torch.log_softmax(lg[:T - 1], -1)
        nll = -lp.gather(1, nxt[:, None]).mean().item()
        acc = (lg[:T - 1].argmax(-1) == nxt).float().mean().item()
        tv = lg.topk(8, -1)
        print(f"[exl3] {name}: {T} tokens · NLL {nll:.3f} nats/token (ppl {math.exp(nll):.2f}) · top-1 {acc:.3f} · "
              f"{time.time() - t0:.1f}s", flush=True)
        if dump:
            from safetensors.torch import save_file
            os.makedirs(a.dump, exist_ok=True)
            taps["top_ids"], taps["top_vals"] = tv.indices.int().cpu(), tv.values.cpu()
            taps["logits_last"] = lg[-1].cpu()
            save_file({k.replace("/", "_"): v.contiguous() for k, v in taps.items()},
                      os.path.join(a.dump, f"{name}.exl3.safetensors"))
            print(f"[exl3] {name}: dumped {len(taps)} tensors", flush=True)


if __name__ == "__main__":
    main()
