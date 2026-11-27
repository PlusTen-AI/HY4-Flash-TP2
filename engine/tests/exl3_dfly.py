#!/usr/bin/env python3
"""exl3_dfly.py — exllamav3's own DFly2 decoding (dev @2d79ab5, built in the project cache; MTP component, 5 drafts,
argmax drafts, greedy verify = sample-and-match) on dfly_prompts' prompts: --n tokens each (or to an end token),
tokens a round and draft-0 acceptance from the generator's draft_stats (record_draft_stats).
One GPU, the whole model (GPU lock):
  tools/agent.sh <name> --gpu env PYTHONPATH=/work/cache/exl3src:/work/cache/exl3stub \
    TORCH_EXTENSIONS_DIR=/work/cache/exl3build TORCH_CUDA_ARCH_LIST=12.1 python3 engine/tests/exl3_dfly.py"""
import argparse
import argparse as _ap
import inspect
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dfly_prompts  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
    ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    from exllamav3 import model_init, Generator, Job, ArgmaxSampler
    p = _ap.ArgumentParser()
    model_init.add_args(p, **{n: True for n in inspect.signature(model_init.add_args).parameters if "draft" in n})
    model, config, cache, tok, dm, dc, dcache = model_init.init(
        p.parse_args(["-m", a.model, "-cs", "8192", "-mtp", "-ndt", "5"]), quiet=True, progress=False)
    gc = json.load(open(os.path.join(a.model, "generation_config.json")))
    eos = gc["eos_token_id"] if isinstance(gc["eos_token_id"], list) else [gc["eos_token_id"]]
    gen = Generator(model=model, cache=cache, tokenizer=tok, max_batch_size=1, draft_model=dm, draft_cache=dcache,
                    num_draft_tokens=5, record_draft_stats=True)
    for nm, ids in dfly_prompts.load(a.model, a.prompts).items():
        job = Job(input_ids=torch.tensor([ids]), max_new_tokens=a.n, sampler=ArgmaxSampler(), stop_conditions=eos)
        gen.enqueue(job)
        per, toks, last = [], [], None
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                t = r.get("token_ids")
                if t is not None and t.numel():
                    per.append(t.numel())
                    toks += t.flatten().tolist()
                if r.get("eos"):
                    last = r
        st = job.draft_stats  # (position, window, accepted) per verify round
        R = max(1, len(st))
        print(f"[exl3] {nm:10s}: {len(toks)} tokens in {len(st)} verify rounds · {sum(x[2] + 1 for x in st) / R:.2f} "
              f"tokens / round · draft 0 accepted {sum(x[2] >= 1 for x in st) / R:.3f} · windows "
              f"{sorted(set(x[1] for x in st))} · accepted {last.get('accepted_draft_tokens')} rejected "
              f"{last.get('rejected_draft_tokens')} · first 24 {toks[:24]}", flush=True)
    gen.close()


if __name__ == "__main__":
    main()
