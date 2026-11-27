#!/usr/bin/env python3
"""dfly_ref.py — reference DFly2 draft round of Hy4 flash (plain PyTorch), from vLLM main @ c58be70
(vllm/models/hy_v4/nvidia/dfly.py, common/dfly_speculator.py, common/dfly_inputs.py; docs/model.md "DFly2 draft").
Numerics as tools/ref/hy4_ref.py (its blocks are reused): EXL3 linears, bf16 activations, fp32 attention with sink,
vLLM TP=2 partial roundings (o_proj, MLP down, hidden-correction down), fp32 target lm_head logits, greedy drafts.

One round from a verified row `row` of a hy4_ref dump: anchor = row + 1, block rows [bonus, mask × 5] at positions
anchor .. anchor + 5; draft layer l reads target layer (25, 29, 33, 37, 41)[l]'s MLA rows (the dump's dfly_kv) at that
layer's IndexPool selection of `row` (positions < anchor) plus the block's own rows (causal); then 5 sequential
hidden-correction + lm_head + argmax steps.

  python3 tools/ref/dfly_ref.py --model <ckpt> --dumps <hy4_ref out dir> [--names a,b] [--rows N]

Rounds per prompt: the last prompt row (bonus = the dump's greedy[0], drafts compared with greedy[1:6]) and N rows
inside the prompt (bonus = the prompt's next token, drafts compared with the prompt's tokens). Writes
<dumps>/<name>.dfly.safetensors: rows [R], bonus [R], drafts [R, 5], logits [R, 5, V] fp32, block [R, 5, 6, H] bf16
(block rows after each draft layer), final [R, 6, H] bf16 (after final_norm), corrected [R, 5, H] bf16."""
import argparse
import os
import sys
import time

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy4_ref as R  # noqa: E402
from hy4_ref import BF, DEV, F32, bf, lin, rms, silu_bf, ar  # noqa: E402

P = "model.dfly_layers."


class Draft:
    def __init__(self, ck):
        self.ck = ck
        self.layers = [R.W(ck, f"{P}{i}.") for i in range(5)]
        self.top = R.W(ck, P)
        self.head = R.lm_head(ck)
        g = self.top("mtp_fusion.gate", F32)
        assert torch.equal(bf(g).float(), g), "mtp_fusion.gate is not bf16-exact"
        self.gate = bf(g)                                    # vLLM holds it as a bf16 parameter
        self.theta = ck.cfg.theta["deepseek_sparse_attention"]

    def round(self, kv5, sel5, row, bonus, h_tgt):
        """kv5 [5, ≥anchor, 576] bf16 target cache rows, sel5 [5, 2048] index lists of `row`, h_tgt [H] bf16."""
        top, anchor = self.top, row + 1
        pos = torch.arange(anchor, anchor + 6, device=DEV)
        E = self.ck.embed([bonus] + [R.MASK_TOKEN] * 5)
        fused = bf(lin(torch.cat([rms(E[:1], top("mtp_fusion.enorm.weight")),
                                  rms(h_tgt[None], top("mtp_fusion.hnorm.weight"))], -1), top.lin("mtp_fusion.eh_proj")))
        E[0] = bf(E[0].float() + bf(self.gate.float() * fused[0].float()).float())
        cs = R.rope_cs(self.theta, pos)
        x, res, block = E, None, []
        jb = torch.arange(6, device=DEV)
        for l, w in enumerate(self.layers):
            if res is not None:
                x = bf(x.float() + res.float())
            res = x
            a = rms(x, w("input_layernorm.weight"))
            Q, rowkv, _, kvb = R.mla_project(a, w, 32, cs)
            hist = sel5[l][(sel5[l] >= 0) & (sel5[l] < anchor)].long()
            K = torch.cat([kv5[l][hist], rowkv], 0)
            mask = torch.cat([torch.ones(6, hist.numel(), dtype=torch.bool, device=DEV),
                              jb[None, :] <= jb[:, None]], 1)
            o = R.mla_attend(Q, K, mask, w("self_attn.learnable_sink_param", F32))
            x = bf(R.mla_finish(o, a, w, kvb, 32).float() + res.float())
            res = x
            m = rms(x, w("post_attention_layernorm.weight"))
            act = silu_bf(bf(lin(m, w.lin("mlp.gate_proj"))), bf(lin(m, w.lin("mlp.up_proj"))))
            t, hf = w.lin("mlp.down_proj"), act.shape[1] // 2
            x = ar([bf(lin(act[:, r * hf:(r + 1) * hf], t, r * hf, (r + 1) * hf)) for r in range(2)])
            block.append(bf(x.float() + res.float()))
        Hf = rms(bf(x.float() + res.float()), top("final_norm.weight"))
        prev, drafts, logits, corr = bonus, [], [], []
        t = top.lin("hidden_correction.down_proj")
        for s in range(5):
            h = Hf[s + 1:s + 2]
            z = torch.cat([rms(h, top("hidden_correction.hidden_norm.weight")),
                           rms(self.ck.embed([prev]), top("hidden_correction.embed_norm.weight"))], -1)
            act = silu_bf(bf(lin(z, top.lin("hidden_correction.gate_proj"))),
                          bf(lin(z, top.lin("hidden_correction.up_proj"))))
            hf = act.shape[1] // 2
            delta = ar([bf(lin(act[:, r * hf:(r + 1) * hf], t, r * hf, (r + 1) * hf)) for r in range(2)])
            hp = bf(h.float() + delta.float())
            lg = lin(hp, self.head)[0]
            prev = int(lg.argmax())
            drafts.append(prev)
            logits.append(lg)
            corr.append(hp[0])
        return dict(drafts=torch.tensor(drafts), logits=torch.stack(logits), block=torch.stack(block),
                    final=Hf, corrected=torch.stack(corr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--names", default="ko_short,en_tools,doc_long")
    ap.add_argument("--rows", type=int, default=8, help="extra rounds at rows inside the prompt")
    ap.add_argument("--row-min", type=int, default=64, help="first row eligible for the extra rounds")
    a = ap.parse_args()
    ck = R.Ckpt(a.model)
    dsa = ck.cfg.dsa
    li = [dsa.index(L) for L in R.DFLY_LAYERS]
    with torch.no_grad():
        dr = Draft(ck)
        for name in a.names.split(","):
            D = load_file(os.path.join(a.dumps, f"{name}.safetensors"))
            ids, sel = D["ids"].tolist(), D["pos_sel"].tolist()
            T = len(ids)
            cand = [p for p in sel if a.row_min <= p <= T - 8]
            n = min(a.rows, len(cand))
            rows = [T - 1] + [cand[i * len(cand) // n] for i in range(n)] if cand else [T - 1]
            kv5 = D["dfly_kv"].to(DEV)
            out = {k: [] for k in ("rows", "bonus", "drafts", "logits", "block", "final", "corrected")}
            acc = []
            t0 = time.time()
            for row in rows:
                k = sel.index(row)
                if row == T - 1:
                    g = D["greedy"].tolist() if "greedy" in D else [int(D["top_ids"][row, 0])]
                    bonus, ref = g[0], g[1:6]
                else:
                    bonus, ref = ids[row + 1], ids[row + 2:row + 7]
                r = dr.round(kv5, D["dsa_sel"][li, k].to(DEV), row, bonus, D["hidden"][k].to(DEV))
                d = r["drafts"].tolist()
                n = 0
                while n < min(len(ref), 5) and d[n] == ref[n]:
                    n += 1
                acc.append(n)
                print(f"  {name} row {row:5d} bonus {bonus:6d} drafts {d} ref {ref} · accepted {n}", flush=True)
                out["rows"].append(row)
                out["bonus"].append(bonus)
                for kk in ("drafts", "logits", "block", "final", "corrected"):
                    out[kk].append(r[kk].cpu())
            res = {"rows": torch.tensor(out["rows"], dtype=torch.int32),
                   "bonus": torch.tensor(out["bonus"], dtype=torch.int32)}
            for kk in ("drafts", "logits", "block", "final", "corrected"):
                res[kk] = torch.stack(out[kk])
            res["drafts"] = res["drafts"].int()
            save_file({k: v.contiguous() for k, v in res.items()}, os.path.join(a.dumps, f"{name}.dfly.safetensors"))
            print(f"[dfly] {name}: {len(rows)} rounds · mean accepted {sum(acc) / len(acc):.2f} / 5 · "
                  f"{(time.time() - t0) / len(rows):.2f} s/round", flush=True)


if __name__ == "__main__":
    main()
