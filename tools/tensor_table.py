#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for the Hy4-flash EXL3 checkpoint (turboderp/Hy4-flash-exl3 sc_4.00bpw).
Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv>

Reads every *.safetensors header in the directory (the 11 shards + ngram_embedding.safetensors) and writes one row per
tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer, -1 = model-global, dfly = the DFly2 draft (model.dfly_layers.*; part "<layer>.<rest>")
  block   embed lm_head head hc dsa dsa_indexer swa dense router latent shared expert engram engram_rows dfly_attn
          dfly_mlp dfly_head vit
  tp      TP = 2 placement, read by engine/src/core/weights.cc (rules in weights.h):
            rep · own:k · d<k> (dim k halved) · heads:G:<n><r|s>,… · rng:a,b,c (dim0 row ranges) · skip
  lin     EXL3 linear parts (trellis / suh / svh / mul1): the linear's split — out (output features) | in (input
          features) | rep; '-' for plain tensors
EXL3 linear <key>: trellis int16 [in/16, out/16, 16K], suh fp16 [in], svh fp16 [out], mul1 int32 []. K per tensor from
  the trellis width: 16K for integer K 1…8, 16K + 8 for the half-integer K 1.5 / 2.5 / 3.5 (mul1; sc_3.50bpw's routed
  experts are K 3.5, [96, 96, 56]); the splits only cut dims 0 / 1, never a tile. The loader reads K from the shape.
  out split: trellis d1 + svh d0 (suh, mul1 rep); in split: trellis d0 + suh d0 (svh, mul1 rep). Both need the half to
  be a multiple of 128 (the Hadamard blocks of the input / output transform), checked here.

TP = 2 plan (results/runs/2026-11-27-session2/plan.md decision 4, docs/model.md):
- DSA layers (0, 1, 5, …, 41): MLA latent KV and indexer keys split by token position. Each rank computes all 32 heads
  over its own positions, exchanges (o, lse), merges, then keeps 16 heads for W_UV · gate · o_proj. So q_a, kv_a, q_b,
  the W_UK part of kv_b, the sinks (all 32: the merge may run on either side) and the whole indexer are replicated;
  the W_UV part of kv_b, linear_gate (out) and o_proj (in) are split by heads (16 a rank).
- SWA layers: KV replicated (512 ring), heads 32 + 32: q_b, linear_gate out, kv_b dim0 by heads, sinks by heads,
  o_proj in. q_a / kv_a replicated (they feed both halves).
- Dense FFN (layer 0): gate/up out (6912), down in. MoE: router, bias, latent down/up, combine norm replicated; shared
  expert gate/up out (768), down in; every routed expert gate/up out (768 of 1536), down in (768) — each selected
  expert read half by each rank (no EP: unbalanced at decode).
- Engram (layers 1, 11, 21, 31): the table's rows split by hash heads (rank 0 heads 0–7 = 2-gram, rank 1 heads 8–15
  = 3-gram; each head's rows are contiguous, ranges from head_offsets / head_vocab_sizes read here); key_proj /
  value_proj input split (768 input columns = this rank's 8 heads × 96), biases on rank 0 only (added once in the
  all-reduce), norms / scales / lookup / ring metadata replicated.
- DFly2: its attention is a DSA layer's (it reads the target's position-split DSA caches) → the same rules; dense MLP
  9216 gate/up out, down in; hidden_correction (runs 5× per round, before the vocab-split lm_head which needs the
  whole h') gate/up out (1536), down in — one small all-reduce a draft step instead of reading 2 × 17.7 MB more,
  as vLLM (TP-local hidden_correction); mtp_fusion.eh_proj replicated (once a round, one row; vLLM replicates it),
  final_norm, confidence head, norms replicated.
- embed_tokens ring table replicated (every rank embeds every token, no all-reduce); lm_head out (vocab 60416 a rank).
- vit.* skipped (text only).
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
EXL3 = ("trellis", "suh", "svh", "mul1")
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8}


def is_dsa(i):  # docs/model.md: DSA at 0, 1, 5, 9, …, 41 (checked against the shapes in main)
    return i < 2 or i % 4 == 1


def attn_rule(q, dsa):
    """self_attn.<q> (target DSA/SWA or DFly) → linear split, or a plain tensor's tp"""
    lin = q.rsplit(".", 1)[0]
    if lin in ("q_a_proj", "kv_a_proj_with_mqa"):
        return "rep"          # feed every head (both kinds)
    if lin == "q_b_proj":
        return "rep" if dsa else "out"  # DSA: all heads on each rank's positions
    if lin == "linear_gate":
        return "out"          # heads split (DSA: after the merge)
    if lin == "o_proj":
        return "in"
    if q == "kv_b_proj.weight":  # [heads·(192 W_UK + 256 W_UV), 512], head-major
        return "tp:heads:32:192r,256s" if dsa else "tp:d0"
    if q == "learnable_sink_param":
        return "tp:rep" if dsa else "tp:d0"
    if q.startswith("compressed_indexer."):
        return "rep"          # whole IndexPool on each rank (its own groups)
    return "tp:rep"           # q_a / kv_a layernorm, post_proj_norm


def classify(name):
    """→ (layer, block, part, rule): rule 'out' | 'in' | 'rep' for EXL3 linear parts (and plain tensors: 'rep'), or
    'tp:<rule>' for a plain tensor's explicit rule"""
    if name.startswith("vit."):
        return "-1", "vit", name[4:], "tp:skip"
    if name.startswith("model.embed_tokens."):
        return "-1", "embed", name.split(".", 2)[2], "tp:rep"
    if name.startswith("lm_head."):
        return "-1", "lm_head", name[8:], "out"
    if name.startswith(("model.norm.", "model.hc_head.")):
        return "-1", "head", name[6:], "tp:rep"
    if name.startswith("model.dfly_layers."):
        rest = name[len("model.dfly_layers."):]
        m = re.match(r"(\d+)\.(.+)", rest)
        if m:
            q = m.group(2)
            if q.startswith("self_attn."):
                return "dfly", "dfly_attn", rest, attn_rule(q[len("self_attn."):], dsa=True)
            if q.startswith("mlp."):
                return "dfly", "dfly_mlp", rest, "in" if q.startswith("mlp.down_proj.") else "out"
            return "dfly", "dfly_attn", rest, "tp:rep"  # input / post_attention layernorm
        if rest.startswith("hidden_correction.") and rest.split(".")[1] in ("gate_proj", "up_proj", "down_proj"):
            return "dfly", "dfly_head", rest, "in" if ".down_proj." in rest else "out"
        return "dfly", "dfly_head", rest, "rep"  # mtp_fusion (eh_proj, gate, norms), final_norm, confidence_head, norms
    m = re.match(r"model\.layers\.(\d+)\.(.+)", name)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    L, p = int(m.group(1)), m.group(2)
    if p.startswith(("hc_attn_layer.", "hc_mlp_layer.")) or p in ("input_layernorm.weight",
                                                                    "post_attention_layernorm.weight"):
        return str(L), "hc", p, "tp:rep"
    if p.startswith("self_attn."):
        q = p[len("self_attn."):]
        block = "dsa_indexer" if q.startswith("compressed_indexer.") else "dsa" if is_dsa(L) else "swa"
        return str(L), block, q, attn_rule(q, is_dsa(L))
    if p.startswith("engram_layer."):
        q = p[len("engram_layer."):]
        if q == "multi_head_embedding.embedding.trellis":
            return str(L), "engram_rows", q, "tp:rng"  # ranges filled in from head_offsets
        if q in ("key_proj.weight", "value_proj.weight"):
            return str(L), "engram", q, "tp:d1"        # [out, 1536 = 16 heads × 96]: this rank's 8 heads
        if q in ("key_proj.bias", "value_proj.bias"):
            return str(L), "engram", q, "tp:own:0"     # added once (rank 0's partial)
        return str(L), "engram", q, "tp:rep"
    if p.startswith("mlp."):
        q = p[4:]
        if q.startswith("experts."):
            return str(L), "expert", q, "in" if ".down_proj." in q else "out"
        if q.startswith("shared_experts."):
            return str(L), "shared", q, "in" if ".down_proj." in q else "out"
        if q.startswith("gate."):
            return str(L), "router", q, "tp:rep"
        if q.startswith(("routed_expert_down_proj.", "routed_expert_up_proj.", "combine_output_norm.")):
            return str(L), "latent", q, "rep"
        if q.startswith(("gate_proj.", "up_proj.")):
            return str(L), "dense", q, "out"
        if q.startswith("down_proj."):
            return str(L), "dense", q, "in"
        if q.startswith("post_fc2_norm."):
            return str(L), "dense", q, "tp:rep"
    raise SystemExit(f"unclassified tensor {name}")


def exl3_tp(name, lin, shapes):
    """tp of one EXL3 part for a linear split; checks the 128-multiple of the half"""
    key, part = name.rsplit(".", 1)
    if lin == "rep" or part == "mul1":
        return "rep"
    n_in, n_out = shapes[key + ".suh"][0], shapes[key + ".svh"][0]
    n = n_out if lin == "out" else n_in
    if n % 256:
        raise SystemExit(f"{key}: {lin} split of {n} is not two multiples of 128")
    if lin == "out":
        return {"trellis": "d1", "svh": "d0", "suh": "rep"}[part]
    return {"trellis": "d0", "suh": "d0", "svh": "rep"}[part]


def read_tensor(path, off, nbytes, fmt):
    with open(path, "rb") as fh:
        fh.seek(off)
        b = fh.read(nbytes)
    return list(struct.unpack("<" + fmt * (nbytes // struct.calcsize(fmt)), b))


def build(ckpt):
    rows = []
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        f = os.path.basename(path)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=8 + n + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    idx = os.path.join(ckpt, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        have = {r["name"]: r["file"] for r in rows}
        miss = [k for k, f in wm.items() if have.get(k) != f]
        if miss:
            raise SystemExit(f"{len(miss)} index entries not found in the shards, e.g. {miss[0]}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: r["dims"] for r in rows}
    by = {r["name"]: r for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_exl3 = r["name"].rsplit(".", 1)[-1] in EXL3 and block not in ("embed", "engram_rows") and \
            r["name"].rsplit(".", 1)[0] + ".trellis" in shapes and len(shapes[r["name"].rsplit(".", 1)[0] + ".trellis"]) == 3
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
            if is_exl3 and block != "vit":
                raise SystemExit(f"{r['name']}: an EXL3 part with a plain rule")
        elif is_exl3:
            r["tp"], r["lin"] = exl3_tp(r["name"], rule, shapes), rule
        elif rule == "rep":
            r["tp"], r["lin"] = "rep", "-"  # plain tensors under a replicated block (indexer fp16/fp32, norms)
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
        if r["tp"] == "rng":  # Engram table rows: this layer's head ranges
            pre = r["name"].rsplit(".", 1)[0]
            o, s = (by[f"{pre}.{x}"] for x in ("head_offsets", "head_vocab_sizes"))
            off = read_tensor(os.path.join(ckpt, o["file"]), o["offset"], o["nbytes"], "q")
            siz = read_tensor(os.path.join(ckpt, s["file"]), s["offset"], s["nbytes"], "q")
            nrow = r["dims"][0]
            if off[0] != 0 or any(off[k + 1] != off[k] + siz[k] for k in range(15)) or off[15] + siz[15] != nrow:
                raise SystemExit(f"{pre}: heads are not contiguous rows: offsets {off}, sizes {siz}, rows {nrow}")
            r["tp"] = f"rng:0,{off[8]},{nrow}"
    return rows


def check(rows):
    """gate 1: every non-vit tensor has one rule; the splits divide; EXL3 parts of a linear agree; layer kinds match
    the shapes. → per-rank bytes"""
    G = defaultdict(lambda: [0, 0])
    lin = defaultdict(set)
    ks = defaultdict(set)
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-" and r["name"].endswith(".trellis"):
            w = d[2]
            k = w // 16 if w % 16 == 0 and 1 <= w // 16 <= 8 else w // 16 + 0.5 if w % 16 == 8 and 1 <= w // 16 <= 3 else 0
            if not k or r["dtype"] != "I16":
                raise SystemExit(f"{r['name']}: trellis {d} {r['dtype']} is not an EXL3 bitrate")
            ks[r["block"]].add(k)
        if (r["block"] == "vit") != (tp == "skip"):
            raise SystemExit(f"{r['name']}: skip only vit.* ({tp})")
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
        isz = ISZ[r["dtype"]]
        for rk in (0, 1):
            if tp == "skip":
                b = 0
            elif tp == "rep":
                b = r["nbytes"]
            elif tp.startswith("own:"):
                b = r["nbytes"] if int(tp[4:]) == rk else 0
            elif re.fullmatch(r"d\d", tp):
                k = int(tp[1:])
                if k >= len(d) or d[k] % 2:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // 2
            elif tp.startswith("heads:"):
                _, g, fl = tp.split(":")
                g, fl = int(g), [(int(x[:-1]), x[-1]) for x in fl.split(",")]
                if g * sum(n for n, _ in fl) != d[0]:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = sum(n * (g if k == "r" else g // 2) for n, k in fl) * (r["nbytes"] // d[0])
            elif tp.startswith("rng:"):
                a = [int(x) for x in tp[4:].split(",")]
                b = (a[rk + 1] - a[rk]) * (r["nbytes"] // d[0])
            else:
                raise SystemExit(f"{r['name']}: rule {tp}")
            G[r["block"]][rk] += b
        if r["nbytes"] != isz * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: EXL3 parts disagree {s}")
    if len(ks.get("expert", ())) > 1:
        raise SystemExit(f"routed experts at several bitrates {sorted(ks['expert'])}: kernels/moe takes one a layer")
    check.ks = ks
    for i in range(42):  # layer kinds: the indexer exists exactly on DSA layers; SWA has 64 heads
        has_idx = any(r["layer"] == str(i) and r["block"] == "dsa_indexer" for r in rows)
        sinks = next(r["dims"][0] for r in rows if r["name"] == f"model.layers.{i}.self_attn.learnable_sink_param")
        if has_idx != is_dsa(i) or sinks != (32 if is_dsa(i) else 64):
            raise SystemExit(f"layer {i}: DSA rule disagrees with the shapes")
    return G


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    rows = build(ckpt)
    G = check(rows)
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")
    tot = [sum(v[k] for v in G.values()) for k in (0, 1)]
    n_skip = sum(r["tp"] == "skip" for r in rows)
    print("[table] EXL3 K: " + " · ".join(f"{b} {'/'.join(str(k) for k in sorted(v))}" for b, v in sorted(check.ks.items())))
    print(f"[table] {len(rows)} tensors ({n_skip} vit skipped) → {out} · per rank {tot[0] / 2**30:.2f} / "
          f"{tot[1] / 2**30:.2f} GiB: " + " · ".join(f"{k} {v[0] / 2**30:.2f}" + (f"/{v[1] / 2**30:.2f}" if v[0] != v[1] else "")
                                                   for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if v[0] or v[1]))


if __name__ == "__main__":
    main()
