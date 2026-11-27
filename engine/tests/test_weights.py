#!/usr/bin/env python3
"""test_weights.py — core/weights (TP = 2 slices) on the checkpoint, one process, rank 0 then rank 1:
  table   tools/tensor_table.py → --table (gate 1: every non-vit tensor has exactly one rule, the splits divide and sit
          on 128 boundaries, EXL3 parts of a linear agree, layer kinds match the shapes)
  load    per rank: every slice (the Engram rows into their own allocation of --kind), bytes per rank against the
          table, GB/s from disk (page cache dropped for the shard files first), and a byte-exact check of 20 slices
          against direct safetensors reads (numpy, independent of the C++ rules); freed before the next rank
  bench   Engram memory kinds on GB10: random 98-byte row gathers (decode 48 rows, prefill 32768 rows) from a buffer
          of the rank's Engram size, cudaMalloc vs cudaMallocHost vs managed
  tools/agent.sh loader python3 engine/tests/test_weights.py build                       (compile only)
  tools/agent.sh loader --gpu python3 engine/tests/test_weights.py bench
  tools/agent.sh loader --gpu python3 engine/tests/test_weights.py table load [--kind 1]"""
import argparse
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ext  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "tools"))
import tensor_table as TT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("what", nargs="+", choices=["build", "table", "load", "bench"])
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default=os.path.join(os.path.dirname(ROOT), "table.tsv"))
ap.add_argument("--kind", type=int, default=1, help="Engram rows: 1 cudaMallocHost · 2 managed · 3 pageable")
ap.add_argument("--checks", type=int, default=20)
a = ap.parse_args()
GB, GiB = 1e9, 2 ** 30
NP = {"BF16": np.uint16, "F16": np.float16, "I16": np.int16, "F32": np.float32, "I32": np.int32, "I64": np.int64}


def mod():
    return ext.load("weights", ["tests/bind/weights_k.cu"], log="/tmp/build-weights.log")


def meminfo():
    m = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":")
        m[k] = int(v.split()[0]) * 1024
    return m


def read_table():
    rows = {}
    with open(a.table) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            r = dict(zip(hdr, ln.rstrip("\n").split("\t")))
            r["dims"] = [int(x) for x in r["shape"].split("x")] if r["shape"] != "-" else []
            r["offset"], r["nbytes"] = int(r["offset"]), int(r["nbytes"])
            rows[r["name"]] = r
    return rows


def direct(r, row0=None, row1=None):
    """the whole tensor (or dim0 rows [row0, row1)) straight from the file, as numpy"""
    dt = NP[r["dtype"]]
    d = r["dims"] or [1]
    rb = r["nbytes"] // d[0]
    off, n = r["offset"], r["nbytes"]
    if row0 is not None:
        off, n, d = off + row0 * rb, (row1 - row0) * rb, [row1 - row0] + d[1:]
    with open(os.path.join(a.model, r["file"]), "rb") as f:
        f.seek(off)
        b = f.read(n)
    return np.frombuffer(b, dtype=dt).reshape(d)


def expect(r, rank):
    """this rank's slice by the rule, numpy (independent of weights.cc)"""
    tp = r["tp"]
    if tp == "rep":
        return direct(r).tobytes()
    if tp.startswith("own:"):
        return direct(r).tobytes() if int(tp[4:]) == rank else b""
    x = direct(r)
    if tp in ("col", "row") or tp[0] == "d":
        k = {"col": 0, "row": 1}.get(tp, None)
        k = int(tp[1:]) if k is None else k
        return np.ascontiguousarray(np.split(x, 2, axis=k)[rank]).tobytes()
    if tp.startswith("heads:"):
        _, g, fl = tp.split(":")
        g, fl = int(g), [(int(s[:-1]), s[-1]) for s in fl.split(",")]
        per = sum(n for n, _ in fl)
        y = x.reshape(g, per, -1)
        out, o = [], 0
        for n, k in fl:
            gs = range(g) if k == "r" else range(rank * g // 2, (rank + 1) * g // 2)
            out += [y[i, o:o + n] for i in gs]
            o += n
        return np.concatenate(out).tobytes()
    raise SystemExit(f"no numpy rule for {tp}")


def do_table():
    t0 = time.time()
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, a.table], check=True)
    print(f"[table] written in {time.time() - t0:.1f} s")


def do_load():
    M = mod()
    T = read_table()
    print(f"[load] {a.model} · {len(T)} tensors · {M.threads()} threads · Engram rows in "
          f"{['', 'cudaMallocHost', 'managed', 'pageable'][a.kind]}")
    for rank in (0, 1):
        M.open(a.model, a.table, rank)
        names = M.names()
        want = {"rest": 0, "engram": 0}
        per_block = {}
        for n in names:
            tp, block, shape, nb, base = M.rule(n)
            per_block[block] = per_block.get(block, 0) + nb
            want["engram" if block == "engram_rows" else "rest"] += nb
        # the table's expectation from python (tensor_table.check's arithmetic) against the loader's rules
        G = TT.check([dict(r) for r in T.values()])
        diff = [k for k in set(G) | set(per_block) if G.get(k, [0, 0])[rank] != per_block.get(k, 0)]
        if diff:
            raise SystemExit(f"[load] rank{rank} loader bytes ≠ table for {diff}")
        mi0 = meminfo()
        nr, rr, tr, ne, er, te, tpf = M.load(a.kind)
        mi1 = meminfo()
        print(f"[load] rank{rank} rest {nr / GiB:.2f} GiB (read {rr / GiB:.2f}) {tr:.1f} s {rr / tr / GB:.2f} GB/s · "
              f"Engram {ne / GiB:.2f} GiB (read {er / GiB:.2f}) {te:.1f} s {er / te / GB:.2f} GB/s"
              + (f" · prefetch {tpf:.1f} s" if a.kind == 2 else "") +
              f" · total {(nr + ne) / GiB:.2f} GiB in {tr + te + tpf:.1f} s ({(rr + er) / (tr + te) / GB:.2f} GB/s)")
        print(f"[load] rank{rank} page cache {mi0['Cached'] / GiB:.2f} → {mi1['Cached'] / GiB:.2f} GiB (after the "
              f"drop) · MemFree {mi0['MemFree'] / GiB:.2f} → {mi1['MemFree'] / GiB:.2f} GiB")
        if nr != want["rest"] or ne != want["engram"]:
            raise SystemExit(f"[load] rank{rank} loaded bytes ≠ rules: {nr} / {want['rest']}, {ne} / {want['engram']}")
        print(f"[load] rank{rank} bytes per block = tensor_table.check's ({len(G)} blocks) · loaded = rules")
        print(f"[load] rank{rank} per block (GiB): " + " · ".join(
            f"{k} {v / GiB:.3f}" for k, v in sorted(per_block.items(), key=lambda x: -x[1]) if v))
        # byte-exact spot checks: one of each rule kind + random others
        rnd = random.Random(1234 + rank)
        must = ["model.layers.7.mlp.experts.300.gate_proj.trellis", "model.layers.7.mlp.experts.300.down_proj.trellis",
                "model.layers.7.mlp.experts.300.down_proj.suh", "model.layers.7.mlp.experts.300.gate_proj.svh",
                "lm_head.trellis", "lm_head.svh", "model.layers.2.self_attn.q_b_proj.trellis",
                "model.layers.2.self_attn.kv_b_proj.weight", "model.layers.2.self_attn.learnable_sink_param",
                "model.layers.5.self_attn.kv_b_proj.weight", "model.layers.5.self_attn.o_proj.trellis",
                "model.dfly_layers.2.self_attn.kv_b_proj.weight", "model.dfly_layers.hidden_correction.down_proj.trellis",
                "model.layers.11.engram_layer.key_proj.weight", "model.layers.11.engram_layer.key_proj.bias",
                "model.embed_tokens.trellis", "model.layers.0.mlp.down_proj.trellis"]
        pool = [n for n in names if T[n]["block"] != "engram_rows" and n not in must]
        picks = must + rnd.sample(pool, max(0, a.checks - len(must)))
        bad = 0
        for n in picks:
            got = M.get(n).numpy().tobytes()
            ok = got == expect(T[n], rank)
            bad += not ok
            if not ok:
                print(f"[load] rank{rank} MISMATCH {n} ({T[n]['tp']})")
        # Engram rows: first / last / 2000 random rows of each layer's slice, against the file at row_base + i
        erows = 0
        for n in names:
            if T[n]["block"] != "engram_rows":
                continue
            _, _, shape, nb, base = M.rule(n)
            idx = [0, shape[0] - 1] + [rnd.randrange(shape[0]) for _ in range(2000)]
            for i in idx:
                if M.get(n, i, i + 1).numpy().tobytes() != direct(T[n], base + i, base + i + 1).tobytes():
                    bad += 1
                    print(f"[load] rank{rank} MISMATCH {n} row {i} (global {base + i})")
                    break
            erows += len(idx)
        print(f"[load] rank{rank} byte-exact: {len(picks) - bad}/{len(picks)} slices + {erows} Engram rows (4 layers)"
              f" {'OK' if not bad else 'FAILED'}")
        M.close()
        if bad:
            raise SystemExit(1)


def do_bench():
    import torch
    M = mod()
    at = M.attrs()
    print(f"[bench] GB10 attrs: pageableMemoryAccess {at[0]} · usesHostPageTables {at[1]} · concurrentManagedAccess "
          f"{at[2]} · hostPointerForRegisteredMem {at[3]} · integrated {at[4]}")
    g = torch.Generator().manual_seed(7)
    # one rank's Engram rows (4 layers, 30.2 GiB); 2 GiB: whether the gap is the translation reach
    for gib, n, kinds in ((30.2, 48, (0, 1, 2)), (30.2, 32768, (0, 1, 2)), (2.0, 32768, (0, 2))):
        rows_total = int(gib * GiB) // 98
        ids = torch.randint(0, rows_total, (20, n), generator=g, dtype=torch.int64).cuda()
        for kind, nm in ((k, ["cudaMalloc", "cudaMallocHost", "managed"][k]) for k in kinds):
            ms, rd = M.bench_kind(kind, gib, ids)
            print(f"[bench] {nm:15s} {gib:4.1f} GiB {n:6d} rows: gather {ms * 1e3:8.1f} µs ({n * 98 / ms / 1e6:6.1f} GB/s of rows) · "
                  f"stream read {gib * GiB / rd / 1e6:6.1f} GB/s", flush=True)


if "build" in a.what:
    mod()
    print("[build] weights ok")
if "table" in a.what:
    do_table()
if "bench" in a.what:
    do_bench()
if "load" in a.what:
    do_load()
