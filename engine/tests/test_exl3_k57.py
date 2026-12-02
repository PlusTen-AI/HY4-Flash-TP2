#!/usr/bin/env python3
"""test_exl3_k57.py — kernels/exl3 at K 5 and K 7 (the sc_3.50bpw branch: attention / shared / latent / indexer q K 7,
dense layer 0 K 5), every dense path against tools/ref/exl3_ref.py and against each other. The shapes are the rank-0
slices of the decode / prefill linears (from --model's tensors); the K 5 / 7 trellis is random int16 of that shape
(real suh / svh), or the real tensor when --model35 has it.
1. W' (reconstruct, decoders lane_frag / state / dq4) == exl3_ref.wprime bitwise, K 4…8 (random tiles + every shape)
2. y vs exl3_ref.linear: max|Δ|/max|y| (fp32 sum order only), fused (M 6) and tiled (M 256)
3. one chain, bitwise, every shape: the cluster kernel (no ws, patches off) == the current defaults (P1300 P1301 P1302 P1303,
   ws), each of them off and P1307 (with / without P1302, P1300) at M 1…17, 33, 64 (bf16 / acc modes at 1, 6, 16); P1304
   on / off at M 65, 1000, 4096, 8192 (three modes); rows of M 1 / 6 / 4096 == the same rows of M 8192
4. --bench: µs per call, K 7 (+ P1307) vs K 8 (q_b, o_swa, gate_swa, kv_a, sh_gate), K 5 (+ P1307) vs K 6 (dense), lm_head
   K 6 ± P1307: M 1 / 6 a CUDA graph of back-to-back calls over weight copies (> L2), M 4096 one call, interleaved
   --dec: every decode / verify shape of a step at the 3.5 K, base vs P1307, × calls → step sums (--dm row counts)
   --probe / --align: the decode stream loop cut down (tests/k57_probe.cu) / the trellis base shifted (diagnostics)
  tools/agent.sh k57 python3 engine/tests/test_exl3_k57.py --model /models/Hy4-flash-EXL3-4bpw \
      [--model35 /models/Hy4-flash-EXL3-3.5bpw]
  tools/agent.sh k57 --gpu python3 engine/tests/test_exl3_k57.py --model /models/Hy4-flash-EXL3-4bpw --dec"""
import argparse
import json
import os
import statistics
import sys
import zlib

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import ext  # noqa: E402
import exl3_ref as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="the sc_4.00bpw checkpoint (shapes, suh / svh)")
ap.add_argument("--model35", default="", help="the sc_3.50bpw checkpoint: its real K 5 / 7 tensors where present")
ap.add_argument("--build-only", action="store_true")
ap.add_argument("--bench", action="store_true", help="step 4 only")
ap.add_argument("--only", default="", help="these tags only (comma list)")
ap.add_argument("--dec", action="store_true", help="the step's decode / verify shapes at the 3.5 branch's K: µs base vs "
                "P1307 at M 1 / 6 and the step sums")
ap.add_argument("--dm", default="1,6", help="with --dec: row counts")
ap.add_argument("--dec4", action="store_true", help="P1307 on the sc_4.00bpw K 8 / 6 decode shapes (real tensors): "
                "bitwise vs the base at M 1…8, µs M 1 / 6, step sums; P1305 / P1306 groups with and without P1307")
ap.add_argument("--probe", action="store_true", help="diagnostic: the stream loop cut down (tests/k57_probe.cu)")
ap.add_argument("--align", action="store_true", help="diagnostic: M 1 / 6 µs with the trellis base offset by 0 / 128 / "
                "256 / 1024 B (K 7 vs K 8, gate_swa and o_swa)")
a = ap.parse_args()
try:
    m = ext.load("exl3", ["src/kernels/exl3/exl3.cu", "src/kernels/misc/misc.cu", "src/model/patches.cc"],
                 log="/tmp/build-exl3.log")
except Exception:
    print(open("/tmp/build-exl3.log").read()[-6000:])
    raise
if a.build_only:
    print("[k57] built")
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
DEF = {"exl3_pdl": True, "exl3_nocl": True, "exl3_deep": True, "exl3_fin": True, "exl3_pf": True,  # patches.def
       "exl3_w2": False, "exl3_pair": False, "exl3_epi": False}


def setp(**kw):
    for n, v in DEF.items():
        m.set_patch(n, kw.get(n, v))


def index(d):
    """weight map of a checkpoint dir; without the index (a download in progress): the shards already complete"""
    if not d:
        return {}
    f = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(f):
        return json.load(open(f))["weight_map"]
    import glob
    import struct
    wm = {}
    for sh in sorted(glob.glob(os.path.join(d, "model-*.safetensors"))):
        with open(sh, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hd = json.loads(fh.read(n))
        end = max(v["data_offsets"][1] for k, v in hd.items() if k != "__metadata__")
        if os.path.getsize(sh) >= 8 + n + end:
            wm.update({k: os.path.basename(sh) for k in hd if k != "__metadata__"})
    return wm


IDX, IDX35 = index(a.model), index(a.model35) if a.model35 and os.path.isdir(a.model35) else {}


def get(d, idx, key, out=None, inp=None):
    with safe_open(os.path.join(d, idx[key + ".trellis"]), "pt", device="cuda") as f:
        tr, su, sv = (f.get_tensor(key + s) for s in (".trellis", ".suh", ".svh"))
    if out is not None:
        tr, sv = tr[:, :out // 16].contiguous(), sv[:out].contiguous()
    if inp is not None:
        tr, su = tr[:inp // 16].contiguous(), su[:inp].contiguous()
    return tr, su, sv


def rand_tr(kt, nt, K, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(-32768, 32768, (kt, nt, 16 * K), dtype=torch.int32, device="cuda", generator=g).to(torch.int16)


def same(x, y):
    v = torch.int16 if x.element_size() == 2 else torch.int32
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.view(v), y.view(v))


SH = (  # tag, key, slice, K in sc_3.50bpw (rank-0 slices of model.cc's linears)
    ("q_a", "model.layers.2.self_attn.q_a_proj", {}, 7),
    ("kv_a", "model.layers.2.self_attn.kv_a_proj_with_mqa", {}, 7),
    ("q_b", "model.layers.2.self_attn.q_b_proj", {"out": 8192}, 7),
    ("gate_swa", "model.layers.2.self_attn.linear_gate", {"out": 8192}, 7),
    ("gate_dsa", "model.layers.1.self_attn.linear_gate", {"out": 4096}, 7),
    ("o_swa", "model.layers.2.self_attn.o_proj", {"inp": 8192}, 7),
    ("o_dsa", "model.layers.1.self_attn.o_proj", {"inp": 4096}, 7),
    ("idx_q", "model.layers.1.self_attn.compressed_indexer.query_projection", {}, 7),
    ("sh_gate", "model.layers.2.mlp.shared_experts.gate_proj", {"out": 768}, 7),
    ("sh_down", "model.layers.2.mlp.shared_experts.down_proj", {"inp": 768}, 7),
    ("lat_down", "model.layers.2.mlp.routed_expert_down_proj", {}, 7),
    ("lat_up", "model.layers.2.mlp.routed_expert_up_proj", {}, 7),
    ("dense_gate", "model.layers.0.mlp.gate_proj", {"out": 6912}, 5),
    ("dense_up", "model.layers.0.mlp.up_proj", {"out": 6912}, 5),
    ("dense_down", "model.layers.0.mlp.down_proj", {"inp": 6912}, 5),
    # the DFly2 drafter (attention as DSA; K in sc_3.50bpw unknown until its shard lands: mtp_bits 3)
    ("d_q_b", "model.dfly_layers.0.self_attn.q_b_proj", {"out": 4096}, 7),
    ("d_gate", "model.dfly_layers.0.mlp.gate_proj", {"out": 4608}, 5),
    ("d_down", "model.dfly_layers.0.mlp.down_proj", {"inp": 4608}, 5),
    ("d_eh", "model.dfly_layers.mtp_fusion.eh_proj", {}, 5),
    ("d_hc_gate", "model.dfly_layers.hidden_correction.gate_proj", {"out": 1536}, 5),
    ("d_hc_down", "model.dfly_layers.hidden_correction.down_proj", {"inp": 1536}, 5),
)
SH_BENCH = SH + (("lm_head", "lm_head", {"out": 60416}, 6),)


def mats(tag, key, sl, K, real=True):
    """(trellis, suh, svh, src): the 3.5 branch's tensor if present at this K, else random K of the 4.0 tensor's shape"""
    if real and IDX35 and key + ".trellis" in IDX35:
        tr, su, sv = get(a.model35, IDX35, key, **sl)
        if tr.shape[2] == 16 * K or (tag.startswith("d_") and tr.shape[2] % 16 == 0):  # the drafter: its own K
            return tr, su, sv, "real"
        print(f"  ({tag}: the 3.5 tensor is K {tr.shape[2] / 16}, testing a random K {K})")
    tr, su, sv = get(a.model, IDX, key, **sl)
    return rand_tr(tr.shape[0], tr.shape[1], K, zlib.crc32(tag.encode()) & 0xFFFF), su, sv, "rand"


ok = True
torch.manual_seed(0)
lut = R.mul1_lut("cuda")
setp()


def gates():
    global ok
    print("[k57] 1-2. W' reconstruct vs exl3_ref.wprime (bitwise; decoders lane_frag / state / dq4)")
    res = []
    for K in (4, 5, 6, 7, 8):  # random tiles, 128 × 2048
        tr = rand_tr(8, 128, K, 100 + K)
        su = torch.ones(128, dtype=torch.float16, device="cuda")
        sv = torch.ones(2048, dtype=torch.float16, device="cuda")
        ref = R.wprime(tr, lut)
        bad = [int((m.reconstruct(tr, su, sv, h).view(torch.int16) != ref.view(torch.int16)).sum()) for h in (0, 1, 2)]
        ok &= not any(bad)
        res.append(f"K{K} {'/'.join(map(str, bad))}")
    print("  random 128x2048: mismatches " + " · ".join(res))
    for tag, key, sl, K in SH:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv, src = mats(tag, key, sl, K)
        ref = R.wprime(tr, lut)
        bad = [int((m.reconstruct(tr, su, sv, h).view(torch.int16) != ref.view(torch.int16)).sum()) for h in (0, 1, 2)]
        ok &= not any(bad)
        t = {"wp": ref, "suh": su, "svh": sv}
        rel = []
        for M, ws in ((6, False), (256, True)):
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            yr = R.linear(x, t)
            y = m.linear(tr, su, sv, x, 0, ws)
            rel.append(float((y - yr).abs().max() / yr.abs().max()))
        ok &= max(rel) < 1e-5
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{tr.shape[2] // 16} ({src}) "
              f"S={m.split(su.numel(), sv.numel())}: W' mismatches {'/'.join(map(str, bad))} · "
              f"y max rel fused {rel[0]:.1e} tiled {rel[1]:.1e}")
        del ref, t

    print("[k57] 3. one chain, bitwise (base = cluster kernel, patches off, no ws)")
    for tag, key, sl, K in SH:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv, src = mats(tag, key, sl, K)
        x8 = torch.randn(8192, su.numel(), device="cuda").bfloat16()
        bad = []
        for M in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33, 64, 65, 1000, 4096, 8192):
            x = x8[:M].contiguous()
            modes = ((0, None),) + (((1, None), (2, torch.randn(M, sv.numel(), device="cuda")))
                                    if M in (1, 6, 16, 65, 1000, 4096, 8192) else ())
            setp(**{n: False for n in DEF})
            base = [m.linear(tr, su, sv, x, md, False, None if y0 is None else y0.clone()) for md, y0 in modes]
            if M <= 64:
                vars_ = [{}, {"exl3_pdl": False}, {"exl3_deep": False}, {"exl3_fin": False}, {"exl3_nocl": False},
                         {"exl3_w2": True}, {"exl3_w2": True, "exl3_deep": False}, {"exl3_w2": True, "exl3_pdl": False}]
            else:
                vars_ = [{}, {"exl3_pf": False}]
            for v in vars_:
                setp(**v)
                for (md, y0), b in zip(modes, base):
                    if not same(m.linear(tr, su, sv, x, md, True, None if y0 is None else y0.clone()), b):
                        bad.append(f"M{M} mode{md} {','.join(k for k in v) or 'defaults'}")
            if M == 8192:
                full = base[0]
        setp()
        for M in (1, 6, 4096):  # rows of a small call == the same rows of the 8192-row call (defaults, ws)
            if not same(m.linear(tr, su, sv, x8[:M].contiguous(), 0, True), full[:M]):
                bad.append(f"rows M{M} vs 8192")
        ok &= not bad
        print(f"  {tag:10s} K{tr.shape[2] // 16} ({src}): "
              + ("identical (18 M × variants, rows of 1 / 6 / 4096 = 8192)" if not bad
                 else "DIFFERENT " + "; ".join(bad[:6])))
        del x8, full


def bench():
    setp()
    BENCH = (("q_b", 7, 8), ("o_swa", 7, 8), ("gate_swa", 7, 8), ("kv_a", 7, 8), ("sh_gate", 7, 8),
             ("dense_gate", 5, 6), ("dense_up", 5, 6), ("dense_down", 5, 6), ("lm_head", 6, 6))
    print("[k57] 4. µs per call: M 1 / 6 graph of back-to-back calls (> L2, median of 9), M 4096 one call (min of 8); "
          "K variants interleaved, best of 3 rounds; floor = bytes / 237 GB/s")
    sh = {t: (k, s) for t, k, s, _ in SH_BENCH}
    for tag, Kn, Ko in BENCH:
        if a.only and tag not in a.only.split(","):
            continue
        key, sl = sh[tag]
        cases = []  # (label, K, patches, tr, su, sv, copies, calls, bytes)
        for K in sorted({Kn, Ko}, reverse=Kn > Ko):
            tr, su, sv, src = mats(tag, key, sl, K, real=False)
            nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
            nc = max(2, -(-(96 << 20) // nbytes))
            cp = [rand_tr(tr.shape[0], tr.shape[1], K, 1000 + i) for i in range(nc)]
            vs = [({}, "")] + ([({"exl3_w2": True}, " P1307")] if K in (5, 7) and K == Kn else [])
            if tag in ("kv_a", "sh_gate") and K == Kn:
                vs.append(({"exl3_w2": True, "exl3_deep": False}, " P1307 P1302 off"))
            for v, nm in vs:
                cases.append((f"K{K}{nm}", v, tr, su, sv, cp, max(16, 2 * nc), nbytes))
        best = [[1e9, 1e9, 1e9] for _ in cases]
        xs = {M: torch.randn(M, cases[0][3].numel(), device="cuda").bfloat16() for M in (1, 6, 4096)}
        for _ in range(3):
            for ci, (lb, v, tr, su, sv, cp, calls, nb) in enumerate(cases):
                setp(**v)
                for j, M in enumerate((1, 6)):
                    t = statistics.median(m.bench_graph(cp, su, sv, xs[M], 0, calls, 9, 0)) * 1e3
                    best[ci][j] = min(best[ci][j], t)
                best[ci][2] = min(best[ci][2], min(m.bench(tr, su, sv, xs[4096], 0, True, 8, 0)) * 1e3)
        setp()
        su, sv = cases[0][3], cases[0][4]
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} S={m.split(su.numel(), sv.numel())} M 1 / 6 / 4096 µs: "
              + " · ".join(f"{c[0]} {b[0]:.1f} / {b[1]:.1f} / {b[2]:.0f} (floor {c[7] / 237e3:.1f})"
                           for c, b in zip(cases, best)))
        del cases, xs


def align():
    """K 8's 2 KB k-row pieces of a column block (8 tiles) are DRAM-page and line aligned, K 7's 1792 B are not: the
    same K at a shifted base shows what the alignment costs"""
    setp()
    sh = {t: (k, s) for t, k, s, _ in SH}
    print("[k57] align: µs per call M 1 / 6 (graph, best of 3 rounds) by trellis base offset (bytes)")
    for tag in ("gate_swa", "o_swa"):
        key, sl = sh[tag]
        _, su, sv, _ = mats(tag, key, sl, 8, real=False)
        kt, nt = su.numel() // 16, sv.numel() // 16
        xs = {M: torch.randn(M, su.numel(), device="cuda").bfloat16() for M in (1, 6)}
        cases = []
        for K in (7, 8):
            nb = kt * nt * 32 * K
            for off in (0, 128, 256, 1024):
                cp = []
                for i in range(6):
                    g = torch.Generator(device="cuda").manual_seed(2000 + i)
                    buf = torch.randint(-32768, 32768, ((nb + off) // 2,), dtype=torch.int32, device="cuda",
                                        generator=g).to(torch.int16)
                    cp.append(buf[off // 2:].view(kt, nt, 16 * K))
                cases.append((f"K{K}+{off}", cp))
        best = [[1e9, 1e9] for _ in cases]
        for _ in range(3):
            for ci, (lb, cp) in enumerate(cases):
                for j, M in enumerate((1, 6)):
                    t = statistics.median(m.bench_graph(cp, su, sv, xs[M], 0, 16, 9, 0)) * 1e3
                    best[ci][j] = min(best[ci][j], t)
        print(f"  {tag:10s}: " + " · ".join(f"{c[0]} {b[0]:.1f} / {b[1]:.1f}" for c, b in zip(cases, best)))


def probe():
    """µs per call of the decode kernel's stream loop alone (no prologue / finish): full, loads + word handout, loads"""
    pm = ext.load("k57probe", ["tests/k57_probe.cu"], log="/tmp/build-k57probe.log")
    sh = {t: (k, s) for t, k, s, _ in SH}
    print("[k57] probe: µs per call (back-to-back launches over copies > L2, best of 3 rounds); floor = bytes / 237 GB/s")
    for tag in ("gate_swa", "o_swa", "q_b"):
        key, sl = sh[tag]
        _, su, sv, _ = mats(tag, key, sl, 8, real=False)
        S = m.split(su.numel(), sv.numel())
        kt, nt = su.numel() // 16, sv.numel() // 16
        cps = {K: [rand_tr(kt, nt, K, 3000 + i) for i in range(6)] for K in (7, 8)}
        cases = [(K, md, pf) for K in (7, 8) for md, pf in ((0, 8), (2, 8), (2, 4), (3, 4), (3, 8))]
        best = [1e9] * len(cases)
        for _ in range(3):
            for ci, (K, md, pf) in enumerate(cases):
                best[ci] = min(best[ci], pm.run(cps[K], K, md, pf, S, 24, 9) * 1e3)
        names = {0: "full", 1: "ld+words", 2: "ld", 3: "ld2"}
        print(f"  {tag:10s} S={S}: " + " · ".join(
            f"K{K} {names[md]} PF{pf} {b:.1f}" for (K, md, pf), b in zip(cases, best))
            + " · floor K7 / K8 " + " / ".join(f"{kt * nt * 32 * K / 237e3:.1f}" for K in (7, 8)))
        del cps


def dec():
    """µs per call (graph of back-to-back calls over copies > L2, best of 3 interleaved rounds) of every decode / verify
    linear of a step at the sc_3.50bpw K (rank 0, lm_head aside: K 6 in both branches), base vs P1307, × calls a step"""
    setp()
    N = {"q_a": 42, "kv_a": 42, "q_b": 42, "gate_swa": 30, "gate_dsa": 12, "o_swa": 30, "o_dsa": 12, "idx_q": 12,
         "sh_gate": 82, "sh_down": 41, "lat_down": 41, "lat_up": 41, "dense_gate": 1, "dense_up": 1, "dense_down": 1}
    DM = [int(v) for v in a.dm.split(",")]
    print(f"[k57] dec: µs per call M {' / '.join(map(str, DM))}, base → P1307 (graph, best of 3 rounds); sh_gate counts "
          "gate + up")
    tot = {M: [0.0, 0.0, 0.0] for M in DM}
    for tag, key, sl, K in SH:
        if tag not in N or (a.only and tag not in a.only.split(",")):
            continue
        tr, su, sv, _ = mats(tag, key, sl, K, real=False)
        nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
        nc = max(2, -(-(96 << 20) // nbytes))
        cp = [rand_tr(tr.shape[0], tr.shape[1], K, 4000 + i) for i in range(nc)]
        xs = {M: torch.randn(M, su.numel(), device="cuda").bfloat16() for M in DM}
        best = [[1e9] * len(DM), [1e9] * len(DM)]
        for _ in range(3):
            for vi, on in enumerate((False, True)):
                setp(exl3_w2=on)
                for j, M in enumerate(DM):
                    t = statistics.median(m.bench_graph(cp, su, sv, xs[M], 0, max(16, 2 * nc), 9, 0)) * 1e3
                    best[vi][j] = min(best[vi][j], t)
        setp()
        for j, M in enumerate(DM):
            tot[M][0] += N[tag] * best[0][j]
            tot[M][1] += N[tag] * best[1][j]
            tot[M][2] += N[tag] * nbytes / 237e3
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{K} S={m.split(su.numel(), sv.numel())} x{N[tag]:2d}: "
              + " · ".join(f"M {M} {best[0][j]:.1f} → {best[1][j]:.1f}" for j, M in enumerate(DM))
              + f" (floor {nbytes / 237e3:.1f})")
        del cp
    for M in DM:
        print(f"  step sum M={M} (ms): base {tot[M][0] / 1e3:.2f} → P1307 {tot[M][1] / 1e3:.2f} (floor {tot[M][2] / 1e3:.2f})")


DEC4 = (  # tag, key, slice, calls a step (rank 0, model.cc's decode / verify linears; test_exl3.py DEC)
    ("q_a", "model.layers.2.self_attn.q_a_proj", {}, 42),
    ("kv_a", "model.layers.2.self_attn.kv_a_proj_with_mqa", {}, 42),
    ("q_b", "model.layers.2.self_attn.q_b_proj", {"out": 8192}, 42),
    ("gate_swa", "model.layers.2.self_attn.linear_gate", {"out": 8192}, 30),
    ("gate_dsa", "model.layers.1.self_attn.linear_gate", {"out": 4096}, 12),
    ("o_swa", "model.layers.2.self_attn.o_proj", {"inp": 8192}, 30),
    ("o_dsa", "model.layers.1.self_attn.o_proj", {"inp": 4096}, 12),
    ("idx_q", "model.layers.1.self_attn.compressed_indexer.query_projection", {}, 12),
    ("sh_gate", "model.layers.2.mlp.shared_experts.gate_proj", {"out": 768}, 41),
    ("sh_up", "model.layers.2.mlp.shared_experts.up_proj", {"out": 768}, 41),
    ("sh_down", "model.layers.2.mlp.shared_experts.down_proj", {"inp": 768}, 41),
    ("lat_down", "model.layers.2.mlp.routed_expert_down_proj", {}, 41),
    ("lat_up", "model.layers.2.mlp.routed_expert_up_proj", {}, 41),
    ("dense_gate", "model.layers.0.mlp.gate_proj", {"out": 6912}, 1),
    ("dense_up", "model.layers.0.mlp.up_proj", {"out": 6912}, 1),
    ("dense_down", "model.layers.0.mlp.down_proj", {"inp": 6912}, 1),
    ("lm_head", "lm_head", {"out": 60416}, 1),
)
GRP4 = (  # tag, kind (bind/exl3.cpp group), a, slice, b, slice, calls a step, patches (test_exl3.py GRP)
    ("qa+kva", 0, "model.layers.2.self_attn.q_a_proj", {}, "model.layers.2.self_attn.kv_a_proj_with_mqa", {}, 42,
     ("exl3_pair",)),
    ("sh_gate+up", 1, "model.layers.2.mlp.shared_experts.gate_proj", {"out": 768},
     "model.layers.2.mlp.shared_experts.up_proj", {"out": 768}, 41, ("exl3_pair", "exl3_epi")),
    ("sh_down", 2, "model.layers.2.mlp.shared_experts.down_proj", {"inp": 768}, None, None, 41, ("exl3_epi",)),
    ("lat_up", 3, "model.layers.2.mlp.routed_expert_up_proj", {}, None, None, 41, ("exl3_epi",)),
)


def dec4():
    """P1307 at K 8 / 6 on the 4.0 checkpoint: every decode shape (real tensors), base (defaults) vs + P1307 — bitwise
    vs the cluster kernel (patches off, no ws) at M 1…8 (three modes at 1, 6); µs graph M 1 / 6 best of 3 interleaved;
    then P1305 / P1306's group calls with P1307 off / on (bitwise, µs)"""
    global ok
    setp()
    DM = (1, 6)
    print("[k57] dec4: sc_4.00bpw decode shapes, µs per call M 1 / 6 defaults → + P1307 (graph, best of 3 rounds)")
    tot = {M: [0.0, 0.0, 0.0] for M in DM}
    for tag, key, sl, n in DEC4:
        if a.only and tag not in a.only.split(","):
            continue
        tr, su, sv = get(a.model, IDX, key, **sl)
        K = tr.shape[2] // 16
        bad = 0
        for M in range(1, 9):
            x = torch.randn(M, su.numel(), device="cuda").bfloat16()
            modes = ((0, None),) + (((1, None), (2, torch.randn(M, sv.numel(), device="cuda"))) if M in (1, 6) else ())
            setp(**{p: False for p in DEF})
            base = [m.linear(tr, su, sv, x, md, False, None if y0 is None else y0.clone()) for md, y0 in modes]
            for v in ({"exl3_w2": True}, {"exl3_w2": True, "exl3_deep": False}):
                setp(**v)
                bad += sum(not same(m.linear(tr, su, sv, x, md, True, None if y0 is None else y0.clone()), b)
                           for (md, y0), b in zip(modes, base))
        setp()
        ok &= bad == 0
        nbytes = tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
        nc = max(2, -(-(96 << 20) // nbytes))
        cp = [tr.clone() for _ in range(nc)]
        xs = {M: torch.randn(M, su.numel(), device="cuda").bfloat16() for M in DM}
        best = [[1e9] * len(DM), [1e9] * len(DM)]
        for _ in range(3):
            for vi, on in enumerate((False, True)):
                setp(exl3_w2=on)
                for j, M in enumerate(DM):
                    t = statistics.median(m.bench_graph(cp, su, sv, xs[M], 0, max(16, 2 * nc), 9, 0)) * 1e3
                    best[vi][j] = min(best[vi][j], t)
        setp()
        for j, M in enumerate(DM):
            tot[M][0] += n * best[0][j]
            tot[M][1] += n * best[1][j]
            tot[M][2] += n * nbytes / 237e3
        print(f"  {tag:10s} {su.numel():5d}->{sv.numel():5d} K{K} S={m.split(su.numel(), sv.numel())} x{n:2d}: "
              + " · ".join(f"M {M} {best[0][j]:.1f} → {best[1][j]:.1f}" for j, M in enumerate(DM))
              + f" (floor {nbytes / 237e3:.1f}) · bitwise {'=' if not bad else f'{bad} DIFF'}")
        del cp
    for M in DM:
        print(f"  step sum M={M} (ms): defaults {tot[M][0] / 1e3:.2f} → + P1307 {tot[M][1] / 1e3:.2f} "
              f"(floor {tot[M][2] / 1e3:.2f})")
    print("[k57] dec4 groups (P1305 / P1306 on): µs M 1 / 6 off · P1305/1 · P1305/1 + P1307 (graph, best of 3 rounds)")
    gt = {M: [0.0, 0.0, 0.0] for M in DM}
    for tag, kind, ka, sa, kb, sb, n, ps in GRP4:
        tr0, su0, sv0 = get(a.model, IDX, ka, **sa)
        tr1, su1, sv1 = get(a.model, IDX, kb, **sb) if kb else (tr0, su0, sv0)
        bad = 0
        for M in range(1, 9):
            x = torch.randn(M, su0.numel(), device="cuda").bfloat16()
            y0 = torch.randn(M, sv0.numel(), device="cuda")
            outs = []
            for v in ({}, {p: True for p in ps}, {**{p: True for p in ps}, "exl3_w2": True}):
                setp(**v)
                outs.append(m.group(kind, tr0, su0, sv0, tr1, su1, sv1, x, y0.clone() if kind == 3 else None))
            bad += sum(not same(u, w) for o in outs[1:] for u, w in zip(o, outs[0]))
        setp()
        ok &= bad == 0
        nbytes = sum(t.numel() * 2 for t in (tr0, su0, sv0)) + (sum(t.numel() * 2 for t in (tr1, su1, sv1)) if kb else 0)
        nc = max(2, -(-(96 << 20) // nbytes))
        cp0 = [tr0.clone() for _ in range(nc)]
        cp1 = [tr1.clone() for _ in range(nc)] if kb else cp0
        xs = {M: torch.randn(M, su0.numel(), device="cuda").bfloat16() for M in DM}
        best = [[1e9] * len(DM) for _ in range(3)]
        for _ in range(3):
            for vi, v in enumerate(({}, {p: True for p in ps}, {**{p: True for p in ps}, "exl3_w2": True})):
                setp(**v)
                for j, M in enumerate(DM):
                    t = statistics.median(m.group_graph(kind, cp0, su0, sv0, cp1, su1, sv1, xs[M], max(16, 2 * nc), 9,
                                                        0)) * 1e3
                    best[vi][j] = min(best[vi][j], t)
        setp()
        for j, M in enumerate(DM):
            for vi in range(3):
                gt[M][vi] += n * best[vi][j]
        print(f"  {tag:10s} x{n}: " + " · ".join(f"M {M} {best[0][j]:.1f} · {best[1][j]:.1f} · {best[2][j]:.1f}"
                                                for j, M in enumerate(DM)) + f" · bitwise {'=' if not bad else 'DIFF'}")
        del cp0, cp1
    for M in DM:
        print(f"  group sum M={M} (ms): off {gt[M][0] / 1e3:.2f} · P1305/1 {gt[M][1] / 1e3:.2f} · + P1307 "
              f"{gt[M][2] / 1e3:.2f}")


if a.dec4:
    dec4()
elif a.dec:
    dec()
elif a.probe:
    probe()
elif a.align:
    align()
elif a.bench:
    bench()
else:
    gates()
print(f"[k57] {'all passed' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
