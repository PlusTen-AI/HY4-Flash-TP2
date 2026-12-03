#!/usr/bin/env python3
"""test_engram.py — kernels/engram (engram.h) on the checkpoint (Engram layer 1 for table / projection / update):
1. embedding rows bitwise vs tools/ref/exl3_ref.embed_rows (fp16), R = 4 copies of bf16(e16)
2. hash buckets (all 4 layers) bitwise vs a numpy port of vLLM's _ngram_hash_kernel (chunks with lookback, pad tokens,
   placeholder ids, sequence starts)
3. table load of each rank (rank 0 pinned host memory, rank 1 device memory) and lookup: rows bitwise vs
   exl3_ref.ring_rows, X bitwise vs a torch port of the head norm (kernel order)
4. projection: P_r vs fp64 X·Wᵀ + b (bf16 ulps; the MMA sum order is the only difference)
5. gated update on P = bf16(P_0 + P_1): bitwise vs a torch port of vLLM's _gated_update_kernel (kernel order)
6. batch invariance (T = 4096 vs rows at T = 1 and in a T = 6 batch), 7. ms per call at T = 1 and 4096
  tools/agent.sh misc --gpu python3 engine/tests/test_engram.py"""
import argparse
import json
import math
import os
import statistics
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import exl3_ref  # noqa: E402
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
a = ap.parse_args()
E = ext.load("engram", ["src/kernels/engram/engram.cu", "src/kernels/engram/proj.cu", "src/kernels/engram/load.cu",
                       "src/model/patches.cc", "src/core/weights.cc"],
             log="/tmp/build-engram.log")
M = ext.load("ihc", ["src/kernels/ihc/ihc.cu", "src/kernels/ihc/norm.cu", "src/model/patches.cc"],
             log="/tmp/build-ihc.log")  # CPU fmaf
E.set_patch("engram_proj128", False)  # sections 1–7: the base
dev = "cuda"
V, H, PAD = 120832, 3072, 120002
EPS32 = float(torch.finfo(torch.float32).eps)
NG = os.path.join(a.model, "ngram_embedding.safetensors")
idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(name, f=None):
    with safe_open(os.path.join(a.model, f or idx[name]), "pt") as fh:
        return fh.get_tensor(name)


def bits(t):
    return t.contiguous().view(torch.int16)


def fma(x, y, z):
    x, y, z = torch.broadcast_tensors(x.float(), y.float(), z.float())
    return M.fma(x, y, z).to(dev)


def fold(x):
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def seq(x):
    s = x[..., 0]
    for i in range(1, x.shape[-1]):
        s = s + x[..., i]
    return s


def div(x, n):
    return x / torch.full_like(x, n)


def bf(x):
    return x.bfloat16().float()


def sigm(x):
    return torch.ones_like(x) / (torch.exp(-x) + 1.0)


def ulps(x, ref):
    r = ref.float()
    ulp = 2.0 ** (torch.floor(torch.log2(r.abs().clamp_min(1e-30))) - 7)
    return float(((x.float() - r).abs() / ulp).max())


def med(ms):
    m = statistics.median(ms)
    return f"{m * 1e3:.1f} µs" if m < 0.1 else f"{m:.3f} ms"


ok = True
torch.manual_seed(0)
rng = np.random.default_rng(0)

# ---- 1. embedding ----
print("[engram] 1. embedding (ring K 6 + FWHT256) vs exl3_ref.embed_rows")
tr = get("model.embed_tokens.trellis").to(dev)
sg = get("model.embed_tokens.signs").to(dev)
ids = torch.tensor(np.concatenate([[0, 1, 120000, 120002, 120025, 120831], rng.integers(0, V, 4090)]), dtype=torch.int32,
                   device=dev)
R, e16 = E.embed(tr, sg, ids)
ref = exl3_ref.embed_rows(tr, sg, ids)
same = torch.equal(bits(e16), bits(ref)) and torch.equal(bits(R), bits(ref.bfloat16()[:, None].expand(-1, 4, -1)))
R1, e1 = E.embed(tr, sg, ids[100:101].contiguous())
same_bi = torch.equal(bits(e1), bits(e16[100:101]))
ok &= same and same_bi
exact = float((ref.float() == ref.bfloat16().float()).float().mean())
print(f"  T=4096: e16 {'bitwise' if same else 'DIFFERENT'} (R = bf16(e16) × 4) · T=1 row {'same' if same_bi else 'DIFFERENT'}"
      f" · fp16 values exact in bf16: {exact * 100:.1f} % (the rest rounds, RNE)")

# ---- 2. hash ----
print("[engram] 2. hash (4 layers) vs numpy port of vLLM _ngram_hash_kernel")
LAYERS = (1, 11, 21, 31)
pre = lambda L: f"model.layers.{L}.engram_layer.multi_head_embedding.embedding."  # noqa: E731
lk = [get(f"model.layers.{L}.engram_layer.lookup_table") for L in LAYERS]
assert all(torch.equal(lk[0], x) for x in lk[1:]) and lk[0].numel() == V
mult = torch.stack([get(pre(L) + "layer_multipliers", NG) for L in LAYERS])
prime = torch.stack([get(pre(L) + "head_vocab_sizes", NG) for L in LAYERS])
off = torch.stack([get(pre(L) + "head_offsets", NG) for L in LAYERS])
hh = E.hash_make(lk[0].int(), mult, prime, off)
tmap = lk[0].numpy().astype(np.int64)


def np_hash(ids, starts, seq_lens, look):
    """vLLM engram_ops._ngram_hash_kernel, literally (lookback depth 2, nearest first; skip ids = pad)."""
    T, R_ = len(ids), len(starts) - 1
    out = np.full((4, T, 16), -1, np.int64)
    padc = int(tmap[PAD])
    for t in range(T):
        r = max(i for i in range(R_) if starts[i] <= t)
        st, en = starts[r], starts[r + 1]
        cs = seq_lens[r] - (en - st)
        pos = cs + t - st
        own = int(ids[t])
        skip = own < 0 or own >= V or own == PAD
        for li in range(4):
            blocked, rolling = False, 0
            for sh in range(3):
                hist = pos - sh
                inb = hist >= cs
                if inb:
                    src = int(ids[t - sh])
                    known, dead = True, src < 0 or src >= V
                else:
                    col = cs - 1 - hist
                    wid = int(look[r][col]) if 0 <= col < 2 and hist >= 0 else -1
                    src, known, dead = wid, wid >= 0, wid >= V
                mapped = int(tmap[min(max(src, 0), V - 1)])
                source = mapped if (inb or known) else padc
                blocked |= hist < 0 or ((inb or known) and dead)
                rolling ^= (padc if blocked else source) * int(mult[li][sh])
                if sh > 0:
                    for hd in range(8):
                        k = (sh - 1) * 8 + hd
                        p = int(prime[li][k])
                        out[li, t, k] = -1 if skip else (rolling % p) + int(off[li][k])
    return out


def batch(lens_chunks, seed):
    """requests as (sequence length so far incl. chunk, chunk length); returns ids, starts, seq_lens, look"""
    g = np.random.default_rng(seed)
    ids, starts, sl, look = [], [0], [], []
    for total, n in lens_chunks:
        s = g.integers(0, V, total)
        s[g.random(total) < 0.05] = PAD
        s[g.random(total) < 0.02] = g.integers(120818, V)  # placeholder ids (lookup padded with lookup[pad])
        cs = total - n
        ids += list(s[cs:])
        starts.append(starts[-1] + n)
        sl.append(total)
        look.append([int(s[cs - 1]) if cs >= 1 else -1, int(s[cs - 2]) if cs >= 2 else -1])
    return np.array(ids, np.int32), np.array(starts, np.int32), np.array(sl), np.array(look, np.int32)


def dev_i32(x):
    return torch.tensor(np.asarray(x), dtype=torch.int32, device=dev)


same = True
for cfg in ([(300, 300), (40, 1), (1, 1), (2, 1), (500, 37), (1000, 6)], [(5000, 4096)]):
    ids_, st_, sl_, lo_ = batch(cfg, len(cfg))
    got = E.hash(hh, dev_i32(ids_), dev_i32(st_), dev_i32(lo_)).cpu().numpy()
    same &= np.array_equal(got, np_hash(ids_, st_, sl_, lo_))
ok &= same
print(f"  chunks / decode rows / sequence starts / pads / placeholders: {'bitwise' if same else 'DIFFERENT'}")

# hashes of a 4096-token prefill chunk (layer 1) for the table tests
ids_, st_, sl_, lo_ = batch([(4500, 4096)], 7)
HS = E.hash(hh, dev_i32(ids_), dev_i32(st_), dev_i32(lo_))[0].contiguous()  # [T, 16] layer 1
T = HS.shape[0]

# ---- 3. tables + lookup ----
with open(NG, "rb") as fh:
    hl = struct.unpack("<Q", fh.read(8))[0]
    hdr = json.loads(fh.read(hl))
tre = hdr[pre(1) + "trellis"]
nrows = tre["shape"][0]
mm = np.memmap(NG, dtype=np.int16, mode="r", offset=8 + hl + tre["data_offsets"][0], shape=(nrows, 49))
hbias = get(pre(1) + "head_bias", NG).to(dev)
hnorm = get("model.layers.1.engram_layer.head_norm.weight").to(dev)
X, tim = [None, None], {}
print("[engram] 3. table load + lookup (layer 1) vs exl3_ref.ring_rows / torch port of the head norm")
for rank, mode in ((0, 0), (1, 1)):
    th = E.table_load(NG, 1, rank, mode)
    r0, r1, secs, direct = E.table_info(th)
    gb = (r1 - r0) * 98 / 1e9
    Xk, rows = E.lookup(th, hnorm, HS, rank)
    hs = HS[:, rank * 8:rank * 8 + 8].long().cpu()
    found = (hs >= 0).numpy()
    pk = torch.from_numpy(np.ascontiguousarray(mm[np.where(found, hs.numpy(), 0).reshape(-1)])).to(dev)
    heads = torch.arange(rank * 8, rank * 8 + 8, device=dev).repeat(T)
    rr = exl3_ref.ring_rows(pk, 8, aux=hbias, heads=heads).view(T, 8, 96)
    rr = torch.where(torch.from_numpy(found).to(dev)[..., None], rr, torch.zeros_like(rr))
    same_rows = torch.equal(bits(rows), bits(rr))
    x = rows.float()
    sq = fold(fma(x.view(T, 8, 3, 32)[:, :, 2], x.view(T, 8, 3, 32)[:, :, 2],
                  fma(x.view(T, 8, 3, 32)[:, :, 1], x.view(T, 8, 3, 32)[:, :, 1],
                      fma(x.view(T, 8, 3, 32)[:, :, 0], x.view(T, 8, 3, 32)[:, :, 0], torch.zeros(T, 8, 32, device=dev)))))
    rs = torch.rsqrt(div(sq, 96.0) + EPS32)
    Xp = ((x * rs[..., None]) * hnorm[rank * 8:rank * 8 + 8].float()).bfloat16().view(T, 768)
    same_x = torch.equal(bits(Xk), bits(Xp))
    Xs, _ = E.lookup(th, hnorm, HS[[5, 3000]].contiguous(), rank)
    same_bi = torch.equal(bits(Xs), bits(Xk[[5, 3000]]))
    ok &= same_rows and same_x and same_bi
    X[rank] = Xk
    tim[rank] = [med(E.bench(2, th, [hnorm, HS[:t].contiguous(), torch.tensor([rank], dtype=torch.int32)], 20))
                 for t in (1, T)]
    print(f"  rank {rank} ({'pinned host' if mode == 0 else 'device'}): rows [{int(r0)}, {int(r1)}) {gb:.2f} GB read in "
          f"{secs:.1f} s ({gb / secs:.2f} GB/s, {'O_DIRECT' if direct else 'buffered + DONTNEED'}) · rows "
          f"{'bitwise' if same_rows else 'DIFFERENT'} · X {'bitwise' if same_x else 'DIFFERENT'} · "
          f"T=2 rows {'same' if same_bi else 'DIFFERENT'} · {found.mean() * 100:.1f} % live")
    E.table_free(th)
del mm
fd = os.open(NG, os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # drop the few pages the memmap reads cached
os.close(fd)

# ---- 4. projection ----
print("[engram] 4. projection (fp16 weights, hi + lo bf16 MMAs) vs fp64")
L1 = "model.layers.1.engram_layer."
kw, vw = get(L1 + "key_proj.weight"), get(L1 + "value_proj.weight")
kb, vb = get(L1 + "key_proj.bias"), get(L1 + "value_proj.bias")
ph = [E.proj_make(kw.view(torch.int16), vw.view(torch.int16), kb.view(torch.int16), vb.view(torch.int16), r)
      for r in (0, 1)]
Wf = torch.cat([kw, vw]).to(dev)
bias = torch.cat([kb, vb]).to(dev)
P = [E.proj(ph[r], X[r]) for r in (0, 1)]
for r in (0, 1):
    n = 512
    ref64 = X[r][:n].double() @ Wf[:, 768 * r:768 * r + 768].double().t() + (bias.double() if r == 0 else 0)
    eq = float((P[r][:n] == ref64.bfloat16()).float().mean())
    Ps = E.proj(ph[r], X[r][[0, 77, 4095, 1, 2, 3]].contiguous())
    P1 = E.proj(ph[r], X[r][4095:].contiguous())
    same_bi = torch.equal(bits(Ps), bits(P[r][[0, 77, 4095, 1, 2, 3]])) and torch.equal(bits(P1), bits(P[r][4095:]))
    ok &= same_bi
    rb = ref64.bfloat16().double()  # correctly rounded result; the kernel's misses are next to it when ulps ≤ 1
    ulp = 2.0 ** (torch.floor(torch.log2(rb.abs().clamp_min(1e-30))) - 7)
    big = rb.abs() >= 1e-3 * ref64.pow(2).mean(1, keepdim=True).sqrt()  # away from cancellation
    rel = float(((P[r][:n].double() - rb).abs() / ulp)[big].max())
    print(f"  rank {r}: vs fp64 {eq * 100:.3f} % equal to bf16(fp64), max {rel:.0f} bf16 ulp from it where |y| ≥ 1e-3 row rms · "
          f"T=1 / T=6 rows {'bitwise' if same_bi else 'DIFFERENT'}")

# ---- 4b. P2800 engram_proj128 vs the base ----
same = True
for t in (65, 100, 1000, T):
    for r in (0, 1):
        o = []
        for on in (False, True):
            E.set_patch("engram_proj128", on)
            o.append(bits(E.proj(ph[r], X[r][:t].contiguous())))
        same &= torch.equal(o[0], o[1])
E.set_patch("engram_proj128", False)
ok &= same
tl = []
for t in (1, 6, T):
    v = []
    for on in (False, True):
        E.set_patch("engram_proj128", on)
        v.append(med(E.bench(3, ph[0], [X[0][:t].contiguous()], 20)))
    tl.append(f"T={t} {v[0]} → {v[1]}")
E.set_patch("engram_proj128", False)
print(f"[engram] 4b. engram_proj128: T = 65, 100, 1000, {T} both ranks {'bitwise identical to the base' if same else 'DIFFERENT'}"
      f" · rank 0 per call " + " · ".join(tl))

# ---- 5. update ----
print("[engram] 5. gated update on P = bf16(P0 + P1) vs torch port (kernel order)")
Pa = (P[0].float() + P[1].float()).bfloat16()
nk = get(L1 + "norm_key.weight").to(dev)
nq = get(L1 + "norm_query.weight").to(dev)
bs = get(L1 + "branch_scales").to(dev)
gm = get(L1 + "unified_pre_gamma").to(dev)
gh = E.gate_make(nk.view(torch.int16), nq.view(torch.int16), bs.view(torch.int16), gm.view(torch.int16))
g = torch.Generator(device=dev).manual_seed(5)
R0 = (torch.randn(T, 4, H, device=dev, generator=g) * torch.exp(torch.randn(T, 4, 1, device=dev, generator=g))).bfloat16()


def sumsq8(x):  # [..., 3072] → chain (fmaf) over 8, fold 32, 12 warps
    x = x.reshape(*x.shape[:-1], 12, 32, 8)
    acc = torch.zeros(x.shape[:-1], device=dev)
    for v in range(8):
        acc = fma(x[..., v], x[..., v], acc)
    return seq(fold(acc))


def port_update(R, P, hs):
    n = R.shape[0]
    k = P[:, :4 * H].view(n, 4, H).float()
    v = P[:, 4 * H:].float()
    q = R.float()
    rk = torch.rsqrt(div(sumsq8(k), 3072.0) + EPS32)
    rq = torch.rsqrt(div(sumsq8(q), 3072.0) + EPS32)
    rv = torch.rsqrt(div(sumsq8(v), 3072.0) + EPS32)
    kn = bf((k * rk[..., None]) * nk.float())
    qn = bf((q * rq[..., None]) * nq.float())
    p = bf(kn * qn).view(n, 4, 12, 32, 8)
    acc = torch.zeros(n, 4, 12, 32, device=dev)
    for e in range(8):
        acc = acc + p[..., e]
    d = bf(seq(fold(acc)))
    d = bf(d * torch.tensor(1 / math.sqrt(3072), dtype=torch.float32, device=dev))
    mag = bf(torch.sqrt(d.abs().clamp_min(1e-6)))
    gt = bf(sigm(torch.sign(d) * mag))
    sig = (gm.float() * v) * rv[:, None]
    upd = bf((gt[..., None] + bs.float()) * sig[:, None])
    live = (hs >= 0).any(1)
    return torch.where(live[:, None, None], (q + upd).bfloat16(), R)


n = 256
Rk = R0[:n].clone()
E.update(gh, Rk, Pa[:n].contiguous(), HS[:n].contiguous())
Rp = port_update(R0[:n], Pa[:n], HS[:n])
same = torch.equal(bits(Rk), bits(Rp))
ok &= same
print(f"  T={n}: {'bitwise' if same else 'DIFFERENT'} ({int((HS[:n] < 0).all(1).sum())} pad rows unchanged) · "
      f"{(bits(Rk) != bits(R0[:n])).float().mean() * 100:.1f} % of elements changed")
if not same:
    dd = (bits(Rk) != bits(Rp))
    print(f"    {int(dd.sum())} elements differ, rows {dd.any(2).any(1).nonzero().flatten()[:10].tolist()}")

# ---- 6. batch invariance of the update ----
Rb = R0.clone()
E.update(gh, Rb, Pa, HS)
same = True
for rows in ([0], [4095], [9, 1000, 2000, 3000, 4000, 4094]):
    rsel = torch.tensor(rows, device=dev)
    Rs = R0[rsel].clone()
    E.update(gh, Rs, Pa[rsel].contiguous(), HS[rsel].contiguous())
    same &= torch.equal(bits(Rs), bits(Rb[rsel]))
ok &= same
print(f"[engram] 6. update batch invariance (T = 4096 vs T = 1 / 6): {'bitwise identical' if same else 'DIFFERENT'}")

# ---- 7. timing ----
print("[engram] 7. ms per call (median of 20 rounds of 10 calls)")
st1 = dev_i32([0, 1])
look1 = dev_i32([[5, 6]])
for t in (1, T):
    ii = ids[:t].contiguous()
    r = [f"embed {med(E.bench(0, 0, [tr, sg, ii], 20))}",
         f"hash ×4 layers {med(E.bench(1, hh, [ii, dev_i32([0, t]), look1], 20))}",
         f"proj (rank 0) {med(E.bench(3, ph[0], [X[0][:t].contiguous()], 20))}",
         f"update {med(E.bench(4, gh, [R0[:t].clone(), Pa[:t].contiguous(), HS[:t].contiguous()], 20))}"]
    print(f"  T={t}: " + " · ".join(r))
print(f"  lookup (gather + decode + norm, one layer one rank): T=1 pinned {tim[0][0]} · device {tim[1][0]}; "
      f"T={T} pinned {tim[0][1]} · device {tim[1][1]} (floor {T * 8 * 98 / 1e6:.2f} MB of rows)")
print("[engram] " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
