#!/usr/bin/env python3
"""test_ihc.py — kernels/ihc (ihc.h) on the checkpoint's mixers (layer 0 attention / layer 20 MLP, model.hc_head):
1. bitwise vs a torch port of vLLM's fused boundary math in the kernel's fixed fp32 order (ihc.h): pre (with the post
   step fused, and alone), post, head (with the post), RMSNorm(a + b); plus max error of each against fp64 math
2. batch invariance: rows of a T = 4096 call == the same rows alone (T = 1) and in a T = 6 batch, bitwise
3. ms per call (CUDA events, median) at T = 1 and 4096
  tools/agent.sh misc --gpu python3 engine/tests/test_ihc.py"""
import argparse
import json
import os
import statistics
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
a = ap.parse_args()
M = ext.load("ihc", ["src/kernels/ihc/ihc.cu", "src/kernels/ihc/norm.cu", "src/model/patches.cc"],
             log="/tmp/build-ihc.log")
PATCHES = ["ihc_onepass"]
for p_ in PATCHES:
    M.set_patch(p_, False)  # sections 1–3: the base
dev = "cuda"
idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(a.model, idx[name]), "pt") as f:
        return f.get_tensor(name)


# ---- torch port (the kernel's order; rsqrt / exp / division on CUDA, FMA through the CPU's correctly rounded fmaf) ----
def fma(x, y, z):
    x, y, z = torch.broadcast_tensors(x.float(), y.float(), z.float())
    return M.fma(x, y, z).to(dev)


def fold(x):  # warp xor fold over the last dim (32)
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def seq(x):  # x[..., 0] + x[..., 1] + … in order
    s = x[..., 0]
    for i in range(1, x.shape[-1]):
        s = s + x[..., i]
    return s


def chain_sq(x):  # [..., n, 8] → fmaf chain from 0 over the last dim
    acc = torch.zeros(x.shape[:-1], device=dev)
    for v in range(x.shape[-1]):
        acc = fma(x[..., v], x[..., v], acc)
    return acc


def row_sumsq(a):  # [T, 3072]: 384 threads × 8, fold, 12 warps in order
    return seq(fold(chain_sq(a.view(a.shape[0], 12, 32, 8))))


def div(x, n):
    return x / torch.full_like(x, n)


def bf(x):
    return x.bfloat16().float()


def sigm(x):
    return torch.ones_like(x) / (torch.exp(-x) + 1.0)


def port_stats(R, fn):  # R [T, 4, 3072] bf16 → [T, nm + 1] (mixer sums, ΣF²)
    T, nm = R.shape[0], fn.shape[0]
    F = R.float().reshape(T, 48, 32, 8)
    W = fn.to(dev).view(nm, 48, 32, 8)
    acc = torch.zeros(T, nm + 1, 48, 32, device=dev)
    for v in range(8):
        f = F[..., v]
        acc[:, :nm] = fma(f[:, None], W[None, ..., v], acc[:, :nm])
        acc[:, nm] = fma(f, f, acc[:, nm])
    return seq(fold(acc))  # fold → [T, nm + 1, 48], then the slices in order


def port_post(R, y, post):
    return bf(fma(post[:, :, None], y.float()[:, None, :], R.float())).bfloat16()


def port_pre(R, fn, sb, normw, round_head=False):
    nm = fn.shape[0]
    st = port_stats(R, fn)
    rstd = torch.rsqrt(div(st[:, nm], 12288.0) + 1e-5)
    pre = sigm(fma(st[:, :4] * rstd[:, None], sb[nm], sb[:4])) + 1e-6
    post = None
    if nm == 8:
        post = 2.0 * sigm(fma(st[:, 4:8] * rstd[:, None], sb[nm + 1], sb[4:8])) + 1e-6
    r = R.float()
    acc = torch.zeros(R.shape[0], 3072, device=dev)
    for j in range(4):
        acc = (acc + pre[:, j, None] * r[:, j]) if round_head else fma(pre[:, j, None], r[:, j], acc)
    if round_head:
        acc = bf(acc)
    rn = torch.rsqrt(div(row_sumsq(acc), 3072.0) + 1e-5)
    out = ((acc * rn[:, None]) * normw.float()).bfloat16()
    return post, out


def port_norm(x, y, w, eps=1e-5):
    v = bf(x.float() + y.float())
    rn = torch.rsqrt(div(row_sumsq(v), 3072.0) + eps)
    return ((v * rn[:, None]) * w.float()).bfloat16(), v.bfloat16()


# ---- fp64 math (vLLM fused formula, no fixed order), for the error report ----
def f64_pre(R, fn, sb, normw, round_head=False):
    nm = fn.shape[0]
    F = R.double().reshape(R.shape[0], -1)
    rstd = torch.rsqrt((F * F).mean(1) + 1e-5)
    mix = (F @ fn.double().to(dev).t()) * rstd[:, None]
    sbd = sb.double()
    pre = torch.sigmoid(mix[:, :4] * sbd[nm] + sbd[:4]) + 1e-6
    a = (pre[:, :, None] * R.double()).sum(1)
    if round_head:
        a = a.bfloat16().double()
    return a * torch.rsqrt((a * a).mean(1, keepdim=True) + 1e-5) * normw.double()


def bits(t):
    return t.contiguous().view(torch.int16)


def ulps(x, ref):  # max |x − ref| in units of bf16 ulp of ref
    r = ref.float()
    ulp = torch.where(r == 0, torch.full_like(r, 2.0 ** -133), 2.0 ** (torch.floor(torch.log2(r.abs().clamp_min(1e-30))) - 7))
    return float(((x.float() - r).abs() / ulp).max())


ok = True
torch.manual_seed(0)
H = 3072
mix_a = [get(f"model.layers.0.hc_attn_layer.hc_pre.{n}") for n in ("hc_fn", "hc_base", "hc_scale")]
mix_m = [get(f"model.layers.20.hc_mlp_layer.hc_pre.{n}") for n in ("hc_fn", "hc_base", "hc_scale")]
mix_h = [get(f"model.hc_head.hc_head_{n}") for n in ("fn", "base", "scale")]
nw_a = get("model.layers.0.input_layernorm.weight")
nw_m = get("model.layers.20.post_attention_layernorm.weight")
nw_h = get("model.norm.weight")
ha = M.make(8, mix_a[0], mix_a[1], mix_a[2], nw_a)
hm = M.make(8, mix_m[0], mix_m[1], mix_m[2], nw_m)
hh = M.make(4, mix_h[0], mix_h[1], mix_h[2], nw_h)


def sbv(mx):
    nm = mx[0].shape[0]
    s = torch.zeros(nm + 2)
    s[:nm] = mx[1]
    s[nm:nm + mx[2].numel()] = mx[2]
    return s.to(dev)


def inputs(T, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    scale = torch.exp(torch.randn(T, 4, 1, device=dev, generator=g)) * 0.5   # per-token, per-stream magnitude
    R = (torch.randn(T, 4, H, device=dev, generator=g) * scale).bfloat16()
    y = (torch.randn(T, H, device=dev, generator=g) * 0.3).bfloat16()
    post = (torch.rand(T, 4, device=dev, generator=g) * 2).float()
    return R, y, post


# 0. the CPU fma is the fma (spot check against the GPU's fmaf via a product the kernels compute: covered by 1.)
print("[ihc] 1. bitwise vs the torch port (kernel order), T = 64")
T = 64
R, y, post = inputs(T, 1)
for tag, h, mx, nwt in (("L0 attn pre", ha, mix_a, nw_a), ("L20 mlp pre", hm, mix_m, nw_m)):
    sb = sbv(mx)
    # pre with the post step fused
    Rk = R.clone()
    pk, ik = M.pre(h, Rk, y, post)
    Rp = port_post(R, y, post)
    pp, ip = port_pre(Rp, mx[0], sb, nwt.to(dev))
    same = torch.equal(bits(Rk), bits(Rp)) and torch.equal(pk.view(torch.int32), pp.view(torch.int32)) and \
        torch.equal(bits(ik), bits(ip))
    # pre alone
    Rk2 = R.clone()
    pk2, ik2 = M.pre(h, Rk2, None, None)
    pp2, ip2 = port_pre(R, mx[0], sb, nwt.to(dev))
    same2 = torch.equal(pk2.view(torch.int32), pp2.view(torch.int32)) and torch.equal(bits(ik2), bits(ip2)) and \
        torch.equal(bits(Rk2), bits(R))
    e = ulps(ik, f64_pre(Rp, mx[0], sb, nwt.to(dev)))
    ok &= same and same2
    print(f"  {tag}: post+pre {'bitwise' if same else 'DIFFERENT'} · pre alone {'bitwise' if same2 else 'DIFFERENT'}"
          f" · inp vs fp64 math max {e:.2f} bf16 ulp")
    if not same:
        print(f"    R' {torch.equal(bits(Rk), bits(Rp))} post {(pk != pp).sum().item()} diff, max {float((pk - pp).abs().max()):.3g}"
              f" · inp {(ik != ip).sum().item()} diff")
# post alone
Rk = R.clone()
M.post(Rk, y, post)
same = torch.equal(bits(Rk), bits(port_post(R, y, post)))
ok &= same
print(f"  post alone: {'bitwise' if same else 'DIFFERENT'}")
# head with the last post fused
sbh = sbv(mix_h)
Rk = R.clone()
hk = M.head(hh, Rk, y, post)
Rp = port_post(R, y, post)
_, hp = port_pre(Rp, mix_h[0], sbh, nw_h.to(dev), round_head=True)
same = torch.equal(bits(hk), bits(hp)) and torch.equal(bits(Rk), bits(Rp))
e = ulps(hk, f64_pre(Rp, mix_h[0], sbh, nw_h.to(dev), round_head=True))
ok &= same
print(f"  head (+post): {'bitwise' if same else 'DIFFERENT'} · vs fp64 math max {e:.2f} bf16 ulp")
# RMSNorm(a + b)
xa = (torch.randn(T, H, device=dev) * 2).bfloat16()
xb = (torch.randn(T, H, device=dev) * 2).bfloat16()
nk, sk = M.rmsnorm(xa, xb, nw_m.to(dev), 1e-5)
npo, sp = port_norm(xa, xb, nw_m.to(dev))
same = torch.equal(bits(nk), bits(npo)) and torch.equal(bits(sk), bits(sp))
ok &= same
print(f"  rmsnorm(bf16(a + b)): {'bitwise' if same else 'DIFFERENT'}")

print("[ihc] 2. batch invariance (T = 4096 vs the same rows at T = 1 and in a T = 6 batch)")
T = 4096
R, y, post = inputs(T, 2)
Rb = R.clone()
pb, ib = M.pre(ha, Rb, y, post)
Rh = R.clone()
hb = M.head(hh, Rh, y, post)
nb, _ = M.rmsnorm(y, R[:, 0].contiguous(), nw_m.to(dev), 1e-5)
same = True
for rows in ([0], [4095], [17], [1, 2000, 3000, 4000, 5, 4094]):
    r = torch.tensor(rows, device=dev)
    Rs = R[r].clone()
    ps, is_ = M.pre(ha, Rs, y[r].contiguous(), post[r].contiguous())
    Rs2 = R[r].clone()
    hs = M.head(hh, Rs2, y[r].contiguous(), post[r].contiguous())
    ns, _ = M.rmsnorm(y[r].contiguous(), R[r, 0].contiguous(), nw_m.to(dev), 1e-5)
    same &= torch.equal(bits(is_), bits(ib[r])) and torch.equal(ps, pb[r]) and torch.equal(bits(Rs), bits(Rb[r])) \
        and torch.equal(bits(hs), bits(hb[r])) and torch.equal(bits(ns), bits(nb[r]))
ok &= same
print(f"  pre(+post) / head / rmsnorm: {'bitwise identical' if same else 'DIFFERENT'}")

print("[ihc] 3. ms per call (median of 20 rounds of 20 calls)")
names = {0: "post + pre", 1: "pre alone", 2: "post + head", 3: "post alone", 4: "rmsnorm(a+b)"}
for T in (1, 4096):
    R, y, post = inputs(T, 3)
    res = []
    for w, n in names.items():
        ms = statistics.median(M.bench(w, ha if w < 2 else hh, R, y, post, 20))
        res.append(f"{n} {ms * 1e3:.1f} µs" if ms < 0.1 else f"{n} {ms:.3f} ms")
    print(f"  T={T}: " + " · ".join(res))
print("[ihc] 4. patches vs the base: bitwise (R', post, inp / h) and µs per call (median of 20 rounds of 20 calls)")
for pn in PATCHES:
    same = True
    for T in (1, 6, 64, 65, 100, 4096):
        R, y, post = inputs(T, 10 + T)
        res = {}
        for on in (False, True):
            M.set_patch(pn, on)
            Ra, Rb2, Rc = R.clone(), R.clone(), R.clone()
            pa, ia = M.pre(ha, Ra, y, post)
            pb_, ib_ = M.pre(hm, Rb2, None, None)
            hc = M.head(hh, Rc, y, post)
            res[on] = [bits(Ra), pa.view(torch.int32), bits(ia), pb_.view(torch.int32), bits(ib_), bits(Rb2), bits(Rc),
                       bits(hc)]
        s_ = all(torch.equal(u, v) for u, v in zip(res[False], res[True]))
        same &= s_
        if not s_:
            print(f"  {pn} T={T}: DIFFERENT in " + ", ".join(str(i) for i, (u, v) in enumerate(zip(res[False], res[True]))
                                                          if not torch.equal(u, v)))
    ok &= same
    print(f"  {pn}: T = 1, 6, 64, 65, 100, 4096 {'bitwise identical to the base' if same else 'DIFFERENT'}")
    for T in (1, 6, 4096):
        R, y, post = inputs(T, 3)
        line = []
        for w_, n in ((0, "post + pre"), (1, "pre alone"), (2, "post + head")):
            t_ = []
            for on in (False, True):
                M.set_patch(pn, on)
                t_.append(statistics.median(M.bench(w_, ha if w_ < 2 else hh, R, y, post, 20)) * 1e3)
            line.append(f"{n} {t_[0]:.1f} → {t_[1]:.1f}")
        print(f"  {pn} T={T}: " + " · ".join(line) + " µs")
    M.set_patch(pn, False)
print("[ihc] 5. P360 ihc_pdl (+ P361 ihc_norm) vs the base at T = 1 … 64: bitwise (R', post, inp / h, y), µs per call")
SETS = (("ihc_pdl",), ("ihc_pdl", "ihc_norm"))


def use(names):
    for n in ("ihc_pdl", "ihc_norm"):
        M.set_patch(n, n in names)


for ps in SETS:
    same = True
    for T in range(1, 65):
        R, y, post = inputs(T, 100 + T)
        z = (torch.randn(T, H, device=dev, generator=torch.Generator(device=dev).manual_seed(T)) * 3).bfloat16()
        res = {}
        for on in (False, True):
            use(ps if on else ())
            Ra, Rb2, Rc, Rd, Re = R.clone(), R.clone(), R.clone(), R.clone(), R.clone()
            pa, ia = M.pre(hm, Ra, y, post)
            pb_, ib_ = M.pre(ha, Rb2, None, None)
            hc = M.head(hh, Rc, y, post)
            M.post(Rd, y, post)
            pn, in_, yn = M.pre_norm(hm, Re, z, nw_a.to(dev), post)
            res[on] = [bits(Ra), pa.view(torch.int32), bits(ia), pb_.view(torch.int32), bits(ib_), bits(Rb2),
                       bits(Rc), bits(hc), bits(Rd), bits(Re), pn.view(torch.int32), bits(in_), bits(yn)]
        s_ = all(torch.equal(u, v) for u, v in zip(res[False], res[True]))
        same &= s_
        if not s_:
            print(f"  {'+'.join(ps)} T={T}: DIFFERENT in " +
                  ", ".join(str(i) for i, (u, v) in enumerate(zip(res[False], res[True])) if not torch.equal(u, v)))
    ok &= same
    print(f"  {'+'.join(ps)}: pre(+post) / pre / head(+post) / post / rmsnorm + pre, T = 1 … 64 "
          f"{'bitwise identical to the base' if same else 'DIFFERENT'}")
for T in (1, 6):
    R, y, post = inputs(T, 3)
    line = []
    for w_, n in ((0, "post + pre"), (2, "post + head"), (5, "norm + post + pre")):
        t_ = []
        for ps in ((),) + SETS:
            use(ps)
            t_.append(statistics.median(M.bench(w_, hh if w_ == 2 else ha, R, y, post, 20)) * 1e3)
        line.append(f"{n} " + " → ".join(f"{x:.1f}" for x in t_))
    print(f"  T={T} (base → P360 → P360+361): " + " · ".join(line) + " µs (back-to-back)")
use(())
print("[ihc] 6. P440 ihc_pfnorm vs the defaults (rmsnorm + P241 pre) at T = 65 … 8192: bitwise (R', post, inp, y), ms")
M.set_patch("ihc_onepass", True)
same = True
for T in (65, 66, 72, 100, 1000, 1024, 4096, 8192):
    R, y, post = inputs(T, 200 + T)
    z = (torch.randn(T, H, device=dev, generator=torch.Generator(device=dev).manual_seed(T)) * 3).bfloat16()
    res = {}
    for on in (False, True):
        M.set_patch("ihc_pfnorm", on)
        for hh_, nwt in ((hm, nw_a), (ha, nw_m)):
            Re = R.clone()
            pn, in_, yn = M.pre_norm(hh_, Re, z, nwt.to(dev), post)
            res.setdefault(on, []).extend([bits(Re), pn.view(torch.int32), bits(in_), bits(yn)])
    Rf = R.clone()  # P440 with keep_y = False: the same R' / post / inp, y not written
    pf, if_, yf = M.pre_norm(hm, Rf, z, nw_a.to(dev), post, keep_y=False)
    s_ = all(torch.equal(u, v) for u, v in zip(res[False], res[True]))
    s2 = torch.equal(bits(Rf), res[False][0]) and torch.equal(pf.view(torch.int32), res[False][1]) and \
        torch.equal(bits(if_), res[False][2]) and not bool(yf.any())
    same &= s_ and s2
    if not (s_ and s2):
        print(f"  ihc_pfnorm T={T}: DIFFERENT in " + ", ".join(str(i) for i, (u, v) in enumerate(zip(res[False], res[True]))
                                                         if not torch.equal(u, v)) + ("" if s2 else " · keep_y=False"))
ok &= same
print(f"  ihc_pfnorm: rmsnorm + pre(+post), T = 65, 66, 72, 100, 1000, 1024, 4096, 8192 "
      f"{'bitwise identical to the defaults' if same else 'DIFFERENT'} (keep_y off too)")
for T in (4096, 8192):
    R, y, post = inputs(T, 3)
    M.set_patch("ihc_pfnorm", False)
    t0 = statistics.median(M.bench(0, ha, R, y, post, 20))
    t5 = statistics.median(M.bench(5, ha, R, y, post, 20))
    M.set_patch("ihc_pfnorm", True)
    t5o = statistics.median(M.bench(5, ha, R, y, post, 20))
    t6o = statistics.median(M.bench(6, ha, R, y, post, 20))
    print(f"  T={T}: post + pre (P241) {t0:.3f} · norm + post + pre {t5:.3f} → P440 {t5o:.3f}"
          f" (y not stored {t6o:.3f}) ms")
M.set_patch("ihc_pfnorm", False)
print("[ihc] " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
