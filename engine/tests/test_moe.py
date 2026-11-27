#!/usr/bin/env python3
"""test_moe.py — kernels/moe (moe.h) on one real layer's weights:
1. routing: ids and weights bitwise vs a torch fp32 reference of vLLM's formula (logits in the kernel's fixed order: lane c sums
   k = 256i + 8c + j, then a lane tree;
   sigmoid 0.5·tanh(0.5x)+0.5, stable descending top-16 of s + bias, cg::reduce tree sum, s · (3.998 / (Σ + 1e-20)))
2. rank 0 / rank 1 partials vs a torch reference on dequantized experts (tools/ref/exl3_ref.py, same rounding points):
   max abs / rel error
3. batch invariance: rows of T = 1, 6, 64 bitwise equal to the same rows inside T = 4096 (routing and yl)
4. ms per layer, L2 flushed before every call (CUDA events around the call alone, median): decode T = 1, 6 → GB/s on
   the bytes read (router + the distinct experts' rank slices); prefill T = 4096 → TFLOPS
  tools/agent.sh moe --gpu python3 engine/tests/test_moe.py --model /models/Hy4-flash-EXL3-4bpw"""
import argparse
import json
import os
import re
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import ext  # noqa: E402
import exl3_ref  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--skip-ref", action="store_true", help="skip section 2")
ap.add_argument("--prof", action="store_true", help="also µs per kernel (torch profiler, L2 flushed per call)")
ap.add_argument("--patches-only", action="store_true", help="only section 5 (patches vs the base)")
ap.add_argument("--bench", action="store_true", help="only section 6: prefill patches on the real routing (T 4096 / 8192)")
ap.add_argument("--part", default="all", choices=["all", "bits", "time"], help="section 6: bitwise checks, timing or both")
ap.add_argument("--router-only", action="store_true", help="section 6: only the router patches")
ap.add_argument("--pf", default="", help="section 6: only these expert patch sets (comma list of PF_BITS / extra names)")
ap.add_argument("--ncu", default="", help="only prefill experts calls on the real routing (ncu): patch sets split by /, "
                "patches of a set by ','; each set 3 calls at T 4096 and 8192")
ap.add_argument("--real", default="/work/results/ref/doc_long.safetensors,/work/results/ref/en_tools.safetensors,"
                "/work/results/ref/ko_short.safetensors", help="reference dumps whose 'route' [42, T, 16] give real ids")
a = ap.parse_args()
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log=a.log)
PATCHES = ["moe_route_topk"]
PF_PATCHES = ["moe_pf_gu", "moe_pf_dncomb"]  # prefill expert patches (section 6)
PF_DEFAULT = ["moe_pf_gu"]  # of those, on by default (patches.def): section 6 times base, defaults, defaults + each extra
PF_EXTRA = [["moe_pf_dncomb"]]
PF_BITS = PF_PATCHES + ["+".join(PF_PATCHES)]
for p_ in PF_PATCHES:
    m.set_patch(p_, False)
if a.bench or a.ncu:
    a.patches_only = a.skip_ref = True
for p_ in PATCHES:
    m.set_patch(p_, False)  # sections 1–4: the base
dev = torch.device("cuda")
E, TOPK, H, LAT, IR = 512, 16, 3072, 1536, 768

# ---- weights ---------------------------------------------------------------------------------------------------
from safetensors import safe_open  # noqa: E402

idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
_fh = {}


def get(name):
    f = idx[name]
    if f not in _fh:
        _fh[f] = safe_open(os.path.join(a.model, f), "pt")
    return _fh[f].get_tensor(name)


pre = f"model.layers.{a.layer}."
router = get(pre + "mlp.gate.weight").to(dev).contiguous()
bias = get(pre + "mlp.gate.e_score_correction_bias").to(dev).contiguous()
norm_w = get(pre + "post_attention_layernorm.weight").to(dev)
lat_down = {k: get(pre + "mlp.routed_expert_down_proj." + k).to(dev) for k in ("trellis", "suh", "svh")}
X = {}
for mat in ("gate", "up", "down"):
    for k in ("trellis", "suh", "svh"):
        X[mat, k] = torch.stack([get(f"{pre}mlp.experts.{e}.{mat}_proj.{k}") for e in range(E)]).contiguous()
print(f"[moe] layer {a.layer}: router {tuple(router.shape)} {router.dtype}, bias {bias.dtype}, experts "
      f"{tuple(X['gate', 'trellis'].shape)} {X['gate', 'trellis'].dtype}")


def rank_weights(r):
    tgu, td = m.pack(r, X["gate", "trellis"], X["up", "trellis"], X["down", "trellis"])
    sl = slice(IR * r, IR * r + IR)
    return [router, bias, tgu.to(dev), td.to(dev),
            torch.stack([X["gate", "suh"], X["up", "suh"]], 1).to(dev).contiguous(),
            torch.stack([X["gate", "svh"][:, sl], X["up", "svh"][:, sl]], 1).to(dev).contiguous(),
            X["down", "suh"][:, sl].to(dev).contiguous(), X["down", "svh"].to(dev).contiguous()]


RW = [rank_weights(0), rank_weights(1)] if not (a.bench or a.ncu) else [rank_weights(0)]
m.set_layer(*RW[0])
TMAX = 4096
m.scratch(8192 if (a.bench or a.ncu) else TMAX)

# ---- inputs: post-norm-like x, latent xl = bf16(EXL3 latent down(x)) -----------------------------------------------
g = torch.Generator(device=dev).manual_seed(0)
NX = 8192 if (a.bench or a.ncu) else TMAX
x = (torch.randn(NX, H, device=dev, generator=g) * norm_w.float()).to(torch.bfloat16).contiguous()
xl = exl3_ref.linear(x, lat_down).to(torch.bfloat16).contiguous()

# ---- 6. prefill expert patches on the real routing ------------------------------------------------------------------
if a.bench or a.ncu:
    rr = [safe_open(f, "pt").get_tensor("route")[a.layer].int() for f in a.real.split(",")]
    rid = torch.cat(rr + rr)[:8192].to(dev).contiguous()  # dumps back to back (doc_long 4176 + …), repeated to 8192
    _, rw_ = m.route(x)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    flop1 = 2 * TOPK * (2 * LAT * IR + IR * LAT)

    def timed6(fn, reps=9):
        ts = []
        for _ in range(reps):
            flush.sum()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)

    if a.ncu:  # sets separated by "/", patches of a set by ","; each set: 3 calls at T = 4096 (and 8192), L2 flushed
        for set_ in a.ncu.split("/"):
            for q in PF_PATCHES:
                m.set_patch(q, q in set_.split(","))
            for T in (4096, 8192):
                for _ in range(3):
                    flush.sum()
                    m.experts(xl[:T], rid[:T], rw_[:T])
                torch.cuda.synchronize()
        sys.exit(0)
    c = torch.bincount(rid[:4096].flatten().long(), minlength=E)
    print(f"[moe] 6. real routing layer {a.layer} T=4096: {(c > 0).sum().item()} experts, max {c.max().item()} rows, "
          f"mean {c.float().mean().item():.1f}")
    ok6 = True
    cases = [(0, 1), (7, 2), (100, 6), (300, 32), (400, 33), (500, 64), (600, 65), (700, 100), (0, 1000), (0, 4096),
             (0, 8192)]
    for pn in ([q for q in PF_BITS if not a.pf or q in a.pf.split(",")] if a.part != "time" and not a.router_only else []):
        bad = []
        for (t0, T) in cases:
            for src, ids_ in (("real", rid), ("rand", None)):
                if ids_ is None:
                    if T > TMAX:
                        continue
                    i2, w2 = m.route(x[t0:t0 + T].contiguous())
                else:
                    i2, w2 = ids_[t0:t0 + T].contiguous(), rw_[t0:t0 + T].contiguous()
                ls = xl[t0:t0 + T].contiguous()
                ys = []
                for on in (False, True):
                    for q in pn.split("+"):
                        m.set_patch(q, on)
                    m.poison()  # NaN intermediates: a skipped store shows
                    ys.append(m.experts(ls, i2, w2).view(torch.int16).clone())
                if not torch.equal(ys[0], ys[1]):
                    bad.append(f"{src} T={T}: {(ys[0] != ys[1]).any(1).sum().item()} rows")
        ok6 &= not bad
        print(f"  {pn}: real + random routing T = " + ", ".join(str(T) for _, T in cases) +
              (" bitwise identical to the base" if not bad else " DIFFERENT: " + "; ".join(bad)))
        for q in pn.split("+"):
            m.set_patch(q, False)
    sets = [[], PF_DEFAULT] + [PF_DEFAULT + x for x in PF_EXTRA if not a.pf or "+".join(x) in a.pf.split(",")]
    if a.part != "bits" and not a.router_only:
        res = {}
        for T in (4096, 8192):
            ts = [[] for _ in sets]
            for _ in range(9):  # the sets interleaved, one call each a round (drift / other GPU users hit all alike)
                for i, st in enumerate(sets):
                    for q in PF_PATCHES:
                        m.set_patch(q, q in st)
                    ts[i].append(timed6(lambda: m.experts(xl[:T], rid[:T], rw_[:T]), reps=1))
            res[T] = [statistics.median(v) for v in ts]
        for i, st in enumerate(sets):
            print(f"  {'+'.join(st) or 'base'}: " + " · ".join(
                f"T={T} {res[T][i]:.3f} ms ({flop1 * T / res[T][i] / 1e9:.1f} TFLOPS)" for T in (4096, 8192)))
        for q in PF_PATCHES:
            m.set_patch(q, False)
    RT_PATCHES = ["moe_route_pf"]  # prefill router patches: logits, ids, w bitwise; route ms
    bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
    for pn in RT_PATCHES:
        if a.part != "time":
            bad = []
            for (t0, T) in ((0, 33), (5, 100), (0, 1000), (3, 2049), (1, 4095), (0, 4096), (0, 8192)):
                xs = x[t0:t0 + T].contiguous()
                res = []
                for on in (False, True):
                    m.set_patch(pn, on)
                    i2, w2 = m.route(xs)
                    res.append([i2.clone(), bits(w2).clone(), bits(m.logits(T)).clone()])
                if any(not torch.equal(u, v) for u, v in zip(*res)):
                    bad.append(f"T={T}")
            ok6 &= not bad
            print(f"  {pn}: T = 33, 100, 1000, 2049, 4095, 4096, 8192 " +
                  ("bitwise identical to the base (logits, ids, w)" if not bad else "DIFFERENT: " + ", ".join(bad)))
        if a.part != "bits":
            line = []
            for T in (4096, 8192):
                tt = []
                for on in (False, True):
                    m.set_patch(pn, on)
                    tt.append(timed6(lambda: m.route(x[:T])))
                line.append(f"T={T} {tt[0]:.3f} → {tt[1]:.3f} ms")
            print(f"  {pn}: route " + " · ".join(line))
        m.set_patch(pn, False)
    if a.prof and a.part != "bits":
        from torch.profiler import ProfilerActivity, profile
        for st in sets[1:]:
            for pn in PF_PATCHES:
                m.set_patch(pn, pn in st)
            for T in (4096, 8192):
                with profile(activities=[ProfilerActivity.CUDA]) as pr:
                    for _ in range(3):
                        flush.sum()
                        m.experts(xl[:T], rid[:T], rw_[:T])
                    torch.cuda.synchronize()
                tot = {}
                for ev in pr.events():
                    km = re.search(r"\b(k_\w+)", ev.name)
                    if ev.device_type == torch.autograd.DeviceType.CUDA and km:
                        tot[km.group(1)] = tot.get(km.group(1), 0) + ev.device_time / 3
                print(f"  prof {'+'.join(st)} T={T}: " +
                      ", ".join(f"{k} {v:.0f}" for k, v in tot.items()) + " µs")
    print(f"[moe] gates: prefill patches {'ok' if ok6 else 'FAIL'}")
    sys.exit(0)


# ---- 1. routing ----------------------------------------------------------------------------------------------------
def ref_logits(x):
    T = x.shape[0]
    xf = x.float().view(T, 12, 32, 8)
    W = router.float().view(E, 12, 32, 8)
    acc = torch.zeros(T, E, 32, device=dev)
    for i in range(12):
        for j in range(8):
            acc = acc + xf[:, None, i, :, j] * W[None, :, i, :, j]
    for k in (16, 8, 4, 2, 1):
        acc = acc[..., :k] + acc[..., k:2 * k]
    return acc[..., 0]


def ref_route(lg):
    s = 0.5 * torch.tanh(0.5 * lg) + 0.5
    sel = s + bias[None]
    order = torch.sort(sel, dim=1, descending=True, stable=True).indices[:, :TOPK]
    ss = torch.gather(s, 1, order)
    v = torch.cat([ss, torch.zeros_like(ss)], 1)
    for k in (16, 8, 4, 2, 1):
        v = v[:, :k] + v[:, k:2 * k]
    scale = torch.tensor(3.998, dtype=torch.float32, device=dev) / (v[:, :1] + 1e-20)
    return order.int(), ss * scale


bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
ids, w = m.route(x)
lg = m.logits(TMAX)
rl = ref_logits(x)
rids, rw = ref_route(rl)
nlog = (bits(lg) != bits(rl)).sum().item()
nid = (ids != rids).any(1).sum().item()
nw = (bits(w) != bits(rw)).any(1).sum().item()
print(f"[moe] 1. routing T={TMAX}: logits {nlog} of {lg.numel()} differ in bits; ids differ in {nid} rows, weights in "
      f"{nw} rows; Σw range [{w.sum(1).min():.6f}, {w.sum(1).max():.6f}]; distinct experts {ids.unique().numel()}")
ok1 = nlog == 0 and nid == 0 and nw == 0
ok2 = ok3 = True

# ---- 2. partials vs the dequantized reference --------------------------------------------------------------------


def ref_partial(xl, ids, w, r):
    T = xl.shape[0]
    sl = slice(IR * r, IR * r + IR)
    ts = slice(48 * r, 48 * r + 48)
    o = torch.zeros(T * TOPK, LAT, dtype=torch.bfloat16, device=dev)
    fid, fw = ids.flatten().long(), w.flatten()
    for e in fid.unique().tolist():
        pr = (fid == e).nonzero()[:, 0]
        xe = xl[pr // TOPK]
        gt = {"trellis": X["gate", "trellis"][e][:, ts].to(dev), "suh": X["gate", "suh"][e].to(dev),
              "svh": X["gate", "svh"][e][sl].to(dev)}
        ut = {"trellis": X["up", "trellis"][e][:, ts].to(dev), "suh": X["up", "suh"][e].to(dev),
              "svh": X["up", "svh"][e][sl].to(dev)}
        dt = {"trellis": X["down", "trellis"][e][ts].to(dev), "suh": X["down", "suh"][e][sl].to(dev),
              "svh": X["down", "svh"][e].to(dev)}
        gg = exl3_ref.linear(xe, gt).to(torch.bfloat16).float().clamp(max=10.0)
        uu = exl3_ref.linear(xe, ut).to(torch.bfloat16).float().clamp(-10.0, 10.0)
        act = (gg / (1.0 + torch.exp(-gg))).to(torch.bfloat16).float()
        aa = (act * uu).to(torch.bfloat16)
        y = exl3_ref.linear(aa, dt)
        o[pr] = (y * fw[pr, None]).to(torch.bfloat16)
    acc = torch.zeros(T, LAT, device=dev)
    o = o.view(T, TOPK, LAT)
    for k in range(TOPK):
        acc = acc + o[:, k].float()
    return acc.to(torch.bfloat16)


if not a.skip_ref and not a.patches_only:
    T2 = 64
    for r in (0, 1):
        m.set_layer(*RW[r])
        y = m.experts(xl[:T2], ids[:T2], w[:T2]).float()
        ref = ref_partial(xl[:T2], ids[:T2], w[:T2], r).float()
        d = (y - ref).abs()
        rel = d.max().item() / ref.abs().max().item()
        same = (y == ref).float().mean().item()
        print(f"[moe] 2. rank {r} partial T={T2}: max |Δ| {d.max().item():.3e} (max |ref| {ref.abs().max().item():.3f}, "
              f"rel {rel:.2e}), mean |Δ| {d.mean().item():.2e}, {100 * same:.2f}% elements equal")
        ok2 = ok2 and rel < 1e-2
    m.set_layer(*RW[0])

# ---- 3. batch invariance -------------------------------------------------------------------------------------------
yl_full = m.experts(xl, ids, w)
for (t0, T) in ((7, 1), (100, 6), (1000, 64)):
    s = slice(t0, t0 + T)
    i2, w2 = m.route(x[s].contiguous())
    y2 = m.experts(xl[s].contiguous(), i2, w2)
    bad_r = ((i2 != ids[s]).any(1) | (bits(w2) != bits(w[s])).any(1)).sum().item()
    bad_y = (y2.view(torch.int16) != yl_full[s].view(torch.int16)).any(1).sum().item()
    print(f"[moe] 3. T={T} (rows {t0}…) vs the same rows of T={TMAX}: routing differs in {bad_r} rows, yl in {bad_y} rows")
    ok3 = ok3 and bad_r == 0 and bad_y == 0
y_again = m.experts(xl, ids, w)
rep = (y_again.view(torch.int16) != yl_full.view(torch.int16)).sum().item()
print(f"[moe] 3. T={TMAX} run twice: {rep} elements differ")
ok3 = ok3 and rep == 0

# ---- 4. timing ----------------------------------------------------------------------------------------------------
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)  # 256 MB, read (not written) to evict L2 clean
EXP_BYTES = (96 * 48 * 2 + 48 * 96) * 128 + (2 * LAT + 2 * IR + IR + LAT) * 2  # one expert's rank slice
ROUTER_BYTES = E * H * 2 + E * 4


def timed(fn, reps):
    ts = []
    for i in range(reps):
        flush.sum()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(i)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


for T in (() if a.patches_only else (1, 6)):
    reps = 21
    win = [x[i * 37 % (TMAX - T):][:T].contiguous() for i in range(reps)]
    lat = [xl[i * 37 % (TMAX - T):][:T].contiguous() for i in range(reps)]
    rt = [m.route(v) for v in win]
    used = []
    for i in range(reps):
        m.experts(lat[i], *rt[i])
        used.append(m.used())
    t_r = timed(lambda i: m.route(win[i]), reps)
    t_e = timed(lambda i: m.experts(lat[i], *rt[i]), reps)
    u = statistics.median(used)
    print(f"[moe] 4. decode T={T}: route {t_r * 1e3:.1f} µs ({ROUTER_BYTES / t_r / 1e6:.0f} GB/s), experts "
          f"{t_e * 1e3:.1f} µs for {u:.0f} distinct experts ({u * EXP_BYTES / 1e6:.1f} MB → "
          f"{u * EXP_BYTES / t_e / 1e6:.0f} GB/s), layer {(t_r + t_e) * 1e3:.1f} µs")

T = TMAX
t_r = timed(lambda i: m.route(x), 5)
t_e = timed(lambda i: m.experts(xl, ids, w), 5)
flop = 2 * T * TOPK * (2 * LAT * IR + IR * LAT)
if not a.patches_only:
  print(f"[moe] 4. prefill T={T}: route {t_r:.3f} ms, experts {t_e:.3f} ms ({flop / t_e / 1e9:.1f} TFLOPS on "
      f"{flop / 1e9:.0f} GFLOP), layer {t_r + t_e:.3f} ms")
if a.prof:
    from torch.profiler import ProfilerActivity, profile
    for T in (1, 6, TMAX):
        xs, ls = x[:T].contiguous(), xl[:T].contiguous()
        rr = m.route(xs)
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            for _ in range(5):
                flush.sum()
                m.route(xs)
                m.experts(ls, *rr)
            torch.cuda.synchronize()
        tot = {}
        for ev in pr.events():
            km = re.search(r"\b(k_\w+)", ev.name)
            if ev.device_type == torch.autograd.DeviceType.CUDA and km:
                k = km.group(1)
                tot[k] = tot.get(k, 0) + ev.device_time / 5
        print(f"[moe] prof T={T}: " + ", ".join(f"{k} {v:.1f}" for k, v in tot.items()) + " µs")
# ---- 5. patches vs the base: bitwise, then µs per call (L2 flushed) ----------------------------------------------
ok5 = True
print("[moe] 5. patches vs the base (bitwise: ids, w, logits, yl; time: L2 flushed, median)")
for pn in PATCHES:
    same = True
    for (t0, T) in ((0, 1), (7, 2), (9, 4), (100, 6), (200, 8), (300, 32), (400, 33), (500, 100), (0, TMAX)):
        s_ = slice(t0, t0 + T)
        xs, ls = x[s_].contiguous(), xl[s_].contiguous()
        res = {}
        for on in (False, True):
            m.set_patch(pn, on)
            i2, w2 = m.route(xs)
            lg2 = m.logits(T)
            y2 = m.experts(ls, i2, w2)
            res[on] = [i2, bits(w2), bits(lg2), y2.view(torch.int16)]
        d = [k for k, (u, v) in enumerate(zip(res[False], res[True])) if not torch.equal(u, v)]
        if d:
            print(f"  {pn} T={T}: DIFFERENT in {d}")
        same &= not d
    ok5 &= same
    print(f"  {pn}: T = 1, 2, 4, 6, 8, 32, 33, 100, {TMAX} {'bitwise identical to the base' if same else 'DIFFERENT'}")
    line = []
    for T in (1, 6, TMAX):
        reps = 21 if T < TMAX else 5
        win = [x[i * 37 % (TMAX - T + 1):][:T].contiguous() for i in range(reps)]
        lat = [xl[i * 37 % (TMAX - T + 1):][:T].contiguous() for i in range(reps)]
        rt = [m.route(v) for v in win]
        tt = []
        for on in (False, True):
            m.set_patch(pn, on)
            tt.append((timed(lambda i: m.route(win[i]), reps), timed(lambda i: m.experts(lat[i], *rt[i]), reps)))
        f = (lambda v: f"{v * 1e3:.1f} µs") if T < TMAX else (lambda v: f"{v:.3f} ms")
        line.append(f"T={T} route {f(tt[0][0])} → {f(tt[1][0])}, experts {f(tt[0][1])} → {f(tt[1][1])}")
    print(f"  {pn}: " + " · ".join(line))
    m.set_patch(pn, False)
print(f"[moe] gates: patches {'ok' if ok5 else 'FAIL'}")
print(f"[moe] gates: routing {'ok' if ok1 else 'FAIL'} · partials {'ok' if ok2 else 'FAIL'} · invariance "
      f"{'ok' if ok3 else 'FAIL'}")
