#!/usr/bin/env python3
"""hy4_ref.py — reference forward of Hy4 flash in plain PyTorch: the answer key of the correctness gate.

Written from the official serving code (vLLM main @ c58be70: vllm/models/hy_v4_flash/*, vllm/models/hy_v4/*; the math
and every rounding point are docs/model.md), not from this engine. Weights are the EXL3 checkpoint, dequantized
bit-exactly by tools/ref/exl3_ref.py: an EXL3 linear takes fp16 xh = fp16(H128(x·suh)) and accumulates in fp32 (the
format's one extra rounding point); fp16-stored weights (kv_b, router, indexer token key / head weight, Engram
projections) give exact products in fp32. One sequence from position 0, every layer in turn (its weights read from the
checkpoint, then dropped). vLLM's TP=2 partial roundings are emulated where TP2 has them (o_proj, dense FFN, shared
expert and routed-expert intermediate halves 768 + 768 with each rank's yl rounded before the latent up, Engram
projection with the bias on rank 0): each all-reduce sums the two bf16 partials once in fp32 and rounds once.
Attention (softmax over the selected keys, learnable sink) is fp32 dense over each row's index set; IndexPool follows
vLLM's RoPE → FWHT → e4m3 path with exact e4m3 dot products (fp64, one fp32 rounding), top-511 groups by higher score
then lower group index. Where vLLM's own order is not reproducible (warp reductions), the sums follow the engine's
documented fixed order (engine/src/kernels/ihc/ihc.h, engram/engram.h: iHC mixer slices, 3072-wide row sums of the
norms and the Engram update); the fp32 FMAs of the fused kernels are exact fp64 products + one rounding.

  python3 tools/ref/hy4_ref.py --model <ckpt> --prompts <prompts.json> --out <dir> [--names a,b] [--layers N]
                               [--decode N] [--decode-names a,b] [--expert-cache-gb G]

Writes <out>/<name>.safetensors per prompt:
  ids [T] · pos_sel [P] (positions with saved states) · resid [L, P, 4, H] bf16 (residual after each layer) ·
  attn [L, P, H] / ffn [L, P, H] bf16 (sublayer outputs, after their post norm) · engram [4, P, 4, H] bf16 (residual
  right after the Engram update of layers 1, 11, 21, 31) · route [L, T, 16] int16 (slot order; -1 on layer 0) ·
  route_w [L, P, 16] fp32 · dsa_sel [12, P, 2048] int32 (IndexPool index lists, ascending, -1 padded) ·
  hidden [P, H] bf16 (after hc_head + model.norm) · logits_sel [P, V] fp32 · top_ids / top_vals [T, 8] ·
  dfly_kv [5, T, 576] bf16 (MLA cache rows of layers 25, 29, 33, 37, 41, for dfly_ref.py) · greedy [N] int32 (greedy
  continuation, with --decode)
and prints the prompt's NLL per token, next-token accuracy, top-1 margin, time and memory peak."""
import argparse
import json
import math
import os
import resource
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as Fn
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_ref as X  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
F32, F64, BF = torch.float32, torch.float64, torch.bfloat16
DEV = "cuda"
H, HC, V = 3072, 4, 120832
EPS = 1e-5                                   # rms_norm_eps (all RMSNorms, iHC statistics)
EPS32 = torch.finfo(torch.float32).eps       # Engram norms (vLLM passes torch.finfo(float32).eps)
HC_EPS = 1e-6
PAD, MASK_TOKEN, EOS = 120002, 120009, 120025
DFLY_LAYERS = (25, 29, 33, 37, 41)
KL_REF = {}                                  # tuple(ids) → external logits [T, V] (main --kl-ref)
IDX_NORM = 0.08838834764831845               # indexpool_ops.py: FWHT scale
IDX_WS = 16 ** -0.5 * 128 ** -0.5            # head-weight scale (heads^-½ · dim^-½)
P_BF16 = os.environ.get("HY4_REF_PBF16") == "1"   # off: P·V with the fp32 probabilities (default)
# Diagnostic switches (HY4_REF_SW=a,b; all off by default = the vLLM rounding points): res32 residual streams fp32
# (iHC post and Engram add not rounded), emb16 embedding rows kept as their fp16 values, pre_round iHC pre sum rounded
# to fp16 before its norm, moe32 MoE yl / shared + routed / all-reduce kept fp32, norm32 post-norm outputs fp32.
SW = set(filter(None, os.environ.get("HY4_REF_SW", "").split(",")))
if "all" in SW:
    SW |= {"res32", "emb16", "pre_round", "moe32", "norm32"}


# ---------------------------------------------------------------------------------------------------------- checkpoint
class Cfg:
    def __init__(self, d):
        c = json.load(open(os.path.join(d, "config.json")))
        t = c["text_config"]
        self.types = t["layer_types"]
        self.dsa = tuple(i for i, k in enumerate(self.types) if k == "deepseek_sparse_attention")
        self.theta = {k: float(v["rope_theta"]) for k, v in t["rope_parameters"].items()}
        self.engram = {i - 1: i for i in t["engram_layer_ids"]}          # 0-based layer → 1-based id (hash keys)
        self.primes = {i: [p for o in t["engram_layer_head_vocab_sizes"][str(i)] for p in o] for i in self.engram.values()}
        self.rsf = float(t["routed_scaling_factor"])
        self.skip = [PAD] + [c[k] for k in ("image_token_id", "video_token_id") if k in c]


class Ckpt:
    """Tensors read with pread into fresh memory and their file pages dropped right after (no mmap of the shards: on
    GB10 the GPU takes system memory, cached shard pages starve it). Engram rows are gathered through np.memmap of the
    table at its offset (only the rows the prompt hits)."""
    DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I16": torch.int16,
          "I32": torch.int32, "I64": torch.int64}

    def __init__(self, d, expert_cache_gb=0.0):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        ng = "ngram_embedding.safetensors"
        for k in self._h(ng)[1]:
            if k != "__metadata__":
                self.map[k] = ng
        self.cfg = Cfg(d)
        self.lut = X.mul1_lut(DEV)
        self.experts, self.exp_cap, self.exp_bytes = OrderedDict(), int(expert_cache_gb * 2 ** 30), 0
        self._embed = None

    def _h(self, f):
        if f not in self.hdr:
            fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
            n = int.from_bytes(os.pread(fd, 8, 0), "little")
            self.hdr[f] = (fd, json.loads(os.pread(fd, n, 8)), 8 + n)
        return self.hdr[f]

    def has(self, name):
        return name in self.map

    def get(self, name, dtype=None):
        fd, h, base = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        buf = bytearray(b - a)
        mv, done = memoryview(buf), 0
        while done < b - a:
            k = os.preadv(fd, [mv[done:]], base + a + done)
            if k <= 0:
                raise IOError(name)
            done += k
        os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        t = torch.frombuffer(buf, dtype=self.DT[m["dtype"]]).reshape(m["shape"]).to(DEV)
        return t if dtype is None else t.to(dtype)

    def lin(self, key):
        """EXL3 linear: W' fp16 [in, out] (bit-exact) + suh / svh."""
        return {"wp": X.wprime(self.get(key + ".trellis"), self.lut), "suh": self.get(key + ".suh"),
                "svh": self.get(key + ".svh")}

    def rows(self, name, idx):
        """Rows idx (sorted np.int64) of a 2-D tensor, gathered through np.memmap, then the pages dropped."""
        fd, h, base = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        mm = np.memmap(os.path.join(self.d, self.map[name]), dtype=np.int16, mode="r", offset=base + a,
                       shape=tuple(m["shape"]))
        out = torch.from_numpy(np.ascontiguousarray(mm[idx])).to(DEV)
        del mm
        os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        return out

    def embed(self, ids):
        """Token embedding rows: the ring codec's fp16 rows, as the bf16 activations they feed."""
        if self._embed is None:
            self._embed = (self.get("model.embed_tokens.trellis"), self.get("model.embed_tokens.signs"))
        ids = torch.as_tensor(ids, device=DEV).long()
        e = X.embed_rows(self._embed[0], self._embed[1], ids, self.lut)
        return e.float() if "emb16" in SW else bf(e)

    def expert_set(self, L, es):
        """{e: (gate, up, down)} EXL3 dicts for layer L's experts es, dequantized in batches; an LRU keeps up to
        expert_cache_gb of them for later steps (decode)."""
        out, miss = {}, []
        for e in es:
            if (L, e) in self.experts:
                self.experts.move_to_end((L, e))
                out[e] = self.experts[(L, e)]
            else:
                miss.append(e)
        parts = ("gate_proj", "up_proj", "down_proj")
        for a in range(0, len(miss), 32):
            grp = miss[a:a + 32]
            names = [f"model.layers.{L}.mlp.experts.{e}.{p}" for e in grp for p in parts]
            wp = X.wprime(torch.cat([self.get(n + ".trellis") for n in names], 0), self.lut)
            wp = wp.view(len(names), wp.shape[0] // len(names), wp.shape[1])
            for i, e in enumerate(grp):
                ts = tuple({"wp": wp[3 * i + j].clone(), "suh": self.get(names[3 * i + j] + ".suh"),
                            "svh": self.get(names[3 * i + j] + ".svh")} for j in range(3))
                out[e] = ts
                if self.exp_cap:
                    self.experts[(L, e)] = ts
                    self.exp_bytes += sum(t["wp"].numel() * 2 for t in ts)
            del wp
        while self.exp_bytes > self.exp_cap and self.experts:
            _, ts = self.experts.popitem(last=False)
            self.exp_bytes -= sum(t["wp"].numel() * 2 for t in ts)
        return out


class W:
    """One layer's weights (prefix model.layers.N. or model.dfly_layers.N.), read on first use and kept with the
    object (dropped with it)."""

    def __init__(self, ck, prefix):
        self.ck, self.p, self.c = ck, prefix, {}

    def __call__(self, name, dtype=None):
        key = (name, dtype)
        if key not in self.c:
            self.c[key] = self.ck.get(self.p + name, dtype)
        return self.c[key]

    def lin(self, name):
        key = (name, "exl3")
        if key not in self.c:
            self.c[key] = self.ck.lin(self.p + name)
        return self.c[key]


# ---------------------------------------------------------------------------------------------------------- numerics
def bf(x):
    return x.to(BF)


def _fold(x):
    """Warp xor fold (offsets 16, 8, 4, 2, 1) over the last dim (32 lanes); every lane ends with lane 0's sum."""
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def row_sum(a, b=None):
    """Σ over the last dim (3072) in the engine's fixed order (engine/src/kernels/ihc/ihc.h, engram.h): thread i owns
    h = 8i + v, chain over v from 0 (fmaf(a, b, c) when b is given, else plain adds), warp xor fold, then the 12 warp
    sums in order. a fp32 [..., 3072] → [...]."""
    sh = a.shape[:-1]
    a = a.reshape(*sh, 12, 32, 8)
    b = None if b is None else b.reshape(*sh, 12, 32, 8)
    c = torch.zeros(a.shape[:-1], dtype=F32, device=a.device)
    for v in range(8):
        c = fma32(a[..., v], b[..., v], c) if b is not None else c + a[..., v]
    s = _fold(c)
    tot = s[..., 0]
    for k in range(1, 12):
        tot = tot + s[..., k]
    return tot


def rms(x, w, eps=EPS, out32=False):
    """RMSNorm: bf16((x · rsqrt(Σx²/n + eps)) · w) in fp32, one rounding (Σx² in the engine's order when n = 3072)."""
    x = x.float()
    n = x.shape[-1]
    ss = row_sum(x, x)[..., None] if n == H else x.pow(2).sum(-1, keepdim=True)
    y = (x * torch.rsqrt(ss / n + eps)) * w.float()
    return y if out32 else bf(y)


def lin(x, t, a=None, b=None):
    """EXL3 linear → fp32 (exl3_ref.linear), optionally over input rows [a, b) only (a TP rank's partial: the input
    rotation is per 128-block, so a 128-aligned slice of x and of W' / suh is that rank's exact share)."""
    if a is not None:
        t = {"wp": t["wp"][a:b], "suh": t["suh"][a:b], "svh": t["svh"]}
    return X.linear(x, t)


def plin(x, w):
    """Plain linear with a stored fp16 / fp32 weight [out, in]: exact products, fp32 accumulation."""
    return x.float() @ w.float().t()


def ar(parts):
    """TP2 all-reduce of two bf16 partials: one fp32 sum, one rounding."""
    return bf(parts[0].float() + parts[1].float())


def sigm(x):
    return 1.0 / (1.0 + torch.exp(-x))


def silu_bf(g, u):
    """vLLM SiluAndMul: bf16(bf16(silu(g)) · u)."""
    return bf(bf(Fn.silu(g.float())).float() * u.float())


def bf_rn(x):
    """fp64 → bf16, correctly rounded (half to even) in one step (fp64 → fp32 → bf16 would round twice)."""
    m, e = torch.frexp(x)
    return (torch.round(m * 256.0) * torch.exp2((e - 8).double())).to(F32).to(BF)


def fma32(a, b, c):
    """fp32 fmaf(a, b, c): the exact a·b + c in fp64, one rounding to fp32."""
    return (a.double() * b.double() + c.double()).float()


def softmax_sink(s, sink):
    """s [..., heads, K] fp32 with -inf for keys outside the index set, sink [heads] → probabilities: softmax over
    {s} ∪ {sink} with the sink column dropped (= o · e^lse / (e^lse + e^sink))."""
    m = torch.maximum(s.amax(-1), sink)
    e = torch.exp(s - m[..., None])
    return e / (e.sum(-1) + torch.exp(sink - m))[..., None]


# rope ------------------------------------------------------------------------------------------------------------------
def rope_cs(theta, pos):
    """MLA RoPE: vLLM's cos_sin_cache — fp32 inv_freq 1/θ^(2j/64), angles pos·inv, cos / sin rounded to bf16."""
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=F32, device=DEV) / 64))
    f = pos.to(F32)[:, None] * inv[None, :]
    return bf(f.cos()).float(), bf(f.sin()).float()


def rope_gptj(x, cs):
    """Interleaved pairs over the last dim of x (fp32 [T, ..., 64]); cs = (cos, sin) [T, 32]."""
    cos, sin = cs
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [cos.shape[-1]]
    cos, sin = cos.view(shape), sin.view(shape)
    e, o = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = e * cos - o * sin
    out[..., 1::2] = o * cos + e * sin
    return out


def rfq(v, pos, theta):
    """IndexPool RoPE → FWHT → FP8 (indexpool_ops.py _rotate_fwht_quantize, no FMA): v bf16 [N, 128] at positions pos.
    RoPE pairs (64+2j, 65+2j) with fp32 cos / sin (not rounded), the rotated half rounded to bf16 and stored as evens
    then odds; natural-order Sylvester H128 with ascending strides, × 0.0883883…; scale 2^ceil(log2(max(amax,1e-4)/448)).
    Returns the e4m3 values (as fp32) and the scale."""
    inv = theta ** (-torch.arange(0, 64, 2, device=DEV, dtype=F32) / 64)
    f = pos.to(F32)[:, None] * inv[None, :]
    cos, sin = f.cos(), f.sin()
    v = v.float()
    even, odd = v[:, 64::2], v[:, 65::2]
    r0 = bf(even * cos + (-odd) * sin).float()
    r1 = bf(odd * cos + even * sin).float()
    y = X.fwht(torch.cat([v[:, :64], r0, r1], -1)) * IDX_NORM
    s = torch.exp2(torch.ceil(torch.log2(torch.clamp_min(y.abs().amax(-1), 1e-4) / 448.0)))
    q = (y * (1.0 / s)[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return q, s


# ---------------------------------------------------------------------------------------------------------- state
class State:
    """One sequence's caches: MLA rows of every layer, IndexPool raw token keys and pooled group keys (DSA layers)."""

    def __init__(self, cfg, cap):
        self.ids = []
        self.kv = [torch.zeros(cap, 576, dtype=BF, device=DEV) for _ in cfg.types]
        self.kt = {L: torch.zeros(cap, 128, dtype=BF, device=DEV) for L in cfg.dsa}
        self.k8 = {L: torch.zeros(cap // 4 + 1, 128, dtype=F32, device=DEV) for L in cfg.dsa}
        self.ks = {L: torch.zeros(cap // 4 + 1, dtype=F32, device=DEV) for L in cfg.dsa}
        self.ng = {L: 0 for L in cfg.dsa}


# ---------------------------------------------------------------------------------------------------------- blocks
def ihc_mix(R, fn, rows=256):
    """mix_m · rstd of the iHC mixers in the engine's fixed order (engine/src/kernels/ihc/ihc.h): F = R.flatten, 48
    slices of 256 q, lane l of slice s owns q = 256s + 8l + v; fmaf chain over v from 0, warp xor fold, slice partials
    summed in order s = 0 … 47; the same for ΣF². R bf16 [T, 4, H], fn fp32 [nm, 12288] → fp32 [T, nm]."""
    T, nm = R.shape[0], fn.shape[0]
    out = torch.empty(T, nm, dtype=F32, device=DEV)
    wv = fn.view(1, nm, 48, 32, 8)
    for a in range(0, T, rows):
        F = R[a:a + rows].reshape(-1, 1, 48, 32, 8).float()
        c = torch.zeros(F.shape[0], nm + 1, 48, 32, dtype=F32, device=DEV)
        for v in range(8):
            fv = F[..., v]
            c = fma32(torch.cat([fv.expand(-1, nm, -1, -1), fv], 1), torch.cat([wv[..., v].expand(fv.shape[0], -1, -1, -1), fv], 1), c)
        p = _fold(c)                                                    # [t, nm + 1, 48]
        tot = p[..., 0]
        for k in range(1, 48):
            tot = tot + p[..., k]
        out[a:a + rows] = tot[:, :nm] * torch.rsqrt(tot[:, nm:] / (HC * H) + EPS)
    return out


def ihc_pre(R, w, which, normw):
    """iHC pre + the following RMSNorm, as vLLM's fused boundary kernel (csrc/hy_v4_ihc_kernels.cu, round_before_norm
    false): mixes = (F @ hc_fnᵀ)·rsqrt(ΣF²/12288+eps) (ihc_mix order), gates with fmaf(mix, scale, base), a = Σ_j pre_j·R_j as an fp32 FMA chain (not
    rounded), then the norm with one rounding. R bf16 [T, 4, H] → post [T, 4] fp32, input bf16 [T, H]."""
    T = R.shape[0]
    fn, base, sc = (w(f"{which}.hc_pre.hc_{k}", F32) for k in ("fn", "base", "scale"))
    mr = ihc_mix(R, fn)
    pre = sigm(fma32(mr[:, :4], sc[0], base[:4])) + HC_EPS
    post = 2.0 * sigm(fma32(mr[:, 4:], sc[1], base[4:])) + HC_EPS
    a = torch.zeros(T, H, dtype=F32, device=DEV)
    for j in range(HC):
        a = fma32(pre[:, j:j + 1], R[:, j].float(), a)
    if "pre_round" in SW:                               # exllamav3 hands the collapsed sum on as fp16
        a = a.half().float()
    return post, rms(a, normw)


def ihc_post(y, R, post):
    """R'_j = bf16(fma(post_j, y, R_j)) (one rounding)."""
    v = post.double()[..., None] * y.double()[:, None, :] + R.double()
    return v.float() if "res32" in SW else bf_rn(v)


def ihc_head(R, ck):
    """hc_head (round before the norm: a = Σ_j pre_j·R_j with separate fp32 mul / add, rounded to bf16) → model.norm."""
    T = R.shape[0]
    fn, base, sc = (ck.get(f"model.hc_head.hc_head_{k}", F32) for k in ("fn", "base", "scale"))
    pre = sigm(fma32(ihc_mix(R, fn), sc[0], base)) + HC_EPS
    a = torch.zeros(T, H, dtype=F32, device=DEV)
    for j in range(HC):
        a = a + pre[:, j:j + 1] * R[:, j].float()
    return rms(bf(a), ck.get("model.norm.weight"))


# engram ----------------------------------------------------------------------------------------------------------------
class EngramTables:
    """Per Engram layer: token map, multipliers (vLLM: numpy PCG64, checked against the file's), primes, offsets."""

    def __init__(self, ck):
        self.t = {}
        for L, lid in ck.cfg.engram.items():
            pe = f"model.layers.{L}.engram_layer.multi_head_embedding.embedding."
            tm = ck.get(f"model.layers.{L}.engram_layer.lookup_table").cpu().numpy().astype(np.int64)
            pad = int(tm[PAD])
            cvs = int(tm.max()) + 1
            bound = max(1, (np.iinfo(np.int64).max // cvs) // 2)
            mult = np.random.default_rng(0 + 10007 * lid).integers(0, bound, size=3, dtype=np.int64) * 2 + 1
            primes = np.array(ck.cfg.primes[lid], dtype=np.int64)
            offs = np.cumsum([0, *primes[:-1]]).astype(np.int64)
            fm = ck.get(pe + "layer_multipliers").cpu().numpy()
            fo = ck.get(pe + "head_offsets").cpu().numpy()
            fv = ck.get(pe + "head_vocab_sizes").cpu().numpy()
            assert (fm == mult).all() and (fo == offs).all() and (fv == primes).all(), f"engram L{L} hash params"
            # TP2 head split (vLLM head_range: the boundary whose row prefix is closest to half)
            pref = np.cumsum([0, *primes]).tolist()
            cut = min(range(1, 16), key=lambda i: abs(pref[i] - pref[-1] / 2))
            self.t[L] = dict(tm=tm, pad=pad, mult=mult, primes=primes, offs=offs, cut=cut,
                             hb=ck.get(pe + "head_bias"), name=pe + "trellis")
            print(f"  engram L{L} (id {lid}): lookup {len(tm)} max {cvs - 1} pad→{pad} · tail ids ≥120818 → "
                  f"{sorted(set(tm[120818:].tolist()))[:4]} · mult {mult.tolist()} · TP2 heads 0..{cut - 1} | "
                  f"{cut}..15", flush=True)

    def hashes(self, L, ids, pos, skip):
        """[n, 16] global buckets of the n-grams ending at positions pos (np), -1 rows for skipped tokens."""
        t = self.t[L]
        ids = np.asarray(ids, dtype=np.int64)
        c = []
        for s in range(3):
            hp = pos - s
            c.append(np.where(hp >= 0, t["tm"][ids[np.maximum(hp, 0)]], t["pad"]))
        h2 = (c[0] * t["mult"][0]) ^ (c[1] * t["mult"][1])
        h3 = h2 ^ (c[2] * t["mult"][2])
        b = np.concatenate([h2[:, None] % t["primes"][None, :8], h3[:, None] % t["primes"][None, 8:]], 1)
        b = b + t["offs"][None, :]
        return np.where(np.isin(ids[pos], skip)[:, None], -1, b)


def engram(R, pos, st, w, ck, et, L):
    """Engram update of the four streams (vLLM engram_ops.py lookup_norm + gated_update; TP2 partial projections)."""
    t = et.t[L]
    n = R.shape[0]
    b = et.hashes(L, st.ids, pos.cpu().numpy(), ck.cfg.skip)              # [n, 16]
    live = torch.as_tensor((b >= 0).any(1), device=DEV)
    flat = b.reshape(-1)
    uniq, inv = np.unique(np.maximum(flat, 0), return_inverse=True)
    heads = torch.as_tensor(np.searchsorted(t["offs"], uniq, side="right") - 1, device=DEV)
    rows = X.ring_rows(ck.rows(t["name"], uniq), 8, ck.lut, aux=t["hb"], heads=heads)   # fp16 [U, 96]
    x = rows[torch.as_tensor(inv, device=DEV)].float().view(n, 16, 96)
    xl = x.view(n, 16, 3, 32)                                          # lane l owns i = l, l + 32, l + 64
    c = torch.zeros(n, 16, 32, dtype=F32, device=DEV)
    for k in range(3):
        c = fma32(xl[:, :, k], xl[:, :, k], c)
    x = (x * torch.rsqrt(_fold(c)[..., None] / 96 + EPS32)) * w("engram_layer.head_norm.weight").float()
    x = bf(x).reshape(n, 16 * 96)
    W_ = torch.cat([w("engram_layer.key_proj.weight"), w("engram_layer.value_proj.weight")], 0)   # [5H, 1536] fp16
    bias = torch.cat([w("engram_layer.key_proj.bias"), w("engram_layer.value_proj.bias")], 0).float()
    c = t["cut"] * 96
    P = ar([bf(plin(x[:, :c], W_[:, :c]) + bias), bf(plin(x[:, c:], W_[:, c:]))])    # [n, 5H]
    nk, nq = w("engram_layer.norm_key.weight").float(), w("engram_layer.norm_query.weight").float()
    hs, g0 = w("engram_layer.branch_scales").float(), w("engram_layer.unified_pre_gamma").float()
    value = P[:, 4 * H:].float()
    signal = (g0 * value) * torch.rsqrt(row_sum(value, value)[:, None] / H + EPS32)
    inv_sqrt = (torch.tensor(1.0, dtype=F32) / torch.sqrt(torch.tensor(float(H), dtype=F32))).item()
    out = []
    for ch in range(HC):
        q = R[:, ch].float()
        key = P[:, ch * H:(ch + 1) * H].float()
        kn = bf((key * torch.rsqrt(row_sum(key, key)[:, None] / H + EPS32)) * nk[ch]).float()
        qn = bf((q * torch.rsqrt(row_sum(q, q)[:, None] / H + EPS32)) * nq[ch]).float()
        dot = bf(row_sum(bf(kn * qn).float())).float()
        dot = bf(dot * inv_sqrt).float()
        mag = bf(torch.sqrt(torch.clamp_min(dot.abs(), 1e-6))).float()
        gate = bf(sigm(torch.sign(dot) * mag)).float()
        upd = bf((gate[:, None] + hs[ch]) * signal).float()
        new = (q + upd).to(R.dtype) if "res32" in SW else bf(q + upd)
        out.append(torch.where(live[:, None], new, R[:, ch]))
    return torch.stack(out, 1)


# attention -------------------------------------------------------------------------------------------------------------
def mla_project(x, w, nh, cs):
    """Shared by both layer kinds (and the DFly layers): returns Q [n, nh, 576] bf16 (absorbed q_nope·W_UK | roped
    q_pe), the cache row [n, 576] bf16 (c_kv | roped k_pe), c_q bf16 (the indexer's query input) and kv_b fp32."""
    n = x.shape[0]
    cq = rms(bf(lin(x, w.lin("self_attn.q_a_proj"))), w("self_attn.q_a_layernorm.weight"))
    kva = bf(lin(x, w.lin("self_attn.kv_a_proj_with_mqa"))[:, :576])            # padded 640 → 576
    ckv = rms(kva[:, :512], w("self_attn.kv_a_layernorm.weight"))
    kpe = bf(rope_gptj(kva[:, 512:].float(), cs))
    q = bf(lin(cq, w.lin("self_attn.q_b_proj"))).view(n, nh, 256)
    qpe = bf(rope_gptj(q[..., 192:].float(), cs))
    kvb = w("self_attn.kv_b_proj.weight").float().view(nh, 448, 512)             # per head [W_UK 192 | W_UV 256]
    ql = bf(torch.einsum("nhd,hdc->nhc", q[..., :192].float(), kvb[:, :192]))
    return torch.cat([ql, qpe], -1), torch.cat([ckv, kpe], -1), cq, kvb


def mla_attend(Q, K, mask, sink, qchunk=128):
    """o_h = softmax_sink((Q_h · K_j)/16 over the masked index set) · c_kv, fp32. Q [n, nh, 576], K [k, 576] bf16,
    mask [n, k] bool → o bf16 [n, nh, 512]."""
    n = Q.shape[0]
    o = torch.empty(n, Q.shape[1], 512, dtype=BF, device=DEV)
    Kf = K.float()
    for a in range(0, n, qchunk):
        b = min(n, a + qchunk)
        s = torch.einsum("nhc,kc->nhk", Q[a:b].float(), Kf) * (1.0 / 16)
        s = s.masked_fill(~mask[a:b, None, :], float("-inf"))
        pr = softmax_sink(s, sink)
        if P_BF16:                                      # noise-floor probe: FlashMLA-style bf16 P in P·V
            pr = bf(pr).float()
        o[a:b] = bf(torch.einsum("nhk,kc->nhc", pr, Kf[:, :512]))
    return o


def mla_finish(o, x, w, kvb, nh):
    """out_h = bf16(bf16(o_h) @ W_UVᵀ); bf16(out · sigmoid(gate)) (fp32, one rounding); o_proj as two TP rank
    partials (heads split in halves) → all-reduce → post_proj_norm."""
    n = x.shape[0]
    out = bf(torch.einsum("nhc,hvc->nhv", o.float(), kvb[:, 192:])).reshape(n, nh * 256)
    g = bf(out.float() * sigm(bf(lin(x, w.lin("self_attn.linear_gate"))).float()))
    t, hf = w.lin("self_attn.o_proj"), nh * 256 // 2
    y = ar([bf(lin(g[:, r * hf:(r + 1) * hf], t, r * hf, (r + 1) * hf)) for r in range(2)])
    return rms(y, w("self_attn.post_proj_norm.weight"), out32="norm32" in SW)


def indexer(x, cq, w, pos, st, L, theta, qchunk=256):
    """IndexPool (vllm hy_v4_flash/nvidia/compressed_indexer.py, indexpool_ops.py, indexpool_prepare.py): writes the raw
    token keys and every group completed by these rows, scores the visible groups, picks top-511 and expands.
    Returns the key mask [n, p_max + 1] and the index lists [n, 2048] int32."""
    ip = "self_attn.compressed_indexer."
    n, p0, p1 = x.shape[0], int(pos[0]), int(pos[-1]) + 1
    st.kt[L][p0:p1] = rms(bf(plin(x, w(ip + "token_key_projection.weight"))), w(ip + "token_key_norm.weight"))
    g0, g1 = st.ng[L], p1 // 4
    if g1 > g0:                                                         # groups 4g..4g+3 complete: pool them
        Rg = st.kt[L][4 * g0:4 * g1].float().view(-1, 4, 128)
        VG = Rg @ torch.cat([w(ip + "key_value_projection.weight", F32),
                             w(ip + "key_gate_projection.weight", F32)], 0).t()
        val, a = VG[..., :128], VG[..., 128:] + w(ip + "intra_group_ape", F32)[None]
        peak = a.amax(1)
        tot = torch.zeros_like(peak)
        for r in range(4):
            tot = tot + torch.exp(a[:, r] - peak)
        pooled = torch.zeros_like(peak)
        for r in range(4):
            pooled = pooled + val[:, r] * (torch.exp(a[:, r] - peak) / tot)
        ss = ((pooled[:, 0:32].pow(2).sum(-1) + pooled[:, 32:64].pow(2).sum(-1)) +
              pooled[:, 64::2].pow(2).sum(-1)) + pooled[:, 65::2].pow(2).sum(-1)
        kbar = bf(pooled * torch.rsqrt(ss / 128 + EPS)[:, None] * w(ip + "key_norm.weight", F32))
        st.k8[L][g0:g1], st.ks[L][g0:g1] = rfq(kbar, torch.arange(g0, g1, device=DEV) * 4, theta)
        st.ng[L] = g1
    qi = bf(lin(cq, w.lin(ip + "query_projection"))).view(n * 16, 128)
    q8, sq = rfq(qi, pos.repeat_interleave(16), theta)
    q8, sq = q8.view(n, 16, 128), sq.view(n, 16)
    hw = bf(plin(x, w(ip + "head_weight_projection.weight"))).float()
    wts = hw * IDX_WS * sq
    G, Tk = g1, p1
    k8, ks = st.k8[L][:G].double(), st.ks[L][:G]
    mask = torch.zeros(n, Tk, dtype=torch.bool, device=DEV)
    lists = torch.full((n, 2048), -1, dtype=torch.int32, device=DEV)
    j = torch.arange(Tk, device=DEV)
    gi = torch.arange(G, device=DEV)
    for a in range(0, n, qchunk):
        b = min(n, a + qchunk)
        p = pos[a:b]
        U = p // 4                                                      # complete groups before the own group
        chosen = torch.zeros(b - a, G, dtype=torch.bool, device=DEV)
        if G:
            dot = torch.einsum("nhd,gd->nhg", q8[a:b].double(), k8).float()   # exact e4m3 dots, one fp32 rounding
            sc = torch.relu(ks[None, None, :] * dot)
            Lg = torch.zeros(b - a, G, dtype=F32, device=DEV)
            for h in range(16):
                Lg = Lg + wts[a:b, h, None] * sc[:, h]
            Lg = Lg.masked_fill(gi[None, :] >= U[:, None], float("-inf"))
            order = torch.sort(Lg, dim=-1, descending=True, stable=True).indices    # ties: lower group first
            take = gi[None, :] < torch.clamp(U, max=511)[:, None]
            chosen.scatter_(1, order, take)
        m = torch.zeros(b - a, Tk, dtype=torch.bool, device=DEV)
        m[:, :4 * G] = chosen.repeat_interleave(4, 1)
        m |= (j[None, :] >= 4 * U[:, None]) & (j[None, :] <= p[:, None])
        mask[a:b] = m
        srt = torch.where(m, j[None, :], Tk + j[None, :]).sort(-1).values[:, :2048]
        lists[a:b, :srt.shape[1]] = torch.where(srt < Tk, srt, -1).int()
    return mask, lists


def attention(x, w, L, pos, st, cfg):
    dsa = L in cfg.dsa
    nh = 32 if dsa else 64
    theta = cfg.theta[cfg.types[L]]
    Q, row, cq, kvb = mla_project(x, w, nh, rope_cs(theta, pos))
    p0, p1 = int(pos[0]), int(pos[-1]) + 1
    st.kv[L][p0:p1] = row
    sink = w("self_attn.learnable_sink_param", F32)
    if dsa:
        mask, lists = indexer(x, cq, w, pos, st, L, theta)
        o = mla_attend(Q, st.kv[L][:p1], mask, sink)
    else:
        lists, k0 = None, max(0, p0 - 511)
        j = torch.arange(k0, p1, device=DEV)
        mask = (j[None, :] >= pos[:, None] - 511) & (j[None, :] <= pos[:, None])
        o = mla_attend(Q, st.kv[L][k0:p1], mask, sink)
    return mla_finish(o, x, w, kvb, nh), lists


# ffn -------------------------------------------------------------------------------------------------------------------
def dense_ffn(x, w):
    """Layer 0: SwiGLU (no clamp), intermediate 13824 split 6912 + 6912 across the TP ranks → post_fc2_norm."""
    a = silu_bf(bf(lin(x, w.lin("mlp.gate_proj"))), bf(lin(x, w.lin("mlp.up_proj"))))
    t, hf = w.lin("mlp.down_proj"), a.shape[1] // 2
    y = ar([bf(lin(a[:, r * hf:(r + 1) * hf], t, r * hf, (r + 1) * hf)) for r in range(2)])
    return rms(y, w("mlp.post_fc2_norm.weight"), out32="norm32" in SW)


def route(x, w, rsf):
    """Router (vllm grouped_topk single-group kernel): fp32 logits, sigmoid 0.5·tanh(0.5x)+0.5, top 16 of s + bias
    (slots in descending order, ties to the lower expert id), w = s · (rsf / (Σ + 1e-20)) with Σ the warp xor-tree sum."""
    lg = plin(x, w("mlp.gate.weight"))
    s = 0.5 * torch.tanh(0.5 * lg) + 0.5
    ids = torch.sort(s + w("mlp.gate.e_score_correction_bias", F32), dim=-1, descending=True, stable=True).indices[:, :16]
    ss = s.gather(1, ids)
    t = ss[:, :8] + ss[:, 8:]
    t = t[:, :4] + t[:, 4:]
    t = t[:, :2] + t[:, 2:]
    tot = t[:, 0] + t[:, 1]
    scale = torch.tensor(rsf, dtype=F32, device=DEV) / (tot + torch.tensor(1e-20, dtype=F32, device=DEV))
    return ids, ss * scale[:, None]


def moe(x, w, ck, L):
    """LatentMoE (vllm hy_v4_flash/nvidia/moe.py at TP2): experts in the shared 1536 latent, each rank holding half of
    every expert's intermediate (768); per rank o_k = bf16(fp32(act_r @ down_r) · w_k), yl_r = bf16(Σ_k o_k) in slot
    order, z_r = bf16(shared_r + yl_r @ routed_expert_upᵀ) (addmm, one rounding) → all-reduce → combine_output_norm."""
    n = x.shape[0]
    ids, wk = route(x, w, ck.cfg.rsf)
    xl = bf(lin(x, w.lin("mlp.routed_expert_down_proj")))
    es = ids.unique().tolist()
    E = ck.expert_set(L, es)
    O = [torch.zeros(n, 16, 768 * 2, dtype=BF, device=DEV) for _ in range(2)]
    for e in es:
        rows, slot = torch.where(ids == e)
        g, u, d = E[e]
        gg = torch.clamp(bf(lin(xl[rows], g)), max=10.0)
        uu = torch.clamp(bf(lin(xl[rows], u)), -10.0, 10.0)
        act = silu_bf(gg, uu)
        for r in range(2):
            O[r][rows, slot] = bf(lin(act[:, r * 768:(r + 1) * 768], d, r * 768, (r + 1) * 768) * wk[rows, slot, None])
    del E
    yl = []
    for r in range(2):
        acc = torch.zeros(n, 1536, dtype=F32, device=DEV)
        for k in range(16):
            acc = acc + O[r][:, k].float()
        yl.append(acc if "moe32" in SW else bf(acc))
    del O
    hs = silu_bf(bf(lin(x, w.lin("mlp.shared_experts.gate_proj"))), bf(lin(x, w.lin("mlp.shared_experts.up_proj"))))
    sd, up = w.lin("mlp.shared_experts.down_proj"), w.lin("mlp.routed_expert_up_proj")
    if "moe32" in SW:
        z = sum(lin(hs[:, r * 768:(r + 1) * 768], sd, r * 768, (r + 1) * 768) + lin(yl[r], up) for r in range(2))
    else:
        z = ar([bf(bf(lin(hs[:, r * 768:(r + 1) * 768], sd, r * 768, (r + 1) * 768)).float() + lin(yl[r], up))
                for r in range(2)])
    return rms(z, w("mlp.combine_output_norm.weight"), out32="norm32" in SW), ids, wk


# ---------------------------------------------------------------------------------------------------------- driver
def layer(ck, et, w, L, R, pos, st):
    """One decoder layer over rows at positions pos (contiguous, appended to the caches). Returns R and taps."""
    cfg, tp = ck.cfg, {}
    if L in cfg.engram:
        R = engram(R, pos, st, w, ck, et, L)
        tp["engram"] = R
    post, inp = ihc_pre(R, w, "hc_attn_layer", w("input_layernorm.weight"))
    a, tp["sel"] = attention(inp, w, L, pos, st, cfg)
    R = ihc_post(a, R, post)
    post, inp = ihc_pre(R, w, "hc_mlp_layer", w("post_attention_layernorm.weight"))
    if L == 0:
        f, tp["route"], tp["route_w"] = dense_ffn(inp, w), None, None
    else:
        f, tp["route"], tp["route_w"] = moe(inp, w, ck, L)
    tp["attn"], tp["ffn"] = a, f
    return ihc_post(f, R, post), tp


def lm_head(ck):
    t = ck.lin("lm_head")
    t["wp"] = t["wp"].float()                                           # reused for every chunk / step
    return t


def run(ck, et, ids, n_layers, n_decode=0, sel_every=16, sel_tail=32):
    T = len(ids)
    cfg = ck.cfg
    pos = torch.arange(T, device=DEV)
    sel = sorted(set(range(0, T, sel_every)) | set(range(max(0, T - sel_tail), T)))
    psel = torch.tensor(sel, device=DEV)
    st = State(cfg, T + n_decode + 8)
    st.ids = list(ids)
    R = ck.embed(ids)[:, None, :].expand(T, HC, H).contiguous()
    keep = {} if n_decode else None
    out = {k: [] for k in ("resid", "attn", "ffn", "route", "route_w", "dsa_sel", "engram")}
    for L in range(n_layers):
        t0 = time.time()
        w = W(ck, f"model.layers.{L}.")
        R, tp = layer(ck, et, w, L, R, pos, st)
        out["resid"].append(R[psel].cpu())
        out["attn"].append(tp["attn"][psel].cpu())
        out["ffn"].append(tp["ffn"][psel].cpu())
        if tp["route"] is None:
            out["route"].append(torch.full((T, 16), -1, dtype=torch.int16))
            out["route_w"].append(torch.zeros(len(sel), 16))
        else:
            out["route"].append(tp["route"].to(torch.int16).cpu())
            out["route_w"].append(tp["route_w"][psel].cpu())
        if tp["sel"] is not None:
            out["dsa_sel"].append(tp["sel"][psel].cpu())
        if "engram" in tp:
            out["engram"].append(tp["engram"][psel].cpu())
        if keep is not None:
            keep[L] = w
        del w, tp
        torch.cuda.empty_cache()
        bad = "" if torch.isfinite(R.float()).all() else " NON-FINITE"
        print(f"  layer {L:2d} {'DSA' if L in cfg.dsa else 'SWA'} {time.time() - t0:5.1f}s "
              f"|R| {R.float().pow(2).mean().sqrt().item():.4f}{bad}", flush=True)
    res = {"ids": torch.tensor(ids, dtype=torch.int32), "pos_sel": psel.int().cpu()}
    for k, v in out.items():
        if v:
            res[k] = torch.stack(v)
    res["dfly_kv"] = torch.stack([st.kv[L][:T].cpu() for L in DFLY_LAYERS if L < n_layers]) \
        if n_layers > DFLY_LAYERS[-1] else torch.zeros(0)
    if n_layers < len(cfg.types):
        return res
    h = ihc_head(R, ck)
    head = lm_head(ck)
    top_ids, top_vals, logits_sel, nll, hit, marg = [], [], [], 0.0, 0, []
    kld, xref, klpos, nllpos = 0.0, KL_REF.get(tuple(ids)), [], []
    for a in range(0, T, 256):
        b = min(T, a + 256)
        lg = lin(h[a:b], head)
        tv, ti = lg.topk(8, -1)
        top_ids.append(ti.int().cpu())
        top_vals.append(tv.cpu())
        marg.append((tv[:, 0] - tv[:, 1]).cpu())
        nxt = torch.tensor(ids[a + 1:b + 1], device=DEV)
        m = nxt.numel()
        if m:
            nl = -torch.log_softmax(lg[:m], -1).gather(1, nxt[:, None])[:, 0]
            nll += nl.sum().item()
            nllpos.append(nl.cpu())
            hit += (ti[:m, 0] == nxt).sum().item()
        if xref is not None:                            # KL(x ‖ ref) against external full logits
            lx = torch.log_softmax(xref[a:b].to(DEV).float(), -1)
            kr = (lx.exp() * (lx - torch.log_softmax(lg, -1))).sum(-1)
            kld += kr.sum().item()
            klpos.append(kr.cpu())
        keepr = [i - a for i in sel if a <= i < b]
        if keepr:
            logits_sel.append(lg[keepr].cpu())
    res["top_ids"], res["top_vals"] = torch.cat(top_ids), torch.cat(top_vals)
    res["logits_sel"], res["hidden"] = torch.cat(logits_sel), h[psel].cpu()
    mg = torch.cat(marg)
    res["nll_pos"] = torch.cat(nllpos)
    if xref is not None:
        kp = torch.cat(klpos)
        top = kp.topk(12)
        print(f"  KL(external ‖ ref) mean {kld / T:.4f} over {T} positions · median {kp.median():.4f} · top-1% share "
              f"{kp.topk(max(1, T // 100)).values.sum() / kp.sum():.2f} · worst {[(int(i), round(float(v), 2)) for v, i in zip(top.values, top.indices)]}",
              flush=True)
        res["kl_pos"] = kp
    print(f"  NLL {nll / (T - 1):.3f} nats/token (ppl {math.exp(nll / (T - 1)):.2f}) · next-token accuracy "
          f"{hit / (T - 1):.3f} · top-1 margin mean {mg.mean():.2f} median {mg.median():.2f} · |h| "
          f"{h.float().pow(2).mean().sqrt().item():.3f}", flush=True)
    if n_decode:
        tok = int(res["top_ids"][-1, 0])
        gen = [tok]
        t0 = time.time()
        while len(gen) < n_decode and tok != EOS:
            p = len(st.ids)
            st.ids.append(tok)
            Rn = ck.embed([tok])[:, None, :].expand(1, HC, H).contiguous()
            pn = torch.tensor([p], device=DEV)
            for L in range(n_layers):
                Rn, _ = layer(ck, et, keep[L], L, Rn, pn, st)
            tok = int(lin(ihc_head(Rn, ck), head)[0].argmax())
            gen.append(tok)
        dt = time.time() - t0
        print(f"  greedy {len(gen)} tokens · {dt / max(1, len(gen) - 1):.1f} s/step", flush=True)
        res["greedy"] = torch.tensor(gen, dtype=torch.int32)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--layers", type=int, default=42)
    ap.add_argument("--decode", type=int, default=0, help="greedy-decode N tokens after the prompt (KV cache)")
    ap.add_argument("--decode-names", default="ko_short,en_tools")
    ap.add_argument("--expert-cache-gb", type=float, default=0.0)
    ap.add_argument("--kl-ref", default="", help="dir of <name>.full.safetensors (logits [T, V]) to report KL against")
    a = ap.parse_args()
    if SW:
        print(f"[ref] diagnostic switches: {sorted(SW)}", flush=True)
    ck = Ckpt(a.model, a.expert_cache_gb)
    et = EngramTables(ck)
    prompts = json.load(open(a.prompts))
    os.makedirs(a.out, exist_ok=True)
    tok = None
    if a.decode:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    for name, ids in prompts.items():
        if a.names and name not in a.names.split(","):
            continue
        nd = a.decode if name in a.decode_names.split(",") else 0
        if a.kl_ref:
            from safetensors.torch import load_file
            KL_REF.clear()
            KL_REF[tuple(ids)] = load_file(os.path.join(a.kl_ref, f"{name}.full.safetensors"))["logits"]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(f"[ref] {name}: {len(ids)} tokens", flush=True)
        with torch.no_grad():
            res = run(ck, et, ids, a.layers, nd)
        save_file({k: v.contiguous() for k, v in res.items()}, os.path.join(a.out, f"{name}.safetensors"))
        if "greedy" in res:
            print(f"  greedy text: {tok.decode(res['greedy'].tolist(), skip_special_tokens=False)!r}", flush=True)
        print(f"[ref] {name} done · {time.time() - t0:.0f}s · GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}"
              f" GiB · RSS peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GiB", flush=True)
        ck.experts.clear()
        ck.exp_bytes = 0
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
