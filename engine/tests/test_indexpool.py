#!/usr/bin/env python3
"""test_indexpool.py — the IndexPool family (kernels/indexpool: projection, pooling + tail ring, query RFQ, scores,
local selection, rank merge + expand) on one real DSA layer's weights (default layer 5) and realistic rows
(x = N(0,1)·input_layernorm, c_q = N(0,1)·q_a_layernorm, qi = the EXL3 query_projection via tools/ref/exl3_ref).
  python3 engine/tests/test_indexpool.py --model /models/Hy4-flash-EXL3-4bpw
A token stream runs through prefill chunks, decode steps, a verify step and a rolled-back verify step on three caches
(one rank holding everything; rank 0 and rank 1 of the position split). Gates:
  1. pooled keys (bytes + scales) of every committed group, query RFQ and head weights, k̃ / hw: bit for bit against a
     torch port of vLLM's math in the engine's fixed orders, and pooled keys / query also against vLLM's own Triton
     kernels (copied below from vllm c58be70 hy_v4_flash/nvidia/indexpool_ops.py, Apache-2.0).
  2. scores within fp32 order of exact q8·k8 dots (and how many are bitwise); selection = torch's top-k of the engine's
     scores with the tie rule (higher score, then lower group); split + merge == one-rank selection, bitwise (also an
     all-tie row).
  3. batch invariance: rows alone (M = 1) vs in verify / prefill batches and a mixed 3-sequence batch, bitwise.
  4. P2114 / P2115 / P2116 (idx_pf_sel, idx_proj_pf, idx_score_pf) vs the base, bitwise: projection M = 17 … 4096; scores
     and candidate lists on real keys and on random keys at 20K / 128K / 512K (both ranks, tie rows, 2 sequences).
  5. ms per DSA layer (CUDA events, median, L2 flushed before each run): decode 1 row at 128K and 1M context and prefill
     4096 rows at --pf contexts (base, P2115 + P2116, P2114 + P2115 + P2116 with its stages), rank 0's half of the groups in a
     KvPool (VMM) cache, the engine's idx_select workspace, against the bytes floor (groups × 132 B)."""
import argparse
import functools
import json
import os
import statistics
import sys

import torch
import triton
import triton.language as tl
from safetensors import safe_open
from triton.language.extra import libdevice as tldevice

print = functools.partial(print, flush=True)  # noqa: A001 (lines stream through ssh)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import exl3_ref  # noqa: E402
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--ctx", type=int, default=12000, help="prefilled tokens before the decode steps")
ap.add_argument("--runs", type=int, default=21)
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--only-time", action="store_true")
ap.add_argument("--pf", default="32", help="prefill 4096-row timings at these contexts (K tokens, comma list)")
ap.add_argument("--no-dec", action="store_true", help="skip the decode timings")
ap.add_argument("--no-p330", action="store_true", help="skip the P2114 checks")
ap.add_argument("--st", default="", help="timing: P2114 stages also at these sample strides (comma list)")
ap.add_argument("--ws-mb", type=int, default=0, help="timing: idx_select workspace MiB (0: the engine's at 1M)")
a = ap.parse_args()
m = ext.load("indexpool", ["src/kernels/indexpool/indexpool.cu", "src/core/kv_pool.cc", "src/model/patches.cc"],
             log=os.environ.get("HY4_BUILD_LOG"), ldflags=["-lcuda"])
dev = "cuda"
torch.manual_seed(0)
FAIL = []


def same(name, x, y, show=True):
    bad = int((x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).sum())
    if bad:
        FAIL.append(name)
    if show or bad:
        print(f"[idx] {name}: {'OK bitwise' if not bad else f'FAIL {bad} bytes differ'}")
    return bad == 0


# ---- vLLM Triton kernels (verbatim from vllm c58be70 indexpool_ops.py, Apache-2.0) ------------------------------
@triton.jit
def _butterfly(x, BM: tl.constexpr, S: tl.constexpr):
    y = tl.permute(tl.reshape(x, (BM, 16 // S, 2, S)), (0, 1, 3, 2))
    left, right = tl.split(y)
    y = tl.permute(tl.join(left + right, left - right), (0, 1, 3, 2))
    return tl.reshape(y, (BM, 32))


@triton.jit
def _fwht32(x, BM: tl.constexpr):
    x = _butterfly(x, BM, 1)
    x = _butterfly(x, BM, 2)
    x = _butterfly(x, BM, 4)
    x = _butterfly(x, BM, 8)
    return _butterfly(x, BM, 16)


@triton.jit
def _rope_frequency(Pos, Inv, token, live, POS_PLANE, POS_STRIDE, THREE: tl.constexpr, INTERLEAVED: tl.constexpr,
                    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    j = tl.arange(0, 32)
    inv = tl.load(Inv + j)
    t = tl.load(Pos + token * POS_STRIDE, live, 0).to(tl.float32)
    frequency = t[:, None] * inv[None, :]
    if THREE:
        h = tl.load(Pos + POS_PLANE + token * POS_STRIDE, live, 0).to(tl.float32)
        w = tl.load(Pos + 2 * POS_PLANE + token * POS_STRIDE, live, 0).to(tl.float32)
        if INTERLEAVED:
            is_h = (j % 3 == 1) & (j < S1 * 3)
            is_w = (j % 3 == 2) & (j < S2 * 3)
        else:
            is_h = (j >= S0) & (j < S0 + S1)
            is_w = j >= S0 + S1
        frequency = tl.where(is_h[None, :], h[:, None] * inv[None, :], frequency)
        frequency = tl.where(is_w[None, :], w[:, None] * inv[None, :], frequency)
    return frequency


@triton.jit
def _rotate_fwht_quantize(a0, a1, even, odd, frequency, BM: tl.constexpr):
    cos = tldevice.cos(frequency)
    sin = tldevice.sin(frequency)
    r0 = (even * cos + -odd * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (odd * cos + even * sin).to(tl.bfloat16).to(tl.float32)
    a0 = _fwht32(a0, BM)
    a1 = _fwht32(a1, BM)
    r0 = _fwht32(r0, BM)
    r1 = _fwht32(r1, BM)
    c0, c1 = a0 + a1, a0 - a1
    d0, d1 = r0 + r1, r0 - r1
    norm: tl.constexpr = 0.08838834764831845
    y0 = (c0 + d0) * norm
    y1 = (c1 + d1) * norm
    y2 = (c0 - d0) * norm
    y3 = (c1 - d1) * norm
    amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), 1), tl.max(tl.abs(y1), 1)),
                      tl.maximum(tl.max(tl.abs(y2), 1), tl.max(tl.abs(y3), 1)))
    ratio = tldevice.div_rn(tl.maximum(amax, 1e-4), 448.0)
    scale = tldevice.exp2(tldevice.ceil(tldevice.log2(ratio)))
    inverse = (1.0 / scale)[:, None]
    q0 = tl.clamp(y0 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    q1 = tl.clamp(y1 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    q2 = tl.clamp(y2 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    q3 = tl.clamp(y3 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    return q0, q1, q2, q3, scale


@triton.jit
def _store_quant(Out, row_offset, q0, q1, q2, q3, mask):
    col = tl.arange(0, 32)[None, :]
    base = Out + row_offset[:, None] + col
    mask = mask[:, None]
    tl.store(base, q0.to(tl.uint8, bitcast=True), mask)
    tl.store(base + 32, q1.to(tl.uint8, bitcast=True), mask)
    tl.store(base + 64, q2.to(tl.uint8, bitcast=True), mask)
    tl.store(base + 96, q3.to(tl.uint8, bitcast=True), mask)


@triton.jit
def _encoded_scale(scale, MX: tl.constexpr):
    bits = scale.to(tl.int32, bitcast=True)
    if MX:
        bits = (bits >> 23) * 0x01010101
    return bits


@triton.jit
def _quantize_query_kernel(Query, HeadWeights, Pos, Inv, Quant, Weights, tokens, QUERY_TOKEN, HEAD_WEIGHT_TOKEN,
                           POS_PLANE, POS_STRIDE, HEADS: tl.constexpr, PADDED_HEADS: tl.constexpr,
                           WEIGHT_SCALE: tl.constexpr, THREE: tl.constexpr, INTERLEAVED: tl.constexpr,
                           S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, BM: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    token = row // PADDED_HEADS
    head = row % PADDED_HEADS
    in_bounds = token < tokens
    live = in_bounds & (head < HEADS)
    token = tl.where(in_bounds, token, 0).to(tl.int64)
    source = Query + token[:, None] * QUERY_TOKEN + head[:, None] * 128
    col = tl.arange(0, 32)[None, :]
    mask = live[:, None]
    a0 = tl.load(source + col, mask, 0).to(tl.float32)
    a1 = tl.load(source + 32 + col, mask, 0).to(tl.float32)
    even = tl.load(source + 64 + 2 * col, mask, 0).to(tl.float32)
    odd = tl.load(source + 65 + 2 * col, mask, 0).to(tl.float32)
    frequency = _rope_frequency(Pos, Inv, token, live, POS_PLANE, POS_STRIDE, THREE, INTERLEAVED, S0, S1, S2)
    q0, q1, q2, q3, scale = _rotate_fwht_quantize(a0, a1, even, odd, frequency, BM)
    _store_quant(Quant, row.to(tl.int64) * 128, q0, q1, q2, q3, in_bounds)
    weight = tl.load(HeadWeights + token * HEAD_WEIGHT_TOKEN + head, live, 0)
    weight = weight.to(tl.float32) * WEIGHT_SCALE * scale
    tl.store(Weights + row, tl.where(live, weight, 0.0), in_bounds)


@triton.jit
def _pool_lanes(value_row, Ape, lanes, mask, R: tl.constexpr, BM: tl.constexpr):
    gate_row = value_row + 128
    peak = tl.full((BM, 32), float("-inf"), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0)
        peak = tl.maximum(peak, logit + tl.load(Ape + r * 128 + lanes))
    total = tl.zeros((BM, 32), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0)
        total += tldevice.exp(logit + tl.load(Ape + r * 128 + lanes) - peak)
    pooled = tl.zeros((BM, 32), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0)
        weight = tldevice.exp(logit + tl.load(Ape + r * 128 + lanes) - peak) / total
        pooled += tl.load(value_row + r * 256 + lanes, mask, 0) * weight
    return pooled


@triton.jit
def _pool_quantize_write_kernel(Projection, Ape, NormWeight, Pos, Inv, Cache, CacheWords, Table, Owners, Groups,
                                Active, slots, POS_PLANE, POS_STRIDE, CACHE_BLOCK, TABLE_ROW, TABLE_COLS,
                                R: tl.constexpr, PAGE: tl.constexpr, EPS: tl.constexpr, MX: tl.constexpr,
                                THREE: tl.constexpr, INTERLEAVED: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
                                S2: tl.constexpr, BM: tl.constexpr):
    slot = tl.program_id(0) * BM + tl.arange(0, BM)
    in_bounds = slot < slots
    live = in_bounds & tl.load(Active + slot, in_bounds, 0).to(tl.int1)
    slot64 = tl.where(in_bounds, slot, 0).to(tl.int64)
    col = tl.arange(0, 32)[None, :]
    mask = live[:, None]
    value_row = Projection + slot64[:, None] * (R * 256)
    pooled0 = _pool_lanes(value_row, Ape, col, mask, R, BM)
    pooled1 = _pool_lanes(value_row, Ape, 32 + col, mask, R, BM)
    pooled2 = _pool_lanes(value_row, Ape, 64 + 2 * col, mask, R, BM)
    pooled3 = _pool_lanes(value_row, Ape, 65 + 2 * col, mask, R, BM)
    square = (tl.sum(pooled0 * pooled0, 1) + tl.sum(pooled1 * pooled1, 1) + tl.sum(pooled2 * pooled2, 1)
              + tl.sum(pooled3 * pooled3, 1))
    rstd = tl.rsqrt(square / 128 + EPS)[:, None]
    a0 = (pooled0 * rstd * tl.load(NormWeight + col)).to(tl.bfloat16)
    a1 = (pooled1 * rstd * tl.load(NormWeight + 32 + col)).to(tl.bfloat16)
    even = (pooled2 * rstd * tl.load(NormWeight + 64 + 2 * col)).to(tl.bfloat16)
    odd = (pooled3 * rstd * tl.load(NormWeight + 65 + 2 * col)).to(tl.bfloat16)
    frequency = _rope_frequency(Pos, Inv, slot64, live, POS_PLANE, POS_STRIDE, THREE, INTERLEAVED, S0, S1, S2)
    q0, q1, q2, q3, scale = _rotate_fwht_quantize(a0.to(tl.float32), a1.to(tl.float32), even.to(tl.float32),
                                                  odd.to(tl.float32), frequency, BM)
    group = tl.load(Groups + slot64, live, 0).to(tl.int64)
    owner = tl.load(Owners + slot64, live, 0).to(tl.int64)
    column = tl.minimum(tl.maximum(group // PAGE, 0), TABLE_COLS - 1)
    block = tl.load(Table + owner * TABLE_ROW + column, live, 0).to(tl.int64)
    base = block * CACHE_BLOCK
    page_row = group % PAGE
    _store_quant(Cache, base + page_row * 128, q0, q1, q2, q3, live)
    tl.store(CacheWords + (base + PAGE * 128 + page_row * 4) // 4, _encoded_scale(scale, MX), live)
# ---- end of the vLLM kernels -------------------------------------------------------------------------------------


@triton.jit
def _div(A, B, O, n, BS: tl.constexpr):  # Triton's fp32 `/` (div.full), for the torch port
    i = tl.program_id(0) * BS + tl.arange(0, BS)
    k = i < n
    tl.store(O + i, tl.load(A + i, k, 1.0) / tl.load(B + i, k, 1.0), k)


ROPE = dict(POS_PLANE=0, POS_STRIDE=1, THREE=False, INTERLEAVED=True, S0=0, S1=0, S2=0)


def tri_pool(proj, ape, kn, pos, inv):
    """vLLM's pooling kernel: proj [G, 4, 256] fp32, pos [G] (group's first position) → bytes [G, 128], scales [G]."""
    G = proj.shape[0]
    nb = (G + 63) // 64
    cache = torch.zeros(nb, 64 * 132, dtype=torch.uint8, device=dev)
    table = torch.arange(nb, dtype=torch.int32, device=dev)[None]
    groups = torch.arange(G, dtype=torch.int64, device=dev)
    _pool_quantize_write_kernel[(triton.cdiv(G, 16),)](
        proj.contiguous(), ape.contiguous(), kn, pos.to(torch.int64).contiguous(), inv, Cache=cache,
        CacheWords=cache.view(torch.int32), Table=table, Owners=torch.zeros(G, dtype=torch.int32, device=dev),
        Groups=groups, Active=torch.ones(G, dtype=torch.bool, device=dev), slots=G, CACHE_BLOCK=cache.stride(0),
        TABLE_ROW=table.stride(0), TABLE_COLS=nb, R=4, PAGE=64, EPS=1e-5, MX=False, BM=16, enable_fp_fusion=False,
        **ROPE)
    keys = cache[:, :8192].reshape(nb * 64, 128)[:G]
    sc = cache[:, 8192:].contiguous().view(torch.float32).reshape(-1)[:G]
    return keys, sc


def tri_query(qi, hw, pos, inv):
    T = qi.shape[0]
    quant = torch.empty(T, 32, 128, dtype=torch.uint8, device=dev)
    wts = torch.empty(T, 32, dtype=torch.float32, device=dev)
    _quantize_query_kernel[(triton.cdiv(T * 32, 16),)](
        qi.contiguous(), hw.contiguous(), pos.to(torch.int64).contiguous(), inv, Quant=quant, Weights=wts, tokens=T,
        QUERY_TOKEN=16 * 128, HEAD_WEIGHT_TOKEN=16, HEADS=16, PADDED_HEADS=32, WEIGHT_SCALE=16 ** -0.5 * 128 ** -0.5,
        BM=16, enable_fp_fusion=False, **ROPE)
    return quant[:, :16].contiguous(), wts[:, :16].contiguous()


# ---- torch port (vLLM's math; the engine's fixed orders where vLLM's are not observable) --------------------------
F32MIN = 1.1754943508222875e-38
HAD = 0.08838834764831845


def tdiv(x, y):
    x, y = torch.broadcast_tensors(x.float(), y.float())
    x, y = x.contiguous(), y.contiguous()
    o = torch.empty_like(x)
    n = x.numel()
    _div[(triton.cdiv(n, 1024),)](x, y, o, n, BS=1024)
    return o


def fma(acc, x, w):  # fp32 fma(x, w, acc): the product is exact in fp64, one rounding of the sum
    return (acc.double() + x.double() * w.double()).float()


def bfr(x):
    return x.bfloat16().float()


def exp_ftz(x):
    r = torch.exp(x)
    return torch.where(r < F32MIN, torch.zeros_like(r), r)


def ref_proj(x, wcat):
    """y [M, 144]: per output Σ_{s<32} (fma chain over k ∈ [96s, 96s + 96) from 0), segment sums in order."""
    out = []
    for r0 in range(0, x.shape[0], 1024):
        xs = x[r0:r0 + 1024].float().view(-1, 32, 96)
        ws = wcat.float().view(144, 32, 96)
        p = torch.zeros(xs.shape[0], 144, 32, device=dev)
        for i in range(96):
            p = fma(p, xs[:, None, :, i], ws[None, :, :, i])
        t = torch.zeros(xs.shape[0], 144, device=dev)
        for s in range(32):
            t = t + p[..., s]
        out.append(t)
    return torch.cat(out)


def ref_epi(y, tkn):
    v = bfr(y[:, :128])
    q = v.view(-1, 32, 4)
    ss = q[..., 0] * q[..., 0]
    for i in range(1, 4):
        ss = ss + q[..., i] * q[..., i]
    ln = torch.arange(32, device=dev)
    for o in (16, 8, 4, 2, 1):
        ss = ss + ss[:, ln ^ o]
    rs = torch.rsqrt(ss[:, :1] * 0.0078125 + 1e-5)
    return ((v * rs) * tkn.float()).bfloat16(), y[:, 128:].bfloat16()


def ref_rfq(v, pos, inv):
    """v [N, 128] fp32 (bf16 values), pos [N] → e4m3 bytes [N, 128], scales [N]."""
    f = pos.float()[:, None] * inv[None]
    c, s = torch.cos(f), torch.sin(f)
    ev, od = v[:, 64::2], v[:, 65::2]
    r0 = bfr(ev * c + (-od) * s)
    r1 = bfr(od * c + ev * s)
    y = exl3_ref.fwht(torch.cat([v[:, :64], r0, r1], 1)) * HAD
    ratio = torch.clamp_min(y.abs().amax(1), 1e-4) / 448.0
    scale = torch.exp2(torch.ceil(torch.log2(ratio)))
    q = torch.clamp(y * tdiv(torch.ones_like(scale), scale)[:, None], -448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(torch.uint8), scale


def ref_pool_proj(raw, wv, wg):
    W = torch.cat([wv, wg])
    acc = torch.zeros(raw.shape[0], 4, 256, device=dev)
    for k in range(128):
        acc = fma(acc, raw[:, :, k, None], W[None, None, :, k])
    return acc


def tri_sum(x):  # Triton's tl.sum over 32 lanes: quads in order, then xor 4, 2, 1 over the 8 quads
    q = x.view(-1, 8, 4)
    t = ((q[..., 0] + q[..., 1]) + q[..., 2]) + q[..., 3]
    i = torch.arange(8, device=dev)
    for o in (4, 2, 1):
        t = t + t[:, i ^ o]
    return t[:, 0]


BLOCKS = [torch.arange(0, 32), torch.arange(32, 64), torch.arange(64, 128, 2), torch.arange(65, 128, 2)]


def ref_pool(P, ape, kn, pos, inv):
    V, Gt = P[..., :128], P[..., 128:]
    av = Gt + ape[None]
    peak = torch.full_like(av[:, 0], float("-inf"))
    for r in range(4):
        peak = torch.maximum(peak, av[:, r])
    tot = torch.zeros_like(peak)
    for r in range(4):
        tot = tot + exp_ftz(av[:, r] - peak)
    pl = torch.zeros_like(peak)
    for r in range(4):
        pl = pl + V[:, r] * tdiv(exp_ftz(av[:, r] - peak), tot)
    sq = None
    for b in BLOCKS:
        x = pl[:, b.to(dev)]
        s = tri_sum(x * x)
        sq = s if sq is None else sq + s
    rstd = torch.rsqrt(tdiv(sq, torch.full_like(sq, 128.0)) + 1e-5)
    return ref_rfq(bfr((pl * rstd[:, None]) * kn[None]), pos, inv)


WS = torch.tensor(16 ** -0.5 * 128 ** -0.5, dtype=torch.float32, device=dev)


def ref_query(qi, hw, pos, inv):
    T = qi.shape[0]
    q8, sc = ref_rfq(qi.float().view(T * 16, 128), pos.repeat_interleave(16), inv)
    return q8.view(T, 16, 128), (hw.float() * WS) * sc.view(T, 16)


def e4m3(b):
    return b.view(torch.float8_e4m3fn).float()


def ref_scores(q8, wq, k8, sk):
    """exact dots (fp64: every partial sum is an integer multiple of 2^-18 below 2^53) → fp32; then the engine's head
    order: pairs (h, h+8), xor g^1, g^2, g^4; × s_g. Also Σ_h |w_h| Σ_k |q·k| · s_g for the tolerance."""
    d = torch.einsum("rhk,gk->rhg", e4m3(q8).double(), e4m3(k8).double()).float()
    r = d.clamp_min(0)
    Pp = wq[:, :8, None] * r[:, :8] + wq[:, 8:, None] * r[:, 8:]
    i = torch.arange(8, device=dev)
    for o in (1, 2, 4):
        Pp = Pp + Pp[:, i ^ o]
    dabs = torch.einsum("rhk,gk->rhg", e4m3(q8).double().abs(), e4m3(k8).double().abs()).float()
    absum = (wq.abs()[:, :, None] * dabs).sum(1) * sk[None]  # Σ_h |w_h| Σ_k |q·k| s: the scale of fp32 rounding
    return Pp[:, 0] * sk[None], absum


def ref_select(L, U, p):
    """torch top-min(511, U) of L[:U] (stable descending: equal scores keep the lower group) → the 2048-entry list."""
    out = torch.full((2048,), -1, dtype=torch.int32, device=dev)
    K = min(511, U)
    if K:
        top = torch.sort(L[:U], descending=True, stable=True).indices[:K]
        g = torch.sort(top).values.int()
        out[:4 * K] = (4 * g[:, None] + torch.arange(4, device=dev)[None]).reshape(-1)
    tail = torch.arange(4 * U, p + 1, device=dev, dtype=torch.int32)
    out[4 * K:4 * K + tail.numel()] = tail
    return out


# ---- weights ----------------------------------------------------------------------------------------------------
wm = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(a.model, wm[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name).to(dev)


ix = f"model.layers.{a.layer}.self_attn.compressed_indexer."
tk, hwp = get(ix + "token_key_projection.weight"), get(ix + "head_weight_projection.weight")
tkn, kn = get(ix + "token_key_norm.weight"), get(ix + "key_norm.weight")
wv, wg, ape = get(ix + "key_value_projection.weight"), get(ix + "key_gate_projection.weight"), get(ix + "intra_group_ape")
qp = {k: get(ix + "query_projection." + k) for k in ("trellis", "suh", "svh")}
qp["wp"] = exl3_ref.wprime(qp["trellis"])
in_ln = get(f"model.layers.{a.layer}.input_layernorm.weight").float()
qa_ln = get(f"model.layers.{a.layer}.self_attn.q_a_layernorm.weight").float()
assert tk.dtype == torch.float16 and wv.dtype == torch.float32 and kn.dtype == torch.float32
wcat = torch.cat([tk, hwp])

inv = m.rope_inv(1e7)
inv_ref = 10000000.0 ** (-torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64)
proj_t, poolw, proj_nk = m.pack(tk, hwp, wv, wg)
assert bool((proj_nk == wcat).all())
W = [proj_t, tkn, poolw, ape, kn, inv, proj_nk]


def rows_x(n):
    return (torch.randn(n, 3072, device=dev) * in_ln).bfloat16()


def rows_qi(n):
    cq = (torch.randn(n, 1024, device=dev) * qa_ln).bfloat16()
    return exl3_ref.linear(cq, qp).bfloat16().view(n, 16, 128)


def seqs_t(rows):  # [(slot, pos0, row0, n)]
    return torch.tensor(rows, dtype=torch.int32, device=dev)


def new_cache(nrank, rank, groups):
    U = idx_lg(groups, rank, nrank)
    pages = max(1, (U + 63) // 64)
    return dict(pool=torch.zeros(1, pages, 64 * 132, dtype=torch.uint8, device=dev),
                tail=torch.zeros(1, 16, 128, dtype=torch.bfloat16, device=dev), rank=rank, nrank=nrank)


def idx_lg(U, rank, nrank):  # idx_local_groups
    P, rem = U >> 6, U & 63
    return 64 * ((P - rank + nrank - 1) // nrank if P > rank else 0) + (rem if P % nrank == rank else 0)


def idx_ld(p_last):  # idx_score_ld for rank 0 of 2
    return (max(1, idx_lg((p_last) // 4, 0, 2)) + 127) // 128 * 128


def local(g, nrank):
    return (((g >> 6) // nrank) << 6) | (g & 63)


def cache_keys(c, gs):
    """bytes [n, 128], scales [n] of global groups gs (all on this cache's rank)."""
    lg = local(gs, c["nrank"])
    pg = c["pool"][0]
    keys = pg[lg >> 6].view(-1, 8448)[:, :8192].reshape(-1, 64, 128)[torch.arange(len(gs), device=dev), lg & 63]
    sc = pg[lg >> 6][:, 8192:].contiguous().view(torch.float32)[torch.arange(len(gs), device=dev), lg & 63]
    return keys, sc


def run_select(c, q8, wq, seqs, max_pos):
    M = q8.shape[0]
    cand = torch.empty(M, 512, 2, dtype=torch.int32, device=dev)
    ws = torch.empty(m.ws_bytes(M, max_pos, c["nrank"]), dtype=torch.uint8, device=dev)
    m.select(q8, wq, seqs, max_pos, c["pool"], c["tail"], c["rank"], c["nrank"], cand, ws)
    return cand


def run_merge(cands, seqs):
    cand = torch.stack(cands)
    idx = torch.empty(cand.shape[1], 2048, dtype=torch.int32, device=dev)
    m.merge(cand, seqs, idx)
    return idx


def select_all(caches, q8, wq, seqs, max_pos):
    one = run_merge([run_select(caches[0], q8, wq, seqs, max_pos)], seqs)
    two = run_merge([run_select(caches[1], q8, wq, seqs, max_pos), run_select(caches[2], q8, wq, seqs, max_pos)], seqs)
    return one, two


if not a.only_time:
    print(f"[idx] layer {a.layer}: token_key {tuple(tk.shape)} {tk.dtype}, pooling {wv.dtype}, key_norm {kn.dtype}")
    same("RoPE inverse frequencies vs torch θ ** (−arange/64)", inv, inv_ref)
    # ---- the token stream through the steps --------------------------------------------------------------------
    C0 = a.ctx
    N = C0 + 12
    X, QX = rows_x(N), rows_qi(N)
    Y, QY = rows_x(N), rows_qi(N)
    L_rb = C0 + 6  # the rolled-back verify: X below this position, Y from it
    steps = [(p, min(4096, C0 - p), X, QX) for p in range(0, C0, 4096)]
    steps += [(C0, 1, X, QX), (C0 + 1, 1, X, QX), (C0 + 2, 1, X, QX), (C0 + 3, 6, X, QX), (L_rb, 6, Y, QY)]
    caches = [new_cache(1, 0, N // 4), new_cache(2, 0, N // 4), new_cache(2, 1, N // 4)]
    kt_bad = q_bad = tq_bad = sel_bad = split_bad = 0
    sc_stats = []
    for (p0, n, S, QS) in steps:
        x, qi = S[p0:p0 + n], QS[p0:p0 + n]
        seqs = seqs_t([(0, p0, 0, n)])
        pos = torch.arange(p0, p0 + n, device=dev)
        kt, hw, y = m.proj(x, W)
        kt_r, hw_r = ref_epi(ref_proj(x, wcat), tkn)
        kt_bad += int((kt.view(torch.int16) != kt_r.view(torch.int16)).sum() + (hw.view(torch.int16) != hw_r.view(torch.int16)).sum())
        for c in caches:
            m.pool(kt, seqs, W, c["pool"], c["tail"], c["rank"], c["nrank"])
        q8, wq = m.query(qi, hw, seqs, W)
        q8r, wqr = ref_query(qi, hw, pos, inv)
        q8t, wqt = tri_query(qi, hw, pos, inv)
        q_bad += int((q8 != q8r).sum() + (wq.view(torch.int32) != wqr.view(torch.int32)).sum())
        tq_bad += int((q8 != q8t).sum() + (wq.view(torch.int32) != wqt.view(torch.int32)).sum())
        max_pos = p0 + n - 1
        one, two = select_all(caches, q8, wq, seqs, max_pos)
        split_bad += int((one != two).sum())
        # scores + selection of a sample of rows (the step's last 48, all of a decode/verify step)
        rs = list(range(max(0, n - 48), n))
        U = (p0 + n) // 4
        gs = torch.arange(U, device=dev)
        k8, sk = cache_keys(caches[0], gs)
        L = m.score(q8, wq, seqs, 0, n, max_pos, caches[0]["pool"], caches[0]["tail"], 0, 1)
        Lr, ab = ref_scores(q8[rs], wq[rs], k8, sk)
        for j, r in enumerate(rs):
            Ur = (p0 + r) // 4
            if Ur == 0:
                continue
            e, f = L[r, :Ur], Lr[j, :Ur]
            sc_stats.append(((e - f).abs() / ab[j, :Ur].clamp_min(1e-30)).max().item())
            sc_stats.append(-float((e.view(torch.int32) != f.view(torch.int32)).sum()) / Ur)
            sel_bad += int((one[r] != ref_select(e, Ur, p0 + r)).sum())
        print(f"[idx] step pos {p0}+{n}: k̃/hw {kt_bad}, query vs port {q_bad}, vs Triton {tq_bad}, "
              f"selection vs torch top-k {sel_bad}, split vs one rank {split_bad} differing")
    if kt_bad:
        FAIL.append("k̃ / hw")
    if q_bad or tq_bad:
        FAIL.append("query RFQ")
    if sel_bad:
        FAIL.append("selection")
    if split_bad:
        FAIL.append("split + merge")
    rel = max(v for v in sc_stats[0::2])
    bitf = -sum(v for v in sc_stats[1::2]) / len(sc_stats[1::2])
    print(f"[idx] scores vs exact dots: max |Δ| / Σ|terms| = {rel:.2e} (fp32 order: Σ|w·q·k|·s, < 1e-6), "
          f"{100 * (1 - bitf):.3f}% bitwise")
    if rel > 1e-6:
        FAIL.append("scores")
    # ---- pooled keys of every committed group --------------------------------------------------------------------
    Xc = torch.cat([X[:L_rb], Y[L_rb:N]])
    U = N // 4
    ktc, _ = ref_epi(ref_proj(Xc, wcat), tkn)
    raw = ktc.float().view(U, 4, 128)
    P = ref_pool_proj(raw, wv, wg)
    gpos = 4 * torch.arange(U, device=dev)
    kr, sr = ref_pool(P, ape, kn, gpos, inv)
    kt3, st3 = tri_pool(P, ape, kn, gpos, inv)
    gs = torch.arange(U, device=dev)
    ke, se = cache_keys(caches[0], gs)
    same(f"pooled keys ({U} groups, rollback included) vs torch port", torch.cat([ke.view(-1), se.view(torch.uint8)]),
         torch.cat([kr.reshape(-1), sr.view(torch.uint8)]))
    same("pooled keys: torch port vs vLLM Triton kernel", torch.cat([kr.reshape(-1), sr.view(torch.uint8)]),
         torch.cat([kt3.reshape(-1), st3.view(torch.uint8)]))
    own = (gs >> 6) & 1
    k0, s0 = cache_keys(caches[1], gs[own == 0])
    k1, s1 = cache_keys(caches[2], gs[own == 1])
    same("split caches' pooled keys vs one-rank cache", torch.cat([k0.view(-1), k1.view(-1), s0.view(torch.uint8), s1.view(torch.uint8)]),
         torch.cat([ke[own == 0].view(-1), ke[own == 1].view(-1), se[own == 0].view(torch.uint8), se[own == 1].view(torch.uint8)]))
    print(f"[idx] k̃ / hw vs torch port: {'OK bitwise' if not kt_bad else f'FAIL {kt_bad}'}; query q8 + wq vs torch port "
          f"{'OK bitwise' if not q_bad else f'FAIL {q_bad}'}, vs vLLM Triton {'OK bitwise' if not tq_bad else f'FAIL {tq_bad}'}")

    # ---- ties: a row whose head weights are 0 (every score 0) and one with 4 of 16 heads -------------------------
    p0, n = L_rb, 6
    seqs = seqs_t([(0, p0, 0, n)])
    _, hw, _ = m.proj(Y[p0:p0 + n], W)
    q8, wq = m.query(QY[p0:p0 + n], hw, seqs, W)
    wq = wq.clone()
    wq[0] = 0
    wq[1, 4:] = 0
    one, two = select_all(caches, q8, wq, seqs, p0 + n - 1)
    L = m.score(q8, wq, seqs, 0, n, p0 + n - 1, caches[0]["pool"], caches[0]["tail"], 0, 1)
    tie_ok = all(bool((one[r] == ref_select(L[r, :(p0 + r) // 4], (p0 + r) // 4, p0 + r)).all()) for r in range(2))
    zeros1 = int((L[1, :(p0 + 1) // 4] == 0).sum())
    print(f"[idx] ties (row 0 all scores 0 → groups 0…510; row 1 {zeros1} zero scores): torch top-k "
          f"{'OK' if tie_ok else 'FAIL'}, split vs one rank {'OK bitwise' if bool((one == two).all()) else 'FAIL'}, "
          f"row 0 = 0…2043 {'OK' if bool((one[0, :2044] == torch.arange(2044, device=dev)).all()) else 'FAIL'}")
    if not tie_ok or not bool((one == two).all()):
        FAIL.append("ties")

    # ---- batch invariance -----------------------------------------------------------------------------------------
    Xb = Xc[N - 4096:N]
    kA, hA, _ = m.proj(Xb, W)                 # prefill kernel
    kB = torch.cat([m.proj(Xb[i:i + 1], W)[0] for i in range(4090, 4096)])   # decode kernel, M = 1
    kC, _, _ = m.proj(Xb[4090:], W)           # decode kernel, M = 6
    same("k̃: M=1 / M=6 (decode kernel) vs M=4096 (prefill kernel)", torch.cat([kB, kC]), torch.cat([kA[4090:], kA[4090:]]))
    # selection: rows alone vs a mixed batch (6 verify rows, 1 decode row, 300 prefill-tile rows; one slot)
    rows = [(0, L_rb, 6), (0, 8000, 1), (0, 9000, 300)]
    seqs, x, qi, r0 = [], [], [], 0
    for (sl, p, n) in rows:
        seqs.append((sl, p, r0, n))
        x.append(Xc[p:p + n])
        qi.append(torch.cat([QX[:L_rb], QY[L_rb:N]])[p:p + n])
        r0 += n
    seqs, x, qi = seqs_t(seqs), torch.cat(x), torch.cat(qi)
    _, hw, _ = m.proj(x, W)
    q8, wq = m.query(qi, hw, seqs, W)
    one, two = select_all(caches, q8, wq, seqs, N - 1)
    alone = []
    for i in list(range(7)) + [7, 150, 306]:
        sj = 0 if i < 6 else (1 if i == 6 else 2)
        p = int(seqs[sj, 1]) + i - int(seqs[sj, 2])
        sq = seqs_t([(0, p, 0, 1)])
        q1, w1 = m.query(qi[i:i + 1], hw[i:i + 1], sq, W)
        same_q = bool((q1 == q8[i:i + 1]).all() and (w1.view(torch.int32) == wq[i:i + 1].view(torch.int32)).all())
        o1, t1 = select_all(caches, q1, w1, sq, N - 1)
        alone.append(same_q and bool((o1[0] == one[i]).all() and (t1[0] == two[i]).all()))
    print(f"[idx] batch invariance: query + selection of 10 rows alone vs in a mixed 307-row batch "
          f"(verify · decode · prefill tile): {'OK bitwise' if all(alone) else 'FAIL'}; split vs one rank "
          f"{'OK bitwise' if bool((one == two).all()) else 'FAIL'}")
    if not all(alone) or not bool((one == two).all()):
        FAIL.append("batch invariance")

# ---- P2114 idx_pf_sel: scores (keys-as-A kernel) and the sampled-bound selection vs the base, bitwise ---------------
def fill_random(pool, n_local):
    pg = pool[0]
    keys = torch.randint(0, 0x7F, (pg.shape[0], 8192), dtype=torch.uint8, device=dev)
    keys |= (torch.randint(0, 2, keys.shape, device=dev, dtype=torch.uint8) << 7)
    pg[:, :8192] = keys
    sc = torch.exp2(torch.randint(-12, -6, (pg.shape[0], 64), device=dev).float())
    pg[:, 8192:] = sc.view(torch.uint8).view(pg.shape[0], 256)


def p330_check(c, q8, wq, seqs, max_pos, label, ws_rows=None):
    """base vs P2114 / P2116 on one cache: scores of every row (idx_score vs the keys-as-A kernel), candidate lists (base,
    P2114, P2116, P2114 at sample stride 32); the P2114 path forced from 2048 local groups."""
    M = q8.shape[0]
    ldl = ((max(1, idx_lg(max_pos // 4, c["rank"], c["nrank"])) + 127) // 128) * 128
    L0 = torch.full((M, ldl), float("nan"), device=dev)
    L1 = torch.full((M, ldl), float("nan"), device=dev)
    m.score_into(q8, wq, seqs, 0, M, max_pos, c["pool"], c["tail"], c["rank"], c["nrank"], L0)
    m.score2_into(q8, wq, seqs, 0, M, max_pos, c["pool"], c["tail"], c["rank"], c["nrank"], L1)
    ok = True
    ok &= same(f"P2114 {label}: scores, keys-as-A kernel vs base ({M} rows)", torch.nan_to_num(L1, nan=7.0),
               torch.nan_to_num(L0, nan=7.0))
    wsb = m.ws_bytes(ws_rows or M, max_pos, c["nrank"])
    ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
    out = []
    for on in (False, True, 2, 3):
        m.set_patch("idx_pf_sel", on is True or on == 3)
        m.set_patch("idx_score_pf", on == 2)
        m.p330_st(32 if on == 3 else 0, 0, 2048)  # the path from 2048 groups (the cases below); 3: stride 32
        cand = torch.full((M, 512, 2), -7, dtype=torch.int32, device=dev)
        m.select(q8, wq, seqs, max_pos, c["pool"], c["tail"], c["rank"], c["nrank"], cand, ws)
        out.append(cand)
    m.set_patch("idx_pf_sel", False)
    m.set_patch("idx_score_pf", False)
    ok &= same(f"P2114 {label}: candidate lists vs base", out[1], out[0])
    ok &= same(f"P2116 {label}: candidate lists vs base", out[2], out[0])
    ok &= same(f"P2114 {label}: candidate lists at sample stride 32 vs base", out[3], out[0])
    # P2117 idx_score3: the same kernel's leaner epilogue — scores, and the three selection paths that use it
    m.set_patch("idx_score3", True)
    L2 = torch.full((M, ldl), float("nan"), device=dev)
    m.score2_into(q8, wq, seqs, 0, M, max_pos, c["pool"], c["tail"], c["rank"], c["nrank"], L2)
    ok &= same(f"P2117 {label}: scores vs base", torch.nan_to_num(L2, nan=7.0), torch.nan_to_num(L0, nan=7.0))
    for on, tag in ((True, "P2114 + P2117"), (2, "P2116 + P2117"), (3, "P2114 + P2117 at stride 32")):
        m.set_patch("idx_pf_sel", on is True or on == 3)
        m.set_patch("idx_score_pf", on == 2)
        m.p330_st(32 if on == 3 else 0, 0, 2048)
        cand = torch.full((M, 512, 2), -7, dtype=torch.int32, device=dev)
        m.select(q8, wq, seqs, max_pos, c["pool"], c["tail"], c["rank"], c["nrank"], cand, ws)
        ok &= same(f"{tag} {label}: candidate lists vs base", cand, out[0])
    m.set_patch("idx_score3", False)
    m.set_patch("idx_pf_sel", False)
    m.set_patch("idx_score_pf", False)
    m.p330_st(0, 0, 0)
    return ok


if not a.no_p330:
    # P2115 idx_proj_pf: the prefill projection vs the base (k̃, hw and the fp32 y), M = 17 … 4096
    for Mp in (17, 65, 300, 4096):
        xp = rows_x(Mp)
        m.set_patch("idx_proj_pf", False)
        b = m.proj(xp, W)
        m.set_patch("idx_proj_pf", True)
        t = m.proj(xp, W)
        m.set_patch("idx_proj_pf", False)
        same(f"P2115 proj M={Mp}: y, k̃, hw vs base", torch.cat([t[2].view(-1).view(torch.uint8), t[0].view(-1).view(torch.uint8),
             t[1].view(-1).view(torch.uint8)]), torch.cat([b[2].view(-1).view(torch.uint8), b[0].view(-1).view(torch.uint8),
             b[1].view(-1).view(torch.uint8)]))
    # real keys: the one-rank cache of the stream above (3003 groups), a 300-row prefill tile + 6 rows with ties
    if not a.only_time:
        p0, n = N - 306, 306
        sq = seqs_t([(0, p0, 0, n)])
        _, hw, _ = m.proj(Xc[p0:p0 + n], W)
        q8, wq = m.query(torch.cat([QX[:L_rb], QY[L_rb:N]])[p0:p0 + n], hw, sq, W)
        wq = wq.clone()
        wq[:3] = 0
        wq[3:6, 4:] = 0
        p330_check(caches[0], q8, wq, sq, N - 1, "real keys, one rank, 306 rows at 11.7K")
    # random keys in VMM caches, both ranks: 4096-row chunks at 20K / 128K (ties in the first rows), 2 sequences
    for ctx, M in ((20480, 4096), (131072, 4096), (524288, 512)):
        p_last = ctx + M - 1
        U = (p_last + 1) // 4
        rows = []
        x, qi = rows_x(M), (torch.randn(M, 16, 128, device=dev) * 0.5).bfloat16()
        sq = seqs_t([(0, ctx, 0, M)])
        _, hw, _ = m.proj(x, W)
        q8, wq = m.query(qi, hw, sq, W)
        wq = wq.clone()
        wq[:8] = 0
        wq[8:16, 2:] = 0
        for rk in range(2):
            ul = idx_lg(U + 1, rk, 2)
            pl = m.vmm_pool(1, (ul + 63) // 64 + 1)
            fill_random(pl, ul)
            c = dict(pool=pl, tail=torch.zeros(1, 16, 128, dtype=torch.bfloat16, device=dev), rank=rk, nrank=2)
            p330_check(c, q8, wq, sq, p_last, f"rank {rk}, {M} rows at {ctx // 1024}K", ws_rows=min(M, 1024))
            del c, pl
            m.vmm_free()
    # two sequences in one batch (slots 0, 1 of one pool), both ranks
    M1, M2, ctx = 1500, 700, 65536
    pl = torch.empty(2, (idx_lg((ctx + M1) // 4 + 1, 0, 2) + 63) // 64 + 1, 64 * 132, dtype=torch.uint8, device=dev)
    fill_random(pl[0:1], 0)
    fill_random(pl[1:2], 0)
    sq = seqs_t([(0, ctx, 0, M1), (1, ctx // 2, M1, M2)])
    x, qi = rows_x(M1 + M2), (torch.randn(M1 + M2, 16, 128, device=dev) * 0.5).bfloat16()
    _, hw, _ = m.proj(x, W)
    q8, wq = m.query(qi, hw, sq, W)
    for rk in range(2):
        c = dict(pool=pl, tail=torch.zeros(2, 16, 128, dtype=torch.bfloat16, device=dev), rank=rk, nrank=2)
        p330_check(c, q8, wq, sq, ctx + M1 - 1, f"rank {rk}, 2 sequences ({M1} + {M2} rows)")
    del pl

# ---- timing ----------------------------------------------------------------------------------------------------
if not a.no_time:
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    big = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    big2 = torch.empty_like(big)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ts = []
    for _ in range(5):
        ev[0].record()
        big2.copy_(big)
        ev[1].record()
        torch.cuda.synchronize()
        ts.append(ev[0].elapsed_time(ev[1]))
    bw = 2 * big.numel() / statistics.median(ts) / 1e6  # GB/s (read + write)
    del big, big2
    print(f"[idx] stream copy {bw:.0f} GB/s (read + write) — the floor below uses it")

    def timed(name, M, p_last, ctx_groups, patch=False):
        """rank 0's chain for M rows ending at p_last (one sequence), keys of rank 0 / rank 1 in VMM caches."""
        U = (p_last + 1) // 4
        c = []
        for rk in range(2):
            ul = idx_lg(U + 1, rk, 2)
            pl = m.vmm_pool(1, (ul + 63) // 64 + 1)
            fill_random(pl, ul)
            c.append(dict(pool=pl, tail=torch.zeros(1, 16, 128, dtype=torch.bfloat16, device=dev), rank=rk, nrank=2))
        p0 = p_last - M + 1
        seqs = seqs_t([(0, p0, 0, M)])
        x, qi = rows_x(M), (torch.randn(M, 16, 128, device=dev) * 0.5).bfloat16()
        # the engine's workspace: min(256 rows at 1M, 512 MiB), ≥ one row (model.cc iws_bytes_)
        wsb = max(m.ws_bytes(1, max(p_last, 1048575), 2), min(m.ws_bytes(256, 1048575, 2), 512 << 20))
        if a.ws_mb:
            wsb = a.ws_mb << 20
        ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
        cand = torch.empty(2, M, 512, 2, dtype=torch.int32, device=dev)
        idx = torch.empty(M, 2048, dtype=torch.int32, device=dev)
        _, hw, _ = m.proj(x, W)
        q8, wq = m.query(qi, hw, seqs, W)
        m.set_patch("idx_pf_sel", patch == 2)
        m.set_patch("idx_score_pf", patch >= 1)
        m.set_patch("idx_proj_pf", patch >= 1)
        m.select(q8, wq, seqs, p_last, c[1]["pool"], c[1]["tail"], 1, 2, cand[1], ws)  # the peer's list (untimed)
        e = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
        res = {k: [] for k in ("proj", "pool", "query", "score", "select", "merge", "total")}
        for it in range(a.runs + 2):
            flush.zero_()
            e[0].record()
            kt, hw, _ = m.proj(x, W)
            e[1].record()
            m.pool(kt, seqs, W, c[0]["pool"], c[0]["tail"], 0, 2)
            e[2].record()
            q8, wq = m.query(qi, hw, seqs, W)
            e[3].record()
            m.select(q8, wq, seqs, p_last, c[0]["pool"], c[0]["tail"], 0, 2, cand[0], ws)
            e[4].record()
            m.merge(cand, seqs, idx)
            e[5].record()
            torch.cuda.synchronize()
            if it >= 2:
                for k, (i0, i1) in zip(("proj", "pool", "query", "select", "merge"), ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5))):
                    res[k].append(e[i0].elapsed_time(e[i1]))
                res["total"].append(e[0].elapsed_time(e[5]))
        # the score kernel alone (cold)
        Ls = torch.empty(M, idx_ld(p_last), device=dev)
        for it in range(a.runs):
            flush.zero_()
            e[0].record()
            (m.score2_into if patch else m.score_into)(q8, wq, seqs, 0, M, p_last, c[0]["pool"], c[0]["tail"], 0, 2, Ls)
            e[1].record()
            torch.cuda.synchronize()
            res["score"].append(e[0].elapsed_time(e[1]))
        md = {k: statistics.median(v) for k, v in res.items()}
        if patch == 2:
            pr = [m.p330_prof(q8, wq, seqs, p_last, c[0]["pool"], c[0]["tail"], 0, 2, cand[0], ws) for _ in range(3)]
            pr = [statistics.median(v[i] for v in pr) for i in range(5)]
            print(f"[idx]   P2114 stages: sample score {pr[0]:.3f} · T0 {pr[1]:.3f} · main score {pr[2]:.3f} · select "
                  f"{pr[3]:.3f} · (main score keeping nothing {pr[4]:.3f}) ms")
            for stv in (int(v) for v in a.st.split(",") if v):
                for rows in (0,):
                    m.p330_st(stv, rows, 0)
                    pr = [m.p330_prof(q8, wq, seqs, p_last, c[0]["pool"], c[0]["tail"], 0, 2, cand[0], ws) for _ in range(3)]
                    pr = [statistics.median(v[i] for v in pr) for i in range(5)]
                    print(f"[idx]   P2114 st {stv} rows/pass {rows or 'ws'}: sample score {pr[0]:.3f} · T0 {pr[1]:.3f} · "
                          f"main score {pr[2]:.3f} · select {pr[3]:.3f} = {sum(pr[:4]):.3f} ms")
            m.p330_st(0, 0, 0)
        ul = idx_lg(U, 0, 2)
        floor_us = ul * 132 / bw / 1e3
        m.set_patch("idx_pf_sel", False)
        m.set_patch("idx_score_pf", False)
        m.set_patch("idx_proj_pf", False)
        print(f"[idx] {name}{['', ' P2115+P2116', ' P2114+P2115+P2116'][patch]}: {M} row(s) at {p_last + 1} context, rank 0 holds {ul} of {U} groups "
              f"({ul * 132 / 1e6:.2f} MB): total {md['total']:.3f} ms = proj {md['proj']:.3f} · pool {md['pool']:.3f} · "
              f"query {md['query']:.3f} · select {md['select']:.3f} (score alone {md['score']:.3f}) · "
              f"merge {md['merge']:.3f}; bytes floor {floor_us:.1f} µs")
        m.vmm_free()

    if not a.no_dec:
        timed("decode 128K", 1, 131072 - 256 - 1, None)
        timed("decode 1M", 1, 1048576 - 256 - 1, None)
    for k in (int(v) for v in a.pf.split(",") if v):
        for on in (0, 1, 2):
            timed(f"prefill 4096 at {k}K", 4096, 1024 * k + 4096 - 1, None, on)

print(f"[idx] {'ALL OK' if not FAIL else 'FAIL: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
