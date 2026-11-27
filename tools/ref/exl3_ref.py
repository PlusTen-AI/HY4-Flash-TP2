"""EXL3 reference (bit-exact dequantization) for the Hy4 flash checkpoint — torch, CPU or CUDA (integer work is exact on
either). Format and math: docs/model.md "Linear layers (EXL3)". Ported from ExLlamaV3 (dev @ 2d79ab5, MIT, Copyright (c)
2025 Turboderp): exllamav3_ext/quant/{codebook.cuh, exl3_dq.cuh, reconstruct.cu}, modules/quant/exl3_lib/quantize.py
(tensor_core_perm), exllamav3_ext/ngram.cu (ngram_dequant_kernel).

What is canonical here (the engine's kernels must give the same bits):
  - wprime(): the rotated weight W' [in, out] fp16 — exact.
  - ring_rows(): embedding groups / Engram rows, fp16 — exact (fp32 math in the kernel's order, one rounding).
  - rotate_in(): the fp16 MMA operand xh = fp16(H128(x · suh) · 2^-3.5) — exact given x (ascending-stride butterflies).
  - linear(): xh @ W' in fp32, then the output transform; the sum order of the GEMM is not defined here (tolerance).

Run as a script inside the dev image to self-check against a slow per-bit decoder on real tensors:
  python3 tools/ref/exl3_ref.py /models/Hy4-flash-EXL3-4bpw
"""
import torch

MUL1 = 0x83DCD12D
HAD_SCALE = 0.088388347648  # 1/sqrt(128) as the kernels write it (rounds to the same fp32)


def _f16(bits):
    return torch.tensor([bits], dtype=torch.int16).view(torch.float16).float().item()


K_INV, K_BIAS = _f16(0x1EEE), _f16(-0x36CF)  # 0xc931 as int16


def mul1_lut(device="cpu"):
    """All 65536 mul1 codebook values (fp16): h = 1024 + bytesum(s · 0x83DCD12D mod 2^32), v = fp16(h·k_inv + k_bias).
    The fp32 form is exact (≤ 23 significant bits), so it equals the kernel's single __hfma."""
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * MUL1) & 0xFFFFFFFF
    h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    return (h.float() * K_INV + K_BIAS).to(torch.float16)


def tile_perm(device="cpu"):
    """Ring position p (0..255) → row-major element r·16 + c of the 16×16 tile (tensor_core_perm)."""
    perm = [0] * 256
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        rows = (r0, r0 + 1, r0 + 8, r0 + 9)
        for j in range(8):
            perm[t * 8 + j] = rows[j % 4] * 16 + (c0 if j < 4 else c0 + 8)
    return torch.tensor(perm, dtype=torch.int64, device=device)


def tile_k(w16):
    """int16 words per tile → K: 16K for integer K 1..8, 16K + 8 for the half-integer K 1.5 / 2.5 / 3.5 (mul1 only;
    exllamav3 quant/bits_k.cuh)."""
    if w16 % 16 == 0 and 1 <= w16 // 16 <= 8:
        return w16 // 16
    if w16 % 16 == 8 and 1 <= w16 // 16 <= 3:
        return w16 // 16 + 0.5
    raise ValueError(f"trellis width {w16}: not an EXL3 bitrate")


def ring_ends(K, device="cpu"):
    """End bit (exclusive) of ring position p's window, p = 0..255. Integer K: (p+1)·K. Half-integer K = KA + 0.5:
    positions alternate KA and KA + 1 bits, the odd ones carrying the extra bit (exllamav3 frac mask 0xAAAA,
    quant/exl3_dq.cuh dq8_half): E(p) = (p//2)·(2KA + 1) + (KA if p even else 2KA + 1)."""
    p = torch.arange(256, dtype=torch.int64, device=device)
    if K == int(K):
        return (p + 1) * int(K)
    ka = int(K)
    return (p // 2) * (2 * ka + 1) + torch.where(p % 2 == 0, ka, 2 * ka + 1)


def tile_states(words_u32, K):
    """words_u32: [T, 8K] int64 (each the uint32 of two int16 trellis words, little-endian) → states [T, 256] int64.
    The tile is a ring of 256·K bits, MSB-first within each uint32, words in order; state p = the 16 bits ending at bit
    E(p) (ring_ends; (p+1)·K for integer K), mod 256·K."""
    nw, nb = int(8 * K), int(256 * K)
    b0 = (ring_ends(K, words_u32.device) - 16) % nb  # first bit of the 16-bit window (MSB-first stream index)
    i0, off = b0 // 32, b0 % 32
    hi = words_u32[:, i0]
    lo = words_u32[:, (i0 + 1) % nw]
    cat = (hi << 32) | lo                         # 64 bits, stream bit b0 at position 63 - off
    return (cat >> (48 - off)) & 0xFFFF


def wprime(trellis, lut=None, chunk=1 << 16):
    """trellis int16 [in/16, out/16, 16K] (16K + 8 for half-integer K) → W' fp16 [in, out] (bit-exact)."""
    kt, nt, w16 = trellis.shape
    K = tile_k(w16)
    dev = trellis.device
    lut = mul1_lut(dev) if lut is None else lut
    perm = tile_perm(dev)
    u16 = trellis.reshape(kt * nt, w16).to(torch.int64) & 0xFFFF
    out = torch.empty(kt * nt, 256, dtype=torch.float16, device=dev)
    for a in range(0, kt * nt, chunk):
        u = u16[a:a + chunk]
        u32 = u[:, 0::2] | (u[:, 1::2] << 16)
        tile = torch.empty(u.shape[0], 256, dtype=torch.float16, device=dev)
        tile[:, perm] = lut[tile_states(u32, K)]
        out[a:a + chunk] = tile
    # tile (ki, ni) row r = k index, column c = n index
    return out.view(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def fwht(x, n=128):
    """Sylvester (natural order) Walsh–Hadamard over blocks of n of the last dim, fp32, ascending strides 1, 2, … n/2;
    unnormalized (the caller multiplies by HAD_SCALE once, as the kernels do)."""
    shape = x.shape
    x = x.float().reshape(-1, shape[-1] // n, n)
    s = 1
    while s < n:
        x = x.view(*x.shape[:-1], n // (2 * s), 2, s)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-3], n)
        s *= 2
    return x.reshape(shape)


def rotate_in(x, suh):
    """The MMA operand: xh = fp16(H128(fp32(x) · fp32(suh)) · HAD_SCALE), one rounding (x bf16/fp16/fp32 [.., in])."""
    return (fwht(x.float() * suh.float()) * HAD_SCALE).to(torch.float16)


def linear(x, t, out_dtype=torch.float32):
    """One EXL3 linear. t: dict with trellis, suh, svh (and optional bias). y = H128(xh @ W') · HAD_SCALE · svh."""
    wp = t["wp"] if "wp" in t else wprime(t["trellis"])
    xh = rotate_in(x, t["suh"])
    y = xh.float() @ wp.float()
    y = fwht(y) * HAD_SCALE * t["svh"].float()
    if t.get("bias") is not None:
        y = y + t["bias"].float()
    return y.to(out_dtype)


def weight(t):
    """The original-basis weight W [in, out] in fp32 (for inspection, not canonical)."""
    wp = t["wp"] if "wp" in t else wprime(t["trellis"])
    w = fwht(wp.float().t()).t() * HAD_SCALE          # left H over in
    w = fwht(w) * HAD_SCALE                           # right H over out
    return t["suh"].float()[:, None] * w * t["svh"].float()[None, :]


def ring_rows(packed, K, lut=None, aux=None, heads=None, rotate=False):
    """Ring codec rows (ngram_dequant_kernel): packed int16 [U, 1 + dim·K/16] → fp16 [U, dim].
    Engram: aux = head_bias [16, 96], heads = head index per row → v·scale + bias. Embedding: rotate=True,
    aux = signs [12, 256], heads = group index per row → H_dim(v·scale)/√dim · sign."""
    dev = packed.device
    lut = mul1_lut(dev) if lut is None else lut
    U, words = packed.shape
    dim = (words - 1) * 16 // K
    w = packed.to(torch.int64) & 0xFFFF
    scale = packed[:, 0].contiguous().view(torch.float16).float()
    st = w[:, 1:]
    i = torch.arange(dim, dtype=torch.int64, device=dev)
    state = torch.zeros(U, dim, dtype=torch.int64, device=dev)
    for m in range(16):                                # stream bit m of element i: ring position ((i - m/K) mod dim)·K + m%K
        sb = ((i - m // K) % dim) * K + m % K
        state |= ((st[:, sb >> 4] >> (sb & 15)) & 1) << m
    v = lut[state].float() * scale[:, None]
    a = None
    if aux is not None:
        hh = heads if heads is not None else torch.arange(U, device=dev) % aux.shape[0]
        a = aux.float()[hh.long()]
    if rotate:
        s = 1
        while s < dim:                                 # in-place butterfly per stage, exactly as the kernel's smem loop
            lo = v[:, i & ~s]
            hi = v[:, i | s]
            v = torch.where((i & s).bool(), lo - hi, lo + hi)
            s <<= 1
        v = v * (1.0 / torch.sqrt(torch.tensor(float(dim))).item())
        if a is not None:
            v = v * a
    elif a is not None:
        v = v + a
    return v.to(torch.float16)


def embed_rows(trellis, signs, ids, lut=None):
    """Token embedding rows [n, 3072] fp16: 12 groups of 256 per token (1 + 16K words a group; K 6 in sc_4.00bpw),
    rotated."""
    G = signs.shape[0]
    words = trellis.shape[1] // G
    K = (words - 1) * 16 // signs.shape[1]
    packed = trellis[ids.long()].reshape(-1, words)
    heads = torch.arange(G, device=trellis.device).repeat(ids.numel())
    return ring_rows(packed, K, lut, aux=signs, heads=heads, rotate=True).view(ids.numel(), -1)


# ---- self-check against a slow per-bit decoder -------------------------------------------------------------------
def _slow_tile(u16, K, lut):
    """One tile straight from the bit definitions: stream bits MSB-first in little-endian uint32s; position p takes
    D(p) new bits (K, or for K = KA + 0.5: KA + bit p%16 of the mask 0xAAAA, exllamav3 quant/frac.cu), its window the
    16 bits ending at the prefix sum S(p) = D(0) + … + D(p)."""
    bits = []
    for j in range(0, len(u16), 2):
        u32 = (int(u16[j]) & 0xFFFF) | ((int(u16[j + 1]) & 0xFFFF) << 16)
        bits += [(u32 >> (31 - b)) & 1 for b in range(32)]
    n = len(bits)
    assert n == 256 * K
    perm = tile_perm().tolist()
    tile = [0.0] * 256
    end = 0
    for p in range(256):
        end += K if K == int(K) else int(K) + ((0xAAAA >> (p % 16)) & 1)
        end = int(end)
        s = 0
        for b in range(end - 16, end):
            s = (s << 1) | bits[b % n]
        tile[perm[p]] = float(lut[s])
    return tile


if __name__ == "__main__":
    import json
    import os
    import sys
    from safetensors import safe_open
    d = sys.argv[1]
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]

    def get(name, f=None):
        with safe_open(os.path.join(d, f or idx[name]), "pt") as fh:
            return fh.get_tensor(name)

    lut = mul1_lut()
    v = lut.float()
    print(f"[exl3] mul1 lut: {len(set(v.tolist()))} values, range [{v.min():.6g}, {v.max():.6g}], mean {v.mean():.4f}, "
          f"std {v.std():.4f}")
    torch.manual_seed(0)
    for name in ("model.layers.1.mlp.experts.7.gate_proj", "model.layers.3.mlp.shared_experts.up_proj",
                 "model.layers.0.mlp.down_proj", "model.layers.5.self_attn.q_b_proj", "model.layers.5.self_attn.o_proj",
                 "lm_head"):
        tr = get(name + ".trellis")
        K = tile_k(tr.shape[-1])
        wp = wprime(tr if tr.shape[0] * tr.shape[1] <= 1 << 16 else tr[:8, :64].contiguous(), lut)
        kt, nt = (tr.shape[0], tr.shape[1]) if tr.shape[0] * tr.shape[1] <= 1 << 16 else (8, 64)
        bad = 0
        for _ in range(6):
            ki, ni = int(torch.randint(kt, ())), int(torch.randint(nt, ()))
            ref = torch.tensor(_slow_tile(tr[ki, ni].tolist(), K, lut)).view(16, 16)
            got = wp[ki * 16:ki * 16 + 16, ni * 16:ni * 16 + 16].float()
            bad += int((ref != got).sum())
        x = torch.randn(4, tr.shape[0] * 16, dtype=torch.bfloat16)
        t = {"trellis": tr, "suh": get(name + ".suh"), "svh": get(name + ".svh")}
        y = linear(x, t) if tr.shape[0] * tr.shape[1] <= 1 << 16 else None
        yw = (x.float() @ weight(t)) if y is not None else None
        rel = float((y - yw).norm() / yw.norm()) if y is not None else float("nan")
        print(f"[exl3] {name}: K {K} · W' {list(wp.shape)} · slow-decoder mismatches {bad}/1536 · "
              f"linear vs x@W rel {rel:.2e}")
    L = 1
    p = f"model.layers.{L}.engram_layer.multi_head_embedding.embedding."
    rows = get(p + "trellis", "ngram_embedding.safetensors")[:64].contiguous()
    hb = get(p + "head_bias", "ngram_embedding.safetensors")
    r = ring_rows(rows, 8, lut, aux=hb, heads=torch.zeros(64, dtype=torch.int32))
    print(f"[exl3] engram L{L} rows 0..63 (head 0): {list(r.shape)} mean {r.float().mean():.4f} std {r.float().std():.4f}")
    e = embed_rows(get("model.embed_tokens.trellis"), get("model.embed_tokens.signs"), torch.tensor([120000, 1000, 5]))
    print(f"[exl3] embed rows: {list(e.shape)} rms {e.float().pow(2).mean(1).sqrt().tolist()}")
