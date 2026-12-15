# Hy4 flash — what one forward pass computes

The math this engine implements. Numerics follow the official serving stack, vLLM main @ `c58be70`
(`vllm/models/hy_v4_flash/*`, `vllm/models/hy_v4/*`, Apache-2.0), cross-checked against the transformers PR #50903
@ `eb1d5db` (training-aligned) and SGLang @ `69de3ef`. Model: `tencent/Hy4-flash` @ `1e3e400` (weights identical
since `b2498eb`). Weights: `turboderp/Hy4-flash-exl3` branch `sc_4.00bpw` @ `f4b66a8` (EXL3, ExLlamaV3 dev
@ `2d79ab5`, MIT), so every linear's weight is the EXL3 dequantization, not the BF16 original (KLD 0.0143 vs BF16).
Text only: the vision tower and its tokens are not part of this engine. Names in `code` are checkpoint tensor names
under `model.layers.N.` unless said otherwise.

## Shapes

| | |
|---|---|
| hidden H | 3072, residual carried as 4 streams (iHC, `hc_mult` 4, no stream mixing) |
| layers | 42: layer 0 dense FFN, 1–41 MoE. Attention: 12 DSA (0, 1, 5, 9, …, 41) + 30 SWA (the rest) |
| vocab | 120,832 · bos 120000 `<｜hy_start:opensource｜>` · eos 120025 `<｜hy_end:opensource｜>` · pad 120002 |
| MLA (both kinds) | q_lora 1024, kv_lora 512, qk 192 nope + 64 rope, v 256, elementwise output gate, learnable sink |
| DSA | 32 heads, RoPE θ 1e7, IndexPool selection (≤ 2048 tokens: 511 groups of 4 + own group) |
| SWA | 64 heads, RoPE θ 1e4, window 512 (511 previous + current) |
| IndexPool | 16 heads × 128, groups of 4 tokens, gated pooling, FP8 scoring |
| MoE | 512 routed (top 16, sigmoid + bias) in a shared 1536 latent, expert inter 1536, SwiGLU clamp 10; 1 shared expert (inter 1536) on H |
| dense FFN | inter 13824 (layer 0) |
| Engram | layers 1, 11, 21, 31: bigram + trigram hash, 8 heads each × 96, ~165.0M rows per layer |
| draft | DFly2, 5 layers under `model.dfly_layers.*` (block 6 = anchor + 5), below |

Every RMSNorm: `x · rsqrt(mean(x²) + 1e-5) · w` in fp32, one rounding to bf16 (except where noted).

## Linear layers (EXL3)

Each quantized linear `<key>` is a 16×16-tile trellis `trellis` int16 [in/16, out/16, 16K] (K bits per weight,
here 4, 6 or 8), input and output scale vectors `suh` [in], `svh` [out] fp16, and a `mul1` marker (codebook
"mul1"). `kv_a_proj_with_mqa` is padded 576 → 640 output columns (zeros).

```
tile bits:   int16 pairs read as little-endian uint32, MSB-first, a ring of 256·K bits
state s_p:   the 16 bits ending at bit (p+1)·K (mod 256·K), p = 0..255
element:     p = 8t + j → row (t%4)·2 + {0,1,8,9}[j%4], column t/4 + 8·(j≥4)   (tensor_core_perm)
value:       x = s·0x83DCD12D (mod 2^32); h = 1024 + Σ bytes(x); W'[r,c] = fp16(h·0.006767272949 − 10.3828125)
forward:     xh = fp16( H128(x ⊙ suh) )            # 128-blocks of in, H128 = Sylvester / √128, fp32 math
             y  = H128( xh @ W' ) ⊙ svh            # fp16 × fp16 → fp32, then fp32 output transform
```

The weight `W' ` is exact (integer work + one fp16 rounding). The one format-imposed rounding point: the rotated
activation `xh` is fp16 (the decoded weights are fp16 values, so the MMA is f16 × f16). Everything around a linear
keeps the reference's dtypes. Not EXL3 (stored as is; fp16 ones were converted from the bf16 original): `kv_b_proj`
(fp16, absorbed below), router `gate.weight` (fp16) and `e_score_correction_bias` (fp32), indexer
`token_key_projection` / `head_weight_projection` (fp16), pooling `key_value_projection` / `key_gate_projection` /
`key_norm` / `intra_group_ape` (fp32), Engram `key_proj` (the four key projections fused, [12288, 1536]) /
`value_proj` / `head_norm` / `norm_key` / `norm_query` / `branch_scales` (fp16), iHC mixers and sinks (fp32),
norms (bf16). Routed experts are one tensor set per expert (`mlp.experts.E.{gate,up,down}_proj`).

Two tables use a separate ring codec (one fp16 scale word + an LSB-first K-bit ring, same `mul1` value function,
no tile permutation):
- `embed_tokens`: per token 12 groups of 256, K 6; `row = fp16(FWHT256(v·scale) / 16 · signs[g])`.
- Engram table: per row 96 values, K 8, 49 words; `row[i] = fp16(v_i·scale + head_bias[head][i])`.

Bits in this checkpoint: routed experts 4; attention projections, indexer query, shared expert, latent projections 8;
dense FFN and `lm_head` 6; DFly2 attention 8, its MLP (inter 9216), fusion and hidden correction 6.

## iHC (every sublayer: attention and FFN)

Per layer two mixers (`hc_attn_layer.hc_pre`, `hc_mlp_layer.hc_pre`): `hc_fn` [8, 4H] fp32, `hc_base` [8],
`hc_scale` [2]. Residual `R` [T, 4, H] bf16. Layer 0 starts from `R = [e, e, e, e]`.

```
F      = R.flatten (fp32, 12288)
mix    = (F @ hc_fnᵀ) · rsqrt(mean(F²) + 1e-5)
pre_j  = sigmoid(mix_j · scale0 + base_j) + 1e-6                 j = 0..3
post_j = 2 · sigmoid(mix_{4+j} · scale1 + base_{4+j}) + 1e-6
input  = RMSNorm_w(Σ_j pre_j · R_j)     # fp32 sum, not rounded before the norm (vLLM fused); w = input_layernorm / post_attention_layernorm
...    y = sublayer(input)              # bf16, ends in its post norm
R'_j   = bf16(fma(post_j, y, R_j))
```

After layer 41, head contraction (`model.hc_head`: `hc_head_fn` [4, 4H], `hc_head_base` [4], `hc_head_scale` [1]):
`pre_j = sigmoid((F @ fnᵀ)_j · rsqrt(mean(F²)+1e-5) · scale + base_j) + 1e-6`, `h = bf16(Σ_j pre_j R_j)` (rounded
here) → `model.norm` → `lm_head` (fp32 accumulation and fp32 logits: `enable_lm_head_fp32`).

## Engram (layers 1, 11, 21, 31)

Added to all four streams right before that layer's attention pre (after the previous layer's FFN post). The
config's `engram_layer_ids` [2, 12, 22, 32] are 1-based; the hash seeds and prime tables are keyed by those ids.

```
c_s   = token_map[tok_{t−s}], s = 0, 1, 2       # token_map = engram_layer.lookup_table, padded with lookup[pad] up to V
                                                # positions before the sequence start → lookup[pad]
m     = default_rng(10007·id).integers(0, (INT64_MAX // (max(lookup)+1)) // 2, 3) · 2 + 1   (precomputed, int64)
h2    = c0·m0 ^ c1·m1 ;  h3 = h2 ^ c2·m2
row_k = Table[(k < 8 ? h2 % p2[k] : h3 % p3[k−8]) + offset_k]           k = 0..15, p from engram_layer_head_vocab_sizes
token 120002 (pad): no update
X     = concat_k bf16(RMSNorm_{eps32}(row_k) · lookup_per_head_norms.k)  # [T, 1536]; eps32 = 1.19e-7 (fp32 machine eps)
P     = X @ [key_projs.0..3 ; value_proj]ᵀ + bias                        # [T, 5H] bf16
for stream c:
  kn  = bf16(RMSNorm_{eps32}(k_c) · norm_key.c);  qn = bf16(RMSNorm_{eps32}(R_c) · norm_query.c)
  d   = bf16(bf16(Σ_fp32 bf16(kn·qn)) / √3072);   g = bf16(sigmoid(sign(d) · bf16(sqrt(max(|d|, 1e-6)))))
  R_c = bf16(R_c + bf16((g + unified_per_hc_scales.c) · unified_pre_gamma · RMSNorm_{eps32}(v)))   # the RMSNorm part fp32
```

Context: the two previous token ids only (no state, nothing to roll back).

## Attention: MLA, the same absorbed kernel for both kinds

```
[c_q | kv] = x @ [q_a_proj ; kv_a_proj_with_mqa]ᵀ                 # 1024 | 576
c_q  = RMSNorm(c_q; q_a_layernorm);  c_kv = RMSNorm(kv[:512]; kv_a_layernorm);  k_pe = RoPE(kv[512:])
q    = c_q @ q_b_projᵀ → per head [q_nope 192 | q_pe 64];  q_pe = RoPE(q_pe)
gate = x @ linear_gateᵀ                                           # [heads·256], from the attention input
ql_h = bf16(q_nope_h @ W_UK_h)  [512];   Q_h = [ql_h | q_pe_h]    # W_UK, W_UV from kv_b_proj (bf16)
cache row j = [c_kv_j | k_pe_j]  (576 bf16)
s_hj = (Q_h · row_j) / 16                                         # scale 256^-½, j ∈ I_t
o_h  = softmax_j(s_h) · c_kv  [512];   o_h *= e^lse / (e^lse + e^sink_h)          # learnable_sink_param, fp32
out  = bf16( bf16(bf16(o_h) @ W_UV_hᵀ) ⊙ sigmoid(gate_h) )        # W_UV product rounded, then fp32 gate math, rounded
y    = post_proj_norm(out @ o_projᵀ)
```

RoPE: interleaved pairs on the last 64 dims (GPT-J style, not neox), `inv_j = θ^(−2j/64)`, bf16 cos/sin table,
fp32 math, bf16 out. For text the interleaved M-RoPE (section [12, 10, 10]) is exactly 1-D RoPE with position = token
index. Index sets: SWA `I_t = [max(0, p−511) … p]`; DSA from IndexPool below. Below 2048 tokens of context DSA
selects everything (dense causal).

## IndexPool (DSA layers)

```
k̃_t  = bf16(RMSNorm(x_t @ token_key_projectionᵀ; token_key_norm))             [128]
group g = tokens 4g..4g+3, written when 4g+3 exists:
  [V | G] = k̃[4g..4g+3] @ [key_value_projection ; key_gate_projection]ᵀ     fp32, [4, 256]
  w_r     = softmax_r(G[r] + intra_group_ape[r]) per channel;  P = Σ_r V[r]·w_r      (r ascending)
  k̄_g     = bf16(RMSNorm_fp32(P; key_norm))                                  # fixed lane-block sum order
  (k8_g, s_g) = RFQ(k̄_g, pos 4g)
query:  qi = bf16(c_q @ query_projectionᵀ) [16, 128];  (q8_h, sq_h) = RFQ(qi_h, p)
        w_h = fp32(bf16(x @ head_weight_projectionᵀ)_h) · 16^-½ · 128^-½ · sq_h
RFQ(v, pos) = RoPE on v[64:128] (fp32 libdevice cos/sin, rounded to bf16, stored de-interleaved: evens then odds)
              → H128 / √128 (fp32 butterflies, no FMA) → s = 2^ceil(log2(max(amax, 1e-4)/448)), e4m3(clamp(y/s))
score   L_g = Σ_h w_h · ReLU(s_g · (q8_h · k8_g)),   g < p // 4
I_t     = expand(sort_ascending(top-min(511, p//4) groups)) ++ [4·(p//4) … p]       ≤ 2048
```

Ties: vLLM's top-k breaks exact ties by atomic order (not deterministic); the engine uses higher score, then lower
group index. HF scores in fp32 without FP8 (training form); the engine follows vLLM.

## FFN

Layer 0 dense: `z = post_fc2_norm(bf16(bf16(silu(g))·u) @ down_projᵀ)`, `g, u = x @ gate_proj/up_projᵀ`.

MoE (1–41):

```
logit = fp32(x) @ fp32(gate.weight)ᵀ;  s = sigmoid(logit)                   # [512]
sel   = top16(s + e_score_correction_bias);  w_k = s_sel_k · 3.998 / (Σ_k s_sel_k + 1e-20)
xl    = x @ routed_expert_down_projᵀ                                         # [1536], shared by all experts
per slot k (e = sel_k):
  [g | u] = xl @ experts.gate_up_proj[e];  g = min(g, 10);  u = clamp(u, −10, 10)
  o_k     = bf16(fp32(bf16(bf16(silu(g))·u) @ experts.down_proj[e]) · w_k)
yl    = bf16(Σ_k fp32(o_k))                                                  # slot order
z     = combine_output_norm(bf16(shared(x) + yl @ routed_expert_up_projᵀ))   # one rounding (addmm into shared)
shared(x) = bf16(bf16(silu(x@Wgᵀ))·(x@Wuᵀ)) @ Wdᵀ                            # no clamp
```

## DFly2 draft (`model.dfly_layers.*`)

One round drafts 5 tokens. Inputs from the last verified row: the bonus token, its position `anchor`, the target's
final hidden `h_tgt` (after hc_head and `model.norm`), and the IndexPool selection of layers 25, 29, 33, 37, 41 at
that row.

```
rows   j = 0..5: token (j == 0 ? bonus : 120009), position anchor + j
E      = embed(tokens);  E_0 += mtp_fusion.gate ⊙ (mtp_fusion.eh_proj @ [RMS_enorm(E_0) ; RMS_hnorm(h_tgt)])
5 layers (plain pre-norm residual, no iHC): MLA as above (own q_a/kv_a/q_b/kv_b/gate/o, 32 heads, sink, post_proj_norm)
       over target layer t_l's cache; rows write their (c_kv, k_pe) into that cache at anchor + j;
       I = {i ∈ sel_{t_l} : i < anchor} ++ causal block rows;  then dense SwiGLU (no clamp)
H      = final_norm(x)
for s = 0..4:   h' = H_{s+1} + hidden_correction(RMS_hidden(H_{s+1}) ; RMS_embed(embed(prev)))   # SwiGLU on 6144
                d_s = sample(lm_head(h'))  (target lm_head, fp32 logits);  prev = d_s
```

`confidence_head` is in the checkpoint, unused by vLLM (fixed 5 drafts). Verify: the target runs the 6 rows
[bonus, d_0..d_4]; standard speculative sampling (lossless): official default is greedy drafts (q one-hot: accept when
u < p(x), resample from p without x); probabilistic drafts accept when p(x) > u·q(x) and resample from max(p−q, 0);
all accepted → bonus from the last row. Nothing to roll back: the next verify overwrites the block's cache rows.

## Caches (per token, bf16 as the official default)

- MLA row `[c_kv 512 | k_pe 64]` = 1152 B per layer. DSA layers keep the full history; SWA layers keep 512.
- IndexPool: per complete group 128 B e4m3 + 4 B scale (33 B per token per DSA layer), plus the open group's raw keys.
- Growing: 12 × (1152 + 33) = 14,220 B per token. Fixed per sequence: SWA 30 × 512 × 1152 B ≈ 16.9 MiB.
- After a rejection: shorten the length; recompute any group whose last member was rejected.

## Sampling defaults

`generation_config`: temperature 0.9, top_p 1.0, top_k −1; eos 120025. Reasoning effort: `high` (default, prompt
ends in `<think>`) or `no_think` (`<think></think>`). Context 1,048,576.
