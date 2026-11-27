# Engine design — Hy4 flash on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's own, natively

| tensors | stored | how they run |
|---|---|---|
| every large linear (attention, indexer query, dense FFN, shared / latent projections, lm_head, DFly) | EXL3 trellis, K 4 / 6 / 8 bits, mul1 codebook | `kernels/exl3`: the 16×16 tiles decoded in registers to fp16, `mma.m16n8k16` f16 × f16 → fp32; the input rotated `fp16(H128(x · suh))` (the format's one rounding point), output `H128(·) · svh` in fp32 |
| routed experts (K 4) | EXL3, one tensor set per expert | `kernels/moe`: router (fp16 weight, exact fp32 products), top-16 with vLLM's tie key, experts as 16-row items, slot-order combine |
| kv_b_proj | fp16 | split into bf16 hi + lo (exact) for two bf16 MMAs (`kernels/attn` absorb / out) |
| IndexPool keys and queries | e4m3 after RoPE → H128 (vLLM's path) | `kernels/indexpool`: e4m3 × e4m3 MMA scores, exact top-511 (higher score, then lower group) |
| token embedding, Engram tables | EXL3 ring codec (K 6 / K 8) | `kernels/engram`: decoded per row at use |
| KV caches | bf16 rows [c_kv 512 ‖ k_pe 64] (the official default) | `kernels/attn`: bf16 scores, fp32 softmax with the sink, P bf16 into the P·V MMA (FlashMLA's point) |
| iHC mixers, sinks, pooling weights | fp32 | `kernels/ihc`: one fixed fp32 order for every T, post fused with the next pre |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (K splits by shape only, fixed attention key chunks of 128, no float atomics). Decode,
chunked prefill, verify rows and cache reuse therefore give the same bits for the same token.

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement; `engine/src/model/model.cc` the step.

- **DSA** (12 layers: 0, 1, 5, …, 41): the MLA latent rows and the IndexPool group keys are **split by position** —
  token t lives on rank `(t >> 8) & 1` (256-token pages alternate; a group of 4 follows its tokens). q_a / kv_a /
  q_b / the indexer are replicated. Each rank pools and scores only its own groups, keeps its local top-511, the
  candidate lists are all-gathered and merged to the same global list on both ranks (`idx_merge`). Attention: each
  rank attends with all 32 heads over its own positions (fp32 partials m, l, o), sends the peer the partials of the
  peer's 16 heads (one all-gather), merges (`attn_merge2`, commutative bit for bit), then W_UV · gate · o_proj for its
  16 heads → bf16 partial → all-reduce → post_proj_norm.
- **SWA** (30 layers): KV replicated in a ring of 512 + logit_rows rows a slot (rejected verify rows never overwrite a
  row the next window reads); heads 32 + 32, o_proj row-split.
- **MoE** (layers 1–41): router and latent projections replicated; every routed expert's intermediate split 768 + 768
  (each rank reads half of each selected expert: balanced at decode), shared expert likewise. Per rank
  `bf16(bf16(shared partial) + yl · latent_up)` (vLLM's addmm), one bf16 all-reduce, combine_output_norm.
- **Dense FFN** (layer 0): intermediate 6912 + 6912, down row-split.
- **Engram** (layers 1, 11, 21, 31): the hash heads 0–7 (2-grams) on rank 0, 8–15 (3-grams) on rank 1 — each rank
  holds only its heads' table rows (30.1 GiB a rank, managed memory); partial projections (bias on rank 0) all-reduced
  as [T, 15360] bf16, the gated update replicated.
- **lm_head** split by vocabulary (60,416 a rank), fp32 logits all-gathered. Embedding replicated (no collective).

Every all-reduce of bf16 partials is `bf16(a + b)` followed by the RMSNorm vLLM fuses with it. Collectives a layer:
DSA 3 (candidates, partials, o_proj), SWA 1, FFN 1, Engram +1; over P001's dual-rail RDMA (NCCL with the patch off —
the same sums).

Memory per rank: 69.5 GiB of weights (experts 34.9, Engram rows 30.1). Growing caches per token on one rank: 12 DSA
layers × (1152 + 33) B / 2 ≈ 7.1 KB; fixed per slot: 30 SWA rings × (512 + logit_rows) × 1152 B.

## Caches and the KV pool

- DSA latent rows and IndexPool pages live in `cudaMallocManaged` arrays (preferred location + accessed by the GPU:
  large `cudaMalloc` / VMM buffers hit GB10's address-translation cliff on random gathers), ctx positions a slot,
  pages taken as rows are written. P125 `kv_pool` counts them in 2 MiB chunks (`kv_need` / `kv_held` / `kv_free`, the
  server's admission) and a reset or rollback discards a slot's pages above its new length
  (`cudaMemDiscardBatchAsync`). The Engram tables are managed too.
- What only moves forward: the SWA rings and each DSA layer's IndexPool tail ring (raw keys of the last 16 positions:
  the open group's members). P146 checkpoints copy exactly those (30 rings + 12 tail rings, one size for any history).
- Rollback after a verify: only the history shrinks — the next step rewrites every rejected position before reading
  it. A P168 copy round of more than 13 rows that rejects some also rewrites the tail-ring entries its rejected rows
  overwrote (from the pre-step ring and the step's kept raw keys).

## DFly2 speculative decoding (`engine/src/model/dfly.cc`)

- **Source**: every step keeps, for each sequence's last row (a verify: the row that produced the round's last
  token), the final hidden (after hc_head + norm) and the IndexPool lists of layers 25 / 29 / 33 / 37 / 41.
- **Drafting**: the block [bonus, mask × 5] at anchor … anchor + 5; embedding, slot-0 fusion with the source hidden,
  5 DSA-shaped layers (own weights, placed like the target's DSA layers) over the target layer's position-split cache
  at the source row's selection plus the block's causal rows — the block's rows are written into the target's cache
  (the next verify overwrites them); then 5 sequential steps of hidden correction + the target's lm_head + argmax.
  Greedy drafts (the official default).
- **Verify**: one target step over `[last, d_0 … d_4]` of every sequence (all logits); accept with `spec_accept` and
  the greedy drafts' one-hot q (vLLM's rule: accept with p(d), else resample from p without d; P016 block verification
  for T > 0, the same distribution; greedy requests: argmax matching). A forced token (`spec_last`) has no target row:
  that sequence's next round verifies no drafts. Fixed 5 drafts (the official stack has no length rule).
- **Copy drafts** (P168) and the server side are as in the reference engine (`server/scheduler.py`,
  `server/copy_draft.py`).

## Phases

1. **Runs and answers correctly** — every kernel in its native format, one stream, plain collectives. One gate: the
   engine against the reference forward ([tools/ref/hy4_ref.py](../tools/ref/hy4_ref.py), written from vLLM's code)
   layer by layer, prefill, the cached decode path and a DFly round ([engine/tests/gate.py](../engine/tests/gate.py)).
2. **Speed** — measured first ([engine/tests/step_prof.py](../engine/tests/step_prof.py)), then patches that keep
   the bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py)).
