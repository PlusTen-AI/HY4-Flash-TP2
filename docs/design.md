# Engine design — Hy4 flash on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's own, natively

| tensors | stored | how they run |
|---|---|---|
| every large linear (attention, indexer query, dense FFN, shared / latent projections, lm_head, DFly) | EXL3 trellis, mul1 codebook: K 8 (attention, shared, latent, indexer q) / 6 (dense, lm_head) at 4.0 bpw; K 7 / 5 at 3.5 | `kernels/exl3`: the 16×16 tiles decoded in registers to fp16, `mma.m16n8k16` f16 × f16 → fp32; the input rotated `fp16(H128(x · suh))` (the format's one rounding point), output `H128(·) · svh` in fp32 |
| routed experts (K 4 at 4.0 bpw, K 3.5 at 3.5) | EXL3, one tensor set per expert | `kernels/moe`: router (fp16 weight, exact fp32 products), top-16 with vLLM's tie key, experts as 16-row items, slot-order combine |
| kv_b_proj | fp16 | split into bf16 hi + lo (exact) for two bf16 MMAs (`kernels/attn` absorb / out) |
| IndexPool keys and queries | e4m3 after RoPE → H128 (vLLM's path) | `kernels/indexpool`: e4m3 × e4m3 MMA scores, exact top-511 (higher score, then lower group) |
| token embedding, Engram tables | EXL3 ring codec (K 6 / K 8) | `kernels/engram`: decoded per row at use |
| KV caches | bf16 rows [c_kv 512 ‖ k_pe 64] (the official default) | `kernels/attn`: bf16 scores, fp32 softmax with the sink, P bf16 into the P·V MMA (FlashMLA's point) |
| iHC mixers, sinks, pooling weights | fp32 | `kernels/ihc`: one fixed fp32 order for every T, post fused with the next pre |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (K splits by shape only, fixed attention key chunks of 128, no float atomics). Decode,
verify rows, copy rounds and cache reuse therefore give the same bits for the same token. Prefill kernels may sum in
their own order (P1308's 128×128 EXL3 tiles, P2025's one-pass attention core): the same rounding points, deterministic,
batch- and chunk-size-invariant, but not decode's last bits; they are held to the reference gate instead (below).

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement; `engine/src/model/layer.cc` the step's op table on the
common frame (core/program: side streams, prefetch windows, step graphs, prefill lanes derived from it). The server
calls the engine through the common layer's fixed interface ([iface.md](iface.md): `init(cfg)` → the engine's facts;
every step names its kind — Hy4's binding keeps 0.2.2's rule: the step's shape picks the kernels, one row a sequence
the decode ones, any other the prefill ones, whose steps of ≤ 64 rows are the decode chain; a verify step is a verify
step). The common layer also runs more than two nodes as a ring (`cluster.world` > 2);
this engine is built for two (`server/model.py` WORLDS).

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
  Greedy drafts (the official default); a sampling request draws each draft from its row q with the request's own
  sampling instead (P3201), and P3203 takes the 5 draft steps' logits from a standalone EXL3 K4 copy of the target
  lm_head (`[paths] draft_head`; verification keeps the checkpoint's head). The whole drafting is one CUDA graph (P751).
- **Verify**: one target step over `[last, d_0 … d_4]` of every sequence (all logits); accept with `spec_accept` and
  the greedy drafts' one-hot q (vLLM's rule: accept with p(d), else resample from p without d; P016 block verification
  for T > 0, the same distribution; greedy requests: argmax matching); with P3201 the drawn q rows replace the one-hot
  q (standard speculative sampling). A forced token (`spec_last`) has no target row: that sequence's next round
  verifies no drafts. How many drafts a round verifies: P803's gate — draft s while Π_{j≤s} σ(conf_j) ≥ `[decode]
  gate` (0.25), conf_j from the checkpoint's confidence head on the drafts before j only, so the length is a stopping
  time of the drafts and the output distribution is unchanged.
- **Copy drafts** (P168): one request alone whose reply repeats text its history holds verifies the tokens that
  followed that text there instead of DFly's drafts (`server/copy_draft.py`); the scheduler's rules are in
  `server/scheduler.py`'s docstring.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `exl3` | EXL3 linears: decode (M ≤ 64, a warp per 16-column tile decoding the trellis in registers, fixed k ranges, ordered sums), prefill tiles (P1304, P1308), K 4–8 |
| `moe` | router + top-16, routed experts as 16-row items (decode queue P2711, paired tile loads P2712; prefill gate/up P2709), slot-order combine |
| `attn` | MLA: absorb (W_UK), DSA / SWA cores with the sink over bf16 rows, the position-split merge, W_UV · gate |
| `indexpool` | group pooling, e4m3 keys / queries, scores, exact top-511, the cross-rank merge |
| `ihc`, `engram` | the iHC boundary (pre / post fused), Engram hashes, ring-codec rows, projections and the gated update |
| `dhead`, `sample` | the DFly drafting kernels (argmax keys, draft rows, correction k-group partials, L2 prefetch), sampling and `spec_accept` (P016 block verification) |
| `linear`, `comm`, `misc`, `glue` | bf16 / fp16 linears, the dual-rail RDMA collectives (P001), L2 prefetch (P350) and small kernels (the common layer's); `glue`: the DFly key lists |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant (`kernels/<family>/pNNN_<name>.cu(h)` or a branch in `model.cc`) and has an off switch:
`[patches] name = false` in `serve.local.toml`, or `HY4_PATCHES="+name,-name"`. A patch that changes arithmetic must
give the base's bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py): a long prefill, prefill chunks,
decode, multi-row and mixed-slot steps, DFly drafts and verify rows, copy rounds, checkpoint restores, all with the
patch off against on). Patches that change only the drafts or how many are verified (P3201–P3203) keep the output
distribution; their drafts differ by design. A prefill kernel under the prefill rule (P1308, P2025) passes the reference
gate instead.

## Numerics against the reference

The reference is vLLM main @ `c58be70` on the EXL3-dequantized weights, written out in plain PyTorch
([tools/ref/hy4_ref.py](../tools/ref/hy4_ref.py), [tools/ref/dfly_ref.py](../tools/ref/dfly_ref.py); vLLM's own
kernels need cc 9 / 10 and do not run on GB10). The rounding points follow it ([model.md](model.md)): bf16
activations between blocks, fp32 router and iHC, bf16 all-reduces each followed by the RMSNorm vLLM fuses with it,
vLLM's MoE addmm, e4m3 indexer scores. Where the engine differs, on purpose:

- EXL3 linear inputs are fp16 after the 128-point rotation (the format's own rounding point, as ExLlamaV3);
- the iHC pre sum goes into its norm without a bf16 rounding;
- indexer ties are broken by score, then lower group number (vLLM's top-k is not deterministic there);
- prefill kernels under the prefill rule sum in their own order.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) compares the engine with the reference layer by layer and
by final logits (KL, top-1, NLL) and requires the noise floor two lossless implementations show against each other
([tools/ref/noise_floor.py](../tools/ref/noise_floor.py)); the reference itself matches exllamav3 (KL 0.006 on code).

## Phases

1. **Runs and answers correctly** — every kernel in its native format, one stream, plain collectives. One gate: the
   engine against the reference forward ([tools/ref/hy4_ref.py](../tools/ref/hy4_ref.py), written from vLLM's code)
   layer by layer, prefill, the cached decode path and a DFly round ([engine/tests/gate.py](../engine/tests/gate.py)).
2. **Speed** — measured first ([engine/tests/step_prof.py](../engine/tests/step_prof.py)), then patches that keep
   the bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py)).
3. **Maintenance (from 2026-12-15)** — kept without weights: a common-layer update is checked without them (the
   common kernels this engine runs — linear, index selection, EXL3, iHC — bit for bit against the previous common
   layer's on synthetic inputs, the latent cores and MoE routing likewise with their own old-vs-new tests, and the
   build). The model folder takes only changes that cannot move an output (documents, the server's non-numeric
   parts); no kernel or numeric change, since there are no weights to check one with. The last golden record stays
   the reference.
