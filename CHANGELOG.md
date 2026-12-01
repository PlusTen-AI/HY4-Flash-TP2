# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 0.2.2 — 2026-12-01
- server.memory_free_gib 12 (was 15), as the other engines on GB10: the KV pool takes about 3 GiB a node more (the README's pool numbers were measured at 15 and say so)

## 0.2.1 — 2026-12-01
- server: a request waiting to be placed while nothing runs is tried again within 50 ms (it waited for the memory watch's 5 s)
- prefix checkpoints: taken before a prompt's last row, which then runs as a step of its own (decode kernels) — the same prompt sent again, or a next turn that leaves the history at its end, restores there and reads one row (it went back to the last chunk's checkpoint, up to 8,192 rows); server_check's next turn / tool turn need the first prompt − 1
- prefix checkpoints at the cap: the newest is never the one dropped, a tie drops the lower position
- P230 verify_cost (off): a sampling sequence's drawn drafts (P250) are no longer shortened, greedy sequences only — the sampled output keeps its distribution with P250
- /metrics: accepted / verified drafts per draft position (vLLM's spec_decode_num_accepted_tokens_per_pos) and per slot, DFly rounds by verify rows with the engine's GPU ms, copy-draft counters; the [req] line shows "placed after" and its copy rounds, the [prefill] line the chunks' ms
- server_check: the needle answer may take 1,024 tokens (64)
- docs: the server-side notes no longer point to an unnamed reference engine
- graph replay: a cut (event-record node) before every side-stream join or fork into a programmatic launch — the shape of 0.2.0's DSA-gate fix, left at the SWA gate, DSA q_b/absorb, P381 IndexPool and ring store, P204 shared expert, P205 Engram and P207 kv_a joins and the draft graph's gate, key lists, kv_a and up chains; no arithmetic change
- patches.def: P230's description states the server's guard (with P250 on, only greedy sequences are shortened)
- public cleanup: no node names or other models' tensors in engine comments; test_lin12.py / test_lindec.py removed (they tested another checkpoint's tensors)

## 0.2.0
- numerics rule: prefill kernels may use their own accumulation order (no longer bitwise decode's); they keep the rounding points, determinism, batch and chunk-size invariance, and pass the reference gate at the noise floor; patches against the base stay bitwise
- DFly2 drafting: drafts of a sampling request drawn from the draft rows q with the request's sampling and those q given to the acceptance P250 (standard speculative sampling, the same output distribution), drafting as one CUDA graph P251, a confidence gate P253 (`[decode] gate` 0.25: verify a draft only while Π σ(conf) ≥ the gate — a stopping time of the drafts, exact), the draft steps' logits from a standalone EXL3 K4 copy of the target lm_head P254 (`[paths] draft_head`; verification keeps the checkpoint's head) — code_think T 0.9: 18.0 → 14.8 ms a token, 6.00 → 4.16 verify rows a round
- drafting kernels, bitwise: side streams P390, row gathers P391, greedy argmax in the head P394, h_pre once P395, L2 prefetch P396 — drafting 5.82 → 4.96 ms
- decode / verify, bitwise: EXL3 decode deeper pipeline P300 and epilogue P301, decode attention kernels P290, a paced L2 prefetch of the next weights under the collectives P350 (1 / 6 rows 28.06 / 48.70 → 27.26 / 47.47 ms), iHC as a programmatic dependent P360 with its norm fused P361, decode PDL P380, side stream P381, the step graph launched in 4 parts P383, EXL3 paired launches P400 and epilogues P401, two tiles a load P470 (K5–K8), the MoE decode queue P410 and paired expert tile loads P480, indexer scores P421 — verify @8192 1 / 4 / 6 rows 28.49 / 41.77 / 49.12 → 27.25 / 40.91 / 47.81 ms (P290–P361), then 27.08 / 41.23 / 48.16 → 26.29 / 39.15 / 46.65 (P380–P480, another run's conditions)
- prefill, bitwise: rows in lanes with every collective under the other lanes' compute P260, the replicated projections sequence-parallel P261, expert gate/up P270 (13.2 → 11.45 ms a layer at 4096 rows), router P272, attention partials P280 (DSA @32K 13.1 → 8.0 ms), EXL3 linears P320 (4096 rows 552.7 → 469.8 ms), indexer select / projection / score P330–P332 (512K 25.7 → 14.9 ms a layer) — 8192-row chunk @0 3,941 → 3,037 ms, @128K 4,167 → 3,268
- prefill, own order (reference gate passed at the noise floor): EXL3 128×128 tiles on the wide shapes P510, a one-pass attention core P520 — 8192-row chunk @0 3,025 → 2,939 ms (2,787 tok/s)
- weights: the 3.5 bpw branch (K3.5 routed experts, K5 / K7 dense; exllamav3 0 mismatches); `./start.sh download [4.0|3.5|3.0] [--dry-run]` picks the EXL3 branch, hardlinks the Engram file from a sibling checkpoint folder that has it (sha256 checked) and fetches the draft head
- measured, not taken: verify length by round cost P230 (not lossless with P250's drawn drafts; off), draft sub-query P252 (exclusive with P254), MoE down combine P271, kv_b 12-bit P291, attention P·V fp16 P420, iHC prefill norm P440, graph-ordered all-reduce P382; other drafters (a 6-block DFly2, a GGUF MTP layer) gave no gain over the built-in DFly2
- concurrency: decode / verify steps of up to 16 sequences (128 rows) with the decode kernels chosen by step kind P530, 256 cached step graphs P531, EXL3 mid-size row kernels P540 P543–P545, verify-block attention P561 and indexer rows P562 — B 4 / 8 / 16 rounds 108.1 → 90.3 / 120.1 / 160.4 ms; `server.slots` 1…16
- weights: the 3.0 bpw branch (K3 experts as tile quads P550, also K3.5), draft head K5 / K7 decode fixed (3.5 / 3.0 drafts were wrong)
- fixes: a captured step graph could reorder the DSA gate's join on replay (cold prompts were not deterministic; server_check exact); P561's workspace is always reserved; /metrics counted gated drafts as verified
- serving (4.0, 131K context, bench_lite effort max): one agent 66.1 tok/s, code 76.0 / 4 at once 152.6, JSON 86.5 / 175.8; 128K cold 2,548 tok/s, the next turn 4.2 s; 990K cold 2,381 tok/s; KV pool ~3.35M tokens; 1M needle 3/3; stop leaves nothing
- tools: tp2.sh takes both nodes' GPU locks before either rank starts (HY4_GPU_LOCK=1)

## 0.1.0
- engine: Hy4 flash (turboderp EXL3 4.0 bpw, `tencent/Hy4-flash`) on two GB10, TP2 — EXL3 trellis linears / MoE (fp16 mma after the 128 Hadamard), MLA attention (DSA with IndexPool top-511 groups split by token position, SWA heads split), iHC 4 streams, Engram in RAM (hash heads split over the ranks), DFly2 drafts (5 layers, block 6)
- correctness gate: the engine vs the Python reference forward (vLLM @c58be70 numerics, EXL3 dequantized weights) within the noise floor of two lossless implementations; reference vs exllamav3 KL 0.006 on code text
- decode / verify, bitwise (patch_check): EXL3 decode as a programmatic dependent P182 and without clusters P185, step CUDA graphs P201, side streams for attention pieces / shared expert / Engram / router / kv_a P203–P207, MoE routing in one launch P243 — verify @8192 1 / 6 rows 31.9 / 52.4 → 27.6 / 47.8 ms
- prefill, bitwise: attention core 32 heads a CTA P184 (DSA partials 17.1 → 12.6 ms, SWA 7.5 → 5.8 at 4096 rows), iHC boundary in one pass P241, Engram projection 128 tiles P245 (5.89 → 2.86 ms a layer)
- serving (./start.sh): server_check 51/51, 1M needle 3/3 (998,919 tokens); KV pool ≈ 3.27M tokens a rank (21.7 GiB), prefix checkpoints P146, copy drafts P168
