# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 0.1.0
- engine: Hy4 flash (turboderp EXL3 4.0 bpw, `tencent/Hy4-flash`) on two GB10, TP2 — EXL3 trellis linears / MoE (fp16 mma after the 128 Hadamard), MLA attention (DSA with IndexPool top-511 groups split by token position, SWA heads split), iHC 4 streams, Engram in RAM (hash heads split over the ranks), DFly2 drafts (5 layers, block 6)
- correctness gate: the engine vs the Python reference forward (vLLM @c58be70 numerics, EXL3 dequantized weights) within the noise floor of two lossless implementations; reference vs exllamav3 KL 0.006 on code text
- decode / verify, bitwise (patch_check): EXL3 decode as a programmatic dependent P182 and without clusters P185, step CUDA graphs P201, side streams for attention pieces / shared expert / Engram / router / kv_a P203–P207, MoE routing in one launch P243 — verify @8192 1 / 6 rows 31.9 / 52.4 → 27.6 / 47.8 ms
- prefill, bitwise: attention core 32 heads a CTA P184 (DSA partials 17.1 → 12.6 ms, SWA 7.5 → 5.8 at 4096 rows), iHC boundary in one pass P241, Engram projection 128 tiles P245 (5.89 → 2.86 ms a layer)
- serving (./start.sh): server_check 51/51, 1M needle 3/3 (998,919 tokens); KV pool ≈ 3.27M tokens a rank (21.7 GiB), prefix checkpoints P146, copy drafts P168
