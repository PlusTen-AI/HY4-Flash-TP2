"""Hy4 flash's part of the server process (server/main.py, server/control.py and engine/tests read it; the rest of
server/ is model-independent). Import has no side effects, stdlib only."""

# the banner's engine name
NAME = "Hy4-flash"

# the model's positions (config.json max_position_embeddings); server.context must be within it
MAX_CONTEXT = 1048576

# ranks the engine builds for (engine/src/model: the TP2 layout — DSA rows by position over two ranks, heads 32 + 32)
WORLDS = (2,)

# DFly2 (decode.draft): 5 drafts a round — the checkpoint's dfly_block_size 6 = the anchor + 5 (config.json; vLLM's
# num_speculative_tokens = block − 1, the official command's 5). Every slot verifies up to 6 rows a round, so the
# engine keeps logits for slots × 6 rows.
DRAFTS = 5
DRAFTER = "dfly"  # the binding's draft_init kind (model/dfly.cc: model.dfly_layers.* of the checkpoint)

# rows of one sequence in one verify step at most: a copy round's (P168) — the penalty kernels count ≤ 64 extra tokens
# a row (kernels/sample kPenMaxX), the SWA rings hold 512 + logit_rows rows
VERIFY_ROWS = 64

# P3201 prob_draft: a sampling sequence's drafts are drawn from the drafter's own distribution (q), verified whole with
# that q; a round's cap cuts only the emitted tokens (model/dfly.cc spec_round)
PROB_DRAFTS = True

# after init, both ranks: each rank's hash heads of the Engram tables (rank 0 the 2-grams, rank 1 the 3-grams) into
# host (managed) memory
INIT_CALLS = ("engram_init",)

# tests (engine/tests): tools/ref/prompts.py writes prompts.json (no fallback); conc_prof's drafting stages (dfly.cc chk
# points "dfly …") and its request thinks (the template's high)
PROMPTS_FALLBACK = ""
DRAFT_PREFIXES = ("dfly",)
CHAT_THINKING = True


def draft_args(S):
    """draft_init's args from the settings S: P803's gate (decode.gate) and P3203's draft head file as the container sees
    it (server/control.py, EXTRA_FILES below: mounts paths.draft_head at /draft/<file> and names it in HY4_DFLY_HEAD;
    left out when the launcher found none — the engine then reads its default path next to the checkpoint, or P3203 is
    off). S None (tests): {} — the engine's own defaults (gate 0.25, the head next to the checkpoint)."""
    import os
    if S is None:
        return {}
    a = {"gate": float(S["decode"]["gate"])}
    head = os.environ.get("HY4_DFLY_HEAD", "")
    if head:
        a["head"] = head
    return a


def init_extra(S):
    """init cfg.extra: nothing model-specific (the pool and the drafter are patches)."""
    return {}


# memory per rank (the start check in main.py; tests/mem_report.py has its own groups):
#   its half of the EXL3 weights with the Engram table's hash heads in managed memory ~70 GiB (docs/design.md: 69.5 —
#   experts 34.9, Engram rows 30.1) + workspaces, an estimate re-measured with tests/mem_report.py
ENGINE_GIB = 72.0
CHUNK_GIB = 1.5     # + per 4096 chunk rows above 4096 (activations, FFN scratch; estimated)
# growing caches a token a rank: 12 DSA layers × (MLA row 1152 B + IndexPool 33 B), each rank half the positions
TOKEN_BYTES = 12 * (1152 + 33) / 2
# fixed a slot a rank: 30 SWA layers × 512-row window × 1152 B (replicated)
SLOT_BYTES = 30 * 512 * 1152
MEM_GROUPS = [("experts", ("expert",)), ("Engram table rows", ("engram_rows",)),
              ("attention (DSA, SWA, indexer)", ("dsa", "swa", "dsa_indexer")),
              ("dense / shared / latent / router", ("dense", "shared", "latent", "router")),
              ("embed / lm_head / iHC / norms", ("embed", "lm_head", "head", "hc")), ("Engram projections", ("engram",)),
              ("DFly2 draft", ("dfly_attn", "dfly_mlp", "dfly_head"))]

# ./start.sh download <bpw> --set paths.weights=<its own folder>: the EXL3 branches of turboderp/Hy4-flash-exl3 (pinned
# commits) — name → (what, commit, GiB fetched, repository)
VARIANTS = {
    "4.0": ("EXL3 sc_4.00bpw", "f4b66a88b4d8937fec21ad695f6baa405105ee12", 138, "turboderp/Hy4-flash-exl3"),
    "3.5": ("EXL3 sc_3.50bpw", "9e0b1ad8ec0cc46faf2c3aa200d8cdbf9958f854", 129, "turboderp/Hy4-flash-exl3"),
    "3.0": ("EXL3 sc_3.00bpw", "62e2c722f8b490b34ea6abc59c97e8b4aa615067", 120, "turboderp/Hy4-flash-exl3"),
}
# the same file (LFS oid) in every branch: the Engram tables (60 GiB), hardlinked when a sibling folder has it
SHARED = {"ngram_embedding.safetensors": (64680645120, "879a78da57fffaf3b2f87aba44eb69859d84adfea1d4f75ae51b97fc8a8e0f10")}
# MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights ~70 + workspaces + a KV pool
NEED_MEM_GIB = 100
WEIGHT_GLOBS = ("*.safetensors",)

# P3203 draft_head's file: an EXL3 K4 copy of tencent/Hy4-flash's lm_head (drafts only) — repo, commit, file, bytes,
# sha256; downloaded next to the checkpoint (server/control.py), mounted read-only for the engine
DRAFT_HEAD = ("0xBakeer/TandemLLM-Hy4-flash-DFly2-B6-EXL3-3.0", "67e4c39f2db91f3d48f3b3c3e0036b6b3d52819e",
              "draft-head-lm_head-k4.safetensors", 185846172,
              "0ddd28753a707ed427559ec4b488a1b23d3a8dc6026090594276faf5892405e6")
DRAFT_HEAD_DIR = "Hy4-flash-draft-head-EXL3"  # beside the checkpoint folder (paths.draft_head overrides the file)
# server/control.py's extra files (fetched with the checkpoint, sha256-checked, mounted read-only at <mount>/<file> and
# named in HY4_<env>; a node without it starts with <patch> off)
EXTRA_FILES = ({"what": "draft head", "repo": DRAFT_HEAD[0], "rev": DRAFT_HEAD[1], "file": DRAFT_HEAD[2],
                "bytes": DRAFT_HEAD[3], "sha256": DRAFT_HEAD[4], "dir": DRAFT_HEAD_DIR, "path_key": "draft_head",
                "mount": "/draft", "env": "DFLY_HEAD", "patch": "draft_head", "off": "drafts read the checkpoint's head",
                "note": "EXL3 K4 copy of tencent/Hy4-flash's lm_head"},)

# checks/server_check.py: text only; the template's own off form (reasoning_effort no_think); a next turn reads the first
# prompt's last row again (the template drops an earlier reply's reasoning unless preserved_thinking)
MEDIA = ()
IMAGE_ROWS = 0
THINK_OFF = (("kwargs reasoning_effort no_think", {"chat_template_kwargs": {"reasoning_effort": "no_think"}}),)
REUSE_SHORT = 1


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + max(0, chunk - 4096) * CHUNK_GIB / 4096
