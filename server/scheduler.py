"""Scheduler (rank 0): the only thread that drives the engine. Requests wait for a slot; a slot keeps its sequence's
caches after the request ends so the next request can continue from them (prefix reuse): when the slot's history
(the tokens its caches hold) is a prefix of the new prompt, only the rest is read. The history is the prompt plus every
reply token but the last (the last one is never run). What a slot holds beyond its positional rows only moves forward
(Hy4: the SWA layers' 512-row windows and each DSA layer's IndexPool open group, the raw keys of the ≤ 3 positions
past the last full group of 4), so a prompt that leaves the history part-way (the client did not send the last reply's
reasoning back, an agent rewrote an earlier message) needs a checkpoint (P146 prefix_ckpt, engine ckpt_*): a copy of
that state at one point of the slot's history, taken before every prompt's last row (at len − 1, the last row then a
step of its own: the same prompt sent again restores there and runs that one row — Hy4: a one-row step runs the decode
kernels, so with checkpoints on a prompt's last row has decode's bits, the cold read and a restore alike) and after a
prefill chunk at least server.checkpoint_every tokens past the slot's last one, at most server.checkpoints a slot (when
full, the one adding the fewest tokens over the one below it goes — a tie: the lower one; never the newest; its size is
the engine's ckpt_need, KV pool chunks, taken only when the pool has them beyond the running requests' reservations).
Such a prompt restores the slot's longest checkpoint at or below the common prefix (the slot's entries above it go) and
reads the rest — or, when only a busy slot has one, an empty slot takes it (that slot's rows below it copied); else the
slot idle longest starts over. The same bits as reading the whole prompt.
Memory (kvguard.KvGuard, P125 kv_pool): the slots' caches come from one shared pool; a request is placed when the pool
can hold its prompt + min(max_tokens, server.output_reserve) beside the running requests' reservations (idle slots give
theirs back first), a reply takes more as it grows, and new requests wait while either node's MemFree is below
server.memory_floor_gib.

Each loop iteration: at most one prefill chunk, then one decode step over every decoding sequence (Engine step +
sampling on the GPU: penalties, temperature, min_p, top-k, top-p — deterministic and batch-invariant; the Philox
counter of a draw is the new token's position, so a token never depends on what else ran with it). Prompts being
read share the chunks so a long one does not starve the others: a prompt whose rest fits in one chunk cuts in (the
fewest tokens left first) — it gets its first token after at most the chunk running now; prompts needing more chunks
take turns, one chunk each (the one served longest ago first). One screen line per finished request.
Thinking: a budget (server setting or the request's) and the loop guard close the thinking by putting </think> in
place of the next token (it has not run yet, so nothing else changes). tool_choice required / named: the call's
opening tokens follow </think> at once (thinking on) or end the prompt (thinking off).

DFly2 (decode.dfly, the default; block = 5 drafts, the checkpoint's dfly_block_size 6 = anchor + 5): the decode step is
a speculative round over every decoding sequence — the drafts for each (made at the end of the previous round) are
verified in one target step, and each sequence emits the tokens the target accepts plus the target's own next one
(engine spec_round; the request's own sampling: greedy, or temperature / top_k / top_p / min_p with speculative
acceptance, penalties, its seed). The drafter reads the target's final hidden and the IndexPool selection of layers
25 / 29 / 33 / 37 / 41 at the row that produced the anchor (the round's last token), so drafts always follow a target
step of the same sequence: a prompt's last chunk runs as a plain step whose last row gives the first token and the
first drafts (spec_begin; forced tool-call tokens likewise, _inject). A round verifies every draft (fixed depth: the
official stack has no length rule), at most cap − 1 of them. Every rule above holds token for token because a round
never emits past a point where the server could change or end the reply: its cap stops at max_tokens, at the context's
end, at the thinking budget's and the loop guard's first possible forced token, and at a draft that is an end token,
the one-call stop token or (tool_choice forcing pending) </think> — so a forced token is always the round's last, not
yet run, and a slot's history is exactly what plain decoding leaves. A forced token has no target row that produced
it: the engine drops that sequence's drafts (spec_last) and its next round verifies none — one plain target step over
the forced token — whose row the drafts resume from. Greedy requests get plain decoding's tokens bit for bit.
How many drafts a round verifies: every one (the base), or with P230 verify_cost (VerifyCost below) for all its
sequences together the counts with the most expected emitted tokens per ms of the round — the expected tokens from each
draft's acceptance estimate (the checkpoint's confidence head, calibrated online by the round outcomes; without the head
the running acceptance rate of each draft position), the ms from decode.verify_ms / draft_ms. Verifying a prefix of the
drafts is standard speculative verification too: greedy requests keep plain decoding's tokens, sampled ones the same
distribution; only the rows a round costs and the tokens it yields change. With P250 prob_draft a sampling sequence's
drawn drafts are verified whole, the cap cutting only what it emits — a length chosen from those drafts' confidences
would bias what it samples, so P230 then shortens greedy sequences only.
Copy drafts (decode.copy, P168; copy_draft.py): a round with one decoding request whose reply repeats text its history
holds verifies the tokens that followed that text there instead (engine spec_copy: up to decode.copy_rows rows, each
drawn as plain decoding draws it) — under the same caps; rounds shared by several requests are the rounds above. A
copy that goes on makes no DFly drafts; the next DFly round drafts from the copy's verify row (spec_draft).
/metrics' speculative counters (vLLM's names) are counted here: sequence-rounds that verified ≥ 1 draft, verified
drafts (DFly's and copies), accepted ones (emitted − 1); the rounds of the warm-up (before the scheduler) are not in
them. DFly rounds alone are also counted per draft position and per slot (accepted / verified), and by the round's
verify rows (the engine's GPU-timed round parts, spec_stats); copy rounds per request on its [req] line. What a DFly
round verifies is the engine's choice (P250 prob_draft: a sampling sequence's drawn drafts all; P253 draft_gate: cut
where Π σ(conf) falls below the gate), so the verified drafts are the engine's own count (spec_stats' `verified` around
the call) and the per-sequence split (for num_drafts) is the engine's rule redone here (_nver).
Round cost on this thread (the GPU idles meanwhile; engine/tests/sched_round.py measures it at B = 4 / 8 / 16): one
spec_round for all decoding sequences, per sequence the caps (an incremental loop guard: O(periods) a token, not a
scan of its 256-token tail), the round's tokens into the replies. Tokens for the HTTP thread (Req.push) are held
until just before the next long engine call (_flush), whose GIL release lets the HTTP thread do its token work while
the GPU runs instead of between two rounds; the switch interval (GIL_SWITCH_S) bounds what a GIL handover can still
take from this thread. While other requests decode, a prompt's chunk can be read in pieces of server.decode_chunk
rows (each ≥ MIN_PIECE rows, inside the chunk the base reads — past the decode path's rows the prefill kernels give a
row the same bits for any chunk size, the 11-28 rule), so the running replies wait one piece, not a whole chunk.

Engine calls (the binding, engine/tests/bind/engine.cpp; through link.Mirror on rank 0 so rank 1 replays them —
positional arguments only; `peek` = rank 0's engine itself for reads that change nothing):
  reset(slot) · fill(ids, pos, slot, seq_start) · step(ids, pos, slot, seq_start, all_logits) · run(ids, pos, slot,
  seq_start, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres) → tokens · pen_begin(slot, prompt) ·
  pen_add(slot, toks) · sync(); step also keeps each sequence's last row's draft source (final hidden + the five
  layers' IndexPool selections) for spec_begin — the drafter holds no row over a chunk, so a checkpoint after a fill
  holds all a later step from it needs. Which kernels a step runs is the engine's rule (M == B: decode's).
  spec_begin(slot, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft) → the first token, sampled from the
    last step's logits row lrow (counter = its position); draft: the drafts from that row's source at once.
  spec_round(slots, draft_next, caps) → per slot the emitted tokens: verifies min(len(drafts), cap − 1) drafts (0: the
    verify row alone), accepts, rolls back, keeps each sequence's accepted row's source, then (draft_next) drafts the
    next round from it. A sequence whose block would pass its cache rows gets no drafts (its next round verifies 0).
  spec_copy(slot, copy, cap, follow, draft_next) → emitted tokens: copy rows in place of drafts; no DFly drafts when
    every copied token and then follow (≥ 0) came out (spec_drafts empty; spec_draft later).
  spec_draft(slots) — drafts from the kept source (only for an anchor that source's row produced: after spec_copy).
  spec_last(slot, token) — the server put token in place of the last one: last = token, drafts dropped.
  peek.spec_drafts(slot) → the drafts the next round verifies (for the caps); peek.spec_conf(slot) → their confidence
    logits (the checkpoint's confidence head; empty without it) for P230's lengths.
  peek.spec_stats(reset) → the engine's round totals (verified, accepted, rows, ms_verify / ms_draft / ms_accept /
    ms_commit).
  ckpt_init(n) · ckpt_save(slot, k) → bool · ckpt_restore(slot, k) · ckpt_copy(dst, src, k) → bool · ckpt_drop(slot, k)
  · peek.ckpt_on() · peek.ckpt_need(pos) → pool chunks of one checkpoint at history pos (the layout is the engine's).
  kvguard: peek.kv_on / kv_total / kv_need / kv_held / kv_free, mem_free()."""
import collections
import math
import os
import queue
import struct
import sys
import threading
import time

import qlog
from copy_draft import MIN_COPY, Copier

LOOP_SPAN, LOOP_PERIOD = 256, 8  # loop guard: the last 256 thinking tokens repeat a pattern of ≤ 8 tokens
GIL_SWITCH_S = 0.0005  # Python's switch interval while the scheduler runs (default 5 ms: a GIL handover to the HTTP
                       # thread could hold the next round back that long)
PUSH_DELAY_S = 0.0002  # the pusher starts this long after a wake-up: the engine call has released the GIL by then
MIN_PIECE = 512        # server.decode_chunk: a prompt piece has at least this many rows (well above the decode-path
                       # rows, ≤ 128, so a piece runs the prefill kernels as the whole chunk does)
PLACE_RETRY_S = 0.05   # a request waiting to be placed while nothing runs is tried again this soon


# P230 verify_cost: confidence-logit bin width of the calibration, the labels the head's own σ(conf) (or, without the
# head, VC_P0) weighs in a bin's / position's estimate, the decay of the labels a round (~200 rounds' memory)
VC_BIN, VC_PRIOR, VC_DECAY, VC_P0 = 0.5, 8.0, 0.995, 0.6


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -60.0 else 0.0


class VerifyCost:
    """P230 verify_cost — a round's verify lengths. Acceptance estimate of draft i (P(the target accepts it | drafts
    0 … i − 1 were)): with the confidence head (conf = its logits) (a + VC_PRIOR·σ(conf_i)) / (t + VC_PRIOR), t / a =
    the decayed tested / accepted labels of conf_i's bin (exllamav3's calibration, generator/draft_confidence.py, with the
    head's own probability as the prior instead of a burn-in); without it the same over draft position i with prior
    VC_P0. Sequence b verifying k_b drafts is expected to emit 1 + Σ_{j<k_b} Π_{i≤j} est_b,i tokens; a round of B
    sequences and R = Σ (1 + k_b) rows costs ms(R) = verify_ms[R − 1] (past the table: along its last step) + draft_ms.
    lengths() picks, for every R, the largest products (each sequence's fall along its drafts, so a prefix of each: the
    largest next one is exact), then the R with the most expected tokens per ms (the smallest on ties). learn() takes a
    sequence-round's labels: drafts 0 … n − 1 accepted (n = emitted − 1), then draft n rejected (n < k), or — every
    verified one accepted, k < drafts — whether the target's own next token is draft k (greedy: exactly its acceptance;
    sampled, one-hot q: drawn with p(x), its acceptance probability), so cut drafts keep getting labels. Rank 0 only:
    the lengths reach the engine as the round's caps (cap = k + 1; with P250, greedy sequences only)."""

    def __init__(self, block, verify_ms, draft_ms):
        v = [float(x) for x in verify_ms]
        if len(v) < 2 or min(v) <= 0.0 or float(draft_ms) < 0.0:
            raise ValueError(f"decode.verify_ms needs ≥ 2 positive ms (rows 1, 2, …), draft_ms ≥ 0: {verify_ms}, "
                             f"{draft_ms}")
        self.block, self.vms, self.dms = block, v, float(draft_ms)
        self.bins = {}  # confidence bin → [tested, accepted] (decayed)
        self.pos = [[0.0, 0.0] for _ in range(block)]  # draft position → [tested, accepted] (no head)
        self.k = [0] * (block + 1)  # sequence-rounds with drafts by verified drafts

    def ms(self, R):
        v = self.vms
        return (v[R - 1] if R <= len(v) else v[-1] + (R - len(v)) * (v[-1] - v[-2])) + self.dms

    def est(self, conf, n):
        """acceptance estimates of a sequence's first n drafts (conf: their confidence logits, or empty)"""
        if len(conf) >= n:
            out = []
            for c in conf[:n]:
                t, a = self.bins.get(math.floor(c / VC_BIN), (0.0, 0.0))
                out.append((a + VC_PRIOR * _sig(c)) / (t + VC_PRIOR))
            return out
        return [(a + VC_PRIOR * VC_P0) / (t + VC_PRIOR) for t, a in self.pos[:n]]

    def lengths(self, items):
        """items: per sequence (drafts it may verify, their estimates) → drafts each verifies"""
        B = len(items)
        R, E = B, float(B)
        p, nx, pick = [1.0] * B, [0] * B, []
        best, bm = E / self.ms(R), 0
        while True:
            c, g = -1, -1.0
            for i, (n, e) in enumerate(items):
                if nx[i] < n and p[i] * e[nx[i]] > g:
                    c, g = i, p[i] * e[nx[i]]
            if c < 0:
                break
            p[c], nx[c] = g, nx[c] + 1
            R, E = R + 1, E + g
            pick.append(c)
            if E / self.ms(R) > best:
                best, bm = E / self.ms(R), len(pick)
        k = [0] * B
        for c in pick[:bm]:
            k[c] += 1
        return k

    def learn(self, conf, drafts, k, toks):
        """one sequence-round: conf / drafts as they were, k verified, toks the engine's emitted tokens"""
        if not drafts:
            return
        self.k[k] += 1
        n = len(toks) - 1
        lab = [(i, True) for i in range(n)]
        if n < k:
            lab.append((n, False))
        elif k < len(drafts):
            lab.append((k, toks[-1] == drafts[k]))
        for i, ok in lab:
            xs = [self.pos[i]]
            if i < len(conf):
                xs.append(self.bins.setdefault(math.floor(conf[i] / VC_BIN), [0.0, 0.0]))
            for x in xs:
                x[0] += 1.0
                x[1] += float(ok)

    def tick(self):
        """a round's decay of every label"""
        for x in list(self.bins.values()) + self.pos:
            x[0] *= VC_DECAY
            x[1] *= VC_DECAY


def looping(tail):
    """Is the full tail (LOOP_SPAN tokens) periodic with a period of at most LOOP_PERIOD?"""
    if len(tail) < LOOP_SPAN:
        return False
    t = list(tail)
    return any(all(t[i] == t[i + p] for i in range(LOOP_SPAN - p)) for p in range(1, LOOP_PERIOD + 1))


def loop_room(tail):
    """How many more thinking tokens can come before the loop guard could fire, that token included: after j more, the
    full tail keeps the last LOOP_SPAN − j tokens it has now, so it can only be periodic once those already are (the
    longest periodic suffix now, over the periods ≤ LOOP_PERIOD)."""
    t, n, best = list(tail), len(tail), 0
    for p in range(1, LOOP_PERIOD + 1):
        k = min(p, n)
        while k < n and t[n - 1 - k] == t[n - 1 - k + p]:
            k += 1
        best = max(best, k)
    return max(1, LOOP_SPAN - best)


class Req:
    _n = 0

    def __init__(self, prompt, max_tokens, temp, top_k, top_p, seed, push, label=""):
        Req._n += 1
        self.id, self.label = Req._n, label
        self.prompt, self.max_tokens = prompt, max_tokens
        self.temp, self.top_k, self.top_p, self.seed = temp, top_k, top_p, seed
        self.push = push  # push(tokens: list[int], finish: str | None) from the scheduler thread
        self.cancelled = False
        self.slot = None
        self.state = "wait"  # wait → prefill → decode (⇄ inject) → done
        self.pf = 0  # next prompt position to run
        self.cached = 0
        self.last = None  # last emitted token (not yet run)
        self.n_out = 0
        self.t0, self.t_first = time.time(), None
        self.t_place = self.t_pf = self.t_sse = None  # timing marks (app.timing)
        self.t_chunk = 0.0  # when this request's last prefill chunk ran (prompts needing several chunks take turns)
        self.marks = []  # server.prefill_marks: (prompt position read, time) after each prefill chunk
        # thinking (set by the HTTP front for chat requests that think): budget in thinking tokens (None = none, 0 =
        # answer at once), tokens emitted while thinking, the last LOOP_SPAN of them (loop guard), why the server
        # closed the thinking (if it did)
        self.thinking, self.budget, self.n_think, self.forced = False, None, 0, None
        self.tail = collections.deque(maxlen=LOOP_SPAN)
        # runs[p]: how many thinking tokens in a row (ending at the newest) equal the one p before them — looping() /
        # loop_room() from these are the module functions over the tail, without scanning it
        self.runs = [0] * (LOOP_PERIOD + 1)
        # tool_choice required / named: force = the tokens to put right after </think> (thinking on),
        # prefix_out = the same tokens already appended to the prompt, emitted first (thinking off), stop_tok = end
        # the reply after this token (named, or parallel_tool_calls false)
        self.force, self.prefix_out, self.stop_tok, self.inj = None, None, None, None
        self.min_p, self.pen = 0.0, (1.0, 0.0, 0.0)  # min_p; (repetition, frequency, presence) penalties
        self.n_prompt = len(prompt)  # the prompt without tokens forced onto its end (tool_choice, thinking off)
        self.reuse = "reset"
        self.error = None  # why the server refused it (sent to the client)
        self.cp, self.cp_nodraft = None, False  # P168: copy state (copy_draft.State); a copy went on: no DFly drafts
        self.cpn = [0, 0, 0, 0]  # P168 copy rounds of this request: rounds, taken whole, rows verified, tokens emitted
        self.cend = None  # server.decode_chunk: the end of the prompt chunk being read in pieces

    @property
    def penalised(self):
        return self.pen != (1.0, 0.0, 0.0)

    def think_tok(self, t):
        """a thinking token into the loop guard's tail"""
        tail, runs, n = self.tail, self.runs, len(self.tail)
        for p in range(1, LOOP_PERIOD + 1):
            runs[p] = runs[p] + 1 if p <= n and tail[-p] == t else 0
        tail.append(t)

    def looping(self):
        """= looping(self.tail): the last LOOP_SPAN tokens are periodic with a period p ≤ LOOP_PERIOD (their
        LOOP_SPAN − p pairs p apart all equal)"""
        if len(self.tail) < LOOP_SPAN:
            return False
        r = self.runs
        return any(r[p] >= LOOP_SPAN - p for p in range(1, LOOP_PERIOD + 1))

    def loop_room(self):
        """= loop_room(self.tail): the longest periodic suffix of the tail is p + runs[p] for its period p"""
        n, r = len(self.tail), self.runs
        return max(1, LOOP_SPAN - max(min(n, p + r[p]) for p in range(1, LOOP_PERIOD + 1)))


class Slot:
    def __init__(self, i):
        self.i, self.hist, self.req, self.used = i, [], None, 0.0  # hist: the tokens the caches hold
        self.ck = {}  # P146: engine entry → (history position, pool chunks) of the slot's checkpoints


def _f32(x):
    """x rounded to float32 (past its range: ±inf)"""
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _gate_k(conf, k, gate):
    """P253: how many of the first k drafts the engine verifies — while Π_{j≤s} σ(conf_j) ≥ gate in float32 (dfly.cc
    spec_round: pr *= 1.f / (1.f + std::exp(-conf)); compared in double, redone in float32 when close)"""
    pr, g = 1.0, 0
    for c in conf[:k]:
        e = -c
        pr *= 1.0 / (1.0 + math.exp(e)) if e < 700.0 else 0.0
        if abs(pr - gate) <= 1e-5 * gate:  # near the gate: the engine's float32 chain exactly
            q = 1.0
            for cc in conf[:g + 1]:
                q = _f32(q * _f32(1.0 / _f32(1.0 + _f32(math.exp(min(-cc, 700.0))))))
            pr = q
        if pr < gate:
            break
        g += 1
    return g


def _lcp(a, b):
    """length of the common prefix of two token lists (compared in blocks: list equality runs in C)"""
    n, k, B = min(len(a), len(b)), 0, 4096
    while k < n and a[k:k + B] == b[k:k + B]:
        k += B
    if k >= n:
        return n
    while k < n and a[k] == b[k]:
        k += 1
    return k


class Scheduler:
    """run() is the engine loop; call it on the thread that initialised the engine."""

    def __init__(self, eng, eos, slots, ctx, chunk, think_end=None, loop_guard=True, block=0, kv=None,
                 checkpoints=8, checkpoint_every=8192, prefill_marks=False, copy=False, copy_rows=64, copy_match=8,
                 vcost=None, decode_chunk=0):
        self.eng, self.eos, self.ctx, self.chunk = eng, set(eos), ctx, chunk
        # server.decode_chunk: prompt rows a prefill step reads while other requests decode (0: the whole chunk)
        self.dchunk = max(MIN_PIECE, decode_chunk) if 0 < decode_chunk < chunk else 0
        # (request, tokens, finish) for the HTTP thread, in order; pushed by the pusher thread while a long engine call
        # runs (_flush), or here when the loop waits / returns
        self._out, self._ev, self._lk, self._pusher = collections.deque(), threading.Event(), threading.Lock(), None
        self.kv = kv  # kvguard.KvGuard: pool admission and the memory watch (None: neither)
        self.think_end, self.loop_guard = think_end, loop_guard
        self.block = block  # DFly2: draft tokens per round (0 = plain decoding; the engine's dfly_init has run)
        self.vc = vcost if block else None  # P230 verify_cost: a VerifyCost (None: every draft verified)
        self.peek = getattr(eng, "eng", eng)  # reads that change nothing (the drafts) skip the command link
        # P168 copy drafts (decode.copy, with DFly rounds): the matcher (rank 0 only; its drafts go as arguments)
        self.copy = Copier(copy_rows, copy_match) if copy and block else None
        self.slots = [Slot(i) for i in range(slots)]
        # P146 prefix_ckpt: checkpoints a slot (0 = none: a prompt leaving the history part-way reads from 0), the
        # prefill tokens between two (server.checkpoints / checkpoint_every); the engine's entries made (and emptied)
        on = checkpoints > 0 and bool(getattr(self.peek, "ckpt_on", lambda: False)())
        self.ck_n, self.ck_every = (checkpoints if on else 0), max(1, checkpoint_every)
        self.marks = prefill_marks  # server.prefill_marks: each prefill chunk waited for, its end time kept
        if self.ck_n:
            self.eng.ckpt_init(self.ck_n)
        # what a DFly round verifies (the engine's rule, for num_drafts): P250 prob_draft — a sampling sequence's
        # drawn drafts all, the cap cutting the emitted tokens only; P253 draft_gate — up to where Π σ(conf) < the gate
        # (the engine's HY4_DFLY_GATE, float32); the verified total is the engine's own count (spec_stats)
        po = getattr(self.peek, "patch_on", lambda n: False)
        self.pdraw = bool(block and po("prob_draft"))
        self.gate = None
        if block and po("draft_gate"):
            try:
                self.gate = _f32(float(os.environ.get("HY4_DFLY_GATE") or 0.25))
            except ValueError:  # (the engine's atof: 0)
                self.gate = 0.0
        self.vstats = getattr(self.peek, "spec_stats", None)
        self.vmiss = 0  # rounds whose verified drafts by _nver ≠ the engine's count (should stay 0)
        self.inbox = queue.Queue()
        self.waiting, self.running = [], []
        # running totals (also read by /metrics from the HTTP thread: plain int updates, no lock needed); drafts /
        # draft_tokens / accepted: vLLM's spec_decode_num_drafts / _num_draft_tokens / _num_accepted_tokens
        self.stats = {"requests": 0, "prompt": 0, "cached": 0, "out": 0, "drafts": 0, "draft_tokens": 0, "accepted": 0,
                      # DFly rounds only (not P168 copy rounds), per draft position i: sequence-rounds whose draft i
                      # was accepted (vLLM's spec_decode_num_accepted_tokens_per_pos) / verified
                      "acc_pos": [0] * block, "ver_pos": [0] * block,
                      "slot_pos": {}}  # the same by slot: [sequence-rounds, accepted × block, verified × block]
        # DFly rounds by verify rows (the engine's GPU-timed round parts, spec_stats): [rounds, sequences, verified
        # drafts, accepted drafts, ms verify, ms draft (the next round's drafts), ms accept + commit]
        self.vrows = {}
        # decode steps by sequences: [steps, ms inside the step, ms from this step's start to the next one's (only
        # when no prefill chunk ran in between), steps counted in that wall total]
        self.rstats = {}
        self._prev = None  # (B, start) of the last decode step, None after a prefill chunk
        self.draining, self.deadline, self.error = False, None, None

    def submit(self, r):
        self.inbox.put(r)

    # ---- stopping (called from other threads) ------------------------------------------------------------------
    def drain(self, deadline):
        """Stop when every request has ended; at `deadline` (time.time()) the rest are cut (finish as aborted). run()
        returns then. The loop is woken from a helper thread (a queue put must not run inside a signal handler)."""
        self.deadline = deadline
        self.draining = True
        self.inbox.put(None)

    def fail_all(self, msg):
        """The engine cannot go on (the other rank is gone): every request ends with an error."""
        self.error = msg
        for r in list(self.waiting) + list(self.running):
            r.push([], "error")
        while True:
            try:
                r = self.inbox.get_nowait()
            except queue.Empty:
                break
            if r is not None:
                r.push([], "error")

    def busy(self):
        return len(self.waiting) + len(self.running)

    def counts(self):
        return len(self.running), len(self.waiting) + self.inbox.qsize()

    def slot_status(self):
        """(slot, busy, tokens held) for /metrics"""
        return [(s.i, s.req is not None, len(s.hist)) for s in self.slots]

    # ---- slot choice and prefix reuse -------------------------------------------------------------------------
    def _place(self, r):
        """A free slot for r, by the most of the prompt its caches already hold: one whose whole history the prompt
        continues, or (P146) one's longest checkpoint at or below the common prefix of its history and the prompt
        (restored; a continuation wins a tie, then the slot idle longest); else a busy slot's such checkpoint, copied
        into the free slot idle longest; else that slot starts over. False: no free slot yet (or no memory: kvguard);
        None: refused (it got its error)."""
        free = [s for s in self.slots if s.req is None]
        if not free:
            return False
        P = r.prompt
        opts = []  # (positions kept, continuation, −used, slot, entry)
        for s in free:
            if s.hist:
                c = _lcp(s.hist, P)
                if c == len(s.hist) < len(P):
                    opts.append((c, 1, -s.used, s.i, None))
                else:
                    q, k = self._ck_at(s, c, len(P))
                    if q:
                        opts.append((q, 0, -s.used, s.i, k))
        n, cont, _, i, k = max(opts) if opts else (0, 0, 0, 0, None)
        best, src = self.slots[i], None
        for s in self.slots:  # P146: a busy slot's checkpoint that holds more, copied
            if s.req is not None and s.ck and max(p for p, _ in s.ck.values()) > n:
                q, kk = self._ck_at(s, _lcp(s.hist, P), len(P))
                if q > n:
                    n, cont, src, k = q, 0, s, kk
        if not n or src is not None:
            best = min(free, key=lambda s: s.used)
        if self.kv is not None:
            ok = self.kv.admit(self, r, best, 0 if src is not None else n, src)
            if not ok:
                return ok
        if cont:
            r.cached, r.reuse = n, "continued"
        elif src is not None and self.eng.ckpt_copy(best.i, src.i, k):
            best.hist, best.ck = src.hist[:n], {}
            r.cached, r.reuse = n, f"via slot {src.i}'s checkpoint"
        elif n and src is None:
            self.eng.ckpt_restore(best.i, k)
            best.hist, best.ck = best.hist[:n], {kk: v for kk, v in best.ck.items() if v[0] <= n}
            r.cached, r.reuse = n, "via checkpoint"
        else:
            self._reset(best)
            r.cached = 0
        s = r.slot = best
        s.req = r
        r.pf = r.cached
        if r.penalised:
            self.eng.pen_begin(s.i, r.prompt[:r.n_prompt])
        r.state, r.t_place = "prefill", time.time()
        return True

    def _reset(self, s):
        """slot s starts over (its caches and checkpoints back to the pool)"""
        self.eng.reset(s.i)
        s.hist, s.ck = [], {}

    # ---- P146 prefix checkpoints --------------------------------------------------------------------------------
    @staticmethod
    def _ck_at(s, c, L):
        """(position, entry) of slot s's longest checkpoint a prompt of L tokens sharing c with its history can start
        from (≤ c, < L: the prompt's last row still runs, for its logits), else (0, None)"""
        q, k = 0, None
        for kk, (p, _) in s.ck.items():
            if q < p <= c and p < L:
                q, k = p, kk
        return q, k

    def _ck_drop(self, s, k):
        self.eng.ckpt_drop(s.i, k)
        del s.ck[k]

    def _ck_take(self, s):
        """A checkpoint of slot s at its history (before a prompt's last row, a prefill chunk's end), if the pool has
        the chunks beyond the running requests' reservations; at the cap first the one adding the fewest positions over
        the one below goes (a tie: the lower one; never the newest)"""
        q = len(s.hist)
        # (any length: a short prompt's end is where its next turn leaves the history — the template drops the
        # reply's reasoning unless thinking is preserved — and the chunks come back first when the pool is short)
        if not self.ck_n or q < 1 or any(p == q for p, _ in s.ck.values()):
            return
        if len(s.ck) >= self.ck_n:
            # the newest is kept: a resent or edited prompt returns to the newest checkpoint below its end
            ps = sorted((p, k) for k, (p, _) in s.ck.items())
            self._ck_drop(s, min((p - (ps[j - 1][0] if j else 0), p, k) for j, (p, k) in enumerate(ps[:-1] or ps))[2])
        need = self.peek.ckpt_need(q)
        if self.kv is not None and not self.kv.ckpt_room(self, need):
            return
        k = next(k for k in range(self.ck_n) if k not in s.ck)
        if self.eng.ckpt_save(s.i, k):
            s.ck[k] = (q, need)

    # ---- prefill ------------------------------------------------------------------------------------------------
    def _next_prefill(self, pf):
        """The prompt whose next chunk runs: one that finishes within a chunk cuts in (fewest left first); else the
        one whose last chunk ran longest ago."""
        short = [r for r in pf if len(r.prompt) - r.pf <= self.chunk]
        if short:
            return min(short, key=lambda r: len(r.prompt) - r.pf)
        return min(pf, key=lambda r: r.t_chunk)

    def _args(self, rs, ctrs):
        """run()'s per-sequence sampling arguments (positional: the command link forwards no keywords)"""
        return ([r.temp for r in rs], [r.top_k for r in rs], [r.top_p for r in rs], [r.min_p for r in rs],
                [r.seed for r in rs], ctrs, [r.pen[0] for r in rs], [r.pen[1] for r in rs], [r.pen[2] for r in rs])

    def _prefill_chunk(self, r):
        """The next chunk of r's prompt: chunks of server.chunk rows from where it starts reading; with
        server.decode_chunk, while other requests decode, a piece of one (MIN_PIECE ≤ rows, the chunk's rest ≥
        MIN_PIECE) — checkpoints only at a chunk's end, so the same steps' worth as reading it whole"""
        s, P = r.slot, r.prompt
        c0 = r.pf
        if r.cend is None or r.cend <= c0:
            r.cend = min(len(P), c0 + self.chunk)
        c1 = r.cend
        if self.dchunk and c1 - c0 > self.dchunk and any(x.state in ("decode", "inject") for x in self.running):
            c1 = c0 + self.dchunk
            if r.cend - c1 < MIN_PIECE:
                c1 = r.cend
        # P146: the prompt's last row runs as a step of its own, after a checkpoint at len(P) − 1 — the same prompt sent
        # again (and a next turn that leaves the history at this prompt's end) restores there and runs that one row
        # (a checkpoint at the prompt's end can't serve it: its last row must run again for its logits)
        end1 = self.ck_n and len(P) >= 2 and c1 == len(P)
        if end1 and c1 - c0 >= 2:
            c1 = len(P) - 1
        n = c1 - c0
        self._flush()
        if c1 < len(P):
            self.eng.fill(P[c0:c1], list(range(c0, c1)), [s.i], [0, n])
            if self.marks:  # this chunk finished (rank 0's GPU only; the steps are in lockstep), then its time
                self.peek.sync()
                r.marks.append((c1, time.time()))
            s.hist += P[c0:c1]
            r.pf = c1
            if self.copy:
                self._copy_sync(s)
            if end1 or (self.ck_n and c1 == r.cend and
                        c1 - max((p for p, _ in s.ck.values()), default=0) >= self.ck_every):
                self._ck_take(s)  # P146: every checkpoint_every prefill tokens, and at len(P) − 1
            return
        if end1:
            self._ck_take(s)  # P146: at len(P) − 1 (the prompt's rest was one row: no fill before it)
        if self.block:  # DFly: a plain step (its logits row gathered), the first token and the first drafts from it
            self.eng.step(P[c0:c1], list(range(c0, c1)), [s.i], [0, n], False)
            t = self._begin(r)
        else:
            t = self.eng.run(P[c0:c1], list(range(c0, c1)), [s.i], [0, n], *self._args([r], [len(P)]))[0]
        s.hist += P[c0:c1]
        r.pf = c1
        if self.copy:
            self._copy_sync(s)
        r.t_pf = r.t_first = time.time()
        if self.marks:
            r.marks.append((c1, r.t_pf))
        r.state = "decode"
        self._deliver(r, t)
        if self.block:
            self._forced(r, t)

    # ---- decode -------------------------------------------------------------------------------------------------
    def _round(self, rs):
        t0 = time.perf_counter()
        B = len(rs)
        if self._prev is not None:
            x = self.rstats[self._prev[0]]
            x[2] += 1e3 * (t0 - self._prev[1])
            x[3] += 1
        pos = [len(r.slot.hist) for r in rs]
        self._flush()
        toks = self.eng.run([r.last for r in rs], pos, [r.slot.i for r in rs], list(range(B + 1)),
                            *self._args(rs, [p + 1 for p in pos]))
        x = self.rstats.setdefault(B, [0, 0.0, 0.0, 0])
        x[0] += 1
        x[1] += 1e3 * (time.perf_counter() - t0)
        self._prev = (B, t0)
        for r, t in zip(rs, toks):
            r.slot.hist.append(r.last)
            self._deliver(r, t)

    def _think(self, r, t):
        """Thinking budget / loop guard: t, or </think> in its place."""
        if r.thinking and self.think_end is not None:
            if t == self.think_end:
                r.thinking = False
            else:
                r.n_think += 1
                r.think_tok(t)
                why = ("budget" if r.budget is not None and r.n_think >= r.budget else
                       "loop" if self.loop_guard and r.looping() else None)
                if why and t not in self.eos:
                    t, r.thinking, r.forced = self.think_end, False, why
        return t

    def _deliver(self, r, t):
        """A new token t (not run yet): thinking budget / loop guard, tool_choice forcing, then out."""
        self._take(r, [t])

    def _take(self, r, toks):
        """New tokens, only the last one not run yet (a spec round's cap makes any token the server would change or end
        the reply on its last): thinking budget / loop guard, tool_choice forcing, then out."""
        out = [self._think(r, t) for t in toks]
        r.last = out[-1]
        if r.force and not r.thinking and r.last == self.think_end:  # the call's opening follows </think> at once
            r.state, r.inj, r.force = "inject", list(r.force), None
        self._emit(r, out)

    # ---- DFly2 -------------------------------------------------------------------------------------------------
    def _begin(self, r):
        """The last step's logits row 0 → r's first token (its sampling, counter = the token's position), then the
        drafts for its first round from that row."""
        if self.copy:
            self.copy.stop(r)
            r.cp_nodraft = False
        return self.eng.spec_begin(r.slot.i, r.temp, r.seed, 0, r.top_k, r.top_p, r.min_p, r.pen[0], r.pen[1], r.pen[2],
                                   True)

    def _forced(self, r, t):
        """The server put another token in place of t (a forced </think>): the engine's last token becomes that one
        and its drafts go (they followed t; no target row has produced the forced token) — the next round verifies
        none, and drafting resumes from its row."""
        if r.state == "decode" and r.last != t:
            self.eng.spec_last(r.slot.i, r.last)
            if self.copy:
                self.copy.stop(r)
                r.cp_nodraft = False

    def _cap(self, r, drafts):
        """Tokens r's next round may emit: up to max_tokens and the context's end (its rows stay below ctx), to the
        thinking budget's and the loop guard's first possible forced token, and to the first draft that would end the
        reply (an end token, the one-call stop token) or, with tool_choice forcing pending, close the thinking (draft i
        is emitted as token i + 1). drafts: the round's (DFly's or a copy's)."""
        cap = max(1, min(r.max_tokens - r.n_out, self.ctx - len(r.slot.hist)))
        if r.thinking and self.think_end is not None:
            if r.budget is not None:
                cap = min(cap, max(1, r.budget - r.n_think))
            if self.loop_guard:
                cap = min(cap, r.loop_room())
        end = self.think_end if r.force and r.thinking else None
        for i, d in enumerate(drafts[:cap - 1]):
            if d in self.eos or d == r.stop_tok or d == end:
                return i + 1
        return cap

    def _nver(self, r, drafts, cap, conf):
        """drafts the engine verifies for r this round (dfly.cc spec_round's rule): min(drafts, cap − 1) — P250: all of
        a sampling sequence's drawn drafts —, then P253's gate on their confidences"""
        k = len(drafts) if self.pdraw and r.temp > 0 else min(len(drafts), cap - 1)
        if self.gate is not None and k > 0 and len(conf) >= k:
            k = _gate_k(conf, k, self.gate)
        return k

    def _count(self, verified, toks):
        """/metrics' speculative counters for one sequence's round (verified drafts, its emitted tokens: the accepted
        ones + the target's own)"""
        if verified:
            st = self.stats
            st["drafts"] += 1
            st["draft_tokens"] += verified
            st["accepted"] += len(toks) - 1

    def _spec_round(self, rs):
        """One DFly round over the decoding sequences: verify, accept, roll back, draft the next round. (P168: one
        request alone whose reply repeats its history: a copy round instead.)"""
        t0 = time.perf_counter()
        B = len(rs)
        if self._prev is not None:
            x = self.rstats[self._prev[0]]
            x[2] += 1e3 * (t0 - self._prev[1])
            x[3] += 1
        if self.copy:
            if B == 1 and self._copy_round(rs[0], t0):
                return
            nd = [r for r in rs if r.cp_nodraft]  # a copy that went on made no drafts: from its verify row now
            for r in nd:
                r.cp_nodraft = False
            if nd:
                self.eng.spec_draft([r.slot.i for r in nd])
        peek = self.peek
        ds = [list(peek.spec_drafts(r.slot.i)) for r in rs]
        caps = [self._cap(r, d) for r, d in zip(rs, ds)]
        vc = self.vc
        cf = [list(peek.spec_conf(r.slot.i)) for r in rs] if vc or self.gate is not None else None
        if vc:  # P230: the round's verify lengths (cap k + 1: k drafts, at most k + 1 tokens — what verifying k emits)
            ns = [min(len(d), c - 1) for d, c in zip(ds, caps)]
            ks = vc.lengths([(n, vc.est(f, n)) for n, f in zip(ns, cf)])
            # (P250: a sampling sequence's drawn drafts are verified whole by the engine, the cap cutting only what it
            # emits — P230 leaves those as they are: a length picked from their confidences would bias the sampling)
            caps = [c if self.pdraw and r.temp > 0 else min(c, k + 1) for r, c, k in zip(rs, caps, ks)]
        nv = [self._nver(r, d, c, cf[i] if cf else ()) for i, (r, d, c) in enumerate(zip(rs, ds, caps))]
        e0 = self.vstats(False) if self.vstats else None
        self._flush()
        outs = self.eng.spec_round([r.slot.i for r in rs], True, caps)
        x = self.rstats.setdefault(B, [0, 0.0, 0.0, 0])
        x[0] += 1
        x[1] += 1e3 * (time.perf_counter() - t0)
        self._prev = (B, t0)
        if e0 is not None:  # the engine's own count of the drafts it verified (P250 / P253 choose them)
            e1 = self.vstats(False)
            de = {k: e1.get(k, 0) - e0.get(k, 0) for k in ("verified", "accepted", "rows", "ms_verify", "ms_draft",
                                                           "ms_accept", "ms_commit")}
            dv = int(de["verified"])
            y = self.vrows.setdefault(int(de["rows"]), [0, 0, 0, 0, 0.0, 0.0, 0.0])
            y[0] += 1
            y[1] += B
            y[2] += dv
            y[3] += int(de["accepted"])
            y[4] += de["ms_verify"]
            y[5] += de["ms_draft"]
            y[6] += de["ms_accept"] + de["ms_commit"]
            if dv != sum(nv):
                self.vmiss += 1
                if self.vmiss == 1:
                    qlog.warn("spec", f"verified drafts: the engine {dv}, the server's rule {sum(nv)} (counted as the "
                                      "engine's; num_drafts may be off)")
            self.stats["draft_tokens"] += dv - sum(nv)  # (_count adds the per-sequence ones below)
        if vc:
            vc.tick()
            for d, c, f, toks in zip(ds, caps, cf, outs):
                vc.learn(f, d, min(len(d), c - 1), toks)
        ap, vp, sa = self.stats["acc_pos"], self.stats["ver_pos"], self.stats["slot_pos"]
        for r, k, toks in zip(rs, nv, outs):
            self._count(k, toks)
            for i in range(min(k, len(vp))):
                vp[i] += 1
            z = sa.setdefault(r.slot.i, [0] + [0] * (2 * len(ap)))  # [sequence-rounds, accepted / verified a position]
            z[0] += 1
            for i in range(min(k, len(ap))):
                z[1 + len(ap) + i] += 1
            for i in range(min(len(toks) - 1, len(ap))):
                ap[i] += 1
                z[1 + i] += 1
            r.slot.hist.append(r.last)
            r.slot.hist += toks[:-1]
            self._take(r, toks)
            self._forced(r, toks[-1])

    def _copy_sync(self, s):
        t = time.perf_counter()
        self.copy.sync(s)
        self.copy.t["chunk"] += time.perf_counter() - t
        self.copy.c["chunk"] += 1

    def _copy_round(self, r, t0):
        """P168: r decodes alone — when its reply repeats its history (copy_draft.Copier), one round verifying the
        source's next tokens (cut to the round's cap) → True; else False (a DFly round)."""
        cp, t1 = self.copy, time.perf_counter()
        m = cp.propose(r)  # (source, width + 1 tokens)
        if m:
            src, prop = m
            cap = self._cap(r, prop)
            k = min(len(prop) - 1, cap - 1)
        if not m or k < MIN_COPY:
            if m:
                cp.stop(r)
            cp.t["miss"] += time.perf_counter() - t1
            cp.c["miss"] += 1
            return False
        cp.t["hit"] += time.perf_counter() - t1
        cp.c["hit"] += 1
        # follow: the source's token after the copy — when the model's next token is it too, the copy goes on (the
        # engine makes no DFly drafts); not at the cap (the server may end the reply or change that token there)
        follow = prop[k] if k + 1 < cap else -1
        self._flush()
        toks = self.eng.spec_copy(r.slot.i, prop[:k], cap, follow, True)
        go = follow >= 0 and len(toks) == k + 1 and toks[-1] == follow
        r.cp_nodraft = go
        x = self.rstats.setdefault(1, [0, 0.0, 0.0, 0])
        x[0] += 1
        x[1] += 1e3 * (time.perf_counter() - t0)
        self._prev = (1, t0)
        self._count(k, toks)
        r.slot.hist.append(r.last)
        r.slot.hist += toks[:-1]
        cp.after(r, src, k, toks, go)
        n = r.cpn
        n[0], n[1], n[2], n[3] = n[0] + 1, n[1] + (len(toks) == k + 1), n[2] + k + 1, n[3] + len(toks)
        self._take(r, toks)
        self._forced(r, toks[-1])
        return True

    def _inject(self, r):
        """Forced tokens T after the last token: [last] + T[:-1] run like a prompt chunk, T[-1] is the new last.
        DFly: [last] + T in one step, whose last row gives the token after T and the drafts (as a prompt's last chunk)."""
        s, T = r.slot, r.inj
        p = len(s.hist)
        self._flush()
        if self.block:
            ids = [r.last] + T
            if r.penalised:  # a spec sequence's last token is counted with its round: here, with the forced ones
                self.eng.pen_add(s.i, ids)
            self.eng.step(ids, list(range(p, p + len(ids))), [s.i], [0, len(ids)], False)
            s.hist += ids
            t = self._begin(r)
            r.state, r.inj = "decode", None
            self._emit(r, list(T))
            if r.state == "decode":
                self._deliver(r, t)
                self._forced(r, t)
            return
        ids = [r.last] + T[:-1]
        self.eng.fill(ids, list(range(p, p + len(ids))), [s.i], [0, len(ids)])
        s.hist += ids
        if r.penalised:  # forced tokens count as generated ones (the sampled ones were counted when drawn)
            self.eng.pen_add(s.i, T)
        r.last, r.state, r.inj = T[-1], "decode", None
        self._emit(r, list(T))

    def _emit(self, r, toks):
        if r.state == "done":
            return
        if r.prefix_out:  # tool_choice forcing, thinking off: the forced tokens ended the prompt; they go out first
            toks, r.prefix_out = list(r.prefix_out) + list(toks), None
        out, fin = [], None
        for t in toks:
            if t in self.eos:  # not sent, but a generated token (usage counts it, as vLLM)
                r.n_out += 1
                fin = "stop"
                break
            out.append(t)
            r.n_out += 1
            if t == r.stop_tok:  # one call, nothing after it
                fin = "stop"
                break
            if r.n_out >= r.max_tokens:
                fin = "length"
                break
        self._push(r, out, fin)
        if fin:
            self._finish(r, fin)

    def _push(self, r, toks, fin):
        """tokens / the finish for r's HTTP side, pushed (in order) by the next _flush"""
        self._out.append((r, toks, fin))

    def _flush(self, now=False):
        """The held pushes out: right before a long engine call the pusher thread is woken — it pushes while the
        engine runs (GIL released), so neither its pushes (each wakes the HTTP loop: a GIL release) nor the HTTP
        thread's token work fall between two rounds; now (the loop waits / returns, or no pusher): here."""
        if not self._out:
            return
        if now or self._pusher is None:
            with self._lk:
                self._drain()
        else:
            self._ev.set()

    def _drain(self):
        out = self._out
        while out:
            r, t, f = out.popleft()
            try:
                r.push(t, f)
            except Exception as e:  # (the HTTP loop is gone: shutting down)
                qlog.warn("req", f"#{r.id}: tokens not delivered ({e})", key="push")

    def _pushes(self):
        """the pusher thread"""
        while True:
            self._ev.wait()
            self._ev.clear()
            if self._pusher is None:
                return
            time.sleep(PUSH_DELAY_S)
            with self._lk:
                self._drain()

    def _pusher_on(self, on):
        if on and self._pusher is None:
            self._pusher = threading.Thread(target=self._pushes, daemon=True, name="push")
            self._pusher.start()
        elif not on and self._pusher is not None:
            t, self._pusher = self._pusher, None
            self._ev.set()
            t.join()
            self._flush(True)

    def _finish(self, r, why):
        r.state = "done"
        if r in self.running:
            self.running.remove(r)
        r.slot.req, r.slot.used = None, time.time()
        dt = time.time() - (r.t_first or time.time())
        tps = (r.n_out - 1) / dt if r.n_out > 1 and dt > 0 else 0.0
        st = self.stats
        st["requests"] += 1
        st["prompt"] += len(r.prompt)
        st["cached"] += r.cached
        st["out"] += r.n_out
        ttft = (r.t_first - r.t0) if r.t_first else float("nan")
        via = f" {r.reuse}" if r.cached else ""
        line = (f"#{r.id}{' ' + r.label if r.label else ''} · prompt {len(r.prompt):,} (reused {r.cached:,}{via}) · "
                f"first token {ttft:.2f} s · output {r.n_out:,} · {tps:.1f} tok/s · {why}"
                + (f" · placed after {r.t_place - r.t0:.2f} s" if r.t_place and r.t_place - r.t0 >= PLACE_RETRY_S
                   else "")
                + (f" · thinking closed ({r.forced})" if r.forced else "")
                + (f" · copy {r.cpn[0]} rounds ({r.cpn[1]} whole, {r.cpn[3]:,} tokens of {r.cpn[2]:,} rows)"
                   if r.cpn[0] else ""))
        (qlog.ok if why in ("stop", "length") else qlog.warn)("req", line)
        if r.marks and r.t_place:  # server.prefill_marks: time to first token of a cold prompt of each length
            want = [L for L in (8192, 32768, 131072, 262144, 524288) if r.cached < L < r.marks[-1][0]] + [r.marks[-1][0]]
            pts = [next(m for m in r.marks if m[0] >= L) for L in want]
            ts = [r.t_place] + [t for _, t in r.marks]
            ms = sorted(1e3 * (b - a) for a, b in zip(ts, ts[1:]))  # each chunk's (piece's) wall ms
            qlog.info("prefill", f"#{r.id} read from {r.cached:,}: " + " · ".join(
                f"{p:,} {t - r.t_place:.1f} s ({(p - r.cached) / max(t - r.t_place, 1e-9):,.0f} tok/s)" for p, t in pts)
                + f" · {len(ms)} chunks, ms min {ms[0]:.0f} / median {ms[len(ms) // 2]:.0f} / max {ms[-1]:.0f}")

    # ---- loop ------------------------------------------------------------------------------------------------
    def run(self):
        """The engine loop. Returns after drain() once no request is left (or the deadline cut them)."""
        sys.setswitchinterval(GIL_SWITCH_S)
        self._pusher_on(True)
        try:
            self._loop()
        finally:
            self._pusher_on(False)

    def _loop(self):
        while True:
            try:
                # idle (nothing runs — requests waiting for memory too): wait for a request, the memory watch's
                # next read or a drain; else take what came without waiting
                block = not (self.running or self.draining)
                if block:
                    self._flush(True)
                while True:  # (kvguard: idle, the loop still wakes for the memory watch)
                    # (a request waiting to be placed: retried within PLACE_RETRY_S — the memory watch alone would
                    # sleep kv.poll_s before the next try)
                    r = self.inbox.get(block=block, timeout=PLACE_RETRY_S if block and self.waiting else
                                       self.kv.poll_s if block and self.kv is not None else None)
                    if r is not None:  # None: a wake-up (drain)
                        self.waiting.append(r)
                    block = False
            except queue.Empty:
                pass
            if self.kv is not None:
                self.kv.poll(self)
            if self.draining and time.time() >= self.deadline:
                for r in list(self.waiting) + list(self.running):
                    r.cancelled = True  # cut below, like a client that went away (finish: abort)
            for r in [r for r in self.waiting + self.running if r.cancelled and r.state != "done"]:
                if r in self.waiting:
                    self.waiting.remove(r)
                    r.state = "done"
                    self._push(r, [], "abort")
                else:
                    self._push(r, [], "abort")
                    self._finish(r, "abort")
            if self.draining and not (self.waiting or self.running):
                return
            while self.waiting:
                got = self._place(self.waiting[0])
                if got is None:  # refused (it got its error)
                    self.waiting.pop(0)
                    continue
                if not got:
                    break
                self.running.append(self.waiting.pop(0))
            pf = [r for r in self.running if r.state == "prefill"]
            if pf:
                r = self._next_prefill(pf)
                r.t_chunk = time.time()
                self._kv_call(self._prefill_chunk, r)
                self._prev = None
            inj = [r for r in self.running if r.state == "inject"]
            # (rows: [last] + T[:-1]; DFly [last] + T, then the drafts' block + 1 rows at the next anchor)
            for r in self._kv_grow([(r, len(r.inj) + (2 + self.block if self.block else 0)) for r in inj]):
                self._kv_call(self._inject, r)
                self._prev = None
            # (rows: one a sequence; a DFly round 1 + its drafts ≤ 1 + block, P168: a copy round ≤ copy_rows — then the
            # next drafts' block + 1 rows at the new anchor, written into the target's cache rows past the history)
            dec = [r for r in self.running if r.state == "decode"]
            v = max(1 + self.block, self.copy.wmax + 1) if self.copy and len(dec) == 1 else 1 + self.block
            n = v + 1 + self.block if self.block else 1
            dec = self._kv_grow([(r, n) for r in dec])
            if dec:
                self._kv_call(self._spec_round if self.block else self._round, dec)

    # ---- memory (kvguard) ---------------------------------------------------------------------------------------
    def _kv_grow(self, items):
        """[(request, rows it is about to run)] → the requests that go on (kvguard: a reply past its reservation takes
        more, or ends with "length" when the pool is full)"""
        return self.kv.grow(self, items) if self.kv is not None else [r for r, _ in items]

    def _kv_call(self, fn, arg):
        """fn(arg); with kvguard the engine's "KV pool full" ends that slot's request instead of the server"""
        return self.kv.call(self, fn, arg) if self.kv is not None else fn(arg)
