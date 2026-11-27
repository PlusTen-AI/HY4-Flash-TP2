#!/usr/bin/env python3
"""sched_dfly.py — the server's scheduler (server/scheduler.py) with DFly2 rounds against a CPU fake engine: no GPU, no
model, seconds. Run (any machine with Python 3; the image: tools/agent.sh <name> python3 engine/tests/sched_dfly.py).

FakeEngine stands in for the engine binding exactly as scheduler.py's "Engine calls" define it, and checks the rules
the real engine relies on (each failure raises): positions continue each slot's history, no row at or past the
context, a run's counter is its token's position, verify = min(drafts, cap − 1) and the emitted tokens ≤ cap, drafts
only from a target row that produced the anchor (spec_draft after spec_last raises), penalties only after pen_begin,
spec_begin only for a row of the last step, the KV pool's chunks (KvFull before anything changed), checkpoints only
restored over the positional rows they were taken on. Its target is a pure function of the prefix (and the seed when
sampling): an induction rule (the last 6 tokens seen before → the token that followed them; so replies copy and loop)
else a hash of the whole prefix (rare end and </think> tokens) — so any history the scheduler gets wrong changes every
later token. Its drafter proposes the target's own next 5 tokens, the first `accept(slot, pos, round)` of them right,
with confidence logits (spec_conf) that rank them: ~+2 for the right ones, ~−1 for the first wrong, ~−2.5 after it
(± 1 hashed noise; conf=False: none, the P230 per-position fallback).

Segments (each prints one line; the last line says PASS or FAIL):
  accept   one request, greedy and sampled, accept patterns all / none / cycling / hashed: tokens = plain decoding's,
           the engine's history = the scheduler's after every round, accepted = min(pattern, verified) every round,
           the first round after the prefill verifies 5 (drafts straight from the prefill's last row)
  forced   thinking budget, budget 0 (the first token forced), loop guard (copy on), tool_choice forcing after a forced
           </think> with a stop token: tokens = plain's; 0-draft rounds = forced tokens the reply goes on after (the
           forced token's round verifies none, the next one drafts again); no missed drafts
  copy     a reply that copies its prompt: copy rounds, then a second request arriving (rounds of 2: no copies; the
           copy that went on drafts from its verify row through spec_draft): both = plain's; copy rounds > 0, spec_draft
           after a copy > 0
  multi    4 slots, 7 requests arriving by rounds (thinking budget, sampled, penalised, a 3-chunk prompt, tool forcing,
           budget 0, thinking off with forced call tokens on the prompt's end), EOS drafts now and then: each = its plain
           decoding alone; B = 1 … 4 rounds seen
  pieces   server.decode_chunk: a long prompt arriving while another request decodes is read in pieces (≥ MIN_PIECE
           rows, inside the base's chunks, a round between two); both = plain's
  ctxend   a reply that runs to the context's end (max_tokens = context − prompt, as the HTTP front sets it): no row at
           the context, the drafts stop near it, tokens = plain's
  metrics  every segment: the scheduler's vLLM counters (num_drafts / num_draft_tokens / num_accepted_tokens) = the
           engine's own counts; rounds verifying 0 not counted
The segments above run twice: the base (every draft verified), then with P230 verify_cost (scheduler.VerifyCost at
serve.toml's default ms: lengths chosen per round; "accept" then checks the first round verifies ≤ 5).
  vcost    P230 on vs off directly: one request (greedy and sampled, hashed accepts), 4 requests together (joint
           lengths), the confidence head and the per-position fallback: tokens identical, verified drafts fewer with the
           patch, lengths 0 … 5 all seen, accepted ≤ verified; and the joint choice against brute force over every
           (k_1 … k_B) on random estimates (B ≤ 3)"""
import math
import os
import queue
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]

# Hy4's ids (notes/template.md): eos <｜hy_end｜>, </think>, <tool_call> / </tool_call>
EOS, THINK_END, CALL, CALL_END = 120025, 120030, 120033, 120034
V = 120832
M64 = (1 << 64) - 1
GRAM = 6                 # the fake target's induction context
BASE, SPAN = 1000, 50000  # its ordinary tokens
CHUNK = 2 << 20          # KV pool chunk (core/kv_pool.h)
KV_SLACK = 256           # rows the engine maps past a sequence's end (model.cc kKvSlack)


def _decode_ms():
    """serve.toml's [decode] verify_ms / draft_ms (P230's cost table)"""
    import tomllib
    with open(os.path.join(ROOT, "serve.toml"), "rb") as f:
        d = tomllib.load(f)["decode"]
    return d["verify_ms"], d["draft_ms"]


VERIFY_MS, DRAFT_MS = _decode_ms()


def mix(a, b):
    x = (a * 0x9E3779B97F4A7C15 + b + 0x632BE59BD9B4E019) & M64
    x ^= x >> 29
    x = (x * 0xBF58476D1CE4E5B9) & M64
    return x ^ (x >> 32)


def chunks(nbytes):
    return -(-nbytes // CHUNK)


def wrong(t):
    """a draft that is not the target's token t (and no special token)"""
    return BASE + (t - BASE + 1) % SPAN if BASE <= t < BASE + SPAN else BASE


class Hist:
    """one slot's cache rows as tokens: prefix hashes (the rows' 'logits' prints) and the 6-gram index"""

    def __init__(self, toks=()):
        self.toks, self.ph, self.ends = [], [], {}
        for t in toks:
            self.append(t)

    def __len__(self):
        return len(self.toks)

    def append(self, t):
        n = len(self.toks)
        self.toks.append(t)
        self.ph.append(mix(self.ph[-1] if n else 0x1234, t))
        if n + 1 >= GRAM:
            self.ends.setdefault(tuple(self.toks[n + 1 - GRAM:]), []).append(n)

    def truncate(self, n):
        while len(self.toks) > n:
            m = len(self.toks) - 1
            if m + 1 >= GRAM:
                g = tuple(self.toks[m + 1 - GRAM:])
                lst = self.ends[g]
                assert lst[-1] == m
                lst.pop()
                if not lst:
                    del self.ends[g]
            self.toks.pop()
            self.ph.pop()

    def target(self, seed, temp):
        """the token the target draws at position len(self) (greedy, or sampled with seed: keyed by the prefix)"""
        n = len(self.toks)
        if n >= GRAM:
            lst = self.ends.get(tuple(self.toks[n - GRAM:]))
            if lst and len(lst) >= 2:
                return self.toks[lst[-2] + 1]
        h = mix(self.ph[-1] if n else 0, (seed + 1) if temp > 0 else 0)
        if h % 1999 == 3:
            return EOS
        if h % 389 == 1:
            return THINK_END
        return BASE + h % SPAN


def fp(x):
    return mix(x, 0xF00D)


class Seq:
    """the binding's SpecSeq: last (emitted, not run) at pos, the drafts the next round verifies, whether the kept
    draft source (the target row at pos − 1) produced `last`"""

    def __init__(self, slot, pos, last, temp, seed, pen):
        self.slot, self.pos, self.last, self.temp, self.seed, self.pen = slot, pos, last, temp, seed, pen
        self.drafts, self.src_tok, self.src_ok, self.rounds = [], last, True, 0


class FakeEngine:
    def __init__(self, slots, ctx, block=5, accept=None, eos_draft=0, pool=False, mem=(60.0, 60.0), ckpt=True,
                 delay=0.0, conf=True):
        self.S, self.ctx, self.block = slots, ctx, block
        self.conf = conf  # spec_conf gives confidence logits (False: none, as a checkpoint without the head)
        self.delay = delay  # seconds a decode round takes (tests whose other threads watch the scheduler)
        self.accept = accept or (lambda slot, pos, n: block)
        self.eos_draft = eos_draft  # every n-th drafting: an EOS draft at the first wrong place
        self.h = [Hist() for _ in range(slots)]
        self.sq, self.pen = {}, [False] * slots
        self.last_step = None
        self.n = Counter()   # calls and events
        self.log = []        # (slot, verified, accepted, pattern) per sequence-round
        self.first_k = []    # verified drafts of each sequence's first round
        self.lg = []         # the last verify's row prints
        # P125 pool (off: kv_on false) and P146 checkpoints
        self.pool, self.mem0, self.total = pool, list(mem), 0
        self.held, self.cover = [0] * slots, [0] * slots
        self.ck_ok, self.ck = ckpt and pool, [[] for _ in range(slots)]
        self.cap_rows = ctx + KV_SLACK

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _seq(self, s):
        q = self.sq.get(s)
        if q is None:
            raise RuntimeError(f"slot {s} has no speculative sequence (spec_begin)")
        if q.pos != len(self.h[s]):
            raise RuntimeError(f"slot {s}: sequence at {q.pos}, caches hold {len(self.h[s])}")
        return q

    def _pen(self, s, rep, freq, pres):
        on = rep != 1.0 or freq != 0.0 or pres != 0.0
        if on and not self.pen[s]:
            raise RuntimeError(f"slot {s}: penalties without pen_begin")
        return on

    def _draft(self, q):
        """the drafter's block for anchor q.last at q.pos (from the kept source)"""
        self.n["drafting"] += 1
        q.drafts = []
        if q.pos + self.block + 1 > self.ctx:  # the block would pass the cache rows: none (vLLM's rule)
            self.n["end"] += 1
            return
        h, n0 = self.h[q.slot], len(self.h[q.slot])
        h.append(q.last)
        true = []
        for _ in range(self.block):
            t = h.target(q.seed, q.temp)
            true.append(t)
            h.append(t)
        h.truncate(n0)
        a = max(0, min(self.block, self.accept(q.slot, q.pos, self.n["drafting"])))
        d = list(true)
        if a < self.block:
            d[a] = EOS if self.eos_draft and self.n["drafting"] % self.eos_draft == 0 and true[a] != EOS else wrong(true[a])
        q.drafts, q.a = d, a
        u = [(mix(q.pos, 100 + i) % 2001) / 1000.0 - 1.0 for i in range(self.block)]
        q.conf = [(2.0 if i < a else -1.0 if i == a else -2.5) + u[i] for i in range(self.block)] if self.conf else []

    def _verify(self, q, drafts, cap):
        """rows [last, drafts…] at q.pos …: the accepted drafts + the target's own token (the history keeps their rows)"""
        k = len(drafts)
        cap = cap if cap > 0 else k + 1  # (0: no cap — the tests' teacher-forced copies)
        if k > cap - 1:
            raise RuntimeError(f"slot {q.slot}: {k} drafts verified with cap {cap}")
        if q.pos + k >= self.ctx:
            raise RuntimeError(f"slot {q.slot}: verify rows up to {q.pos + k} ≥ context {self.ctx}")
        self._ensure([q.slot], [q.pos + k + 1])
        h = self.h[q.slot]
        h.append(q.last)
        x, self.lg = h.ph[-1], [fp(h.ph[-1])]
        for d in drafts:
            x = mix(x, d)
            self.lg.append(fp(x))
        out = []
        for d in drafts:
            t = h.target(q.seed, q.temp)
            if t != d:
                break
            out.append(t)
            h.append(t)
        out.append(h.target(q.seed, q.temp))
        if len(out) > cap:
            raise RuntimeError(f"slot {q.slot}: {len(out)} tokens > cap {cap}")
        q.pos += len(out)
        q.last = q.src_tok = out[-1]
        q.src_ok, q.drafts = True, []
        return out

    def _rows(self, ids, pos, slot, ss):
        ends = []
        for b, s in enumerate(slot):
            p = pos[ss[b]:ss[b + 1]]
            if p != list(range(len(self.h[s]), len(self.h[s]) + len(p))):
                raise RuntimeError(f"slot {s}: rows at {p[:1]}… do not continue its history {len(self.h[s])}")
            if p[-1] >= self.ctx:
                raise RuntimeError(f"slot {s}: row {p[-1]} ≥ context {self.ctx}")
            ends.append(p[-1] + 1)
        self._ensure(slot, ends)
        for b, s in enumerate(slot):
            for t in ids[ss[b]:ss[b + 1]]:
                self.h[s].append(t)

    # ---- the binding (scheduler.py "Engine calls") -------------------------------------------------------------
    def reset(self, s):
        self.h[s] = Hist()
        self.sq.pop(s, None)
        self.held[s] = self.cover[s] = 0
        self.ck[s] = [None] * len(self.ck[s])

    def history(self, s):
        return len(self.h[s])

    def fill(self, ids, pos, slot, ss):
        self.n["fill"] += 1
        self._rows(ids, pos, slot, ss)
        self.last_step = None

    def step(self, ids, pos, slot, ss, all_logits):
        self.n["step"] += 1
        self._rows(ids, pos, slot, ss)
        self.last_step = list(slot)
        if all_logits:
            return [fp(self.h[s].ph[p]) for b, s in enumerate(slot) for p in pos[ss[b]:ss[b + 1]]]
        return [fp(self.h[s].ph[-1]) for s in slot]

    def run(self, ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres):
        self.n["run"] += 1
        for b, s in enumerate(slot):
            self._pen(s, rep[b], freq[b], pres[b])
        self._rows(ids, pos, slot, ss)
        out = []
        for b, s in enumerate(slot):
            if ctr[b] != len(self.h[s]):
                raise RuntimeError(f"slot {s}: counter {ctr[b]} is not the token's position {len(self.h[s])}")
            out.append(self.h[s].target(seed[b], temp[b]))
        self.last_step = None
        return out

    def pen_begin(self, s, prompt):
        self.pen[s] = True

    def pen_add(self, s, toks):
        self.n["pen_add"] += len(toks)

    def sync(self):
        pass

    def patch_on(self, name):
        # (P250 prob_draft's / P253 draft_gate's verify rules are not modelled: every draft up to the cap is verified)
        return name not in ("prob_draft", "draft_gate")

    def close(self):
        pass

    def dfly_init(self):
        self.n["dfly_init"] += 1

    def engram_init(self):
        self.n["engram_init"] += 1

    def spec_begin(self, s, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft):
        if self.last_step is None or lrow >= len(self.last_step) or self.last_step[lrow] != s:
            raise RuntimeError(f"spec_begin: slot {s} is not row {lrow} of the last step")
        q = Seq(s, len(self.h[s]), 0, temp, seed, self._pen(s, rep, freq, pres))
        q.last = q.src_tok = self.h[s].target(seed, temp)
        self.sq[s] = q
        if draft:
            self._draft(q)
        return q.last

    def spec_drafts(self, s):
        return list(self.sq[s].drafts)

    def spec_conf(self, s):
        q = self.sq[s]
        return list(getattr(q, "conf", [])) if q.drafts else []

    def spec_last(self, s, tok):
        q = self._seq(s)
        q.last, q.drafts = tok, []
        q.src_ok = tok == q.src_tok
        self.n["spec_last"] += 1

    def spec_draft(self, slots):
        for s in slots:
            q = self._seq(s)
            if not q.src_ok:
                raise RuntimeError(f"DFly: slot {s}: no target row produced its anchor — the drafts cannot start there")
            if q.drafts:
                self.n["redraft"] += 1
            self.n["spec_draft"] += 1
            self._draft(q)

    def _count(self, q, k, out, a=None):
        self.n["emitted"] += len(out)
        if k:
            self.n["seqs"] += 1
            self.n["verified"] += k
            self.n["accepted"] += len(out) - 1
        if q.rounds == 0:
            self.first_k.append(k)
        q.rounds += 1
        self.log.append((q.slot, k, len(out) - 1, a))

    def spec_round(self, slots, draft_next, caps):
        if len(set(slots)) != len(slots) or len(caps) != len(slots):
            raise RuntimeError("spec_round: slots / caps")
        qs = [self._seq(s) for s in slots]
        if self.delay:
            time.sleep(self.delay)
        self._ensure(slots, [q.pos + min(len(q.drafts), c - 1) + 1 for q, c in zip(qs, caps)])
        self.n["rounds"] += 1
        self.n[f"B{len(slots)}"] += 1
        outs, lg = [], []
        for q, c in zip(qs, caps):
            if not q.drafts:
                self.n["zero" if not q.src_ok else "missed" if q.pos + self.block + 1 <= self.ctx else "zero_end"] += 1
            d = q.drafts[:max(0, c - 1)]
            a = getattr(q, "a", None) if q.drafts else None
            out = self._verify(q, d, c)
            lg += self.lg
            self._count(q, len(d), out, None if a is None else min(a, len(d)))
            if draft_next:
                self._draft(q)
            outs.append(out)
        self.lg = lg
        return outs

    def spec_copy(self, s, copy, cap, follow, draft_next):
        q = self._seq(s)
        if not copy:
            raise RuntimeError("spec_copy: nothing to copy")
        self.n["copies"] += 1
        out = self._verify(q, list(copy), cap)
        self._count(q, len(copy), out)
        if follow >= 0 and len(out) == len(copy) + 1 and out[-1] == follow:
            self.n["copy_on"] += 1  # the copy goes on: no drafts (spec_draft before a DFly round)
        elif draft_next:
            self._draft(q)
        return out

    def spec_logits(self):
        return list(self.lg)

    # ---- test hooks (as the binding's) ---------------------------------------------------------------------------
    def spec_pos(self, s):
        return self.sq[s].pos

    def spec_stats(self, reset):
        """the engine's running totals since the last reset (the ms are the real engine's; 0 here)"""
        n, z = self.n, getattr(self, "_ss0", Counter())
        out = {k: float(n[k] - z[k]) for k in ("seqs", "verified", "accepted", "emitted")}
        out["rounds"] = float(n["rounds"] + n["copies"] - z["rounds"] - z["copies"])
        out.update(ms_verify=0.0, ms_accept=0.0, ms_commit=0.0, ms_draft=0.0)
        if reset:
            self._ss0 = Counter(n)
        return out

    def draft_at(self, s, last, pos):
        """greedy drafts for anchor `last` at pos from the slot's last target row (it must be the row at pos − 1)"""
        if len(self.h[s]) != pos:
            raise RuntimeError(f"draft_at: slot {s} holds {len(self.h[s])} rows, not the anchor's {pos}")
        q = Seq(s, pos, last, 0.0, 0, False)
        acc, self.accept = self.accept, lambda *x: self.block
        try:
            self._draft(q)
        finally:
            self.accept = acc
        return q.drafts

    # ---- P125 pool ---------------------------------------------------------------------------------------------
    def kv_on(self):
        return self.pool

    def kv_total(self):
        return self.total

    def kv_need(self, tokens):
        """chunks one sequence of `tokens` positions maps (slack included): 12 DSA layers × (MLA rows, IndexPool keys),
        each rank its half of the positions"""
        if not self.pool:
            return 0
        t = min(self.cap_rows, tokens + KV_SLACK)
        return 12 * (chunks(576 * t) + chunks(17 * t))

    def kv_held(self, s):
        return self.held[s]

    def ckpt_held(self, s):
        return sum(e[2] for e in self.ck[s] if e)

    def kv_free(self):
        return self.total - sum(self.held) - sum(self.ckpt_held(s) for s in range(self.S))

    def _ensure(self, slots, ends):
        if not self.pool:
            return
        need, add = 0, []
        for s, e in zip(slots, ends):
            want = self.kv_need(e)
            n = max(0, want - self.held[s])
            if need + n > self.kv_free():
                self.n["throws"] += 1
                raise RuntimeError(f"KV pool full: slot {s} needs {n} more chunks for {e} tokens, "
                                   f"{self.kv_free()} of {self.total} free")
            need += n
            add.append((s, want))
        for s, want in add:
            self.held[s] = max(self.held[s], want)

    def mem_free(self):
        return [m - self.total * CHUNK / 2**30 for m in self.mem0]

    def kv_pool_init(self, reserve_gib, max_gib, warm):
        if not self.pool:
            return 0
        for s in range(self.S):
            self.reset(s)
        gib = max(0.0, min(self.mem0) - reserve_gib)
        if max_gib > 0:
            gib = min(gib, max_gib)
        self.total = int(gib * 2**30 // CHUNK)
        return self.total

    # ---- P146 checkpoints (Hy4: SWA rings 30 × 512 rows × 1152 B + each DSA layer's ≤ 3 open-group keys) ---------
    def ckpt_on(self):
        return self.ck_ok

    def ckpt_init(self, n):
        self.ck = [[None] * n for _ in range(self.S)]

    def ckpt_bytes(self, pos):
        return 30 * min(pos, 512) * 1152 + 12 * (pos % 4) * 128 * 2

    def ckpt_need(self, pos):
        return chunks(self.ckpt_bytes(pos))

    def ckpt_save(self, s, k):
        q = len(self.h[s])
        need = self.ckpt_need(q)
        if self.kv_free() < need:
            return False
        self.ck[s][k] = (q, self.h[s].ph[q - 1], need)
        self.n["ck_save"] += 1
        return True

    def _ck_check(self, s, k):
        e = self.ck[s][k]
        if e is None or e[0] > len(self.h[s]) or self.h[s].ph[e[0] - 1] != e[1]:
            raise RuntimeError(f"ckpt: slot {s} entry {k}: not over the rows it was taken on")
        return e

    def ckpt_restore(self, s, k):
        q = self._ck_check(s, k)[0]
        self.h[s].truncate(q)
        self.ck[s] = [e if e is None or e[0] <= q else None for e in self.ck[s]]
        self.held[s] = min(self.held[s], self.kv_need(q))
        self.sq.pop(s, None)
        self.n["ck_restore"] += 1

    def ckpt_copy(self, d, s, k):
        q = self._ck_check(s, k)[0]
        if d == s:
            raise RuntimeError("ckpt_copy: the same slot")
        if self.kv_need(q) > self.kv_free() + self.held[d] + self.ckpt_held(d):
            return False
        self.reset(d)
        self._ensure([d], [q])
        self.h[d] = Hist(self.h[s].toks[:q])
        self.n["ck_copy"] += 1
        return True

    def ckpt_drop(self, s, k):
        self.ck[s][k] = None

    def ckpt_pos(self, s, k):
        e = self.ck[s][k]
        return -1 if e is None else e[0]


# ---- driving the scheduler ------------------------------------------------------------------------------------
def rand_toks(n, seed):
    x, out = seed, []
    for _ in range(n):
        x = mix(x, 77)
        out.append(BASE + x % SPAN)
    return out


class Feed(queue.Queue):
    """the scheduler's inbox: requests released by decode rounds (or when nothing else runs); drained after the last"""

    def __init__(self, sched, arrivals):
        super().__init__()
        self.sched, self.arr = sched, sorted(arrivals, key=lambda x: x[0])

    def get(self, block=True, timeout=None):
        s = self.sched
        while self.arr and (self.arr[0][0] <= s.n_rounds or not (s.waiting or s.running or self.qsize())):
            self.put(self.arr.pop(0)[1])
        if not self.arr and not s.draining:
            s.deadline, s.draining = float("inf"), True
        return super().get(block=False)


VCOST = False  # P230 verify_cost on in the schedulers make_sched builds


def make_sched(eng, block, copy=False, slots=4, ctx=None, chunk=512, checkpoints=0, kv=None, check=True, vcost=None):
    from scheduler import Scheduler, VerifyCost
    if vcost is None:
        vcost = VCOST
    vc = VerifyCost(block, VERIFY_MS, DRAFT_MS) if vcost and block else None

    class S(Scheduler):
        n_rounds = 0

        def _check(self, rs):
            if check:
                for r in rs:
                    if eng.h[r.slot.i].toks != r.slot.hist:
                        raise RuntimeError(f"#{r.id}: the engine's history ≠ the scheduler's")

        def _spec_round(self, rs):
            super()._spec_round(rs)
            self.n_rounds += 1
            self._check(rs)

        def _round(self, rs):
            super()._round(rs)
            self.n_rounds += 1
            self._check(rs)
    return S(eng, [EOS], slots, ctx or eng.ctx, chunk, think_end=THINK_END, loop_guard=True, block=block, kv=kv,
             checkpoints=checkpoints, copy=copy, copy_rows=64, copy_match=8, vcost=vc)


class R:
    """a request description: prompt and settings (Req fields); made into a fresh Req per run"""

    def __init__(self, prompt, mt, temp=0.0, seed=1, **kw):
        self.prompt, self.mt, self.temp, self.seed, self.kw = prompt, mt, temp, seed, kw

    def req(self, got, label=""):
        from scheduler import Req

        def push(t, f):
            got["toks"] += t
            if f:
                got["fin"] = f
        r = Req(list(self.prompt), self.mt, self.temp, 0, 1.0, self.seed, push, label)
        for k, v in self.kw.items():
            setattr(r, k, list(v) if isinstance(v, (list, tuple)) and k != "pen" else v)
        return r


def serve(eng, descs, block, copy=False, at=None, slots=4, chunk=512, ctx=None, vcost=None):
    """descs through one scheduler (arrival rounds `at`) → ([(tokens, finish, Req)], scheduler)"""
    s = make_sched(eng, block, copy, slots, ctx, chunk, vcost=vcost)
    outs = [{"toks": [], "fin": None} for _ in descs]
    reqs = [d.req(o, str(i)) for i, (d, o) in enumerate(zip(descs, outs))]
    s.inbox = Feed(s, list(zip(at or [0] * len(descs), reqs)))
    s.run()
    return [(o["toks"], o["fin"], r) for o, r in zip(outs, reqs)], s


def plain(desc, ctx, chunk=512):
    """desc alone with plain decoding (block 0) on a fresh fake → (tokens, finish)"""
    (res,), _ = serve(FakeEngine(1, ctx), [desc], 0, slots=1, chunk=chunk)
    return res[0], res[1]


FAILS = []


def check(seg, ok, line):
    print(f"[{seg}] {'ok' if ok else 'FAIL'} · {line}", flush=True)
    if not ok:
        FAILS.append(seg)


def metrics_ok(s, eng):
    st = s.stats
    return (st["drafts"], st["draft_tokens"], st["accepted"]) == (eng.n["seqs"], eng.n["verified"], eng.n["accepted"])


def mline(s):
    st = s.stats
    return (f"vllm:spec_decode_num_drafts {st['drafts']} · num_draft_tokens {st['draft_tokens']} · num_accepted_tokens "
            f"{st['accepted']}")


# ---- segments ---------------------------------------------------------------------------------------------------
CTX = 16384


def seg_accept():
    pats = {"all": lambda s, p, n: 5, "none": lambda s, p, n: 0, "cycle": lambda s, p, n: n % 6,
            "hashed": lambda s, p, n: mix(p, 5) % 6}
    for temp in (0.0, 0.9):
        d = R(rand_toks(700, 11), 300, temp, seed=5)
        ref = plain(d, CTX)
        for name, pat in pats.items():
            eng = FakeEngine(4, CTX, accept=pat)
            (res,), s = serve(eng, [d], 5)
            per = all(a is None or acc == a for _, _, acc, a in eng.log)
            tpr = (len(res[0]) - 1) / max(1, eng.n["rounds"])
            first = eng.first_k[:1] == [5] or (VCOST and len(eng.first_k) == 1 and eng.first_k[0] <= 5)
            check("accept", res[0] == ref[0] and res[1] == ref[1] and per and first and metrics_ok(s, eng),
                  f"T {temp} {name:6s}: {len(res[0])} tokens {'= plain' if res[0] == ref[0] else 'DIFFER'} ({res[1]}) · "
                  f"{eng.n['rounds']} rounds, {tpr:.2f} tokens a round · accepted = pattern {per} · first round "
                  f"verified {eng.first_k[:1]} · {mline(s)}")


def seg_forced():
    loopy = rand_toks(500, 21) + [7001, 7002, 7003] * 4
    cases = [
        ("budget 40", R(rand_toks(600, 22), 200, thinking=True, budget=40), False, 1),
        ("budget 0", R(rand_toks(600, 23), 120, thinking=True, budget=0), False, 1),
        ("loop guard", R(loopy, 400, thinking=True), True, 1),
        ("loop guard T 0.9", R(loopy, 400, 0.9, seed=9, thinking=True), True, 1),
    ]
    for name, d, cp, z in cases:
        ref = plain(d, CTX)
        eng = FakeEngine(4, CTX, accept=lambda s, p, n: mix(p, 3) % 6)
        (res,), s = serve(eng, [d], 5, copy=cp)
        r = res[2]
        check("forced", res[0] == ref[0] and r.forced is not None and eng.n["zero"] == z and eng.n["missed"] == 0
              and metrics_ok(s, eng),
              f"{name:16s}: {len(res[0])} tokens {'= plain' if res[0] == ref[0] else 'DIFFER'} · thinking closed "
              f"({r.forced}) · 0-draft rounds {eng.n['zero']} (want {z}) · missed {eng.n['missed']} · copy rounds "
              f"{eng.n['copies']} · {mline(s)}")
    # tool_choice forcing: the budget's </think>, then the call's opening tokens; the reply ends at the stop token
    base = R(rand_toks(600, 24), 200, thinking=True, budget=30, force=[CALL, 5001, 5002])
    ref = plain(base, CTX)
    stop = ref[0][60]
    d = R(base.prompt, 200, thinking=True, budget=30, force=[CALL, 5001, 5002], stop_tok=stop)
    ref = plain(d, CTX)
    eng = FakeEngine(4, CTX, accept=lambda s, p, n: mix(p, 4) % 6, eos_draft=3)
    (res,), s = serve(eng, [d], 5)
    check("forced", res[0] == ref[0] and res[0][-1] == stop and CALL in res[0] and eng.n["zero"] == 0 and
          eng.n["missed"] == 0 and metrics_ok(s, eng),
          f"tool forcing     : {len(res[0])} tokens {'= plain' if res[0] == ref[0] else 'DIFFER'}, ends at the stop "
          f"token {res[0][-1] == stop} · 0-draft rounds {eng.n['zero']} (the forced tokens' step drafts: want 0) · "
          f"{mline(s)}")


def seg_copy():
    X = rand_toks(400, 31)
    a = R(X + rand_toks(50, 32) + X[:12], 600)
    b = R(rand_toks(800, 33), 150, 0.9, seed=3)
    ra, rb = plain(a, CTX), plain(b, CTX)
    eng = FakeEngine(4, CTX, accept=lambda s, p, n: mix(p, 6) % 6)
    res, s = serve(eng, [a, b], 5, copy=True, at=[0, 4])
    ok = res[0][0] == ra[0] and res[1][0] == rb[0]
    check("copy", ok and eng.n["copies"] > 0 and eng.n["spec_draft"] > 0 and eng.n["missed"] == 0 and
          eng.n["redraft"] == 0 and metrics_ok(s, eng),
          f"copier + a second request at round 4: tokens {'= plain' if ok else 'DIFFER'} ({len(res[0][0])} + "
          f"{len(res[1][0])}) · copy rounds {eng.n['copies']} (went on {eng.n['copy_on']}) · spec_draft after a copy "
          f"{eng.n['spec_draft']} · rounds of 2 {eng.n['B2']} · missed {eng.n['missed']} · {mline(s)}")


def seg_multi():
    force = [CALL, 5001, 5002]
    descs = [R(rand_toks(900, 41), 260, thinking=True, budget=50),
             R(rand_toks(700, 42), 220, 0.9, seed=7),
             R(rand_toks(650, 43), 200, pen=(1.1, 0.1, 0.0)),
             R(rand_toks(1400, 44), 180),  # 3 chunks of 512
             R(rand_toks(600, 45), 200, thinking=True, budget=20, force=force),
             R(rand_toks(500, 46), 90, thinking=True, budget=0),
             R(rand_toks(520, 47) + force, 120, prefix_out=force)]
    refs = [plain(d, CTX) for d in descs]
    eng = FakeEngine(4, CTX, accept=lambda s, p, n: mix(p, 8) % 6, eos_draft=4)
    res, s = serve(eng, descs, 5, at=[0, 0, 2, 5, 9, 14, 20])
    same = [x[0] == y[0] and x[1] == y[1] for x, y in zip(res, refs)]
    Bs = sorted(int(k[1:]) for k in eng.n if k.startswith("B") and k[1:].isdigit())
    # a forced </think> without tool forcing (that one's step drafts), the reply going on after it
    want_zero = sum(1 for d, x in zip(descs, res) if x[2].forced and "force" not in d.kw and
                    len(x[0]) > max(1, d.kw["budget"]))
    check("multi", all(same) and Bs == [1, 2, 3, 4] and eng.n["missed"] == 0 and eng.n["zero"] == want_zero and
          metrics_ok(s, eng),
          f"7 requests on 4 slots: each = its plain decoding alone {sum(same)}/7 · rounds by B {Bs} · 0-draft rounds "
          f"{eng.n['zero']} (want {want_zero}) · missed {eng.n['missed']} · {mline(s)}")


def seg_pieces():
    """server.decode_chunk: a 9000-token prompt (chunks of 4096) arriving while another request decodes is read in
    pieces of 1024 inside the chunks (each ≥ MIN_PIECE, the chunk's rest too) with rounds between; alone, whole chunks.
    Both requests' tokens = plain decoding's; the prompt's rows are the same chunks' worth either way."""
    from scheduler import MIN_PIECE
    descs = [R(rand_toks(600, 61), 300), R(rand_toks(9000, 62), 40)]
    refs = [plain(d, CTX, chunk=4096) for d in descs]
    out = {}
    for dc in (0, 1024):
        eng = FakeEngine(4, CTX, accept=lambda s, p, n: mix(p, 9) % 6)
        s = make_sched(eng, 5, chunk=4096)
        s.dchunk = dc
        got = [{"toks": [], "fin": None} for _ in descs]
        reqs = [d.req(o, str(i)) for i, (d, o) in enumerate(zip(descs, got))]
        s.inbox = Feed(s, list(zip([0, 3], reqs)))
        calls = []
        for name in ("fill", "step"):
            f = getattr(eng, name)

            def rec(ids, pos, slot, ss, *x, f=f):
                if slot == [1]:
                    calls.append((pos[0], pos[-1] + 1, eng.n["rounds"]))
                return f(ids, pos, slot, ss, *x)
            setattr(eng, name, rec)
        s.run()
        out[dc] = ([(o["toks"], o["fin"]) for o in got], calls, metrics_ok(s, eng))
    base, cut = out[0][1], out[1024][1]
    whole = [(a, b) for a, b, _ in base] == [(0, 4096), (4096, 8192), (8192, 9000)]
    inside = all(any(a0 <= a < b <= b0 for a0, b0, _ in base) for a, b, _ in cut)
    sizes = all(b - a >= MIN_PIECE for a, b, _ in cut)
    joined = [a for a, _, _ in cut[1:]] == [b for _, b, _ in cut[:-1]] and cut[0][0] == 0 and cut[-1][1] == 9000
    between = sum(1 for x, y in zip(cut, cut[1:]) if y[2] > x[2])
    same = out[0][0] == refs and out[1024][0] == refs
    check("pieces", whole and inside and sizes and joined and between >= len(cut) - 3 and same and out[1024][2],
          f"9000-token prompt beside a decoding one: chunks {[(a, b) for a, b, _ in base]} → pieces "
          f"{[(a, b) for a, b, _ in cut]} (inside the chunks {inside}, ≥ {MIN_PIECE} rows {sizes}, a round between "
          f"{between}/{len(cut) - 1}) · tokens = plain {same}")


def seg_ctxend():
    ctx = 1200
    P = rand_toks(1000, 51)
    d = R(P, ctx - len(P))
    ref = plain(d, ctx)
    eng = FakeEngine(4, ctx, accept=lambda s, p, n: 5)
    (res,), s = serve(eng, [d], 5, ctx=ctx)
    check("ctxend", res[0] == ref[0] and res[1] == "length" and eng.n["end"] > 0 and len(eng.h[0]) == ctx - 1 and
          metrics_ok(s, eng),
          f"context {ctx}, prompt {len(P)}: {len(res[0])} tokens {'= plain' if res[0] == ref[0] else 'DIFFER'} "
          f"({res[1]}) · history ends at {len(eng.h[0])} · draftings stopped near the end {eng.n['end']} · "
          f"rounds verifying 0 at the end {eng.n['zero_end']} · {mline(s)}")


def seg_vcost():
    import itertools
    import random
    from scheduler import VerifyCost
    # the joint choice = brute force over every (k_1 … k_B), on random estimates
    vc, rnd, bad = VerifyCost(5, VERIFY_MS, DRAFT_MS), random.Random(5), 0
    for t in range(300):
        B = 1 + t % 3
        items = []
        for _ in range(B):
            n = rnd.randint(0, 5)
            items.append((n, [rnd.random() ** rnd.choice((0.2, 1.0, 3.0)) for _ in range(n)]))

        def score(ks):
            E = sum(1 + sum(math.prod(e[:j + 1]) for j in range(k)) for k, (n, e) in zip(ks, items))
            return E / vc.ms(B + sum(ks))
        best = max(score(ks) for ks in itertools.product(*[range(n + 1) for n, _ in items]))
        bad += score(vc.lengths(items)) < best * (1 - 1e-12)
    check("vcost", bad == 0, f"joint lengths = brute force over every (k_1 … k_B), 300 random rounds (B 1 … 3): "
          f"{300 - bad}/300")
    pat = lambda s, p, n: mix(p, 5) % 6  # noqa: E731
    cases = [("greedy", [R(rand_toks(700, 61), 400, 0.0, seed=5)], [0], True),
             ("T 0.9", [R(rand_toks(700, 62), 400, 0.9, seed=6)], [0], True),
             ("4 together", [R(rand_toks(600 + 50 * i, 63 + i), 250, 0.9 * (i % 2), seed=i) for i in range(4)],
              [0, 0, 1, 2], True),
             ("no head", [R(rand_toks(700, 61), 400, 0.0, seed=5)], [0], False)]
    for name, descs, at, conf in cases:
        runs = []
        for on in (False, True):
            eng = FakeEngine(4, CTX, accept=pat, conf=conf)
            res, s = serve(eng, descs, 5, at=at, vcost=on)
            runs.append((res, s, eng))
        (r0, s0, e0), (r1, s1, e1) = runs
        same = all(a[0] == b[0] and a[1] == b[1] for a, b in zip(r0, r1))
        ks = s1.vc.k
        acc_ok = all(acc <= k for _, k, acc, _ in e1.log)
        fewer = e1.n["verified"] < e0.n["verified"]
        seen = sum(1 for x in ks if x) >= (4 if conf else 2)
        check("vcost", same and fewer and seen and acc_ok and metrics_ok(s1, e1),
              f"{name:10s}: tokens on = off {same} ({sum(len(x[0]) for x in r1)}) · verified drafts {e0.n['verified']} "
              f"→ {e1.n['verified']}, accepted {e0.n['accepted']} → {e1.n['accepted']}, rounds {e0.n['rounds']} → "
              f"{e1.n['rounds']} · lengths 0 … 5 {ks}")


def quiet():
    """no [req] screen line per request"""
    import qlog
    qlog.ok = qlog.warn = qlog.info = lambda *a, **k: None


def main():
    global VCOST
    quiet()
    runs = [(False, f) for f in (seg_accept, seg_forced, seg_copy, seg_multi, seg_pieces, seg_ctxend)]
    runs += [(True, f) for f in (seg_accept, seg_forced, seg_copy, seg_multi, seg_ctxend)] + [(False, seg_vcost)]
    for on, fn in runs:
        if on != VCOST:
            VCOST = on
            print(f"---- P230 verify_cost {'on' if on else 'off (each case runs both)'}", flush=True)
        try:
            fn()
        except Exception as e:  # an engine rule broken: that segment fails, the rest run
            import traceback
            traceback.print_exc()
            check(fn.__name__[4:], False, f"raised {e}")
    print(f"[sched_dfly] {'PASS' if not FAILS else 'FAIL: ' + ', '.join(sorted(set(FAILS)))}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
