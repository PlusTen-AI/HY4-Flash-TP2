#!/usr/bin/env python3
"""sched_exact.py — server_check's `exact` case (4 prompts, T 0.9, seed 100 + i, thinking off, 160 tokens: alone, at
once, alone again) through the real scheduler on TP2, both ranks running the same scheduler (no time in any decision),
the server's shapes (8 slots, 1M context with the KV pool, chunk 8192, DFly2 5 drafts, copy ≤ 64 rows, checkpoints):
  HY4_GPU_LOCK=1 HY4_TREE=<t> tools/tp2.sh exact python3 engine/tests/sched_exact.py [--quick] [--variants "a,b;c"]
First a probe: the same cold prefill of each prompt (and of --lens rows) 6 times, distinct last rows (1 = deterministic;
the 11-28 bug — P540's DSA gate on s2_ joined into attn_out's programmatic launch — gave 6 of 6). Then every engine call
is traced per request (keyed by its seed): prefill last rows, the first token, each round's drafts, confidence logits,
target rows (fingerprints) and emitted tokens; for two runs of a prompt the first event that differs is printed with
what differs (drafts / conf = the drafter, rows = the target, tokens only = the accept draw).
Phases: A alone, B at once, C alone again (one scheduler, as the server), D alone (a fresh scheduler), then each
--variants entry (in-process patch toggles: name off, +name on, nocopy = no copy rounds, env:K=V): a fresh scheduler
alone, at once, alone twice. --quick: the probe only (base and each variant). Last lines: "N/4 identical" per pair."""
import argparse
import faulthandler
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
from scheduler import Req, Scheduler, _gate_k, _f32  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default="")
ap.add_argument("--port", type=int, default=29613)
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--slots", type=int, default=8)
ap.add_argument("--ctx", type=int, default=1048576)
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--mt", type=int, default=160)
ap.add_argument("--dump", default="", help="rank 0: every compared pair's traces to this pickle (debugging)")
ap.add_argument("--quick", action="store_true", help="the cold-prefill probe only (base and each variant)")
ap.add_argument("--variants", default="", help="';'-separated in-process patch toggles, e.g. \"attn_mrow,idx_mdec;nocopy\" "
                                                "(name: off, +name: on, nocopy: the scheduler's copy rounds off)")
ap.add_argument("--lens", default="17,24,40,48,64", help="cold-prefill probe: also prompts of these rows")
ap.add_argument("--env", action="append", default=[], help="K=V set before the engine starts")
a = ap.parse_args()
for kv in a.env:
    os.environ[kv.partition("=")[0]] = kv.partition("=")[2]
faulthandler.enable()
R0 = a.rank == 0
T00 = time.time()


def say(*x):
    if R0:
        print(f"[{time.time() - T00:5.0f}s]", *x, flush=True)


import ext  # noqa: E402
import torch  # noqa: E402
from chat import Chat, normalize_messages  # noqa: E402
from kvguard import KvGuard  # noqa: E402

BLOCK, ROWS = 5, 64
LR = max(a.slots * (BLOCK + 1), ROWS)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-exact{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, a.slots, a.ctx, max(a.chunk, LR), LR, a.port, bool(E.patch_on("kv_pool")))
chat = Chat(a.model)
E.engram_init()
E.dfly_init()
if E.patch_on("kv_pool"):
    E.kv_pool_init(15.0, 0.0, True)
D = chat.defaults
TEMP = float(D["temperature"])
TOPK = int(D["top_k"]) if int(D["top_k"]) > 0 else 0
TOPP = float(D["top_p"])
MINP = float(D.get("min_p", 0.0))
GATE = _f32(float(os.environ.get("HY4_DFLY_GATE") or 0.25))
PROMPTS = ["Describe a lighthouse at night in four sentences.", "List five uses of copper and explain one.",
           "Write a short dialogue between a cat and a clock.", "Explain why ice floats, step by step."]
IDS = [chat.encode_chat(chat.render(normalize_messages([{"role": "user", "content": p}]), None, False, "high",
                                    {"enable_thinking": False})) for p in PROMPTS]
say(f"[exact] engine up · slots {a.slots} · pool {E.patch_on('kv_pool')} · logit rows {LR} · T {TEMP} top_k {TOPK} "
    f"top_p {TOPP} min_p {MINP} · prompts {[len(x) for x in IDS]} tokens")
V = 120832
W = (torch.randint(-2**62, 2**62, (V,), generator=torch.Generator().manual_seed(7), dtype=torch.int64) | 1).cuda()


def fps(L):
    """fingerprints of fp32 logits rows (Σ bits · w, int64): equal rows, equal prints"""
    if L is None or L.numel() == 0:
        return []
    L = L.reshape(-1, L.shape[-1]).to(W.device)
    return ((L.contiguous().view(torch.int32).to(torch.int64) * W[:L.shape[-1]]).sum(dim=1)).tolist()


def bits(xs):
    return tuple(struct.unpack("I", struct.pack("f", float(x)))[0] for x in xs)


class Tap:
    """the engine with every call that decides a token traced (peeks go straight to the engine: .eng)"""

    def __init__(self, eng):
        self.eng = eng
        self.seed = {}  # slot → seed of the request it serves (set at spec_begin)
        self.tr = {}    # seed → [events]
        self.pend = {}  # slot → its last prefill step's last-row print

    def __getattr__(self, n):
        return getattr(self.eng, n)

    def _ev(self, slot, ev):
        sd = self.seed.get(slot)
        if sd is not None:
            self.tr.setdefault(sd, []).append(ev)

    def _src(self, slot):
        e = self.eng
        return tuple(e.spec_drafts(slot)), bits(e.spec_conf(slot))

    def step(self, ids, pos, slot, seq_start, all_logits, *x):
        L = self.eng.step(ids, pos, slot, seq_start, all_logits, *x)
        f = fps(L)
        for b, s in enumerate(slot):
            self.seed.pop(s, None)
            # the rows of sequence b: one each without all_logits
            self.pend[s] = (pos[seq_start[b]], pos[seq_start[b + 1] - 1], len(slot),
                            f[b] if not all_logits else tuple(f[seq_start[b]:seq_start[b + 1]]))
        return L

    def fill(self, ids, pos, slot, seq_start):
        for s in slot:
            self.seed.pop(s, None)
        return self.eng.fill(ids, pos, slot, seq_start)

    def spec_begin(self, slot, temp, seed, lrow, *x):
        t = self.eng.spec_begin(slot, temp, seed, lrow, *x)
        self.seed[slot] = seed
        self.tr[seed] = [("prefill",) + self.pend.pop(slot, (None,)), ("begin", lrow, t) + self._src(slot)]
        return t

    def spec_round(self, slots, draft_next=True, caps=()):
        e = self.eng
        pre = [self._src(s) for s in slots]
        ks = []
        for d, c in pre:
            k = len(d)
            if GATE and k and len(c) >= k:
                k = _gate_k([struct.unpack("f", struct.pack("I", b))[0] for b in c], k, GATE)
            ks.append(k)
        outs = e.spec_round(slots, draft_next, caps)
        f = fps(e.spec_logits())
        o = 0
        for i, s in enumerate(slots):
            n = ks[i] + 1
            rows = tuple(f[o:o + n]) if len(f) == sum(k + 1 for k in ks) else ("rows?", len(f))
            o += n
            self._ev(s, ("round", len(slots), caps[i] if caps else None, ks[i], rows, tuple(outs[i])) + self._src(s))
        return outs

    def spec_copy(self, slot, copy, cap=0, follow=-1, draft_next=True):
        out = self.eng.spec_copy(slot, copy, cap, follow, draft_next)
        self._ev(slot, ("copy", len(copy), cap, tuple(fps(self.eng.spec_logits())), tuple(out)) + self._src(slot))
        return out

    def spec_draft(self, slots):
        self.eng.spec_draft(slots)
        for s in slots:
            self._ev(s, ("draft",) + self._src(s))

    def spec_last(self, slot, tok):
        self.eng.spec_last(slot, tok)
        self._ev(slot, ("last", tok))


tap = Tap(E)


def new_sched(copy=True):
    kv = None
    if E.patch_on("kv_pool"):
        kv = KvGuard(E, a.ctx, 32768, 4.0)
        kv.poll_s = float("inf")  # (its MemFree collective would not pair up across the two schedulers)
    return Scheduler(tap, chat.eos, a.slots, a.ctx, a.chunk, think_end=chat.think_end, loop_guard=True, block=BLOCK,
                     kv=kv, checkpoints=8, checkpoint_every=8192, copy=copy and E.patch_on("copy_draft"),
                     copy_rows=ROWS, copy_match=8)


def serve(s, idx):
    """requests idx submitted together into scheduler s → {i: (tokens, slot, reuse, trace)}"""
    got, rs = {}, {}
    for i in idx:
        got[i] = []
        r = Req(list(IDS[i]), a.mt, TEMP, TOPK, TOPP, 100 + i, (lambda t, f, i=i: got[i].extend(t)), f"p{i}")
        r.min_p = MINP
        rs[i] = r
        s.submit(r)
    s.draining, s.deadline = False, None
    s.drain(time.time() + 1e9)
    s.run()
    return {i: (got[i], rs[i].slot.i if rs[i].slot is not None else None, f"{rs[i].cached}/{rs[i].reuse}",
                list(tap.tr.get(100 + i, []))) for i in idx}


def phase(s, together):
    if together:
        return serve(s, range(4))
    out = {}
    for i in range(4):
        out.update(serve(s, [i]))
    return out


NAMES = {"prefill": ("first", "last", "B", "row"), "begin": ("lrow", "tok", "drafts", "conf"),
         "round": ("B", "cap", "k", "rows", "out", "drafts", "conf"), "copy": ("n", "cap", "rows", "out", "drafts", "conf"),
         "draft": ("drafts", "conf"), "last": ("tok",)}


def first_diff(t1, t2):
    """the first event where two traces differ → text"""
    for j, (x, y) in enumerate(zip(t1, t2)):
        if x != y:
            if x[0] != y[0]:
                return f"event {j}: {x[0]} vs {y[0]}"
            nm = NAMES.get(x[0], ())
            fs = [nm[k] if k < len(nm) else str(k) for k in range(len(x) - 1) if x[k + 1] != y[k + 1]]
            pos = sum(len(e[5]) for e in t1[:j] if e[0] == "round") + sum(len(e[4]) for e in t1[:j] if e[0] == "copy")
            extra = ""
            if x[0] == "round":
                extra = f" · B {x[1]} vs {y[1]} · k {x[3]} vs {y[3]} · out {x[5][:6]} vs {y[5][:6]}"
            return f"event {j} ({x[0]}, ~{pos} tokens in): {'/'.join(fs)} differ{extra}"
    if len(t1) != len(t2):
        return f"lengths {len(t1)} vs {len(t2)}"
    return "same"


DUMP = {}


def compare(lab, X, Y):
    DUMP[lab] = (X, Y)
    n = 0
    for i in range(4):
        sm = X[i][0] == Y[i][0]
        n += sm
        if not sm or X[i][3] != Y[i][3]:
            say(f"  {lab} p{i}: tokens {'same' if sm else 'DIFFER'} ({len(X[i][0])}/{len(Y[i][0])}) · slots {X[i][1]}/"
                f"{Y[i][1]} · reuse {X[i][2]} vs {Y[i][2]} · trace: {first_diff(X[i][3], Y[i][3])}")
    say(f"[exact] {lab}: {n}/4 identical")
    return n


def kinds(X):
    c = {}
    for i in range(4):
        for e in X[i][3]:
            c[e[0]] = c.get(e[0], 0) + 1
    return c


LENS = [int(x) for x in a.lens.split(",") if x]
FILL = (IDS[0] + IDS[1] + IDS[2] + IDS[3]) * 4  # prompts of --lens rows (their text does not matter)


def pf_repeat(lab, n=6):
    """the same cold prefill of each prompt (and of --lens rows) n times in slot 0: distinct last-row prints (1 =
    deterministic)"""
    d = []
    for ids in IDS + [FILL[:L] for L in LENS]:
        f = set()
        for _ in range(n):
            E.reset(0)
            f.add(fps(E.step(ids, list(range(len(ids))), [0], [0, len(ids)], False))[0])
        d.append(len(f))
    E.reset(0)
    say(f"[exact] {lab}: cold prefill ×{n} of the 4 prompts + {LENS} rows, distinct last rows {d}")


pf_repeat("base")
if a.quick:
    for v in [x for x in a.variants.split(";") if x.strip()]:
        tg = [t.strip() for t in v.split(",") if t.strip()]
        for t in tg:  # (env:K=V sets an environment variable for this variant)
            if t.startswith("env:"):
                k, _, x = t[4:].partition("=")
                os.environ[k] = x
            else:
                E.patch(t.lstrip("+"), t[0] == "+")
        pf_repeat(v)
        for t in tg:
            if t.startswith("env:"):
                os.environ.pop(t[4:].partition("=")[0], None)
            else:
                E.patch(t.lstrip("+"), t[0] != "+")
    pf_repeat("base again")
    say("[exact] done (quick)")
    sys.stdout.flush()
    os._exit(0)
S = new_sched()
A = phase(S, False)
B = phase(S, True)
C = phase(S, False)
Dd = phase(new_sched(), False)
say(f"[exact] events A {kinds(A)} · B {kinds(B)}")
compare("A alone vs B at once", A, B)
compare("A alone vs C alone again", A, C)
compare("A alone vs D alone, fresh scheduler", A, Dd)
compare("B at once vs D", B, Dd)
compare("C alone again vs D (both after graphs exist)", C, Dd)
for v in [x for x in a.variants.split(";") if x.strip()]:
    tg = [t.strip() for t in v.split(",") if t.strip()]
    copy = True
    for t in tg:  # name = off, +name = on, nocopy = the scheduler's copy rounds off
        if t == "nocopy":
            copy = False
        else:
            E.patch(t.lstrip("+"), t[0] == "+")
    pf_repeat(v)
    X = phase(new_sched(copy), False)
    Y = phase(new_sched(copy), True)
    Z = phase(new_sched(copy), False)
    Z2 = phase(new_sched(copy), False)
    say(f"[exact] variant {v}: events {kinds(X)}")
    compare(f"{v}: alone vs at once", X, Y)
    compare(f"{v}: alone vs alone (fresh)", X, Z)
    compare(f"{v}: alone 3rd vs 4th", Z, Z2)
    for t in tg:
        if t != "nocopy":
            E.patch(t.lstrip("+"), t[0] != "+")
if R0 and a.dump:
    import pickle
    os.makedirs(os.path.dirname(a.dump), exist_ok=True)
    with open(a.dump, "wb") as f:
        pickle.dump(DUMP, f)
say("[exact] done" + (f" · traces {a.dump}" if a.dump else ""))
E.close() if hasattr(E, "close") else None
