#!/usr/bin/env python3
"""dfly_prob.py — P250 prob_draft and P251 draft_graph in one TP2 run (rank 0 prints):
  HY4_GPU_LOCK=1 HY4_TREE=<t> tools/tp2.sh dprob python3 engine/tests/dfly_prob.py [--n 256]
  gen    slot 0 generates --n tokens from each prompt of --prompts-gen (prompt = prompts.json's) by DFly rounds, the
         server's caps (count + the first drafted end token), at the serving default T 0.9 (top_k −1, top_p 1, min_p 0):
         P250 off / on / on + P251 — tokens a round, acceptance (accepted / verified), draft ms a round; on + P251 must
         give the tokens of on (same draws); greedy: off / off vs on / on identical tokens
  batch  P250 + P251, T 0.9: slots 0 and 1 in the same rounds vs each alone — identical tokens (batch invariance)
  draft  step_prof's drafting at 8193 (doc_long prefill): wall median of --reps draft_at calls, P251 off vs on, and
         the draft logits / drafts of one call bitwise
  --diag (this stage alone) P250 on, T 0.9: per verified draft i, from the round's draft rows q_i and target rows p_i
         (softmax(x / T), fp64): Σ min(p, q) (P250's acceptance), p(argmax q) (a greedy draft's in the same context),
         q(d_i) vs Σ q² (equal in mean iff d_i ~ q_i), and the measured first-draft acceptance
  --greedy3 (alone) greedy on dfly_prompts (ko_short, en_tools, code_think): tokens a round, draft-0 acceptance
  --subq S,… (alone) P250 + P251 (+ P252 at list size S; 0 = off), T 0.9 on dfly_prompts: tokens a round, E Σmin(p, q)
         per draft and of draft 0 (each run its own text), then the drafting of a sampled sequence at --ctx + 1
         (spec_draft, median of --reps)
  --gate G,… (alone) P250 + P251 (+ P253 at gate G; 0 = off), T 0.9 on code_think: tokens a round, verify rows a
         round, wall ms a round and a token; the off run's calibration (mean σ(conf_s) vs Σmin(p, q) by draft s);
         greedy code_think with P253 (the first nonzero gate) vs off: identical tokens
  --heads C,… (alone) P250 + P251, T 0.9 on dfly_prompts, per config — full (the target head), subS (P252, list of S,
         guard off), k4 (P254's head), +g (P253 gate 0.25): tokens a round, wall ms a round / a token, E Σmin(p, q) per
         draft (own text) and draft 0's in the same context with the full head; then the drafting ms @ --ctx + 2"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29653)
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--diag", action="store_true")
ap.add_argument("--greedy3", action="store_true")
ap.add_argument("--subq-ms", action="store_true", help="--subq: also the drafting ms")
ap.add_argument("--heads", default="", help="draft heads stage: configs, e.g. full,sub32768,k4,full+g,k4+g")
ap.add_argument("--fast", default="", help="dfast stage: configs, e.g. \"base;+draft_side\"")
ap.add_argument("--gate", default="", help="P253 stage: gates, e.g. 0,0.1,0.15,0.25 (0 = the patch off)")
ap.add_argument("--subq", default="", help="P252 stage: list sizes, e.g. 16384,32768 (0 = the full head)")
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--prompts-gen", default="/work/results/ref/prompts_gen.json")
a = ap.parse_args()
import ext  # noqa: E402
import torch  # noqa: E402

R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-dprob{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, 2, a.ctx + 128, 4096, 64, a.port)
E.engram_init()
E.dfly_init()
gc = json.load(open(os.path.join(a.model, "generation_config.json")))
EOS = set(gc["eos_token_id"] if isinstance(gc["eos_token_id"], list) else [gc["eos_token_id"]])
G, PR = json.load(open(a.prompts_gen)), json.load(open(a.prompts))
NAMES = [k[:-4] for k in G if k.endswith("_gen") and k[:-4] in PR]


def pset(prob, graph):
    E.patch("prob_draft", prob)
    E.patch("draft_graph", graph)


def begin(slot, nm, temp, seed):
    p = PR[nm]
    E.reset(slot)
    E.step(p, list(range(len(p))), [slot], [0, len(p)], False)
    return E.spec_begin(slot, temp, seed, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)


def cap_of(d, left):
    cap = left
    for i, x in enumerate(d[:cap - 1]):  # the scheduler's cut at the first drafted end token
        if x in EOS:
            return i + 1
    return cap


def gen(nm, temp, seed=11):
    toks = [begin(0, nm, temp, seed)]
    E.spec_stats(True)
    while len(toks) < a.n and toks[-1] not in EOS:
        d = list(E.spec_drafts(0))
        toks += E.spec_round([0], True, [cap_of(d, a.n - len(toks))])[0]
    st = E.spec_stats(True)
    return toks, st




def diag():
    pset(True, True)
    T = 0.9
    for nm in NAMES:
        toks = [begin(0, nm, T, 11)]
        acc = {"a": [], "g": [], "qd": [], "sq": [], "pd": []}
        a0, g0, first = [], [], []
        while len(toks) < a.n and toks[-1] not in EOS:
            d = list(E.spec_drafts(0))
            dq = E.draft_logits().double()
            o = E.spec_round([0], True, [0])[0]
            lp = E.spec_logits().double()
            k = lp.shape[0] - 1
            for i in range(k):
                p, q = torch.softmax(lp[i] / T, 0), torch.softmax(dq[i] / T, 0)
                acc["a"].append(torch.minimum(p, q).sum().item())
                acc["g"].append(p[q.argmax()].item())
                acc["qd"].append(q[d[i]].item())
                acc["sq"].append((q * q).sum().item())
                acc["pd"].append(p[d[i]].item())
                if i == 0:
                    a0.append(acc["a"][-1]), g0.append(acc["g"][-1]), first.append(int(len(o) >= 2 and o[0] == d[0]))
            toks += o
        m = {k: sum(v) / max(1, len(v)) for k, v in acc.items()}
        n0 = max(1, len(a0))
        say(f"[diag] {nm}: {len(a0)} rounds · all drafts: E Σmin(p,q) {m['a']:.3f} · E p(argmax q) {m['g']:.3f} · "
            f"E q(d) {m['qd']:.4f} vs E Σq² {m['sq']:.4f} · E p(d) {m['pd']:.3f} · draft 0: E Σmin {sum(a0) / n0:.3f} · "
            f"E p(argmax q) {sum(g0) / n0:.3f} · measured {sum(first) / n0:.3f}")


def greedy3():
    pset(False, False)
    for nm, ids in P3.items():
        PR[nm] = ids
        toks, per = [begin(0, nm, 0.0, 11)], []
        while len(toks) < a.n and toks[-1] not in EOS:
            d = list(E.spec_drafts(0))
            o = E.spec_round([0], True, [cap_of(d, a.n - len(toks))])[0]
            per.append(len(o))
            toks += o
        R = len(per)
        say(f"[greedy3] {nm:10s}: {len(toks)} tokens in {R} rounds · {sum(per) / R:.2f} tokens / round · draft 0 "
            f"accepted {sum(x >= 2 for x in per) / R:.3f} · first 24 {toks[:24]}")


def subq(sizes):
    T = 0.9
    os.environ["HY4_DFLY_SUB_MISS"] = "1"  # (the guard off: the list itself)
    for S in sizes:
        if S:
            os.environ["HY4_DFLY_SUB"] = str(S)
        pset(True, True)
        E.patch("draft_subhead", S > 0)  # (P210 on keeps the list across the P252 off / on redrafts below)
        E.patch("draft_subq", S > 0)
        for nm, ids in P3.items():
            PR[nm] = ids
            toks, per, am, a0, f0 = [begin(0, nm, T, 11)], [], [], [], []
            while len(toks) < a.n and toks[-1] not in EOS:
                if S:  # draft 0's full-head q in the same context, then the list's drafts again (the same draws)
                    E.patch("draft_subq", False)
                    E.spec_draft([0])
                    qf = E.draft_logits().double()
                    E.patch("draft_subq", True)
                    E.spec_draft([0])
                dq = E.draft_logits().double()
                o = E.spec_round([0], True, [0])[0]
                lp = E.spec_logits().double()
                for i in range(lp.shape[0] - 1):
                    v = torch.minimum(torch.softmax(lp[i] / T, 0), torch.softmax(dq[i] / T, 0)).sum().item()
                    am.append(v)
                    if i == 0:
                        a0.append(v)
                        if S:
                            f0.append(torch.minimum(torch.softmax(lp[0] / T, 0), torch.softmax(qf[0] / T, 0)).sum()
                                      .item())
                per.append(len(o))
                toks += o
            R = len(per)
            say(f"[subq] S {S or 'full':>5} {nm:10s}: {len(toks)} tokens in {R} rounds · {sum(per) / R:.2f} tokens / "
                f"round · E Σmin(p,q) all drafts {sum(am) / len(am):.3f} · draft 0 {sum(a0) / len(a0):.3f}" +
                (f" · same context, full head {sum(f0) / len(f0):.3f}" if f0 else ""))
    E.patch("draft_subhead", False)
    # the drafting of a sampled sequence at ctx + 1
    d = PR["doc_long"]
    ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
    for S, gr in ([(0, False), (0, True)] if a.subq_ms else []) + [(S, True) for S in sizes if S and a.subq_ms]:
        if S:
            os.environ["HY4_DFLY_SUB"] = str(S)
        pset(True, gr)
        E.patch("draft_subq", S > 0)
        E.reset(0)
        for c0 in range(0, a.ctx, 4096):
            n = min(4096, a.ctx - c0)
            E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
        E.step([ids[a.ctx]], [a.ctx], [0], [0, 1], False)
        E.spec_begin(0, T, 11, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)
        f = lambda: E.spec_draft([0])  # noqa: E731
        f(), f()
        ts = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            E.sync()
            ts.append((time.perf_counter() - t) * 1e3)
        say(f"[subq] drafting (T {T}, drawn) @ {a.ctx + 2}: S {S or 'full'} · P251 {'on' if gr else 'off'}: wall "
            f"{statistics.median(ts):.2f} ms (median of {a.reps})")


def gates(gs):
    import math
    T, nm = 0.9, "code_think"
    PR[nm] = P3[nm]
    for G in gs:
        pset(True, True)
        E.patch("draft_gate", G > 0)
        if G > 0:
            os.environ["HY4_DFLY_GATE"] = str(G)
        toks, wall, cal = [begin(0, nm, T, 11)], [], {}
        E.spec_stats(True)
        while len(toks) < a.n and toks[-1] not in EOS:
            cf = list(E.spec_conf(0))
            dq = E.draft_logits().double() if G == 0 else None
            t = time.perf_counter()
            o = E.spec_round([0], True, [0])[0]
            wall.append((time.perf_counter() - t) * 1e3)
            if G == 0:
                lp = E.spec_logits().double()
                for i in range(min(lp.shape[0] - 1, len(cf))):
                    v = torch.minimum(torch.softmax(lp[i] / T, 0), torch.softmax(dq[i] / T, 0)).sum().item()
                    cal.setdefault(i, []).append((1 / (1 + math.exp(-cf[i])), v))
            toks += o
        st = E.spec_stats(True)
        R = st["rounds"]
        say(f"[gate] T {T} {nm} gate {G or 'off'}: {len(toks)} tokens in {R:.0f} rounds · {st['emitted'] / R:.2f} tokens"
            f" / round · {st['rows'] / R:.2f} verify rows / round · wall {sum(wall) / R:.2f} ms a round, "
            f"{sum(wall) / st['emitted']:.2f} ms a token · engine verify {st['ms_verify'] / R:.2f} draft "
            f"{st['ms_draft'] / R:.2f}")
        if cal:
            say("[gate]   calibration (off run) by draft s: mean σ(conf) / Σmin(p,q): " + " · ".join(
                f"{i}: {sum(x for x, _ in v) / len(v):.3f} / {sum(y for _, y in v) / len(v):.3f}"
                for i, v in sorted(cal.items())))
    g1 = next((G for G in gs if G > 0), 0.15)
    out = []
    for on in (False, True):
        pset(False, False)
        E.patch("draft_gate", on)
        os.environ["HY4_DFLY_GATE"] = str(g1)
        toks = [begin(0, nm, 0.0, 11)]
        E.spec_stats(True)
        while len(toks) < a.n and toks[-1] not in EOS:
            d = list(E.spec_drafts(0))
            toks += E.spec_round([0], True, [cap_of(d, a.n - len(toks))])[0]
        st = E.spec_stats(True)
        out.append(toks)
        say(f"[gate] greedy {nm} P253 {'on (gate ' + str(g1) + ')' if on else 'off'}: {len(toks)} tokens · "
            f"{st['emitted'] / st['rounds']:.2f} tokens / round · {st['rows'] / st['rounds']:.2f} rows / round")
    say(f"[gate] greedy tokens P253 on = off: {'IDENTICAL' if out[0] == out[1] else 'DIFFERENT'}")
    E.patch("draft_gate", False)


def cfg_set(c, sub_keep=False):
    S = int(c[3:].split("+")[0]) if c.startswith("sub") else 0
    pset(True, True)
    if S:
        os.environ["HY4_DFLY_SUB"] = str(S)
    os.environ["HY4_DFLY_SUB_MISS"] = "1"
    E.patch("draft_subhead", S > 0 or sub_keep)
    E.patch("draft_subq", S > 0)
    E.patch("draft_head", c.startswith("k4"))
    E.patch("draft_gate", c.endswith("+g"))
    os.environ["HY4_DFLY_GATE"] = "0.25"
    return S


def heads(cfgs):
    T = 0.9
    for c in cfgs:
        S = cfg_set(c)
        alt = "draft_subq" if S else "draft_head" if c.startswith("k4") else None
        for nm, ids in P3.items():
            PR[nm] = ids
            toks, wall, am, a0, f0 = [begin(0, nm, T, 11)], [], [], [], []
            E.spec_stats(True)
            while len(toks) < a.n and toks[-1] not in EOS:
                if alt:  # draft 0's full-head q in the same context, then this config's drafts again (the same draws)
                    E.patch(alt, False)
                    E.spec_draft([0])
                    qf = E.draft_logits().double()
                    E.patch(alt, True)
                    E.spec_draft([0])
                dq = E.draft_logits().double()
                t = time.perf_counter()
                o = E.spec_round([0], True, [0])[0]
                wall.append((time.perf_counter() - t) * 1e3)
                lp = E.spec_logits().double()
                for i in range(lp.shape[0] - 1):
                    v = torch.minimum(torch.softmax(lp[i] / T, 0), torch.softmax(dq[i] / T, 0)).sum().item()
                    am.append(v)
                    if i == 0:
                        a0.append(v)
                        if alt:
                            f0.append(torch.minimum(torch.softmax(lp[0] / T, 0), torch.softmax(qf[0] / T, 0)).sum()
                                      .item())
                toks += o
            st = E.spec_stats(True)
            R = st["rounds"]
            say(f"[heads] {c:10s} {nm:10s}: {len(toks)} tokens · {st['emitted'] / R:.2f} tokens / round · "
                f"{st['rows'] / R:.2f} rows · {sum(wall) / R:.2f} ms a round, {sum(wall) / st['emitted']:.2f} a token · "
                f"draft {st['ms_draft'] / R:.2f} ms · E Σmin all {sum(am) / len(am):.3f} · draft 0 {sum(a0) / len(a0):.3f}"
                + (f" (same context, full head {sum(f0) / len(f0):.3f})" if f0 else ""))
    d = PR["doc_long"]
    ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
    for c in [x for x in cfgs if not x.endswith("+g")]:
        cfg_set(c)
        E.reset(0)
        for c0 in range(0, a.ctx, 4096):
            n = min(4096, a.ctx - c0)
            E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
        E.step([ids[a.ctx]], [a.ctx], [0], [0, 1], False)
        E.spec_begin(0, T, 11, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)
        f = lambda: E.spec_draft([0])  # noqa: E731
        f(), f()
        ts = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            E.sync()
            ts.append((time.perf_counter() - t) * 1e3)
        say(f"[heads] drafting (T {T}, drawn, P251) @ {a.ctx + 2}: {c}: wall {statistics.median(ts):.2f} ms (median of "
            f"{a.reps})")
    if "k4" in cfgs:  # greedy: the draft head changes the drafts only
        out = []
        for c in ("full", "k4"):
            cfg_set(c)
            nm = "code_think"
            toks = [begin(0, nm, 0.0, 11)]
            E.spec_stats(True)
            while len(toks) < a.n and toks[-1] not in EOS:
                d = list(E.spec_drafts(0))
                toks += E.spec_round([0], True, [cap_of(d, a.n - len(toks))])[0]
            st = E.spec_stats(True)
            out.append(toks)
            say(f"[heads] greedy {nm} {c}: {st['emitted'] / st['rounds']:.2f} tokens / round")
        say(f"[heads] greedy tokens k4 = full: {'IDENTICAL' if out[0] == out[1] else 'DIFFERENT'}")
    for n in ("draft_subhead", "draft_subq", "draft_head", "draft_gate"):
        E.patch(n, False)


def fast(cfgs):
    T = 0.9
    keep = {t[1:]: E.patch_on(t[1:]) for c in cfgs if c != "base" for t in c.split(",")}

    def apply(c):
        for n, v in keep.items():
            E.patch(n, v)
        if c != "base":
            for t in c.split(","):
                E.patch(t[1:], t[0] == "+")

    def drafted():
        return list(E.spec_drafts(0)), E.draft_logits().clone(), list(E.spec_conf(0))

    def same(x, y):
        return x[0] == y[0] and torch.equal(x[1].view(torch.int32), y[1].view(torch.int32)) and x[2] == y[2]

    ref, toks0 = cfgs[0], {}
    for c in cfgs:
        for nm, ids in P3.items():
            PR[nm] = ids
            apply(c)
            toks, wall, nd, bad = [begin(0, nm, T, 11)], [], 0, 0
            E.spec_stats(True)
            while len(toks) < a.n and toks[-1] not in EOS:
                if c != ref:  # the reference's drafting in the same context, then this config's again
                    mine = drafted()
                    apply(ref)
                    E.spec_draft([0])
                    r = drafted()
                    apply(c)
                    E.spec_draft([0])
                    again = drafted()
                    nd += 1
                    bad += int(not (same(mine, r) and same(again, r)))
                t = time.perf_counter()
                o = E.spec_round([0], True, [0])[0]
                wall.append((time.perf_counter() - t) * 1e3)
                toks += o
            st = E.spec_stats(True)
            R = st["rounds"]
            if c == ref:
                toks0[nm] = toks
            say(f"[fast] {c:44s} {nm:10s}: {len(toks)} tokens · {st['emitted'] / R:.2f} tokens / round · "
                f"{sum(wall) / R:.2f} ms a round, {sum(wall) / st['emitted']:.2f} a token · draft "
                f"{st['ms_draft'] / R:.2f} ms" + ("" if c == ref else
                f" · tokens {'IDENTICAL' if toks == toks0[nm] else 'DIFFERENT'} · drafts / q rows / conf of {nd} "
                f"rounds {'BITWISE IDENTICAL' if not bad else f'DIFFERENT in {bad}'}"))
        out = []
        for cc in (ref, c):
            apply(cc)
            nm = "code_think"
            tk = [begin(0, nm, 0.0, 11)]
            while len(tk) < a.n and tk[-1] not in EOS:
                d = list(E.spec_drafts(0))
                tk += E.spec_round([0], True, [cap_of(d, a.n - len(tk))])[0]
            out.append(tk)
        if c != ref:
            say(f"[fast] {c:44s} greedy code_think tokens vs {ref}: {'IDENTICAL' if out[0] == out[1] else 'DIFFERENT'}")
    d = PR["doc_long"]
    ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
    E.reset(0)
    for c0 in range(0, a.ctx, 4096):
        n = min(4096, a.ctx - c0)
        E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
    lg = E.step([ids[a.ctx]], [a.ctx], [0], [0, 1], False)
    bonus, P = int(lg[0].argmax()), a.ctx + 1
    E.spec_begin(0, T, 11, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)

    def greedy():
        E.set_history(0, P)
        E.draft_at(0, bonus, P)

    def ms(f):
        f(), f()
        ts = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            E.sync()
            ts.append((time.perf_counter() - t) * 1e3)
        return statistics.median(ts)

    res = {c: ([], []) for c in cfgs}
    for _ in range(2):  # alternating rounds
        for c in cfgs:
            apply(c)
            E.set_history(0, P)  # (greedy()'s set_history dropped the speculative sequence)
            E.spec_begin(0, T, 11, 0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, True)
            res[c][0].append(ms(lambda: E.spec_draft([0])))
            res[c][1].append(ms(greedy))
    for c in cfgs:
        say(f"[fast] drafting @ {P}: {c:44s} drawn {statistics.median(res[c][0]):.2f} ms "
            f"({'/'.join(f'{x:.2f}' for x in res[c][0])}) · greedy {statistics.median(res[c][1]):.2f} ms "
            f"({'/'.join(f'{x:.2f}' for x in res[c][1])})")
    apply("base")


if a.greedy3 or a.subq or a.gate or a.heads or a.fast:
    import dfly_prompts
    P3 = dfly_prompts.load(a.model, a.prompts)
    if a.greedy3:
        greedy3()
    if a.subq:
        subq([int(x) for x in a.subq.split(",")])
    if a.gate:
        gates([float(x) for x in a.gate.split(",")])
    if a.heads:
        heads(a.heads.split(","))
    if a.fast:
        fast([c.strip() for c in a.fast.split(";") if c.strip()])
    E.close()
    sys.exit(0)
if a.diag:
    diag()
    E.close()
    sys.exit(0)
res = {}
for temp in (0.9, 0.0):
    cfgs = [("off", False, False), ("on", True, False), ("on+graph", True, True)] if temp else \
        [("off", False, False), ("on+graph", True, True)]
    for nm in NAMES:
        for lab, pb, gr in cfgs:
            pset(pb, gr)
            toks, st = gen(nm, temp)
            res[(temp, nm, lab)] = toks
            R = max(1, st["rounds"])
            say(f"[gen] T {temp} {nm:9s} {lab:8s}: {len(toks)} tokens in {st['rounds']:.0f} rounds · "
                f"{st['emitted'] / R:.2f} tokens / round · acceptance {st['accepted'] / max(1, st['verified']):.3f} "
                f"({st['accepted']:.0f}/{st['verified']:.0f}) · draft {st['ms_draft'] / R:.2f} ms · verify "
                f"{st['ms_verify'] / R:.2f} · accept {st['ms_accept'] / R:.2f} ms a round")
        if temp:
            same = res[(temp, nm, "on")] == res[(temp, nm, "on+graph")]
            say(f"[gen] T {temp} {nm}: on+graph tokens = on {'IDENTICAL' if same else 'DIFFERENT'}")
        else:
            same = res[(temp, nm, "off")] == res[(temp, nm, "on+graph")]
            say(f"[gen] greedy {nm}: on+graph tokens = off {'IDENTICAL' if same else 'DIFFERENT'}")

# batch invariance: two sampled sequences in the same rounds vs each alone (P250 + P251)
pset(True, True)
nm, RN = NAMES[0], 24
both = [[begin(0, nm, 0.9, 21)], [begin(1, nm, 0.9, 22)]]
for _ in range(RN):
    o = E.spec_round([0, 1], True, [0, 0])
    both[0] += o[0]
    both[1] += o[1]
alone = []
for s, sd in ((0, 21), (1, 22)):
    t = [begin(s, nm, 0.9, sd)]
    for _ in range(RN):
        t += E.spec_round([s], True, [0])[0]
    alone.append(t)
say(f"[batch] T 0.9 two slots together vs alone, {RN} rounds: slot 0 {'IDENTICAL' if both[0] == alone[0] else 'DIFFERENT'}"
    f" ({len(both[0])} tokens) · slot 1 {'IDENTICAL' if both[1] == alone[1] else 'DIFFERENT'} ({len(both[1])})")
E.reset(1)

# the drafting alone (step_prof's): doc_long to --ctx, the source row at P − 1, draft_at at P
d = PR["doc_long"]
ids = (d * (a.ctx // len(d) + 2))[:a.ctx + 64]
E.reset(0)
for c0 in range(0, a.ctx, 4096):
    n = min(4096, a.ctx - c0)
    E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])
P = a.ctx
lg = E.step([ids[P]], [P], [0], [0, 1], False)
bonus = int(lg[0].argmax())
P += 1


def draft():
    E.set_history(0, P)
    return E.draft_at(0, bonus, P)


def timed(n):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        draft()
        E.sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


out = {}
for lab, gr in (("base", False), ("graph", True)):
    pset(False, gr)
    draft(), draft()  # (P251: the eager call and the capture)
    w = timed(a.reps)
    dr = draft()
    out[lab] = (dr, E.draft_logits().cpu())
    say(f"[draft] DFly drafting (5 drafts) @ {P}, P251 {'on ' if gr else 'off'}: wall {w:.2f} ms (median of {a.reps})")
same = out["base"][0] == out["graph"][0] and torch.equal(out["base"][1].view(torch.int32), out["graph"][1].view(torch.int32))
say(f"[draft] P251 on vs off: drafts {out['base'][0]} · logits [{out['base'][1].shape[0]} rows] "
    f"{'BITWISE IDENTICAL' if same else 'DIFFERENT'}")
E.close()
