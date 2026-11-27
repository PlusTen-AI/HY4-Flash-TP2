"""conc_prof.py — step_prof.py --seqs: DFly rounds of B sequences at once (B = 1 … slots), ms per round and per part.
Called from step_prof.py (its arguments); see its docstring."""
import collections
import json
import os
import statistics
import time

import ext
import torch  # noqa: F401  (the extension needs torch loaded)

GROUPS = collections.OrderedDict([
    ("exl3", ["dsa qa kva", "swa qa kva", "dsa qb absorb", "swa prep qb absorb", "dsa gate out o", "swa gate out o",
              "moe route latent", "moe shared", "moe latent up", "dense mlp"]),
    ("moe experts", ["moe experts"]),
    ("attn/idx", ["dsa prep", "idx score select", "indexpool", "attn core", "attn merge", "swa core"]),
    ("collectives", ["idx cand gather", "dsa part gather", "dsa o ar", "swa o ar", "moe ar", "dense ar", "engram ar"]),
    ("ihc/norm/engram", ["ihc pre attn", "ihc pre ffn", "attn out", "swa out", "moe combine norm", "dense ffn",
                         "engram", "engram lookup", "engram proj", "engram update", "embed + hash"]),
    ("head", ["head + lm_head", "step end"]),
])
GROUP_OF = {n: g for g, ns in GROUPS.items() for n in ns}


def toggles(spec):
    """'+a,-b' → [(a, True), (b, False)]"""
    out = []
    for t in spec.split(","):
        t = t.strip()
        if t:
            out.append((t.lstrip("+-"), not t.startswith("-")))
    return out


def main(a, say):
    seqs = [int(x) for x in a.seqs.split(",")]
    S = max(seqs)
    LR = max(6 * S, 64)  # server/main.py: max(slots × (block + 1), copy_rows)
    E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    E.init(a.model, a.table, a.rank, a.head_ip, S, a.ctx + 4096, 4096, LR, a.port)
    m0 = E.mem_free()
    E.engram_init()
    E.dfly_init()
    m2 = E.mem_free()
    say(f"[mem] {S} slots, logit_rows {LR} · MemFree GiB rank0/rank1 after load {m0[0]:.1f}/{m0[1]:.1f} · after "
        f"Engram + DFly {m2[0]:.1f}/{m2[1]:.1f}")
    gen = json.load(open(os.path.join(a.model, "generation_config.json")))
    T = float(gen.get("temperature", 1.0))
    tk = int(gen.get("top_k", -1) or 0)
    tk = tk if tk > 0 else 0
    tp = float(gen.get("top_p", 1.0))
    import dfly_prompts
    code = dfly_prompts.code_think(a.model)
    d = json.load(open(a.prompts))["doc_long"]
    t0 = time.perf_counter()
    for b in range(S):  # each slot its own filler (doc_long rotated) + the thinking + code request
        r = (997 * b) % len(d)
        fill = (d[r:] + d[:r]) * (a.ctx // len(d) + 2)
        ids = fill[:a.ctx - len(code)] + code
        E.reset(b)
        for c0 in range(0, a.ctx, 4096):
            n = min(4096, a.ctx - c0)
            if c0 + n < a.ctx:
                E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n])
            else:
                E.step(ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], False)
        E.spec_begin(b, T, 1000 + b, 0, tk, tp, 0.0)
    E.sync()
    m3 = E.mem_free()
    say(f"[mem] after {S} × {a.ctx}-token prefills ({time.perf_counter() - t0:.0f} s) {m3[0]:.1f}/{m3[1]:.1f} GiB · "
        f"sampling T {T} top_k {tk} top_p {tp}")
    if getattr(a, "conc_ab", False):
        ab(E, a, say, S)
        E.close()
        return
    variants = []
    for v in a.variants.split(";"):
        if v.strip():
            name, _, spec = v.partition("=")
            variants.append((name.strip(), toggles(spec)))
    defaults = {}
    for _, tg in variants:
        for p, _on in tg:
            defaults.setdefault(p, E.patch_on(p))

    def apply(tg):
        for p, w in defaults.items():
            E.patch(p, w)
        for p, w in tg:
            E.patch(p, w)

    def rounds(sl, n):
        ws = []
        for _ in range(n):
            t = time.perf_counter()
            E.spec_round(sl, True)
            ws.append((time.perf_counter() - t) * 1e3)
        return ws

    def staged(sl, n):
        E.sync_mode(2)
        E.prof()
        E.spec_stats(True)
        for _ in range(n):
            E.spec_round(sl, True)
        E.sync()
        pr = E.prof()
        st = E.spec_stats(True)
        E.sync_mode(0)
        v, dr = collections.OrderedDict(), collections.OrderedDict()
        for what, line, ms, cnt in sorted(pr, key=lambda x: x[1]):
            (dr if line >= 4096 else v)[what] = (dr if line >= 4096 else v).get(what, 0.0) + ms / n
        return v, dr, st["rows"] / n

    table = []
    for B in seqs:
        sl = list(range(B))
        for name, tg in variants:
            apply(tg)
            rounds(sl, 6)
            E.spec_stats(True)
            ws = rounds(sl, a.reps)
            st = E.spec_stats(True)
            R = st["rounds"]
            tok = st["emitted"] / st["seqs"]
            rm = statistics.median(ws)
            row = dict(B=B, var=name, rows=st["rows"] / R, wall=rm, mean=statistics.mean(ws),
                       verify=st["ms_verify"] / R, accept=st["ms_accept"] / R, commit=st["ms_commit"] / R,
                       draft=st["ms_draft"] / R, tok=tok, tps=B * tok / statistics.mean(ws) * 1e3,
                       tps29=B * 2.9 / statistics.mean(ws) * 1e3)
            table.append(row)
            say(f"[round] B {B} {name}: rows/round {row['rows']:.1f} · round wall median {rm:.2f} mean "
                f"{row['mean']:.2f} ms (verify {row['verify']:.2f} · accept {row['accept']:.2f} · commit "
                f"{row['commit']:.2f} · draft {row['draft']:.2f}) · tokens/round/seq {tok:.2f} · {row['tps']:.1f} tok/s "
                f"(at 2.9: {row['tps29']:.1f}) · walls {'/'.join(f'{x:.0f}' for x in ws)}")
        apply([])
        for lbl, tg in [("defaults", [])] + ([(a.staged_variant, dict(variants)[a.staged_variant])]
                                              if a.staged_variant and B == S else []):
            apply(tg)
            v, dr, rows = staged(sl, 3)
            g = collections.OrderedDict((k, 0.0) for k in GROUPS)
            g["other"] = 0.0
            for k, ms in v.items():
                g[GROUP_OF.get(k, "other")] += ms
            say(f"[parts] B {B} {lbl} verify (synchronized, {rows:.1f} rows, sum {sum(v.values()):.2f} ms): " +
                " · ".join(f"{k} {x:.2f}" for k, x in g.items()) + " || " +
                " · ".join(f"{k} {x:.2f}" for k, x in v.items()))
            say(f"[parts] B {B} {lbl} drafting (synchronized, sum {sum(dr.values()):.2f} ms): " +
                " · ".join(f"{k} {x:.2f}" for k, x in dr.items()))
            apply([])
    # bits (all at B = S): (1) P530 / P531 / P532 off vs on — the drafting of all S (drawn drafts + their logits) and
    # a 6-row verify-kind step of every slot (each 3 times: eager, capture, graph replay; the last compared);
    # (2) batch vs alone — slot 0's and slot S/2's rows of those equal the same slot drafted / verified alone
    mine = [("conc_rows", True), ("graph_cache", True), ("draft_hpre16", True)]
    sl = list(range(S))
    one = sorted({0, S // 2})
    got = {}

    def draft(slots):
        for _ in range(3):
            E.spec_draft(slots)
            dl = E.draft_logits().cpu()
        return dl, [list(E.spec_drafts(b)) for b in slots]

    for lbl, on in (("off", False), ("on", True)):
        for p, _w in mine:
            E.patch(p, on)
        got[lbl + "_draft"] = draft(sl)
    for b in one:
        got[f"alone{b}_draft"] = draft([b])
    hs = [E.history(b) for b in sl]
    toks = [[1000 + 37 * b + j for j in range(6)] for b in sl]

    def verify(slots):
        E.test_verify(True)
        for _ in range(3):
            for b in slots:
                E.set_history(b, hs[b])
            lg = E.step(sum((toks[b] for b in slots), []), sum((list(range(hs[b], hs[b] + 6)) for b in slots), []),
                        slots, [6 * i for i in range(len(slots) + 1)], True).cpu()
        E.test_verify(False)
        return lg

    for lbl, on in (("off", False), ("on", True)):
        for p, _w in mine:
            E.patch(p, on)
        got[lbl + "_verify"] = verify(sl)
    for b in one:
        got[f"alone{b}_verify"] = verify([b])
    same_d = torch.equal(got["off_draft"][0], got["on_draft"][0]) and got["off_draft"][1] == got["on_draft"][1]
    same_v = torch.equal(got["off_verify"], got["on_verify"])
    say(f"[bits] P530 + P531 + P532 off vs on, B {S}: drafting ({5 * S} logits rows + drafts) "
        f"{'BITWISE IDENTICAL' if same_d else 'DIFFERENT'} · verify {6 * S} rows all logits "
        f"{'BITWISE IDENTICAL' if same_v else 'DIFFERENT'}")
    for b in one:
        dl, dr = got["on_draft"]
        da, dra = got[f"alone{b}_draft"]
        rows = [s_ * S + b for s_ in range(5)]
        okd = torch.equal(dl[rows], da) and dr[b] == dra[0]
        okt = dr[b] == dra[0]
        okv = torch.equal(got["on_verify"][6 * b:6 * b + 6], got[f"alone{b}_verify"])
        say(f"[bits] slot {b} in B {S} vs alone: drafting logits+drafts {'BITWISE IDENTICAL' if okd else 'DIFFERENT'}"
            f" (drafts {'same' if okt else 'differ'}) · verify 6 rows {'BITWISE IDENTICAL' if okv else 'DIFFERENT'}")
    for p, w in mine:
        E.patch(p, False)
    say("[table] B · variant · rows · round ms (mean) · verify · draft · accept+commit · tok/round/seq · tok/s · at 2.9")
    for r in table:
        say(f"[table] {r['B']} · {r['var']} · {r['rows']:.1f} · {r['mean']:.2f} · {r['verify']:.2f} · {r['draft']:.2f} · "
            f"{r['accept'] + r['commit']:.2f} · {r['tok']:.2f} · {r['tps']:.1f} · {r['tps29']:.1f}")
    E.close()


def ab(E, a, say, S):
    """--conc-ab: walls of (1) the drafting of B sequences under drafting patch variants, (2) fixed-shape verify-kind
    steps (B × n rows, rewound) with P530 off / on, (3) a cycle of 48 verify-kind shapes at B = S with P531 off / on
    (graph cache thrash). Alternating A B A B, medians."""
    def walls(f, n):
        ws = []
        for _ in range(n):
            E.sync()
            t = time.perf_counter()
            f()
            E.sync()
            ws.append((time.perf_counter() - t) * 1e3)
        return ws

    def run_ab(label, variants, f, n, rounds=2):
        res = collections.OrderedDict()
        for _ in range(rounds):
            for name, tg in variants:
                was = [(p, E.patch_on(p)) for p, _ in tg]
                for p, w in tg:
                    E.patch(p, w)
                f()  # (a new shape / patch set: eager, then captured, then replayed)
                f()
                res.setdefault(name, []).extend(walls(f, n))
                for p, w in was:
                    E.patch(p, w)
        say(f"[ab] {label}: " + " · ".join(f"{k} {statistics.median(v):.2f}" for k, v in res.items()) + " ms")

    E.spec_round(list(range(S)), True)  # every slot a valid draft source
    E.spec_round(list(range(S)), True)
    dv = [("dflt", []), ("+hpre16", [("draft_hpre16", True)]), ("-side", [("draft_side", False)]),
          ("-l2pf", [("draft_l2pf", False)]), ("-graph", [("draft_graph", False)]),
          ("-side-l2pf", [("draft_side", False), ("draft_l2pf", False)])]
    for B in sorted({4, 8, S}):
        sl = list(range(B))
        run_ab(f"drafting B {B} ({6 * B} rows)", dv, lambda: E.spec_draft(sl), 8)
    hs = [E.history(b) for b in range(S)]

    def verify(slots, n):
        def f():
            for b in slots:
                E.set_history(b, hs[b])
            E.step(sum(([1000 + 37 * b + j for j in range(n[i])] for i, b in enumerate(slots)), []),
                   sum((list(range(hs[b], hs[b] + n[i])) for i, b in enumerate(slots)), []), slots,
                   [sum(n[:i]) for i in range(len(slots) + 1)], True)
        return f

    E.test_verify(True)
    vv = [("P530 off", [("conc_rows", False)]), ("P530 on", [("conc_rows", True)])]
    for B, n in ((8, 4), (8, 6), (16, 4), (16, 6)):
        if B <= S:
            run_ab(f"verify B {B} × {n} rows (M {B * n})", vv, verify(list(range(B)), [n] * B), 8)
    if S >= 16:  # 48 shapes: B = 16 with 1 … 6 rows a slot, the pattern rotated (M 16 … 96)
        pats = [[1 + (b * 7 + k) % 6 if (b + k) % 3 else 1 + k % 6 for b in range(16)] for k in range(48)]
        fs = [verify(list(range(16)), p) for p in pats]

        def cyc():
            for f in fs:
                f()
        for name, tg in (("P531 off", [("conc_rows", True), ("graph_cache", False)]),
                         ("P531 on", [("conc_rows", True), ("graph_cache", True)])):
            for p, w in tg:
                E.patch(p, w)
            cyc()
            cyc()
            w = walls(cyc, 2)
            say(f"[ab] 48-shape verify cycle at B 16 ({sum(sum(p) for p in pats) / 48:.1f} rows avg), {name}: "
                f"{statistics.median(w) / 48:.2f} ms a step")
        E.patch("graph_cache", False)
        E.patch("conc_rows", False)
    E.test_verify(False)
