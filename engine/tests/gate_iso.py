#!/usr/bin/env python3
"""gate_iso.py — gate diagnostics: one layer's ops isolated. The engine runs a prompt with every row tapped and layer
--layer's intermediates kept (engine dbg); the rank holding the checkpoint view compares each op's output with the
reference's function (tools/ref/hy4_ref.py) applied to the engine's own input of that op — an op-level error that does
not carry earlier differences. Each rank checks its own heads / columns (rank r: heads 16r …); rank 1 also the chain against the dump.
  HY4_TREE=<t> tools/tp2.sh iso python3 engine/tests/gate_iso.py [--name ko_short] [--layer 0]"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/results/ref")
ap.add_argument("--name", default="ko_short")
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--exact-p", action="store_true")
ap.add_argument("--layers", default="", help="--full: only these layers (default all 42)")
ap.add_argument("--full", default="", help="whole layers isolated instead: names, e.g. ko_short,doc_long — every layer "
                "of the reference (hy4_ref.layer) run on the engine's tapped input residual, against the engine's outputs")
a = ap.parse_args()
if a.exact_p:
    os.environ["HY4_EXACT_P"] = "1"
PR = json.load(open(os.path.join(a.ref, "prompts.json")))
ids = PR[a.name]
T = len(ids)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(a.model, a.table, a.rank, a.head_ip, 1, 8192, 4608, 64, a.port)
E.engram_init()
if a.full:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
    import hy4_ref as R  # noqa: E402
    ck = R.Ckpt(a.model) if a.rank == 1 else None
    et = R.EngramTables(ck) if ck else None
    DSA = [i for i in range(42) if i < 2 or i % 4 == 1]
    ENG = [1, 11, 21, 31]

    def rel(x, y):
        x, y = x.float(), y.float()
        return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()

    got = {}
    for name in a.full.split(","):  # every engine call first (both ranks), then the reference on rank 1
        T = len(PR[name])
        E.reset(0)
        E.set_taps(list(range(T)))
        E.step(PR[name], list(range(T)), [0], [0, T], False)
        got[name] = [x.cpu() for x in E.taps()] if a.rank == 1 else None
        E.set_taps([])
    E.close()
    for name, tv in got.items():
        if tv is None:
            continue
        ids = PR[name]
        T = len(ids)
        r, at, ff, rt, eg, sl, hid = (x.cuda() for x in tv)
        pos = torch.arange(T, device="cuda")
        print(f"[iso] {name} ({T} tokens): each reference layer on the engine's input residual", flush=True)
        print("[iso] layer  resid      attn       ffn        experts  extra", flush=True)
        worst = [0.0, 0.0, 0.0]
        with torch.no_grad():
            for L in ([int(x) for x in a.layers.split(",")] if a.layers else range(42)):
                w = R.W(ck, f"model.layers.{L}.")
                Rin = ck.embed(ids)[:, None, :].expand(T, 4, 3072).contiguous() if L == 0 else r[L - 1]
                st = R.State(ck.cfg, T + 8)
                st.ids = list(ids)
                Ro, tp = R.layer(ck, et, w, L, Rin, pos, st)
                ex = 1.0 if L == 0 else (rt[L].long().sort(-1).values == tp["route"].long().sort(-1).values).all(-1).float().mean().item()
                extra = ""
                if L in DSA:
                    k = DSA.index(L)
                    extra += f" sel same {(sl[k] == tp['sel']).all(-1).float().mean().item():.3f}"
                if L in ENG:
                    extra += f" engram {rel(eg[ENG.index(L)], tp['engram']):.2e}"
                v = [rel(r[L], Ro), rel(at[L], tp["attn"]), rel(ff[L], tp["ffn"])]
                worst = [max(x, y) for x, y in zip(worst, v)]
                print(f"[iso] {L:5d}  {v[0]:.2e}  {v[1]:.2e}  {v[2]:.2e}  {ex:.3f}  {extra}", flush=True)
                del w, st, Ro, tp
                torch.cuda.empty_cache()
        print(f"[iso] {name}: worst isolated layer rel · resid {worst[0]:.2e} · attn {worst[1]:.2e} · ffn {worst[2]:.2e}",
              flush=True)
        del r, at, ff, rt, eg, sl, hid
    sys.exit(0)
E.reset(0)
E.set_taps(list(range(T)))
E.dbg_layer(a.layer)
E.step(ids, list(range(T)), [0], [0, T], False)
D = {k: v for k, v in E.dbg().items()}
E.close()
RK = a.rank
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "ref"))
import hy4_ref as R  # noqa: E402
from hy4_ref import bf, lin, rms, silu_bf, BF, F32  # noqa: E402

B = {k: v.view(torch.bfloat16) for k, v in D.items()}
ck = R.Ckpt(a.model)
L = a.layer
w = R.W(ck, f"model.layers.{L}.")
dsa = L < 2 or L % 4 == 1
theta = 1e7 if dsa else 1e4
pos = torch.arange(T, device="cuda")
cs = R.rope_cs(theta, pos)


def show(name, e, r):
    e, r = e.float(), r.float()
    d = (e != r).float().mean().item()
    rl = ((e - r).norm() / r.norm().clamp_min(1e-30)).item()
    print(f"[iso] rank{RK} L{L} {name:8s} rel {rl:.2e} · elements differing {d:.4f} · max |Δ| {(e - r).abs().max().item():.3g}",
          flush=True)


with torch.no_grad():
    inp = B["inp"]
    if L == 0 and RK == 1:
        e = ck.embed(ids)
        R0 = e[:, None, :].expand(T, 4, 3072).contiguous()
        post, inp_r = R.ihc_pre(R0, w, "hc_attn_layer", w("input_layernorm.weight"))
        show("inp", inp, inp_r)
        Rm = R.ihc_post(B["aout"], R0, post)
        _, finp_r = R.ihc_pre(Rm, w, "hc_mlp_layer", w("post_attention_layernorm.weight"))
        show("finp", B["finp"], finp_r)
        from safetensors.torch import load_file
        Dm = load_file(os.path.join(a.ref, f"{a.name}.safetensors"), device="cuda")
        sel = Dm["pos_sel"].long()
        st = R.State(ck.cfg, T + 8)
        st.ids = list(ids)
        a_ref, _ = R.attention(inp_r, w, 0, pos, st, ck.cfg)
        show("ref-dump", a_ref[sel], Dm["attn"][0])
        show("eng-dump", B["aout"][sel], Dm["attn"][0])
        show("eng-ref", B["aout"], a_ref)
        Qc, rowc, cqc, kvbc = R.mla_project(inp_r, w, 32, cs)
        show("c.cq", B["cq"], cqc)
        show("c.row", B["krow"], rowc)
        show("c.q576", B["q576"].view(T, 32, 576), Qc)
        jj = torch.arange(T, device="cuda")
        oc = R.mla_attend(Qc, rowc, jj[None, :] <= jj[:, None], w("self_attn.learnable_sink_param", F32))
        show("c.o", B["o"].view(T, 16, 512), oc[:, 16:32])
        fin = R.mla_finish(oc, inp_r, w, kvbc, 32)
        show("c.fin", B["aout"], fin)
        # mla_finish's pieces
        outc = bf(torch.einsum("nhc,hvc->nhv", oc.float(), kvbc[:, 192:])).reshape(T, 32 * 256)
        gc = bf(outc.float() * R.sigm(bf(lin(inp_r, w.lin("self_attn.linear_gate"))).float()))
        show("c.y", B["y"], gc[:, 4096:])
        zc = R.ar([bf(lin(gc[:, k * 4096:(k + 1) * 4096], w.lin("self_attn.o_proj"), k * 4096, (k + 1) * 4096)) for k in range(2)])
        show("c.z", B["z"], zc)
        zc0 = bf(lin(gc[:, :4096], w.lin("self_attn.o_proj"), 0, 4096))
        show("z=p0r+p1e", B["z"], bf(zc0.float() + B["zpart"].float()))
        show("p0 implied", bf(B["z"].float() - B["zpart"].float()), zc0)
        show("p0 as 2x?", bf(B["z"].float() - B["zpart"].float()), bf(2 * zc0.float()))
        show("in-dump", inp_r[sel], R.ihc_pre(Dm["resid"][0][:0].new_zeros(0, 4, 3072), w, "hc_attn_layer",
                                             w("input_layernorm.weight"))[1][:0] if False else inp_r[sel])
    show("cqr", B["cqr"], bf(lin(inp, w.lin("self_attn.q_a_proj"))))
    show("cq", B["cq"], rms(B["cqr"], w("self_attn.q_a_layernorm.weight")))
    show("kvr", B["kvr"][:, :576], bf(lin(inp, w.lin("self_attn.kv_a_proj_with_mqa")))[:, :576])
    kv = B["kvr"][:, :576]
    krow = torch.cat([rms(kv[:, :512], w("self_attn.kv_a_layernorm.weight")), bf(R.rope_gptj(kv[:, 512:].float(), cs))], -1)
    show("krow", B["krow"], krow)
    if dsa:
        nh = 32
        show("q", B["q"], bf(lin(B["cq"], w.lin("self_attn.q_b_proj"))))
        q = B["q"].view(T, nh, 256)
        kvb = w("self_attn.kv_b_proj.weight").float().view(nh, 448, 512)
        ql = bf(torch.einsum("nhd,hdc->nhc", q[..., :192].float(), kvb[:, :192]))
        qpe = bf(R.rope_gptj(q[..., 192:].float(), cs))
        show("q576", B["q576"].view(T, nh, 576), torch.cat([ql, qpe], -1))
        Q = B["q576"].view(T, nh, 576)
        j = torch.arange(T, device="cuda")
        mask = j[None, :] <= j[:, None]
        o = R.mla_attend(Q, B["krow"], mask, w("self_attn.learnable_sink_param", F32))
        show("o", B["o"].view(T, 16, 512), o[:, 16 * RK:16 * RK + 16])
        show("g", B["g"], bf(lin(inp, w.lin("self_attn.linear_gate")))[:, 4096 * RK:4096 * RK + 4096])
        out = bf(torch.einsum("nhc,hvc->nhv", B["o"].view(T, 16, 512).float(), kvb[16 * RK:16 * RK + 16, 192:])).reshape(T, 4096)
        show("y", B["y"], bf(out.float() * R.sigm(B["g"].float())))
        show("zpart", B["zpart"], bf(lin(B["y"], w.lin("self_attn.o_proj"), 4096 * RK, 4096 * RK + 4096)))
        show("aout", B["aout"], rms(B["z"], w("self_attn.post_proj_norm.weight")))
    if "g1" in B:
        fi = B["finp"]
        hf = B["g1"].shape[1]
        show("g1", B["g1"], bf(lin(fi, w.lin("mlp.gate_proj")))[:, hf * RK:hf * RK + hf])
        show("u1", B["u1"], bf(lin(fi, w.lin("mlp.up_proj")))[:, hf * RK:hf * RK + hf])
        show("a1", B["a1"], silu_bf(B["g1"], B["u1"]))
        show("fzpart", B["fzpart"], bf(lin(B["a1"], w.lin("mlp.down_proj"), hf * RK, hf * RK + hf)))
        show("fout", B["fout"], rms(B["fz"], w("mlp.post_fc2_norm.weight")))
