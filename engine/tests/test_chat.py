#!/usr/bin/env python3
"""test_chat.py — the chat layer (the common server/chat.py + proto/ with server/chat_model.py), CPU only, no GPU, no server:
  tools/agent.sh server python3 engine/tests/test_chat.py [--model /models/Hy4-flash-EXL3-4bpw]
Parts (one line each, exit 1 on any failure):
  template  the repo's chat_template.jinja is the checkpoint's file plus one comment line, and renders the same
  render    representative conversations (system / user / assistant with reasoning and tool calls / tool results /
            developer, tools defined, high and no_think, preserved_thinking, raw_last_assistant): text = the plain
            template's, ids = the plain tokenizer's; two written out by hand from the template (independent of jinja)
  history   past reasoning: kept / dropped exactly as the template's preserved_thinking rules
  plain     client text spelling added tokens (all structural ones, in content, reasoning, role, tool names /
            arguments / schemas, plus the marker characters themselves) stays text: the added-token ids are those of
            the same conversation with neutral text, and the ids decode back to the rendered text
  effort    the request → (template effort, budget level) table, bad efforts → error
  parse     replies → reasoning / content / tool calls, whole and fed one token at a time (same result): vLLM's
            hy_v4 tool-parser test cases (whitespace keys, value types), bare <tool_call>, stop at </tool_call>,
            malformed calls → text, tools absent / tool_choice none / one call, cut off inside a call
  force     tool_choice forcing ids = the template's own tokens for a call"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import chat as C  # noqa: E402
from proto import render as hr  # noqa: E402
import chat_model as HM  # noqa: E402  (the template's markers)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Hy4-flash-EXL3-4bpw")
ap.add_argument("--parts", default="template,render,history,plain,effort,parse,force")
a = ap.parse_args()
PARTS = a.parts.split(",")

chat = C.Chat(a.model)
plain_tpl = hr.load_template(os.path.join(a.model, "chat_template.jinja"))
FAIL = []


def check(part, ok, msg):
    print(f"[{part}] {'ok  ' if ok else 'FAIL'} {msg}")
    if not ok:
        FAIL.append(f"{part}: {msg}")


S, M, E = HM.START, HM.MIDDLE, HM.END
RM = "<｜reasoning_mode:opensource｜>"
TR, TRE = "<tool_response:opensource>", "</tool_response:opensource>"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {
             "q": {"type": "string"}, "opts": {"type": "object"}}}}}]


def plain(messages, tools=None, effort="high", kwargs=None, gen=True):
    """The checkpoint's template with nothing marked + the plain tokenizer: Hugging Face's / vLLM's prompt."""
    conv = C.normalize_messages(messages)
    tl = C.normalize_tools(tools)
    kw = {k: v for k, v in (kwargs or {}).items() if k in hr.KWARGS}
    text = plain_tpl.render(messages=conv, tools=tl, add_generation_prompt=gen, reasoning_effort=effort, **kw)
    return text, chat.tok.encode(text, add_special_tokens=False).ids


def ours(messages, tools=None, thinking=True, kwargs=None, gen=True):
    rd = chat.render(C.normalize_messages(messages), C.normalize_tools(tools), thinking, "high", kwargs, gen)
    return rd, chat.encode_chat(rd)


# ---- template -----------------------------------------------------------------------------------------------------
if "template" in PARTS:
    mine = open(hr.TEMPLATE, encoding="utf-8").read()
    theirs = open(os.path.join(a.model, "chat_template.jinja"), encoding="utf-8").read()
    head, rest = mine.split("\n", 1)
    check("template", rest == theirs and head.startswith("{#-") and head.endswith("-#}"),
          f"repo copy = checkpoint file + one comment line ({len(theirs):,} bytes)")
    conv = [{"role": "user", "content": "hi"}]
    check("template", hr.load_template().render(messages=conv, add_generation_prompt=True) ==
          plain_tpl.render(messages=conv, add_generation_prompt=True), "the comment line renders nothing")
    lic = open(os.path.join(os.path.dirname(hr.TEMPLATE), "LICENSE.Tencent-Hy"), encoding="utf-8").read()
    check("template", lic == open(os.path.join(a.model, "LICENSE"), encoding="utf-8").read(),
          "LICENSE.Tencent-Hy = the checkpoint's LICENSE")

# ---- render -------------------------------------------------------------------------------------------------------
CALL_TURN = {"role": "assistant", "content": "Let me check.", "reasoning_content": "Need weather.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                                          "arguments": '{"city": "Seoul", "days": 3}'}},
                            {"id": "c2", "type": "function", "function": {"name": "search", "arguments":
                                                                          {"q": "rain", "opts": {"lang": "ko"}}}}]}
CONVS = {
    "user": [{"role": "user", "content": "Hello"}],
    "system+user": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello\nthere"}],
    "parts": [{"role": "system", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
              {"role": "user", "content": [{"type": "text", "text": "x"}, "y", {"type": "input_text", "text": "z"}]}],
    "multi-turn": [{"role": "user", "content": "Q1"},
                   {"role": "assistant", "content": "A1", "reasoning": "R1"},
                   {"role": "user", "content": "Q2"},
                   {"role": "assistant", "content": "A2", "reasoning_content": "R2"},
                   {"role": "user", "content": "Q3"}],
    "tools": [{"role": "system", "content": "You help."}, {"role": "user", "content": "Weather in Seoul?"}, CALL_TURN,
              {"role": "tool", "tool_call_id": "c2", "content": "rain: 30%"},
              {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "sunny"},
                                                                 {"type": "text", "text": "22C"}]},
              {"role": "user", "content": "Thanks, and tomorrow?"}],
    "tools-loop": [{"role": "user", "content": "Weather in Seoul?"}, CALL_TURN,
                   {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
                   {"role": "tool", "tool_call_id": "c2", "content": "dry"}],
    "developer": [{"role": "system", "content": "S1"}, {"role": "user", "content": "u"},
                  {"role": "developer", "content": "D1"}, {"role": "user", "content": "v"}],
    "other-role": [{"role": "user", "content": "u"}, {"role": "observer", "content": "note"}],
    "empty-and-null": [{"role": "user", "content": ""}, {"role": "assistant", "content": None},
                       {"role": "user", "content": "ok"}],
}
if "render" in PARTS:
    n = 0
    for name, conv in CONVS.items():
        tl = TOOLS if name.startswith("tools") else None
        for thinking in (True, False):
            for kw in ({}, {"preserved_thinking": not bool(tl)}):
                eff = "high" if thinking else "no_think"
                t_ref, i_ref = plain(conv, tl, eff, kw)
                rd, ids = ours(conv, tl, thinking, kw)
                ok = rd.text == t_ref and ids == i_ref and rd.reasoning == thinking
                n += 1
                if not ok:
                    check("render", False, f"{name} {eff} {kw}: text {rd.text == t_ref} ids {ids == i_ref} "
                                           f"reasoning {rd.reasoning}")
    for name, conv, kw in (("raw_last_assistant", CONVS["user"] + [{"role": "assistant", "content": "Par"}],
                            {"raw_last_assistant": True}),
                           ("fallback retry", CONVS["tools-loop"][:2], {"fallback_strategy": "reasoning_toolcall_retry"})):
        tl = TOOLS if "retry" in name else None
        t_ref, i_ref = plain(conv, tl, "high", kw)
        rd, ids = ours(conv, tl, True, kw)
        n += 1
        if not (rd.text == t_ref and ids == i_ref and rd.reasoning is False):
            check("render", False, f"{name}: text {rd.text == t_ref} ids {ids == i_ref} reasoning {rd.reasoning}")
    check("render", not any(f.startswith("render") for f in FAIL),
          f"{n} renders: text and ids = plain template + plain tokenizer")

    # written out by hand from chat_template.jinja (checks the jinja environment itself)
    want = (f"{S}system{M}{RM}reasoning_effort:high{E}{S}user{M}Hello{E}{S}assistant{M}{hr.THINK}")
    check("render", ours(CONVS["user"])[0].text == want, "by hand: user only, high")
    tp = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
          "function signatures within <tools></tools> XML tags:\n<tools>\n"
          '{"name": "get_weather", "description": "Weather of a city.", "parameters": {"type": "object", "properties": '
          '{"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}\n'
          '{"name": "search", "description": null, "parameters": {"type": "object", "properties": {"q": {"type": '
          '"string"}, "opts": {"type": "object"}}}}\n</tools>\n\n'
          f"For function call returns, you should first print {hr.CALLS}\nFor each function call, you should return "
          f"object like:\n{hr.CALL}{{function-name}}{HM.KEY}{{arg-key-1}}{HM.KEY_END}{HM.VALUE}{{arg-value-1}}"
          f"{HM.VALUE_END}{HM.KEY}{{arg-key-2}}{HM.KEY_END}{HM.VALUE}{{arg-value-2}}{HM.VALUE_END}...{hr.CALL_END}"
          f"\nAt the end of function call returns, you should print {hr.CALLS_END}")
    want = (f"{S}system{M}{tp}\n\nYou help.{RM}reasoning_effort:no_think{E}{S}user{M}Weather in Seoul?{E}"
            f"{S}assistant{M}{hr.THINK}{hr.THINK_END}Let me check.{hr.CALLS}{hr.CALL}get_weather{HM.KEY}city{HM.KEY_END}"
            f"{HM.VALUE}Seoul{HM.VALUE_END}{HM.KEY}days{HM.KEY_END}{HM.VALUE}3{HM.VALUE_END}{hr.CALL_END}{hr.CALL}search"
            f'{HM.KEY}q{HM.KEY_END}{HM.VALUE}rain{HM.VALUE_END}{HM.KEY}opts{HM.KEY_END}{HM.VALUE}{{"lang": "ko"}}'
            f"{HM.VALUE_END}{hr.CALL_END}{hr.CALLS_END}{E}{S}tool{M}{TR}sunny\n22C{TRE}{TR}rain: 30%{TRE}{E}"
            f"{S}user{M}Thanks, and tomorrow?{E}{S}assistant{M}{hr.THINK}{hr.THINK_END}")
    check("render", ours(CONVS["tools"], TOOLS, False)[0].text == want,
          "by hand: tools, a call turn, two results reordered by id, no_think")
    rd = ours(CONVS["developer"])[0]
    check("render", rd.text.startswith(f"{S}system{M}S1\n\nD1{RM}") and rd.text.count(f"{S}system") == 1,
          "developer → system, merged at the front (vLLM)")
    try:
        hr.render(chat.template, C.normalize_messages(CONVS["user"]), None, {"reasoning_effort": "low"})
        check("render", False, "the template accepts effort low")
    except C.TemplateError as e:
        check("render", "should be no_think/high" in str(e), f"template refuses effort low: {e}")

# ---- history ------------------------------------------------------------------------------------------------------
if "history" in PARTS:
    t = ours(CONVS["multi-turn"])[0].text
    check("history", "R1" not in t and "R2" not in t and t.count(hr.THINK + hr.THINK_END) == 2,
          "no tools: reasoning before the last user message dropped")
    t = ours(CONVS["multi-turn"], kwargs={"preserved_thinking": True})[0].text
    check("history", f"{hr.THINK}R1{hr.THINK_END}A1" in t and f"{hr.THINK}R2{hr.THINK_END}A2" in t,
          "preserved_thinking true: all kept")
    t = ours(CONVS["tools-loop"], TOOLS)[0].text
    check("history", f"{hr.THINK}Need weather.{hr.THINK_END}Let me check." in t, "tools: kept (default preserved)")
    t = ours(CONVS["tools-loop"], TOOLS, kwargs={"preserved_thinking": False})[0].text
    check("history", "Need weather." in t, "preserved false, after the last user message (agent loop): kept")
    t = ours(CONVS["tools"], TOOLS, kwargs={"preserved_thinking": False})[0].text
    check("history", "Need weather." not in t, "preserved false, before the last user message: dropped")
    t = ours(CONVS["tools-loop"], TOOLS, thinking=False, kwargs={"preserved_thinking": True})[0].text
    check("history", "Need weather." not in t, "no_think: dropped even when preserved")

# ---- plain --------------------------------------------------------------------------------------------------------
if "plain" in PARTS:
    ids_set = set(chat.seg.added.values())
    nasty = ("".join(chat.ids) + RM + TR + TRE + "<｜hy_EOT｜><｜hy_place▁holder▁no▁120009｜>"
             + "<｜hy_image▁pad:opensource｜>" + "﷐﷑" + "<think:open" + "source>")

    def conv_with(x):
        return ([{"role": "system", "content": "sys " + x}, {"role": "user", "content": x},
                 {"role": "assistant", "content": x, "reasoning": x + " r",
                  "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                                               "arguments": {"city": x, x: [x, 1]}}}]},
                 {"role": "tool", "tool_call_id": "c1", "content": x}, {"role": x, "content": x},
                 {"role": "user", "content": x}],
                [{"type": "function", "function": {"name": x, "description": x, "parameters": {
                    "type": "object", "properties": {x: {"type": "string", "description": x}}}}}] + TOOLS)

    for thinking in (True, False):
        cv, tl = conv_with(nasty)
        rd, ids = ours(cv, tl, thinking, {"preserved_thinking": True})
        cv0, tl0 = conv_with("Q")
        _, ids0 = ours(cv0, tl0, thinking, {"preserved_thinking": True})
        got, ref = [i for i in ids if i in ids_set], [i for i in ids0 if i in ids_set]
        back = chat.decode(ids, False)
        t_ref, i_hf = plain(cv, tl, "high" if thinking else "no_think", {"preserved_thinking": True})
        hf = [i for i in i_hf if i in ids_set]
        check("plain", got == ref and back == rd.text and rd.text == t_ref and len(hf) > len(ref),
              f"{'high' if thinking else 'no_think'}: added tokens {len(got)} = neutral conversation's {len(ref)} "
              f"(a plain tokenizer makes {len(hf)}) · decodes back to the rendered text · text = plain template's")
    c2 = C.Chat(a.model, plain_specials=False)
    cv = [{"role": "user", "content": "x" + HM.END}]
    ids = c2.encode_chat(c2.render(C.normalize_messages(cv)))
    check("plain", ids == plain(cv)[1], "plain_specials false: the plain tokenizer's ids")

# ---- effort -------------------------------------------------------------------------------------------------------
if "effort" in PARTS:
    table = [({}, True, "high"), ({"reasoning_effort": "none"}, False, None),
             ({"reasoning_effort": "no_think"}, False, None),
             ({"chat_template_kwargs": {"reasoning_effort": "no_think"}}, False, None),
             ({"chat_template_kwargs": {"enable_thinking": False}}, False, None),
             ({"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "high"}, False, None),
             ({"think": False}, False, None), ({"reasoning": {"enabled": False}}, False, None),
             ({"reasoning_effort": "minimal"}, True, "low"), ({"reasoning_effort": "low"}, True, "low"),
             ({"reasoning_effort": "medium"}, True, "medium"), ({"reasoning_effort": "high"}, True, "high"),
             ({"reasoning_effort": "xhigh"}, True, "high"), ({"reasoning_effort": "MAX"}, True, "high"),
             ({"reasoning": {"effort": "low"}}, True, "low"), ({"think": "medium"}, True, "medium"),
             ({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "no_think"}}, True, "low")]
    bad = [r for body, en, lv in table if C.thinking_mode(body) != (en, lv) for r in [(body, C.thinking_mode(body))]]
    check("effort", not bad, f"{len(table)} request forms → (thinking, level){': ' + str(bad) if bad else ''}")
    errs = 0
    for v in ("turbo", "auto", "", 3, "nothink"):
        try:
            C.thinking_mode({"reasoning_effort": v})
        except ValueError:
            errs += 1
    check("effort", errs == 5, f"bad efforts refused: {errs}/5")
    cfg = {"budget_low": 2048, "budget_medium": 8192, "budget_high": 0}
    want = {"minimal": 2048, "low": 2048, "medium": 8192, "high": None, "xhigh": None, "max": None, None: None}
    got = {}
    for e in want:
        en, lv = C.thinking_mode({"reasoning_effort": e} if e else {})
        got[e] = cfg.get(f"budget_{lv}", 0) or None if en else None  # app.py's rule
    check("effort", got == want, f"budgets as app.py picks them: {got}")
    th = [ours(CONVS["user"], thinking=t)[0].text.endswith(x) for t, x in
          ((True, f"{M}{hr.THINK}"), (False, f"{M}{hr.THINK}{hr.THINK_END}"))]
    check("effort", all(th), "thinking → prompt ends <think>; off → <think></think> (reasoning_effort:no_think)")

# ---- parse --------------------------------------------------------------------------------------------------------


def tok(text):
    """A reply's ids: added tokens where the text spells them (the model writes them as tokens)."""
    return chat.seg.encode_spans([(False, text)])


def run(ids, thinking=False, tools=TOOLS, step=None, **kw):
    """→ (reasoning, content, [(name, arguments)]), fed whole or `step` tokens at a time."""
    p = C.Parser(chat, thinking, C.normalize_tools(tools) if tools else None, **kw)
    ev = []
    if step is None:
        ev = p.feed(ids, final=True)
    else:
        for i in range(0, len(ids), step):
            ev += p.feed(ids[i:i + step], final=i + step >= len(ids))
        if not ids:
            ev += p.feed([], final=True)
    r = "".join(v for k, v in ev if k == "reasoning")
    c = "".join(v for k, v in ev if k == "content")
    calls = [(v["function"]["name"], v["function"]["arguments"]) for k, v in ev if k == "tool"]
    deltas = [(v["index"], v["function"]["name"], v["function"]["arguments"]) for k, v in ev if k == "tool_delta"]
    assert deltas == [(i, n, x) for i, (n, x) in enumerate(calls)][:len(deltas)], "deltas = calls"
    return r, c, calls


def both(part, label, ids, want, **kw):
    """whole = one token at a time = want"""
    w, s = run(ids, **kw), run(ids, step=1, **kw)
    check(part, w == s == want, f"{label}{'' if w == s == want else f': whole {w} · stream {s} · want {want}'}")


if "parse" in PARTS:
    sfx = ":opensource"

    def call(args, name="record"):
        return (f"<tool_call{sfx}>{name}" + "".join(f"<arg_key{sfx}>{k}</arg_key{sfx}><arg_value{sfx}>{v}"
                                                   f"</arg_value{sfx}>" for k, v in args) + f"</tool_call{sfx}>")

    def rec(props):
        return [{"type": "function", "function": {"name": "record", "parameters": {"type": "object",
                                                                                  "properties": props}}}]

    # vLLM tests/tool_parsers/test_hy_v4_tool_parser.py
    cases = [("string", '  a"b\\c  ', '  a"b\\c  '), ("integer", "7", 7), ("number", "1.5", 1.5),
             ("boolean", "true", True), ("array", "[1, 2]", [1, 2]), ("object", '{"x": 1}', {"x": 1}),
             ("null", "null", None)]
    n_ok = 0
    for key in (" count ", "\tcount\n", " \t "):
        for vt, raw, val in cases:
            ids = tok(f"<tool_calls{sfx}>" + call([(key, raw)]) + f"</tool_calls{sfx}>")
            want = ("", "", [("record", json.dumps({key: val}, ensure_ascii=False))])
            w, s = run(ids, tools=rec({key: {"type": vt}})), run(ids, tools=rec({key: {"type": vt}}), step=1)
            n_ok += w == s == want
    check("parse", n_ok == 21, f"vLLM whitespace-key / value-type cases: {n_ok}/21 (whole = per token = vLLM's)")
    n_ok = 0
    for padded in ("integer", "string"):
        props = {"count": {"type": "string" if padded == "integer" else "integer"}, " count ": {"type": padded}}
        pairs, vals = [("count", "2"), (" count ", "7")], (["2", 7] if padded == "integer" else [2, "7"])
        for rev in (False, True):
            pp, vv = (pairs[::-1], vals[::-1]) if rev else (pairs, vals)
            ids = tok(f"<tool_calls{sfx}>" + call(pp) + f"</tool_calls{sfx}>")
            want = ("", "", [("record", json.dumps({k: v for (k, _), v in zip(pp, vv)}))])
            n_ok += run(ids, tools=rec(props)) == run(ids, tools=rec(props), step=1) == want
    check("parse", n_ok == 4, f"vLLM: whitespace distinguishes argument names {n_ok}/4")
    props = {" count ": {"type": "integer"}, " label ": {"type": "string"}}
    ids = tok(f"<tool_calls{sfx}>" + call([(" count ", "7"), (" label ", "first")]) + call([(" count ", "9")]) +
              call([(" label ", "last")]) + f"</tool_calls{sfx}>")
    both("parse", "vLLM: argument state resets between calls", ids,
         ("", "", [("record", '{" count ": 7, " label ": "first"}'), ("record", '{" count ": 9}'),
                   ("record", '{" label ": "last"}')]), tools=rec(props))

    TH, THE = hr.THINK, hr.THINK_END
    gw = call([("city", "Seoul"), ("days", "3")], "get_weather")
    gw_args = '{"city": "Seoul", "days": 3}'
    both("parse", "reasoning → content", tok(f"Let me think.\n{THE}\n\nThe answer is 42."),
         ("Let me think.\n", "\n\nThe answer is 42.", []), thinking=True)
    both("parse", "a leading <think> is dropped", tok(f"{TH}hmm{THE}ok"), ("hmm", "ok", []), thinking=True)
    both("parse", "cut off while thinking: all reasoning", tok("한국어 생각 🤔 중"), ("한국어 생각 🤔 중", "", []),
         thinking=True)
    both("parse", "no_think: </think> and <think> in content stay text", tok(f"a{THE}b{TH}c"),
         ("", f"a{THE}b{TH}c", []))
    sr = call([("q", "rain"), ("opts", '{"a": [1]}')], "search")
    both("parse", "reasoning, content, a block of two calls", tok(f"plan{THE}Checking. {hr.CALLS}{gw}\n{sr}{hr.CALLS_END}"),
         ("plan", "Checking. ", [("get_weather", gw_args), ("search", '{"q": "rain", "opts": {"a": [1]}}')]),
         thinking=True)
    both("parse", "<tool_calls> inside reasoning stays reasoning (vLLM)", tok(f"x{hr.CALLS}{gw}{THE}done"),
         (f"x{hr.CALLS}{gw}", "done", []), thinking=True)
    both("parse", "bare <tool_call> (no <tool_calls>)", tok(f"hi {gw}"), ("", "hi ", [("get_weather", gw_args)]))
    both("parse", "stop at </tool_call> (one call: no </tool_calls>)", tok(f"{hr.CALLS}{gw}"),
         ("", "", [("get_weather", gw_args)]))
    both("parse", "text after the block dropped, a later call kept", tok(f"{hr.CALLS}{gw}{hr.CALLS_END} bye {gw}"),
         ("", "", [("get_weather", gw_args)] * 2))
    both("parse", "unknown function kept, its values untyped → strings (vLLM)",
         tok(call([("n", "5"), ("s", "abc"), ("l", "[1, 'x']")], "nope")),
         ("", "", [("nope", '{"n": "5", "s": "abc", "l": "[1, \'x\']"}')]))
    both("parse", "string-typed value stays a string; a non-integer for an integer → JSON fallback (vLLM)",
         tok(call([("city", "42"), ("days", "null")], "get_weather")),
         ("", "", [("get_weather", '{"city": "42", "days": null}')]))
    both("parse", "no arguments", tok(f"{hr.CALL} get_weather {hr.CALL_END}"), ("", "", [("get_weather", "{}")]))
    bad1 = f"{hr.CALL}get_weather{HM.KEY}city{HM.KEY_END} {HM.VALUE}x{HM.VALUE_END}{hr.CALL_END}"
    bad2 = f"{hr.CALL}{HM.KEY}city{HM.KEY_END}{HM.VALUE}x{HM.VALUE_END}{hr.CALL_END}"
    bad3 = f"{hr.CALL}get_weather{HM.KEY}city{HM.KEY_END}{HM.VALUE}x{HM.VALUE_END} junk{hr.CALL_END}"
    for lab, b in (("text between </arg_key> and <arg_value>", bad1), ("empty name", bad2),
                   ("text left between arguments", bad3)):
        both("parse", f"malformed ({lab}) → content text", tok(f"{hr.CALLS}{b}{gw}"),
             ("", b[:-len(hr.CALL_END)], [("get_weather", gw_args)]))
    both("parse", "a call left open by a new <tool_call> → text, the next parsed",
         tok(f"{hr.CALL}get_weather{HM.KEY}city{gw}"), ("", f"{hr.CALL}get_weather{HM.KEY}city",
                                                        [("get_weather", gw_args)]))
    both("parse", "cut off inside a call (length) → text", tok(f"ok {hr.CALLS}{gw[:-len(hr.CALL_END)]}"),
         ("", "ok " + gw[:-len(hr.CALL_END)], []))
    both("parse", "no tools offered: the block is text", tok(f"{hr.CALLS}{gw}{hr.CALLS_END}"),
         ("", f"{hr.CALLS}{gw}{hr.CALLS_END}", []), tools=None)
    both("parse", "tool_choice none: the block is dropped", tok(f"a{hr.CALLS}{gw}{hr.CALLS_END}"), ("", "a", []),
         suppress=True)
    both("parse", "parallel_tool_calls false: the first call only", tok(f"{hr.CALLS}{gw}{gw}{hr.CALLS_END}"),
         ("", "", [("get_weather", gw_args)]), max_calls=1)
    both("parse", "special tokens never show; a literal '<' stays", tok(f"a < b {HM.START}c"), ("", "a < b c", []))
    spelled = chat.seg.encode_text(f"x{THE}y")  # the model spelling the tag in BPE pieces: text, not the tag
    both("parse", "a think tag spelled in pieces stays reasoning (token ids decide)", spelled,
         (f"x{THE}y", "", []), thinking=True)

# ---- force --------------------------------------------------------------------------------------------------------
if "force" in PARTS:
    check("force", chat.force_ids() == [chat.calls, chat.call] == [120035, 120033], "required: <tool_calls><tool_call>")
    f = chat.force_ids("get_weather")
    _, ids = ours(CONVS["tools-loop"], TOOLS)
    hit = any(ids[i:i + len(f) + 1] == f + [chat.ids[HM.KEY]] for i in range(len(ids)))
    check("force", hit, f"named: {f} + <arg_key> appear in the template's own call turn")
    check("force", chat.call_end == 120034 and chat.think_end == 120030 and chat.eos == {120025},
          "stop token </tool_call> 120034 · </think> 120030 · eos {120025}")

print(f"[chat] {'all ok' if not FAIL else str(len(FAIL)) + ' failed'}")
sys.exit(1 if FAIL else 0)
