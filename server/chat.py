"""Chat side of the server for Hy4: the checkpoint's chat_template.jinja rendered as Hugging Face renders it
(server/hy4_proto/render.py), the rendered spans turned into ids (hy4_proto/tokens.py), plus what the HTTP front needs
around it: the request's thinking decision, message / tool normalisation as vLLM hands them to the template,
incremental detokenising and a streaming parser. Pure Python on the head node; the engine never sees text.

Client text can never become a control token (server.plain_specials, default on): every client string is marked
before rendering, and only the template's own text may hold added tokens; the text between two of them is one BPE run
as in Hugging Face, so a prompt without special-looking text gets the plain tokenizer's ids.

Efforts (the template knows only high and no_think): none / no_think / enable_thinking false → no_think; minimal, low →
high with [thinking] budget_low; medium → high with budget_medium; high, xhigh, max or none named → high with
budget_high (0 = no budget); anything else → 400.

Parser (vLLM's hy_v4 reasoning and tool parsers, on token ids so text the model spells in pieces stays text): the
reply starts in reasoning when the prompt ends with an open <think> (a leading <think> is dropped); </think> switches
to content; with tools offered, <tool_calls> (or a bare <tool_call>, as vLLM) starts the tool block of
<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>; each call is emitted at its </tool_call>
(the one-call stop token ends the reply there), arguments typed by the tool's schema as vLLM's _parse_value
(hy4_proto/tool_args.py) and dumped as JSON (ensure_ascii False); text between and after the calls is dropped (vLLM). A
call that breaks the grammar (vLLM strict: empty name, unbalanced tags, text left between arguments) is returned as
content text. Added tokens marked special (turn markers, …) never show in text; the think / tool / arg tags outside
the places above are text, as vLLM's skip_special_tokens decoding keeps them. <｜hy_end｜> (generation_config eos
120025) ends the reply — the scheduler stops there."""
import json
import os
import uuid

from hy4_proto import render as hr
from hy4_proto.tokens import SpanTokenizer
from hy4_proto.tool_args import _parse_value

try:
    import qlog  # tools/qlog.py (the server puts tools/ on the path)
except ImportError:  # pragma: no cover — chat.py used on its own
    qlog = None

TemplateError = hr.TemplateError
EFFORTS = ("none", "no_think", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
TEXT_PARTS = ("text", "input_text", "output_text")
BILLING_HEADER = "x-anthropic-billing-header"  # vLLM drops this line of system text (it changes every request)


def thinking_mode(body):
    """Thinking on/off and budget level from any of the request forms clients use, read in one place so the template
    and the parser see the same decision: reasoning_effort (OpenAI; as vLLM it overrides chat_template_kwargs'),
    chat_template_kwargs {enable_thinking (wins for on/off), reasoning_effort}, reasoning {enabled, effort}
    (OpenRouter style), think (Ollama style: bool or a level).
    Effort none / no_think turns thinking off wherever it comes from. Levels (the [thinking] budget_* key):
    minimal / low → low, medium → medium, high / xhigh / max / unset → high. Returns (enabled, level or None)."""
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    r = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    think = body.get("think")
    eff = next((v for v in (body.get("reasoning_effort"), kw.get("reasoning_effort"), r.get("effort"),
                            think if isinstance(think, str) else None) if v is not None), None)
    if eff is not None and (not isinstance(eff, str) or eff.lower() not in EFFORTS):
        raise ValueError(f"reasoning effort must be one of {', '.join(EFFORTS)}, got {eff!r}")
    eff = eff.lower() if eff is not None else None
    if "enable_thinking" in kw:
        en = kw["enable_thinking"] not in (False, 0, "false")
    elif r.get("enabled") is not None:
        en = bool(r["enabled"])
    elif isinstance(think, bool):
        en = think
    else:
        en = True
    if eff in ("none", "no_think"):
        en = False
    return en, (EFFORT_LEVEL.get(eff, "high") if en else None)


def normalize_tools(tools):
    """Tools as vLLM's request model dumps them: {"type": "function", "function": {name, description, parameters,
    strict / defer_loading when set}} (description / parameters null when absent, other keys dropped; a tool-level
    defer_loading moves into the function, where the template reads it)."""
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise ValueError("`tools` must not be an empty array. Either provide at least one tool or omit the field "
                         "entirely.")
    out = []
    for t in tools:
        f = (t or {}).get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise ValueError("each tool needs function.name")
        if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
            raise ValueError("function.parameters must be an object")
        g = {"name": f["name"], "description": f.get("description"), "parameters": f.get("parameters")}
        for k in ("strict", "defer_loading"):
            v = f.get(k) if f.get(k) is not None else (t.get(k) if k == "defer_loading" else None)
            if v is not None:
                g[k] = v
        out.append({"type": "function", "function": g})
    return out


def _text(i, role, c):
    """A message's content as vLLM's "string" content format gives it to this template: text parts joined by "\\n"."""
    if c is None:
        return ""
    if isinstance(c, str):
        c = [c]
    if not isinstance(c, list):
        raise ValueError(f"messages[{i}].content must be a string or an array of content parts")
    texts = []
    for p in c:
        if isinstance(p, str):
            t = p
        elif isinstance(p, dict) and p.get("type", "text") in TEXT_PARTS + ("refusal",):
            t = p.get("refusal" if p.get("type") == "refusal" else "text")
            if t is None:
                continue
            if not isinstance(t, str):
                raise ValueError(f"messages[{i}]: text parts need a string")
        else:
            raise ValueError(f"messages[{i}]: only text content parts are supported (this model reads text only)")
        if role == "system" and t.startswith(BILLING_HEADER):
            t = t.partition("\n")[2]
            if not t:
                continue
        texts.append(t)
    return "\n".join(texts)


def _tool_calls(i, calls):
    """Assistant tool_calls as vLLM gives them to the template: arguments parsed from their JSON string into an object
    (empty, invalid or not an object → {})."""
    out = []
    for tc in calls:
        if not isinstance(tc, dict):
            raise ValueError("assistant tool_calls entries must be objects.")
        f = tc.get("function")
        if tc.get("type", "function") != "function" or not isinstance(f, dict):
            raise ValueError("chat completions only support assistant tool_calls of type 'function'.")
        if not isinstance(f.get("name"), str):
            raise ValueError(f"messages[{i}].tool_calls: each call needs function.name")
        a = f.get("arguments")
        if not a:
            a = {}
        elif isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                a = {}
        if not isinstance(a, dict):
            a = {}
        out.append(dict(tc, function=dict(f, arguments=a)))
    return out


def normalize_messages(messages):
    """OpenAI chat messages → the conversation vLLM renders: content as one string, reasoning_content folded into
    reasoning (both set), tool-call arguments as objects; "developer" messages become system ones and, when any is
    sent, all system messages are merged into one at the front ("\\n\\n" between them) — vLLM's rule for a template
    that does not name the developer role. Media parts are refused (this checkpoint reads text only)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out, dev = [], False
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError(f"messages[{i}] must be an object with a role")
        role = m["role"]
        c = m.get("content")
        if role == "assistant" and isinstance(m.get("refusal"), str) and m["refusal"] and not c:
            c = [{"type": "refusal", "refusal": m["refusal"]}]
        n = {"role": role, "content": _text(i, role, c)}
        if role == "assistant":
            rs = m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content")
            if rs is not None:
                if not isinstance(rs, str):
                    raise ValueError(f"messages[{i}].reasoning must be a string")
                n["reasoning"] = n["reasoning_content"] = rs
            if m.get("tool_calls"):
                if not isinstance(m["tool_calls"], list):
                    raise ValueError(f"messages[{i}].tool_calls must be an array")
                n["tool_calls"] = _tool_calls(i, m["tool_calls"])
        elif role == "tool" and m.get("tool_call_id") is not None:
            n["tool_call_id"] = m["tool_call_id"]
        if isinstance(m.get("name"), str):
            n["name"] = m["name"]
        if role == "developer":
            n["role"], dev = "system", True
        out.append(n)
    if dev and any(m["role"] == "system" for m in out[1:]):
        sysc = [m["content"] for m in out if m["role"] == "system" and m["content"]]
        out = [{"role": "system", "content": "\n\n".join(sysc)}] + [m for m in out if m["role"] != "system"]
    return out


class Chat:
    def __init__(self, model_dir, plain_specials=True):
        self.seg = SpanTokenizer(model_dir)
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        self.plain = plain_specials
        self.template = hr.load_template()
        own = os.path.join(model_dir, "chat_template.jinja")
        if qlog and os.path.exists(own):  # the served template is the repo's copy; say so if the checkpoint differs
            with open(own, encoding="utf-8") as f, open(hr.TEMPLATE, encoding="utf-8") as g:
                if f.read() != g.read().split("\n", 1)[1]:
                    qlog.warn("chat", f"{own} differs from server/hy4_proto/chat_template.jinja (serving the latter)")
        a = self.seg.added
        self.ids = {s: a[s] for s in (hr.START, hr.MIDDLE, hr.END, hr.THINK, hr.THINK_END, hr.CALLS, hr.CALLS_END,
                                      hr.CALL, hr.CALL_END, hr.KEY, hr.KEY_END, hr.VALUE, hr.VALUE_END)}
        self.think, self.think_end = a[hr.THINK], a[hr.THINK_END]
        self.calls, self.calls_end, self.call, self.call_end = a[hr.CALLS], a[hr.CALLS_END], a[hr.CALL], a[hr.CALL_END]
        self.key, self.key_end, self.value, self.value_end = a[hr.KEY], a[hr.KEY_END], a[hr.VALUE], a[hr.VALUE_END]
        self.markers = set(self.ids.values())
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # server defaults = generation_config (vLLM: request → these → OpenAI defaults)
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}

    def render(self, messages, tools=None, thinking=True, level="high", kwargs=None, add_generation_prompt=True):
        """→ hy4_proto.render.Rendered (.spans, .text, .reasoning: the reply starts inside the thinking — the parser's
        and the scheduler's thinking state). kwargs: the client's chat_template_kwargs (preserved_thinking,
        raw_last_assistant, fallback_strategy pass through; enable_thinking / reasoning_effort are already decided in
        thinking; level only picks the budget)."""
        return hr.render(self.template, messages, tools, "high" if thinking else "no_think", kwargs,
                         add_generation_prompt, self.plain)

    def encode_chat(self, rendered):
        return self.seg.encode_spans(rendered.spans)

    def force_ids(self, named=None):
        """tool_choice forcing: required — <tool_calls><tool_call> (the template always opens a block with both);
        named — and the name's own BPE run (in the template a name sits between two added tokens, so its ids are what
        the model would write)."""
        ids = [self.calls, self.call]
        return ids + (self.seg.encode_text(named) if named else [])

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM."""
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


class Detok:
    """Incremental detokeniser (vLLM's prefix/read offsets): each step decodes only a short window, so a long answer
    costs O(n); an unfinished UTF-8 sequence (replacement character at the end) is held back until it completes.
    skip: drop special tokens (vLLM's skip_special_tokens: the think / tool / arg tags are not special, they stay)."""

    def __init__(self, chat, skip=True):
        self.chat, self.skip, self.ids, self.pre, self.read = chat, skip, [], 0, 0

    def _d(self, ids):
        return self.chat.decode(ids, self.skip)

    def add(self, ids):
        self.ids += ids
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        if len(txt) <= len(head) or txt.endswith("�"):
            return ""
        self.pre, self.read = self.read, len(self.ids)
        return txt[len(head):]

    def flush(self):
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        self.ids, self.pre, self.read = [], 0, 0
        return txt[len(head):]


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). thinking: the reply starts in reasoning (Rendered.reasoning); tools: the request's tool list
    (None: tool blocks stay text); suppress: tool_choice "none" (a tool block the model writes anyway is dropped);
    max_calls: parallel_tool_calls false / named → the first call only (vLLM keeps the first)."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.schemas = [t["function"] for t in self.tools] if self.tools else None
        self.state = "reasoning" if thinking else "content"
        self.first = True
        self.det = Detok(chat)
        self.body, self.ncall, self.max_calls = [], 0, max_calls

    def _text(self, ev, txt, kind=None):
        if txt:
            kind = kind or ("reasoning" if self.state == "reasoning" else "content")
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _parse(self, body):
        """One call's ids (between <tool_call> and </tool_call>) → (name, arguments dict), or None when it breaks the
        grammar."""
        c, items, run = self.c, [], []
        for t in body:  # ("m", id) markers and ("t", text) runs
            if t in c.markers:
                if run:
                    items.append(("t", c.decode(run)))
                    run = []
                items.append(("m", t))
            else:
                run.append(t)
        if run:
            items.append(("t", c.decode(run)))
        i, name = 0, ""
        if i < len(items) and items[i][0] == "t":
            name, i = items[i][1].strip(), i + 1
        if not name:
            return None
        args = {}
        while i < len(items):
            if items[i][0] == "t":
                if items[i][1].strip():  # text between arguments
                    return None
                i += 1
                continue
            if items[i] != ("m", c.key):
                return None
            i += 1
            k = ""
            if i < len(items) and items[i][0] == "t":
                k, i = items[i][1], i + 1
            if items[i:i + 2] != [("m", c.key_end), ("m", c.value)]:  # <arg_value> right after </arg_key>
                return None
            i += 2
            v = ""
            if i < len(items) and items[i][0] == "t":
                v, i = items[i][1], i + 1
            if items[i:i + 1] != [("m", c.value_end)]:
                return None
            i += 1
            args[k] = _parse_value(v, name, k, self.schemas)
        return name, args

    def _call(self, ev, broken=False):
        body, self.body = self.body, []
        if self.suppress:
            return
        p = None if broken else self._parse(body)
        if p is None:
            if qlog:
                qlog.warn("parse", "malformed tool call kept as text")
            self._text(ev, self.c.decode([self.c.call] + body), "content")
            return
        if self.max_calls is not None and self.ncall >= self.max_calls:
            return
        call = {"id": f"chatcmpl-tool-{uuid.uuid4().hex}", "type": "function",
                "function": {"name": p[0], "arguments": json.dumps(p[1], ensure_ascii=False)}}
        ev.append(("tool_delta", {"index": self.ncall, "id": call["id"], "type": "function",
                                  "function": dict(call["function"])}))
        ev.append(("tool", call))
        self.ncall += 1

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            first, self.first = self.first, False
            st = self.state
            if st == "reasoning":
                if t == c.think_end:
                    self._text(ev, self.det.flush())
                    self.state = "content"
                elif not (first and t == c.think):
                    self._text(ev, self.det.add([t]))
            elif st == "content":
                if self.tools is not None and t in (c.calls, c.call):
                    self._text(ev, self.det.flush())
                    self.state = "call" if t == c.call else "block"
                else:
                    self._text(ev, self.det.add([t]))
            elif st == "call":
                if t == c.call_end:
                    self._call(ev)
                    self.state = "block"
                elif t in (c.call, c.calls, c.calls_end, c.think, c.think_end):  # a call left open: not a call
                    self._call(ev, broken=True)
                    self.state = "call" if t == c.call else "block"
                else:
                    self.body.append(t)
            elif t == c.call:  # "block": between / after the calls only another call counts (vLLM drops the rest)
                self.state = "call"
        if final:
            if self.state == "call":  # cut off inside a call (length): the client gets the text
                self._call(ev, broken=True)
            self._text(ev, self.det.flush())
        return ev
