"""The checkpoint's chat_template.jinja run as Hugging Face runs it (transformers' chat-template environment: sandboxed
jinja2, trim_blocks / lstrip_blocks, loopcontrols, its own tojson without HTML escaping, raise_exception), with every
client string marked so the tokenizer can tell the template's own text from the client's.

Marking: before rendering, each non-empty string the template can print that came from the client (message content,
reasoning, roles the template does not know, tool-call names / argument keys and values, tool names / descriptions /
parameter schemas, keys included) is wrapped as O + text + C, where O / C are two Unicode noncharacters that occur in
no client string of the request (chosen per request, so any text is allowed). The template only compares, tests for
emptiness and concatenates client strings (json.dumps keeps the marks inside the quotes), so the rendered text is the
plain one with each client string marked in place. Splitting at the marks gives the spans: template text, where the
added tokens are the template's markers, and client text, which is never matched against the added tokens."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_template.jinja")

HYTK = ":opensource"
START = f"<｜hy_start{HYTK}｜>"
MIDDLE = f"<｜hy_middle{HYTK}｜>"
END = f"<｜hy_end{HYTK}｜>"
THINK = f"<think{HYTK}>"
THINK_END = f"</think{HYTK}>"
CALLS = f"<tool_calls{HYTK}>"
CALLS_END = f"</tool_calls{HYTK}>"
CALL = f"<tool_call{HYTK}>"
CALL_END = f"</tool_call{HYTK}>"
KEY = f"<arg_key{HYTK}>"
KEY_END = f"</arg_key{HYTK}>"
VALUE = f"<arg_value{HYTK}>"
VALUE_END = f"</arg_value{HYTK}>"
EFFORTS = ("no_think", "high")  # the template's reasoning_effort values
KNOWN_ROLES = ("system", "user", "assistant", "tool")  # roles the template compares against (others print their name)
KWARGS = ("preserved_thinking", "raw_last_assistant", "fallback_strategy")  # client template kwargs passed through

# noncharacters: never assigned, so text that has them is rare — the pair is still checked per request
_MARKS = [chr(c) for c in range(0xFDD0, 0xFDF0)] + [chr((p << 16) | 0xFFFE) for p in range(1, 17)] + \
         [chr((p << 16) | 0xFFFF) for p in range(1, 17)]


class TemplateError(ValueError):
    """The template refused the conversation (its raise_exception, or a shape it cannot render)."""


def _environment():
    """transformers' _compile_jinja_template environment."""
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        return datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def load_template(path=TEMPLATE):
    with open(path, encoding="utf-8") as f:
        return _environment().from_string(f.read())


@dataclass(frozen=True)
class Rendered:
    """spans: (client, text) pieces in order; reasoning: the reply starts inside a thinking block (the prompt's last
    template think tag is an open <think>)."""
    spans: tuple
    reasoning: bool

    @property
    def text(self):
        return "".join(s for _, s in self.spans)


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


def _pick_marks(*trees):
    """The first two marks no client string contains (usually the first two: two scans of the text)."""
    strings, free = [s for t in trees for s in _strings(t)], []
    for m in _MARKS:
        if not any(m in s for s in strings):
            free.append(m)
            if len(free) == 2:
                return free[0], free[1]
    raise TemplateError("the request uses every reserved marker character")


class _Marker:
    def __init__(self, o, c):
        self.o, self.c = o, c

    def s(self, x):
        return self.o + x + self.c if isinstance(x, str) and x else x

    def tree(self, x):
        if isinstance(x, str):
            return self.s(x)
        if isinstance(x, dict):
            return {self.s(k): self.tree(v) for k, v in x.items()}
        if isinstance(x, list):
            return [self.tree(v) for v in x]
        return x

    def message(self, m):
        out = dict(m)
        if m["role"] not in KNOWN_ROLES:
            out["role"] = self.s(m["role"])
        out["content"] = self.s(m.get("content"))
        for k in ("reasoning", "reasoning_content"):
            if k in m:
                out[k] = self.s(m[k])
        if m.get("tool_calls"):
            out["tool_calls"] = [dict(tc, function=dict(tc["function"], name=self.s(tc["function"]["name"]),
                                                        arguments=self.tree(tc["function"]["arguments"])))
                                 for tc in m["tool_calls"]]
        return out

    def tool(self, t):
        f = dict(t["function"])
        for k in ("name", "description"):
            f[k] = self.s(f.get(k))
        f["parameters"] = self.tree(f.get("parameters"))
        return dict(t, function=f)


def _split(text, o, c):
    """O…C-marked text → ((client, piece), …), adjacent pieces of the same kind joined."""
    parts = text.split(o)
    spans = [(False, parts[0])] if parts[0] else []
    for p in parts[1:]:
        inner, sep, rest = p.partition(c)
        if not sep or c in rest:
            raise TemplateError("template output is not marked consistently")
        spans.append((True, inner))
        if rest:
            spans.append((False, rest))
    out = []
    for k, s in spans:
        if out and out[-1][0] == k:
            out[-1] = (k, out[-1][1] + s)
        else:
            out.append((k, s))
    return tuple(out)


def _opens_thinking(spans):
    """Whether the last think tag the template wrote opens a thinking block."""
    for client, s in reversed(spans):
        if client:
            continue
        a, b = s.rfind(THINK), s.rfind(THINK_END)
        if a >= 0 or b >= 0:
            return a > b
    return False


def render(template, messages, tools=None, effort="high", kwargs=None, add_generation_prompt=True, plain=True):
    """messages / tools: already normalised as vLLM hands them to the template (chat.normalize_*). effort: the
    template's reasoning_effort. plain: mark client text (False: one template span — a plain tokenizer's view)."""
    kw = {k: v for k, v in (kwargs or {}).items() if k in KWARGS}
    if plain:
        o, c = _pick_marks(messages, tools)
        mk = _Marker(o, c)
        msgs = [mk.message(m) for m in messages]
        tl = [mk.tool(t) for t in tools] if tools else tools
    else:
        msgs, tl = messages, tools
    try:
        text = template.render(messages=msgs, tools=tl, add_generation_prompt=add_generation_prompt,
                               reasoning_effort=effort, **kw)
    except jinja2.exceptions.TemplateError as e:
        raise TemplateError(str(e)) from e
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        raise TemplateError(f"the chat template cannot render this conversation: {e}") from e
    spans = _split(text, o, c) if plain else ((False, text),)
    return Rendered(spans, _opens_thinking(spans))
