"""Hy4 flash's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): the template's markers
(server/proto/chat_template.jinja, tencent/Hy4-flash @ 1e3e400), the efforts onto its reasoning_effort, and the
tool-call grammar of vLLM's hy_v4 tool parser with its argument typing (proto/tool_args.py). The reply flow is the
common BlockParser (vLLM's hy_v4 reasoning and tool parsers, on token ids so text the model spells in pieces stays text):
the reply starts in reasoning when the prompt ends with an open <think> (a leading <think> is dropped); </think>
switches to content; with tools offered, <tool_calls> (or a bare <tool_call>, as vLLM) starts the tool block of
<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>; each call is emitted at its </tool_call> (the
one-call stop token ends the reply there), arguments typed by the tool's schema as vLLM's _parse_value and dumped as
JSON (ensure_ascii False); text between and after the calls is dropped (vLLM). A call that breaks the grammar (vLLM
strict: empty name, unbalanced tags, text left between arguments) is returned as content text. Added tokens marked
special (turn markers, …) never show in text; the think / tool / arg tags outside the places above are text, as vLLM's
skip_special_tokens decoding keeps them. <｜hy_end｜> (generation_config eos 120025) ends the reply. Stdlib only."""
from proto.tool_args import _parse_value

# ---- the template ---------------------------------------------------------------------------------------------------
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
# a call body's structure (parse_call): the argument tags — and the turn markers, which split a body's text as 0.2.2's
# parser did (a call holding one breaks the grammar)
GRAMMAR = (KEY, KEY_END, VALUE, VALUE_END, START, MIDDLE, END)
KNOWN_ROLES = ("system", "user", "assistant", "tool")  # roles the template compares against (others print their name)
KWARGS = ("preserved_thinking", "raw_last_assistant", "fallback_strategy")  # client template kwargs passed through
MSG_STARTS = (START,)  # the marker that opens every message (its role follows as text): the scheduler keeps a prefix
# checkpoint at the start of a prompt's last message (P146)


def prepare_message(m):
    """The template only compares, tests for emptiness and concatenates client strings: nothing to do first."""
    return m


# ---- efforts --------------------------------------------------------------------------------------------------------
# The template knows reasoning_effort high and no_think: none / no_think / enable_thinking false → no_think; minimal,
# low → high with [thinking] budget_low; medium → high with budget_medium; high, xhigh, max or none named → high with
# budget_high (0 = no budget)
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
EFFORT_DEFAULT = "high"
OFF_CLOSES_THINK = False  # the template has an off value of its own (no_think)


def template_vars(thinking, level):
    """The template's reasoning_effort: high when thinking (level picks only the budget), else no_think."""
    return {"reasoning_effort": "high" if thinking else "no_think"}


def tool_kwargs(body, kw):
    """No template options from other request fields."""
    return kw


# ---- tool calls -----------------------------------------------------------------------------------------------------
def parse_call(parser, body):
    """One call's ids (between <tool_call> and </tool_call>) → (name, arguments dict), or None when it breaks the
    grammar (vLLM's hy_v4: NAME<arg_key>k</arg_key><arg_value>v</arg_value>…, values typed by the tool's schema)."""
    c, items, run = parser.c, [], []
    key, key_end, value, value_end = c.ids[KEY], c.ids[KEY_END], c.ids[VALUE], c.ids[VALUE_END]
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
        if items[i] != ("m", key):
            return None
        i += 1
        k = ""
        if i < len(items) and items[i][0] == "t":
            k, i = items[i][1], i + 1
        if items[i:i + 2] != [("m", key_end), ("m", value)]:  # <arg_value> right after </arg_key>
            return None
        i += 2
        v = ""
        if i < len(items) and items[i][0] == "t":
            v, i = items[i][1], i + 1
        if items[i:i + 1] != [("m", value_end)]:
            return None
        i += 1
        args[k] = _parse_value(v, name, k, parser.schemas)
    return name, args
