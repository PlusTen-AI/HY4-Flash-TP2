"""dfly_prompts.py — the DFly runs' prompts: prompts.json's ko_short / en_tools plus code_think, a thinking + code
request rendered as tools/ref/prompts.py renders the gate's (the checkpoint's chat template, reasoning_effort high,
tokenizer.json without special tokens added)."""
import json
import os
import sys

CODE = ("Write a Python function `monthly_report(path)` that reads a CSV file of bank transactions (columns: date in "
        "YYYY-MM-DD, account, amount) and returns, for every account, the total per month and the largest single "
        "transaction. Use type hints, skip and count malformed rows instead of failing, and add two short pytest "
        "tests.")


def code_think(model_dir):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(root, "tools", "ref"))
    from prompts import render, template_env
    from tokenizers import Tokenizer
    tmpl = template_env().from_string(open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read())
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    return tok.encode(render(tmpl, [{"role": "user", "content": CODE}]), add_special_tokens=False).ids


def load(model_dir, prompts_json):
    P = json.load(open(prompts_json))
    return {"ko_short": P["ko_short"], "en_tools": P["en_tools"], "code_think": code_think(model_dir)}
