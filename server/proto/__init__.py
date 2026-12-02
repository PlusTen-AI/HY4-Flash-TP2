"""The Hy4 chat protocol: chat_template.jinja (the checkpoint's file, unchanged, Tencent Hy License 1.0 — see
LICENSE.Tencent-Hy), render.py (common: the template run as Hugging Face runs it with client text marked; the
template's markers are server/chat_model.py's), tokens.py (common: rendered spans → ids, client text never an added
token), stream.py (common: the detokeniser, tool-call events), tool_args.py (argument typing ported from vLLM's hy_v4
tool parser, Apache-2.0; server/chat_model.py parse_call)."""
