# SPDX-License-Identifier: Apache-2.0
# Ported from vLLM @ c58be70, vllm/tool_parsers/hy_v4_tool_parser.py:141-520 (Copyright contributors to the vLLM
# project, Apache-2.0): the argument-value typing of the hy_v4 tool parser, unchanged except that its warnings
# (unresolvable / cyclic $ref, unknown tool) are not logged. ToolSchema = {"name", "parameters"} of a request tool.
"""Tool-call argument values (the model writes every value as text) → typed values by the tool's JSON schema, as
vLLM's hy_v4 parser types them: null if the schema allows it → bool → int → number → json.loads for other types →
the raw string → json.loads / ast.literal_eval."""
from __future__ import annotations

import ast
import copy
import json
from typing import Any
from urllib.parse import unquote

ToolSchema = dict

_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "bool": "boolean",
    "binary": "boolean",
    "int": "integer",
    "float": "number",
    "double": "number",
    "list": "array",
    "dict": "object",
    "map": "object",
}

# Prefix-based wildcard matching for non-standard type names.
# Following the same approach as qwen3coder_tool_parser._convert_param_value
# which uses param_type.startswith("int"), startswith("uint"), etc.
_INTEGER_PREFIXES: tuple[str, ...] = ("int", "uint", "long", "short", "unsigned")
_NUMBER_PREFIXES: tuple[str, ...] = ("num", "float")
_SCHEMA_TYPE_KEYS: tuple[str, ...] = ("type", "anyOf", "oneOf")
_MAX_REF_HOPS = 3
_MAX_ANCHOR_DEPTH = 8


def _normalize_type(raw_type: str) -> str:
    """Map non-standard type aliases to JSON Schema standard names.

    First performs exact lookup in _TYPE_ALIASES. On miss, falls back to
    prefix-based matching using startswith()
      - int*/uint*/long*/short*/unsigned* → "integer"
      - num*/float* → "number"
    """
    exact = _TYPE_ALIASES.get(raw_type)
    if exact is not None:
        return exact
    lower = raw_type.lower()
    if any(lower.startswith(p) for p in _INTEGER_PREFIXES):
        return "integer"
    if any(lower.startswith(p) for p in _NUMBER_PREFIXES):
        return "number"
    return raw_type


def _is_ref_type(schema: Any) -> bool:
    """Return whether a schema expresses its type only through `$ref`."""
    return (
        isinstance(schema, dict)
        and isinstance(schema.get("$ref"), str)
        and not any(schema.get(key) for key in _SCHEMA_TYPE_KEYS)
    )


def _resolve_json_pointer(root_schema: Any, pointer: str) -> Any:
    """Resolve a local JSON Pointer against the parameter schema."""
    if pointer == "":
        return root_schema
    if not pointer.startswith("/"):
        return None

    target = root_schema
    for raw_token in pointer[1:].split("/"):
        token = unquote(raw_token).replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict):
            if token not in target:
                return None
            target = target[token]
        elif isinstance(target, list):
            if not token.isdigit() or int(token) >= len(target):
                return None
            target = target[int(token)]
        else:
            return None
    return target


def _find_schema_anchor(
    root_schema: Any,
    anchor: str,
) -> dict[str, Any] | None:
    """Find a local JSON Schema anchor with bounded traversal."""
    stack: list[tuple[Any, int]] = [(root_schema, 0)]
    visited: set[int] = set()
    while stack:
        node, depth = stack.pop()
        if depth > _MAX_ANCHOR_DEPTH or id(node) in visited:
            continue
        visited.add(id(node))
        if isinstance(node, dict):
            if node.get("$anchor") == anchor:
                return node
            children = list(node.values())
        elif isinstance(node, list):
            children = node
        else:
            continue
        stack.extend((child, depth + 1) for child in children)
    return None


def _resolve_local_schema_ref(
    root_schema: dict[str, Any],
    ref: str,
) -> dict[str, Any] | None:
    """Resolve a same-document pointer, root reference, or anchor."""
    base, separator, fragment = ref.partition("#")
    # Never fetch external schema documents from the parsing path.
    if not separator or base:
        return None
    if fragment == "" or fragment.startswith("/"):
        target = _resolve_json_pointer(root_schema, fragment)
    else:
        target = _find_schema_anchor(root_schema, unquote(fragment))
    return target if isinstance(target, dict) else None


def _resolve_ref_type(
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
    ref_hops: int = 0,
) -> dict[str, Any]:
    """Resolve a reference to type information, without mutating the schema."""
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return {}
    if ref in seen_refs:
        return {}
    if ref_hops >= _MAX_REF_HOPS:
        return {}

    target = _resolve_local_schema_ref(root_schema, ref)
    if target is None:
        return {}

    type_schema = {
        key: copy.deepcopy(target[key]) for key in _SCHEMA_TYPE_KEYS if target.get(key)
    }
    if type_schema:
        return (
            _resolve_union_ref_types(
                type_schema, root_schema, seen_refs | {ref}, ref_hops + 1
            )
            or type_schema
        )
    if _is_ref_type(target):
        return _resolve_ref_type(target, root_schema, seen_refs | {ref}, ref_hops + 1)
    return {}


def _resolve_union_ref_types(
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
    ref_hops: int = 0,
) -> dict[str, Any] | None:
    """Resolve reference-only branches of `anyOf` and `oneOf`."""
    resolved_schema: dict[str, Any] | None = None
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if not isinstance(branches, list):
            continue
        if not any(_is_ref_type(branch) for branch in branches):
            continue
        if resolved_schema is None:
            resolved_schema = copy.deepcopy(schema)
        for index, branch in enumerate(resolved_schema[union_key]):
            if not _is_ref_type(branch):
                continue
            resolved_branch = _resolve_ref_type(
                branch, root_schema, seen_refs, ref_hops
            )
            if resolved_branch:
                resolved_schema[union_key][index] = resolved_branch
    return resolved_schema


def _get_arg_schema(
    function_name: str,
    arg_key: str,
    tools: list[ToolSchema] | None,
) -> dict[str, Any]:
    """Look up an argument and resolve its local schema type references."""
    if tools is None:
        return {}
    for tool in tools:
        if tool.get("name") != function_name:
            continue
        parameters = tool.get("parameters")
        if not isinstance(parameters, dict):
            return {}
        properties = parameters.get("properties")
        if not isinstance(properties, dict):
            return {}
        arg_schema = properties.get(arg_key, {})
        if not isinstance(arg_schema, dict):
            return {}
        try:
            if _is_ref_type(arg_schema):
                return _resolve_ref_type(arg_schema, parameters) or arg_schema
            return _resolve_union_ref_types(arg_schema, parameters) or arg_schema
        except Exception as exc:
            return {}
    return {}


def _get_schema_options(arg_schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize any property schema into a list of sub-schemas.
    - has type (single type) → return [arg_schema]
    - anyOf / oneOf → recursively expand union branches
    - fallback → [{"type": "string"}]

    Note: single `type` has the highest priority.
    """
    if "type" in arg_schema:
        type_val = arg_schema["type"]
        # JSON Schema allows "type" to be an array to represent union types,
        # e.g. "type": ["string", "object"].
        # Expand it into an anyOf-equivalent format:
        #   [{"type": "string"}, {"type": "object"}]
        # so that _get_types / _parse_value can handle it uniformly later.
        if isinstance(type_val, list):
            return [{"type": t} for t in type_val]
        return [arg_schema]
    for union_key in ("anyOf", "oneOf"):
        if union_key in arg_schema:
            # A resolved reference may itself expose a union or type array.
            return [
                option
                for branch in arg_schema[union_key]
                for option in _get_schema_options(branch)
            ]

    return [{"type": "string"}]


def _get_types(arg_schema: dict[str, Any]) -> set[str]:
    """Extract normalized, non-null type set from a property schema."""
    schemas = _get_schema_options(arg_schema)
    return {_normalize_type(s.get("type", "string")) for s in schemas} - {"null"}


def _allows_null(arg_schema: dict[str, Any]) -> bool:
    """Return whether the property schema admits a null value."""
    return any(
        _normalize_type(schema.get("type", "string")) == "null"
        for schema in _get_schema_options(arg_schema)
    )


def _is_only_string_type(
    function_name: str,
    arg_key: str,
    tools: list[ToolSchema] | None,
) -> bool:
    """Stream partial values only for non-nullable pure strings.

    A quoted prefix cannot grow into an unquoted null, array, or object.
    """
    arg_schema = _get_arg_schema(function_name, arg_key, tools)
    return _get_types(arg_schema) == {"string"} and not _allows_null(arg_schema)


def _try_parse_bool(value: str) -> bool | None:
    """Try to parse a string as bool; return None on failure."""
    lower = value.lower()
    if lower == "true":
        return True
    elif lower == "false":
        return False
    return None


def _try_parse_int(value: str) -> int | None:
    """Try to parse a string as int; return None on failure."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _try_parse_wildcard_number(value: str) -> int | float | None:
    """Try to parse a string as a number (int or float).

    Decision rule: if the string contains '.' or 'e'/'E' (scientific notation),
    parse as float; otherwise parse as int.

    Examples: "5" → 5, "5.0" → 5.0, "1e3" → 1000.0, "-3" → -3.
    Return None on failure.
    """
    try:
        if "." in value or "e" in value or "E" in value:
            return float(value)
        return int(value)
    except (ValueError, TypeError):
        return None


def _deserialize(value: str) -> Any:
    """Deserialize a string value using json.loads then ast.literal_eval."""
    try:
        return json.loads(value)
    except Exception:
        pass
    try:
        return ast.literal_eval(value)
    except Exception:
        pass
    return value


def _parse_value(
    value: str,
    function_name: str,
    arg_key: str,
    tools: list[ToolSchema] | None,
) -> Any:
    """Unified argument value parser with anyOf/oneOf support.

    Fallthrough chain:
        null → bool → int → number(wildcard_number)
        → json.loads for array/object → string → _deserialize
    """
    arg_schema = _get_arg_schema(function_name, arg_key, tools)
    types = _get_types(arg_schema)
    if value == "null" and _allows_null(arg_schema):
        return None

    # 1. Try bool
    if "boolean" in types:
        result_bool = _try_parse_bool(value)
        if result_bool is not None:
            return result_bool

    # 2. Try int
    if "integer" in types:
        result_int = _try_parse_int(value)
        if result_int is not None:
            return result_int

    # 3. Try number (wildcard_number: int if no '.'/e/E, float otherwise)
    if "number" in types:
        result_number = _try_parse_wildcard_number(value)
        if result_number is not None:
            return result_number

    # 4. Try json.loads (covers array/object and other unlisted types)
    if types - {"string", "boolean", "integer", "number"}:
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            pass

    # 5. String fallback
    if "string" in types:
        return value

    # 6. Final fallback
    return _deserialize(value)
