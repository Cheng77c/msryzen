"""Enumerating the HTTP surface for I11 (no hand-written route list).

Source of truth: the FastAPI app itself.

* ``operations(app)`` reads ``app.openapi()`` (path/query parameters, JSON and form body
  fields, with ``$ref`` resolved) and merges, per ``(method, path)``, the *raw-body* keys of
  handlers that read ``await request.json()`` and so declare nothing in the schema; those
  keys are discovered from the handler source (``body.get("k")`` / ``body["k"]`` /
  ``"k" in body``).
* ``walk_routes(app)`` flattens the router tree independently (lazy ``_IncludedRouter``
  nodes included) so a route hidden from the schema (``include_in_schema=False``) is seen.

Candidate rule (README): a parameter or body field is a *path-or-identifier input* when
its name, split on ``_`` / camelCase, has a token in ``PATH_TOKENS``, ends in ``id``, or is
one of ``IDENT_NAMES``. Nested fields are listed in ``NESTED`` (the schema only says "array").
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from typing import Any

from fastapi.routing import APIRoute

PATH_TOKENS = {"path", "paths", "dir", "dirs", "directory", "folder", "root", "file", "files",
               "filename", "workspace", "cwd", "uri", "url"}
IDENT_NAMES = {"name", "tool", "template", "key", "stem"}

# Fields nested inside arrays/objects that the schema does not describe. (method, path, field,
# where): field is addressed as ``steps[].step_id``. Each entry is a promise that the field
# exists on that route; ``test_nested_entries_exist`` keeps the table honest.
NESTED = [
    ("POST", "/dag/submit", "steps[].step_id"),
    ("POST", "/dag/preflight", "steps[].step_id"),
    ("POST", "/drafts", "input_specs[].path"),
]


def tokens(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [t for t in spaced.lower().split("_") if t]


def is_candidate(name: str) -> bool:
    last = name.split(".")[-1].replace("[]", "")
    toks = tokens(last)
    return bool(set(toks) & PATH_TOKENS) or (bool(toks) and toks[-1] == "id") or last.lower() in IDENT_NAMES


@dataclass
class Op:
    method: str
    path: str
    path_params: dict[str, str] = field(default_factory=dict)     # name -> json type
    query_params: dict[str, str] = field(default_factory=dict)
    json_fields: dict[str, str] = field(default_factory=dict)
    form_fields: dict[str, str] = field(default_factory=dict)
    required: dict[str, set[str]] = field(default_factory=lambda: {"query": set(), "json": set(), "form": set()})
    raw_keys: list[str] = field(default_factory=list)
    raw_body: bool = False
    endpoint: Any = None

    @property
    def key(self) -> tuple[str, str]:
        return self.method, self.path


def _resolve(schema: dict, components: dict) -> dict:
    while "$ref" in schema:
        schema = components[schema["$ref"].split("/")[-1]]
    return schema


def _type_of(schema: dict, components: dict) -> str:
    schema = _resolve(schema, components)
    if "type" in schema:
        return schema["type"]
    for alt in schema.get("anyOf", []) + schema.get("oneOf", []):
        t = _type_of(alt, components)
        if t != "null":
            return t
    return "string"


def walk_routes(app) -> list[APIRoute]:
    out: list[APIRoute] = []

    def go(routes) -> None:
        for r in routes:
            if isinstance(r, APIRoute):
                out.append(r)
            elif hasattr(r, "original_router"):
                go(r.original_router.routes)
            elif hasattr(r, "routes"):
                go(r.routes)
    go(app.routes)
    return out


_RAW_KEY = re.compile(r"""(?:body|payload|data|req)(?:\.get\(|\[)\s*["'](\w+)["']""")
_RAW_IN = re.compile(r"""["'](\w+)["']\s+(?:not\s+)?in\s+(?:body|payload)""")


def raw_body_keys(endpoint) -> list[str]:
    try:
        src = inspect.getsource(endpoint)
    except (OSError, TypeError):
        return []
    return sorted(set(_RAW_KEY.findall(src)) | set(_RAW_IN.findall(src)))


def reads_raw_body(route: APIRoute) -> bool:
    if route.dependant.body_params or not (route.methods - {"GET", "HEAD", "OPTIONS"}):
        return False
    try:
        sig = inspect.signature(route.endpoint)
    except (TypeError, ValueError):
        return False
    return any("Request" in str(p.annotation) for p in sig.parameters.values())


def operations(app) -> list[Op]:
    schema = app.openapi()
    comps = schema.get("components", {}).get("schemas", {})
    by_key = {(m.upper(), r.path_format if hasattr(r, "path_format") else r.path): r
              for r in walk_routes(app) for m in r.methods if m not in ("HEAD", "OPTIONS")}
    ops: list[Op] = []
    for path, methods in schema["paths"].items():
        for method, spec in methods.items():
            op = Op(method.upper(), path, endpoint=getattr(by_key.get((method.upper(), path)), "endpoint", None))
            for prm in spec.get("parameters", []):
                t = _type_of(prm.get("schema", {}), comps)
                if prm["in"] == "path":
                    op.path_params[prm["name"]] = t
                elif prm["in"] == "query":
                    op.query_params[prm["name"]] = t
                    if prm.get("required"):
                        op.required["query"].add(prm["name"])
            body = spec.get("requestBody")
            if body:
                for ctype, c in body.get("content", {}).items():
                    sc = _resolve(c.get("schema", {}), comps)
                    where = op.form_fields if "form" in ctype else op.json_fields
                    kind = "form" if "form" in ctype else "json"
                    for k, v in sc.get("properties", {}).items():
                        where[k] = _type_of(v, comps)
                    op.required[kind] |= set(sc.get("required", []))
            route = by_key.get((method.upper(), path))
            if route is not None and reads_raw_body(route):
                op.raw_body = True
                op.raw_keys = raw_body_keys(route.endpoint)
            ops.append(op)
    return ops


@dataclass(frozen=True)
class Candidate:
    method: str
    path: str
    where: str        # path | query | json | form | raw | nested
    name: str
    jtype: str = "string"

    @property
    def id(self) -> str:
        return f"{self.method} {self.path} {self.where}:{self.name}"


def candidates(ops: list[Op]) -> list[Candidate]:
    out: list[Candidate] = []
    for op in ops:
        for where, fields in (("path", op.path_params), ("query", op.query_params),
                              ("json", op.json_fields), ("form", op.form_fields)):
            out += [Candidate(op.method, op.path, where, n, t) for n, t in fields.items() if is_candidate(n)]
        for k in op.raw_keys:
            if is_candidate(k) and k not in op.json_fields:
                out.append(Candidate(op.method, op.path, "raw", k, "array" if k.endswith("s") and "path" in k else "string"))
    for m, p, f in NESTED:
        if any(o.key == (m, p) for o in ops):
            out.append(Candidate(m, p, "nested", f))
    return out
