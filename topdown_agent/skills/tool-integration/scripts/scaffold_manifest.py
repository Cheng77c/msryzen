#!/usr/bin/env python3
"""Draft a tool pack (<suite>/<version>/{suite.yml, tools/<tool>/meta.yml}) from OpenMS `-write_ini` output.

Every TOPP tool can dump its full parameter tree as XML — name, type, default,
description, required flag, `advanced` flag, and value restrictions. That is a
first-class introspection interface, and this script is the test of what such
an interface can actually carry: how much of a declaration comes out without a
human, and what is left over.

The leftovers are the point. Two things the INI cannot give, and how each is
handled:

* **Which params are `core`.** The loader demands a core set (at least one,
  at most 25) and the INI has no notion of it. But it does carry `advanced`,
  which is the tool author's own judgement about what a normal user touches.
  PRIMARY_POLICY below turns that into a rule. It is a stated policy, not a
  hand-picked list — so it applies to the next TOPP tool unchanged.

* **Which inputs are the tool's input slots.** `type="input-file"` marks them,
  and `supported_formats` gives the extensions. That part is mechanical. What
  is NOT mechanical is the output pattern: the INI says the output is a
  user-named file, not a pattern, so this script emits a placeholder and says so.

Anything this script cannot derive is written into the declaration as an
explicit `TODO(human)` marker rather than guessed, so the count of remaining
human work is visible instead of buried.

Descriptive prose is never copied from the INI. `summary` and each parameter's
`description` are `TODO(subagent)` placeholders: the register_toolpack and
find_tools receipts echo those fields into the parent thread, which must not
see the probe's raw text (SKILL.md, raw-text isolation rule). The subagent writes them in its
own words; lint_pack.py rejects a leftover placeholder (DRAFT_PLACEHOLDER_LEFT)
and any 40-character overlap with the probe text (PROBE_TEXT_COPIED). The draft is declarative only
(`run.kind: argv`, OpenMS argv convention): a workspace tool never has hooks.py.

Usage (from the workspace root):
    FileInfo -write_ini t.ini
    python <skill>/scripts/scaffold_manifest.py --openms-ini t.ini --binary /usr/bin/FileInfo
    python <skill>/scripts/scaffold_manifest.py --schema
Writes .msryzen/toolpacks/<suite>/<version>/{suite.yml, tools/<tool>/meta.yml}
(existing drafts are kept unless --force).
Prints one JSON envelope.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _scriptkit.envelope import emit_error, emit_ok

#: Where drafts live, relative to the workspace root (the platform's workspace layout).
DRAFTS_DIR = Path(".msryzen") / "toolpacks"
#: The tool-pack JSON Schema, exported from the platform's packs/schema.py.
SCHEMA_FILE = Path(__file__).resolve().parents[1] / "schema.json"
_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


# OpenMS puts these on every TOPP tool. They are runner/plumbing concerns, not
# scientific knobs; carrying them into every manifest would bury the real
# parameters. Dropping them is a policy about the FAMILY, applied uniformly.
TOPP_BOILERPLATE = {"version", "log", "debug", "no_progress", "force", "test"}

# `advanced="false"` is the tool author's own statement that a normal user
# touches this. Top-level only: nested sections are sub-features whose params
# are meaningful but not cheat-sheet material.
PRIMARY_POLICY = "required, or top-level and not advanced"

#: Marker for prose the subagent must write itself; lint_pack.py treats a leftover one as an error.
PLACEHOLDER = "TODO(subagent):"

_TYPE_MAP = {"string": "str", "int": "int", "double": "float", "float": "float", "bool": "bool"}


def _q(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _parse_restrictions(raw: str, ptype: str) -> dict:
    """`a,b,c` is an enum; `1:` / `0:10` is a numeric range."""
    out: dict = {}
    if not raw:
        return out
    if ptype in ("int", "float") and ":" in raw:
        lo, _, hi = raw.partition(":")
        if lo.strip():
            out["min_value"] = float(lo) if ptype == "float" else int(lo)
        if hi.strip():
            out["max_value"] = float(hi) if ptype == "float" else int(hi)
        return out
    values = [v.strip() for v in raw.split(",") if v.strip()]
    if values:
        out["enum_values"] = values
    return out


def _walk(node: ET.Element, prefix: str, depth: int, params: list, slots: list) -> None:
    for item in node:
        if item.tag not in ("ITEM", "ITEMLIST"):
            if item.tag == "NODE":
                _walk(item, f"{prefix}{item.get('name')}:", depth + 1, params, slots)
            continue
        name = item.get("name", "")
        if not prefix and name in TOPP_BOILERPLATE:
            continue
        ptype = item.get("type", "string")
        if ptype in ("input-file", "output-file"):
            slots.append({
                "name": prefix + name, "kind": ptype,
                "formats": item.get("supported_formats", ""),
                "required": item.get("required") == "true",
                "list": item.tag == "ITEMLIST",
            })
            continue
        mapped = _TYPE_MAP.get(ptype)
        if mapped is None:
            continue
        entry = {
            "name": (prefix + name).replace(":", "__"),
            "flag": "-" + prefix + name,
            "type": mapped,
            "default": item.get("value", ""),
            "description": item.get("description", "").strip(),
            "required": item.get("required") == "true",
            "advanced": item.get("advanced") == "true",
            "depth": depth,
        }
        entry.update(_parse_restrictions(item.get("restrictions", ""), mapped))
        if "enum_values" in entry:
            entry["type"] = "enum"
        params.append(entry)


def _is_primary(p: dict) -> bool:
    return bool(p["required"]) or (p["depth"] == 0 and not p["advanced"])


def _render_default(p: dict) -> str | None:
    v = p["default"]
    if p["type"] == "bool":
        return str(v).lower() if v != "" else "false"
    if p["type"] in ("int", "float"):
        if v == "":
            return None
        try:
            return str(int(v)) if p["type"] == "int" else str(float(v))
        except ValueError:
            return None
    return _q(v)


def _kebab(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower()


def _exts(slot: dict) -> list[str]:
    return sorted({e.strip().lstrip("*") for e in slot["formats"].split(",") if e.strip()})


_DEFAULT_SLOT = {"name": "in", "formats": "", "list": False, "required": True}


def _param_lines(p: dict) -> list[str]:
    out = [f"  - name: {p['name']}", f"    type: {p['type']}"]
    d = _render_default(p)
    if d is not None:
        out.append(f"    default: {d}")
    if "enum_values" in p:
        out.append(f"    enum_values: [{', '.join(_q(v) for v in p['enum_values'])}]")
    out += [f"    {key}: {p[k]}" for k, key in (("min_value", "min"), ("max_value", "max")) if k in p]
    if p["required"]:
        out.append("    required: true")
    if _is_primary(p):
        out.append("    core: true")
    desc = f"{PLACEHOLDER} describe {p['name']} ({p['type']}) in your own words"
    out.append(f"    description: {_q(desc + '  [flag: ' + p['flag'] + ']')}")
    return out


def _suite_lines(kebab: str, version: str) -> list[str]:
    return [
        "pack_schema: 1",
        f"id: {kebab}",
        f"version: {_q(version)}",
        "pack_rev: 1",
        "license:",
        '  spdx: "proprietary"   # TODO(human): set SPDX identifier if open-source',
        "  redistributable: false",
        "platforms:",
        "  linux-64:",
        "    source: link",
        "  win-64:",
        "    source: link",
    ]


def _header_lines(name: str, kebab: str, binary: str) -> list[str]:
    return [
        f"# {name}",
        "#",
        f"# AUTO-DRAFTED from `{name} -write_ini` by scaffold_manifest.py.",
        "# Structure (names, types, defaults, ranges, flags) is derived;",
        f"# `core` follows the stated policy: {PRIMARY_POLICY}.",
        f"# `summary` and every parameter `description` are {PLACEHOLDER.rstrip(':')} placeholders:",
        "# write them in your own words. The INI's and --help's own wording must not be kept",
        "# (lint_pack.py rejects it).",
        "#",
        "# Fields the INI cannot supply carry an explicit TODO(human) marker — the",
        "# count of those markers IS the measured human cost of this integration.",
        f"id: {kebab}",
        f"label: {_q(name)}",
        f"summary: {_q(PLACEHOLDER + ' say in your own words what ' + name + ' does')}",
        "family: []   # TODO(human): catalogue tags, e.g. [bottom-up, database]",
        "binary:",
        f"  program: {_q(binary)}",
    ]


def _slot_lines(slot: dict) -> list[str]:
    out = [f"      - role: {slot['name'].replace(':', '__')}", f"        flag: {_q('-' + slot['name'])}"]
    if _exts(slot):
        out.append(f"        extensions: [{', '.join(_q(e) for e in _exts(slot))}]")
    if slot.get("list"):
        out.append("        multiple: true")
    out.append(f"        required: {'true' if slot.get('required', True) else 'false'}")
    return out


def _extract_version(top: ET.Element) -> str:
    version = (top.findtext(".//ITEM[@name='version']") or "").strip()
    if not version:
        el = top.find("ITEM[@name='version']")
        version = (el.get("value") or "").strip() if el is not None else ""
    return version or "1.0"


def draft(ini: Path, binary: str, tool_name: str | None = None) -> tuple[str, str, str, str]:
    """(tool name, version, suite.yml text, meta.yml text) for a TOPP tool's `-write_ini` output."""
    root = ET.parse(ini).getroot()
    top = root.find("NODE")
    if top is None:
        raise ValueError(f"{ini}: no top-level NODE")
    name = tool_name or top.get("name", ini.stem)
    kebab, version = _kebab(name), _extract_version(top)

    params: list[dict] = []
    slots: list[dict] = []
    inst = top.find("NODE")
    _walk(inst if inst is not None else top, "", 0, params, slots)

    primaries = [p for p in params if _is_primary(p)]
    ins = [s for s in slots if s["kind"] == "input-file"]
    outs = [s for s in slots if s["kind"] == "output-file"]
    exts = sorted({e for s in ins for e in _exts(s)})
    out_ext = next((e for s in outs for e in _exts(s)), exts[0] if exts else ".out")

    suite_text = "\n".join(_suite_lines(kebab, version)) + "\n"
    L = _header_lines(name, kebab, binary)
    L.append(
        f"supported_input_extensions: [{', '.join(_q(e) for e in exts)}]"
        if exts else "supported_input_extensions: []   # TODO(human): the INI declared no input-file formats"
    )
    L += ["# TODO(human): `type: file` accepts anything; name the artifact type of each slot.", "inputs:"]
    for s in ins or [_DEFAULT_SLOT]:
        L.append(f"  - {{role: {s['name'].replace(':', '__')}, type: file, "
                 f"extensions: [{', '.join(_q(e) for e in _exts(s))}]"
                 + (", multiple: true" if s.get("list") else "") + "}")
    L += [
        "# TODO(human): the INI names the output as a user-chosen path, not a pattern.",
        "# The glob has to come from a real run.",
        "outputs:",
        '  - {pattern: "*", type: file}',
        "",
        f"# {len(params)} parameters, {len(primaries)} core by policy.",
        "# OpenMS argv convention is `-name value`; nested sections flatten to",
        "# `-Section:name` (the param is named `Section__name`), shown per param as `[flag: ...]`.",
        "params:",
        *[ln for p in params for ln in _param_lines(p)],
        "",
        "# OpenMS booleans are bare switches (`-only_decoy`, never `-only_decoy false`):",
        "# param_style openms writes them that way.",
        "run:",
        "  kind: argv",
        "  argv:",
        "    param_style: openms",
        "    inputs:",
        *[ln for slot in ins or [_DEFAULT_SLOT] for ln in _slot_lines(slot)],
        "    output:",
        f"      flag: {_q('-' + (outs[0]['name'] if outs else 'out'))}",
        f"      name: {_q('{stem}_' + kebab.replace('-', '_') + '_out' + out_ext)}",
    ]
    return kebab, version, suite_text, "\n".join(L) + "\n"


def _schema() -> int:
    try:
        schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return emit_error("SCHEMA_UNREADABLE", f"cannot read {SCHEMA_FILE}: {exc}",
                          "report this to the platform maintainers; the skill is incomplete")
    return emit_ok({"schema": schema}, next="write suite.yml and tools/<name>/meta.yml, or run with --openms-ini")


def _write_draft(ini: Path, binary: str, name_override: str | None, force: bool) -> int:
    try:
        name, version, suite_text, meta_text = draft(ini, binary, name_override)
    except (OSError, ET.ParseError, ValueError) as exc:
        return emit_error("INI_PARSE_FAILED", f"cannot read {ini} as a TOPP -write_ini file: {exc}",
                          "rerun `<tool> -write_ini <file>` and pass that file", field="openms_ini")
    if not _NAME_RE.match(name):
        return emit_error("INVALID_NAME", f"tool name {name!r} must match {_NAME_RE.pattern}",
                          "pass --name with a name that becomes kebab-case", field="name",
                          example="--name FileInfo")
    legacy_dir = DRAFTS_DIR / name
    if (legacy_dir / "tool.yaml").exists():
        return emit_error(
            "LEGACY_PACK_FORMAT",
            f"legacy tool.yaml exists under {legacy_dir}; delete the old pack before scaffolding a new pack",
            f"remove {legacy_dir} and rerun scaffold_manifest.py",
            field="name",
        )
    suite_dir = DRAFTS_DIR / name / version
    suite_file = suite_dir / "suite.yml"
    meta_file = suite_dir / "tools" / name / "meta.yml"
    if (suite_file.exists() or meta_file.exists()) and not force:
        return emit_error("PACK_EXISTS", f"{suite_dir} already exists; it may hold edits made since it was drafted",
                          "edit the existing draft, or rerun with --force to replace it", field="name")
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    suite_file.write_text(suite_text, encoding="utf-8")
    meta_file.write_text(meta_text, encoding="utf-8")
    combined_lines = [*suite_text.splitlines(), *meta_text.splitlines()]
    todo = [{"field": ln.split(":", 1)[0].strip("# -") or "?", "reason": ln.split("TODO(human):", 1)[1].strip()}
            for ln in combined_lines if "TODO(human):" in ln]
    n_prose = sum(PLACEHOLDER in ln for ln in meta_text.splitlines() if not ln.lstrip().startswith("#"))
    todo.append({"field": "summary, params[].description",
                 "reason": f"{n_prose} {PLACEHOLDER} placeholders: write them in your own words"})
    lint_script = Path(__file__).resolve().with_name("lint_pack.py")
    return emit_ok(
        {"pack_dir": str(suite_dir), "files_written": [str(suite_file), str(meta_file)], "todo": todo},
        next=(
            f"rewrite the {PLACEHOLDER} placeholders and TODO(human) fields in {meta_file} and {suite_file}, "
            f"run `python3 {lint_script} {suite_dir}` until zero lint errors remain, "
            f"then call register_toolpack(action='check', path='{suite_dir}')"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--openms-ini", type=Path, help="the tool's `-write_ini` output")
    mode.add_argument(
        "--schema", action="store_true",
        help="print the <suite>/<version>/{suite.yml, tools/<tool>/meta.yml} JSON Schema, write nothing",
    )
    ap.add_argument("--binary", help="the program, as the tool sandbox will run it")
    ap.add_argument("--name", help="tool name in the INI's spelling (default: the INI's own)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing draft")
    a = ap.parse_args(argv)
    if a.schema:
        return _schema()
    if not a.binary:
        ap.error("--openms-ini needs --binary")
    return _write_draft(a.openms_ini, a.binary, a.name, a.force)


if __name__ == "__main__":
    raise SystemExit(main())
