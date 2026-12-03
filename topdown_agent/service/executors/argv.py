"""argv executor: input slots + param flags + constants -> one argv.

Moved here from `declarative.build_callbacks`. A declaration WITH `config:` is
built by the same code — the config path, `after_config` slots and `argv_params`
are interleaved with the argv assembly — and reaches it through
`executors.config_file`, which is the entry that insists the section is there.
"""
from __future__ import annotations

from collections.abc import Iterable
import json
import math
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within

from ..declarative import (
    _SAFE_NAME,
    _validate_from,
    CHECKS,
    PARAM_STYLES,
    DeclarationError,
    MultiDeclarationError,
    check_output_name,
    contained_path,
    render_config,
)
from ..hookkit import build_progress_snapshot, require_file
from ..models import FieldError, InputError, ToolProgress


#: Every key an entry of `command.inputs` may carry. The executor reads exactly
#: these (`required` twice, with a default); `stem_from` is NOT here because it
#: lives on `command.output`, not on a slot. Keep in step with the reads below
#: and with the shape table in skills/tool-integration/SKILL.md.
SLOT_KEYS = frozenset({
    "role", "extensions", "flag", "required",
    "multiple", "attached", "after_config", "config_only",
})

#: Every key the section itself may carry. The slot guard above covered one
#: level and left three uncovered, while the other declarative carrier checks
#: every level it parses (`steps.py:191` on the adapter, `:199` on each input
#: group). An unknown key here was dropped in silence, and a declaration that
#: says something the platform never reads is exactly the shape that passes
#: every static check and is wrong at run time.
#:
#: The union is of what this module reads AND what declarative.py reads off the
#: same mapping: `param_flags` (sticky_param_flags), `config` (template_problems
#: and the config_file dispatch), `inputs` (input_roles), `contract`
#: (contract_facts). `kind` is here for the reason `steps.py:50` carries it —
#: this validator also serves an `adapter: {kind: argv|config_file, ...}`
#: declaration, whose mapping is this shape plus the key that chose the executor.
COMMAND_KEYS = frozenset({
    "kind", "param_style", "inputs", "output", "config",
    "contract", "param_flags", "argv_params",
})

#: Every key `command.output` may carry. `name` is required; the other four are
#: read further down (`flag`/`attached` at the argv tail, `stem_from` by
#: `_stem_source`, `tool_appends_suffix` by both the check below and the build).
OUTPUT_KEYS = frozenset({
    "name", "flag", "attached", "stem_from", "tool_appends_suffix",
})

#: Every key `command.config` may carry. `filename`/`format`/`fields` are
#: checked below and rendered by `declarative.render_config`, which also reads
#: `template`; `flag`/`attached` place the rendered path on the argv.
CONFIG_KEYS = frozenset({
    "filename", "flag", "attached", "format", "template", "fields", "resources",
})

#: Every key `command.contract` may carry. `facts` is the live half — it
#: reaches `spec.facts` through `declarative.contract_facts` and is computed by
#: `service/facts.py:390`; `checks` is read only to validate the id below (see
#: the note on CHECK_KEYS). One letter decides which half a declaration lands
#: in, and `check:` used to land in neither.
#:
#: The level below `facts` needs nothing here: `declarative.py:613-617` already
#: checks each fact's keys against `FACT_KEYS`.
CONTRACT_KEYS = frozenset({"checks", "facts"})

#: Every key an entry of `command.contract.checks` may carry. `id` is validated
#: against the CHECKS registry; `args` is carried for the check functions'
#: second parameter — dormant since content checks were retired, nothing in
#: the product ever calls. `args` stays allowed because `toolpacks/sage`
#: declares it on all five of its checks and must keep loading; that the whole
#: section is dormant is a separate finding, not a reason to reject it here.
CHECK_KEYS = frozenset({"id", "args"})

#: Every key an entry of `command.config.fields` may carry. `key` is the dotted
#: path written into the rendered config (`declarative.py:464`, and
#: `:561` compares it against the template); `from` says where the value comes
#: from and is resolved by `_resolve_from`; `allow_shared_param` opts a pair
#: of asymmetric template keys out of the interval-collapse guard when sharing
#: one parameter is genuinely intended.
FIELD_KEYS = frozenset({"key", "from", "allow_shared_param"})


def _unknown_key_error(manifest: Path, where: str, section: dict,
                       allowed: frozenset) -> str | None:
    """Format an unknown-key error (with constant remediation on config fields)."""
    unknown = sorted(set(section) - allowed)
    if not unknown:
        return None
    msg = f"{manifest}: unknown {where} key(s) {unknown}. Available: {sorted(allowed)}"
    if where.startswith("command.config.fields[") and (set(unknown) & {"const", "value", "default"}):
        msg += (
            '. Use {"key": ..., "from": "const:<literal>"} for a fixed constant '
            '(not "const", "value", or "default").'
        )
    return msg


def _reject_unknown(manifest: Path, where: str, section: dict,
                    allowed: frozenset) -> None:
    """The slot guard below, applied to a whole section.

    Naming the available keys is the part that matters: a pack author has no
    other way to discover them, and the alternative to one edit is a run that
    behaves as if the key were never written.
    """
    err = _unknown_key_error(manifest, where, section, allowed)
    if err is not None:
        raise DeclarationError(err)


def _record_decl_err(errors: list[str], exc: Exception) -> None:
    if isinstance(exc, MultiDeclarationError):
        errors.extend(exc.errors)
    else:
        errors.append(str(exc))


def _raise_collected(errors: list[str]) -> None:
    if len(errors) == 1:
        raise DeclarationError(errors[0])
    if len(errors) > 1:
        raise MultiDeclarationError(errors)


def _validate_declaration(manifest: Path, cmd: dict, *,
                          from_adapter: bool = False,
                          validate: bool = False,
                          staged_roles: Iterable[str] = ()) -> None:
    if not isinstance(cmd, dict):
        raise DeclarationError(f"{manifest}: `command` must be a mapping")
    # Only an `adapter:` section gets to name its executor. toolpacks.py:397
    # hands this validator the adapter mapping whole, the key that chose the
    # executor included — which is why `kind` is in COMMAND_KEYS and stays
    # there. A `command:` section has no such key: its carrier is decided by
    # whether it declares `config:` (declarative.py:630). So a `kind:` written
    # there was accepted and then ignored, and `kind: config_file` with no
    # `config:` section ran as argv without a word.
    #
    # One guard, not two: rejecting `kind` here AND removing it from the key
    # set for this carrier would be two mechanisms with one observable result,
    # and deleting either would redden nothing. The message is the reason this
    # one is the keeper — `unknown command key(s) ['kind']` does not say where
    # `kind` does belong.
    if not from_adapter and "kind" in cmd:
        raise DeclarationError(
            f"{manifest}: `command.kind` is not read. A `command:` section "
            f"picks its executor by whether it declares `config:` — with one "
            f"it renders a config file, without one it builds an argv. To name "
            f"an executor explicitly, write `adapter: {{kind: {cmd['kind']!r}, "
            f"...}}` instead of `command:`.")
    _reject_unknown(manifest, "command", cmd, COMMAND_KEYS)
    errors: list[str] = []

    def _emit_or_collect(err_or_fn) -> None:
        if not validate:
            if callable(err_or_fn):
                err_or_fn()
            elif err_or_fn is not None:
                raise DeclarationError(err_or_fn)
            return
        if callable(err_or_fn):
            try:
                err_or_fn()
            except DeclarationError as exc:
                _record_decl_err(errors, exc)
        elif err_or_fn is not None:
            errors.append(err_or_fn)

    # `set(argv_params)` further down takes the keys of a mapping as happily as
    # the items of a list, so a `config:` written in here degraded into a
    # whitelist naming one parameter called "config": no error, no effect, and
    # the config never rendered. The type is the only thing separating those
    # two readings, so the type is what has to be checked.
    argv_params = cmd.get("argv_params")
    if argv_params is not None and (not isinstance(argv_params, list)
                                    or not all(isinstance(p, str) for p in argv_params)):
        _emit_or_collect(
            f"{manifest}: `command.argv_params` must be a list of parameter "
            f"names, got {type(argv_params).__name__}. A `config:` section "
            f"belongs at the top level of `command:`, not inside this key.")
    # Same issue when written as a list: `dict(...)` below raises
    # `dictionary update sequence element #0 has length 3`, giving draft
    # authors no hint (they often write `[{flag, param, type}, ...]`).
    # Reformat the list into the expected shape so the error is actionable.
    param_flags = cmd.get("param_flags")
    if param_flags is not None and not (
            isinstance(param_flags, dict)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in param_flags.items())):
        example = ", ".join(
            f"{it['param']}: {it['flag']}" for it in (param_flags if isinstance(param_flags, list) else [])
            if isinstance(it, dict) and "param" in it and "flag" in it) or "threads: -t"
        _emit_or_collect(
            f"{manifest}: `command.param_flags` must be a mapping from parameter "
            f"name to command-line flag, got {type(param_flags).__name__}. "
            f"Write it as {{{example}}}; a parameter's type belongs in `params:`.")
    style = cmd.get("param_style", "gnu")
    if style not in PARAM_STYLES:
        _emit_or_collect(
            f"{manifest}: param_style {style!r} is not one of {sorted(PARAM_STYLES)}")
    slots = cmd.get("inputs")
    if not isinstance(slots, list) or not slots:
        _emit_or_collect(f"{manifest}: `command.inputs` must be a non-empty list")
        slots_list: list[dict] = []
    else:
        slots_list = [s for s in slots if isinstance(s, dict) and isinstance(s.get("role"), str)]
        for s in slots:
            if not isinstance(s, dict) or not isinstance(s.get("role"), str):
                _emit_or_collect(f"{manifest}: every command.inputs entry needs a `role`")
                continue
            unknown = sorted(set(s) - SLOT_KEYS)
            if unknown:
                # A misspelt or invented key used to be dropped in silence, and the
                # slot then behaved as if the key were absent. For example, a pack
                # wrote `positional: false` meaning "keep this out of argv", got no
                # error, and the input was laid out positionally anyway — the tool
                # read its own FASTA as a second spectra file and exited 1. The
                # capability it wanted (`config_only`) existed all along. Naming the
                # available keys is what turns that dead end into one edit.
                _emit_or_collect(
                    f"{manifest}: unknown command.inputs key(s) {unknown} on slot "
                    f"{s['role']!r}. Available: {sorted(SLOT_KEYS)}")
            for key in ("flag",):
                v = s.get(key)
                if v == "":
                    _emit_or_collect(
                        f"{manifest}: slot {s['role']!r} has an empty `flag`. A "
                        f"positional argument (one the tool takes without a flag) "
                        f"omits the `flag` field instead of leaving it empty, e.g. "
                        f"`- {{role: {s['role']}, extensions: [.ext]}}` rather than "
                        f"`- {{role: {s['role']}, flag: \"\", extensions: [.ext]}}`.")
                elif v is not None and (not isinstance(v, str) or not _SAFE_NAME.match(v.lstrip("-"))):
                    _emit_or_collect(f"{manifest}: unsafe {key} {v!r}")
    out = cmd.get("output")
    if not isinstance(out, dict) or not isinstance(out.get("name"), str):
        _emit_or_collect(f"{manifest}: `command.output.name` is required")
    else:
        _emit_or_collect(_unknown_key_error(manifest, "command.output", out, OUTPUT_KEYS))
        # Both names below are joined onto the run directory. `{stem}` is
        # filled from a real file's stem at run time, and checked again there.
        _emit_or_collect(lambda: check_output_name(
            out["name"].replace("{stem}", "stem"), f"{manifest}: command.output.name"))
        appends = out.get("tool_appends_suffix")
        if isinstance(appends, str) and not (appends and out["name"].endswith(appends)):
            # Spelling the suffix out only helps if it is really the tail of the
            # name; otherwise the base handed to the tool is silently truncated.
            _emit_or_collect(
                f"{manifest}: output.tool_appends_suffix {appends!r} is not the "
                f"end of output.name {out['name']!r}. output.name is the whole file "
                f"name the tool writes, suffix included (e.g. "
                f"'{{stem}}{appends}'); the suffix is stripped before the name is "
                f"handed to the tool")
    cfg = cmd.get("config")
    if cfg is not None:
        if not isinstance(cfg, dict) or not isinstance(cfg.get("filename"), str):
            _emit_or_collect(f"{manifest}: `command.config.filename` is required")
        else:
            _emit_or_collect(_unknown_key_error(manifest, "command.config", cfg, CONFIG_KEYS))
            _emit_or_collect(lambda: check_output_name(
                cfg["filename"], f"{manifest}: command.config.filename"))
            fmt = cfg.get("format", "json")
            if fmt not in ("json", "keyvalue", "xml", "text"):
                _emit_or_collect(f"{manifest}: config.format must be json, keyvalue, xml or text")
            elif fmt in ("xml", "text") and not validate:
                from ..declarative import _structured_templates
                _structured_templates(cfg, manifest.parent)
            elif fmt not in ("xml", "text") and cfg.get("resources"):
                _emit_or_collect(f"{manifest}: config.resources requires format xml or text")
            for i, f in enumerate(cfg.get("fields") or []):
                # Before the `from` check, not after: a field written `source:`
                # carries no `from` at all, so the prefix error below reports an
                # empty `from` and sends the author to fix a key they never wrote.
                # The key set names the real mistake.
                if isinstance(f, dict):
                    field_err = _unknown_key_error(manifest, f"command.config.fields[{i}]", f, FIELD_KEYS)
                    if field_err is not None:
                        _emit_or_collect(field_err)
                    # A key is written at the start of a line of the config; a line
                    # break in it writes lines the declaration does not show.
                    if any(c in str(f.get("key", "")) for c in "\r\n"):
                        _emit_or_collect(
                            f"{manifest}: config field key {f.get('key')!r} contains a line break")
                    shared_opt_in = f.get("allow_shared_param")
                    if shared_opt_in is not None and not isinstance(shared_opt_in, bool):
                        _emit_or_collect(
                            f"{manifest}: config field {f.get('key')!r} allow_shared_param "
                            f"must be true or false, got {shared_opt_in!r}")
                    if field_err is not None and "from" not in f:
                        continue
                else:
                    _emit_or_collect(f"{manifest}: command.config.fields[{i}] must be a mapping")
                    continue
                src = str(f.get("from", ""))
                try:
                    _validate_from(src)
                except DeclarationError as exc:
                    _emit_or_collect(f"{manifest}: config field {f.get('key')!r}: {exc}")
            if validate:
                from ..declarative import validate_config_declaration
                _emit_or_collect(lambda: validate_config_declaration(
                    cfg, manifest.parent, manifest=manifest))
                _emit_or_collect(lambda: _check_config_bindings(manifest, cfg))
    if validate:
        _emit_or_collect(lambda: _check_config_only_inputs(
            manifest, slots_list, cfg if isinstance(cfg, dict) else None,
            staged_roles=staged_roles))
    contract = cmd.get("contract")
    if contract is not None:
        if not isinstance(contract, dict):
            _emit_or_collect(f"{manifest}: `command.contract` must be a mapping")
        else:
            _emit_or_collect(_unknown_key_error(manifest, "command.contract", contract, CONTRACT_KEYS))
            for i, c in enumerate(contract.get("checks", []) or []):
                cid = c.get("id") if isinstance(c, dict) else None
                if cid not in CHECKS:
                    _emit_or_collect(
                        f"{manifest}: unknown contract check {cid!r}. Available: {sorted(CHECKS)}")
                elif isinstance(c, dict):
                    _emit_or_collect(_unknown_key_error(
                        manifest, f"command.contract.checks[{i}]", c, CHECK_KEYS))
    if validate:
        _raise_collected(errors)


def _parse_numeric_token(raw: str) -> tuple[float, str] | None:
    token = raw.split("#", 1)[0].strip()
    if not token or token.lower() in ("true", "false"):
        return None
    try:
        num = float(token)
    except ValueError:
        return None
    return (num, token) if math.isfinite(num) else None


def _flatten_json_values(
    node: Any,
    prefix: str,
    scalars: dict[str, tuple[float, str]],
    lists: dict[str, list[tuple[float, str]]],
) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_json_values(v, key, scalars, lists)
    elif isinstance(node, list) and prefix and len(node) >= 2:
        items: list[tuple[float, str]] = []
        for elem in node:
            if not isinstance(elem, (int, float)) or isinstance(elem, bool):
                items = []
                break
            num = float(elem)
            if not math.isfinite(num):
                items = []
                break
            items.append((num, str(elem)))
        if items:
            lists[prefix] = items
    elif isinstance(node, (int, float)) and not isinstance(node, bool) and prefix:
        num = float(node)
        if math.isfinite(num):
            scalars[prefix] = (num, str(node))


def _template_numeric_info(
    manifest: Path, cfg: dict,
) -> tuple[dict[str, tuple[float, str]], dict[str, list[tuple[float, str]]]]:
    rel = cfg.get("template")
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        return {}, {}
    pack_dir = manifest if manifest.is_dir() else manifest.parent
    try:
        src = (pack_dir / rel).resolve()
    except OSError:
        return {}, {}
    if not is_within(pack_dir, src) or not src.is_file():
        return {}, {}
    try:
        text = src.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {}, {}
    fmt = cfg.get("format", "json")
    scalars: dict[str, tuple[float, str]] = {}
    lists: dict[str, list[tuple[float, str]]] = {}
    if fmt == "json":
        try:
            doc = json.loads(text)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            _flatten_json_values(doc, "", scalars, lists)
            return scalars, lists
    for line in text.splitlines():
        stripped = line.lstrip()
        if "=" not in line or stripped.startswith("#"):
            continue
        k, rhs = line.split("=", 1)
        key = k.strip()
        parsed = _parse_numeric_token(rhs)
        if key and parsed is not None:
            scalars[key] = parsed
    return scalars, lists


def _check_config_bindings(manifest: Path, cfg: dict) -> None:
    fields = cfg.get("fields") or []
    by_param: dict[str, list[tuple[str, float, str]]] = {}
    defaults, list_defaults = _template_numeric_info(manifest, cfg)
    errors: list[str] = []
    for f in fields:
        if not isinstance(f, dict):
            continue
        key = str(f.get("key", ""))
        src = str(f.get("from", ""))
        if src.startswith("params:") and not f.get("allow_shared_param"):
            names = [n.strip() for n in src[7:].split(",") if n.strip()]
            positions: dict[str, list[int]] = {}
            for idx, n in enumerate(names):
                positions.setdefault(n, []).append(idx)
            tpl_list = list_defaults.get(key)
            for n, idxs in positions.items():
                if len(idxs) < 2:
                    continue
                if tpl_list is not None and len(tpl_list) >= len(names):
                    chosen = [tpl_list[i] for i in idxs]
                    if len({num for num, _ in chosen}) == 1:
                        continue
                    detail = ", ".join(f"[{i}]={raw}" for i, (_, raw) in zip(idxs, chosen))
                    errors.append(
                        f"{manifest}: config field {key!r} (`from: {src}`) repeats param "
                        f"{n!r} across distinct numeric template elements ({detail}); "
                        f"bind separate parameters for distinct slots (or set "
                        f"`allow_shared_param: true` if identical values are intentional)"
                    )
                    continue
                errors.append(
                    f"{manifest}: config field {key!r} (`from: {src}`) repeats param "
                    f"{n!r}; bind separate parameters for distinct slots (or set "
                    f"`allow_shared_param: true` if identical values are intentional)"
                )
        elif src.startswith("param:") and not f.get("allow_shared_param"):
            pname = src[6:]
            if key in defaults:
                num, raw = defaults[key]
                by_param.setdefault(pname, []).append((key, num, raw))
    for pname, entries in by_param.items():
        if len({num for _, num, _ in entries}) >= 2:
            bindings = ", ".join(f"{k!r} (template default {raw})" for k, _, raw in entries)
            errors.append(
                f"{manifest}: param {pname!r} is bound to config fields with distinct numeric "
                f"template defaults ({bindings}), which collapses their range to a single value. "
                f"Split into separate params per bound (or set `allow_shared_param: true` if "
                f"identical values are intentional).")
    _raise_collected(errors)


def _check_config_only_inputs(
    manifest: Path, slots: list[dict], cfg: dict | None,
    *, staged_roles: Iterable[str] = (),
) -> None:
    staged = set(staged_roles)
    config_only = [s["role"] for s in slots if s.get("config_only") and s["role"] not in staged]
    if not config_only:
        return
    refs: set[str] = set()
    for f in (cfg or {}).get("fields") or []:
        if isinstance(f, dict):
            src = str(f.get("from", ""))
            if src.startswith("input:"):
                refs.add(src[6:])
            elif src.startswith("inputs:"):
                refs.add(src[7:])
    errors: list[str] = []
    for role in config_only:
        if role not in refs:
            where = "command.config.fields" if cfg is not None else "command.config"
            errors.append(
                f"{manifest}: input slot {role!r} sets `config_only: true` in command.inputs "
                f"but is never referenced via `input:{role}` or `inputs:{role}` in {where}; "
                f"bind it in command.config.fields or remove `config_only: true`")
    _raise_collected(errors)


def referenced_declarations(cmd: dict, *, declared_params: Iterable[str] = ()) -> tuple[set[str], set[str]]:
    """Return ``(used_params, used_inputs)`` referenced by a `command:` / `argv` dict."""
    if not isinstance(cmd, dict):
        return set(), set()
    used_inputs: set[str] = set()
    for s in cmd.get("inputs") or []:
        if isinstance(s, dict) and isinstance(s.get("role"), str) and not s.get("config_only"):
            used_inputs.add(s["role"])
    cfg = cmd.get("config")
    used_params: set[str] = set()
    if cfg is None:
        used_params.update(declared_params)
    else:
        argv_params = cmd.get("argv_params")
        if isinstance(argv_params, list):
            used_params.update(str(p) for p in argv_params)
        for f in cfg.get("fields") or []:
            if not isinstance(f, dict):
                continue
            src = str(f.get("from", ""))
            if src.startswith("input:"):
                used_inputs.add(src[6:])
            elif src.startswith("inputs:"):
                used_inputs.add(src[7:])
            elif src.startswith("param:"):
                used_params.add(src[6:])
            elif src.startswith("params:"):
                used_params.update(n.strip() for n in src[7:].split(",") if n.strip())
    return used_params, used_inputs


def _emit(flag: str | None, value: str, attached: bool) -> list[str]:
    """One flag+value, as separate argv items or as one.

    Comet takes `-Pparams.txt` and `-Ddb.fasta` with nothing between the flag
    and the path; passing them as two items makes it treat the path as an input
    file and search a parameter file for spectra. There is no way to write that
    with a separator, so the declaration says which shape the tool wants
    instead of the adapter guessing from the flag's length.
    """
    if not flag:
        return [value]
    return [f"{flag}{value}"] if attached else [flag, value]


def _match(slot: dict, p: Path) -> bool:
    exts = [e.lower() for e in (slot.get("extensions") or [])]
    return (not exts) or p.suffix.lower() in exts or p.name.lower().endswith(tuple(exts))


def _output_name(cmd: dict, inputs: tuple[Path, ...]) -> str:
    """`{stem}` is the only substitution, and it is filled from a real path."""
    first = next((p for p in inputs), None)
    stem = first.stem if first else "output"
    return cmd["output"]["name"].replace("{stem}", stem)


def _stem_source(cmd: dict, slots: list[dict], bound: dict, inputs: tuple[Path, ...]) -> tuple[Path, ...]:
    """Which input `{stem}` is taken from.

    The default is the first declared slot, which is right for a converter and
    wrong for a search engine: Comet names its output after the SPECTRA file,
    but a search engine declares the database first because that is the order
    its config wants. Taking the first slot then looks for
    `database_file.txt` while the run wrote `spectra_file.txt` — a missing
    output for a run that succeeded.
    """
    role = cmd["output"].get("stem_from") or (slots[0]["role"] if slots else None)
    got = tuple(bound.get(role, ())) if role else ()
    return got or inputs


def callbacks(manifest: Path, tool: str, cmd: dict, *,
              from_adapter: bool = False, validate: bool = False,
              staged_roles: Iterable[str] = ()) -> dict[str, Any]:
    """Return the callbacks for a declarative toolpack.

    ``from_adapter`` says which carrier this declaration came from, because the
    two are allowed to say different things and this function serves both. It
    defaults to False so that the `command:` carrier — which reaches here
    through `declarative.build_callbacks` and cannot pass anything — gets the
    stricter reading without every caller having to opt in.
    """
    _validate_declaration(manifest, cmd, from_adapter=from_adapter,
                          validate=validate, staged_roles=staged_roles)
    style = PARAM_STYLES[cmd.get("param_style", "gnu")]
    slots: list[dict] = cmd["inputs"]
    flag_map: dict[str, str] = dict(cmd.get("param_flags") or {})
    skip = {"binary_path", "launcher_path", "run_id"}

    def _bind(inputs: tuple[Path, ...]) -> dict[str, list[Path]]:
        bound: dict[str, list[Path]] = {}
        for slot in slots:
            bound[slot["role"]] = [p for p in inputs if _match(slot, p)]
        return bound

    def build_command(params: dict[str, Any], inputs: tuple[Path, ...],
                      output_dir: Path) -> list[str]:
        binary = str(params.get("binary_path") or "")
        argv: list[str] = [binary] if binary else []
        if launcher := params.get("launcher_path"):
            argv = [str(launcher), *argv]
        bound = _bind(inputs)
        out = contained_path(output_dir,
                             _output_name(cmd, _stem_source(cmd, slots, bound, inputs)),
                             f"{tool}: command.output.name")
        for slot in slots:
            if slot.get("after_config") or slot.get("config_only"):
                continue    # emitted after the config path, or only inside it
            got = bound[slot["role"]]
            if not got:
                if slot.get("required", True):
                    raise InputError(
                        f"{tool}: no input matched the {slot['role']!r} slot "
                        f"({slot.get('extensions')})")
                continue
            use = got if slot.get("multiple") else got[:1]
            att = bool(slot.get("attached"))
            if att and len(use) > 1:
                raise InputError(
                    f"{tool}: slot {slot['role']!r} is attached to its flag and "
                    f"cannot carry {len(use)} paths")
            if att or not slot.get("flag"):
                for pth in use:
                    argv.extend(_emit(slot.get("flag"), str(pth), att))
            else:
                argv.append(slot["flag"])
                argv.extend(str(p) for p in use)
        cfg = cmd.get("config")
        if cfg is not None:
            # The config is written where the run happens, so the file the tool
            # reads is the same artefact a later replay can inspect.
            cfg_path = render_config(cfg, bound, params, output_dir, manifest.parent, output_file=out)
            argv.extend(_emit(cfg.get("flag"), str(cfg_path), bool(cfg.get("attached"))))
        for slot in slots:
            if not slot.get("after_config"):
                continue
            got = bound[slot["role"]]
            argv.extend(str(p) for p in (got if slot.get("multiple") else got[:1]))
        # Some tools take a BASE name and append the extension themselves
        # (Comet -N, and the same shape in several search engines). The argv
        # then carries the artifact path minus the suffix the tool will add,
        # while the artifact we look for afterwards keeps it.
        #
        # `true` drops one suffix, which is right for `run.txt` and wrong for
        # every two-part extension: e.g. with Comet, `{stem}.pep.xml` gave
        # `-N<dir>/smoke.pep`, Comet appended its own `.pep.xml`, and the run
        # exited 0 having written `smoke.pep.pep.xml` while the declared
        # artifact `smoke.pep.xml` was nowhere — a success that looks like a
        # failure. Naming the suffix says exactly what the tool appends.
        appends = cmd["output"].get("tool_appends_suffix")
        if isinstance(appends, str):
            argv_out = str(out)[: -len(appends)]
        elif appends:
            argv_out = str(out.with_suffix(""))
        else:
            argv_out = str(out)
        if cmd["output"].get("flag"):
            argv.extend(_emit(cmd["output"]["flag"], argv_out,
                              bool(cmd["output"].get("attached"))))
        elif not cfg:
            argv.append(argv_out)
        # A config-driven tool keeps its parameters in the config file, not on
        # the command line. Emitting them as flags too is how the first draft of
        # this adapter produced `sage ... -decoy_tag rev_`, which the tool does
        # not accept. So when `config:` is present, params are config-only
        # unless the declaration names them in `argv_params`.
        argv_params = cmd.get("argv_params")
        if cfg is not None and argv_params is None:
            allowed_params: set[str] | None = set()
        elif argv_params is not None:
            allowed_params = set(argv_params)
        else:
            allowed_params = None          # no config: every param goes to argv
        for name, value in sorted(params.items()):
            if name in skip or name.startswith("_") or value is None or value == "":
                continue
            if allowed_params is not None and name not in allowed_params:
                continue
            if isinstance(value, bool) and not value:
                continue
            argv.extend(style(flag_map.get(name, f"-{name.replace('__', ':')}"), value))
        return argv

    def parse_progress(line: str, params: dict[str, Any], started_at: str,
                       elapsed: float) -> ToolProgress | None:
        del params, started_at
        text = line.strip()
        if not text:
            return None
        return build_progress_snapshot(tool, text[:200], None, None, None, elapsed)

    def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
        del params
        bound = _bind(inputs)
        missing = [s["role"] for s in slots if s.get("required", True) and not bound[s["role"]]]
        if missing:
            raise InputError(
                f"{tool} needs input(s) for {missing}, got "
                f"{[p.name for p in inputs]}")
        errors: list[FieldError] = []
        for role, paths in bound.items():
            for i, p in enumerate(paths):
                require_file(p, f"{role}[{i}]", errors)
        if errors:
            raise InputError(f"{tool} input validation failed: "
                             + "; ".join(e.message for e in errors))

    return {
        "build_command": build_command,
        "parse_progress": parse_progress,
        "validate_inputs": validate_inputs,
    }


def input_roles(adapter: dict) -> tuple:
    """The declared slots (design §5.1). An `adapter:` of kind argv /
    config_file has the same `inputs:` shape as a `command:` section, so the
    derivation is the one declarative.py already does for it."""
    from ..declarative import input_roles as _from_declaration
    return _from_declaration(adapter)


def build_callbacks(manifest_dir: Path, name: str, adapter: dict,
                    spec: Any = None, *, validate: bool = False,
                    staged_roles: Iterable[str] = ()) -> dict[str, Any]:
    """Registry entry (design §6.5). A `config:` section belongs to config_file."""
    del spec
    if isinstance(adapter, dict) and adapter.get("config") is not None:
        raise DeclarationError(
            f"{manifest_dir}: kind argv renders no config file; a `config:` "
            f"section needs kind config_file")
    return callbacks(Path(manifest_dir) / "tool.yaml", name, adapter,
                     from_adapter=True, validate=validate,
                     staged_roles=staged_roles)
