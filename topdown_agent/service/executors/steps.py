"""steps executor (design §6.3): ordered argv steps built from typed pieces.

Declaration (``service/adapters/<tool>.yaml``, or a manifest's ``adapter:``)::

    kind: steps
    inputs:                  # groups, matched on the lower-cased file name
      psms: {suffixes: [.pep.xml], name_contains: [filelist], required: true}
    prepare:                 # hookkit actions, run in order before the steps
      - init_workspace       # philosopher_init_step(binary, output_dir)
      - seed_from: psm_tsv   # philosopher_seed_steps(binary, <dir of the group's first file>, output_dir)
      - stage: spectra       # stage_step(<each file>, output_dir)
      # stage_scan_indexed: spectra  — the same, but an mzML whose spectrum index is
      #                      not scan-1 is staged as a corrected copy (philosopher's rule)
    steps:
      - args: [binary, const:proteinprophet, flag:--minprob=float:min_prob, inputs:psms]
    chain: none              # none: exactly one step; bash: several, in order, `&&`

`build_command` computes and touches nothing. With no `prepare` and one step
it returns that step's argv; otherwise a `stepplan.StepPlan` — the prepare
actions as its preparation, then the steps — which the runner executes step by
step, each program through the launcher, stopping at the first failure. The
name `chain: bash` is kept for the declarations already written; no shell is
involved any more.

A piece says where a value comes from, never how to compute it — the rule
declarative.py's config renderer follows, for the same reason: no template
language, no expressions, nothing a declaration can use to run code.

    binary                  params["binary_path"], else the spec's default_binary
    const:<s>               the literal s
    input:<g> / inputs:<g>  the group's first file / all of its files
    input_rel:<g>           the group's first file, as its bare name when it sits
                            directly in the node directory (the program's cwd)
    param:<n>               the param's value
    output_dir              the node directory
    output_file:[<g>:]<p>   <output_dir>/<p> with `{stem}` from `<g>` or first bound input
    flag:<f>=<t>:<n>        [f, t(value)], t one of int / float / str
    opt:<f>=<t>:<n>         the same, but nothing at all when the value is
                            missing / None / blank / 0 — the `if value:` the
                            hand-written builders put around a flag whose tool
                            declares no default
    present:<f>=<t>:<n>     the same as flag, but nothing at all when the param is
                            absent from the call or None; its declared default is
                            not applied, so 0 and "" are passed on
    switch:<f>=<n>          [f] when the value is truthy
    extra:<n>               hookkit.extra_argv(value) — the extra_cmdline hatch
    script:<rel>            <toolpack dir>/<rel>; must be a file under scripts/
    pack:<rel>              <toolpack dir>/<rel>; any existing file inside the pack
                            (a jar, a data file). Expanded where the pack is loaded
                            from, so it follows the pack from draft to registry

A value is ``params.get(n, <param_defs default>)``: the default applies only
when the key is absent, exactly as the hand-written builders read them.
"""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
import re
from typing import Any, Callable

from topdown_agent.path_bounds import is_within

from .. import hookkit, stepplan
from ..declarative import DeclarationError, check_output_name, contained_path
from ..models import FieldError, InputError, ToolProgress

_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_TYPES = {"int": int, "float": float, "str": str}
_BARE = ("binary", "output_dir")
_HEADS = ("const", "input", "inputs", "input_rel", "param", "flag", "opt", "present", "switch", "extra",
          "script", "pack", "output_file")
_KEYS = frozenset({"kind", "inputs", "prepare", "steps", "chain"})
_GROUP_KEYS = frozenset({"suffixes", "name_contains", "required"})


def _matches(group: dict, p: Path) -> bool:
    name = p.name.lower()
    return (name.endswith(tuple(s.lower() for s in group.get("suffixes") or ()))
            or any(c.lower() in name for c in group.get("name_contains") or ()))


def _script(manifest_dir: Path | None, rel: str, where: str) -> str:
    if manifest_dir is None:
        raise DeclarationError(
            f"{where}: script:{rel} — only a toolpack has a scripts/ directory; "
            f"an in-tree adapter cannot name one")
    rp = Path(rel)
    if not rel or rp.is_absolute() or ".." in rp.parts:
        raise DeclarationError(f"{where}: script:{rel} must be a relative path under scripts/")
    scripts = (Path(manifest_dir) / "scripts").resolve()
    full = (Path(manifest_dir) / rp).resolve()
    if scripts not in full.parents or not full.is_file():
        raise DeclarationError(f"{where}: script:{rel} must be an existing file under {scripts}")
    return str(full)


def _pack_file(manifest_dir: Path | None, rel: str, where: str) -> str:
    if manifest_dir is None:
        raise DeclarationError(
            f"{where}: pack:{rel} — only a toolpack has files of its own; "
            f"an in-tree adapter cannot name one")
    if not rel:
        raise DeclarationError(f"{where}: pack: names no file")
    pack = Path(manifest_dir).resolve()
    full = (pack / rel).resolve()
    if Path(rel).is_absolute() or not is_within(pack, full) or not full.is_file():
        raise DeclarationError(
            f"{where}: pack:{rel} must be an existing file inside the toolpack ({pack})")
    return str(full)


def _split_output_file_target(rest: str, groups: dict | None) -> tuple[str | None, str]:
    """Extract optional ``<group>:`` prefix while preserving Windows drive paths."""
    if ":" not in rest or _DRIVE_PATH.match(rest):
        return None, rest
    group, _, pattern = rest.partition(":")
    # Single-letter prefix without a path separator (e.g. 'D:bad.out') is treated
    # as a drive-relative path unless it names a declared input group (e.g. 's:').
    if len(group) == 1 and (groups is None or group not in groups):
        return None, rest
    return group or None, pattern


def _parse_output_file(piece: str, rest: str, groups: dict | None,
                       where: str) -> tuple[str | None, str]:
    """Split ``output_file:[<group>:]<pattern>`` and validate relative containment."""
    group, pattern = _split_output_file_target(rest, groups)
    if group is not None and groups is not None and group not in groups:
        raise DeclarationError(
            f"{where}: {piece!r} names undeclared input group {group!r}")
    if "*" in pattern or "?" in pattern:
        raise DeclarationError(
            f"{where}: {piece!r} contains glob wildcard characters ('*' or '?'); "
            f"`output_file:` must name a concrete CLI path under output_dir "
            f"(using optional {{stem}} substitution), whereas glob matching belongs "
            f"in expected_output_patterns / outputs[].pattern")
    check_output_name(pattern.replace("{stem}", "stem"), f"{where}: {piece!r}")
    return group, pattern


def _input_stem(p: Path) -> str:
    """Extract filename stem consistently for both POSIX and Windows paths."""
    s = str(p)
    return (PureWindowsPath(s) if "\\" in s else Path(s)).stem


def _compile(piece: Any, groups: dict, manifest_dir: Path | None, where: str) -> tuple:
    if piece in _BARE:
        return (piece,)
    head, sep, rest = piece.partition(":") if isinstance(piece, str) else ("", "", "")
    if not sep or head not in _HEADS:
        raise DeclarationError(
            f"{where}: unknown piece {piece!r}; pieces are {list(_BARE)} and "
            f"{[h + ':' for h in _HEADS]}")
    if head == "const":
        return ("const", rest)
    if head in ("input", "inputs", "input_rel"):
        if rest not in groups:
            raise DeclarationError(f"{where}: {piece!r} names undeclared input group {rest!r}")
        return (head, rest)
    if head == "switch":
        flag, eq, name = rest.partition("=")
        if not (flag and eq and name):
            raise DeclarationError(f"{where}: {piece!r} must read switch:<flag>=<param>")
        return ("switch", flag, name)
    if head in ("flag", "opt", "present"):
        flag, eq, typed = rest.partition("=")
        typ, colon, name = typed.partition(":")
        if not (flag and eq and colon and name) or typ not in _TYPES:
            raise DeclarationError(
                f"{where}: {piece!r} must read {head}:<flag>=<{'|'.join(_TYPES)}>:<param>")
        return (head, flag, typ, name)
    if head == "script":
        return ("script", _script(manifest_dir, rest, where))
    if head == "pack":
        return ("pack", _pack_file(manifest_dir, rest, where))
    if head == "output_file":
        group, pattern = _parse_output_file(piece, rest, groups, where)
        return ("output_file", group, pattern)
    if not rest:
        raise DeclarationError(f"{where}: {piece!r} names no param")
    return (head, rest)                                     # param / extra


def _render(piece: tuple, binary: str, bound: dict[str, list[Path]],
            output_dir: Path, value: Callable[[str], Any], params: dict[str, Any]) -> list[str]:
    kind = piece[0]
    if kind == "binary":
        return [binary]
    if kind == "output_dir":
        return [str(output_dir)]
    if kind in ("const", "script", "pack"):
        return [piece[1]]
    if kind in ("input", "inputs", "input_rel"):
        return _render_input(kind, bound[piece[1]], output_dir)
    if kind == "param":
        return [str(value(piece[1]))]
    if kind in ("flag", "opt", "present"):
        return _render_typed(piece, value, params)
    if kind == "switch":
        return [piece[1]] if value(piece[2]) else []
    if kind == "output_file":
        _, group, pattern = piece
        if group is not None:
            got = bound.get(group) or []
            src = got[0] if got else next((ps[0] for ps in bound.values() if ps), None)
        else:
            src = next((ps[0] for ps in bound.values() if ps), None)
        stem = _input_stem(src) if src is not None else "output"
        return [str(contained_path(output_dir, pattern.replace("{stem}", stem),
                                   f"output_file:{pattern}"))]
    return hookkit.extra_argv(value(piece[1]))              # extra


def _render_input(kind: str, got: list[Path], output_dir: Path) -> list[str]:
    if kind == "inputs":
        return [str(p) for p in got]
    if not got:
        return []
    if kind == "input_rel" and got[0].parent == output_dir:
        return [got[0].name]
    return [str(got[0])]


def _render_typed(piece: tuple, value: Callable[[str], Any], params: dict[str, Any]) -> list[str]:
    kind, flag, typ, name = piece
    if kind == "flag":
        return [flag, str(_TYPES[typ](value(name)))]
    if kind == "present":
        raw = params.get(name)
        return [] if raw is None else [flag, str(_TYPES[typ](raw))]
    raw = value(name)
    if isinstance(raw, str):
        raw = raw.strip()
    if not raw:                                         # absent / None / "" / 0
        return []
    typed = _TYPES[typ](raw)
    return [flag, str(typed)] if typed else []          # "0" is a zero too


def input_roles(adapter: dict) -> tuple:
    """The `inputs:` groups as typed slots (derived, not declared).

    Without this a pack written with `adapter:` reached the DAG with no slots
    at all, and a root step fell back to "everything gets the raw files" — a
    search engine's FASTA was dropped on the way in and its own `_require`
    reported the database missing.

    `multiple` follows the declaration rather than a manifest key, because a
    group has none: a group binds EVERY file it matches, and what decides
    whether the tool consumes them all is the piece that reads it —
    `inputs:<g>` takes the whole group, `input:<g>` only its first file, and
    `prepare: stage: <g>` stages each one.
    """
    from ..specs import InputRole
    groups = adapter.get("inputs") or {}
    if not isinstance(groups, dict):
        return ()
    whole: set[str] = set()
    for st in adapter.get("steps") or []:
        for piece in (st.get("args") or []) if isinstance(st, dict) else []:
            head, sep, rest = str(piece).partition(":")
            if sep and head == "inputs":
                whole.add(rest)
    for item in adapter.get("prepare") or []:
        if isinstance(item, dict) and isinstance(item.get("stage"), str):
            whole.add(item["stage"])
    return tuple(
        InputRole(
            role=str(g),
            extensions=tuple(str(s).lower() for s in (conf.get("suffixes") or ())),
            required=bool(conf.get("required", True)),
            multiple=g in whole,
        )
        for g, conf in groups.items()
        if isinstance(conf, dict)
    )


def _validate_step_args(where: str, step_index: int, compiled: list[tuple],
                        raw_args: list[Any]) -> None:
    """Catch redundant adjacent switches and duplicate (switch, param) bindings."""
    for j in range(len(compiled) - 1):
        prev, curr = compiled[j], compiled[j + 1]
        if (prev[0] == "const" and prev[1].startswith("-")
                and curr[0] in ("flag", "opt", "present") and curr[1] == prev[1]):
            raise DeclarationError(
                f"{where}: steps[{step_index}] repeats switch {prev[1]!r} in adjacent pieces "
                f"{raw_args[j]!r} followed by {raw_args[j + 1]!r} (which already emits "
                f"{prev[1]!r}); drop {raw_args[j]!r}")
    seen: dict[tuple[str, str], str] = {}
    for idx, piece in enumerate(compiled):
        kind = piece[0]
        if kind in ("flag", "opt", "present"):
            key = (piece[1], piece[3])
        elif kind == "switch":
            key = (piece[1], piece[2])
        else:
            continue
        if key in seen:
            flag, param = key
            raise DeclarationError(
                f"{where}: steps[{step_index}] binds param {param!r} to switch {flag!r} "
                f"more than once ({seen[key]!r} and {raw_args[idx]!r}); keep one binding "
                f"in this step")
        seen[key] = str(raw_args[idx])


def referenced_declarations(adapter: dict) -> tuple[set[str], set[str]]:
    """Return ``(used_params, used_inputs)`` referenced across prepare/steps."""
    if not isinstance(adapter, dict):
        return set(), set()
    raw_groups = adapter.get("inputs")
    groups = raw_groups if isinstance(raw_groups, dict) else None
    used_params: set[str] = set()
    used_inputs: set[str] = set()
    for item in adapter.get("prepare") or []:
        if isinstance(item, dict) and len(item) == 1:
            act, g = next(iter(item.items()))
            if act in ("seed_from", "stage", "stage_scan_indexed") and isinstance(g, str) and g:
                used_inputs.add(g)
    for st in adapter.get("steps") or []:
        if not isinstance(st, dict):
            continue
        for raw in st.get("args") or []:
            piece = str(raw)
            head, sep, rest = piece.partition(":")
            if not sep:
                continue
            if head in ("input", "inputs", "input_rel") and rest:
                used_inputs.add(rest)
            elif head == "output_file":
                group, _pat = _split_output_file_target(rest, groups)
                if group:
                    used_inputs.add(group)
            elif head in ("param", "extra") and rest:
                used_params.add(rest)
            elif head == "switch":
                flag, eq, name = rest.partition("=")
                if flag and eq and name:
                    used_params.add(name)
            elif head in ("flag", "opt", "present"):
                flag, eq, typed = rest.partition("=")
                typ, colon, name = typed.partition(":")
                if flag and eq and colon and name and typ in _TYPES:
                    used_params.add(name)
    return used_params, used_inputs


def build_callbacks(manifest_dir: Path | None, name: str, adapter: dict,
                    spec: Callable[[], Any] | None = None, *,
                    validate: bool = False, staged_roles: Any = ()) -> dict[str, Any]:
    """The callbacks for a `kind: steps` declaration.

    ``manifest_dir`` is the toolpack directory (None for an in-tree adapter,
    which therefore cannot use ``script:``). ``spec`` returns the tool's
    ToolSpec — or anything with its ``default_binary``, ``param_defs`` and
    ``expected_output_patterns`` — and is called only when a callback runs,
    because an in-tree spec does not exist yet while its callbacks are built.
    """
    del staged_roles
    where = f"{name} adapter"
    if not isinstance(adapter, dict):
        raise DeclarationError(f"{where} must be a mapping")
    unknown = set(adapter) - _KEYS
    if unknown:
        raise DeclarationError(f"{where}: unknown keys {sorted(unknown)}")

    groups = adapter.get("inputs") or {}
    if not isinstance(groups, dict):
        raise DeclarationError(f"{where}: `inputs` must map a group name to its match")
    for g, conf in groups.items():
        if not isinstance(conf, dict) or set(conf) - _GROUP_KEYS \
                or not (conf.get("suffixes") or conf.get("name_contains")):
            raise DeclarationError(
                f"{where}: input group {g!r} needs suffixes and/or name_contains "
                f"(keys: {sorted(_GROUP_KEYS)})")

    prepare: list[tuple[str, str | None]] = []
    for item in adapter.get("prepare") or []:
        if item == "init_workspace":
            prepare.append(("init_workspace", None))
            continue
        act, g = next(iter(item.items())) if isinstance(item, dict) and len(item) == 1 else ("", "")
        if act not in ("seed_from", "stage", "stage_scan_indexed"):
            raise DeclarationError(
                f"{where}: unknown prepare action {item!r}; one of init_workspace, "
                f"seed_from: <group>, stage: <group>, stage_scan_indexed: <group>")
        if g not in groups:
            raise DeclarationError(f"{where}: prepare {act} names undeclared input group {g!r}")
        if act == "seed_from" and not groups[g].get("required", True):
            raise DeclarationError(f"{where}: seed_from needs a required group, {g!r} is optional")
        prepare.append((act, g))

    raw = adapter.get("steps")
    if not isinstance(raw, list) or not raw:
        raise DeclarationError(f"{where}: `steps` must be a non-empty list")
    steps: list[list[tuple]] = []
    for i, st in enumerate(raw):
        if not isinstance(st, dict) or set(st) != {"args"} \
                or not isinstance(st["args"], list) or not st["args"]:
            raise DeclarationError(f"{where}: steps[{i}] must be {{args: [<piece>, ...]}}")
        compiled = [_compile(p, groups, manifest_dir, where) for p in st["args"]]
        if validate:
            _validate_step_args(where, i, compiled, st["args"])
        steps.append(compiled)
    chain = adapter.get("chain", "none")
    if chain not in ("none", "bash"):
        raise DeclarationError(f"{where}: chain must be none or bash, got {chain!r}")
    if chain == "none" and len(steps) > 1:
        raise DeclarationError(f"{where}: {len(steps)} steps need chain: bash")

    def _default(param: str) -> Any:
        pd = spec().param_defs.get(param) if spec is not None else None
        return pd.default if pd is not None else None

    def _bind(inputs: tuple[Path, ...]) -> dict[str, list[Path]]:
        return {g: [p for p in inputs if _matches(conf, p)] for g, conf in groups.items()}

    def _require(bound: dict[str, list[Path]], inputs: tuple[Path, ...]) -> None:
        for g, conf in groups.items():
            if conf.get("required", True) and not bound[g]:
                want = [*(conf.get("suffixes") or ()),
                        *(f"a name containing {c!r}" for c in conf.get("name_contains") or ())]
                raise InputError(
                    f"{name} requires at least one {g} input ({', '.join(want)}); "
                    f"got {[p.name for p in inputs]}")

    def build_command(params: dict[str, Any], inputs: tuple[Path, ...],
                      output_dir: Path) -> "list[str] | stepplan.StepPlan":
        binary = str(params.get("binary_path")
                     or (spec().default_binary if spec is not None else ""))
        bound = _bind(inputs)
        _require(bound, inputs)
        pre: list[stepplan.Step] = []
        for act, g in prepare:
            if act == "init_workspace":
                pre.append(hookkit.philosopher_init_step(binary, output_dir))
            elif act == "seed_from":
                pre += hookkit.philosopher_seed_steps(binary, bound[g][0].parent, output_dir)
            else:
                pre += [hookkit.stage_step(p, output_dir, scan_index=act == "stage_scan_indexed")
                        for p in bound[g]]

        def value(n: str) -> Any:
            return params.get(n, _default(n))

        argvs = [[a for piece in st for a in _render(piece, binary, bound, output_dir, value, params)]
                 for st in steps]
        if chain == "none" and not pre:
            return argvs[0]
        return stepplan.StepPlan((*pre, *(stepplan.run(argv) for argv in argvs)))

    def parse_progress(line: str, params: dict[str, Any], started_at: str,
                       elapsed: float) -> ToolProgress | None:
        del params, started_at
        text = line.strip()
        if not text:
            return None
        return hookkit.build_progress_snapshot(name, text[:200], None, None, None, elapsed)

    def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
        del params
        bound = _bind(inputs)
        _require(bound, inputs)
        errors: list[FieldError] = []
        for g, paths in bound.items():
            for i, p in enumerate(paths):
                hookkit.require_file(p, f"{g}[{i}]", errors)
        if errors:
            raise InputError(f"{name} input validation failed: "
                             + "; ".join(e.message for e in errors))

    return {
        "build_command": build_command,
        "parse_progress": parse_progress,
        "validate_inputs": validate_inputs,
    }
