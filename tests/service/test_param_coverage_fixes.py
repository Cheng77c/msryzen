"""Regression suite for the 2026-07-24 bottom-up parameter-integration audit.

Every test here pins one finding from
``docs/bottom-up-参数集成审计-2026-07-24.md``:

* P0 — parameters that were silently ineffective (wrong config key, invalid
  CLI flag, declared-but-never-read).
* P1 — capabilities the tool supports but the spec could not express.
* P2 — "ghost" params (read by ``build_command`` but never declared, so
  ``service.validate`` rejected anyone who tried to set them) and the
  escape hatches that make the long tail reachable.

The authority for every flag/key asserted here is the tool's own output
(``--help`` / ``--config`` / shipped default params file), captured while
running the audit.
"""
from __future__ import annotations

import inspect
import json
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.tool_dirs import tool_decl
from topdown_agent.service import executors, hookkit, stepplan
from topdown_agent.service.models import InputError, ParamDef, ParamError
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec
from topdown_agent.service import packs
from topdown_agent.service.packs import fields

BU_TOOLS = (
    "msconvert", "philosopher-database", "msfragger-closed", "msbooster",
    "percolator", "percolator-to-pepxml", "peptideprophet", "iprophet",
    "proteinprophet", "ptmprophet", "ptmshepherd", "crystalc", "opair",
    "ionquant", "tmtintegrator", "diann", "diaumpire", "diatracer",
    "easypqp", "philosopher-report",
    # P1-12: philosopher 的三个定量/合并子命令（2026-07-24 接入）
    "freequant", "labelquant", "abacus",
)


def _defaults(tool: str, overrides: dict | None = None) -> dict:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    base = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path, *names: str) -> dict[str, Path]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    made: dict[str, Path] = {}
    for name in names:
        p = src / name
        if name.endswith((".fasta", ".fas")):
            p.write_text(">rev_sp|X\nPEPTIDEK\n>sp|X\nPEPTIDEK\n")
        else:
            p.write_text("x\n")
        made[name] = p
    return made


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# P0-1 / P0-3 — PTM-Shepherd glyco toggle wrote a key the tool doesn't read
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P0-2 / P1-4 — DIA-NN emitted an option the binary does not recognise, and
# could not express a library-free search
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-1 … P1-3 — MSFragger could not express ETD / DIA / dual enzyme / glyco
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-5 … P1-7 — IonQuant labelling / MBR / ion mobility
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-8 — DIA-Umpire isolation scheme
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-9 / P2-1 — TMT-Integrator hyperplex + previously undeclared keys
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-10 … P1-13 — Philosopher family
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-16 / P1-11 — Percolator + PTMProphet
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-14 / P1-15 — EasyPQP + MSBooster
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P2-1 — no build_command may read an undeclared parameter
# ---------------------------------------------------------------------------

# Injected by the runner / infrastructure rather than user-settable params.
_INFRA_KEYS = {
    "binary_path", "jar_path", "launcher_path", "batmass_jar_path",
    "grppr_jar_path", "classpath_extra", "dotnet_bin", "fragpipe_jar_path",
}

def _wrapper_script_source(spec) -> str:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    run = meta.get("run") if hasattr(meta, "get") else None
    if hasattr(run, "get") and run.get("form") == "wrapper" and run.get("script"):
        rel = Path(str(run["script"]))
        cand = pack.tool_dir / rel
        if not cand.is_file():
            cand = pack.suite_dir / rel
        if cand.is_file():
            return cand.read_text(encoding="utf-8")
    return ""


def _params_read_by(tool: str) -> set[str]:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    source = inspect.getsource(spec.build_command) + _wrapper_script_source(spec)
    keys: set[str] = set()
    for pattern in (r'params\.get\(\s*[\'"]([A-Za-z0-9_]+)[\'"]',
                    r'params\[\s*[\'"]([A-Za-z0-9_]+)[\'"]\s*\]',
                    r'p\.get\(\s*[\'"]([A-Za-z0-9_]+)[\'"]',
                    r'p\[\s*[\'"]([A-Za-z0-9_]+)[\'"]\s*\]'):
        keys |= set(re.findall(pattern, source))
    return keys - _INFRA_KEYS


@pytest.mark.parametrize("tool", BU_TOOLS)
def test_no_ghost_parameters(tool: str) -> None:
    """A key read by build_command but missing from param_defs is unreachable:
    service.validate rejects it as UNKNOWN_PARAM, so it is a silent hardcode."""
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    ghosts = sorted(_params_read_by(tool) - set(spec.param_defs))
    assert not ghosts, f"{tool} reads undeclared params: {ghosts}"


@pytest.mark.parametrize("tool", [
    "msfragger-closed", "ptmshepherd", "diaumpire", "msbooster", "tmtintegrator",
    "diann", "ionquant", "percolator", "ptmprophet", "opair", "easypqp",
    "freequant", "labelquant", "abacus",
])
def test_escape_hatch_declared(tool: str) -> None:
    """Tools whose option surface we cannot fully model must expose a hatch."""
    names = set(TOOL_SPECS[tool].param_defs)  # type: ignore[index]
    assert names & {"extra_params", "extra_cmdline",
                    "extra_convert_cmdline", "extra_library_cmdline"}, tool


class TestEscapeHatchHelpers:
    def test_extra_argv_respects_quotes(self) -> None:
        assert hookkit.extra_argv("--a 'x y' --b") == ["--a", "x y", "--b"]

    def test_extra_argv_empty(self) -> None:
        assert hookkit.extra_argv("") == []
        assert hookkit.extra_argv(None) == []

    def test_extra_argv_rejects_unbalanced_quotes(self) -> None:
        with pytest.raises(ParamError):
            hookkit.extra_argv("--a 'unterminated")

    def test_parse_extra_params(self) -> None:
        assert hookkit.parse_extra_params("a = 1\n# c\nb=2;c = x y") == {
            "a": "1", "b": "2", "c": "x y",
        }

    def test_parse_extra_params_requires_equals(self) -> None:
        with pytest.raises(ParamError, match="key = value"):
            hookkit.parse_extra_params("just_a_key")

    def test_merge_overrides_in_place(self) -> None:
        merged = hookkit.merge_config_lines(["a = 1", "b = 2"], "a = 9; c = 3")
        assert merged == ["a = 9", "b = 2", "c = 3"]


@pytest.mark.parametrize("tool", BU_TOOLS)
def test_version_metadata_matches_default_binary(tool: str) -> None:
    """Version strings drifted from the binaries that actually run
    (IonQuant 1.11.9 vs the 1.11.20 jar, Crystal-C 1.5.0 vs 1.5.10)."""
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    expected = {
        "ionquant": ("1.11.20", "IonQuant-1.11.20.jar"),
        "crystalc": ("1.5.10", "original-crystalc-1.5.10.jar"),
    }
    if tool not in expected:
        pytest.skip("no binary-embedded version to compare")
    version, binary_name = expected[tool]
    assert spec.version == version
    assert spec.default_binary.endswith(binary_name)


# ---------------------------------------------------------------------------
# The reverse of test_no_ghost_parameters: a param that is declared but never
# read is just as broken — it renders a knob in the UI (and in describe_tool)
# that silently does nothing. This is how PTM-Shepherd's `n_glyco` stayed dead.
# ---------------------------------------------------------------------------

# Documented no-ops: kept only so existing graphs/templates still validate.
_KNOWN_INERT_PARAMS = {
    ("diann", "skip_quant"),
}


def _param_consuming_source(tool: str) -> str:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    return inspect.getsource(spec.build_command) + _wrapper_script_source(spec)


def _sentinel_for(pd) -> object:
    """A legal value that differs from this param's default."""
    if pd.type == "bool":
        return not bool(pd.default)
    if pd.enum_values:
        for v in pd.enum_values:
            if v != pd.default:
                return v
        return pd.default
    if pd.type == "int":
        return int(pd.default or 0) + 7
    if pd.type == "float":
        return float(pd.default or 0) + 0.5
    if pd.type == "str_list":
        return ["_probe_"]
    return "_probe_sentinel_"


def _capture_command(
    spec: ToolSpec,
    params: Mapping[str, Any],
    inputs: tuple[Path, ...],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Build the command into a fresh output directory and return normalized plan + written files."""
    with tempfile.TemporaryDirectory(prefix="ipcov-out-") as tmp:
        d = Path(tmp)
        cmd = spec.build_command(dict(params), inputs, d)
        plan_json = json.dumps(stepplan.as_plan(cmd).record(), sort_keys=True).replace(str(d), "@out")
        written = tuple(sorted(
            (f.name, f.read_text(errors="ignore").replace(str(d), "@out"))
            for f in d.rglob("*") if f.is_file()
        ))
    return (plan_json, written)


def _probe_inputs_for_steps(steps_decl: Mapping[str, Any], probe_root: Path) -> tuple[Path, ...]:
    groups = steps_decl.get("inputs") or {}
    inputs: list[Path] = []
    for group, conf in groups.items():
        names = conf.get("names") or ()
        suffixes = conf.get("suffixes") or (".dat",)
        contains = conf.get("name_contains") or ()
        if names:
            fname = str(names[0])
        elif contains:
            fname = f"{contains[0]}{suffixes[0]}"
        else:
            fname = f"in_{group}{suffixes[0]}"
        p = probe_root / fname
        p.write_text(">rev_sp|X\nPEPTIDEK\n>sp|X\nPEPTIDEK\n" if fname.lower().endswith((".fasta", ".fas")) else "x\n")
        inputs.append(p)
    return tuple(inputs)


_NUMERIC_TRIGGER_OFFSETS = {"gt": 1, "gte": 0, "lt": -1, "lte": 0}


def _trigger_value(expected: Any, pd: ParamDef) -> Any:
    if not isinstance(expected, Mapping):
        return expected
    for op, offset in _NUMERIC_TRIGGER_OFFSETS.items():
        if op in expected:
            return expected[op] + offset
    if "in" in expected:
        return expected["in"][0]
    if "truthy" in expected:
        if pd.type == "bool":
            return bool(expected["truthy"])
        return _sentinel_for(pd) if expected["truthy"] else None
    if "set" in expected:
        return _sentinel_for(pd) if expected["set"] else None
    if "non_blank" in expected:
        return "_probe_" if expected["non_blank"] else ""
    blocked = set(expected.get("not_in") or ())
    if "not_equals" in expected:
        blocked.add(expected["not_equals"])
    candidates = [v for v in (pd.enum_values or ()) if v != pd.default] or [_sentinel_for(pd), "_alt_probe_"]
    return next((v for v in candidates if v not in blocked), "_alt_probe_")


def _guard_probe_pair(
    base: Mapping[str, Any],
    guard: Mapping[str, Any],
    name: str,
    param_defs: Mapping[str, ParamDef],
) -> tuple[dict[str, Any], dict[str, Any]]:
    guard_base = dict(base)
    when = guard.get("when") or {}
    for key, expected in when.items():
        if key != name and key in param_defs:
            guard_base[key] = _trigger_value(expected, param_defs[key])
    mp = guard.get("missing_path")
    if isinstance(mp, str) and mp and mp != name:
        guard_base[mp] = "_nonexistent_guard_probe_path_"
    guard_probed = dict(guard_base)
    if mp == name:
        guard_probed[name] = "_nonexistent_guard_probe_path_"
    elif name in when:
        guard_probed[name] = _trigger_value(when[name], param_defs[name])
    return guard_base, guard_probed


_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")


def _raised_by_guard(exc: Exception, guard: Mapping[str, Any]) -> bool:
    """True when ``exc`` carries this guard's message (placeholders aside), not some other rejection."""
    fragments = [f.strip() for f in _TEMPLATE_PLACEHOLDER_RE.split(str(guard.get("message") or ""))]
    fragments = [f for f in fragments if f]
    return bool(fragments) and all(f in str(exc) for f in fragments)


def _probe_guard_param(
    spec: ToolSpec,
    base: Mapping[str, Any],
    inputs: tuple[Path, ...],
    name: str,
    steps_decl: Mapping[str, Any],
) -> bool:
    for guard in steps_decl.get("build_guards") or ():
        when = guard.get("when") or {}
        if guard.get("missing_path") != name and name not in when:
            continue
        guard_base, guard_probed = _guard_probe_pair(base, guard, name, spec.param_defs)
        try:
            _capture_command(spec, guard_base, inputs)
        except (ParamError, InputError):
            continue
        try:
            _capture_command(spec, guard_probed, inputs)
        except (ParamError, InputError) as exc:
            if _raised_by_guard(exc, guard):
                return True
    return False


def _arming_conditions(args: Any, inherited: Mapping[str, Any] | None = None):
    """Yield the cumulative ``when`` map guarding every conditional arg group, nested ones included."""
    for piece in args or ():
        if isinstance(piece, Mapping) and "when" in piece and "args" in piece:
            cond = {**(inherited or {}), **piece["when"]}
            yield cond
            yield from _arming_conditions(piece["args"], cond)


def _probe_in_armed_groups(
    spec: ToolSpec,
    base: Mapping[str, Any],
    inputs: tuple[Path, ...],
    name: str,
    steps_decl: Mapping[str, Any],
) -> bool:
    """Arm each conditional arg group (other params set to satisfy its ``when``), then
    require that changing ``name`` alone still changes the rendered command."""
    conds = [c for step in steps_decl.get("steps") or () for c in _arming_conditions(step.get("args"))]
    for cond in conds:
        armed = dict(base)
        armed.update({
            key: _trigger_value(expected, spec.param_defs[key])
            for key, expected in cond.items() if key != name and key in spec.param_defs
        })
        pd = spec.param_defs[name]
        # A group gated on ``name`` itself is armed by the value its own when asks for.
        probe_value = _trigger_value(cond[name], pd) if name in cond else _sentinel_for(pd)
        probed = {**armed, name: probe_value}
        try:
            if _capture_command(spec, armed, inputs) != _capture_command(spec, probed, inputs):
                return True
        except (ParamError, InputError):
            continue
    return False


def _probe_steps_params(spec: ToolSpec, steps_decl: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """Return ``(argv_read, guard_read)`` verified behaviorally against ``spec.build_command``."""
    with tempfile.TemporaryDirectory(prefix="ipcov-in-") as tmp:
        inputs = _probe_inputs_for_steps(steps_decl, Path(tmp))
        return _probe_steps_params_with(spec, steps_decl, inputs)


def _probe_steps_params_with(
    spec: ToolSpec, steps_decl: Mapping[str, Any], inputs: tuple[Path, ...],
) -> tuple[set[str], set[str]]:
    base: dict[str, Any] = {n: pd.default for n, pd in spec.param_defs.items()}
    base["binary_path"] = spec.default_binary
    full = _capture_command(spec, base, inputs)
    # A "changed" render only means something if the same params always render the same.
    assert _capture_command(spec, base, inputs) == full, f"{spec.name}: rendering defaults is not deterministic"
    kv_hatches = {h.param for h in getattr(spec, "escape_hatches", ()) if h.style == "key_value"}
    argv_read: set[str] = set()
    guard_read: set[str] = set()
    for name, pd in spec.param_defs.items():
        if name in {"binary_path", "jar_path"}:
            continue
        probed = dict(base)
        probed[name] = "_probe_k_ = _probe_v_" if name in kv_hatches else _sentinel_for(pd)
        try:
            changed: object = _capture_command(spec, probed, inputs)
        except (ParamError, InputError):
            # A bare rejection proves nothing (generic validation rejects too); only a
            # declared build_guard that this param demonstrably trips counts below.
            changed = full
        if changed != full or _probe_in_armed_groups(spec, base, inputs, name, steps_decl):
            argv_read.add(name)
        elif _probe_guard_param(spec, base, inputs, name, steps_decl):
            guard_read.add(name)
    return argv_read, guard_read


def _generically_emitted(tool: str) -> set[str]:
    """Params a generically-driven build_command emits without naming them.

    The literal-name scan below assumes hooks are written one param at a time.
    An auto-drafted toolpack instead sweeps ``params.items()`` and derives each
    flag from the param name, so nothing appears as a literal — yet every param
    is read. Answering that textually is impossible; answering it functionally
    is easy: build the command twice, once with defaults and once with the
    param removed, and see whether the argv changes.
    """
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    if "params.items()" not in inspect.getsource(spec.build_command):
        return set()
    base = {n: pd.default for n, pd in spec.param_defs.items()}
    base["binary_path"] = spec.default_binary
    # One input per declared extension, so multi-slot tools bind every slot.
    with tempfile.TemporaryDirectory(prefix="ipcov-gen-") as tmp:
        return _generically_emitted_from(spec, base, Path(tmp))


def _generically_emitted_from(spec: ToolSpec, base: dict, probe_root: Path) -> set[str]:
    inputs = tuple(
        probe_root / f"in{i}{ext}"
        for i, ext in enumerate(spec.supported_input_extensions or (".dat",))
    )
    for p_ in inputs:
        p_.write_text("")

    def _shot(params: dict) -> tuple | None:
        """argv plus anything build_command wrote — a config-driven tool
        delivers its parameters through a rendered file, not through argv."""
        try:
            return _capture_command(spec, params, inputs)
        except Exception:
            return None

    full = _shot(base)
    if full is None:
        return set()
    emitted = set()
    for name, pd in spec.param_defs.items():
        # Perturb rather than remove: a param whose default is "" is skipped by
        # a generic emitter at its default, so deleting it changes nothing —
        # yet setting it very much does. The question is whether the VALUE
        # reaches argv, not whether the key's absence is noticed.
        probed = dict(base)
        probed[name] = _sentinel_for(pd)
        changed = _shot(probed)
        if changed is not None and changed != full:
            emitted.add(name)
    return emitted


@pytest.mark.parametrize("tool", sorted(TOOL_SPECS))
def test_no_declared_but_unread_parameters(tool: str) -> None:
    decl = tool_decl(tool)
    assert decl is not None
    spec = TOOL_SPECS[tool]  # type: ignore[index]  # reason: TOOL_SPECS is keyed by ToolName
    if packs.run_kind(decl["run"]) == "steps":
        argv_read, guard_read = _probe_steps_params(spec, decl["run"]["steps"])
        pack = getattr(spec, "pack", None)
        preflight_read = fields.preflight_referenced_params(getattr(pack, "meta", None))
        dead = sorted(
            name for name in spec.param_defs
            if name not in {"binary_path", "jar_path"}
            and (tool, name) not in _KNOWN_INERT_PARAMS
            and name not in argv_read
            and name not in guard_read
            and name not in preflight_read
        )
        assert not dead, (
            f"{tool} declares params with no observable command or guard effect: {dead} — "
            "they show up in describe_tool and the params form but change nothing"
        )
        return

    source = _param_consuming_source(tool)
    generic = _generically_emitted(tool)
    dead = sorted(
        name for name in spec.param_defs
        if name not in {"binary_path", "jar_path"}
        and (tool, name) not in _KNOWN_INERT_PARAMS
        and name not in generic
        and f'"{name}"' not in source
        and f"'{name}'" not in source
    )
    assert not dead, (
        f"{tool} declares params nothing reads: {dead} — they show up in "
        "describe_tool and the params form but change nothing"
    )


def _synthetic_steps_spec(params: list[ParamDef], steps_decl: dict[str, Any]) -> ToolSpec:
    holder: list[ToolSpec] = []
    callbacks = executors.build_callbacks(
        "steps", None, "synthetic-steps", {"kind": "steps", **steps_decl},
        spec=lambda: holder[0], validate=True,
    )
    spec = ToolSpec(
        name="synthetic-steps",  # type: ignore[arg-type]  # reason: synthetic tool outside ToolName
        default_binary="/bin/tool",
        version="1.0",
        supported_input_extensions=(".mzML",),
        param_defs={p.name: p for p in params},
        expected_output_patterns=("*.out",),
        build_command=callbacks["build_command"],
    )
    holder.append(spec)
    return spec


def test_steps_behavioral_probe_detects_all_piece_forms_and_guard_params() -> None:
    """Behavioral probing detects every argv-emitting piece and verifies guard-only rejections."""
    params = [
        ParamDef("threads", "int", 2, "threads"),
        ParamDef("mode", "str", "", "mode"),
        ParamDef("start_scan", "int", None, "start_scan"),
        ParamDef("run_label", "str", "", "run_label"),
        ParamDef("fast_mode", "bool", False, "fast_mode"),
        ParamDef("score_extended", "bool", None, "score_extended"),
        ParamDef("fmt", "str", None, "fmt", enum_values=("tsv", "csv")),
        ParamDef("includes", "str_list", [], "includes"),
        ParamDef("fixed_mods", "str", "", "fixed_mods"),
        ParamDef("extra_files", "str_list", [], "extra_files"),
        ParamDef("db_override", "str", "", "db_override"),
        ParamDef("param_file", "str", "", "param_file"),
        ParamDef("pos_arg", "int", 1, "pos_arg"),
        ParamDef("extra_cmdline", "str", "", "extra_cmdline"),
        ParamDef("threshold", "float", 0.0, "threshold"),
        ParamDef("guard_mode", "str", "lenient", "guard_mode", enum_values=("lenient", "strict")),
        ParamDef("guard_path", "str", "", "guard_path"),
    ]
    steps_decl = {
        "inputs": {"spectra": {"suffixes": [".mzML"], "required": True}},
        "build_guards": [
            {
                "when": {"guard_mode": "strict"},
                "missing_path": "guard_path",
                "error": "param",
                "message": "guard_path must exist in strict mode",
            },
        ],
        "steps": [
            {
                "when": {"has_input": "spectra"},
                "args": [
                    "binary",
                    "flag:--t=int:threads|4",
                    "opt:--m=str:mode",
                    "present:-start=int:start_scan",
                    "nonempty:--label=str:run_label",
                    "switch:--fast=fast_mode",
                    "bool_pair:-Score:true|-Score:false=?score_extended",
                    "value_flag:?fmt=tsv:-t,csv:-c",
                    "repeat_flag:--inc=param:includes",
                    "split_flag:--mod=,:fixed_mods",
                    "opt_list:--extra-in=extra_files",
                    "flag_or_input:--db=db_override:spectra",
                    "attach:-ParamFile=:nonempty:str:param_file",
                    "param:int:pos_arg",
                    "extra:extra_cmdline",
                    {"when": {"threshold": {"gt": 0}}, "args": ["const:--use-thresh"]},
                ],
            },
        ],
    }
    spec = _synthetic_steps_spec(params, steps_decl)
    argv_read, guard_read = _probe_steps_params(spec, steps_decl)
    expected_argv = {
        "threads", "mode", "start_scan", "run_label", "fast_mode", "score_extended",
        "fmt", "includes", "fixed_mods", "extra_files", "db_override", "param_file",
        "pos_arg", "extra_cmdline", "threshold",
    }
    assert argv_read == expected_argv
    assert guard_read == {"guard_mode", "guard_path"}


def test_steps_behavioral_probe_rejects_inert_when_and_arms_gated_groups() -> None:
    """A when selecting identical argv and an unread param fail; a gated param passes only once armed."""
    params = [
        ParamDef("real_threads", "int", 2, "real_threads"),
        ParamDef("inert_when", "bool", False, "inert_when"),
        ParamDef("gate", "str", "", "gate"),
        ParamDef("gated_flag", "bool", False, "gated_flag"),
        ParamDef("unused_param", "str", "", "unused_param"),
    ]
    steps_decl = {
        "inputs": {"spectra": {"suffixes": [".mzML"], "required": True}},
        "steps": [
            {
                "args": [
                    "binary",
                    "flag:--t=int:real_threads",
                    {"when": {"inert_when": True}, "args": ["const:--same"]},
                    {"when": {"inert_when": False}, "args": ["const:--same"]},
                    # gated_flag renders only once gate is non-blank: the probe must
                    # arm the group to see it.
                    {"when": {"gate": {"non_blank": True}},
                     "args": ["flag:--gate=str:gate", "switch:--gated=gated_flag"]},
                ],
            },
        ],
    }
    spec = _synthetic_steps_spec(params, steps_decl)
    argv_read, guard_read = _probe_steps_params(spec, steps_decl)
    assert argv_read == {"real_threads", "gate", "gated_flag"}
    assert guard_read == set()
    assert {"inert_when", "unused_param"}.isdisjoint(argv_read | guard_read)


def test_steps_probe_arms_a_group_gated_on_the_probed_param_itself() -> None:
    """An enum whose default is None and whose sentinel is the excluded value is still seen.

    The only group reading ``kind`` is guarded ``kind: {not_equals: none}``; the plain
    sentinel ("none") disarms it, so the probe must use the value the group asks for.
    """
    params = [
        ParamDef("kind", "enum", None, "kind", enum_values=("none", "alpha", "beta")),
        ParamDef("unused_enum", "enum", None, "unused_enum", enum_values=("none", "x")),
    ]
    steps_decl = {
        "inputs": {"spectra": {"suffixes": [".mzML"], "required": True}},
        "steps": [
            {
                "args": [
                    "binary",
                    {"when": {"kind": {"not_equals": "none"}}, "args": ["present:-k=str:kind"]},
                    {"when": {"unused_enum": {"not_equals": "none"}}, "args": ["const:--same"]},
                    {"when": {"unused_enum": "none"}, "args": ["const:--same"]},
                ],
            },
        ],
    }
    spec = _synthetic_steps_spec(params, steps_decl)
    assert _sentinel_for(spec.param_defs["kind"]) == "none"
    argv_read, guard_read = _probe_steps_params(spec, steps_decl)
    assert argv_read == {"kind"}
    assert guard_read == set()


def test_guard_probe_ignores_rejections_that_are_not_the_guard_message() -> None:
    """A rejection from anything other than the guard (e.g. generic validation) is not a guard read."""
    guard = {"when": {"mode": "strict"}, "error": "param", "message": "mode {mode} needs a reference"}
    steps_decl = {"build_guards": [guard]}
    pd = ParamDef("mode", "enum", "lenient", "mode", enum_values=("lenient", "strict"))

    def _spec_raising(message: str) -> ToolSpec:
        def build(params: dict, inputs: tuple, out: Path) -> list[str]:
            if params.get("mode") == "strict":
                raise ParamError(message)
            return ["tool"]
        return ToolSpec(
            name="synthetic-guard",  # type: ignore[arg-type]  # reason: synthetic tool outside ToolName
            default_binary="/bin/tool", version="1.0", supported_input_extensions=(".mzML",),
            param_defs={"mode": pd}, expected_output_patterns=("*.out",), build_command=build,
        )

    base = {"mode": "lenient"}
    unrelated = _spec_raising("mode: value 'strict' is not one of the allowed values")
    assert not _probe_guard_param(unrelated, base, (), "mode", steps_decl)
    tripped = _spec_raising("step 'x' [guard]: mode strict needs a reference")
    assert _probe_guard_param(tripped, base, (), "mode", steps_decl)
