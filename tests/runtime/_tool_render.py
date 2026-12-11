"""Render what a tool is handed, without starting it (P2-Q4 fix round 2).

``render(tool, params)`` runs the tool's own ``build_command`` on dummy inputs and returns the
text the tool would receive: one ``ARG`` line per argv item (a multi-command tool contributes
every command, preparation steps included) and one ``FILE <name>`` line per line of the
parameter file the builder writes (MSFragger's ``fragger.params``, PTM-Shepherd's config, the
TMT-Integrator YAML, ...). Nothing is started; files are written only under ``work``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from topdown_agent.service import hookkit, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.stepplan import StepPlan

#: Builders that write a parameter file only outside the preview: run them for real into ``work``.
WRITES_FILES = {"msfragger-closed": ("fragger.params",), "ptmshepherd": ("ptmshepherd_config.txt",),
                "tmtintegrator": ("tmt-i_config.yml",), "msbooster": ("msbooster_params.txt",),
                "diaumpire": ("diaumpire_se.params",)}

#: Dummy inputs per tool, by file name (the builders pick inputs by name and suffix).
INPUTS: dict[str, tuple[str, ...]] = {
    "msconvert": ("a.raw",),
    "msfragger-closed": ("a.mzML",),
    "percolator": ("a.pin",),
    "peptideprophet": ("a.pepXML", "db.fasta"),
    "philosopher-report": ("a.pepXML", "db.fasta"),
    "philosopher-database": ("db.fasta",),
    "ionquant": ("psm.tsv", "a.mzML"),
    "flashdeconv": ("a.mzML",),
    "toppic": ("a_ms2.msalign", "db.fasta"),
    "pbfgen": ("a.raw",),
    "promex": ("a.pbf",),
    "mspathfindert": ("a.pbf", "db.fasta"),
    "topfd": ("a.mzML",),
    "percolator-to-pepxml": ("a.pin", "a.pepXML", "a.mzML", "target_psms.tsv", "decoy_psms.tsv"),
    "tmtintegrator": ("psm.tsv",),
    "easypqp": ("interact.pep.xml", "a.mzML", "psm.tsv"),
    "diann": ("a.mzML",),
    "ptmshepherd": ("psm.tsv", "a.mzML"),
    "msbooster": ("a.mzML", "a.pin", "fragger.params"),
    "diaumpire": ("a.mzML",),
}
#: Parameters the runtime adds, never the user: given to every render.
RUNTIME = {"binary_path": "/bin/true", "run_id": "probe"}
#: Parameters a binding supplies in a real run (an upstream product or an annotation file).
BOUND = {"diann": {"library_path": "<box>/in/lib.tsv"}, "tmtintegrator": {"annotation_file": "<box>/in/annot.tsv"}}


#: Pure render output cache keyed by ``(tool, canonical_params_json)`` since ``<box>`` is normalized.
_RENDER_CACHE: dict[tuple[str, str], list[str]] = {}


def _render_wrapper(spec: Any, run: dict[str, Any], ins: tuple[Path, ...], out: Path) -> list[str]:
    """Expand a wrapper pack via ``dry_run`` into ``ARG`` and ``FILE`` lines."""
    res = wrapper_exec.dry_run(spec, run, ins, out)
    argv = (
        [part for step in res.steps if step.get("run") for part in (*step["run"], "&&")]
        if res.steps
        else list(res.inner_argv)
    )
    lines = _pair_flags([str(part) for part in argv])
    for rel, body in sorted(res.files.items()):
        if body == "<dir>" or body.startswith("-> "):
            continue
        lines += [f"FILE {rel}: {l}" for l in body.splitlines() if l.strip()]
    return lines


def render(tool: str, params: dict[str, Any], work: Path) -> list[str]:
    cache_key = (tool, json.dumps(params, sort_keys=True, default=str))
    cached = _RENDER_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    spec = TOOL_SPECS[tool]
    box = work / tool
    shutil.rmtree(box, ignore_errors=True)
    box.mkdir(parents=True)
    ins = []
    for name in INPUTS[tool]:
        p = box / "in" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("x")
        ins.append(p)
    out = box / "out"
    out.mkdir()
    bound = {k: v.replace("<box>", str(box)) for k, v in BOUND.get(tool, {}).items()}
    for v in bound.values():
        Path(v).parent.mkdir(exist_ok=True)
        Path(v).write_text("x")
    run = {**RUNTIME, **params, **bound}
    if tool == "msfragger-closed":
        db = box / "in" / "db.fasta"
        db.write_text(">p\nAAA\n")
        run.setdefault("database_path", str(db))
    if toolsandbox.is_wrapper_pack(spec):
        lines = _render_wrapper(spec, dict(run), tuple(ins), out)
        rendered = [l.replace(str(box), "<box>") for l in lines]
        _RENDER_CACHE[cache_key] = rendered
        return list(rendered)
    lines: list[str] = []
    if tool in WRITES_FILES:
        cmd = spec.build_command(dict(run), tuple(ins), out)
    else:
        with hookkit.preview():
            cmd = spec.build_command(dict(run), tuple(ins), out)
    if isinstance(cmd, StepPlan):
        cmd = [part for step in cmd.steps for part in (*getattr(step, "argv", ()), "&&")]
    lines += _pair_flags([str(part) for part in cmd])
    for name in WRITES_FILES.get(tool, ()):
        f = out / name
        if f.is_file():
            lines += [f"FILE {name}: {l}" for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    rendered = [l.replace(str(box), "<box>") for l in lines]
    _RENDER_CACHE[cache_key] = rendered
    return list(rendered)


def _pair_flags(argv: list[str]) -> list[str]:
    """``ARG`` lines, a flag and its value on one line (``ARG --threads 4``), so a changed value
    shows up on the line of the flag it belongs to."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("-") and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            out.append(f"ARG {a} {argv[i + 1]}")
            i += 2
        else:
            out.append(f"ARG {a}")
            i += 1
    return out


# ── which parameter renders which key of a tool's parameter file ───────────────────────────────

#: The tools whose ``extra_params`` writes keys of the parameter file, and the settings under
#: which parameters that are switched off by default (glyco, diagmine, TMT, ...) render.
PROFILES: dict[str, list[dict[str, Any]]] = {
    "msfragger-closed": [{}, {"precursor_mass_lower_da": -100.0, "precursor_mass_upper_da": 200.0,
                              "tmt_label_mass": 229.1629}],
    "ptmshepherd": [{}, {"glyco_mode": True, "run_diagmine_mode": True}],
    "tmtintegrator": [{}], "msbooster": [{}], "diaumpire": [{}],
}
_NOT_PROBED = ("extra_params", "fixed_mods")


def alternative(pdef: Any, value: Any, from_unset: bool = False) -> Any:
    """Another value of the parameter, to see what it changes (``None`` when there is none).
    ``from_unset``: a parameter with no default is given a value of its type."""
    if value is None and from_unset and not pdef.enum_values:
        return {"float": 7.0, "int": 5, "bool": True, "str": "zz"}.get(pdef.type)
    if pdef.enum_values:
        rest = [c for c in pdef.enum_values if c != value]
        return rest[0] if rest else None
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 3
    if isinstance(value, float):
        return value + 1.5
    if isinstance(value, (list, tuple)):
        return list(value) + ["9"]
    if value in (None, ""):
        return "zz" if pdef.type == "str" else None
    return f"{value}zz" if isinstance(value, str) else None


def file_keys(lines: list[str]) -> dict[str, str]:
    """``key -> value`` of the parameter file lines of a render (``key = value`` or ``key: value``)."""
    out: dict[str, str] = {}
    for line in lines:
        if not line.startswith("FILE"):
            continue
        body = line.split(": ", 1)[1]
        for sep in ("=", ":"):
            if sep in body:
                k, v = body.split(sep, 1)
                out[k.strip()] = v.strip()
                break
    return out


def defaults_of(tool: str) -> dict[str, Any]:
    base = {k: pd.default for k, pd in TOOL_SPECS[tool].param_defs.items() if pd.default is not None}
    if tool == "msfragger-closed":
        base["database_path"] = "/db.fasta"
    if tool == "tmtintegrator":
        base["annotation_file"] = "x"
    return base


def influence(tool: str, work: Path) -> dict[str, set[str]]:
    """``file key -> declared parameters whose value changes it``, found by rendering the tool's
    parameter file with each declared parameter changed in turn (under every profile)."""
    spec = TOOL_SPECS[tool]
    out: dict[str, set[str]] = {}
    for profile in PROFILES[tool]:
        base_p = {**defaults_of(tool), **profile}
        before = file_keys(render(tool, base_p, work))
        for name, pdef in spec.param_defs.items():
            if name in _NOT_PROBED:
                continue
            alt = alternative(pdef, base_p.get(name), from_unset=True)
            if alt is None:
                continue
            try:
                after = file_keys(render(tool, {**base_p, name: alt}, work))
            except Exception:  # noqa: BLE001 - this value is not one the builder takes
                continue
            for key in set(before) | set(after):
                if before.get(key) != after.get(key):
                    out.setdefault(key, set()).add(name)
    return out


def classify_extra_keys(tool: str, work: Path) -> tuple[dict[str, str], set[str]]:
    """``(aliases, conflicts)`` for the file keys that are not the name of a declared parameter:
    an alias is a key rendered by exactly one parameter, which renders nothing else (the value
    of that parameter and of the key are one thing); every other key a parameter renders is a
    conflict (it is derived from, or shared by, several, so no parameter value can stand for it)."""
    defs = TOOL_SPECS[tool].param_defs
    inf = influence(tool, work)
    keys_of: dict[str, set[str]] = {}
    for key, params in inf.items():
        for p in params:
            keys_of.setdefault(p, set()).add(key)
    aliases: dict[str, str] = {}
    conflicts: set[str] = set()
    for key, params in inf.items():
        if key in defs:
            continue
        (only,) = params if len(params) == 1 else (None,)
        if only is not None and keys_of[only] == {key}:
            aliases[key] = only
        else:
            conflicts.add(key)
    return aliases, conflicts


# ── does the effective value of a key show up in what the tool is handed? ─────────────────────

#: Settings under which a parameter that is switched off by default reaches the tool.
ENABLE: dict[tuple[str, str], dict[str, Any]] = {
    **{("percolator", k): {"picked_protein_fasta": "/p.fa"}
       for k in ("decoy_prefix", "protein_enzyme", "protein_report_duplicates", "protein_report_fragments")},
    ("percolator", "static_weights"): {"init_weights": "/w"},
    ("msfragger-closed", "tmt_kside_variable"): {"tmt_label_mass": 229.1629},
    ("ionquant", "isotype"): {"perform_isoquant": True},
    ("ionquant", "isolevel"): {"perform_isoquant": True},
    ("ionquant", "annotation_file"): {"perform_isoquant": True},
    ("ionquant", "label_formula"): {"medium_labels": "1:2"},
    ("easypqp", "decoy_prefix"): {"convert_from_psm": True},
    ("easypqp", "max_glycan_q"): {"convert_from_psm": True},
    ("peptideprophet", "output_prefix"): {"combine": True},
    **{("ptmshepherd", k): {"run_diagmine_mode": True} for k in (
        "diagmine_minPeps", "diagmine_minIonsPerSpec", "diagmine_diagMinFoldChange",
        "diagmine_diagMinSpecDiff", "diagmine_fragMinFoldChange", "diagmine_fragMinSpecDiff",
        "diagmine_fragMinPropensity", "diagmine_pepMinFoldChange", "diagmine_pepMinSpecDiff")},
}

MATCH, UNSET, DEFAULT_OMITTED = "match", "unset", "omitted_equals_default"
OK = (MATCH, UNSET, DEFAULT_OMITTED)


def _diff(a: list[str], b: list[str]) -> tuple[list[str], list[str]]:
    import difflib
    only_a: list[str] = []
    only_b: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            only_a += a[i1:i2]
            only_b += b[j1:j2]
    return only_a, only_b


def _numbers(text: str) -> list[float]:
    import re
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+\.?\d*(?:[eE][-+]?\d+)?", text.replace("--", " "))]


def _tokens(text: Any) -> set[str]:
    import re
    return {t.lstrip("-") for t in re.split(r"[\s/;,\[\]'\"=:]+", str(text)) if t.lstrip("-")}


def shows(lines: list[str], value: Any) -> bool:
    """Whether one of ``lines`` carries ``value``: a number as the same number, a list with all
    its items, text with all its words (a builder may join with ``/`` what the parameter
    separates with spaces); a yes/no is carried by anything."""
    for line in lines:
        if isinstance(value, bool):
            return True
        if isinstance(value, (int, float)):
            if any(abs(abs(n) - abs(float(value))) < 1e-9 for n in _numbers(line)):
                return True
        elif isinstance(value, (list, tuple)):
            if all(_tokens(v) <= _tokens(line) for v in value):
                return True
        elif isinstance(value, str) and _tokens(value) <= _tokens(line):
            return True
    return False


def shows_entries(lines: list[str], value: Any) -> bool:
    """``;``-separated entries (``variable_mods``), each on a line of its own."""
    entries = [e for e in str(value).split(";") if e.strip()]
    return bool(entries) and all(any(_tokens(e) <= _tokens(line) for line in lines) for e in entries)


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return list(a) == list(b)
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def verdict(tool: str, handed: dict[str, Any], key: str, claimed: Any, work: Path) -> str:
    """Whether ``claimed``, what the record says ``key`` is, is what the tool is handed.

    ``handed`` is the parameters the runner gives the tool. The tool's render is taken twice,
    once as it is and once with ``key`` changed. ``match``: the lines that differ carry the
    claimed value (a flag's presence for a yes/no); ``unset``: the claim is empty and the key still
    changes what the tool is handed; ``omitted_equals_default``: the builder leaves the argument
    out at the tool's own default, which is the claim; anything else is the name of what went
    wrong (``MISMATCH``: the tool is handed something else, ``NOEFFECT``: the key changes nothing,
    ``NOALT``/``ALTERR``: no other value to compare with)."""
    spec = TOOL_SPECS[tool]
    pdef = spec.param_defs[key]
    params = {**handed, **ENABLE.get((tool, key), {})}
    if not _same_value(params.get(key), claimed):
        return f"MISMATCH handed {params.get(key)!r}, record says {claimed!r}"
    alt = alternative(pdef, params.get(key))
    if alt is None or alt == params.get(key):
        return "NOALT"
    try:
        before = render(tool, params, work)
        after = render(tool, {**params, key: alt}, work)
    except Exception:  # noqa: BLE001
        return "ALTERR"
    if before == after:
        return "NOEFFECT"
    only_before, only_after = _diff(before, after)
    if isinstance(claimed, bool):
        return MATCH
    if claimed in (None, "") or (isinstance(claimed, (list, tuple)) and not claimed):
        return UNSET
    if shows(only_before, claimed):
        return MATCH
    if not only_before and only_after and shows(before, claimed):     # a list the builder appends to
        return MATCH
    if isinstance(claimed, str) and shows_entries(before, claimed):
        return MATCH
    if pdef.default == claimed and only_after:
        return DEFAULT_OMITTED
    return f"MISMATCH {claimed!r} not in {only_before[:2]}"
