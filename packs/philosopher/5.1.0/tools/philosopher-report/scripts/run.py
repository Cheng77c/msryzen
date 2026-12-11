"""Wrapper script for philosopher-report (run.form: wrapper).

Initializes the Philosopher workspace, relinks non-ASCII FASTA paths, annotates
the database, stages multi-pepXML or per-experiment directories without mutating
upstream inputs, and runs database/proteinprophet/filter/report steps.

Supports ``--dry-run <json-out>`` to write the structured step plan JSON without
creating directories, creating links, or spawning inner subprocesses.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import script_io

_NONEMPTY_FILE = Path(__file__).resolve().parents[1] / "resources" / "nonempty_file.py"
_EXPERIMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,+-]*")
_GLOB_CHARS = frozenset("*?[")
_KEY_BOUNDARY = frozenset("._-")
_REFUSAL_EXIT = 2

_OPTIONAL_FILTER_NUMS: tuple[tuple[str, str, type], ...] = (
    ("pep_prob", "--pepProb", float),
    ("prot_prob", "--protProb", float),
    ("min_pep_len", "--minPepLen", int),
    ("peptide_weight", "--weight", float),
)

_OPTIONAL_FILTER_BOOLS: tuple[tuple[str, str], ...] = (
    ("two_dimensional", "--2d"),
    ("group_filter", "--group"),
    ("map_mods", "--mapmods"),
    ("print_models", "--models"),
    ("delta_mass_stratify", "--delta"),
)

_REPORT_BOOL_FLAGS: tuple[tuple[str, str], ...] = (
    ("report_decoys", "--decoys"),
    ("report_msstats", "--msstats"),
    ("remove_contam", "--removecontam"),
    ("report_mzid", "--mzid"),
    ("report_ionmobility", "--ionmobility"),
    ("report_prefix", "--prefix"),
)


class InputError(ValueError):
    """The inputs cannot be run as given."""


class ParamError(ValueError):
    """A parameter value cannot be rendered."""


@dataclass(frozen=True, slots=True)
class _ExperimentCtx:
    binary: str
    output_dir: Path
    fasta: Path
    decoy_tag: str
    filter_argv: list[str]
    report_argv: list[str]


def _has_key_prefix(name: str, key: str) -> bool:
    return name.startswith(key) and (len(name) == len(key) or name[len(key)] in _KEY_BOUNDARY)


def _pepxml_run(path: Path) -> str:
    name = path.name
    for suffix in (".mod.pep.xml", ".pep.xml", ".pepxml"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return re.sub(r"_rank\d+$", "", name.removeprefix("interact-"))


def _experiment_of(run: str, rules: list[tuple[str, str]]) -> tuple[str, str | None] | None:
    low = run.casefold()
    for name, pattern in rules:
        if fnmatchcase(low, pattern.casefold()):
            return name or run, None
    best: tuple[int, str, str] | None = None
    for name, pattern in rules:
        key = pattern.casefold()
        if (
            not _GLOB_CHARS.intersection(key)
            and _has_key_prefix(low, key)
            and (best is None or len(key) > best[0])
        ):
            best = (len(key), name or run, pattern)
    return (best[1], best[2]) if best else None


def _parse_experiment_rules(entries: Any) -> list[tuple[str, str]]:
    rules: list[tuple[str, str]] = []
    for entry in entries:
        name, sep, pattern = str(entry).partition("=")
        name, pattern = (name.strip(), pattern.strip()) if sep else ("", name.strip())
        if not pattern or (sep and not _EXPERIMENT_NAME.fullmatch(name)):
            raise InputError(
                f"philosopher-report experiments entry {entry!r}: expected "
                "'<experiment>=<run glob>' or '<run glob>'; an experiment name is "
                "letters, digits and _ . , + -"
            )
        rules.append((name, pattern))
    return rules


def _group_experiments(
    pepxmls: list[Path],
    entries: Any,
    notes: list[str],
) -> dict[str, list[Path]] | None:
    if not entries:
        return None
    rules = _parse_experiment_rules(entries)
    groups: dict[str, list[Path]] = {}
    unmatched: list[str] = []
    for pep in pepxmls:
        run = _pepxml_run(pep)
        got = _experiment_of(run, rules)
        if got is None:
            unmatched.append(run)
            continue
        groups.setdefault(got[0], []).append(pep)
        if got[1] is not None:
            notes.append(f"{run} -> {got[0]} (matched by prefix of entry {got[1]!r})")
    if unmatched:
        combined = (
            " Only one pepXML arrived: the upstream peptideprophet step ran with "
            "combine=true, which merges every run into one file. Set combine=false "
            "on that step so each run keeps its own interact-<run>.pep.xml."
            if len(pepxmls) == 1 and len(rules) > 1
            else ""
        )
        raise InputError(
            f"philosopher-report experiments: no entry matches run(s) "
            f"{sorted(set(unmatched))}; entries are {list(entries)}.{combined}"
        )
    return groups


def _ascii_database(fasta: Path, output_dir: Path, prepare: list[dict[str, Any]]) -> Path:
    """Link non-ASCII FASTA paths under an ASCII name inside ``output_dir`` so Philosopher opens them."""
    if str(fasta).isascii():
        return fasta
    staged = output_dir / (fasta.name if fasta.name.isascii() else "database" + fasta.suffix)
    prepare.append({"link": str(staged), "to": str(fasta)})
    return staged


def _select_inputs(raw_inputs: list[str]) -> tuple[list[Path], Path]:
    paths = [Path(item) for item in raw_inputs]
    pepxmls = [p for p in paths if p.name.lower().endswith((".pepxml", ".pep.xml"))]
    fastas = [p for p in paths if p.suffix.lower() in (".fas", ".fasta", ".fa")]
    if not pepxmls:
        raise InputError("philosopher-report requires an interact-*.pep.xml input")
    if not fastas:
        raise InputError("philosopher-report requires a decoy fasta input")
    return sorted(pepxmls, key=lambda p: p.name), fastas[0]


def _build_proteinprophet_argv(binary: str, pepxmls: list[Path], params: Mapping[str, Any]) -> list[str]:
    argv = [
        binary,
        "proteinprophet",
        "--maxppmdiff",
        str(int(params.get("inference_max_ppm_diff", 2000000))),
    ]
    min_prob = params.get("inference_min_prob")
    if min_prob is not None:
        argv += ["--minprob", f"{float(min_prob)}"]
    argv += ["--output", "combined", *(str(p) for p in pepxmls)]
    return argv


def _build_filter_argv(
    binary: str,
    filter_target: str,
    decoy_tag: str,
    params: Mapping[str, Any],
    output_dir: Path,
) -> list[str]:
    inference = params.get("inference", True)
    argv: list[str] = [
        binary,
        "filter",
        "--pepxml",
        filter_target,
        "--tag",
        decoy_tag,
        "--psm",
        f"{float(params.get('psm_fdr', 0.01))}",
        "--pep",
        f"{float(params.get('peptide_fdr', 0.01))}",
        "--ion",
        f"{float(params.get('ion_fdr', 0.01))}",
    ]
    if inference:
        argv += [
            "--prot",
            f"{float(params.get('protein_fdr', 0.01))}",
            "--protxml",
            str(output_dir / "combined.prot.xml"),
        ]
        if params.get("razor", True):
            argv.append("--razor")
    if params.get("picked", False):
        argv.append("--picked")
    if inference and params.get("sequential", False):
        argv.append("--sequential")
    for key, flag, caster in _OPTIONAL_FILTER_NUMS:
        value = params.get(key)
        if value is not None:
            argv += [flag, str(caster(value))]
    for key, flag in _OPTIONAL_FILTER_BOOLS:
        if params.get(key, False):
            argv.append(flag)
    if filter_mods := str(params.get("filter_mods") or "").strip():
        argv += ["--mods", filter_mods]
    return argv


def _build_report_argv(binary: str, params: Mapping[str, Any]) -> list[str]:
    argv = [binary, "report"]
    for key, flag in _REPORT_BOOL_FLAGS:
        if params.get(key, False):
            argv.append(flag)
    return argv


def _experiment_stage(
    ectx: _ExperimentCtx,
    experiment: str,
    members: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    exp_dir = ectx.output_dir / experiment
    pep_dir = exp_dir / "pepxml"
    local: list[dict[str, Any]] = [
        {"mkdir": str(exp_dir)},
        {"mkdir": str(pep_dir)},
        *({"link": str(pep_dir / pep.name), "to": str(pep)} for pep in members),
    ]
    exp_filter = list(ectx.filter_argv)
    exp_filter[exp_filter.index("--pepxml") + 1] = str(pep_dir)
    commands = (
        [ectx.binary, "workspace", "--init", "--nocheck"],
        [ectx.binary, "database", "--annotate", str(ectx.fasta), "--prefix", ectx.decoy_tag],
        exp_filter,
        ectx.report_argv,
        [sys.executable, str(_NONEMPTY_FILE), "psm.tsv"],
    )
    return local, [{"run": argv, "cwd": str(exp_dir)} for argv in commands]


def _stage_filter_target(
    pepxmls: list[Path],
    groups: dict[str, list[Path]] | None,
    output_dir: Path,
    prepare: list[dict[str, Any]],
) -> str:
    if groups is not None:
        return ""
    if len(pepxmls) == 1:
        return str(pepxmls[0])
    staged = output_dir / "pepxml"
    prepare.append({"mkdir": str(staged)})
    prepare.extend({"link": str(staged / p.name), "to": str(p)} for p in pepxmls)
    return str(staged)


def build_plan(ctx: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build the ordered Philosopher report step list from wrapper context."""
    params = dict(ctx.get("params") or {})
    output_dir = Path(str(ctx["output_dir"]))
    binary = str(ctx.get("binary") or "")
    pepxmls, fasta = _select_inputs(list(ctx.get("all_inputs") or ()))
    decoy_tag = str(params.get("decoy_prefix", "rev_"))

    prepare: list[dict[str, Any]] = [
        {"run": [binary, "workspace", "--init", "--nocheck"], "cwd": str(output_dir), "prepare": True},
    ]
    fasta = _ascii_database(fasta, output_dir, prepare)
    prepare.append({
        "run": [binary, "database", "--annotate", str(fasta), "--prefix", decoy_tag],
        "cwd": str(output_dir),
        "prepare": True,
    })

    prefix_notes: list[str] = []
    groups = _group_experiments(pepxmls, params.get("experiments"), prefix_notes)
    if prefix_notes:
        text = "philosopher-report: runs assigned to an experiment by name prefix only: " + "; ".join(prefix_notes)
        prepare.append({
            "run": [sys.executable, "-c", "import sys; print(sys.argv[1])", text],
            "cwd": str(output_dir),
            "prepare": True,
        })

    filter_target = _stage_filter_target(pepxmls, groups, output_dir, prepare)
    db_argv = [binary, "database", "--custom", str(fasta), "--prefix", decoy_tag, "--nodecoys"]
    try:
        filter_argv = _build_filter_argv(binary, filter_target, decoy_tag, params, output_dir)
        inference = params.get("inference", True)
        protprophet_argv = _build_proteinprophet_argv(binary, pepxmls, params) if inference else None
    except TypeError as exc:
        # Null numeric parameters map to ParamError under the structured wrapper protocol.
        raise ParamError(str(exc)) from exc
    report_argv = _build_report_argv(binary, params)

    stages = [db_argv]
    if protprophet_argv is not None:
        stages.append(protprophet_argv)
    if groups is None:
        stages += [filter_argv, report_argv]
    runs: list[dict[str, Any]] = [{"run": argv} for argv in stages]

    if groups is not None:
        ectx = _ExperimentCtx(binary, output_dir, fasta, decoy_tag, filter_argv, report_argv)
        for experiment, members in groups.items():
            local, exp_runs = _experiment_stage(ectx, experiment, members)
            prepare.extend(local)
            runs.extend(exp_runs)
    return [*prepare, *runs]


def _rel_beneath(output_dir: Path, target: Path) -> str:
    try:
        rel = target.relative_to(output_dir)
    except ValueError as exc:
        raise script_io.BeneathIOError(f"path escapes output_dir: {target}") from exc
    return "." if str(rel) == "." else rel.as_posix()


def _materialize_link(src: Path, dst: Path, output_dir: Path) -> None:
    rel = _rel_beneath(output_dir, dst)
    rel_parent = Path(rel).parent
    parent_rel = "." if str(rel_parent) == "." else rel_parent.as_posix()
    parent_dir = script_io.ensure_dir_beneath(output_dir, parent_rel)
    if os.path.lexists(parent_dir / dst.name):
        return
    # Always copy as a regular file beneath output_dir via script_io: wrapper-created
    # symlinks targeting inputs outside output_dir are unledgered and refused post-run,
    # while hardlinks would violate input immutability (I01).
    script_io.copy_file_beneath(src, output_dir, rel, follow_src=True, preserve_stat=True, replace_symlink=False)


def _execute_steps(steps: list[dict[str, Any]], output_dir: Path) -> int:
    script_io.ensure_dir_beneath(output_dir)
    for entry in steps:
        if "mkdir" in entry:
            script_io.ensure_dir_beneath(output_dir, _rel_beneath(output_dir, Path(str(entry["mkdir"]))))
            continue
        if "link" in entry:
            _materialize_link(Path(str(entry["to"])), Path(str(entry["link"])), output_dir)
            continue
        argv = [str(tok) for tok in entry["run"]]
        cwd = str(entry.get("cwd") or output_dir)
        proc = subprocess.run(argv, cwd=cwd, check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


def main(cli_args: list[str] | None = None) -> int:
    """Entry point invoked by the platform wrapper executor."""
    parser = argparse.ArgumentParser(description="Philosopher report wrapper script")
    parser.add_argument("--context", required=True, help="Path to wrapper context JSON")
    parser.add_argument("--dry-run", dest="dry_run", default=None, help="Write dry-run plan JSON")
    ns = parser.parse_args(cli_args)

    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        steps = build_plan(ctx)
    except (InputError, ParamError) as exc:
        payload = {"error": {"type": type(exc).__name__, "message": str(exc)}}
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return _REFUSAL_EXIT
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if ns.dry_run:
        dry_payload = {"kind": "plan", "steps": steps, "env": {}}
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(
            dry_p.parent,
            dry_p.name,
            json.dumps(dry_payload, sort_keys=True, ensure_ascii=False),
        )
        return 0
    return _execute_steps(steps, Path(str(ctx["output_dir"])))


if __name__ == "__main__":
    raise SystemExit(main())
