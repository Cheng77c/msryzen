"""Pack wrapper script for TMT-Integrator 6.2.1.

Prepares `tmt-i_config.yml` (with derived subplex, label mass, optional keys,
and `extra_params` YAML-scalar overrides), backfills a `Probability` column
into real copies of any `psm.tsv` that only has `PeptideProphet Probability`,
and invokes `java -Xmx<ram>G -jar <jar> <config> <psm.tsv>...` using the
host-leased JVM heap passed via `MSRYZEN_HEAP_MB`.

`--validate` (run.validate, after approval and before the run) only checks that the
annotation file is a channel→sample map. Refusals follow the structured error
protocol: exit 2 with a last stderr line `{"error": {"type", "message"}}`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import script_io
import yaml

_OPTIONAL_CASTERS: tuple[tuple[str, Any], ...] = (
    ("medium_subplex", str),
    ("heavy_subplex", str),
    ("combined_protein", str),
    ("abn_type", int),
    ("min_resolution", int),
)


class WrapperError(ValueError):
    """User-facing refusal reported as InputError or ParamError."""

    def __init__(self, message: str, kind: str = "ParamError") -> None:
        super().__init__(message)
        self.kind = kind


def _annotation_looks_valid(path: Path) -> bool:
    """True when an annotation file has at least one `<channel> <sample>` row."""
    try:
        with path.open("rb") as fh:
            head = fh.read(4096).decode("utf-8", errors="replace")
    except OSError:
        return True
    for line in head.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(stripped.split()) >= 2:
            return True
    return False


def _default_label_mass(channel_num: int) -> float:
    """Isobaric label monoisotopic mass by plex size."""
    if channel_num in (4, 8):
        return 144.10207
    if channel_num in (16, 18, 35):
        return 304.20715
    return 229.16293


def _parse_extra_params(extra: Any) -> dict[str, str]:
    """Parse newline/semicolon-separated `key = value` entries, ignoring `#` comments."""
    text = str(extra or "").strip()
    if not text:
        return {}
    out: dict[str, str] = {}
    for raw in re.split(r"[\n;]+", text):
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        if "=" not in item:
            raise WrapperError(f"extra_params entry must be 'key = value', got: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise WrapperError(f"extra_params entry has an empty key: {item!r}")
        out[key] = value.strip()
    return out


def _unique_folder(base: str, index: int, taken: set[str]) -> str:
    folder = base if base and base not in (".", "..") else f"psm{index}"
    root = folder
    suffix = index
    while folder.casefold() in taken:
        folder = f"{root}_{suffix}"
        suffix += 1
    taken.add(folder.casefold())
    return folder


def _maybe_patch_psm(psm: Path, index: int, output_dir: Path, taken: set[str]) -> Path:
    try:
        lines = psm.read_text(encoding="utf-8").splitlines()
    except OSError:
        return psm
    header = lines[0].split("\t") if lines else []
    if "Probability" in header or "PeptideProphet Probability" not in header:
        return psm
    folder = _unique_folder(psm.parent.name, index, taken)
    src_idx = header.index("PeptideProphet Probability")
    patched = ["\t".join([*header, "Probability"])]
    for row in lines[1:]:
        cols = row.split("\t")
        val = cols[src_idx] if src_idx < len(cols) else ""
        patched.append(f"{row}\t{val}")
    return script_io.write_text_beneath(output_dir, f"{folder}/psm.tsv", "\n".join(patched) + "\n")


def _base_config(params: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    channel_num = int(params.get("channel_num", 10))
    ref_tag = str(params.get("ref_tag", "pool"))
    return {
        "add_Ref": int(params.get("add_Ref", -1)),
        "aggregation_method": int(params.get("aggregation_method", 0)),
        "allow_overlabel": bool(params.get("allow_overlabel", True)),
        "allow_unlabeled": bool(params.get("allow_unlabeled", False)),
        "best_psm": bool(params.get("best_psm", True)),
        "channel_num": channel_num,
        "glyco_qval": float(params.get("glyco_qval", -1)),
        "groupby": int(params.get("groupby", -1)),
        "log2transformed": bool(params.get("log2transformed", True)),
        "max_pep_prob_thres": float(params.get("max_pep_prob_thres", 0)),
        "min_ntt": int(params.get("min_ntt", 0)),
        "min_pep_prob": float(params.get("min_pep_prob", 0.9)),
        "min_percent": float(params.get("min_percent", 0.05)),
        "min_purity": float(params.get("min_purity", 0.5)),
        "min_site_prob": float(params.get("min_site_prob", -1)),
        "min_snr": float(params.get("min_snr", 0)),
        "mod_tag": str(params.get("mod_tag", "none")),
        "ms1_int": bool(params.get("ms1_int", True)),
        "outlier_removal": bool(params.get("outlier_removal", True)),
        "output": str(output_dir),
        "print_RefInt": bool(params.get("print_RefInt", False)),
        "prot_exclude": str(params.get("prot_exclude", "none")),
        "prot_norm": int(params.get("prot_norm", -1)),
        "psm_norm": bool(params.get("psm_norm", False)),
        "ref_tag": ref_tag,
        "unique_gene": int(params.get("unique_gene", 0)),
        "unique_pep": bool(params.get("unique_pep", False)),
        "use_glycan_composition": bool(params.get("use_glycan_composition", False)),
        "light_subplex": f"{channel_num}:{ref_tag}",
        "label_masses": float(params.get("label_masses") or _default_label_mass(channel_num)),
    }


def _build_config(params: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    try:
        section = _base_config(params, output_dir)
        for key, caster in _OPTIONAL_CASTERS:
            value = params.get(key)
            if value is not None and value != "":
                section[key] = caster(value)
    except (TypeError, ValueError) as exc:
        raise WrapperError(str(exc)) from exc
    for key, raw in _parse_extra_params(params.get("extra_params")).items():
        try:
            section[key] = yaml.safe_load(raw)
        except yaml.YAMLError:
            section[key] = raw
    return {"tmtintegrator": section}


def _resolve_heap_gb(params: dict[str, Any]) -> int:
    raw_mb = os.environ.get("MSRYZEN_HEAP_MB", "").strip()  # noqa: TID251  reason: wrapper script reads host-leased heap env
    if raw_mb:
        return max(1, (int(raw_mb) + 1023) // 1024)
    ram_gb = params.get("ram_gb")
    return max(1, int(ram_gb)) if ram_gb else 16


def _collect_psms(params: dict[str, Any], all_inputs: list[Path]) -> list[Path]:
    psm_tsvs = [p for p in all_inputs if p.name.lower() == "psm.tsv"]
    if not psm_tsvs:
        raise WrapperError("tmtintegrator requires at least one psm.tsv input", "InputError")
    if not str(params.get("annotation_file") or "").strip():
        raise WrapperError("tmtintegrator requires `annotation_file` param (TMT channel→sample map)", "InputError")
    return psm_tsvs


def _validate(ctx: dict[str, Any]) -> None:
    annotation = str((ctx.get("params") or {}).get("annotation_file") or "").strip()
    anno_path = Path(annotation)
    if annotation and anno_path.is_file() and not _annotation_looks_valid(anno_path):
        raise WrapperError(
            f"annotation_file '{anno_path.name}' is not a TMT-Integrator "
            "channel→sample map: expected whitespace-separated `<channel> "
            "<sample>` lines (e.g. `126 control`). A wrong-format file aborts "
            "TMT-Integrator with an index error at runtime.",
        )


def _prepare_invocation(ctx: dict[str, Any], psm_args: list[str]) -> list[str]:
    params = dict(ctx.get("params") or {})
    output_dir = Path(ctx["output_dir"])
    binary = str(ctx.get("binary") or "")
    launcher = str(ctx.get("launcher") or "").strip() or "java"

    psm_tsvs = _collect_psms(params, [Path(p) for p in psm_args])
    taken: set[str] = set()
    prepared_psms = [_maybe_patch_psm(p, idx, output_dir, taken) for idx, p in enumerate(psm_tsvs)]
    conf = _build_config(params, output_dir)

    config_path = script_io.write_text_beneath(
        output_dir, "tmt-i_config.yml", yaml.safe_dump(conf, sort_keys=False),
    )

    heap_gb = _resolve_heap_gb(params)
    return [launcher, f"-Xmx{heap_gb}G", "-jar", binary, str(config_path), *[str(p) for p in prepared_psms]]


def main(argv: list[str] | None = None) -> int:
    """Entry point for `--context <json>` and optional `--dry-run <json-out>`."""
    parser = argparse.ArgumentParser(description="TMT-Integrator pack wrapper")
    parser.add_argument("--context", required=True, help="JSON context file generated by wrapper executor")
    parser.add_argument("--dry-run", dest="dry_run", default=None, help="Write inner plan JSON and exit")
    parser.add_argument("--validate", action="store_true", help="Only check the annotation file, then exit")
    parser.add_argument("psms", nargs="*", help="psms inputs (run.args {inputs:psms}); only psm.tsv files are used")
    ns = parser.parse_args(argv)
    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        if ns.validate:
            _validate(ctx)
            return 0
        inner_argv = _prepare_invocation(ctx, ns.psms)
    except WrapperError as exc:
        print(json.dumps({"error": {"type": exc.kind, "message": str(exc)}}), file=sys.stderr)
        return 2
    except (TypeError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if ns.dry_run:
        payload = {"inner_argv": inner_argv, "kind": "list"}
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0
    return subprocess.run(inner_argv, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
