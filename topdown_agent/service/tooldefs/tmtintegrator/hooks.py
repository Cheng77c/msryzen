"""Hooks of the builtin tool tmtintegrator (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import parse_extra_params as _parse_extra_params
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.hookkit import read_head as _read_head
from topdown_agent.service.models import InputError, ParamError, ToolProgress
from topdown_agent.service.specs import _jvm_ram
from topdown_agent.service.tooldefs.graph import GraphView, Issue, StepView


def _annotation_looks_valid(path: Path) -> bool:
    """True if a TMT/iTRAQ annotation has at least one `<channel> <sample>`
    row (≥2 whitespace-separated fields). Rejects an empty or single-column
    file that would otherwise abort TMT-Integrator with an index error at run."""
    try:
        head = _read_head(path, 4096)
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
    """Isobaric label monoisotopic mass by plex size.
    iTRAQ-4/8 → 144.10207; TMT 6/10/11 → 229.16293; TMTpro 16/18/35 → 304.20715.

    iTRAQ4plex is 144.102063 (Unimod); FragPipe's iTRAQ4.workflow pins the
    static K / peptide-N-term mod at 144.10207. We used to return 144.10253,
    which is ~0.5 mDa off and shifts every labelled precursor."""
    if channel_num in (4, 8):
        return 144.10207
    if channel_num in (16, 18, 35):
        return 304.20715
    return 229.16293


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it writes tmt-i_config.yml with derived keys, copies psm.tsv in with a backfilled Probability
    column and sizes -Xmx from free memory; it runs `java -Xmx<ram>G -jar <jar> <config> <psm.tsv>...`."""
    import yaml as _yaml

    binary = str(params.get("binary_path")
                 or roots.resolve_ref_or_placeholder("fragpipe", "tmt-integrator/TMT-Integrator-6.2.1.jar"))
    # Only psm.tsv — philosopher-report also emits peptide/protein/ion.tsv and
    # the DAG forwards all of them; TMT-Integrator treats every input as a PSM
    # file and crashes on the non-psm ones (missing expected columns).
    psm_tsvs = [p for p in inputs if p.name.lower() == "psm.tsv"]
    if not psm_tsvs:
        raise InputError("tmtintegrator requires at least one psm.tsv input")
    annotation = str(params.get("annotation_file") or "").strip()
    if not annotation:
        raise InputError("tmtintegrator requires `annotation_file` param (TMT channel→sample map)")

    # TMT-Integrator requires a "Probability" column. Philosopher writes that
    # header only for the PeptideProphet path; our percolator chain emits
    # "PeptideProphet Probability" instead. Backfill an identical "Probability"
    # column so TMT-Integrator's column lookup resolves. The psm.tsv is the
    # upstream philosopher-report's product, so it is never edited: a patched
    # REAL copy (not a link — a link would be edited through) goes under this
    # node's directory, in a folder named like the original's (TMT-Integrator
    # names the experiment after it), and the tool is handed the copy. Skipped
    # during validation preview: nothing is written, the argv names the copy.
    patched_psms: list[Path] = []
    taken: set[str] = set()
    for i, psm in enumerate(psm_tsvs):
        try:
            lines = psm.read_text(encoding="utf-8").splitlines()
        except OSError:
            patched_psms.append(psm)
            continue
        header = lines[0].split("\t") if lines else []
        needs_patch = "Probability" not in header and "PeptideProphet Probability" in header
        if not needs_patch:
            patched_psms.append(psm)
            continue
        folder = psm.parent.name or f"psm{i}"
        base_folder, n = folder, i
        while folder.casefold() in taken:
            folder = f"{base_folder}_{n}"
            n += 1
        taken.add(folder.casefold())
        copy = output_dir / folder / "psm.tsv"
        patched_psms.append(copy)
        if _previewing() or not output_dir.exists():
            continue
        from topdown_agent.service import beneath_io
        beneath_io.ensure_root_dir(output_dir)
        beneath_io.mkdir_p(output_dir, folder)
        if not needs_patch:
            if not (copy.exists() and not copy.is_symlink() and os.path.samefile(psm, copy)):
                beneath_io.copy_into_beneath(psm, output_dir, f"{folder}/psm.tsv", follow_src=True, mode=None)
            continue
        src_idx = header.index("PeptideProphet Probability")
        patched = ["\t".join(header + ["Probability"])]
        for row in lines[1:]:
            cols = row.split("\t")
            val = cols[src_idx] if src_idx < len(cols) else ""
            patched.append(row + "\t" + val)
        beneath_io.write_text_atomic(output_dir, f"{folder}/psm.tsv", "\n".join(patched) + "\n", mkdir_parents=False)
    psm_tsvs = patched_psms

    # The default YAML's keys (FragPipe's tmt-i_param_default.yml) drive
    # TMT-Integrator's parser; we mirror those exactly.
    conf = {
        "tmtintegrator": {
            "add_Ref":            int(params.get("add_Ref", -1)),
            "aggregation_method": int(params.get("aggregation_method", 0)),
            "allow_overlabel":    bool(params.get("allow_overlabel", True)),
            "allow_unlabeled":    bool(params.get("allow_unlabeled", False)),
            "best_psm":           bool(params.get("best_psm", True)),
            "channel_num":        int(params.get("channel_num", 10)),
            "glyco_qval":         float(params.get("glyco_qval", -1)),
            "groupby":            int(params.get("groupby", -1)),
            "log2transformed":    bool(params.get("log2transformed", True)),
            "max_pep_prob_thres": float(params.get("max_pep_prob_thres", 0)),
            "min_ntt":            int(params.get("min_ntt", 0)),
            "min_pep_prob":       float(params.get("min_pep_prob", 0.9)),
            "min_percent":        float(params.get("min_percent", 0.05)),
            "min_purity":         float(params.get("min_purity", 0.5)),
            "min_site_prob":      float(params.get("min_site_prob", -1)),
            "min_snr":            float(params.get("min_snr", 0)),
            "mod_tag":            str(params.get("mod_tag", "none")),
            "ms1_int":            bool(params.get("ms1_int", True)),
            "outlier_removal":    bool(params.get("outlier_removal", True)),
            "output":             str(output_dir),
            "print_RefInt":       bool(params.get("print_RefInt", False)),
            "prot_exclude":       str(params.get("prot_exclude", "none")),
            "prot_norm":          int(params.get("prot_norm", -1)),
            "psm_norm":           bool(params.get("psm_norm", False)),
            "ref_tag":            str(params.get("ref_tag", "pool")),
            "unique_gene":        int(params.get("unique_gene", 0)),
            "unique_pep":         bool(params.get("unique_pep", False)),
            "use_glycan_composition": bool(params.get("use_glycan_composition", False)),
            # NOTE: no `annotation` key here. TMT-Integrator 6.2.1 has no such
            # config key anywhere in its jar — we used to write one and it was
            # silently ignored. The channel→sample mapping reaches the reports
            # through the UPSTREAM IonQuant step (`--annotation <psm.tsv>=<file>`),
            # which writes the labelled columns into psm.tsv; `annotation_file`
            # stays a required param here so a TMT DAG cannot be assembled
            # without the file that the upstream step needs.
            # TMT-Integrator 6.2.x requires a subplex definition (channelCount:refTag);
            # without it the loader aborts with "No subplexes defined". A single
            # light subplex covers the standard (non-hyperplex) TMT/iTRAQ case.
            "light_subplex":      f"{int(params.get('channel_num', 10))}:{str(params.get('ref_tag', 'pool'))}",
            # Explicit label mass: 6.2.x can't always auto-detect it from the
            # psm.tsv mods ("label mass is unknown" → empty channel list →
            # crash). Derive from plex size: iTRAQ≈144.10, TMT≈229.16,
            # TMTpro(16/18/35)≈304.21.
            "label_masses":       float(params.get("label_masses")
                                      or _default_label_mass(int(params.get("channel_num", 10)))),
        }
    }
    # Hyperplex sub-plexes and report-shape knobs — only written when set so a
    # plain TMT run keeps TMT-Integrator's own defaults.
    for key, caster in (
        ("medium_subplex", str),
        ("heavy_subplex", str),
        ("combined_protein", str),
        ("abn_type", int),
        ("min_resolution", int),
    ):
        value = params.get(key)
        if value is None or value == "":
            continue
        conf["tmtintegrator"][key] = caster(value)

    # Escape hatch: values arrive as strings; YAML-load each so `true`/`3`
    # land as bool/int rather than quoted strings.
    for key, raw in _parse_extra_params(params.get("extra_params")).items():
        try:
            conf["tmtintegrator"][key] = _yaml.safe_load(raw)
        except Exception:  # noqa: BLE001 — malformed scalar stays a string
            conf["tmtintegrator"][key] = raw

    config_path = output_dir / "tmt-i_config.yml"
    if not _previewing():
        from topdown_agent.service import beneath_io
        beneath_io.ensure_root_dir(output_dir)
        beneath_io.write_text_atomic(
            output_dir, "tmt-i_config.yml", _yaml.safe_dump(conf, sort_keys=False), mkdir_parents=False,
        )

    ram = _jvm_ram(params.get("ram_gb"), 16, "tmtintegrator")
    return [
        _java_bin(params), f"-Xmx{ram}G",
        "-jar", binary,
        str(config_path),
        *[str(p) for p in psm_tsvs],
    ]


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if "[INFO]" not in line:
        return None
    msg = line.split("[INFO]", 1)[-1].strip(" -").strip()
    if not any(t in msg for t in ("PSM", "Aggregat", "Report", "Done", "Normaliz", "Writing")):
        return None
    return ToolProgress(
        tool="tmtintegrator",
        status="completed" if "Done" in msg else "running",
        message=msg[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    if not inputs:
        raise InputError("tmtintegrator requires at least one psm.tsv input")
    for p in inputs:
        if p.suffix.lower() != ".tsv":
            raise InputError(
                f"tmtintegrator inputs must be psm.tsv (got {p.name})"
            )
        if not p.exists():
            raise InputError(f"input does not exist: {p}")
    anno = str(params.get("annotation_file") or "").strip()
    if not anno:
        raise ParamError("annotation_file param is required")
    if not Path(anno).exists():
        raise ParamError(f"annotation_file does not exist: {anno}")
    if not _annotation_looks_valid(Path(anno)):
        raise ParamError(
            f"annotation_file '{Path(anno).name}' is not a TMT-Integrator "
            "channel→sample map: expected whitespace-separated `<channel> "
            "<sample>` lines (e.g. `126 control`). A wrong-format file aborts "
            "TMT-Integrator with an index error at runtime."
        )


_SITE_TAGS = {"k(114.0429)", "k(114.04293)"}


def preflight(step: StepView, graph: GraphView) -> list[Issue]:
    """Not declarable: which upstream quantifier feeds TMT-Integrator, and whether a site-level
    tag has a localization step and a search that keeps the mass (rules over the graph)."""
    out = []
    # labelquant's psm.tsv names its columns by sample, TMT-Integrator reads the
    # `Intensity <sample>` columns IonQuant writes; the run dies in an index error.
    if any(graph.capable(p, "isobaric_quant_psm") for p in graph.parents(step.step_id)):
        out.append(Issue(
            "error", "LABELQUANT_TMTINTEGRATOR_INCOMPATIBLE", f"steps.{step.step_id}.inputs",
            "tmtintegrator cannot take labelquant output: labelquant names its "
            "reporter columns by sample, while TMT-Integrator reads the "
            "`Intensity <sample>` columns that IonQuant writes, so the run would "
            "stop with an index error. Feed it from ionquant (philosopher-report "
            "-> ionquant -> tmtintegrator, as the fp-tmt* templates do); use "
            "labelquant alone when only PSM/peptide-level reporter quantities are needed.",
            late=True))
    mod_tag = str(step.params.get("mod_tag", "")).lower()
    search_mods = " ".join(str(graph.steps[s].params.get("variable_mods", ""))
                           for s in graph.with_capability("psm_search"))
    if (mod_tag.strip() in _SITE_TAGS and "-115.12" not in search_mods
            and not graph.with_capability("ptm_localization")):
        out.append(Issue("error", "SITE_QUANT_REQUIRES_LOCALIZATION",
                         f"steps.{step.step_id}.params.mod_tag",
                         "site-level K+114.04 quantification requires a ptmprophet step", late=True))
    return out
