"""Tests for M-F1 input matching, path transforms, default_when+aliases, build_guards, and schema."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import stepplan
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.specs import TOOL_SPECS


def _meta_base(
    tool_id: str,
    *,
    steps_decl: dict[str, Any],
    params: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    supported_exts: list[str] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Synthetic pack for M-F1 tests",
        "family": ["convert"],
        "binary": {"program": tool_id},
        "supported_input_extensions": supported_exts or [".dat"],
        "inputs": inputs,
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": params,
        "run": {"form": "steps", "kind": "steps", "steps": steps_decl},
    }
    if extra is not None:
        meta["extra"] = extra
    return meta


def _load_pack(tmp_path: Path, tool_id: str, meta_doc: dict[str, Any]) -> Any:
    suite_dir = tmp_path / "packs" / f"{tool_id}-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": f"{tool_id}-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    return pack_loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")[tool_id]


def test_group_matching_names_and_exclude_names(tmp_path: Path) -> None:
    meta = _meta_base(
        "synth-names",
        supported_exts=[".tsv", ".mzML"],
        inputs=[
            {"role": "psm", "type": "file", "extensions": [".tsv"]},
            {"role": "perrun", "type": "file", "extensions": [".tsv"], "required": False, "multiple": True},
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
        ],
        params=[{"name": "threads", "type": "int", "default": 4, "core": True}],
        steps_decl={
            "inputs": {
                "psm": {"names": ["psm.tsv"]},
                "perrun": {"suffixes": [".tsv"], "exclude_names": ["psm.tsv", "protein.tsv"], "required": False},
                "spectra": {"suffixes": [".mzml"]},
            },
            "steps": [{"args": ["binary", "flag:--t=int:threads", "input:psm", "inputs:perrun", "inputs:spectra"]}],
            "chain": "none",
        },
    )
    spec = _load_pack(tmp_path, "synth-names", meta)
    psm = tmp_path / "PSM.TSV"
    prot = tmp_path / "protein.tsv"
    run1 = tmp_path / "run1.tsv"
    mz = tmp_path / "run1.mzML"
    for f in (psm, prot, run1, mz):
        f.write_text("x\n", encoding="utf-8")

    argv = spec.build_command({}, (prot, run1, psm, mz), tmp_path)
    assert argv == ["synth-names", "--t", "4", str(psm), str(run1), str(mz)]


def test_match_all_case_sensitive_and_strip_suffix_regex_match_percolator_to_pepxml(tmp_path: Path) -> None:
    meta = _meta_base(
        "synth-p2p",
        supported_exts=[".pin", ".pepXML", ".mzML", ".tsv"],
        inputs=[
            {"role": "pin", "type": "file", "extensions": [".pin"]},
            {"role": "pepxml", "type": "pepxml", "extensions": [".pepXML"]},
            {"role": "mzml", "type": "mzml", "extensions": [".mzML"]},
            {"role": "target", "type": "file", "extensions": [".tsv"]},
            {"role": "decoy", "type": "file", "extensions": [".tsv"]},
        ],
        params=[
            {"name": "jar_path", "type": "str", "default": "/opt/fp.jar", "core": True},
            {"name": "data_type", "type": "str", "default": "DDA"},
            {"name": "min_prob", "type": "float", "default": 0.0},
            {"name": "updated_fasta_path", "type": "str", "default": ""},
        ],
        steps_decl={
            "inputs": {
                "pin": {"suffixes": [".pin"]},
                "pepxml": {"suffixes": [".pepxml"], "strip_suffix_regex": r"_rank\d+$"},
                "mzml": {"suffixes": [".mzml", ".mzxml"]},
                "target": {
                    "suffixes": [".tsv"], "name_contains": ["target_psms"],
                    "match_all": True, "case_sensitive": True,
                },
                "decoy": {
                    "suffixes": [".tsv"], "name_contains": ["decoy_psms"],
                    "match_all": True, "case_sensitive": True,
                },
            },
            "steps": [
                {
                    "args": [
                        "binary",
                        "const:-cp",
                        "param:str:jar_path",
                        "const:org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML",
                        "input:pin",
                        "input_stem_path:pepxml",
                        "input:target",
                        "input:decoy",
                        "output_file:pepxml:interact-{stem}",
                        "param:str:data_type",
                        "param:float:min_prob",
                        "input:mzml",
                        "param:str:updated_fasta_path",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_pack(tmp_path, "synth-p2p", meta)
    out = tmp_path / "out"
    out.mkdir()
    p2p_spec = TOOL_SPECS["percolator-to-pepxml"]
    # Frozen former hooks.py output for ranked and unranked pepXML inputs.
    for pep_name, stem in (("run1_rank1.pepXML", "run1"), ("run1_rank1_test.pepXML", "run1_rank1_test")):
        files = tuple(tmp_path / n for n in ("run1.pin", pep_name, "run1.mzML", "target_psms.tsv", "decoy_psms.tsv"))
        params = {"binary_path": "java", "jar_path": "/opt/fp.jar", "min_prob": 1}
        expected = [
            "java", "-cp", "/opt/fp.jar",
            "org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML",
            str(tmp_path / "run1.pin"), str(tmp_path / stem),
            str(tmp_path / "target_psms.tsv"), str(tmp_path / "decoy_psms.tsv"),
            str(out / f"interact-{stem}"), "DDA", "1.0", str(tmp_path / "run1.mzML"), "",
        ]
        assert spec.build_command(dict(params), files, out) == expected
        assert p2p_spec.build_command(dict(params), files, out) == expected

    bad_names = ("run1.pin", "run1.pepXML", "run1.mzML", "target_psms.TSV", "decoy_psms.tsv")
    bad_files = tuple(tmp_path / n for n in bad_names)
    with pytest.raises(InputError):
        spec.build_command({"binary_path": "java"}, bad_files, out)


_DIANN_SPEC_ARGS: dict[str, Any] = {
    "supported_exts": [".mzML", ".tsv", ".fasta"],
    "inputs": [
        {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
        {"role": "library", "type": "file", "extensions": [".tsv"], "required": False},
        {"role": "fasta", "type": "fasta", "extensions": [".fasta"], "required": False},
    ],
    "params": [
        {"name": "library_path", "type": "str", "default": "", "core": True},
        {"name": "fasta_path", "type": "str", "default": "", "core": True},
        {"name": "fasta_search", "type": "bool", "default": False, "core": True},
        {"name": "threads", "type": "int", "default": None, "core": True},
        {"name": "precursor_qvalue", "type": "float", "default": 0.01},
        {"name": "protein_qvalue", "type": "float", "default": 0.01},
        {"name": "matrices", "type": "bool", "default": True},
        {"name": "missed_cleavages", "type": "int"},
        {"name": "var_mods", "type": "str", "default": ""},
    ],
    "steps_decl": {
        "inputs": {
            "spectra": {"suffixes": [".mzml", ".mzxml", ".d", ".raw"]},
            "library": {"suffixes": [".tsv"], "name_contains": ["library"], "match_all": True, "required": False},
            "fasta": {"suffixes": [".fasta", ".fas", ".fa"], "required": False},
        },
        "build_guards": [
            {
                "code": "MISSING_LIBRARY",
                "when": {"fasta_search": False, "library_path": {"non_blank": False}, "missing_input": "library"},
                "error": "input",
                "message": "requires library_path or fasta_search=true",
            },
            {
                "code": "MISSING_FASTA",
                "when": {"fasta_search": True, "fasta_path": {"non_blank": False}, "missing_input": "fasta"},
                "error": "input",
                "message": "fasta_search=true requires fasta_path or a .fasta input",
            },
            {
                "code": "LIBRARY_NOT_FOUND",
                "when": {"library_path": {"non_blank": True}},
                "missing_path": "library_path",
                "error": "input",
                "message": "library_path does not exist",
            },
        ],
        "steps": [
            {
                "args": [
                    "binary",
                    "repeat_flag:--f=inputs:spectra",
                    "flag_or_input:--lib=library_path:library",
                    "flag:--threads=int:threads|8",
                    "const:--verbose", "const:1",
                    "const:--out", "output_file:report.tsv",
                    "flag:--qvalue=float:precursor_qvalue",
                    "flag:--matrix-qvalue=float:protein_qvalue",
                    "switch:--matrices=matrices",
                    "flag_or_input:--fasta=fasta_path:fasta",
                    "switch:--fasta-search=fasta_search",
                    "nonempty:--missed-cleavages=int:missed_cleavages",
                    "split_flag:--var-mod=;:var_mods",
                ],
            },
        ],
        "chain": "none",
    },
}


def test_flag_or_input_repeat_inputs_split_flag_and_guards_match_diann(tmp_path: Path) -> None:
    spec = _load_pack(tmp_path, "synth-diann", _meta_base("synth-diann", **_DIANN_SPEC_ARGS))
    out = tmp_path / "out"
    out.mkdir()
    mz1, mz2, lib, other = tmp_path / "r1.mzML", tmp_path / "r2.mzML", tmp_path / "library.tsv", tmp_path / "other.tsv"
    for f in (mz1, mz2, lib, other):
        f.write_text("x\n", encoding="utf-8")

    params = {
        "binary_path": "/opt/diann",
        "missed_cleavages": 0,
        "var_mods": "UniMod:35,15.994915,M; ; UniMod:21,79.966331,STY",
    }
    actual = spec.build_command(dict(params), (mz1, mz2, other, lib), out)
    diann_argv = TOOL_SPECS["diann"].build_command(dict(params), (mz1, mz2, other, lib), out)
    assert isinstance(diann_argv, list)
    assert actual == diann_argv[:-2]

    with pytest.raises(InputError, match=r"^step 'synth-diann' \[MISSING_LIBRARY\]: requires library_path"):
        spec.build_command({"binary_path": "/opt/diann"}, (mz1, other), out)
    with pytest.raises(InputError, match=r"^step 'synth-diann' \[LIBRARY_NOT_FOUND\]: library_path does not exist$"):
        spec.build_command({"binary_path": "/opt/diann", "library_path": str(tmp_path / "nope.tsv")}, (mz1,), out)


_ABACUS_SPEC_ARGS: dict[str, Any] = {
    "supported_exts": [".tsv", ".prot.xml", ".pep.xml"],
    "inputs": [
        {"role": "tsvs", "type": "file", "extensions": [".tsv"], "multiple": True},
        {"role": "prot_xml", "type": "protxml", "extensions": [".prot.xml"], "required": False},
        {"role": "pep_xml", "type": "pepxml", "extensions": [".pep.xml"], "required": False},
    ],
    "params": [
        {"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True},
        {"name": "protein", "type": "bool", "default": True, "core": True},
        {"name": "peptide", "type": "bool", "default": False, "core": True},
        {"name": "pep_prob", "type": "float", "default": 0.5},
        {"name": "prot_prob", "type": "float", "default": 0.9},
        {"name": "labels", "type": "bool", "default": False},
        {"name": "plex", "type": "str", "default": "10"},
    ],
    "steps_decl": {
        "inputs": {
            "tsvs": {"suffixes": [".tsv"]},
            "prot_xml": {"suffixes": [".prot.xml"], "required": False},
            "pep_xml": {"suffixes": [".pep.xml"], "required": False},
        },
        "build_guards": [
            {
                "code": "REQUIRE_LEVEL",
                "when": {"protein": False, "peptide": False},
                "error": "param",
                "message": "needs protein=True and/or peptide=True",
            },
            {
                "code": "MISSING_PROTXML",
                "when": {"protein": True, "missing_input": "prot_xml"},
                "error": "input",
                "message": "--protein requires a combined.prot.xml",
            },
            {
                "code": "MISSING_PEPXML",
                "when": {"peptide": True, "missing_input": "pep_xml"},
                "error": "input",
                "message": "--peptide requires a combined.pep.xml",
            },
        ],
        "prepare": [
            "init_workspace",
            {"stage_as": {"group": "prot_xml", "name": "combined.prot.xml"}},
            {"stage_as": {"group": "pep_xml", "name": "combined.pep.xml"}},
        ],
        "steps": [
            {
                "args": [
                    "binary",
                    "const:abacus",
                    "flag:--tag=str:decoy_prefix",
                    "switch:--protein=protein",
                    "switch:--peptide=peptide",
                    "flag:--pepProb=float:pep_prob",
                    "flag:--prtProb=float:prot_prob",
                    "switch:--labels=labels",
                    {"when": {"labels": True}, "args": ["flag:--plex=str:plex"]},
                    "input_dirs:tsvs",
                ],
            },
        ],
        "chain": "none",
    },
}


def test_input_dirs_stage_as_and_build_guards_match_abacus(tmp_path: Path) -> None:
    spec = _load_pack(tmp_path, "synth-abacus", _meta_base("synth-abacus", **_ABACUS_SPEC_ARGS))
    out = tmp_path / "out"
    out.mkdir()
    e1, e2 = tmp_path / "exp1", tmp_path / "exp2"
    e1.mkdir()
    e2.mkdir()
    files = (e2 / "psm.tsv", e2 / "protein.tsv", e1 / "psm.tsv", tmp_path / "interact.PROT.XML")

    # Frozen output of the former abacus hooks.py build_command for these inputs.
    head = ("/opt/phil", "abacus", "--tag", "rev_", "--protein", "--pepProb", "0.5", "--prtProb", "0.9")
    for params, labels in [
        ({"binary_path": "/opt/phil", "labels": False, "plex": "16"}, ()),
        ({"binary_path": "/opt/phil", "labels": True, "plex": "16"}, ("--labels", "--plex", "16")),
    ]:
        expected = (
            stepplan.run(["/opt/phil", "workspace", "--init", "--nocheck"], out, prepare=True),
            stepplan.Link(str(files[3]), str(out / "combined.prot.xml"), False),
            stepplan.run([*head, *labels, str(e2), str(e1)]),
        )
        actual = spec.build_command(dict(params), files, out)
        assert isinstance(actual, stepplan.StepPlan)
        assert actual.steps == expected

    with pytest.raises(ParamError, match=r"^step 'synth-abacus' \[REQUIRE_LEVEL\]: needs protein=True"):
        spec.build_command({"binary_path": "/opt/phil", "protein": False, "peptide": False}, files, out)
    with pytest.raises(InputError, match=r"^step 'synth-abacus' \[MISSING_PROTXML\]: --protein requires"):
        spec.build_command({"binary_path": "/opt/phil", "protein": True}, files[:3], out)


def _synth_pp_meta() -> dict[str, Any]:
    return _meta_base(
        "synth-pp",
        supported_exts=[".pep.xml", ".fasta"],
        inputs=[
            {"role": "pepxml", "type": "pepxml", "extensions": [".pep.xml"], "multiple": True},
            {"role": "fasta", "type": "fasta", "extensions": [".fasta"]},
        ],
        params=[
            {"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True},
            {"name": "combine", "type": "bool", "default": True, "core": True},
            {"name": "output_prefix", "type": "str", "default": "interact"},
            {"name": "ppm", "type": "bool", "default": True},
            {"name": "accmass", "type": "bool", "default": True},
            {"name": "nonparam", "type": "bool", "default": True},
            {"name": "decoyprobs", "type": "bool", "default": True},
        ],
        steps_decl={
            "inputs": {
                "pepxml": {
                    "suffixes": [".pepxml", ".pep.xml"],
                    "sort": {"by": "name", "last_contains": ["_calibrated"]},
                },
                "fasta": {"suffixes": [".fas", ".fasta"]},
            },
            "prepare": ["init_workspace", {"stage": "pepxml"}],
            "steps": [
                {
                    "args": [
                        "binary", "const:database", "const:--custom", "input:fasta",
                        "flag:--prefix=str:decoy_prefix", "const:--nodecoys",
                    ],
                },
                {
                    "args": [
                        "binary", "const:peptideprophet",
                        "const:--database", "input:fasta",
                        "flag:--decoy=str:decoy_prefix",
                        "switch:--ppm=ppm",
                        "switch:--accmass=accmass",
                        "switch:--nonparam=nonparam",
                        "switch:--decoyprobs=decoyprobs",
                        "switch:--combine=combine",
                        {"when": {"combine": True}, "args": ["flag:--output=str:output_prefix|interact"]},
                        {"when": {"combine": False}, "args": ["const:--output", "const:interact"]},
                        "staged_inputs:pepxml",
                    ],
                },
            ],
            "chain": "bash",
        },
    )


def test_sort_and_staged_inputs_match_peptideprophet(tmp_path: Path) -> None:
    spec = _load_pack(tmp_path, "synth-pp", _synth_pp_meta())
    out = tmp_path / "out"
    out.mkdir()
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    files = (in_dir / "b_calibrated.pep.xml", in_dir / "z.pep.xml", in_dir / "a.pep.xml", in_dir / "db.fasta")

    # Frozen steps of the former peptideprophet hooks.py build_command for these inputs.
    prep = (
        stepplan.run(["/opt/phil", "workspace", "--init", "--nocheck"], out, prepare=True),
        stepplan.Link(str(in_dir / "a.pep.xml"), str(out / "a.pep.xml")),
        stepplan.Link(str(in_dir / "z.pep.xml"), str(out / "z.pep.xml")),
        stepplan.Link(str(in_dir / "b_calibrated.pep.xml"), str(out / "b_calibrated.pep.xml")),
        stepplan.run(["/opt/phil", "database", "--custom", str(in_dir / "db.fasta"), "--prefix", "rev_", "--nodecoys"]),
    )
    staged = [str(out / "a.pep.xml"), str(out / "z.pep.xml"), str(out / "b_calibrated.pep.xml")]
    base_pp = [
        "/opt/phil", "peptideprophet", "--database", str(in_dir / "db.fasta"), "--decoy", "rev_",
        "--ppm", "--accmass", "--nonparam", "--decoyprobs",
    ]
    real_spec = TOOL_SPECS["peptideprophet"]
    for params, pp_tail, real_tail in [
        (
            {"binary_path": "/opt/phil"},
            ["--combine", "--output", "interact", *staged],
            ["--combine", "--expectscore", "--output", "interact", *staged],
        ),
        (
            {"binary_path": "/opt/phil", "combine": False, "output_prefix": "custom"},
            ["--output", "interact", *staged],
            ["--expectscore", "--output", "interact", *staged],
        ),
    ]:
        actual = spec.build_command(dict(params), files, out)
        real_actual = real_spec.build_command(dict(params), files, out)
        assert isinstance(actual, stepplan.StepPlan)
        assert isinstance(real_actual, stepplan.StepPlan)
        assert actual.steps == (*prep, stepplan.run([*base_pp, *pp_tail]))
        assert real_actual.steps == (*prep, stepplan.run([*base_pp, *real_tail]))


_TOPPIC_DW_SPEC_ARGS: dict[str, Any] = {
    "supported_exts": [".fasta", ".msalign"],
    "inputs": [
        {"role": "database", "type": "fasta", "extensions": [".fasta"]},
        {"role": "spectra", "type": "msalign.ms2", "extensions": [".msalign"]},
    ],
    "params": [
        {"name": "decoy", "type": "bool", "default": False, "core": True},
        {
            "name": "spectrum_cutoff_value",
            "type": "float",
            "core": True,
            "default_when": {"decoy": True, "spectrum_cutoff_type": {"set": False}, "value": 0.01},
        },
        {
            "name": "spectrum_cutoff_type",
            "type": "enum",
            "values": ["EVALUE", "FDR"],
            "core": True,
            "default_when": {"decoy": True, "value": "FDR"},
        },
        {
            "name": "proteoform_cutoff_value",
            "type": "float",
            "core": True,
            "default_when": {"decoy": True, "proteoform_cutoff_type": {"set": False}, "value": 0.01},
        },
        {
            "name": "proteoform_cutoff_type",
            "type": "enum",
            "values": ["EVALUE", "FDR"],
            "core": True,
            "default_when": {"decoy": True, "value": "FDR"},
        },
        {"name": "extra_cmdline", "type": "str", "default": ""},
    ],
    "extra": {
        "param": "extra_cmdline",
        "style": "argv",
        "value_options": [
            "-t", "--spectrum-cutoff-type", "-v", "--spectrum-cutoff-value",
            "-T", "--proteoform-cutoff-type", "-V", "--proteoform-cutoff-value",
        ],
        "aliases": {
            "-t": "spectrum_cutoff_type",
            "--spectrum-cutoff-type": "spectrum_cutoff_type",
            "-v": "spectrum_cutoff_value",
            "--spectrum-cutoff-value": "spectrum_cutoff_value",
            "-T": "proteoform_cutoff_type",
            "--proteoform-cutoff-type": "proteoform_cutoff_type",
            "-V": "proteoform_cutoff_value",
            "--proteoform-cutoff-value": "proteoform_cutoff_value",
        },
    },
    "steps_decl": {
        "inputs": {
            "database": {"suffixes": [".fasta"]},
            "spectra": {"suffixes": [".msalign"]},
        },
        "steps": [
            {
                "args": [
                    "binary",
                    "nonempty:-t=str:spectrum_cutoff_type",
                    "nonempty:-v=num:spectrum_cutoff_value",
                    "nonempty:-T=str:proteoform_cutoff_type",
                    "nonempty:-V=num:proteoform_cutoff_value",
                    "switch:-d=decoy",
                    "extra:extra_cmdline",
                    "input_rel:database",
                    "input_rel:spectra",
                ],
            },
        ],
        "chain": "none",
    },
}


def test_build_command_applies_default_when_with_extra_cmdline_aliases_matching_toppic(
    tmp_path: Path,
) -> None:
    spec = _load_pack(tmp_path, "synth-toppic-dw", _meta_base("synth-toppic-dw", **_TOPPIC_DW_SPEC_ARGS))
    out = tmp_path / "out"
    out.mkdir()
    fasta, msalign = out / "db.fasta", out / "run.msalign"
    fasta.write_text(">P1\nAAAA\n", encoding="utf-8")
    msalign.write_text("#TopFD 1.0\nBEGIN IONS\nEND IONS\n", encoding="utf-8")

    # Frozen output of the former toppic hooks.py build_command for these inputs.
    for params, expected in [
        (
            {"binary_path": "toppic", "decoy": True},
            ["toppic", "-t", "FDR", "-v", "0.01", "-T", "FDR", "-V", "0.01", "-d", "db.fasta", "run.msalign"],
        ),
        (
            {"binary_path": "toppic", "decoy": True, "extra_cmdline": "-t EVALUE -v 0.001"},
            ["toppic", "-T", "FDR", "-V", "0.01", "-d", "-t", "EVALUE", "-v", "0.001", "db.fasta", "run.msalign"],
        ),
        (
            {"binary_path": "toppic", "decoy": True, "extra_cmdline": "-tFDR -TFDR"},
            ["toppic", "-d", "-tFDR", "-TFDR", "db.fasta", "run.msalign"],
        ),
        (
            {"binary_path": "toppic", "decoy": True, "extra_cmdline": "--spectrum-cutoff-type=EVALUE"},
            [
                "toppic", "-T", "FDR", "-V", "0.01", "-d", "--spectrum-cutoff-type=EVALUE",
                "db.fasta", "run.msalign",
            ],
        ),
        (
            {"binary_path": "toppic", "decoy": True, "extra_cmdline": "-v 0.05"},
            ["toppic", "-t", "FDR", "-T", "FDR", "-V", "0.01", "-d", "-v", "0.05", "db.fasta", "run.msalign"],
        ),
    ]:
        actual = spec.build_command(dict(params), (fasta, msalign), out)
        assert actual == expected


@pytest.mark.parametrize(
    "bad_steps",
    [
        {"steps": [{"args": ["binary"]}], "unknown_top": 1},
        {"inputs": {"a": {"suffixes": [".dat"], "unknown_grp": True}}, "steps": [{"args": ["binary"]}]},
        {
            "inputs": {"a": {"suffixes": [".dat"], "sort": {"by": "name", "unknown_sort": 1}}},
            "steps": [{"args": ["binary"]}],
        },
        {
            "inputs": {"a": {"suffixes": [".dat"]}},
            "prepare": [{"stage_as": {"group": "a", "name": "x.dat", "bad": 1}}],
            "steps": [{"args": ["binary"]}],
        },
        {
            "inputs": {"a": {"suffixes": [".dat"]}},
            "build_guards": [{"when": {"t": 1}, "error": "param", "message": "m", "bad": 1}],
            "steps": [{"args": ["binary"]}],
        },
        {"inputs": {"a": {"suffixes": [".dat"]}}, "steps": [{"args": ["binary"], "when": {"bad_when": "a"}}]},
        {
            "inputs": {"a": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", {"when": {"t": {"bad_op": 1}}, "args": ["const:x"]}]}],
        },
    ],
)
def test_pack_schema_rejects_unknown_steps_keys(bad_steps: dict[str, Any]) -> None:
    meta = _meta_base(
        "synth-bad",
        params=[{"name": "t", "type": "int", "default": 1, "core": True}],
        inputs=[{"role": "a", "type": "file", "extensions": [".dat"]}],
        steps_decl=bad_steps,
    )
    problems = pack_schema.meta_problems(meta, origin="builtin")
    assert problems, f"expected schema rejection for {bad_steps!r}"


def test_staged_input_uses_stage_as_target_and_rejects_bad_regex() -> None:
    cb = steps.build_callbacks(
        None,
        "demo",
        {
            "kind": "steps",
            "inputs": {"a": {"suffixes": [".xml"]}},
            "prepare": [{"stage_as": {"group": "a", "name": "renamed.xml"}}],
            "steps": [{"args": ["binary", "staged_input:a"]}],
        },
    )
    out = Path("/tmp/out_demo")
    plan = cb["build_command"]({"binary_path": "bin"}, (Path("/in/orig.xml"),), out)
    assert isinstance(plan, stepplan.StepPlan)
    assert plan.steps == (
        stepplan.Link("/in/orig.xml", str(out / "renamed.xml"), False),
        stepplan.Run(("bin", str(out / "renamed.xml"))),
    )

    with pytest.raises(DeclarationError, match="regex"):
        steps.build_callbacks(
            None,
            "demo",
            {
                "kind": "steps",
                "inputs": {"a": {"suffixes": [".xml"], "strip_suffix_regex": "[unclosed"}},
                "steps": [{"args": ["binary"]}],
            },
        )


def test_strip_suffix_regex_strips_only_trailing_suffix() -> None:
    cb = steps.build_callbacks(
        None,
        "demo",
        {
            "kind": "steps",
            "inputs": {
                "a": {"suffixes": [".pepxml"], "strip_suffix_regex": r"_rank\d+"},
                "b": {"suffixes": [".dat"], "strip_suffix_regex": r"_foo|_bar", "required": False},
            },
            "prepare": [{"stage_as": {"group": "a", "name": "{stem}.staged"}}],
            "steps": [{"args": ["binary", "input_stem_path:a", "output_file:a:{stem}.out", "input_stem_path:b"]}],
        },
    )
    out = Path("/tmp/out_suffix")
    plan = cb["build_command"](
        {"binary_path": "bin"},
        (Path("/in/run_rank1_mid_rank2.pepXML"), Path("/in/x_foo_mid.dat")),
        out,
    )
    assert isinstance(plan, stepplan.StepPlan)
    assert plan.steps == (
        stepplan.Link("/in/run_rank1_mid_rank2.pepXML", str(out / "run_rank1_mid.staged"), False),
        stepplan.Run(("bin", "/in/run_rank1_mid", str(out / "run_rank1_mid.out"), "/in/x_foo_mid")),
    )

    plan_mid_only = cb["build_command"](
        {"binary_path": "bin"},
        (Path("/in/run_rank1_mid.pepXML"), Path("/in/x_foo_bar.dat")),
        out,
    )
    assert isinstance(plan_mid_only, stepplan.StepPlan)
    assert plan_mid_only.steps[1] == stepplan.Run(
        ("bin", "/in/run_rank1_mid", str(out / "run_rank1_mid.out"), "/in/x_foo"),
    )


@pytest.mark.parametrize("bad_pattern", ["a" * 1025, r"(a)\1"])
def test_strip_suffix_regex_rejects_oversized_or_backreference_patterns(bad_pattern: str) -> None:
    with pytest.raises(DeclarationError, match="regex|backreference|1..1024"):
        steps.build_callbacks(
            None,
            "demo",
            {
                "kind": "steps",
                "inputs": {"a": {"suffixes": [".xml"], "strip_suffix_regex": bad_pattern}},
                "steps": [{"args": ["binary", "input_stem_path:a"]}],
            },
        )


def test_strip_suffix_regex_catastrophic_backtracking_raises_input_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.service import safe_regex

    monkeypatch.setattr(safe_regex, "DEFAULT_REGEX_TIMEOUT_SECONDS", 0.05)
    cb = steps.build_callbacks(
        None,
        "demo",
        {
            "kind": "steps",
            "inputs": {"a": {"suffixes": [".xml"], "strip_suffix_regex": r"(a|aa)+$"}},
            "steps": [{"args": ["binary", "input_stem_path:a"]}],
        },
    )
    evil = Path(f"/in/{'a' * 40}!.xml")
    with pytest.raises(InputError, match=r"^step 'demo' \[inputs\.a\.strip_suffix_regex\]: .*timed out"):
        cb["build_command"]({"binary_path": "bin"}, (evil,), Path("/tmp/out_redos"))
