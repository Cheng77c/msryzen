"""Tests for M-F1 steps command pieces, conditional arg groups, and conditional pre-steps."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import stepplan
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.specs import TOOL_SPECS


def _write_and_load_pack(
    tmp_path: Path,
    *,
    tool_id: str,
    steps_decl: dict[str, Any],
    params: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    supported_exts: list[str] | None = None,
) -> Any:
    suite_dir = tmp_path / "packs" / f"{tool_id}-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": f"{tool_id}-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            "linux-64": {"source": "link"},
            "win-64": {"source": "link"},
        },
        "requires_types": ["_formats>=1"],
    }
    meta_doc: dict[str, Any] = {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Synthetic pack for M-F1 steps executor tests",
        "family": ["convert"],
        "binary": {"program": tool_id},
        "supported_input_extensions": supported_exts or [".dat"],
        "inputs": inputs,
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": params,
        "run": {"form": "steps", "kind": "steps", "steps": steps_decl},
    }
    if extra is not None:
        meta_doc["extra"] = extra
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    loaded = pack_loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")
    return loaded[tool_id]


def test_nonempty_and_num_format_match_toppic_hook_behavior(tmp_path: Path) -> None:
    spec = _write_and_load_pack(
        tmp_path,
        tool_id="synth-toppic",
        supported_exts=[".fasta", ".msalign"],
        inputs=[
            {"role": "database", "type": "fasta", "extensions": [".fasta"]},
            {"role": "spectra", "type": "msalign.ms2", "extensions": [".msalign"]},
        ],
        params=[
            {"name": "activation", "type": "str", "default": "FILE", "core": True},
            {"name": "fixed_mod", "type": "str", "core": True},
            {"name": "mass_error_tolerance", "type": "float", "core": True},
            {"name": "num_shift", "type": "int", "core": True},
            {"name": "decoy", "type": "bool", "default": False, "core": True},
        ],
        steps_decl={
            "inputs": {
                "database": {"suffixes": [".fasta", ".fa", ".fas"]},
                "spectra": {"suffixes": [".msalign"]},
            },
            "steps": [
                {
                    "args": [
                        "binary",
                        "nonempty:-a=str:activation",
                        "nonempty:-f=str:fixed_mod",
                        "nonempty:-e=num:mass_error_tolerance",
                        "nonempty:-s=num:num_shift",
                        "switch:-d=decoy",
                        "input_rel:database",
                        "input_rel:spectra",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    out = tmp_path / "out"
    out.mkdir()
    fasta = out / "db.fasta"
    msalign = out / "run.msalign"
    fasta.write_text(">P1\nAAAA\n", encoding="utf-8")
    msalign.write_text("#TopFD 1.0\nBEGIN IONS\nEND IONS\n", encoding="utf-8")

    # Frozen output of the former toppic hooks.py build_command for these inputs.
    for params, expected in [
        ({"binary_path": "toppic"}, ["toppic", "db.fasta", "run.msalign"]),
        (
            {"binary_path": "toppic", "mass_error_tolerance": 15.0, "num_shift": 0, "fixed_mod": ""},
            ["toppic", "-e", "15", "-s", "0", "db.fasta", "run.msalign"],
        ),
        (
            {"binary_path": "toppic", "mass_error_tolerance": 15.5, "num_shift": None, "fixed_mod": "C57"},
            ["toppic", "-f", "C57", "-e", "15.5", "db.fasta", "run.msalign"],
        ),
        (
            {"binary_path": "toppic", "mass_error_tolerance": 0.0, "activation": "ETD"},
            ["toppic", "-a", "ETD", "-e", "0", "db.fasta", "run.msalign"],
        ),
    ]:
        actual = spec.build_command(dict(params), (fasta, msalign), out)
        assert actual == expected


def test_flag_fallback_and_positive_when_match_iprophet_hook(tmp_path: Path) -> None:
    spec = _write_and_load_pack(
        tmp_path,
        tool_id="synth-iprophet",
        supported_exts=[".pep.xml"],
        inputs=[{"role": "psms", "type": "pepxml", "extensions": [".pep.xml"], "multiple": True}],
        params=[
            {"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True},
            {"name": "threads", "type": "int", "default": None, "core": True},
            {"name": "output_prefix", "type": "str", "default": "interact.iproph", "core": True},
            {"name": "min_prob", "type": "float", "default": 0.0, "core": True},
            {"name": "length", "type": "bool", "default": False},
        ],
        steps_decl={
            "inputs": {"psms": {"suffixes": [".pep.xml", ".pepxml"]}},
            "prepare": ["init_workspace"],
            "steps": [
                {
                    "args": [
                        "binary",
                        "const:iprophet",
                        "flag:--decoy=str:decoy_prefix",
                        "flag:--threads=int:threads|4",
                        "flag:--output=str:output_prefix",
                        {"when": {"min_prob": {"gt": 0}}, "args": ["flag:--minProb=float:min_prob"]},
                        "switch:--length=length",
                        "inputs:psms",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    out = tmp_path / "out"
    out.mkdir()
    pep = tmp_path / "r1.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")

    # Frozen output of the former iprophet hooks.py build_command for these inputs.
    init = stepplan.run(["/opt/phil", "workspace", "--init", "--nocheck"], out, prepare=True)
    for params, expected_argv in [
        (
            {"binary_path": "/opt/phil"},
            ["/opt/phil", "iprophet", "--decoy", "rev_", "--threads", "4", "--output", "interact.iproph", str(pep)],
        ),
        (
            {"binary_path": "/opt/phil", "threads": None, "min_prob": -1.0},
            ["/opt/phil", "iprophet", "--decoy", "rev_", "--threads", "4", "--output", "interact.iproph", str(pep)],
        ),
        (
            {"binary_path": "/opt/phil", "threads": 12, "min_prob": 0.5, "length": True},
            [
                "/opt/phil", "iprophet", "--decoy", "rev_", "--threads", "12",
                "--output", "interact.iproph", "--minProb", "0.5", "--length", str(pep),
            ],
        ),
    ]:
        expected = (init, stepplan.run(expected_argv))
        actual = spec.build_command(dict(params), (pep,), out)
        assert isinstance(actual, stepplan.StepPlan)
        assert actual.steps == expected


_MSPF_SPEC_ARGS: dict[str, Any] = {
    "supported_exts": [".pbf", ".fasta", ".ms1ft"],
    "inputs": [
        {"role": "spectra", "type": "file", "extensions": [".pbf"]},
        {"role": "database", "type": "fasta", "extensions": [".fasta"]},
        {"role": "feature", "type": "file", "extensions": [".ms1ft"], "required": False},
    ],
    "params": [
        {"name": "ic_mode", "type": "int", "core": True},
        {"name": "mod_file", "type": "str"},
        {"name": "tag_search", "type": "bool"},
        {"name": "include_decoys", "type": "bool"},
        {"name": "param_file", "type": "str"},
    ],
    "steps_decl": {
        "inputs": {
            "spectra": {"suffixes": [".pbf"]},
            "database": {"suffixes": [".fasta", ".fa"]},
            "feature": {"suffixes": [".ms1ft", ".csv", ".msalign"], "required": False},
        },
        "steps": [
            {
                "when": {"missing_input": "feature"},
                "args": [
                    "launcher",
                    "sibling_binary:ProMex.exe",
                    "attach:-i=:input_rel:spectra",
                    "const:-o=.",
                    "const:-FeatureMap:false",
                ],
            },
            {
                "args": [
                    "launcher",
                    "binary",
                    "attach:-i=:input_rel:spectra",
                    "attach:-d=:input_rel:database",
                    "attach:-FeatureFile=:input_rel:feature",
                    {
                        "when": {"missing_input": "feature"},
                        "args": ["attach:-FeatureFile=:output_file_rel:spectra:{stem}.ms1ft"],
                    },
                    "const:-o=.",
                    "present:-ic=int:ic_mode",
                    "attach:-ModificationFile=:present:str:mod_file",
                    "bool_pair:-TagSearch:true|-TagSearch:false=tag_search",
                    "bool_pair:-IncludeDecoys:true|-IncludeDecoys:false=include_decoys",
                    "attach:-ParamFile=:opt:str:param_file",
                ],
            },
        ],
        "chain": "bash",
    },
}


# Fixed MSPathFinderT argv in the shapes the golden snapshot pins (staged-two,
# staged-three, tag-search-true, decoys-false, mod-file-empty, param-file-empty):
# bare staged names, equals-form paths, inline booleans, an empty mod file kept
# as "-ModificationFile=", an empty param file dropped.
_MSPF_SEARCH_TAIL = [
    "-o=.", "-ic", "1", "-ModificationFile=", "-TagSearch:true", "-IncludeDecoys:false",
]
_MSPF_EXPECTED_SINGLE = [
    "/usr/bin/wine", "/opt/ip/MSPathFinderT.exe",
    "-i=sample.pbf", "-d=db.fasta", "-FeatureFile=sample.ms1ft", *_MSPF_SEARCH_TAIL,
]
_MSPF_EXPECTED_PLAN = (
    ["/usr/bin/wine", "/opt/ip/ProMex.exe", "-i=sample.pbf", "-o=.", "-FeatureMap:false"],
    _MSPF_EXPECTED_SINGLE,
)


def test_launcher_sibling_binary_attach_bool_pair_and_conditional_prestep_build_fixed_argv(
    tmp_path: Path,
) -> None:
    spec = _write_and_load_pack(tmp_path, tool_id="synth-mspf", **_MSPF_SPEC_ARGS)
    out = tmp_path / "out"
    out.mkdir()
    pbf, fasta, feat = out / "sample.pbf", out / "db.fasta", out / "sample.ms1ft"
    for f in (pbf, fasta, feat):
        f.write_text("x\n", encoding="utf-8")

    base_params = {
        "binary_path": "/opt/ip/MSPathFinderT.exe",
        "launcher_path": "/usr/bin/wine",
        "ic_mode": 1,
        "mod_file": "",
        "tag_search": True,
        "include_decoys": False,
        "param_file": "",
    }
    actual_single = spec.build_command(dict(base_params), (pbf, fasta, feat), out)
    assert isinstance(actual_single, list)
    assert actual_single == _MSPF_EXPECTED_SINGLE

    actual_plan = spec.build_command(dict(base_params), (pbf, fasta), out)
    assert isinstance(actual_plan, stepplan.StepPlan)
    expected_plan = stepplan.StepPlan(tuple(stepplan.run(argv) for argv in _MSPF_EXPECTED_PLAN))
    assert actual_plan.steps == expected_plan.steps


def test_bool_pair_value_flag_repeat_flag_and_attach_match_msconvert_hook(tmp_path: Path) -> None:
    spec = _write_and_load_pack(
        tmp_path,
        tool_id="synth-msconvert",
        supported_exts=[".raw"],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".raw"], "multiple": True}],
        params=[
            {"name": "output_format", "type": "str", "default": "mzML", "core": True},
            {"name": "verbose", "type": "bool", "default": True},
            {"name": "precision", "type": "int", "default": None},
            {"name": "zlib", "type": "bool", "default": True, "core": True},
            {"name": "filters", "type": "str_list", "default": []},
            {"name": "mz_precision", "type": "int", "default": None},
            {"name": "inten_precision", "type": "int", "default": None},
            {"name": "numpress_linear_abs_tol", "type": "float", "default": None},
        ],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".raw"]}},
            "steps": [
                {
                    "args": [
                        "launcher",
                        "binary",
                        "inputs:spectra",
                        "attach:--:param:output_format",
                        "const:-o",
                        "output_dir",
                        "switch:-v=verbose",
                        "value_flag:precision=32:--32,64:--64",
                        "bool_pair:-z|--zlib=off=zlib",
                        "repeat_flag:--filter=filters",
                        "value_flag:mz_precision=32:--mz32,64:--mz64",
                        "value_flag:inten_precision=32:--inten32,64:--inten64",
                        "attach:--numpressLinearAbsTol=:present:float:numpress_linear_abs_tol",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    out = tmp_path / "out"
    out.mkdir()
    raw = tmp_path / "s1.raw"
    raw.write_text("raw\n", encoding="utf-8")

    # Frozen outputs of the former msconvert hooks.py build_command for these inputs.
    for params, expected in [
        (
            {"binary_path": "msconvert"},
            ["msconvert", str(raw), "--mzML", "-o", str(out), "-v", "-z"],
        ),
        (
            {
                "binary_path": "/opt/pwiz/msconvert.exe",
                "launcher_path": "/usr/bin/wine",
                "output_format": "mzXML",
                "precision": 32,
                "zlib": False,
                "filters": ["peakPicking true 1-", "msLevel 1-2"],
                "mz_precision": 64,
                "inten_precision": 32,
                "numpress_linear_abs_tol": 0.0001,
            },
            [
                "/usr/bin/wine", "/opt/pwiz/msconvert.exe", str(raw), "--mzXML", "-o", str(out),
                "-v", "--32", "--zlib=off", "--filter", "peakPicking true 1-",
                "--filter", "msLevel 1-2", "--mz64", "--inten32", "--numpressLinearAbsTol=0.0001",
            ],
        ),
    ]:
        actual = spec.build_command(dict(params), (raw,), out)
        assert actual == expected
        real_params = {"precision": None, "filters": [], **params}
        assert TOOL_SPECS["msconvert"].build_command(real_params, (raw,), out) == expected


def test_opt_list_sentinel_and_conditional_outputs_match_flashdeconv_hook(tmp_path: Path) -> None:
    spec = _write_and_load_pack(
        tmp_path,
        tool_id="synth-fd",
        supported_exts=[".mzML"],
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        params=[
            {"name": "write_msalign1", "type": "bool", "default": True, "core": True},
            {"name": "write_msalign2", "type": "bool", "default": True, "core": True},
            {"name": "write_feature1", "type": "bool", "default": True},
            {"name": "write_feature2", "type": "bool", "default": True},
            {"name": "write_deconv_mzml", "type": "bool", "default": False},
            {"name": "sd_tol", "type": "str_list", "default": []},
            {"name": "sd_min_cos", "type": "str_list", "default": []},
            {"name": "iq_type", "type": "str", "default": None},
        ],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".mzml"]}},
            "steps": [
                {
                    "args": [
                        "binary",
                        "const:-in", "input:spectra",
                        "const:-out", "output_file:spectra:{stem}.tsv",
                        {
                            "when": {"write_msalign1": True},
                            "args": ["const:-out_msalign1", "output_file:spectra:{stem}_ms1.msalign"],
                        },
                        {
                            "when": {"write_msalign2": True},
                            "args": ["const:-out_msalign2", "output_file:spectra:{stem}_ms2.msalign"],
                        },
                        {
                            "when": {"write_feature1": True},
                            "args": ["const:-out_feature1", "output_file:spectra:{stem}_ms1.feature"],
                        },
                        {
                            "when": {"write_feature2": True},
                            "args": ["const:-out_feature2", "output_file:spectra:{stem}_ms2.feature"],
                        },
                        {
                            "when": {"write_deconv_mzml": True},
                            "args": ["const:-out_mzml", "output_file:spectra:{stem}_deconv.mzML"],
                        },
                        "opt_list:-SD:tol=sd_tol",
                        "opt_list:-SD:min_cos=sd_min_cos",
                        {"when": {"iq_type": {"not_equals": "none"}}, "args": ["nonempty:-iq:type=str:iq_type"]},
                    ],
                },
            ],
            "chain": "none",
        },
    )
    out = tmp_path / "out"
    out.mkdir()
    mzml = tmp_path / "sampleA.mzML"
    mzml.write_text("<mzML/>\n", encoding="utf-8")

    fd_build = TOOL_SPECS["flashdeconv"].build_command
    for params in [
        {"binary_path": "FLASHDeconv", "iq_type": "none", "sd_tol": []},
        {
            "binary_path": "FLASHDeconv",
            "write_msalign2": False,
            "write_deconv_mzml": True,
            "sd_tol": ["10.0", "10.0"],
            "sd_min_cos": [],
            "iq_type": "TMT10",
        },
    ]:
        expected = fd_build(dict(params), (mzml,), out)
        actual = spec.build_command(dict(params), (mzml,), out)
        assert actual == expected


_PERC_SPEC_ARGS: dict[str, Any] = {
    "supported_exts": [".pin"],
    "inputs": [{"role": "pin", "type": "file", "extensions": [".pin"]}],
    "params": [
        {"name": "test_fdr", "type": "float", "default": 0.01, "core": True},
        {"name": "train_fdr", "type": "float", "default": 0.01},
        {"name": "max_iter", "type": "int", "default": 10},
        {"name": "threads", "type": "int", "default": None},
        {"name": "seed", "type": "int", "default": 1},
        {"name": "subset_max_train", "type": "int", "default": 0},
        {"name": "only_psms", "type": "bool", "default": False},
        {"name": "picked_protein_fasta", "type": "str", "default": ""},
        {"name": "decoy_prefix", "type": "str", "default": "rev_"},
        {"name": "protein_enzyme", "type": "str", "default": ""},
        {"name": "init_weights", "type": "str", "default": ""},
        {"name": "static_weights", "type": "bool", "default": False},
        {"name": "pep_algorithm", "type": "str", "default": "default"},
    ],
    "steps_decl": {
        "inputs": {"pin": {"suffixes": [".pin"]}},
        "steps": [
            {
                "args": [
                    "binary",
                    "flag:--testFDR=float:test_fdr",
                    "flag:--trainFDR=float:train_fdr",
                    "flag:--maxiter=int:max_iter",
                    "flag:--num-threads=int:threads|8",
                    "flag:--seed=int:seed",
                    "flag:--subset-max-train=int:subset_max_train",
                    "const:--weights", "output_file:weights.tsv",
                    {
                        "when": {"only_psms": True},
                        "args": [
                            "const:--only-psms",
                            "const:--results-psms", "output_file:target_psms.tsv",
                            "const:--decoy-results-psms", "output_file:decoy_psms.tsv",
                        ],
                    },
                    {
                        "when": {"only_psms": False},
                        "args": [
                            "const:--results-peptides", "output_file:target_psms.tsv",
                            "const:--decoy-results-peptides", "output_file:decoy_psms.tsv",
                            "const:--results-psms", "output_file:psm_level_target.tsv",
                            "const:--decoy-results-psms", "output_file:psm_level_decoy.tsv",
                        ],
                    },
                    {
                        "when": {"picked_protein_fasta": {"truthy": True}},
                        "args": [
                            "flag:--picked-protein=str:picked_protein_fasta",
                            "flag:--protein-decoy-pattern=str:decoy_prefix",
                            "const:--results-proteins", "output_file:target_proteins.tsv",
                            "const:--decoy-results-proteins", "output_file:decoy_proteins.tsv",
                            "opt:--protein-enzyme=str:protein_enzyme",
                        ],
                    },
                    {
                        "when": {"init_weights": {"non_blank": True}},
                        "args": [
                            "opt:--init-weights=str:init_weights",
                            "switch:--static=static_weights",
                        ],
                    },
                    "value_flag:pep_algorithm=irls:--irls-pep,pava:--pava-pep,ip:--ip-pep",
                    "input:pin",
                ],
            },
        ],
        "chain": "none",
    },
}


def test_nested_when_groups_and_value_flag_match_percolator_hook(tmp_path: Path) -> None:
    spec = _write_and_load_pack(tmp_path, tool_id="synth-perc", **_PERC_SPEC_ARGS)
    out = tmp_path / "out"
    out.mkdir()
    pin = tmp_path / "hits.pin"
    pin.write_text("SpecId\n", encoding="utf-8")

    perc_build = TOOL_SPECS["percolator"].build_command
    for params in [
        {"binary_path": "/opt/percolator", "init_weights": "   ", "static_weights": True},
        {
            "binary_path": "/opt/percolator",
            "only_psms": True,
            "picked_protein_fasta": "/db.fasta",
            "protein_enzyme": "trypsin",
            "init_weights": "/w.tsv",
            "static_weights": True,
            "pep_algorithm": "pava",
        },
    ]:
        expected = perc_build(dict(params), (pin,), out)
        actual = spec.build_command(dict(params), (pin,), out)
        assert actual == expected


@pytest.mark.parametrize(
    "bad_piece",
    [
        "sibling_binary:",
        "sibling_binary:../evil",
        "sibling_binary:sub/bin",
        "flag:--t=int:threads|notanint",
        "nonempty:--x=bogus:x",
        "bool_pair:-a=x",
        "bool_pair:-a|=x",
        "value_flag:x=",
        "value_flag:x=a:",
        "repeat_flag:--f=bogus:x",
        "split_flag:--m=var_mods",
        "opt_list:--x",
        "attach:-i=:unknown:x",
        {"when": {"x": {"bogus_op": 1}}, "args": ["const:a"]},
        {"when": {}, "args": ["const:a"]},
        {"when": {"x": True}, "args": ["const:a"], "extra_key": 1},
    ],
)
def test_compile_rejects_malformed_new_pieces(bad_piece: Any) -> None:
    adapter = {
        "kind": "steps",
        "inputs": {"a": {"suffixes": [".dat"]}},
        "steps": [{"args": ["binary", bad_piece]}],
    }
    with pytest.raises(DeclarationError):
        steps.build_callbacks(None, "demo", adapter)
