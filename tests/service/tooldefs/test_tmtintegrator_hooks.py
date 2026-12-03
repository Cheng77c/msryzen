"""tmtintegrator hooks: what build_command does that a declaration cannot.

The argv and the config file are pinned by the l2b-argv golden (capture_tooldefs.py
check); these tests pin the reasons the builder stays a hook (L2b §3.4): a config
file with derived keys, a psm.tsv copy with a backfilled column, and a heap sized at
build time.
"""
from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import hookkit
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("tmtintegrator")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["tmtintegrator"].param_defs.items()
              if pd.default is not None}
    params.update(annotation_file="/data/annotation.txt", ram_gb=8)
    params.update(overrides)
    return params


def _psm(path: Path, header: str = "Spectrum\tProbability", row: str = "s1\t0.99") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{header}\n{row}\n")
    return path


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    return out


def _config(out: Path) -> dict:
    return yaml.safe_load((out / "tmt-i_config.yml").read_text())["tmtintegrator"]


@pytest.mark.usefixtures("roomy_host_memory")
def test_config_derives_subplex_and_label_mass_from_plex_size(tmp_path: Path) -> None:
    out = _out(tmp_path)
    argv = HOOKS.build_command(_params(channel_num=16, ref_tag="ref"), (_psm(tmp_path / "exp" / "psm.tsv"),), out)
    conf = _config(out)
    assert conf["light_subplex"] == "16:ref"
    assert conf["label_masses"] == 304.20715
    assert conf["output"] == str(out)
    assert argv[argv.index("-jar") + 2] == str(out / "tmt-i_config.yml")


@pytest.mark.usefixtures("roomy_host_memory")
def test_extra_params_land_in_the_config_as_yaml_scalars(tmp_path: Path) -> None:
    out = _out(tmp_path)
    HOOKS.build_command(_params(extra_params="best_psm = false; min_ntt = 2; mod_tag = S(79.9663)"),
                        (_psm(tmp_path / "exp" / "psm.tsv"),), out)
    conf = _config(out)
    assert (conf["best_psm"], conf["min_ntt"], conf["mod_tag"]) == (False, 2, "S(79.9663)")


@pytest.mark.usefixtures("roomy_host_memory")
def test_psm_without_probability_is_copied_with_the_column_backfilled(tmp_path: Path) -> None:
    out = _out(tmp_path)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    argv = HOOKS.build_command(_params(), (src,), out)
    copy_path = out / "exp" / "psm.tsv"
    assert copy_path.read_text() == "Spectrum\tPeptideProphet Probability\tProbability\ns1\t0.97\t0.97\n"
    assert not copy_path.is_symlink()
    assert src.read_text() == "Spectrum\tPeptideProphet Probability\ns1\t0.97\n"
    assert argv[-1] == str(copy_path)


@pytest.mark.usefixtures("roomy_host_memory")
def test_psm_with_probability_is_passed_as_is_and_others_are_dropped(tmp_path: Path) -> None:
    out = _out(tmp_path)
    psm = _psm(tmp_path / "exp" / "psm.tsv")
    protein = _psm(tmp_path / "exp" / "protein.tsv")
    argv = HOOKS.build_command(_params(), (psm, protein), out)
    assert argv[-1] == str(psm) and str(protein) not in argv
    assert not (out / "exp").exists()


@pytest.mark.usefixtures("roomy_host_memory")
def test_patched_copies_of_same_named_folders_do_not_collide(tmp_path: Path) -> None:
    out = _out(tmp_path)
    header = "Spectrum\tPeptideProphet Probability"
    psms = (_psm(tmp_path / "a" / "exp" / "psm.tsv", header), _psm(tmp_path / "b" / "exp" / "psm.tsv", header))
    argv = HOOKS.build_command(_params(), psms, out)
    assert argv[-2:] == [str(out / "exp" / "psm.tsv"), str(out / "exp_1" / "psm.tsv")]


@pytest.mark.usefixtures("roomy_host_memory")
def test_heap_follows_ram_gb_when_memory_allows(tmp_path: Path) -> None:
    argv = HOOKS.build_command(_params(ram_gb=12), (_psm(tmp_path / "exp" / "psm.tsv"),), _out(tmp_path))
    assert argv[1] == "-Xmx12G"


@pytest.mark.usefixtures("roomy_host_memory")
def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = _out(tmp_path)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    with hookkit.preview():
        argv = HOOKS.build_command(_params(), (src,), out)
    assert list(out.iterdir()) == []
    assert argv[-1] == str(out / "exp" / "psm.tsv")


@pytest.mark.usefixtures("roomy_host_memory")
def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(extra_params="min_ntt = 2")
    before = copy.deepcopy(params)
    out = _out(tmp_path)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    outside = _tree(tmp_path)
    HOOKS.build_command(params, (src,), out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
