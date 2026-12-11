"""tmtintegrator wrapper, progress, and graph preflight contract tests."""
from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import checks, hookkit
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import ParamError
from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["tmtintegrator"]


def _params(**overrides: object) -> dict:
    params = {
        name: pd.default
        for name, pd in SPEC.param_defs.items()
        if pd.default is not None
    }
    params.update(annotation_file="/data/annotation.txt", ram_gb=8)
    params.update(overrides)
    return params


def _psm(path: Path, header: str = "Spectrum\tProbability", row: str = "s1\t0.99") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    return path


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    return out


def _config(out: Path) -> dict:
    return yaml.safe_load((out / "tmt-i_config.yml").read_text(encoding="utf-8"))["tmtintegrator"]


@pytest.mark.usefixtures("roomy_host_memory")
def test_config_derives_subplex_and_label_mass_from_plex_size(tmp_path: Path) -> None:
    out = _out(tmp_path)
    dry = wrapper_exec.dry_run(SPEC, _params(channel_num=16, ref_tag="ref"), (_psm(tmp_path / "exp" / "psm.tsv"),), out)
    conf = _config(out)
    assert conf["light_subplex"] == "16:ref"
    assert conf["label_masses"] == 304.20715
    assert conf["output"] == str(out.resolve())
    argv = list(dry.inner_argv)
    assert argv[argv.index("-jar") + 2] == str(out.resolve() / "tmt-i_config.yml")


@pytest.mark.usefixtures("roomy_host_memory")
def test_extra_params_land_in_the_config_as_yaml_scalars(tmp_path: Path) -> None:
    out = _out(tmp_path)
    wrapper_exec.dry_run(
        SPEC,
        _params(extra_params="best_psm = false; min_ntt = 2; mod_tag = S(79.9663)"),
        (_psm(tmp_path / "exp" / "psm.tsv"),),
        out,
    )
    conf = _config(out)
    assert (conf["best_psm"], conf["min_ntt"], conf["mod_tag"]) == (False, 2, "S(79.9663)")


@pytest.mark.usefixtures("roomy_host_memory")
def test_psm_without_probability_is_copied_with_the_column_backfilled(tmp_path: Path) -> None:
    out = _out(tmp_path)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    dry = wrapper_exec.dry_run(SPEC, _params(), (src,), out)
    copy_path = out / "exp" / "psm.tsv"
    expected_tsv = "Spectrum\tPeptideProphet Probability\tProbability\ns1\t0.97\t0.97\n"
    assert copy_path.read_text(encoding="utf-8") == expected_tsv
    assert not copy_path.is_symlink()
    assert src.read_text(encoding="utf-8") == "Spectrum\tPeptideProphet Probability\ns1\t0.97\n"
    assert dry.inner_argv[-1] == str(copy_path.resolve())


@pytest.mark.usefixtures("roomy_host_memory")
def test_psm_with_probability_is_passed_as_is_and_others_are_dropped(tmp_path: Path) -> None:
    out = _out(tmp_path)
    psm = _psm(tmp_path / "exp" / "psm.tsv")
    protein = _psm(tmp_path / "exp" / "protein.tsv")
    dry = wrapper_exec.dry_run(SPEC, _params(), (psm, protein), out)
    assert dry.inner_argv[-1] == str(psm) and str(protein) not in dry.inner_argv
    assert not (out / "exp").exists()


@pytest.mark.usefixtures("roomy_host_memory")
def test_patched_copies_of_same_named_folders_do_not_collide(tmp_path: Path) -> None:
    out = _out(tmp_path)
    header = "Spectrum\tPeptideProphet Probability"
    psms = (_psm(tmp_path / "a" / "exp" / "psm.tsv", header), _psm(tmp_path / "b" / "exp" / "psm.tsv", header))
    dry = wrapper_exec.dry_run(SPEC, _params(), psms, out)
    assert list(dry.inner_argv[-2:]) == [
        str((out / "exp" / "psm.tsv").resolve()),
        str((out / "exp_1" / "psm.tsv").resolve()),
    ]


@pytest.mark.usefixtures("roomy_host_memory")
@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("oops", "extra_params entry must be 'key = value', got: 'oops'"),
        ("= 3", "extra_params entry has an empty key: '= 3'"),
    ],
)
def test_malformed_extra_params_are_param_errors_with_verbatim_text(
    tmp_path: Path, extra: str, message: str,
) -> None:
    with pytest.raises(ParamError) as exc:
        wrapper_exec.dry_run(SPEC, _params(extra_params=extra), (_psm(tmp_path / "exp" / "psm.tsv"),), _out(tmp_path))
    assert str(exc.value) == message


@pytest.mark.usefixtures("roomy_host_memory")
@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("channel_num", "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"),
        ("min_pep_prob", "float() argument must be a string or a real number, not 'NoneType'"),
    ],
)
def test_null_numeric_param_is_a_param_error_with_verbatim_text(tmp_path: Path, name: str, message: str) -> None:
    with pytest.raises(ParamError) as exc:
        wrapper_exec.dry_run(SPEC, _params(**{name: None}), (_psm(tmp_path / "exp" / "psm.tsv"),), _out(tmp_path))
    assert str(exc.value) == message


def test_wrapper_declares_the_post_approval_validate_entry() -> None:
    assert SPEC.pack is not None
    assert SPEC.pack.meta["run"]["validate"] is True


@pytest.mark.usefixtures("roomy_host_memory")
def test_heap_follows_ram_gb_when_memory_allows(tmp_path: Path) -> None:
    dry = wrapper_exec.dry_run(SPEC, _params(ram_gb=12), (_psm(tmp_path / "exp" / "psm.tsv"),), _out(tmp_path))
    assert dry.inner_argv[1] == "-Xmx12G"
    assert dry.env.get("MSRYZEN_HEAP_MB") == "12288"


@pytest.mark.usefixtures("roomy_host_memory")
def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = _out(tmp_path)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    with hookkit.preview():
        argv = SPEC.build_command(_params(), (src,), out)
    assert list(out.iterdir()) == []
    # The wrapper derives the patched copy at run time; the preview argv names the psm it patches.
    assert argv[argv.index("--context") + 2:] == [str(src)]


@pytest.mark.usefixtures("roomy_host_memory")
def test_dry_run_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(extra_params="min_ntt = 2")
    before = copy.deepcopy(params)
    out = _out(tmp_path)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    outside = _tree(tmp_path)
    wrapper_exec.dry_run(SPEC, params, (src,), out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_wrapper_script_imports_no_topdown_agent_layer() -> None:
    assert SPEC.pack is not None
    script_path = SPEC.pack.tool_dir / SPEC.pack.meta["run"]["script"]
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    imported = [
        f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    ]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith("topdown_agent")] == []


def test_declarative_progress_patterns_parse_milestones() -> None:
    p_run = checks.parse_progress(SPEC, "2026-07-27 08:06:24 [INFO] - Aggregating to protein level", {}, "", 12.5)
    assert p_run is not None
    assert p_run.status == "running"
    assert p_run.message == "Aggregating to protein level"
    assert p_run.timestamp

    p_done = checks.parse_progress(SPEC, "2026-07-27 08:06:27 [INFO] - Done: all reports", {}, "", 12.5)
    assert p_done is not None
    assert p_done.status == "completed"
    assert p_done.message == "Done: all reports"

    assert checks.parse_progress(SPEC, "2026-07-27 08:06:23 [INFO] - Reading the annotation", {}, "", 12.5) is None
    assert checks.parse_progress(SPEC, "2026-07-27 08:06:23 [WARN] - PSM file is empty", {}, "", 12.5) is None


def _run_script(tmp_path: Path, out: Path, psm: Path) -> subprocess.CompletedProcess[str]:
    assert SPEC.pack is not None
    script = SPEC.pack.tool_dir / SPEC.pack.meta["run"]["script"]
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps({"params": _params(), "output_dir": str(out), "binary": "/nonexistent.jar",
                               "launcher": "/nonexistent-java"}), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script), "--context", str(ctx), str(psm)],
        env=script_support.wrapper_script_env(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )


def test_real_run_refuses_to_write_the_config_through_a_symlink(tmp_path: Path) -> None:
    out = _out(tmp_path)
    victim = tmp_path / "victim.yml"
    victim.write_text("keep\n", encoding="utf-8")
    (out / "tmt-i_config.yml").symlink_to(victim)
    proc = _run_script(tmp_path, out, _psm(tmp_path / "exp" / "psm.tsv"))
    assert proc.returncode == 1
    expected = (
        "refusing to write through symlink or junction: tmt-i_config.yml"
        if os.name == "nt"
        else "refusing to write through symlink: tmt-i_config.yml"
    )
    assert proc.stderr.strip().splitlines()[-1] == expected
    assert victim.read_text(encoding="utf-8") == "keep\n"


def test_real_run_refuses_a_symlinked_copy_folder(tmp_path: Path) -> None:
    out = _out(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (out / "exp").symlink_to(elsewhere, target_is_directory=True)
    src = _psm(tmp_path / "exp" / "psm.tsv", "Spectrum\tPeptideProphet Probability", "s1\t0.97")
    proc = _run_script(tmp_path, out, src)
    assert proc.returncode == 1
    expected = (
        "path refused: symlink or junction component 'exp'"
        if os.name == "nt"
        else "path refused: symlink or non-directory component 'exp'"
    )
    assert proc.stderr.strip().splitlines()[-1] == expected
    assert list(elsewhere.iterdir()) == []
