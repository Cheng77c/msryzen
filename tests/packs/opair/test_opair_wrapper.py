"""Wrapper-script and golden dry-run parity tests for the opair pack."""
from __future__ import annotations

import ast
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import checks, hookkit, roots, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ExecutionError
from topdown_agent.service.specs import TOOL_SPECS

REPO_ROOT = Path(__file__).resolve().parents[3]
OPAIR_DIR = REPO_ROOT / "packs" / "opair" / "1.0.0" / "tools" / "opair"
GOLDEN_OPAIR = Path("/share/jubao/refactor-prep/snapshots/l2b-argv/tools/opair.json")
STEPPLAN_GOLDEN = REPO_ROOT / "tests" / "service" / "stepplan_golden" / "golden.json"
FORBIDDEN_IMPORTS = (
    "topdown_agent",
)


def _params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        name: pd.default
        for name, pd in TOOL_SPECS["opair"].param_defs.items()
        if pd.default is not None
    }
    params.update(overrides)
    return params


def _inputs(src: Path, n_mzml: int = 2) -> tuple[Path, ...]:
    src.mkdir(exist_ok=True)
    (src / "psm.tsv").write_text("Spectrum\tPeptide\n", encoding="utf-8")
    (src / "run0.tsv").write_text("scannum\tpeptide\n", encoding="utf-8")
    mzmls: list[Path] = []
    for i in range(n_mzml):
        mz = src / f"run{i}.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        mzmls.append(mz)
    return (src / "psm.tsv", *mzmls, src / "run0.tsv")


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_stub_exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_opair_uses_wrapper_form_without_command_or_progress_hooks() -> None:
    spec = TOOL_SPECS["opair"]
    assert toolsandbox.is_wrapper_pack(spec)
    assert (OPAIR_DIR / "run.py").is_file()
    assert spec.progress_patterns
    assert not (spec.pack.meta.get("hooks") or ())
    assert not (OPAIR_DIR / "hooks.py").exists()


def test_wrapper_script_uses_stdlib_only() -> None:
    tree = ast.parse((OPAIR_DIR / "run.py").read_text(encoding="utf-8"))
    imported = [
        f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    imported += [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []


def test_file_list_names_the_mzml_links_in_the_output_dir(tmp_path: Path) -> None:
    out = tmp_path / "out"
    res = wrapper_exec.dry_run(TOOL_SPECS["opair"], _params(), _inputs(tmp_path / "src"), out)
    expected = f"{out.resolve() / 'run0.mzML'}\n{out.resolve() / 'run1.mzML'}\n"
    assert res.files["filelist_opair.txt"] == expected
    assert (out / "filelist_opair.txt").read_text(encoding="utf-8") == expected


def test_inline_glycan_list_is_written_to_a_file_passed_as_g(tmp_path: Path) -> None:
    out = tmp_path / "out"
    res = wrapper_exec.dry_run(
        TOOL_SPECS["opair"],
        _params(glyco_db="HexNAc(1), HexNAc(1)Hex(1)"),
        _inputs(tmp_path / "src"),
        out,
    )
    assert res.files["glyco_db.txt"] == "HexNAc(1)\nHexNAc(1)Hex(1)\n"
    argv = list(res.steps[-1]["run"])
    assert argv[argv.index("-g") + 1] == str(out.resolve() / "glyco_db.txt")


def test_psm_tables_are_copied_not_linked(tmp_path: Path) -> None:
    out = tmp_path / "out"
    wrapper_exec.dry_run(TOOL_SPECS["opair"], _params(), _inputs(tmp_path / "src"), out)
    for name in ("psm.tsv", "run0.tsv"):
        staged = out / name
        assert staged.is_file() and not staged.is_symlink()


def test_each_mzml_gets_a_link_and_a_pairscans_step_before_cmd(tmp_path: Path) -> None:
    out = tmp_path / "out"
    res = wrapper_exec.dry_run(TOOL_SPECS["opair"], _params(), _inputs(tmp_path / "src", n_mzml=3), out)
    assert res.kind == "plan"
    kinds = ["Link" if "link" in step else "Run" for step in res.steps]
    assert kinds == ["Link", "Run"] * 3 + ["Run"]
    links = [step for step in res.steps if "link" in step]
    assert [step["link"] for step in links] == [str(out.resolve() / f"run{i}.mzML") for i in range(3)]
    pairs = [step["run"] for step in res.steps if "run" in step][:-1]
    assert all("org.nesvilab.fragpipe.util.PairScans" in argv for argv in pairs)
    assert res.steps[-1]["run"][1].endswith("CMD.dll")


def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with hookkit.preview():
        cmd = TOOL_SPECS["opair"].build_command(
            _params(glyco_db="HexNAc(1),Hex(1)"),
            _inputs(tmp_path / "src"),
            out,
        )
    assert cmd and "--context" in cmd
    assert not out.exists()


def test_dry_run_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(glyco_db="HexNAc(1),Hex(1)")
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path / "src")
    outside = _tree(tmp_path)
    wrapper_exec.dry_run(TOOL_SPECS["opair"], params, inputs, tmp_path / "out")
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_wrapper_rejects_peptide_only_tsv_with_verbatim_message(tmp_path: Path) -> None:
    from topdown_agent.service.models import InputError

    src = tmp_path / "src"
    src.mkdir()
    pep = src / "peptide.tsv"
    pep.write_text("Peptide\nPEPTIDEK\n", encoding="utf-8")
    mz = src / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    expected_msg = r"^step 'opair' \[inputs\.groups\.psm\]: opair requires psm\.tsv \+ at least one mzML$"
    with pytest.raises(InputError, match=expected_msg):
        checks.validate_inputs(TOOL_SPECS["opair"], (pep, mz), _params())
    with pytest.raises(ExecutionError, match=r"opair requires psm\.tsv \+ at least one mzML input"):
        wrapper_exec.dry_run(TOOL_SPECS["opair"], _params(), (pep, mz), tmp_path / "out")


def test_declarative_progress_patterns_match_opair_markers() -> None:
    spec = TOOL_SPECS["opair"]
    matched = [
        ("Welcome to O-Pair", "running"),
        ("Localizing 1200 PSMs in run_a", "running"),
        ("Processed 500 PSMs", "running"),
        ("Localization of glycans finished for run_a", "running"),
        ("Run finished", "completed"),
    ]
    ignored = [
        "Reading psm.tsv",
        "Loading LCMS file list",
        "Parsing scan pair table for run_a",
        "Writing output files",
        "Please fix the provided file path(s)",
        "",
        "Unhandled exception. System.IO.FileNotFoundException: Could not load file",
    ]
    for line, expected_status in matched:
        prog = checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 12.5)
        assert prog is not None and prog.tool == "opair" and prog.message == line
        assert prog.status == expected_status
    for line in ignored:
        assert checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 12.5) is None


def test_stepplan_golden_parity(tmp_path: Path) -> None:
    golden = json.loads(STEPPLAN_GOLDEN.read_text(encoding="utf-8"))["opair"]
    root = tmp_path / "case"
    (root / "rep").mkdir(parents=True)
    (root / "spec").mkdir(parents=True)
    psm = root / "rep" / "psm.tsv"
    run_tsv = root / "rep" / "s1.tsv"
    mz = root / "spec" / "s1.mzML"
    tsv_body = "Spectrum\tPeptide\tAssigned Modifications\tProtein\nx.1.1.2\tPEPTIDEK\t\tsp|P1|A\n"
    psm.write_text(tsv_body, encoding="utf-8")
    run_tsv.write_text(tsv_body, encoding="utf-8")
    mz.write_text('<?xml version="1.0"?>\n<mzML></mzML>\n', encoding="utf-8")
    out = root / "out"
    out.mkdir()

    res = wrapper_exec.dry_run(
        TOOL_SPECS["opair"],
        _params(binary_path="/opt/golden/bin/philosopher"),
        (psm, run_tsv, mz),
        out,
    )
    raw_fp = roots.resolve_ref("fragpipe", "") or ""
    fptools = raw_fp.replace(os.sep, "/") if os.sep != "/" else raw_fp
    expected_chain = golden["argv"][2].replace("{sep}", os.pathsep).replace("{fptools}", fptools)
    norm_runs = [
        " ".join(str(a).replace(str(root.resolve()), "{root}") for a in step["run"])
        for step in res.steps
        if "run" in step
    ]
    assert len(norm_runs) == 2
    assert norm_runs[0] in expected_chain
    assert norm_runs[1] in expected_chain


@pytest.mark.skipif(not GOLDEN_OPAIR.is_file(), reason="l2b-argv golden snapshot not present")
def test_wrapper_dry_run_matches_all_l2b_golden_cases() -> None:
    """Every valid l2b-argv golden case matches inner steps, env, and files_written byte-for-byte."""
    import importlib

    assert toolsandbox.is_wrapper_pack(TOOL_SPECS["opair"])
    golden_dir = str(REPO_ROOT / "scripts" / "golden")
    if golden_dir not in sys.path:
        sys.path.insert(0, golden_dir)
    import _sections  # type: ignore[import-not-found]  # reason: script path injected dynamically
    import capture_tooldefs as ct  # type: ignore[import-not-found]  # reason: script path injected dynamically

    gold_text = ct._apply_golden_updates(
        "tools/opair.json",
        ct._renamed("tools/opair.json", GOLDEN_OPAIR.read_text(encoding="utf-8"), ct._pack_path_rewrites(REPO_ROOT)),
    )
    gold_doc = json.loads(gold_text)

    _sections.setup(REPO_ROOT)
    now_doc = _sections.tool_section("opair", REPO_ROOT)

    gold_by_id = {c["id"]: c for c in gold_doc["cases"]}
    now_by_id = {c["id"]: c for c in now_doc["cases"]}
    assert set(now_by_id) == set(gold_by_id)

    for cid, g_case in sorted(gold_by_id.items()):
        n_case = now_by_id[cid]
        assert n_case.get("normalize_errors") == g_case.get("normalize_errors"), cid
        assert n_case.get("files_written") == g_case.get("files_written"), cid
        assert n_case.get("wrapper_file_diffs", []) == [], cid
        assert (n_case.get("env") or {}) == (g_case.get("env") or {}), cid
        if g_case.get("error") is not None:
            assert n_case.get("error") is not None, cid
            assert n_case["error"]["type"] == g_case["error"]["type"], (cid, n_case["error"])
            assert n_case["error"]["message"] == g_case["error"]["message"], (cid, n_case["error"])
        else:
            assert n_case.get("error") is None, (cid, n_case.get("error"))
            assert n_case.get("result") == g_case.get("result"), cid
    importlib.invalidate_caches()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell stubs")
def test_formal_wrapper_runs_pairscans_and_dotnet_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formal execution links mzML, runs PairScans, then runs dotnet CMD.dll with expected argv."""
    import subprocess

    bin_dir = tmp_path / "opt_stubs"
    log_file = tmp_path / "out" / "invocations.log"
    fake_java = _make_stub_exe(bin_dir / "fake_java.sh", f'echo "JAVA:$*" >> "{log_file}"')
    fake_dotnet = _make_stub_exe(
        bin_dir / "fake_dotnet.sh",
        f'echo "DOTNET:$*" >> "{log_file}"\nprintf "Spectrum\\tPeptide\\ns1\\tPEP\\n" > psm.tsv',
    )
    fake_cmd = bin_dir / "CMD.dll"
    fake_cmd.write_text("dll", encoding="utf-8")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(bin_dir)]))

    out = tmp_path / "out"
    inputs = _inputs(tmp_path / "src", n_mzml=1)
    params = _params(
        binary_path=str(fake_cmd),
        dotnet_bin=str(fake_dotnet),
        java_bin=str(fake_java),
        threads=4,
    )
    from topdown_agent.service.executors import script_support

    cmd = TOOL_SPECS["opair"].build_command(params, inputs, out)
    proc = subprocess.run(
        cmd, cwd=str(out), env=script_support.wrapper_script_env(os.environ),
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "run0.mzML").is_symlink()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("JAVA:") and "org.nesvilab.fragpipe.util.PairScans" in lines[0]
    assert lines[1].startswith("DOTNET:") and str(fake_cmd) in lines[1]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
def test_wrapper_refuses_planted_symlink_in_output_dir(tmp_path: Path) -> None:
    """Wrapper refuses to write through a planted symlink in output_dir."""
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "target.txt"
    victim.write_text("SAFE", encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()
    (out / "filelist_opair.txt").symlink_to(victim)
    with pytest.raises(ExecutionError):
        wrapper_exec.dry_run(
            TOOL_SPECS["opair"],
            _params(binary_path="/bin/true", glyco_db="O-Glyco", ms2_tol=20),
            _inputs(tmp_path / "src", n_mzml=1),
            out,
        )
    assert victim.read_text(encoding="utf-8") == "SAFE"
    assert not (outside / "filelist_opair.txt").exists()


def test_mount_roots_exposes_dotnet_runtime_dir_not_only_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mounting only dotnet/dotnet hides host/fxr inside bwrap and crashes .NET 6 CMD.dll."""
    from topdown_agent.service import toolsandbox_mounts

    dotnet_root = tmp_path / "dotnet"
    (dotnet_root / "host" / "fxr" / "6.0.36").mkdir(parents=True)
    (dotnet_root / "dotnet").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"dotnet": str(dotnet_root)})

    mounts, mounted = toolsandbox_mounts.resolve_mount_roots(TOOL_SPECS["opair"])
    assert str(dotnet_root.resolve()) in mounts, mounts
    assert mounted == {"dotnet": str(dotnet_root)}

