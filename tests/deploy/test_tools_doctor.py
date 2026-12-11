from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from topdown_agent.tools_doctor import (
    RUNTIME_PROBES,
    Probe,
    build_wine_probes,
    run_doctor,
)

REPO = Path(__file__).resolve().parents[2]


def _via_launcher(monkeypatch, fake_run) -> None:
    """Answer the doctor's runs with `fake_run(argv) -> CompletedProcess`."""
    from topdown_agent import tools_doctor
    from topdown_agent.platform_layer import proc

    def run_sync(argv, **kwargs):
        done = fake_run(list(argv), **kwargs)
        return (
            proc.Outcome(reason=proc.EXITED, exit_code=done.returncode, wall_seconds=0.0),
            done.stdout.encode(),
            done.stderr.encode(),
        )

    monkeypatch.setattr(tools_doctor.proc, "run_sync", run_sync)


def test_runtime_probes_cover_generic_runtimes_without_analysis_tools() -> None:
    names = {spec.name for spec in RUNTIME_PROBES}
    assert names == {"wine", "java", "dotnet8", "rscript"}


@pytest.mark.parametrize("custom_prefix", [False, True], ids=["home-default", "environment"])
def test_wine_prefix_probe_uses_current_environment(tmp_path, monkeypatch, custom_prefix):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    prefix = tmp_path / "custom-wine" if custom_prefix else home / ".wine"
    if custom_prefix:
        monkeypatch.setenv("WINEPREFIX", str(prefix))
    else:
        monkeypatch.delenv("WINEPREFIX", raising=False)
    prefix.mkdir(parents=True)
    probe = next(probe for probe in build_wine_probes() if probe.name == "wine-prefix")

    report = run_doctor(probes=(probe,), root=Path("/"), execute=False)

    assert report["ok"] is True
    assert report["checks"][0]["artifact"] == str(prefix)


@pytest.mark.parametrize("custom_prefix", [False, True], ids=["home-default", "environment"])
def test_smoke_command_uses_current_wine_prefix(tmp_path, monkeypatch, custom_prefix):
    from topdown_agent import tools_doctor

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    prefix = tmp_path / "custom-wine" if custom_prefix else home / ".wine"
    if custom_prefix:
        monkeypatch.setenv("WINEPREFIX", str(prefix))
    else:
        monkeypatch.delenv("WINEPREFIX", raising=False)
    binary_dir = tmp_path / "tool-bin"
    binary_dir.mkdir()
    binary = binary_dir / "tool"
    binary.write_text("synthetic tool", encoding="utf-8")
    observed = []

    def fake_run(argv, *, timeout, env):
        observed.append(env["WINEPREFIX"])
        return 0, "ok"

    monkeypatch.setattr(tools_doctor, "_run", fake_run)
    probe = Probe(name="example", artifact=str(binary), command=("{artifact}",))

    assert run_doctor(probes=(probe,), root=Path("/"))["ok"] is True
    assert observed == [str(prefix)]


def test_missing_required_artifact_fails_without_executing(tmp_path: Path) -> None:
    report = run_doctor(
        probes=(
            Probe(
                name="missing",
                artifact="/opt/missing/tool",
                command=("{artifact}", "--version"),
            ),
        ),
        root=tmp_path,
    )

    assert report["ok"] is False
    assert report["summary"] == {"passed": 0, "failed": 1, "total": 1}
    assert report["checks"][0]["status"] == "fail"
    assert report["checks"][0]["reason"] == "artifact is missing"


def test_unresolved_dynamic_library_fails_even_when_tool_runs(
    tmp_path: Path, monkeypatch
) -> None:
    binary = tmp_path / "opt" / "example" / "tool"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"\x7fELFbinary")
    binary.chmod(0o755)

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout="libmissing.so => not found\n",
                stderr="",
            )
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="example 1.2.3\n",
            stderr="",
        )

    _via_launcher(monkeypatch, fake_run)
    report = run_doctor(
        probes=(
            Probe(
                name="example",
                artifact="/opt/example/tool",
                command=("{artifact}", "--version"),
                expected_output=r"1\.2\.3",
                dynamic=True,
            ),
        ),
        root=tmp_path,
    )

    assert report["ok"] is False
    assert report["checks"][0]["reason"] == "unresolved dynamic libraries"
    assert report["checks"][0]["missing_libraries"] == ["libmissing.so"]


def test_success_report_does_not_include_tool_output(
    tmp_path: Path, monkeypatch
) -> None:
    binary = tmp_path / "opt" / "example" / "tool"
    binary.parent.mkdir(parents=True)
    binary.write_text("binary", encoding="utf-8")
    binary.chmod(0o755)

    _via_launcher(
        monkeypatch,
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv,
            0,
            stdout="example 1.2.3 provider-secret-must-not-be-reported\n",
            stderr="",
        ),
    )
    report = run_doctor(
        probes=(
            Probe(
                name="example",
                artifact="/opt/example/tool",
                command=("{artifact}", "--version"),
                expected_output=r"1\.2\.3",
            ),
        ),
        root=tmp_path,
    )

    assert report["ok"] is True
    assert "output" not in report["checks"][0]
    assert "provider-secret" not in str(report)


def test_version_mismatch_fails_even_when_usage_output_matches(
    tmp_path: Path, monkeypatch
) -> None:
    binary = tmp_path / "opt" / "example" / "tool"
    binary.parent.mkdir(parents=True)
    binary.write_text("binary", encoding="utf-8")
    binary.chmod(0o755)
    _via_launcher(
        monkeypatch,
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv,
            0,
            stdout="Usage: example\nVersion: 2.0.0\n",
            stderr="",
        ),
    )

    report = run_doctor(
        probes=(
            Probe(
                name="example",
                artifact="/opt/example/tool",
                command=("{artifact}", "--help"),
                expected_output=r"Usage: example",
                expected_version="1.2.3",
                version_output=r"1\.2\.3",
            ),
        ),
        root=tmp_path,
    )

    assert report["ok"] is False
    assert report["checks"][0]["reason"] == "expected version output is missing"


@pytest.mark.parametrize(
    ("stdout", "expect_ok"),
    [
        ("sage 0.14.6\n", True),
        ("sage 0.14.7\n", True),
        ("sage 0.13.9\n", False),
    ],
)
def test_pack_smoke_regex_handles_sage_patch_skew(
    tmp_path: Path,
    monkeypatch,
    stdout: str,
    expect_ok: bool,
) -> None:
    suite_doc = yaml.safe_load((REPO / "packs/sage/0.14.7/suite.yml").read_text(encoding="utf-8"))
    smoke = suite_doc["probe"]["smoke"]
    binary = tmp_path / "bin" / "sage"
    binary.parent.mkdir(parents=True)
    binary.write_text("binary", encoding="utf-8")
    binary.chmod(0o755)

    _via_launcher(
        monkeypatch,
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr=""),
    )
    probe = Probe(
        name="sage",
        artifact=str(binary),
        command=("{artifact}", *smoke["args"]),
        expected_output=smoke["expect_regex"],
        executable=True,
    )
    report = run_doctor(probes=(probe,), root=Path("/"))
    assert report["ok"] is expect_ok, report


def test_unsafe_backreference_smoke_regex_fails_closed(tmp_path: Path, monkeypatch) -> None:
    binary = tmp_path / "tool"
    binary.write_text("binary", encoding="utf-8")
    binary.chmod(0o755)
    _via_launcher(
        monkeypatch,
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout="aa\n", stderr=""),
    )
    probe = Probe(name="evil", artifact=str(binary), command=("{artifact}",), expected_output=r"(a+)\1")
    report = run_doctor(probes=(probe,), root=Path("/"))
    assert report["ok"] is False
    assert "backreference" in report["checks"][0]["reason"]
