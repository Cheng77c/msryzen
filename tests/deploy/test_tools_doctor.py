from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from topdown_agent.tools_doctor import Probe, REQUIRED_PROBES, run_doctor



def _via_launcher(monkeypatch, fake_run) -> None:
    """Answer the doctor's runs with `fake_run(argv) -> CompletedProcess`.

    The smoke run and ldd go through platform_layer.proc (desk-S2B1), so the
    stand-in sits there; the doctor's own handling of the result is real."""
    from topdown_agent import tools_doctor
    from topdown_agent.platform_layer import proc

    def run_sync(argv, **kwargs):
        done = fake_run(list(argv), **kwargs)
        return (proc.Outcome(reason=proc.EXITED, exit_code=done.returncode, wall_seconds=0.0),
                done.stdout.encode(), done.stderr.encode())

    monkeypatch.setattr(tools_doctor.proc, "run_sync", run_sync)

def test_required_inventory_covers_full_release_gate() -> None:
    names = {probe.name for probe in REQUIRED_PROBES}
    assert {
        "wine",
        "msconvert",
        "topfd",
        "toppic",
        "flashdeconv",
        "pbfgen",
        "promex",
        "mspathfindert",
        "java",
        "fragpipe",
        "msfragger",
        "ionquant",
        "diann",
        "percolator",
        "philosopher",
        "msbooster",
        "dotnet8",
        "maxquant",
        "wine-prefix",
        "openms-data",
        "toppic-libraries",
    } <= names


def test_msconvert_probe_matches_the_packaged_proteowizard_release() -> None:
    probe = next(probe for probe in REQUIRED_PROBES if probe.name == "msconvert")

    assert probe.expected_version == "3.0.26058"
    assert probe.version_output == r"ProteoWizard release:\s*3\.0\.26058\b"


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
    probe = next(probe for probe in REQUIRED_PROBES if probe.name == "wine-prefix")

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
    binary = tmp_path / "tool"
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
    binary.write_text("binary", encoding="utf-8")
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
