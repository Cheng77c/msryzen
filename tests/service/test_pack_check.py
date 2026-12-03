"""The check program: can this machine start a registered tool, and if not, why."""
from __future__ import annotations


import re
import sys
from pathlib import Path

import pytest
import yaml

from topdown_agent.service.pack_check import _param_path_hint, _read_example, check_environment

# A program that exists here. Windows has no /bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"


def test_an_executable_on_disk_is_available() -> None:
    a = check_environment(_TRUE, None)
    assert a.available and a.reasons == ()


def test_a_bare_name_is_looked_up_on_path() -> None:
    assert check_environment("true", None).available


def test_a_missing_binary_says_so(tmp_path: Path) -> None:
    a = check_environment(str(tmp_path / "nope"), None)
    assert not a.available and "找不到程序" in a.reasons[0]


def test_a_missing_binary_is_a_checked_answer_not_an_unknown_one(tmp_path: Path) -> None:
    """"Not installed" and "cannot tell" must not collapse into one value.

    This is the half that gives `verified` its meaning: the check DID look and
    the program is genuinely absent, so the answer is checked (verified=True)
    even though it is negative.
    """
    assert check_environment(str(tmp_path / "nope"), None).verified


def test_declaring_a_shell_is_reported_as_unverified(tmp_path: Path) -> None:
    """D116: `default_binary: /bin/bash` hides the real program in the argv.

    Measured before the fix: a pack whose inline script pointed at
    /usr/share/.../maracluster and one pointing at /nonexistent both loaded as
    `available=True, reasons=()` — word for word. The shell always exists, so
    the check was answering a question nobody asked. It now refuses to claim
    either way: `available` is conservative and `verified` says why.
    """
    for shell in ("/bin/bash", "bash", "/bin/sh"):
        a = check_environment(shell, None)
        assert not a.available, shell
        assert not a.verified, shell
        assert "无法确认依赖" in a.reasons[0], shell
        # It must point at the writable fix, not just refuse.
        assert "script:" in a.reasons[0], shell


def test_an_interpreter_that_is_not_a_shell_is_unaffected() -> None:
    """`percolator-to-pepxml` declares `java` and builds `java -cp jar class`.

    The rule is about shells, not about interpreters in general: java's
    presence really does gate that tool, so checking it is honest.
    """
    a = check_environment("java", None)
    assert a.verified


def test_a_tool_that_only_reaches_bash_at_runtime_is_unaffected() -> None:
    """`easypqp` returns `["bash", "-c", chained]` from build_command.

    That bash is written by the product at run time, not declared in a
    manifest — the distinction the rule turns on is who wrote it. Measured
    across every source before the rule went in: no in-tree spec and no repo
    toolpack declares a shell, so this costs nothing.
    """
    a = check_environment("easypqp", None)
    assert a.verified


def test_a_non_executable_binary_without_launcher_is_unavailable(tmp_path: Path) -> None:
    f = tmp_path / "tool"
    f.write_text("#!/bin/sh\n")
    f.chmod(0o644)
    a = check_environment(str(f), None)
    assert not a.available and "执行权限" in a.reasons[0]


def test_an_artifact_run_through_a_launcher_need_not_be_executable(tmp_path: Path) -> None:
    jar = tmp_path / "tool.jar"
    jar.write_text("x")
    assert check_environment(str(jar), "/bin/sh").available


def test_a_missing_launcher_says_so(tmp_path: Path) -> None:
    jar = tmp_path / "tool.jar"
    jar.write_text("x")
    a = check_environment(str(jar), str(tmp_path / "no-java"))
    assert not a.available and "启动器" in a.reasons[0]


def _java_on_path(tmp_path: Path, monkeypatch, present: bool) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    if present:
        java = bindir / "java"
        java.write_text("#!/bin/sh\n")
        java.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))


def test_a_jar_without_launcher_needs_java_not_an_executable_bit(tmp_path: Path, monkeypatch) -> None:
    """Jar tools build their own `java -jar <jar>` command (MSFragger, IonQuant,
    DIA-Umpire, diaTracer, TMT-Integrator), so the jar's mode bits are beside
    the point. A 0644 MSFragger jar used to read 「没有执行权限」 and grey the
    tool out of the palette while it ran fine."""
    jar = tmp_path / "tool.jar"
    jar.write_text("x")
    jar.chmod(0o644)
    _java_on_path(tmp_path, monkeypatch, present=True)
    a = check_environment(str(jar), None)
    assert a.available and a.reasons == ()


def test_a_jar_without_java_on_path_says_java_is_missing(tmp_path: Path, monkeypatch) -> None:
    jar = tmp_path / "tool.jar"
    jar.write_text("x")
    _java_on_path(tmp_path, monkeypatch, present=False)
    a = check_environment(str(jar), None)
    # Not just "java": pytest's tmp path carries this test's name, so a bare
    # substring check passed against the old 「没有执行权限」 message too.
    assert not a.available and "找不到 java" in a.reasons[0]


def test_a_dll_without_launcher_need_not_be_executable(tmp_path: Path) -> None:
    """O-Pair runs `<dotnet_bin> CMD.dll` itself, with dotnet_bin a per-tool
    parameter this check cannot see — so a 0644 dll must not read as
    「没有执行权限」. Only its presence is checked."""
    dll = tmp_path / "CMD.dll"
    dll.write_text("x")
    dll.chmod(0o644)
    assert check_environment(str(dll), None).available


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _assert_english(text: str) -> None:
    assert not _CJK_RE.search(text), f"Expected English text without CJK: {text!r}"


def test_read_example_outside_input_explains_base_and_copy_fix(tmp_path: Path) -> None:
    """Out-of-bounds input shows English reason with base, copy action, and suggested filename."""
    ex = tmp_path / "example"
    ex.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "X.mzML").write_text("mzml", encoding="utf-8")
    (ex / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["../../../../data/X.mzML"], "params": {}}),
        encoding="utf-8",
    )

    res = _read_example(ex)

    assert isinstance(res, str)
    _assert_english(res)
    assert "../../../../data/X.mzML" in res
    assert "example/" in res
    assert "relative to" in res.lower()
    assert "copy" in res.lower()
    assert "X.mzML" in res
    assert str(tmp_path) not in res


@pytest.mark.parametrize(
    ("bad_input", "expected_resolved", "expected_name"),
    [
        ("example/X.mzML", "example/example/X.mzML", "X.mzML"),
        ("data/X.mzML", "example/data/X.mzML", "X.mzML"),
        ("example/in.tsv", "example/example/in.tsv", "in.tsv"),
        ("data/in.tsv", "example/data/in.tsv", "in.tsv"),
    ],
)
def test_read_example_missing_input_explains_path_base_and_fix(
    tmp_path: Path, bad_input: str, expected_resolved: str, expected_name: str
) -> None:
    """Missing input reports the resolved path relative to `example/` and how to fix it in English."""
    ex = tmp_path / "example"
    ex.mkdir()
    (ex / "in.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")
    (ex / "example.yaml").write_text(yaml.safe_dump({"inputs": [bad_input], "params": {}}), encoding="utf-8")

    res = _read_example(ex)

    assert isinstance(res, str)
    _assert_english(res)
    assert bad_input in res
    assert "relative to" in res.lower()
    assert "example/" in res
    assert expected_resolved in res
    assert "copy" in res.lower()
    assert expected_name in res
    assert str(tmp_path) not in res


@pytest.mark.parametrize(
    "raw_yaml",
    [
        "inputs: [unclosed\n",
        "- in.tsv\n",
        "params: {}\n",
        "inputs: in.tsv\n",
        "inputs: [in.tsv]\nparams: [bad]\n",
    ],
)
def test_read_example_invalid_yaml_and_structure_show_english_example(tmp_path: Path, raw_yaml: str) -> None:
    """Malformed YAML and invalid structure both return English guidance with a minimal example."""
    ex = tmp_path / "example"
    ex.mkdir()
    (ex / "example.yaml").write_text(raw_yaml, encoding="utf-8")

    res = _read_example(ex)

    assert isinstance(res, str)
    _assert_english(res)
    assert "inputs: [in.tsv]" in res
    assert "params: {...}" in res


def test_read_example_valid_inputs_pass(tmp_path: Path) -> None:
    ex = tmp_path / "example"
    ex.mkdir()
    (ex / "in.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")
    (ex / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["in.tsv"], "params": {"flag": True}}),
        encoding="utf-8",
    )

    res = _read_example(ex)

    assert res == ([ex / "in.tsv"], {"flag": True})


def _assert_input_slot_hint(hint: str | None, *, key: str, val: str, suggested: str, tmp_path: Path) -> None:
    assert isinstance(hint, str)
    _assert_english(hint)
    low = hint.lower()
    assert key in hint and val in hint
    assert "declare it as an input" in low
    assert "config_only" in hint
    assert "from: input:" in hint
    assert "params" in low and "sandbox" in low
    assert "example.yaml" in hint and suggested in hint
    if str(tmp_path) not in val:
        assert str(tmp_path) not in hint


def test_param_path_hint_explains_inputs_slot_and_leaves_plain_strings_alone(tmp_path: Path) -> None:
    ex = tmp_path / "example"
    ex.mkdir()
    (ex / "db.fasta").write_text(">p\nMKT\n", encoding="utf-8")
    (tmp_path / "outside.fasta").write_text(">p\nMKT\n", encoding="utf-8")
    host_abs = tmp_path / "host.fasta"
    host_abs.write_text(">p\nMKT\n", encoding="utf-8")

    assert _param_path_hint(ex, "mode", "FDR") is None

    inside = _param_path_hint(ex, "db", "db.fasta")
    _assert_input_slot_hint(inside, key="db", val="db.fasta", suggested="db.fasta", tmp_path=tmp_path)

    outside = _param_path_hint(ex, "db", "../outside.fasta")
    _assert_input_slot_hint(outside, key="db", val="../outside.fasta", suggested="outside.fasta", tmp_path=tmp_path)

    missing = _param_path_hint(ex, "db", "data/missing.fasta")
    _assert_input_slot_hint(missing, key="db", val="data/missing.fasta", suggested="missing.fasta", tmp_path=tmp_path)

    missing_abs = _param_path_hint(ex, "db", "/some/path/db.fasta")
    _assert_input_slot_hint(missing_abs, key="db", val="/some/path/db.fasta", suggested="db.fasta", tmp_path=tmp_path)

    existing_abs = _param_path_hint(ex, "db", str(host_abs))
    _assert_input_slot_hint(existing_abs, key="db", val=str(host_abs), suggested="host.fasta", tmp_path=tmp_path)
