"""Regression tests for Fix 5: deterministic note on zero-byte-change in-place rewrites."""
from __future__ import annotations

import os
import shutil

import pytest

from topdown_agent.agent import tool_result_storage
from topdown_agent.agent.tools import bash_ops
from topdown_agent.agent.tools.bash_ops import run_sandboxed


@pytest.fixture
def desktop_exec(monkeypatch):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setattr(bash_ops, "check_sandbox", lambda: (_ for _ in ()).throw(AssertionError("no bwrap")))


async def test_real_trace_148_noop_replace_flags_script_not_regenerated_outputs(tmp_path, desktop_exec):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    script = analysis / "integrated_report.py"
    stats = analysis / "bottomup_statistics.tsv"
    script.write_text(
        "from pathlib import Path\n"
        "cols = [f'{d} Intensity' for d in ('day30a', 'day30b')]\n"
        "Path('analysis/bottomup_statistics.tsv').write_text('gene\\tval\\nMYL2\\t1.0\\n', encoding='utf-8')\n"
        "print('rows 1')\n",
        encoding="utf-8",
    )
    stats.write_text("gene\tval\nMYL2\t1.0\n", encoding="utf-8")

    # Exact #148 pattern: inline s.replace misses list comprehension, writes identical script,
    # and immediately runs the script to regenerate identical bottomup_statistics.tsv.
    cmd = (
        "python3 - <<'PY'\n"
        "p='analysis/integrated_report.py'\n"
        "s=open(p).read()\n"
        "s=s.replace(\"['day30a Intensity','day30b Intensity']\",\"['day30a MaxLFQ Intensity','day30b MaxLFQ Intensity']\")\n"
        "open(p,'w').write(s)\n"
        "PY\n"
        "python3 analysis/integrated_report.py"
    )
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)

    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert tool_result_storage.final_receipt(out) == "[Command succeeded with exit code 0]"
    assert "0 bytes changed" in out
    assert "analysis/integrated_report.py" in out
    assert "bottomup_statistics.tsv" not in out


async def test_inplace_edit_with_actual_change_emits_no_noop_note(tmp_path, desktop_exec):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    script = analysis / "integrated_report.py"
    script.write_text("col = 'day30a Intensity'\nprint('ok')\n", encoding="utf-8")

    cmd = (
        "python3 - <<'PY'\n"
        "p='analysis/integrated_report.py'\n"
        "s=open(p).read().replace('day30a Intensity', 'day30a MaxLFQ Intensity')\n"
        "open(p,'w').write(s)\n"
        "PY\n"
        "python3 analysis/integrated_report.py"
    )
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)

    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "0 bytes changed" not in out
    assert "MaxLFQ Intensity" in script.read_text(encoding="utf-8")


async def test_sed_python_ast_and_temp_swap_noop_rewrites(tmp_path, desktop_exec):
    target = tmp_path / "target.txt"
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    out_sed = await run_sandboxed("sed -i 's/MISSING/REPLACED/' target.txt", workspace=str(tmp_path), timeout_s=30)
    assert out_sed.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "target.txt" in out_sed and "0 bytes changed" in out_sed

    out_sed_redirect_in_pattern = await run_sandboxed("sed -i 's/ > /X/' target.txt", workspace=str(tmp_path), timeout_s=30)
    assert out_sed_redirect_in_pattern.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "target.txt" in out_sed_redirect_in_pattern and "0 bytes changed" in out_sed_redirect_in_pattern

    out_sed_changed = await run_sandboxed("sed -i 's/alpha/ALPHA/' target.txt", workspace=str(tmp_path), timeout_s=30)
    assert out_sed_changed.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "0 bytes changed" not in out_sed_changed

    out_pathlib = await run_sandboxed(
        "python3 -c \"from pathlib import Path; Path('target.txt').write_text(Path('target.txt').read_text().replace('NONE','X'))\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert "target.txt" in out_pathlib and "0 bytes changed" in out_pathlib

    out_swap = await run_sandboxed(
        "sed 's/NONE/X/' target.txt > target.txt.tmp && mv target.txt.tmp target.txt",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert "target.txt" in out_swap and "0 bytes changed" in out_swap


async def test_zero_false_positives_on_readonly_generation_shortcircuit_and_failure(tmp_path, desktop_exec):
    src = tmp_path / "src.txt"
    out_file = tmp_path / "out.tsv"
    gen = tmp_path / "gen.py"
    src.write_text("line1\nline2\n", encoding="utf-8")
    out_file.write_text("col1\tcol2\n1\t2\n", encoding="utf-8")
    gen.write_text(
        "from pathlib import Path\n"
        "Path('out.tsv').write_text('col1\\tcol2\\n1\\t2\\n', encoding='utf-8')\n"
        "print('generated')\n",
        encoding="utf-8",
    )

    non_inplace_commands = [
        "cat src.txt",
        "grep line1 src.txt",
        "sed -n 's/line1/X/p' src.txt",
        "python3 -c \"print(open('src.txt').read().replace('missing', 'new'))\"",
        "python3 gen.py",
        "python3 -c \"from pathlib import Path; Path('out.tsv').write_text('col1\\tcol2\\n1\\t2\\n')\"",
        "python3 -c \"open('out.tsv', 'w').write(open('src.txt').read())\"",
        "cat > out.tsv <<'EOF'\ncol1\tcol2\n1\t2\nEOF",
        "sort -o out.tsv src.txt",
        "if false; then sed -i 's/line1/X/' src.txt; fi",
    ]
    for cmd in non_inplace_commands:
        out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
        assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]", cmd
        assert "0 bytes changed" not in out, f"False positive on command: {cmd}\nOutput:\n{out}"

    failed = await run_sandboxed("sed -i 's/MISSING/X/' src.txt && exit 2", workspace=str(tmp_path), timeout_s=30)
    assert "[Command failed with exit code 2]" in failed
    assert "0 bytes changed" not in failed


async def test_equivalence_ordinary_echo_and_desktop_scaffolding_clean(tmp_path, desktop_exec):
    out = await run_sandboxed("echo hello", workspace=str(tmp_path), timeout_s=30)
    assert out == "hello\n\n[Command succeeded with exit code 0]"
    assert os.listdir(tmp_path) == []


async def test_bwrap_sandbox_and_subdir_cd_noop_rewrite(tmp_path):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    sub = tmp_path / "sub"
    sub.mkdir()
    f = sub / "target.txt"
    f.write_text("hello world\n", encoding="utf-8")
    out = await run_sandboxed(
        "cd sub && sed -i 's/MISSING/REPLACED/' target.txt",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "sub/target.txt" in out and "0 bytes changed" in out


@pytest.mark.parametrize(
    "cmd",
    [
        "awk -i inplace '{print}' a.txt",
        "gawk -i inplace '{print}' a.txt",
        "sort -o a.txt a.txt",
        "sed -i.bak 's/MISSING/REPLACED/' a.txt",
        "sed --in-place=.bak 's/MISSING/REPLACED/' a.txt",
        "sed -ni 'p' a.txt",
    ],
)
async def test_cli_inplace_rewrites_not_pruned_by_read_only_rule(tmp_path, monkeypatch, cmd):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    target = tmp_path / "a.txt"
    target.write_text("hello world\n", encoding="utf-8")

    assert bash_ops._extract_inplace_rewrite_candidates(cmd, str(tmp_path)) == [target.resolve()]
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "a.txt" in out and "0 bytes changed" in out


@pytest.mark.parametrize(
    "cmd",
    [
        "awk '{print}' a.txt",
        "gawk '{print}' a.txt",
        "sort a.txt",
        "sed -n 's/hello/world/p' a.txt",
        "sed 's/hello/world/' a.txt",
        "grep 'sed -i' a.txt || true",
        "cat a.txt",
        "python3 -c \"print(open('a.txt').read(), end='')\"",
        "perl -e 'open(my $f, \"<\", \"a.txt\"); print <$f>'",
    ],
)
async def test_readonly_commands_emit_no_noop_rewrite_noise(tmp_path, monkeypatch, cmd):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    target = tmp_path / "a.txt"
    target.write_text("hello world\n", encoding="utf-8")
    assert bash_ops._extract_inplace_rewrite_candidates(cmd, str(tmp_path)) == []

    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert "0 bytes changed" not in out
    assert "in-place rewrite" not in out


@pytest.mark.parametrize(
    "cmd",
    [
        "python3 -c \"open('same.txt', 'w+').write('hello world\\n')\"",
        "python3 -c \"open('same.txt', 'wb+').write(b'hello world\\n')\"",
        "python3 -c \"f = open('same.txt', 'w+'); f.write('hello world\\n'); f.seek(0); _ = f.read(); f.close()\"",
    ],
)
async def test_w_plus_pure_truncation_emits_no_false_noop_note(tmp_path, monkeypatch, cmd):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    target = tmp_path / "same.txt"
    target.write_text("hello world\n", encoding="utf-8")

    assert bash_ops._extract_inplace_rewrite_candidates(cmd, str(tmp_path)) == []
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "0 bytes changed" not in out


@pytest.mark.parametrize(
    "cmd",
    [
        "python3 -c \"s = open('same.txt').read(); open('same.txt', 'w+').write(s)\"",
        "python3 -c \"with open('same.txt', 'r+') as f: s = f.read(); f.seek(0); f.write(s)\"",
    ],
)
async def test_read_plus_write_with_w_plus_or_r_plus_still_flags_noop(tmp_path, monkeypatch, cmd):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    target = tmp_path / "same.txt"
    target.write_text("hello world\n", encoding="utf-8")

    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "same.txt" in out and "0 bytes changed" in out


@pytest.mark.parametrize(
    "cmd",
    [
        "false && cd sub; sed -i 's/MISSING/REPLACED/' a.txt",
        "true || cd sub; sed -i 's/MISSING/REPLACED/' a.txt",
        "(cd sub); sed -i 's/MISSING/REPLACED/' a.txt",
        "(true; cd sub; true); sed -i 's/MISSING/REPLACED/' a.txt",
        "false && cd sub || sed -i 's/MISSING/REPLACED/' a.txt",
        "x=$(true; cd sub; pwd); sed -i 's/MISSING/REPLACED/' a.txt",
        "if false; then\ncd sub\nfi\nsed -i 's/MISSING/REPLACED/' a.txt",
    ],
)
async def test_conditional_or_subshell_cd_does_not_leak_to_outer_scope(tmp_path, monkeypatch, cmd):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    root_file = tmp_path / "a.txt"
    root_file.write_text("hello\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hello\n", encoding="utf-8")

    assert bash_ops._extract_inplace_rewrite_candidates(cmd, str(tmp_path)) == [root_file.resolve()]
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "a.txt" in out and "sub/a.txt" not in out and "0 bytes changed" in out


async def test_scoped_subshell_cd_tracks_inner_only_and_restores_outer(tmp_path, monkeypatch):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("hello\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hello\n", encoding="utf-8")

    cmd = "(cd sub && sed -i 's/MISSING/REPLACED/' a.txt); sed -i 's/MISSING/REPLACED/' b.txt"
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "sub/a.txt" in out and "b.txt" in out and "0 bytes changed" in out


@pytest.mark.parametrize(
    "cmd",
    [
        'python3 -c "\nfrom pathlib import Path\np=Path(\'a.txt\')\np.write_text(p.read_text())\n"',
        "python3 -c '\nfrom pathlib import Path\np = Path(\"a.txt\")\np.write_text(p.read_text())\n'",
        "python3 \\\n-c \"from pathlib import Path; p=Path('a.txt'); p.write_text(p.read_text())\"",
    ],
)
async def test_multiline_python_inline_c_rewrites_are_detected(tmp_path, monkeypatch, cmd):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    target = tmp_path / "a.txt"
    target.write_text("hello world\n", encoding="utf-8")

    assert bash_ops._extract_inplace_rewrite_candidates(cmd, str(tmp_path)) == [target.resolve()]
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "a.txt" in out and "0 bytes changed" in out


async def test_multiline_conditional_and_subshell_cd_with_multiline_c(tmp_path, monkeypatch):
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    root_file = tmp_path / "a.txt"
    root_file.write_text("hello world\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hello world\n", encoding="utf-8")

    cmd = (
        "false &&\n"
        "cd sub\n"
        "(\ncd sub\n)\n"
        "python3 -c \"\n"
        "p = 'a.txt'\n"
        "s = open(p).read()\n"
        "open(p, 'w').write(s)\n"
        "\""
    )
    assert bash_ops._extract_inplace_rewrite_candidates(cmd, str(tmp_path)) == [root_file.resolve()]
    out = await run_sandboxed(cmd, workspace=str(tmp_path), timeout_s=30)
    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert "a.txt" in out and "sub/a.txt" not in out and "0 bytes changed" in out
