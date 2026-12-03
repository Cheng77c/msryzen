"""Deployment-selected paths stay read-only in both sandbox builders."""

import json
import logging
import os
import shutil
import subprocess

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.service import sandbox, seccomp, toolsandbox

pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
VAR = "STUDIO_SANDBOX_READONLY_EXTRA"


async def _run(kind, ws, command, thread_id: str | None = None):
    if kind == "bash":
        return await run_sandboxed(command, workspace=str(ws), timeout_s=30, thread_id=thread_id)
    result = subprocess.run(
        toolsandbox.build_argv(["/bin/sh", "-c", command], output_root=ws),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout


@pytest.mark.parametrize("kind", ["bash", "tool"])
async def test_selected_file_and_directory_are_read_only_but_other_paths_are_writable(
        tmp_path, monkeypatch, kind):
    ws = tmp_path / "workspace"
    ws.mkdir()
    single = ws / "input.txt"
    single.write_text("single-original")
    folder = ws / "inputs"
    folder.mkdir()
    inside = folder / "existing.txt"
    inside.write_text("directory-original")
    ordinary = ws / "ordinary.txt"
    ordinary.write_text("old")
    monkeypatch.setenv(VAR, json.dumps([f" {single} ", f" {folder} "]))
    result = await _run(kind, ws, """
printf 'READ_FILE:'; cat input.txt; printf '\\nREAD_DIR:'; cat inputs/existing.txt; echo
if printf changed > input.txt; then echo FILE_WRITTEN; else echo FILE_BLOCKED; fi
if printf changed > inputs/existing.txt; then echo EXISTING_WRITTEN; else echo EXISTING_BLOCKED; fi
if printf changed > inputs/new.txt; then echo NEW_WRITTEN; else echo NEW_BLOCKED; fi
printf updated > ordinary.txt
printf created > writable-new.txt
echo EXECUTED
""")
    assert "READ_FILE:single-original" in result and "READ_DIR:directory-original" in result, result
    assert "FILE_BLOCKED" in result and "FILE_WRITTEN" not in result, result
    assert "EXISTING_BLOCKED" in result and "EXISTING_WRITTEN" not in result, result
    assert "NEW_BLOCKED" in result and "NEW_WRITTEN" not in result, result
    assert "EXECUTED" in result, result
    assert single.read_text() == "single-original"
    assert inside.read_text() == "directory-original"
    assert not (folder / "new.txt").exists()
    assert ordinary.read_text() == "updated"
    assert (ws / "writable-new.txt").read_text() == "created"


async def test_workspace_tmp_alias_is_also_read_only(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    tmp = ws / ".msryzen/scratch/t1"
    tmp.mkdir(parents=True)
    target = tmp / "input.txt"
    target.write_text("original")
    monkeypatch.setenv(VAR, json.dumps([str(target)]))
    result = await _run("bash", ws, """
if printf changed > .msryzen/scratch/t1/input.txt; then echo ORIGINAL_WRITTEN; else echo ORIGINAL_BLOCKED; fi
if printf changed > /tmp/input.txt; then echo ALIAS_WRITTEN; else echo ALIAS_BLOCKED; fi
cat /tmp/input.txt
""", thread_id="t1")
    assert "ORIGINAL_BLOCKED" in result and "ORIGINAL_WRITTEN" not in result, result
    assert "ALIAS_BLOCKED" in result and "ALIAS_WRITTEN" not in result, result
    assert "original" in result and target.read_text() == "original", result


@pytest.mark.parametrize("kind", ["bash", "tool"])
async def test_unset_config_does_not_add_hardlink_mounts(tmp_path, monkeypatch, kind):
    ws = tmp_path / "workspace"
    ws.mkdir()
    peer = tmp_path / "peer.txt"
    peer.write_text("old")
    os.link(peer, ws / "ordinary.txt")
    monkeypatch.delenv(VAR, raising=False)
    result = await _run(kind, ws, "printf updated > ordinary.txt && echo WRITABLE")
    assert "WRITABLE" in result, result
    assert peer.read_text() == "updated"


@pytest.mark.parametrize("kind", ["bash", "tool"])
async def test_outside_missing_and_escaping_symlink_are_ignored_with_a_warning(
        tmp_path, monkeypatch, caplog, kind):
    ws = tmp_path / "workspace"
    ws.mkdir()
    sibling = tmp_path / "workspace-other.txt"
    sibling.write_text("outside")
    missing = ws / "missing.txt"
    alias = ws / "outside-link.txt"
    alias.symlink_to(sibling)
    ordinary = ws / "ordinary.txt"
    ordinary.write_text("old")
    monkeypatch.setenv(VAR, json.dumps([str(sibling), str(missing), str(alias)]))
    caplog.set_level(logging.WARNING, logger="topdown_agent.service.sandbox")
    result = await _run(kind, ws, "printf updated > ordinary.txt && echo EXECUTED")
    assert "EXECUTED" in result and ordinary.read_text() == "updated", result
    assert sibling.read_text() == "outside"
    assert str(sibling) in caplog.text
    assert str(missing) in caplog.text
    assert str(alias) in caplog.text


@pytest.mark.parametrize("kind", ["bash", "tool"])
async def test_over_limit_mounts_first_entries_and_still_starts(tmp_path, monkeypatch, caplog, kind):
    ws = tmp_path / "workspace"
    ws.mkdir()
    files = [ws / f"input{i}.txt" for i in range(3)]
    for path in files:
        path.write_text("old")
    monkeypatch.setenv(VAR, json.dumps([str(p) for p in files]))
    monkeypatch.setattr(sandbox, "_READONLY_EXTRA_MOUNT_LIMIT", 2, raising=False)
    caplog.set_level(logging.WARNING, logger="topdown_agent.service.sandbox")
    result = await _run(kind, ws, """
if printf first > input0.txt; then echo FIRST_WRITTEN; else echo FIRST_BLOCKED; fi
if printf second > input1.txt; then echo SECOND_WRITTEN; else echo SECOND_BLOCKED; fi
if printf third > input2.txt; then echo THIRD_WRITTEN; else echo THIRD_BLOCKED; fi
echo EXECUTED
""")
    assert "EXECUTED" in result, result
    assert "FIRST_BLOCKED" in result and "FIRST_WRITTEN" not in result, result
    assert "SECOND_BLOCKED" in result and "SECOND_WRITTEN" not in result, result
    assert "THIRD_WRITTEN" in result and "THIRD_BLOCKED" not in result, result
    assert [p.read_text() for p in files] == ["old", "old", "third"]
    assert "1" in caplog.text and "mount" in caplog.text.lower(), caplog.text


def test_json_whitespace_relative_to_deployment_and_duplicates(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()
    target = ws / "input.txt"
    target.write_text("old")
    monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", str(ws))
    monkeypatch.setenv(VAR, json.dumps([" input.txt", "", str(target), "input.txt "]))
    argv = seccomp.detach(sandbox.build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="true", allow_write=[str(ws)],
        deny_read=[], deny_write=[], cwd=str(ws), empty_dir=str(tmp_path),
    ))
    binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    assert binds.count((str(target), str(target))) == 1


def test_package_directory_is_not_a_workspace_for_this_setting(tmp_path, monkeypatch, caplog):
    ws, packages = tmp_path / "workspace", tmp_path / "packages"
    ws.mkdir()
    packages.mkdir()
    target = packages / "library.txt"
    target.write_text("old")
    monkeypatch.setenv(VAR, json.dumps([str(target)]))
    caplog.set_level(logging.WARNING, logger="topdown_agent.service.sandbox")
    argv = seccomp.detach(sandbox.build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="true", allow_write=[str(ws)],
        deny_read=[], deny_write=[], cwd=str(ws), package_dir=str(packages), empty_dir=str(tmp_path),
    ))
    binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    assert (str(target), str(target)) not in binds
    assert str(target) in caplog.text


@pytest.mark.parametrize("selected", ["tmp", "workspace"])
async def test_directory_covering_tmp_keeps_both_views_read_only(tmp_path, monkeypatch, selected):
    ws = tmp_path / "workspace"
    tmp = ws / ".msryzen/scratch/t1"
    tmp.mkdir(parents=True)
    target = tmp / "input.txt"
    target.write_text("original")
    monkeypatch.setenv(VAR, json.dumps([str(tmp if selected == "tmp" else ws)]))
    result = await _run("bash", ws, """
if printf changed > .msryzen/scratch/t1/input.txt; then echo ORIGINAL_WRITTEN; else echo ORIGINAL_BLOCKED; fi
if printf changed > /tmp/input.txt; then echo ALIAS_WRITTEN; else echo ALIAS_BLOCKED; fi
cat /tmp/input.txt
""", thread_id="t1")
    assert "ORIGINAL_BLOCKED" in result and "ORIGINAL_WRITTEN" not in result, result
    assert "ALIAS_BLOCKED" in result and "ALIAS_WRITTEN" not in result, result
    assert "original" in result and target.read_text() == "original", result


async def test_mount_limit_never_leaves_one_tmp_alias_writable(tmp_path, monkeypatch, caplog):
    ws = tmp_path / "workspace"
    tmp = ws / ".msryzen/scratch/t1"
    tmp.mkdir(parents=True)
    target = tmp / "input.txt"
    target.write_text("old")
    second = ws / "second.txt"
    second.write_text("old")
    monkeypatch.setenv(VAR, json.dumps([str(target), str(second)]))
    monkeypatch.setattr(sandbox, "_READONLY_EXTRA_MOUNT_LIMIT", 1, raising=False)
    caplog.set_level(logging.WARNING, logger="topdown_agent.service.sandbox")
    result = await _run("bash", ws, """
printf changed > /tmp/input.txt && echo ALIAS_WRITABLE
printf changed > second.txt && echo SECOND_WRITABLE
""", thread_id="t1")
    assert "ALIAS_WRITABLE" in result and "SECOND_WRITABLE" in result, result
    assert target.read_text() == second.read_text() == "changed"
    assert "2" in caplog.text and "mount" in caplog.text.lower(), caplog.text


def test_tool_sandbox_reads_selected_workspace_path_outside_its_output_dir(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    inputs = ws / "data"
    inputs.mkdir(parents=True)
    target = inputs / "input.txt"
    target.write_text("original")
    out = ws / "jobs" / "run"
    out.mkdir(parents=True)
    monkeypatch.setenv(VAR, json.dumps([str(target)]))
    command = ["/bin/sh", "-c", f"cat '{target}'; "
               f"if printf changed > '{target}'; then echo WRITTEN; else echo BLOCKED; fi; "
               "printf created > ordinary.txt"]
    result = subprocess.run(toolsandbox.build_argv(command, output_root=out, workspace_root=ws),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "original" in result.stdout and "BLOCKED" in result.stdout, result.stdout
    assert "WRITTEN" not in result.stdout and target.read_text() == "original"
    assert (out / "ordinary.txt").read_text() == "created"


async def test_tool_runner_forwards_workspace_for_selected_paths(tmp_path, monkeypatch):
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    from topdown_agent.service.specs import ToolSpec

    ws = tmp_path / "workspace"
    inputs = ws / "data"
    inputs.mkdir(parents=True)
    target = inputs / "input.txt"
    target.write_text("original")
    out = ws / "jobs" / "run"
    monkeypatch.setenv(VAR, json.dumps([str(target)]))
    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _spec: (True, "selected"))
    command = ["/bin/sh", "-c", f"printf READ:; cat '{target}'; "
               f"if printf changed > '{target}'; then echo WRITTEN; else echo BLOCKED; fi; "
               "printf created > ordinary.txt"]
    spec = ToolSpec(name="msconvert", default_binary="/bin/sh", version="0",
                    supported_input_extensions=(), param_defs={}, expected_output_patterns=(),
                    build_command=lambda _p, _i, _out: command,
                    hooks={"parse_progress": lambda *_a: None, "validate_inputs": lambda _i, _p: None})
    result = await run_tool_process(spec, (), out,
                                    {"binary_path": "/bin/sh", "_workspace_root": str(ws)},
                                    ToolServiceConfig())
    assert result.status == "completed", result.error_message
    output = (out / "msconvert_stdout.log").read_text()
    assert "READ:original" in output and "BLOCKED" in output and "WRITTEN" not in output, output
    assert target.read_text() == "original"
    assert (out / "ordinary.txt").read_text() == "created"


def test_readonly_extra_treats_empty_string_as_empty(monkeypatch):
    for raw in ("", "   "):
        monkeypatch.setenv(VAR, raw)
        assert sandbox.readonly_extra() == ()
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raw)
        assert sandbox.deny_read_extra() == ()


async def test_readonly_extra_rejects_comma_separated_values(tmp_path, monkeypatch):
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    from topdown_agent.service.specs import ToolSpec

    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", "/a,/b")
    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.deny_read_extra()
    monkeypatch.setenv(VAR, "/a,/b")
    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.readonly_extra()

    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _spec: (True, "invalid-env"))
    spec = ToolSpec(name="msconvert", default_binary="/bin/sh", version="0",
                    supported_input_extensions=(), param_defs={}, expected_output_patterns=(),
                    build_command=lambda _p, _i, _out: ["/bin/true"],
                    hooks={"parse_progress": lambda *_a: None, "validate_inputs": lambda _i, _p: None})
    result = await run_tool_process(spec, (), ws / "jobs" / "run",
                                    {"binary_path": "/bin/sh", "_workspace_root": str(ws)},
                                    ToolServiceConfig())
    assert result.status == "failed" and result.error_code == "SANDBOX_CONFIG_ERROR"


@pytest.mark.parametrize("kind", ["bash", "runner"])
async def test_demo_preset_copied_inputs_are_writable_in_both_sandboxes(tmp_path, monkeypatch, kind):
    from uuid import uuid4

    from topdown_agent.runtime import demo_presets
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    from topdown_agent.service.specs import ToolSpec

    monkeypatch.delenv(VAR, raising=False)
    source = tmp_path / "preset_source"
    (source / "data").mkdir(parents=True)
    (source / "sample.txt").write_text("original", encoding="utf-8")
    (source / "data" / "db.fasta").write_text(">p1\nMSEQ\n", encoding="utf-8")
    cfg_path = tmp_path / "presets.json"
    cfg_path.write_text(json.dumps({
        "workspace_root": str(tmp_path / "sessions"),
        "max_concurrent": 1,
        "presets": [{
            "id": "p",
            "title": {"zh": "测试", "en": "Test"},
            "description": {"zh": "测试", "en": "Test"},
            "duration_minutes": 1,
            "workspace": str(source),
            "prompt_file": str(source / "sample.txt"),
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg_path))
    cfg = demo_presets.load_config()
    ws = demo_presets.copy_workspace(cfg, cfg.presets[0], str(uuid4()))

    assert not (ws / ".preset-readonly.json").exists()
    assert not hasattr(sandbox, "has_readonly_extra")
    assert sandbox._readonly_extra_mounts([str(ws)]) == []

    if kind == "bash":
        out = await run_sandboxed("""
printf changed > sample.txt
printf changed > data/db.fasta
printf sidecar > data/db.idx
mkdir -p results && printf ok > results/out.txt && echo EXECUTED
""", workspace=str(ws), timeout_s=30)
        assert "EXECUTED" in out, out
        assert (ws / "results" / "out.txt").read_text(encoding="utf-8") == "ok"
    else:
        argv = seccomp.detach(toolsandbox.build_argv(["/bin/true"], output_root=ws, workspace_root=ws))
        ro_binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
        assert (str(ws / "sample.txt"), str(ws / "sample.txt")) not in ro_binds
        assert (str(ws / "data"), str(ws / "data")) not in ro_binds
        monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _spec: (True, "preset"))
        command = ["/bin/sh", "-c",
                   f"printf changed > '{ws / 'sample.txt'}'; "
                   f"printf changed > '{ws / 'data' / 'db.fasta'}'; "
                   f"printf sidecar > '{ws / 'data' / 'db.idx'}'; "
                   "printf created > ordinary.txt"]
        spec = ToolSpec(name="msconvert", default_binary="/bin/sh", version="0",
                        supported_input_extensions=(), param_defs={}, expected_output_patterns=(),
                        build_command=lambda _p, _i, _out: command,
                        hooks={"parse_progress": lambda *_a: None, "validate_inputs": lambda _i, _p: None})
        result = await run_tool_process(spec, (), ws,
                                        {"binary_path": "/bin/sh", "_workspace_root": str(ws)},
                                        ToolServiceConfig())
        assert result.status == "completed", result.error_message
        assert (ws / "ordinary.txt").read_text(encoding="utf-8") == "created"
    assert (ws / "sample.txt").read_text(encoding="utf-8") == "changed"
    assert (ws / "data" / "db.fasta").read_text(encoding="utf-8") == "changed"
    assert (ws / "data" / "db.idx").read_text(encoding="utf-8") == "sidecar"
    assert (source / "sample.txt").read_text(encoding="utf-8") == "original"
    assert (source / "data" / "db.fasta").read_text(encoding="utf-8") == ">p1\nMSEQ\n"
    assert not (source / "data" / "db.idx").exists()
