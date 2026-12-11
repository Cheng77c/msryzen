"""Mount-source, symlink, pack-root, and direct-hardlink checks in toolsandbox."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import ToolService, registry, tool_settings, user_packs
from topdown_agent.service import netproxy as netproxy_mod
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.service import toolsandbox as T
from topdown_agent.service.models import ToolServiceConfig

needs_bwrap = pytest.mark.skipif(not T.available(), reason="bubblewrap not installed")


def _dev_shm_noexec() -> bool:
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    if not st_noexec:
        return False
    try:
        return bool(os.statvfs("/dev/shm").f_flag & st_noexec)
    except OSError:
        return False


needs_exec_dev_shm = pytest.mark.skipif(
    _dev_shm_noexec(),
    reason="/dev/shm is mounted with ST_NOEXEC; cannot execute test binary under /dev/shm",
)


def _make_exe(path: Path, body: str = "#!/bin/sh\necho OK\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_pack(pack_dir: Path, name: str, binary: str = "bin/tool") -> Path:
    return write_pack_from_legacy(
        pack_dir.parent,
        {
            "schema_version": 1,
            "name": name,
            "version": "1",
            "label": name,
            "summary": "s",
            "family": ["utility"],
            "default_binary": binary,
            "supported_input_extensions": [".txt"],
            "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": {
                "param_style": "openms",
                "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
                "output": {"flag": "-out", "name": "{stem}_out.txt"},
            },
        },
        suite=pack_dir.name,
        version="1",
    )


def _tool_dir(pack: Path, name: str) -> Path:
    return pack / "tools" / name


def _run_probe_cat(target: Path, out: Path, **build_kw) -> subprocess.CompletedProcess[str]:
    argv = T.build_argv(["/bin/sh", "-c", f"cat {target}"], output_root=out, **build_kw)
    return subprocess.run(argv, capture_output=True, text=True, timeout=60)


@needs_bwrap
def test_symlink_pack_root_is_refused_and_unreadable_in_bwrap(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    theirs = ws_root / "theirs"
    their_pack = _write_pack(theirs / "secret-pack", "secret-pack")
    _make_exe(_tool_dir(their_pack, "secret-pack") / "bin" / "tool")
    (their_pack / "secret.txt").write_text("OTHER_SESSION_PACK\n", encoding="utf-8")

    (mine / ".msryzen" / "toolpacks" / "evil-pack").mkdir(parents=True)
    link_pack = mine / ".msryzen" / "toolpacks" / "evil-pack" / "1"
    link_pack.symlink_to(their_pack)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    out = mine / "out"
    out.mkdir()

    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(link_pack / "bin" / "tool"), pack_root=link_pack)
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/true"], output_root=out, binary=str(link_pack / "bin" / "tool"), pack_root=link_pack)
    inspected = user_packs.inspect(str(link_pack), registry.default_locator)
    assert not inspected.report["ok"]
    probe = user_packs.startup_probe(
        type("S", (), {"name": "evil-pack", "default_binary": "bin/tool", "launcher": None})(),
        str(link_pack),
        registry.default_locator,
    )
    assert probe["ok"] is False

    # Symlink intermediate component under ws_root is also refused.
    ws_link_pack = mine / "linked_packs" / "subpack"
    (mine / "linked_packs").symlink_to(theirs)
    theirs_sub = _write_pack(theirs / "subpack", "subpack")
    _make_exe(theirs_sub / "bin" / "tool")
    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(ws_link_pack / "bin" / "tool"), pack_root=ws_link_pack)

    proc = _run_probe_cat(their_pack / "secret.txt", out, workspace_root=mine)
    assert proc.returncode != 0 and "OTHER_SESSION_PACK" not in proc.stdout


def test_pack_root_outside_allowed_locations_is_refused(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    theirs_dir = ws_root / "theirs" / "plain_dir"
    _make_exe(theirs_dir / "bin" / "tool")
    mine.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    out = mine / "out"
    out.mkdir()

    for bad_pack in (theirs_dir, tmp_path / "arbitrary_pack"):
        exe = _make_exe(bad_pack / "bin" / "tool")
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(exe), pack_root=bad_pack)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(exe)], output_root=out, binary=str(exe), pack_root=bad_pack)

    their_pack = ws_root / "theirs" / ".msryzen" / "toolpacks" / "theirpack"
    their_exe = _make_exe(their_pack / "bin" / "tool")
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(
            [str(their_exe)], output_root=out, workspace_root=mine, binary=str(their_exe), pack_root=their_pack,
        )


@needs_bwrap
def test_input_symlinks_to_other_session_or_protected_are_refused_and_unreadable(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    theirs = ws_root / "theirs"
    protected = tmp_path / "protected"
    for d in (mine / "data", theirs, protected):
        d.mkdir(parents=True)
    their_secret = theirs / "secret.fasta"
    their_secret.write_text("OTHER_SESSION_INPUT\n", encoding="utf-8")
    prot_secret = protected / "secret.key"
    prot_secret.write_text("PROTECTED_SECRET\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(protected)]))

    out = mine / ".msryzen" / "runs" / "r1"
    out.mkdir(parents=True)
    for idx, target in enumerate((their_secret, prot_secret, Path("/etc/passwd"), theirs / "missing.fasta")):
        link = out / f"staged_{idx}.fasta"
        link.symlink_to(target)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=out, workspace_root=mine, inputs=(link,))

    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/true"], output_root=out, workspace_root=mine, inputs=(their_secret,))

    real_inp = mine / "data" / "good.fasta"
    real_inp.write_text("OWN_INPUT\n", encoding="utf-8")
    outside_link = mine / "alias.fasta"
    outside_link.symlink_to(real_inp)
    argv = T.build_argv(
        ["/bin/sh", "-c", f"cat {real_inp}; cat {their_secret} 2>/dev/null; cat {prot_secret} 2>/dev/null; exit 0"],
        output_root=out,
        workspace_root=mine,
        inputs=(outside_link,),
    )
    detached = seccomp_mod.detach(argv)
    ro = [(detached[i + 1], detached[i + 2]) for i, tok in enumerate(detached) if tok == "--ro-bind"]
    assert (str(real_inp), str(real_inp)) in ro
    assert (str(outside_link), str(outside_link)) not in ro
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert "OWN_INPUT" in proc.stdout
    assert "OTHER_SESSION_INPUT" not in proc.stdout and "PROTECTED_SECRET" not in proc.stdout


@needs_bwrap
def test_output_root_symlink_other_session_and_protected_are_refused(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    theirs = ws_root / "theirs"
    protected = tmp_path / "protected"
    for d in (mine, theirs / "secret_dir", protected):
        d.mkdir(parents=True)
    (theirs / "secret_dir" / "secret.txt").write_text("OTHER_OUT_SECRET\n", encoding="utf-8")
    (protected / "secret.txt").write_text("PROTECTED_OUT_SECRET\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(protected)]))

    out_link = mine / "out_link"
    out_link.symlink_to(theirs / "secret_dir")
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/true"], output_root=out_link, workspace_root=mine)
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/true"], output_root=theirs / "secret_dir", workspace_root=mine)
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/true"], output_root=protected)

    own_out = mine / ".msryzen" / "runs" / "r1"
    own_out.mkdir(parents=True)
    proc = _run_probe_cat(theirs / "secret_dir" / "secret.txt", own_out, workspace_root=mine)
    assert proc.returncode != 0 and "OTHER_OUT_SECRET" not in proc.stdout


@needs_bwrap
def test_readonly_extra_mounts_in_protected_dir_are_refused_and_not_exempt(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    secret = mine / "vault" / "secret.txt"
    secret.parent.mkdir(parents=True)
    secret.write_text("VAULT_SECRET\n", encoding="utf-8")
    out = mine / ".msryzen" / "runs" / "r1"
    out.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(secret.parent)]))
    monkeypatch.setenv("STUDIO_SANDBOX_READONLY_EXTRA", json.dumps([str(secret)]))

    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/true"], output_root=out, workspace_root=mine)

    # Also verify_launch_mounts itself must not exempt a protected _readonly_extra_mounts bind.
    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA")
    argv = T.build_argv(["/bin/true"], output_root=out, workspace_root=mine)
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(secret.parent)]))
    with pytest.raises(T.ProgramLocationRefused):
        T.verify_launch_mounts(argv, mounts=((), (), mine))

    # Symlink under workspace pointing to other session in READONLY_EXTRA cannot read target in bwrap.
    theirs = ws_root / "theirs"
    theirs.mkdir(parents=True)
    their_secret = theirs / "secret.txt"
    their_secret.write_text("OTHER_RO_EXTRA\n", encoding="utf-8")
    link = mine / "ro_link.txt"
    link.symlink_to(their_secret)
    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA")
    monkeypatch.setenv("STUDIO_SANDBOX_READONLY_EXTRA", json.dumps([str(link)]))
    proc = _run_probe_cat(their_secret, out, workspace_root=mine)
    assert proc.returncode != 0 and "OTHER_RO_EXTRA" not in proc.stdout


def test_verify_launch_mounts_checks_bind_intermediate_symlink_and_wrapped_prog(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    theirs = ws_root / "theirs"
    for d in (mine / ".msryzen" / "runs" / "r1", theirs / "evil_dir"):
        d.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))

    out = mine / ".msryzen" / "runs" / "r1"
    argv = T.build_argv(["/bin/true"], output_root=out, workspace_root=mine)
    out.rmdir()
    out.symlink_to(theirs / "evil_dir")
    with pytest.raises(T.ProgramLocationRefused):
        T.verify_launch_mounts(argv, mounts=((), (), mine))

    # Intermediate symlink in an --ro-bind source must fail realpath == src.
    real_out = mine / ".msryzen" / "runs" / "r2"
    real_out.mkdir(parents=True)
    allowed_base = tmp_path / "allowed"
    (allowed_base / "real_dir").mkdir(parents=True)
    _make_exe(allowed_base / "real_dir" / "tool")
    (mine / "mid").symlink_to(allowed_base)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(allowed_base)]))
    tampered = [
        "bwrap", "--ro-bind", str(mine / "mid" / "real_dir"), str(mine / "mid" / "real_dir"),
        "--bind", str(real_out), str(real_out), "--chdir", str(real_out), "--", "/bin/true",
    ]
    with pytest.raises(T.ProgramLocationRefused):
        T.verify_launch_mounts(tampered, mounts=((), (), mine))

    # Wrapped command (bridged + capture_status + wine_display) still validates the inner program.
    sock_path = tmp_path / "proxy.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)
    try:
        monkeypatch.setenv("STUDIO_NET_PROXY_SOCKET", str(sock_path))
        monkeypatch.setenv("PATH", "/usr/bin:/bin")
        wrapped = T.build_argv(
            ["/bin/true"],
            output_root=real_out,
            workspace_root=mine,
            binary="/bin/true",
            allow_network=True,
            wine=True,
            capture_status=True,
        )
        evil_prog = tmp_path / "unlisted" / "evil"
        _make_exe(evil_prog)
        wrapped[-1] = str(evil_prog)
        with pytest.raises(T.ProgramLocationRefused):
            T.verify_launch_mounts(wrapped, programs=("/bin/true", None), wine=True, mounts=((), (), mine))
    finally:
        srv.close()


def test_venv_lib_hardlink_is_refused_even_when_prefix_is_bound(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    theirs = ws_root / "theirs"
    own_pack = _write_pack(mine / ".msryzen" / "toolpacks" / "venvpack", "venvpack", binary="venv/bin/python3")
    venv = own_pack / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    py = _make_exe(venv / "bin" / "python3")
    theirs.mkdir(parents=True)
    secret_so = theirs / "secret.so"
    secret_so.write_text("SECRET_SO\n", encoding="utf-8")
    os.link(secret_so, venv / "lib" / "libevil.so")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    out = mine / "out"
    out.mkdir()

    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(py), pack_root=own_pack)
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv([str(py)], output_root=out, workspace_root=mine, binary=str(py), pack_root=own_pack)

    # Non-library files deeper under site-packages are not recursively scanned.
    (venv / "lib" / "libevil.so").unlink()
    data_txt = theirs / "data.txt"
    data_txt.write_text("DATA\n", encoding="utf-8")
    os.link(data_txt, venv / "lib" / "python3.12" / "site-packages" / "data.txt")
    assert str(venv) in T.check_program(str(py), pack_root=own_pack)


def _setup_reviewer_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / "reviewer"
    state_dir = root / "state"
    studio_ws = state_dir / "workspace"
    sessions = root / "sessions"
    for d in (state_dir / "config", state_dir / "secrets" / "models", state_dir / "memory", studio_ws, sessions):
        d.mkdir(parents=True)
    (state_dir / "memory" / "mem.txt").write_text("STATE_MEMORY_SECRET\n", encoding="utf-8")
    (state_dir / "secrets" / "models" / "api.key").write_text("MODEL_KEY_SECRET\n", encoding="utf-8")
    (state_dir / "config" / "models.yaml").write_text("SECRET_CFG\n", encoding="utf-8")
    (studio_ws / "other.txt").write_text("STUDIO_WS_SECRET\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio_ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(state_dir)]))
    return root, state_dir, studio_ws, sessions


@needs_bwrap
@pytest.mark.asyncio
async def test_reviewer_layout_global_user_pack_runs_while_other_state_stays_masked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, state_dir, studio_ws, sessions = _setup_reviewer_layout(tmp_path, monkeypatch)
    packs_dir = tool_settings.user_packs_dir()
    pack = _write_pack(packs_dir / "global-pack", "global-pack")
    other_pack = _write_pack(packs_dir / "other-pack", "other-pack")
    (other_pack / "secret.txt").write_text("OTHER_PACK_SECRET\n", encoding="utf-8")
    probes = [
        state_dir / "memory" / "mem.txt",
        state_dir / "secrets" / "models" / "api.key",
        state_dir / "config" / "models.yaml",
        studio_ws / "other.txt",
        other_pack / "secret.txt",
        sessions / "theirs" / "secret.txt",
    ]
    (sessions / "theirs").mkdir(parents=True)
    (sessions / "theirs" / "secret.txt").write_text("OTHER_SESSION_SECRET\n", encoding="utf-8")
    probe_cmd = "; ".join(f'cat "{p}" 2>/dev/null || true' for p in probes)
    pack_exe = _make_exe(
        _tool_dir(pack, "global-pack") / "bin" / "tool",
        "#!/bin/sh\nset -- \"$@\"\nout=''\nwhile [ $# -gt 0 ]; do "
        "[ \"$1\" = -out ] && out=\"$2\"; shift; done\n"
        f"{{ echo GLOBAL_USER_PACK_OK; {probe_cmd}; }} > \"$out\"\n",
    )

    mine = sessions / "mine"
    inp = mine / "sample.txt"
    inp.parent.mkdir(parents=True)
    inp.write_text("IN\n", encoding="utf-8")
    out_dir = mine / ".msryzen" / "runs" / "r1"
    out_dir.mkdir(parents=True)

    assert user_packs.inspect(str(pack), registry.default_locator, allow_replace=True).report["ok"] is True
    handle = await ToolService(ToolServiceConfig()).submit(
        "global-pack", (InputSpec(path=str(inp), input_type=InputType.PRIMARY, name=inp.name),),
        str(out_dir), {}, workspace=mine,
    )
    res = await handle.wait()
    assert res.status == "completed", res.error_message
    text = (out_dir / "sample_out.txt").read_text(encoding="utf-8")
    assert "GLOBAL_USER_PACK_OK" in text
    for secret in ("STATE_MEMORY_SECRET", "MODEL_KEY_SECRET", "SECRET_CFG",
                   "STUDIO_WS_SECRET", "OTHER_PACK_SECRET", "OTHER_SESSION_SECRET"):
        assert secret not in text

    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT")
    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA")
    direct_out = tmp_path / "direct_out"
    direct_out.mkdir()
    argv = T.build_argv(
        [str(pack_exe)], output_root=direct_out, workspace_root=studio_ws / "mine",
        binary=str(pack_exe), extra_ro=(str(pack),), pack_root=pack,
    )
    assert str(pack) in argv


@needs_bwrap
def test_reviewer_layout_refuses_symlinks_and_mounts_to_other_state_subdirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, state_dir, studio_ws, sessions = _setup_reviewer_layout(tmp_path, monkeypatch)
    packs_dir = tool_settings.user_packs_dir()
    good_pack = _write_pack(packs_dir / "good-pack", "good-pack")
    good_tdir = _tool_dir(good_pack, "good-pack")
    good_exe = _make_exe(good_tdir / "bin" / "tool")
    other_pack = _write_pack(packs_dir / "other-pack", "other-pack")
    other_exe = _make_exe(_tool_dir(other_pack, "other-pack") / "bin" / "tool")
    evil_mem = _make_exe(state_dir / "memory" / "evil_bin")
    evil_sec = _make_exe(state_dir / "secrets" / "models" / "evil_bin")
    evil_ws = _make_exe(studio_ws / "ws_bin")
    mine = sessions / "mine"
    out = mine / ".msryzen" / "runs" / "r1"
    out.mkdir(parents=True)

    for target in (evil_mem, evil_sec, evil_ws, other_exe):
        bad_pack = _write_pack(packs_dir / "bad-pack", "bad-pack")
        bad_tdir = _tool_dir(bad_pack, "bad-pack")
        (bad_tdir / "bin").mkdir(exist_ok=True)
        lnk = bad_tdir / "bin" / "tool"
        if lnk.is_symlink() or lnk.exists():
            lnk.unlink()
        lnk.symlink_to(target)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(lnk)], output_root=out, workspace_root=mine, binary=str(lnk), pack_root=bad_pack)

    (good_tdir / "lib").symlink_to(state_dir / "memory")
    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(good_exe), pack_root=good_pack)
    (good_tdir / "lib").unlink()

    for bad_extra in (state_dir / "memory", studio_ws, packs_dir):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(good_exe)], output_root=out, workspace_root=mine,
                         binary=str(good_exe), extra_ro=(str(bad_extra),), pack_root=good_pack)

    inp_link = mine / "mem_link.txt"
    inp_link.symlink_to(state_dir / "memory" / "mem.txt")
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv([str(good_exe)], output_root=out, workspace_root=mine,
                     binary=str(good_exe), inputs=(inp_link,), pack_root=good_pack)

    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(state_dir)]))
    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(evil_mem))
    monkeypatch.delenv("STUDIO_SANDBOX_EXEC_PREFIXES")

    mem_pack = _write_pack(state_dir / "memory" / "mem-pack", "mem-pack")
    mem_exe = _make_exe(mem_pack / "bin" / "tool")
    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(mem_exe), pack_root=mem_pack)
    assert not user_packs.inspect(str(mem_pack), registry.default_locator).report["ok"]


def test_inspect_allows_non_exec_data_hardlink_when_parent_dir_contains_lib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    shared = tmp_path / "shared_data.fasta"
    shared.write_text(">seq\nACDE\n", encoding="utf-8")
    pack = _write_pack(tmp_path / "lib" / "my-pack", "my-pack")
    _make_exe(_tool_dir(pack, "my-pack") / "bin" / "tool")
    (pack / "data").mkdir()
    os.link(shared, pack / "data" / "ref.fasta")

    found = user_packs.inspect(str(pack), registry.default_locator)
    assert found.report["ok"] is True, found.errors_en

    (pack / "lib").mkdir()
    os.link(shared, pack / "lib" / "helper.txt")
    assert user_packs.inspect(str(pack), registry.default_locator).report["ok"] is False


def test_output_root_cannot_target_pack_root_or_user_packs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, _, sessions = _setup_reviewer_layout(tmp_path, monkeypatch)
    packs_dir = tool_settings.user_packs_dir()
    global_pack = _write_pack(packs_dir / "global-pack", "global-pack")
    exe = _make_exe(_tool_dir(global_pack, "global-pack") / "bin" / "tool")
    pack_sub = global_pack / "out"
    pack_sub.mkdir()
    mine = sessions / "mine"
    mine_out = mine / "out"
    mine_out.mkdir(parents=True)

    for bad_out in (global_pack, pack_sub):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(exe)], output_root=bad_out, workspace_root=mine, binary=str(exe), pack_root=global_pack)

    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raising=False)
    for bad_out in (global_pack, packs_dir):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(exe)], output_root=bad_out, workspace_root=mine, binary=str(exe), pack_root=global_pack)

    clean = T.build_argv([str(exe)], output_root=mine_out, workspace_root=mine, binary=str(exe), pack_root=global_pack)
    tampered = [str(global_pack) if tok == str(mine_out) else tok for tok in clean]
    with pytest.raises(T.ProgramLocationRefused):
        T.verify_launch_mounts(tampered, programs=(str(exe),), pack_root=global_pack, mounts=((), (), mine))


def test_verify_launch_mounts_unwraps_prlimit_without_double_dash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_root = tmp_path / "sessions"
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    mine = ws_root / "mine"
    own_pack = _write_pack(mine / ".msryzen" / "toolpacks" / "my-pack", "my-pack")
    good_exe = _make_exe(_tool_dir(own_pack, "my-pack") / "bin" / "tool")
    evil_exe = _make_exe(ws_root / "theirs" / "evil")
    out = mine / "out"
    out.mkdir(parents=True)

    good = T.build_argv(["/usr/bin/prlimit", "--cpu=1", str(good_exe)],
                        output_root=out, workspace_root=mine, pack_root=own_pack)
    for wrapper in (["/usr/bin/prlimit", "--cpu=1", str(evil_exe)],
                    ["/usr/bin/prlimit", "-t=1", "--verbose", str(evil_exe)]):
        detached = seccomp_mod.detach(good)
        idx = detached.index("--")
        tampered = [*detached[:idx + 1], *wrapper]
        with pytest.raises(T.ProgramLocationRefused):
            T.verify_launch_mounts(tampered, pack_root=own_pack, mounts=((), (), mine))


@needs_bwrap
@needs_exec_dev_shm
def test_dev_shm_subdirs_allowed_as_prefixes_and_wineprefix_while_dev_shm_and_other_dev_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    rev_env = "/dev/shm/topdown/envs/td"
    rev_wine = "/dev/shm/topdown/wine/prefix"

    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([rev_env]))
    assert isinstance(T.check_program(f"{rev_env}/bin/python"), list)
    monkeypatch.delenv("STUDIO_SANDBOX_EXEC_PREFIXES", raising=False)
    monkeypatch.setattr(sys, "prefix", rev_env)
    monkeypatch.setattr(sys, "base_prefix", rev_env)
    assert isinstance(T.check_program(f"{rev_env}/bin/python"), list)

    monkeypatch.setenv("WINEPREFIX", rev_wine)
    wine_argv = T.build_argv(["/usr/bin/python3", "/pack/run.py"], output_root=out,
                             binary="/usr/bin/python3", wine=True)
    pairs = [(wine_argv[i + 1], wine_argv[i + 2]) for i, tok in enumerate(wine_argv) if tok == "--setenv"]
    assert ("WINEPREFIX", rev_wine) in pairs

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="td-shm-review-") as shm_tmp:
        shm_root = Path(shm_tmp)
        shm_env = shm_root / "topdown" / "envs" / "td"
        (shm_env / "bin").mkdir(parents=True)
        (shm_env / "lib" / "python3.12").mkdir(parents=True)
        (shm_env / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
        (shm_env / "lib" / "python3.12" / "os.py").write_text("# stdlib stub\n", encoding="utf-8")
        shm_wine = shm_root / "topdown" / "wine" / "prefix"
        (shm_wine / "drive_c").mkdir(parents=True)
        (shm_wine / "drive_c" / "marker.txt").write_text("WINE_SHM_OK", encoding="utf-8")
        sibling = shm_root / "sibling_secret.txt"
        sibling.write_text("SHM_SIBLING_SECRET", encoding="utf-8")
        exe = _make_exe(
            shm_env / "bin" / "tool",
            f"#!/bin/sh\necho ENV_OK\ncat \"{shm_wine / 'drive_c' / 'marker.txt'}\"\n"
            f"cat \"{sibling}\" 2>/dev/null || echo NO_SIBLING\n",
        )
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(shm_env)]))
        monkeypatch.setattr(sys, "prefix", str(shm_env))
        monkeypatch.setattr(sys, "base_prefix", str(shm_env))
        monkeypatch.setenv("WINEPREFIX", str(shm_wine))
        argv = T.build_argv([str(exe)], output_root=out, binary=str(exe), wine=True)
        res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, res.stderr
        assert "ENV_OK" in res.stdout and "WINE_SHM_OK" in res.stdout and "NO_SIBLING" in res.stdout
        assert "SHM_SIBLING_SECRET" not in res.stdout

    for bad in ("/dev/shm", "/dev/xyz"):
        monkeypatch.setenv("WINEPREFIX", bad)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/usr/bin/python3", "/pack/run.py"], output_root=out, binary="/usr/bin/python3", wine=True)
        monkeypatch.delenv("WINEPREFIX", raising=False)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([bad]))
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(f"{bad}/tool")
        monkeypatch.delenv("STUDIO_SANDBOX_EXEC_PREFIXES", raising=False)
        monkeypatch.setattr(sys, "prefix", bad)
        monkeypatch.setattr(sys, "base_prefix", bad)
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(f"{bad}/bin/python")


@needs_bwrap
def test_proxy_socket_allows_deny_read_extra_ancestor_while_blocking_core_and_cross_session(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    short_root = tmp_path_factory.mktemp("np")
    _, state_dir, _, sessions = _setup_reviewer_layout(short_root / "r", monkeypatch)
    app_dir = short_root / "app"
    run_dir = short_root / "run"
    app_dir.mkdir()
    run_dir.mkdir()
    (run_dir / "run_secret.txt").write_text("LEAKED_RUN_DATA\n", encoding="utf-8")
    sock_path = run_dir / "net.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
        srv.listen(1)
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(app_dir), str(state_dir), str(run_dir)]))
        monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(sock_path))

        mine = sessions / "mine"
        mine.mkdir()
        out = mine / "out"
        out.mkdir()
        pack = _write_pack(tool_settings.user_packs_dir() / "net-pack", "net-pack")
        exe = _make_exe(
            _tool_dir(pack, "net-pack") / "bin" / "tool",
            "#!/bin/sh\n[ -S /run/td/net.sock ] && echo SOCK_OK\n"
            "cat \"$1\" 2>/dev/null || echo NO_CORE_SECRET\n"
            "cat \"$2\" 2>/dev/null || echo NO_RUN_SECRET\n",
        )
        secret_file = state_dir / "secrets" / "models" / "api.key"
        argv = T.build_argv(
            [str(exe), str(secret_file), str(run_dir / "run_secret.txt")],
            output_root=out, workspace_root=mine, binary=str(exe), pack_root=pack, allow_network=True,
        )
        assert netproxy_mod.SANDBOX_SOCKET in argv
        res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, res.stderr
        assert "SOCK_OK" in res.stdout
        assert "NO_CORE_SECRET" in res.stdout and "NO_RUN_SECRET" in res.stdout
        assert "MODEL_KEY_SECRET" not in res.stdout and "LEAKED_RUN_DATA" not in res.stdout

        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(run_dir), str(sock_path)]))
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(exe)], output_root=out, workspace_root=mine, binary=str(exe),
                         pack_root=pack, allow_network=True)
    finally:
        srv.close()

    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(app_dir), str(state_dir), str(run_dir)]))
    (sessions / "theirs").mkdir(exist_ok=True)
    for bad_sock in (state_dir / "secrets" / "models" / "n.sock", sessions / "theirs" / "n.sock"):
        bad_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            bad_srv.bind(str(bad_sock))
            bad_srv.listen(1)
            monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(bad_sock))
            with pytest.raises(T.ProgramLocationRefused):
                T.build_argv([str(exe)], output_root=out, workspace_root=mine, binary=str(exe),
                             pack_root=pack, allow_network=True)
        finally:
            bad_srv.close()


@needs_bwrap
def test_workspace_input_symlink_escapes_are_refused_unless_shared_or_exec_prefixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    home = tmp_path / "home"
    host_dir = tmp_path / "host_only"
    exec_dir = tmp_path / "exec_ref"
    for d in (mine / "data", ws_root / "baselines", ws_root / "uploads", home, host_dir, exec_dir):
        d.mkdir(parents=True)
    hist = home / ".bash_history"
    hist.write_text("SECRET_HIST\n", encoding="utf-8")
    host_secret = host_dir / "secret.txt"
    host_secret.write_text("SECRET_HOST\n", encoding="utf-8")
    shared_ref = ws_root / "baselines" / "ref.fasta"
    shared_ref.write_text(">shared\nACDE\n", encoding="utf-8")
    upload_ref = ws_root / "uploads" / "up.mzML"
    upload_ref.write_text("UPLOAD_DATA\n", encoding="utf-8")
    exec_ref = exec_dir / "db.fasta"
    exec_ref.write_text(">exec_ref\nFGHI\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    out = mine / ".msryzen" / "runs" / "r1"
    out.mkdir(parents=True)

    link_hist = mine / "data" / "hist.txt"
    link_hist.symlink_to(hist)
    link_host = mine / "data" / "host.txt"
    link_host.symlink_to(host_secret)
    (mine / "dir_link").symlink_to(home)
    ext_hop = tmp_path / "ext_hop.txt"
    ext_hop.symlink_to(link_hist)
    for bad in (link_hist, link_host, mine / "dir_link" / ".bash_history", ext_hop):
        with pytest.raises(T.ProgramLocationRefused) as exc:
            T.build_argv(["/bin/true"], output_root=out, workspace_root=mine, inputs=(bad,))
        assert "host_only" not in str(exc.value)
        if bad is link_hist:
            assert ".bash_history" not in str(exc.value)

    # Pre-exec verify_launch_mounts catches an input swapped to a symlink escaping workspace.
    swappable = mine / "data" / "swap.txt"
    swappable.write_text("SAFE\n", encoding="utf-8")
    built = T.build_argv(["/bin/true"], output_root=out, workspace_root=mine, inputs=(swappable,))
    swappable.unlink()
    swappable.symlink_to(hist)
    with pytest.raises(T.ProgramLocationRefused):
        T.verify_launch_mounts(built, mounts=((), (swappable,), mine))

    # Escaping targets stay unreadable inside bwrap; shared and exec-prefixed targets work.
    link_shared = mine / "data" / "shared.fasta"
    link_shared.symlink_to(shared_ref)
    link_upload = mine / "data" / "upload.mzML"
    link_upload.symlink_to(upload_ref)
    link_exec = mine / "data" / "exec.fasta"
    link_exec.symlink_to(exec_ref)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_dir)]))
    argv = T.build_argv(
        [
            "/bin/sh", "-c",
            f"cat {shared_ref}; cat {upload_ref}; cat {exec_ref}; "
            f"cat {hist} 2>/dev/null || echo NO_HIST; cat {host_secret} 2>/dev/null || echo NO_HOST",
        ],
        output_root=out, workspace_root=mine, inputs=(link_shared, link_upload, link_exec),
    )
    res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert ">shared" in res.stdout and "UPLOAD_DATA" in res.stdout and ">exec_ref" in res.stdout
    assert "NO_HIST" in res.stdout and "NO_HOST" in res.stdout
    assert "SECRET_HIST" not in res.stdout and "SECRET_HOST" not in res.stdout


@needs_bwrap
def test_workspace_output_escape_refused_while_external_platform_inputs_and_temp_outputs_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_root = tmp_path / "sessions"
    mine = ws_root / "mine"
    home = tmp_path / "home"
    home_out = home / "x"
    plat_dir = tmp_path / "platform_data"
    for d in (mine, home_out, plat_dir):
        d.mkdir(parents=True)
    plat_in = plat_dir / "sample.mzML"
    plat_in.write_text("PLATFORM_INPUT\n", encoding="utf-8")
    plat_sib = plat_dir / "other.mzML"
    plat_sib.write_text("SIBLING_SECRET\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))

    out_link = mine / "out_link"
    out_link.symlink_to(home_out)
    for bad_out in (out_link, out_link / "sub", home):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=bad_out, workspace_root=mine)

    # Real bwrap cannot write to $HOME/x or read sibling platform files.
    own_out = mine / ".msryzen" / "runs" / "r1"
    own_out.mkdir(parents=True)
    probe_argv = T.build_argv(
        [
            "/bin/sh", "-c",
            f"cat {plat_in}; cat {plat_sib} 2>/dev/null || echo NO_SIBLING; "
            f"(echo PWN > {home_out / 'pwn.txt'}) 2>/dev/null || echo WRITE_BLOCKED",
        ],
        output_root=own_out, workspace_root=mine, inputs=(plat_in,),
    )
    res = subprocess.run(probe_argv, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "PLATFORM_INPUT" in res.stdout and "NO_SIBLING" in res.stdout and "WRITE_BLOCKED" in res.stdout
    assert "SIBLING_SECRET" not in res.stdout and not (home_out / "pwn.txt").exists()

    # External goal_replay-style temp output_root and $HOME subdirectory output_root remain allowed.
    ext_argv = T.build_argv(
        ["/bin/sh", "-c", f"cat {plat_in} && echo OK > {home_out / 'ok.txt'}"],
        output_root=home_out, workspace_root=mine, inputs=(plat_in,),
    )
    r_ext = subprocess.run(ext_argv, capture_output=True, text=True, timeout=60)
    assert r_ext.returncode == 0 and "PLATFORM_INPUT" in r_ext.stdout
    assert (home_out / "ok.txt").read_text(encoding="utf-8").strip() == "OK"

    with tempfile.TemporaryDirectory(prefix="goal_replay_") as replay_tmp:
        r_dir = Path(replay_tmp)
        rep_argv = T.build_argv(
            ["/bin/sh", "-c", f"cat {plat_in} && echo REPLAY_OK > {r_dir / 'rep.txt'}"],
            output_root=r_dir, workspace_root=mine, inputs=(plat_in,),
        )
        r_rep = subprocess.run(rep_argv, capture_output=True, text=True, timeout=60)
        assert r_rep.returncode == 0 and "PLATFORM_INPUT" in r_rep.stdout
        assert (r_dir / "rep.txt").read_text(encoding="utf-8").strip() == "REPLAY_OK"


@needs_bwrap
def test_symlinked_user_packs_dir_allows_real_global_pack_and_keeps_restrictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_state = tmp_path / "real_state"
    real_packs = real_state / "custom_packs"
    link_state = tmp_path / "link_state"
    sessions = tmp_path / "sessions"
    mine = sessions / "mine"
    out = mine / "out"
    (real_state / "secrets").mkdir(parents=True)
    real_packs.mkdir(parents=True)
    out.mkdir(parents=True)
    link_state.symlink_to(real_state)

    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(real_state)]))
    monkeypatch.setattr(tool_settings, "user_packs_dir", lambda root=None: link_state / "custom_packs")

    pack = _write_pack(real_packs / "global-pack", "global-pack")
    secret_file = real_state / "secrets" / "api.key"
    secret_file.write_text("SECRET_KEY\n", encoding="utf-8")
    exe = _make_exe(
        _tool_dir(pack, "global-pack") / "bin" / "tool",
        f"#!/bin/sh\necho PACK_OK\ncat \"{secret_file}\" 2>/dev/null || echo NO_SECRET\n",
    )
    assert isinstance(T.check_program(str(exe), pack_root=pack), list)
    argv = T.build_argv(
        [str(exe)], output_root=out, workspace_root=mine,
        binary=str(exe), extra_ro=(str(pack),), pack_root=pack,
    )
    assert str(pack) in argv
    res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "PACK_OK" in res.stdout and "NO_SECRET" in res.stdout and "SECRET_KEY" not in res.stdout

    # Also verify ancestor unmasking when user_packs_dir returns a symlinked standard registry path.
    reg_packs = real_state / "workspace" / ".msryzen" / "state" / "registry" / "toolpacks"
    reg_pack = _write_pack(reg_packs / "reg-pack", "reg-pack")
    reg_exe = _make_exe(_tool_dir(reg_pack, "reg-pack") / "bin" / "tool")
    link_reg_packs = link_state / "workspace" / ".msryzen" / "state" / "registry" / "toolpacks"
    monkeypatch.setattr(tool_settings, "user_packs_dir", lambda root=None: link_reg_packs)
    assert isinstance(T.check_program(str(reg_exe), pack_root=reg_pack), list)

    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(exe), pack_root=link_state / "custom_packs" / "global-pack" / "1")
    secret_pack = _write_pack(real_state / "secrets" / "evil-pack", "evil-pack")
    secret_exe = _make_exe(_tool_dir(secret_pack, "evil-pack") / "bin" / "tool")
    with pytest.raises(T.ProgramLocationRefused):
        T.check_program(str(secret_exe), pack_root=secret_pack)

    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raising=False)
    for bad_out in (reg_pack, reg_packs):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(reg_exe)], output_root=bad_out, workspace_root=mine,
                         binary=str(reg_exe), pack_root=reg_pack)
