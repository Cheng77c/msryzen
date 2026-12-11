"""Shell-level tests for deploy/linux/install.sh under a minimal no-Python PATH."""
from __future__ import annotations

import fcntl
import functools
import hashlib
import http.server
import json
import os
import pty
import select
import shutil
import signal
import subprocess
import termios
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from deploy.linux.assemble_test_release import DummyModuleSpec, create_dummy_module, pack_deterministic_tar_gz

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "deploy" / "linux" / "install.sh"


def _host_is_supported_ubuntu() -> bool:
    try:
        fields = dict(
            line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line
        )
    except OSError:
        return False
    return fields.get("ID", "").strip('"') == "ubuntu" and fields.get("VERSION_ID", "").strip('"') in ("22.04", "24.04")


# install.sh refuses hosts other than Ubuntu 22.04/24.04 by design, so it can only run on one.
pytestmark = pytest.mark.skipif(not _host_is_supported_ubuntu(), reason="install.sh supports only Ubuntu 22.04/24.04")

_MINIMAL_CMDS = (
    "bash",
    "sh",
    "mawk",
    "tar",
    "gzip",
    "sha256sum",
    "mktemp",
    "flock",
    "wc",
    "cp",
    "mv",
    "rm",
    "mkdir",
    "chmod",
    "uname",
    "sleep",
    "head",
    "grep",
    "tr",
    "sort",
    "dirname",
    "cat",
    "curl",
)


def _make_minimal_bin(tmp_path: Path, uid: int = 1000) -> Path:
    """Create a minimal PATH dir using mawk and zero host python/jq/gawk/perl.

    ``id`` is a fake reporting ``uid`` so the root refusal is testable whoever runs the suite.
    """
    bin_dir = tmp_path / "minbin"
    bin_dir.mkdir(exist_ok=True)
    fake_id = bin_dir / "id"
    fake_id.write_text(f"#!/bin/sh\necho {uid}\n", encoding="utf-8")
    fake_id.chmod(0o755)
    for name in _MINIMAL_CMDS:
        found = shutil.which(name)
        if found is None:
            continue
        link_name = "awk" if name == "mawk" else name
        target = bin_dir / link_name
        if not target.exists():
            target.symlink_to(found)
    assert (bin_dir / "awk").exists(), "mawk must be installed to test Ubuntu stock awk compatibility"
    assert not (bin_dir / "python3").exists()
    assert not (bin_dir / "python").exists()
    return bin_dir


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_shell_stub_tree(tree: Path, version: str, marker: str, slow_conda_unpack: bool) -> None:
    unpack_body = (
        "#!/usr/bin/env bash\n"
        + ("sleep 5\n" if slow_conda_unpack else "")
        + "printf '%s\\n' \"$PWD\" > \"$PWD/relocated.prefix\"\n"
    )
    stub_py = "#!/usr/bin/env bash\nif [ \"${1:-}\" = '-B' ]; then shift; fi\nexec bash \"$@\"\n"
    files = {
        "core/bin/python": stub_py,
        "core/bin/conda-unpack": unpack_body,
        "viewer-env/bin/python": stub_py,
        "viewer-env/bin/conda-unpack": unpack_body,
        "app/VERSION": f"{version}+1234567890ab\n",
        "app/marker.txt": f"{marker}\n",
        "chatui/server.js": "// stub\n",
        "viewer/schema.sql": "-- stub\n",
    }
    for rel, content in files.items():
        p = tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        if rel.endswith(("python", "conda-unpack")):
            p.chmod(0o755)


def _make_shell_release(
    out_dir: Path,
    *,
    version: str = "0.2.0-beta.1",
    with_vendor_module: bool = True,
    marker: str = "r1",
    slow_conda_unpack: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Create a self-contained test release runnable by install.sh without real conda envs."""
    stage = out_dir / ".stage"
    tree = stage / "tree"
    _write_shell_stub_tree(tree, version, marker, slow_conda_unpack)

    out_dir.mkdir(parents=True, exist_ok=True)
    archives: list[dict[str, Any]] = []
    arc_hashes: dict[str, str] = {}
    for comp in ("app", "chatui", "core", "viewer-env", "viewer"):
        fname = f"{comp}.tar.gz"
        size, sha = pack_deterministic_tar_gz(tree / comp, out_dir / fname)
        arc_hashes[fname] = sha
        archives.append({"file": fname, "size": size, "sha256": sha})

    canonical = "".join(f"{arc_hashes[n]}  {n}\n" for n in sorted(arc_hashes))
    digest = _sha256_bytes(canonical.encode("utf-8"))[:12]
    bundle = {"schema": 1, "bundle_version": version, "digest": digest, "source_commit": "0" * 40}
    bundle_text = json.dumps(bundle, indent=2) + "\n"
    (tree / "bundle.json").write_text(bundle_text, encoding="utf-8")
    (out_dir / "bundle.json").write_text(bundle_text, encoding="utf-8")

    sha_lines = [
        f"{_sha256_bytes(p.read_bytes())}  {p.relative_to(tree).as_posix()}\n"
        for p in sorted(tree.rglob("*"))
        if p.is_file()
    ]
    (out_dir / "files.sha256").write_text("".join(sha_lines), encoding="utf-8")
    for extra in ("bundle.json", "files.sha256"):
        ep = out_dir / extra
        archives.append({"file": extra, "size": ep.stat().st_size, "sha256": _sha256_bytes(ep.read_bytes())})

    modules: dict[str, Any] = {
        "wine": create_dummy_module(
            out_dir,
            DummyModuleSpec(
                name="wine",
                version="11.23",
                default=True,
                extra_files={"bin/wine": "#!/bin/sh\n"},
            ),
        )
    }
    if with_vendor_module:
        modules["vendor-demo"] = create_dummy_module(
            out_dir,
            DummyModuleSpec(
                name="vendor-demo",
                version="1.0.0",
                depends=("wine",),
                default=True,
                vendor_licenses=("thermo", "bruker"),
            ),
        )

    rel_obj: dict[str, Any] = {
        "schema": 1,
        "product_version": version,
        "source_commit": "0" * 40,
        "runtime": {"digest": digest, "archives": archives},
        "modules": modules,
        "restricted": {},
    }
    (out_dir / "release.json").write_text(json.dumps(rel_obj, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(stage)
    return f"runtime-{version}-{digest}", rel_obj


def _base_env(tmp_path: Path, min_bin: Path) -> tuple[dict[str, str], Path, Path, Path]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    # Exercise Chinese characters and spaces in XDG_DATA_HOME / XDG_STATE_HOME.
    xdg_data = tmp_path / "测试 目录" / "data home"
    xdg_state = tmp_path / "测试 目录" / "state home"
    env = {
        "PATH": str(min_bin),
        "HOME": str(home),
        "XDG_DATA_HOME": str(xdg_data),
        "XDG_STATE_HOME": str(xdg_state),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    return env, home, xdg_data / "msryzen", xdg_state / "msryzen"


def _read_pty_once(master_fd: int) -> bytes | None:
    try:
        return os.read(master_fd, 4096)
    except OSError:
        return None


def _run_with_pty(cmd: list[str], env: dict[str, str], reply: bytes) -> tuple[int, str]:
    """Run ``cmd`` attached to a controlling pseudo-terminal and feed ``reply`` once prompted."""
    master_fd, slave_fd = pty.openpty()

    def _set_ctty() -> None:
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(
        cmd,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
        preexec_fn=_set_ctty,
    )
    os.close(slave_fd)
    chunks: list[bytes] = []
    sent = False
    deadline = time.monotonic() + 20.0
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master_fd], [], [], 0.1)
            if not ready and proc.poll() is not None:
                break
            if not ready:
                continue
            data = _read_pty_once(master_fd)
            if not data:
                break
            chunks.append(data)
            if not sent and b"[y/N]:" in b"".join(chunks):
                os.write(master_fd, reply)
                sent = True
        rc = proc.wait(timeout=10)
    finally:
        os.close(master_fd)
    return rc, b"".join(chunks).decode("utf-8", errors="replace")



class _FlakyRangeHandler(http.server.SimpleHTTPRequestHandler):
    """Serves byte ranges and cuts the first response for each archive halfway through."""

    cut_once: set[str] = set()
    range_support = True

    def do_GET(self) -> None:
        path = Path(self.translate_path(self.path))
        if not path.name.endswith(".tar.gz") or not path.is_file():
            super().do_GET()
            return
        data = path.read_bytes()
        start = 0
        header = self.headers.get("Range", "")
        if self.range_support and header.startswith("bytes="):
            start = int(header[len("bytes="):].split("-", 1)[0] or 0)
        body = data[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if path.name not in self.cut_once:
            self.cut_once.add(path.name)
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)

class TestInstallShOfflineAndOnline:
    def test_offline_vendor_license_refuse_accept_and_cjk_space_paths(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "release v1"
        rt_name, rel_obj = _make_shell_release(rel_dir, with_vendor_module=True)
        env, home, data_dir, _ = _base_env(tmp_path, min_bin)

        # Non-interactive without --accept-vendor-licenses must refuse.
        res_refuse = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_refuse.returncode != 0
        assert "--accept-vendor-licenses" in res_refuse.stderr
        assert not (data_dir / "current.json").exists()

        # Interactive decline via PTY must refuse.
        rc_no, out_no = _run_with_pty(["bash", str(INSTALL_SH), "--offline", str(rel_dir)], env, b"n\n")
        assert rc_no != 0
        assert "not accepted" in out_no.lower()

        # Interactive accept via PTY installs runtime, runs conda-unpack in final dir, and writes entrypoint.
        rc_yes, out_yes = _run_with_pty(["bash", str(INSTALL_SH), "--offline", str(rel_dir)], env, b"y\n")
        assert rc_yes == 0, out_yes
        assert "not on your PATH" in out_yes
        cur = json.loads((data_dir / "current.json").read_text(encoding="utf-8"))
        assert cur == {"current": rt_name, "previous": None}
        inst = json.loads((data_dir / "installed.json").read_text(encoding="utf-8"))
        assert inst["schema"] == 1
        assert set(inst["modules"].keys()) == {"wine", "vendor-demo"}
        # conda-unpack ran inside the final runtime path (with Chinese + space intact).
        reloc = (data_dir / rt_name / "core" / "relocated.prefix").read_text(encoding="utf-8").strip()
        assert reloc == str(data_dir / rt_name / "core")
        assert (home / ".local" / "bin" / "msryzen").is_file()

        # Re-running with --accept-vendor-licenses skips already-installed modules with matching digest.
        wine_digest = rel_obj["modules"]["wine"]["digest"]
        sentinel = data_dir / "modules" / f"wine-{wine_digest}" / "sentinel.keep"
        sentinel.write_text("keep", encoding="utf-8")
        res_re = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir), "--accept-vendor-licenses"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_re.returncode == 0, res_re.stderr
        assert sentinel.is_file()

    @pytest.mark.parametrize("range_support", [True, False], ids=["resume", "restart"])
    def test_online_install_recovers_from_a_dropped_download(self, tmp_path: Path, range_support: bool) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "srv"
        rt, _ = _make_shell_release(rel_dir, version="0.2.0", with_vendor_module=True, marker="flaky")
        # The pause between attempts only matters against a real server; skip it here.
        (min_bin / "sleep").unlink()
        (min_bin / "sleep").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (min_bin / "sleep").chmod(0o755)
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        handler_cls = type("Flaky", (_FlakyRangeHandler,), {"cut_once": set(), "range_support": range_support})
        handler = functools.partial(handler_cls, directory=str(rel_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res = subprocess.run(
                ["bash", str(INSTALL_SH), "--mirror", f"http://127.0.0.1:{server.server_address[1]}",
                 "--accept-vendor-licenses"],
                env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
            )
        finally:
            server.shutdown()
            server.server_close()
        assert res.returncode == 0, res.stderr
        assert "Download interrupted" in res.stderr
        assert handler_cls.cut_once
        assert json.loads((data_dir / "current.json").read_text(encoding="utf-8"))["current"] == rt

    def test_online_mirror_install_and_upgrade_keeps_previous(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel1_dir = tmp_path / "srv1"
        rel2_dir = tmp_path / "srv2"
        rt1, _ = _make_shell_release(rel1_dir, version="0.2.0", with_vendor_module=True, marker="one")
        rt2, _ = _make_shell_release(rel2_dir, version="0.2.1", with_vendor_module=False, marker="two")
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(rel1_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res = subprocess.run(
                [
                    "bash",
                    str(INSTALL_SH),
                    "--mirror",
                    f"http://127.0.0.1:{port}",
                    "--accept-vendor-licenses",
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr
        finally:
            server.shutdown()
            server.server_close()

        assert json.loads((data_dir / "current.json").read_text(encoding="utf-8")) == {
            "current": rt1,
            "previous": None,
        }

        res2 = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel2_dir), "--accept-vendor-licenses"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res2.returncode == 0, res2.stderr
        assert json.loads((data_dir / "current.json").read_text(encoding="utf-8")) == {
            "current": rt2,
            "previous": rt1,
        }

    def test_l4_five_archive_release_and_module_conda_envs_relocation(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel-l4"
        rt_name, rel_obj = _make_shell_release(rel_dir, version="0.2.5", with_vendor_module=False, marker="l4")
        # Mimic L-4 make-release.py: keep only the 5 .tar.gz archives in runtime.archives
        # while bundle.json and files.sha256 remain sibling files in the release dir.
        rel_obj["runtime"]["archives"] = [
            arc for arc in rel_obj["runtime"]["archives"] if arc["file"].endswith(".tar.gz")
        ]
        # Add a module declaring conda_envs in its manifest.json.
        stage_mod = tmp_path / "mod-conda-stage"
        (stage_mod / "subenv" / "bin").mkdir(parents=True)
        (stage_mod / "manifest.json").write_text(
            json.dumps({"schema": 1, "name": "conda-mod", "conda_envs": ["subenv"]}) + "\n",
            encoding="utf-8",
        )
        unpack = stage_mod / "subenv" / "bin" / "conda-unpack"
        unpack.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$PWD\" > \"$PWD/reloc.ok\"\n", encoding="utf-8")
        unpack.chmod(0o755)
        tmp_tar = rel_dir / ".tmp-conda-mod.tar.gz"
        size, sha = pack_deterministic_tar_gz(stage_mod, tmp_tar)
        dig = sha[:12]
        tar_name = f"conda-mod-{dig}.tar.gz"
        tmp_tar.rename(rel_dir / tar_name)
        rel_obj["modules"]["conda-mod"] = {
            "version": "1.0.0",
            "digest": dig,
            "depends": [],
            "default": True,
            "payload": {"file": tar_name, "size": size, "sha256": sha},
            "vendor_licenses": [],
            "tools": {"demo": {"version": "1.0.0", "license": "MIT"}},
        }
        (rel_dir / "release.json").write_text(json.dumps(rel_obj, indent=2) + "\n", encoding="utf-8")

        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert json.loads((data_dir / "current.json").read_text(encoding="utf-8"))["current"] == rt_name
        reloc_file = data_dir / "modules" / f"conda-mod-{dig}" / "subenv" / "reloc.ok"
        assert reloc_file.read_text(encoding="utf-8").strip() == str(reloc_file.parent)


class TestInstallShAttackList:
    def test_rejects_path_traversal_in_release_json(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel"
        _, rel_obj = _make_shell_release(rel_dir, with_vendor_module=False)
        rel_obj["runtime"]["archives"][0]["file"] = "../escape.tar.gz"
        (rel_dir / "release.json").write_text(json.dumps(rel_obj), encoding="utf-8")
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert not (data_dir / "current.json").exists()

    def test_sha_mismatch_leaves_previous_install_intact(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel1, rel2 = tmp_path / "rel1", tmp_path / "rel2"
        rt1, _ = _make_shell_release(rel1, version="0.2.0", with_vendor_module=False, marker="good")
        _make_shell_release(rel2, version="0.2.1", with_vendor_module=False, marker="bad")
        # Tamper one byte in rel2/app.tar.gz while preserving size.
        raw_bytes = bytearray((rel2 / "app.tar.gz").read_bytes())
        raw_bytes[-1] ^= 0xFF
        (rel2 / "app.tar.gz").write_bytes(bytes(raw_bytes))

        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        assert subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel1)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        ).returncode == 0

        res2 = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel2)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res2.returncode != 0
        assert "sha256 mismatch" in res2.stderr.lower()
        assert json.loads((data_dir / "current.json").read_text(encoding="utf-8"))["current"] == rt1

    def test_corrupt_current_json_fails_closed(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel"
        _make_shell_release(rel_dir, with_vendor_module=False)
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        data_dir.mkdir(parents=True)
        (data_dir / "current.json").write_text("{broken json", encoding="utf-8")

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert "corrupt" in res.stderr.lower()

    def test_concurrent_install_fails_fast_via_flock(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel"
        _make_shell_release(rel_dir, with_vendor_module=False)
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        data_dir.mkdir(parents=True)
        lock_file = data_dir / ".install.lock"
        holder = subprocess.Popen(
            ["flock", "-x", str(lock_file), "sleep", "10"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(0.2)
            res = subprocess.run(
                ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode != 0
            assert "already in progress" in res.stderr.lower()
        finally:
            holder.terminate()
            holder.wait(timeout=5)

    def test_root_install_is_refused_before_any_download(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path, uid=0)
        rel_dir = tmp_path / "rel"
        _make_shell_release(rel_dir, with_vendor_module=False)
        env, home, data_dir, _ = _base_env(tmp_path, min_bin)

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir), "--accept-vendor-licenses"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 1
        assert "regular (non-root) user" in res.stderr
        assert "useradd -m" in res.stderr
        assert not data_dir.exists()
        assert not (home / ".local" / "bin" / "msryzen").exists()

    def test_entrypoint_refuses_root_start_and_keeps_cwd_off_sys_path(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel"
        rt_name, _ = _make_shell_release(rel_dir, with_vendor_module=False)
        env, home, data_dir, _ = _base_env(tmp_path, min_bin)
        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir), "--accept-vendor-licenses"],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        argv_log = tmp_path / "argv.txt"
        recorder = data_dir / rt_name / "core" / "bin" / "python"
        recorder.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > '{argv_log}'\n", encoding="utf-8")
        entry = [str(home / ".local" / "bin" / "msryzen")]

        (min_bin / "id").write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
        refused = subprocess.run([*entry, "start"], env=env, capture_output=True, text=True, check=False)
        assert refused.returncode == 1
        assert "cannot start as root" in refused.stderr
        assert not argv_log.exists()

        passed = subprocess.run([*entry, "status"], env=env, capture_output=True, text=True, check=False)
        assert passed.returncode == 0, passed.stderr
        assert argv_log.read_text(encoding="utf-8").split() == ["-P", "-m", "topdown_agent.launcher", "status"]

    def test_foreign_entrypoint_is_never_overwritten(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel"
        _make_shell_release(rel_dir, with_vendor_module=False)
        env, home, data_dir, _ = _base_env(tmp_path, min_bin)
        entry = home / ".local" / "bin" / "msryzen"
        entry.parent.mkdir(parents=True)
        entry.write_text("#!/bin/sh\necho keep-me\n", encoding="utf-8")

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert "not managed by msryzen" in res.stderr.lower()
        assert entry.read_text(encoding="utf-8") == "#!/bin/sh\necho keep-me\n"
        assert not (data_dir / "current.json").exists()

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
    def test_interrupted_install_leaves_previous_working_install_intact(
        self,
        tmp_path: Path,
        sig: signal.Signals,
    ) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel1, rel2 = tmp_path / "rel1", tmp_path / "rel2"
        rt1, _ = _make_shell_release(rel1, version="0.2.0", with_vendor_module=False, marker="good")
        rt2, _ = _make_shell_release(
            rel2,
            version="0.2.1",
            with_vendor_module=False,
            marker="slow",
            slow_conda_unpack=True,
        )
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        assert subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel1)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        ).returncode == 0

        proc = subprocess.Popen(
            ["bash", str(INSTALL_SH), "--offline", str(rel2)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            # Allow enough time under -n 8 load for offline extraction to move rt2 into place.
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not (data_dir / rt2).exists():
                time.sleep(0.05)
            assert (data_dir / rt2).exists(), "rel2 never reached runtime relocation before interrupt"
            proc.send_signal(sig)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
        assert proc.returncode != 0
        if sig == signal.SIGTERM:
            assert not (data_dir / rt2).exists()
        assert json.loads((data_dir / "current.json").read_text(encoding="utf-8")) == {
            "current": rt1,
            "previous": None,
        }
        assert (data_dir / rt1 / "app" / "marker.txt").read_text(encoding="utf-8").strip() == "good"

    def test_vendor_license_prompt_omits_oss_files_and_deduplicates_vendors(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel-eula"
        _, rel_obj = _make_shell_release(rel_dir, with_vendor_module=False)
        ip_mod = create_dummy_module(
            rel_dir,
            DummyModuleSpec(
                name="informed-proteomics",
                version="1.1.7867",
                depends=("wine",),
                default=True,
                vendor_licenses=("thermo",),
            ),
        )
        ip_lic = "licenses/informed-proteomics-BSD-2-Clause.txt"
        ip_mod["tools"] = {
            "pbfgen": {"version": "1.1.7867", "license": "BSD-2-Clause", "license_file": ip_lic},
            "promex": {"version": "1.1.7867", "license": "BSD-2-Clause", "license_file": ip_lic},
            "mspathfindert": {"version": "1.1.7867", "license": "BSD-2-Clause", "license_file": ip_lic},
        }
        td_mod = create_dummy_module(
            rel_dir,
            DummyModuleSpec(
                name="topdown",
                version="1.8.1",
                depends=("wine",),
                default=True,
                vendor_licenses=("thermo", "agilent", "bruker"),
            ),
        )
        td_mod["tools"] = {
            "msconvert": {
                "version": "3.0.26058",
                "license": "Apache-2.0",
                "license_file": "licenses/proteowizard-Apache-2.0.txt",
            },
            "toppic": {"version": "1.8.1", "license": "Apache-2.0", "license_file": "licenses/toppic-LICENSE"},
            "flashdeconv": {
                "version": "3.5.0",
                "license": "BSD-3-Clause",
                "license_file": "licenses/openms-BSD-3-Clause.txt",
            },
        }
        rel_obj["modules"]["informed-proteomics"] = ip_mod
        rel_obj["modules"]["topdown"] = td_mod
        (rel_dir / "release.json").write_text(json.dumps(rel_obj, indent=2) + "\n", encoding="utf-8")

        env, _, data_dir, _ = _base_env(tmp_path, min_bin)
        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir), "--accept-vendor-licenses"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        for oss_file in (
            "informed-proteomics-BSD-2-Clause.txt",
            "proteowizard-Apache-2.0.txt",
            "toppic-LICENSE",
            "openms-BSD-3-Clause.txt",
        ):
            assert oss_file not in res.stdout
        assert res.stdout.count("  * thermo:") == 1
        assert res.stdout.count("  * agilent:") == 1
        assert res.stdout.count("  * bruker:") == 1
        assert f"{data_dir}/modules/informed-proteomics-{ip_mod['digest']}/licenses" in res.stdout
        assert f"{data_dir}/modules/topdown-{td_mod['digest']}/licenses" in res.stdout
        assert "THIRD-PARTY-NOTICES.txt" in res.stdout

    def test_piped_curl_install_reads_tty_and_refuses_cleanly_without_tty(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        rel_dir = tmp_path / "rel-pipe"
        rt_name, _ = _make_shell_release(rel_dir, with_vendor_module=True)
        shutil.copy2(INSTALL_SH, rel_dir / "install.sh")

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(rel_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            pipe_cmd = f"set -o pipefail; curl -fsSL {base_url}/install.sh | bash -s -- --mirror {base_url}"
            env, _, data_dir, _ = _base_env(tmp_path, min_bin)

            # Non-interactive piped install without flag must refuse cleanly with piped-flag instructions.
            res_refuse = subprocess.run(
                ["bash", "-c", pipe_cmd],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res_refuse.returncode == 1, res_refuse.stderr
            assert "| bash -s -- --accept-vendor-licenses" in res_refuse.stderr
            assert not (data_dir / "current.json").exists()

            # Interactive piped install via controlling PTY reads decline from /dev/tty.
            rc_no, out_no = _run_with_pty(["bash", "-c", pipe_cmd], env, b"n\n")
            assert rc_no == 1, out_no
            assert "not accepted" in out_no.lower()
            assert not (data_dir / "current.json").exists()

            # Interactive piped install via controlling PTY reads accept from /dev/tty and installs cleanly.
            rc_yes, out_yes = _run_with_pty(["bash", "-c", pipe_cmd], env, b"y\n")
            assert rc_yes == 0, out_yes
            cur = json.loads((data_dir / "current.json").read_text(encoding="utf-8"))
            assert cur == {"current": rt_name, "previous": None}
        finally:
            server.shutdown()
            server.server_close()

    def test_preflight_warns_with_guidance_when_bwrap_missing_and_install_continues(
        self, tmp_path: Path,
    ) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        assert not (min_bin / "bwrap").exists()
        rel_dir = tmp_path / "rel-no-bwrap"
        rt_name, _ = _make_shell_release(rel_dir, with_vendor_module=False)
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        cur = json.loads((data_dir / "current.json").read_text(encoding="utf-8"))
        assert cur == {"current": rt_name, "previous": None}
        combined = res.stdout + res.stderr
        assert "bubblewrap" in combined and "apt" in combined
        assert "apparmor_restrict_unprivileged_userns" in combined

    def test_preflight_warns_with_apparmor_guidance_when_bwrap_userns_blocked_and_install_continues(
        self, tmp_path: Path,
    ) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        fake_bwrap = min_bin / "bwrap"
        fake_bwrap.write_text(
            "#!/bin/sh\necho 'bwrap: setting up uid map: Permission denied' >&2\nexit 1\n",
            encoding="utf-8",
        )
        fake_bwrap.chmod(0o755)
        rel_dir = tmp_path / "rel-blocked-bwrap"
        rt_name, _ = _make_shell_release(rel_dir, with_vendor_module=False)
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        cur = json.loads((data_dir / "current.json").read_text(encoding="utf-8"))
        assert cur == {"current": rt_name, "previous": None}
        combined = res.stdout + res.stderr
        assert "bubblewrap" in combined
        assert "apparmor_restrict_unprivileged_userns" in combined

    def test_preflight_bwrap_probe_passes_clearenv(self, tmp_path: Path) -> None:
        min_bin = _make_minimal_bin(tmp_path)
        argv_log = tmp_path / "bwrap_argv.txt"
        fake_bwrap = min_bin / "bwrap"
        fake_bwrap.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$*\" > '{argv_log}'\n"
            "for arg in \"$@\"; do\n"
            "  if [ \"$arg\" = \"--clearenv\" ]; then exit 0; fi\n"
            "done\n"
            "echo 'missing --clearenv' >&2\nexit 1\n",
            encoding="utf-8",
        )
        fake_bwrap.chmod(0o755)
        rel_dir = tmp_path / "rel-clearenv-bwrap"
        rt_name, _ = _make_shell_release(rel_dir, with_vendor_module=False)
        env, _, data_dir, _ = _base_env(tmp_path, min_bin)

        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--offline", str(rel_dir)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        cur = json.loads((data_dir / "current.json").read_text(encoding="utf-8"))
        assert cur == {"current": rt_name, "previous": None}
        assert "--clearenv" in argv_log.read_text(encoding="utf-8")
        assert "cannot create unprivileged user namespaces" not in (res.stdout + res.stderr)


