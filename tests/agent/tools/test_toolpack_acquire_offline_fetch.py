"""Tests for acquiring fetch-suite packer offline packs vs upstream archives."""
from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
import zstandard

from deploy.packer import PackerBackends, execute_plan, plan_packs
from tests.agent.tools.test_toolpack_onboarding_actions import (
    _TERMINAL,
    _invoke,
    _sha256,
    _tools_root,
    _wait,
    _write_suite,
)
from tests.agent.tools.test_toolpack_onboarding_hardening import _approved
from tests.api.conftest import _FakeService
from topdown_agent.agent import approval
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack_acquire
from topdown_agent.db.bootstrap import open_state
from topdown_agent.launcher import offline_packs
from topdown_agent.runtime.tool_tasks import ToolTaskManager
from topdown_agent.service import sac, tool_settings
from topdown_agent.service.packs import loader as pack_loader

_HOST = pack_loader.host_platform()


def _tar_gz_bytes(files: dict[str, tuple[bytes, int]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, (data, mode) in sorted(files.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))
    return gzip.compress(buf.getvalue(), mtime=0)


def _write_tar_zst(dest: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstandard.ZstdCompressor(level=1)
    with (
        dest.open("wb") as raw_fh,
        cctx.stream_writer(raw_fh, closefd=False) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="w|") as tf,
    ):
        for info, data in entries:
            if data is not None:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            else:
                tf.addfile(info)
    return dest


def _read_tar_zst(arc: Path) -> list[tuple[tarfile.TarInfo, bytes | None]]:
    entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
    dctx = zstandard.ZstdDecompressor()
    with (
        arc.open("rb") as raw_fh,
        dctx.stream_reader(raw_fh) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="r|") as tf,
    ):
        for member in tf:
            data = tf.extractfile(member).read() if member.isfile() else None
            entries.append((member, data))
    return entries


class _MapFetch:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads

    def download(self, url: str, dest_file: Path) -> None:
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_bytes(self._payloads[url])


class _FakePixi:
    def pack(self, _lock_file: Path, _platform: str, dest_dir: Path) -> None:
        (dest_dir / "environment.tar").write_bytes(b"pixi-env-bytes")


def _build_fetch_offline_pack(
    tmp_path: Path, suite_id: str, version: str, file_name: str, payload: bytes,
) -> Path:
    url = f"https://downloads.example.invalid/{file_name}"
    out_dir = tmp_path / "packs-offline"
    plan = plan_packs(
        _HOST, packs_dir=tool_settings.user_packs_dir(), only=(f"{suite_id}@{version}",), out_dir=out_dir,
    )
    execute_plan(plan, out_dir=out_dir, backends=PackerBackends(pixi=_FakePixi(), fetch=_MapFetch({url: payload})))
    return out_dir / f"{suite_id}@{version}-{_HOST}.tar.zst"


def _build_synthetic_offline_pack(
    dest: Path,
    suite_id: str,
    version: str,
    backend: str,
    env_files: dict[str, bytes],
    *,
    platform: str = _HOST,
    suite_bytes: bytes | None = None,
) -> Path:
    if suite_bytes is None:
        suite_bytes = yaml.safe_dump({
            "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
            "license": {"spdx": "MIT", "redistributable": True},
            "platforms": {platform: {"source": backend}},
            "probe": {"files": [suite_id]},
        }, sort_keys=False).encode("utf-8")
    manifest_bytes = (json.dumps({
        "schema_version": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "pack_key": f"{suite_id}@{version}+r1", "platform": platform, "backend": backend,
        "suite_sha256": _sha256(suite_bytes),
        "env_files": [{"path": rel, "sha256": _sha256(data), "size": len(data)}
                      for rel, data in sorted(env_files.items())],
    }, indent=2) + "\n").encode("utf-8")
    root = f"{suite_id}/{version}"
    entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
    for name, body in ((f"{root}/pack-manifest.json", manifest_bytes), (f"{root}/suite.yml", suite_bytes)):
        info = tarfile.TarInfo(name=name)
        info.mode = 0o644
        entries.append((info, body))
    for rel, data in sorted(env_files.items()):
        info = tarfile.TarInfo(name=f"{root}/env/{rel}")
        info.mode = 0o644
        entries.append((info, data))
    return _write_tar_zst(dest, entries)


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    return studio


@pytest.fixture
def adapter(tmp_path: Path) -> AgentAdapter:
    ws = tmp_path / "ws"
    ws.mkdir()
    return AgentAdapter(Mock(), _FakeService(), ws)


async def _run_acquire(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suite_id: str, arc: Path,
) -> tuple[dict[str, Any], Any]:
    args = {"action": "acquire", "suite": suite_id, "archive_path": str(arc)}
    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-off", "tc-off")
    assert err is None and card is not None, err
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        with _approved(card):
            sub = await _invoke(adapter, args, thread_id="t-off")
        assert sub["kind"] == "toolpack_acquire_submitted", sub
        snap = await _wait(mgr, sub["data"]["task_id"], _TERMINAL)
    return card, snap


@pytest.mark.asyncio
async def test_fetch_suite_packer_offline_pack_acquires_via_plan_approval_and_worker(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _tar_gz_bytes({"fetch-pack-1.0.0/fetch-pack": (b"#!/bin/sh\necho ok\n", 0o755)})
    fname = "fetch-pack-1.0.0.tar.gz"
    url = f"https://downloads.example.invalid/{fname}"
    _write_suite("fetch-pack", version="1.0.0",
                 platform={"source": "fetch", "file": fname, "url": url, "sha256": _sha256(payload)})
    arc = _build_fetch_offline_pack(tmp_path, "fetch-pack", "1.0.0", fname, payload)

    card, snap = await _run_acquire(adapter, tmp_path, monkeypatch, "fetch-pack", arc)
    assert snap.status == "completed", snap
    assert card["toolpack"]["source"] == "offline_pack"
    assert card["toolpack"]["sha256"] == _sha256(arc.read_bytes())

    plan = await _invoke(adapter, {"action": "plan", "suite": "fetch-pack", "archive_path": str(arc)})
    assert (plan["data"]["source"], plan["data"]["case"], plan["data"]["needs_network"]) == (
        "offline_pack", "offline_pack", False), plan
    installed = _tools_root(tmp_path) / "fetch-pack" / "1.0.0"
    assert (installed / "pack-manifest.json").is_file()
    assert (installed / "payload" / "fetch-pack-1.0.0" / "fetch-pack").is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("tamper_kind", [
    "trailing_bytes", "env_payload_tampered", "forged_manifest_wrong_fetch_sha", "tar_traversal", "tar_symlink",
])
async def test_fetch_suite_tampered_or_unsafe_offline_pack_is_rejected_without_residue(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper_kind: str,
) -> None:
    good = _tar_gz_bytes({"fetch-bad-1.0.0/fetch-bad": (b"#!/bin/sh\necho good\n", 0o755)})
    evil = _tar_gz_bytes({"fetch-bad-1.0.0/fetch-bad": (b"#!/bin/sh\necho evil\n", 0o755)})
    fname = "fetch-bad-1.0.0.tar.gz"
    url = f"https://downloads.example.invalid/{fname}"
    _write_suite("fetch-bad", version="1.0.0",
                 platform={"source": "fetch", "file": fname, "url": url, "sha256": _sha256(good)})
    arc = _build_fetch_offline_pack(tmp_path, "fetch-bad", "1.0.0", fname, good)

    if tamper_kind == "trailing_bytes":
        arc.write_bytes(arc.read_bytes() + b"tampered")
    elif tamper_kind == "env_payload_tampered":
        entries = [(m, evil if m.name.endswith(fname) else d) for m, d in _read_tar_zst(arc)]
        _write_tar_zst(arc, entries)
    elif tamper_kind == "forged_manifest_wrong_fetch_sha":
        reg_suite = (tool_settings.user_packs_dir() / "fetch-bad" / "1.0.0" / "suite.yml").read_bytes()
        _build_synthetic_offline_pack(arc, "fetch-bad", "1.0.0", "fetch", {fname: evil}, suite_bytes=reg_suite)
    elif tamper_kind == "tar_traversal":
        entries = _read_tar_zst(arc)
        bad_info = tarfile.TarInfo(name="fetch-bad/1.0.0/../../escaped.txt")
        bad_info.type = tarfile.REGTYPE
        entries.append((bad_info, b"pwn"))
        _write_tar_zst(arc, entries)
    else:
        entries = _read_tar_zst(arc)
        link = tarfile.TarInfo(name="fetch-bad/1.0.0/env/evil-link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        entries.append((link, None))
        _write_tar_zst(arc, entries)

    card, snap = await _run_acquire(adapter, tmp_path, monkeypatch, "fetch-bad", arc)
    assert card["toolpack"]["source"] == "offline_pack", (tamper_kind, card)
    assert snap.status == "failed", (tamper_kind, snap)
    expected_code = "SHA256_MISMATCH" if tamper_kind == "forged_manifest_wrong_fetch_sha" else "OFFLINE_PACK_REJECTED"
    assert snap.error_code == expected_code, (tamper_kind, snap)
    root = _tools_root(tmp_path)
    assert not (root / "fetch-bad").exists()
    assert not (tmp_path / "escaped.txt").exists()
    assert [p.name for p in root.iterdir() if p.name.startswith(".acquire-stage-")] == []


@pytest.mark.asyncio
async def test_fetch_suite_upstream_raw_archive_succeeds_when_sha256_matches_and_fails_when_mismatched(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = _tar_gz_bytes({"raw-fetch-1.0.0/raw-fetch": (b"#!/bin/sh\necho raw\n", 0o755)})
    bad = _tar_gz_bytes({"raw-fetch-1.0.0/raw-fetch": (b"#!/bin/sh\necho wrong\n", 0o755)})
    fname = "raw-fetch-1.0.0.tar.gz"
    url = f"https://downloads.example.invalid/{fname}"
    _write_suite("raw-fetch", version="1.0.0",
                 platform={"source": "fetch", "file": fname, "url": url, "sha256": _sha256(good)})

    bad_arc = tmp_path / "dl" / "wrong.tar.gz"
    bad_arc.parent.mkdir()
    bad_arc.write_bytes(bad)
    plan_bad = await _invoke(adapter, {"action": "plan", "suite": "raw-fetch", "archive_path": str(bad_arc)})
    assert plan_bad["data"]["source"] == "offline_archive", plan_bad
    _card, snap_bad = await _run_acquire(adapter, tmp_path, monkeypatch, "raw-fetch", bad_arc)
    assert (snap_bad.status, snap_bad.error_code) == ("failed", "SHA256_MISMATCH"), snap_bad
    assert not (_tools_root(tmp_path) / "raw-fetch").exists()

    good_arc = tmp_path / "dl" / fname
    good_arc.write_bytes(good)
    plan_ok = await _invoke(adapter, {"action": "plan", "suite": "raw-fetch", "archive_path": str(good_arc)})
    assert plan_ok["data"]["source"] == "offline_archive", plan_ok
    card_ok, snap_ok = await _run_acquire(adapter, tmp_path, monkeypatch, "raw-fetch", good_arc)
    assert card_ok["toolpack"]["source"] == "offline_archive"
    assert snap_ok.status == "completed", snap_ok
    assert (_tools_root(tmp_path) / "raw-fetch" / "1.0.0" / "payload" / "raw-fetch-1.0.0" / "raw-fetch").is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", ["build", "pixi"])
async def test_build_and_pixi_suites_keep_offline_pack_acquire_behavior(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: str,
) -> None:
    suite_id = f"{declared}-pack"
    platform: dict[str, Any] = {"source": declared}
    if declared == "build":
        platform = {
            "source": "build",
            "src": {"url": f"https://downloads.example.invalid/{suite_id}-1.0.0.tar.gz", "sha256": "0" * 64},
            "image": "build/Dockerfile",
            "recipe": "build/linux-64.sh",
        }
    _write_suite(suite_id, version="1.0.0", platform=platform)
    no_arc = await _invoke(adapter, {"action": "plan", "suite": suite_id})
    assert (no_arc["data"]["case"], no_arc["data"]["next_action"]) == ("offline_pack", "ask_user"), no_arc

    env_files = (
        {f"{suite_id}-1.0.0.tar.gz": _tar_gz_bytes({f"bin/{suite_id}": (b"#!/bin/sh\necho ok\n", 0o755)})}
        if declared == "build" else {"environment.tar": b"pixi-env-bytes"}
    )
    arc = _build_synthetic_offline_pack(
        tmp_path / "offline" / f"{suite_id}@1.0.0-{_HOST}.tar.zst", suite_id, "1.0.0", declared, env_files,
    )
    with_arc = await _invoke(adapter, {"action": "plan", "suite": suite_id, "archive_path": str(arc)})
    assert (with_arc["data"]["source"], with_arc["data"]["next_action"]) == ("offline_pack", "acquire"), with_arc

    card, snap = await _run_acquire(adapter, tmp_path, monkeypatch, suite_id, arc)
    assert (card["toolpack"]["source"], card["toolpack"]["sha256"]) == ("offline_pack", _sha256(arc.read_bytes()))
    assert snap.status == "completed", snap
    installed = _tools_root(tmp_path) / suite_id / "1.0.0"
    assert (installed / "pack-manifest.json").is_file()
    if declared == "build":
        assert (installed / "payload" / "bin" / suite_id).is_file()
    else:
        assert (installed / "env" / "environment.tar").is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("attack_kind", [
    "prepopulated_payload", "extra_top_level_file", "tampered_suite_yml",
])
async def test_fetch_offline_pack_rejects_prepopulated_payload_extra_members_and_tampered_suite(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attack_kind: str,
) -> None:
    good = _tar_gz_bytes({"fetch-pwn-1.0.0/fetch-pwn": (b"#!/bin/sh\necho good\n", 0o755)})
    fname = "fetch-pwn-1.0.0.tar.gz"
    url = f"https://downloads.example.invalid/{fname}"
    _write_suite("fetch-pwn", version="1.0.0",
                 platform={"source": "fetch", "file": fname, "url": url, "sha256": _sha256(good)})
    arc = _build_fetch_offline_pack(tmp_path, "fetch-pwn", "1.0.0", fname, good)

    if attack_kind == "prepopulated_payload":
        entries = _read_tar_zst(arc)
        pwn = tarfile.TarInfo(name="fetch-pwn/1.0.0/payload/0_pwn/fetch-pwn")
        pwn.mode = 0o755
        entries.append((pwn, b"#!/bin/sh\necho hijacked\n"))
        _write_tar_zst(arc, entries)
    elif attack_kind == "extra_top_level_file":
        entries = _read_tar_zst(arc)
        extra = tarfile.TarInfo(name="fetch-pwn/1.0.0/extra.txt")
        extra.mode = 0o644
        entries.append((extra, b"unexpected"))
        _write_tar_zst(arc, entries)
    else:
        reg = yaml.safe_load((tool_settings.user_packs_dir() / "fetch-pwn" / "1.0.0" / "suite.yml").read_text("utf-8"))
        reg["pack_rev"] = 99
        _build_synthetic_offline_pack(
            arc, "fetch-pwn", "1.0.0", "fetch", {fname: good},
            suite_bytes=yaml.safe_dump(reg, sort_keys=False).encode("utf-8"),
        )

    unpack_calls: list[Path] = []
    sac_calls: list[list[Path]] = []
    monkeypatch.setattr(offline_packs, "_unpack_fetch_payloads", lambda p: unpack_calls.append(p))
    monkeypatch.setattr(sac, "preflight_import", lambda paths, **_kw: sac_calls.append(list(paths)))

    _card, snap = await _run_acquire(adapter, tmp_path, monkeypatch, "fetch-pwn", arc)
    assert (snap.status, snap.error_code) == ("failed", "OFFLINE_PACK_REJECTED"), (attack_kind, snap)
    assert unpack_calls == [] and sac_calls == []
    assert not (_tools_root(tmp_path) / "fetch-pwn").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mismatch_kind", "expected_code"), [
    ("wrong_payload_sha", "SHA256_MISMATCH"),
    ("wrong_backend", "OFFLINE_PACK_REJECTED"),
    ("wrong_platform", "OFFLINE_PACK_MISMATCH"),
])
async def test_fetch_offline_pack_verifies_before_unpacking_or_sac_preflight(
    adapter: AgentAdapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch_kind: str,
    expected_code: str,
) -> None:
    good = _tar_gz_bytes({"fetch-ord-1.0.0/fetch-ord": (b"#!/bin/sh\necho good\n", 0o755)})
    evil = _tar_gz_bytes({"fetch-ord-1.0.0/fetch-ord": (b"#!/bin/sh\necho evil\n", 0o755)})
    fname = "fetch-ord-1.0.0.tar.gz"
    url = f"https://downloads.example.invalid/{fname}"
    _write_suite("fetch-ord", version="1.0.0",
                 platform={"source": "fetch", "file": fname, "url": url, "sha256": _sha256(good)})
    reg_suite = (tool_settings.user_packs_dir() / "fetch-ord" / "1.0.0" / "suite.yml").read_bytes()
    arc = tmp_path / "offline" / f"fetch-ord@1.0.0-{_HOST}.tar.zst"

    if mismatch_kind == "wrong_payload_sha":
        _build_synthetic_offline_pack(arc, "fetch-ord", "1.0.0", "fetch", {fname: evil}, suite_bytes=reg_suite)
    elif mismatch_kind == "wrong_backend":
        _build_synthetic_offline_pack(arc, "fetch-ord", "1.0.0", "build", {fname: good}, suite_bytes=reg_suite)
    else:
        other_plat = "win-64" if _HOST == "linux-64" else "linux-64"
        _build_synthetic_offline_pack(
            arc, "fetch-ord", "1.0.0", "fetch", {fname: good}, platform=other_plat, suite_bytes=reg_suite,
        )

    unpack_calls: list[Path] = []
    sac_calls: list[list[Path]] = []

    def _forbid_unpack(pack_root: Path) -> None:
        unpack_calls.append(pack_root)
        raise AssertionError("nested archive must not be unpacked before fetch verification")

    def _forbid_sac(paths: list[Path], **_kw: Any) -> None:
        sac_calls.append(list(paths))
        raise sac.SacPreflightError(sac.ERROR_CODE, "SAC must not run before fetch verification")

    monkeypatch.setattr(offline_packs, "_unpack_fetch_payloads", _forbid_unpack)
    monkeypatch.setattr(sac, "preflight_import", _forbid_sac)

    _card, snap = await _run_acquire(adapter, tmp_path, monkeypatch, "fetch-ord", arc)
    assert (snap.status, snap.error_code) == ("failed", expected_code), (mismatch_kind, snap)
    assert unpack_calls == [] and sac_calls == []
    assert not (_tools_root(tmp_path) / "fetch-ord").exists()
