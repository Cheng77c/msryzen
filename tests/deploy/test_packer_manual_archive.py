"""Packing a ``source: manual`` suite from a build-machine directory of user-supplied archives."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
import zstandard

from deploy import packer
from deploy.packer import PackerError

REPO = Path(__file__).resolve().parents[2]
TOP = "omega-1.0"
ARCHIVE_NAME = "omega-win-1.0.zip"
KEEP = [f"{TOP}/LICENSE", f"{TOP}/omega.exe", f"{TOP}/libcore.dll", f"{TOP}/data/*"]
ZIP_FILES = {
    f"{TOP}/LICENSE": b"license",
    f"{TOP}/omega.exe": b"MZ-cli",
    f"{TOP}/omega_gui.exe": b"MZ-gui",
    f"{TOP}/libcore.dll": b"MZ-core",
    f"{TOP}/Qt5Core.dll": b"MZ-qt",
    f"{TOP}/libcore.dll.a": b"import-lib",
    f"{TOP}/data/table.txt": b"table",
    f"{TOP}/data/deep/more.txt": b"more",
}


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _tree(
    tmp_path: Path, *, keep: list[str] | None = None, notices: bool = True, redistributable: bool = True
) -> tuple[Path, Path, str]:
    """Return (packs_dir, archives_dir, archive_sha) for a one-suite win-64 manual pack."""
    archives = tmp_path / "archives"
    archives.mkdir()
    blob = _zip_bytes(ZIP_FILES)
    (archives / ARCHIVE_NAME).write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    entry: dict[str, Any] = {"source": "manual", "file": ARCHIVE_NAME, "sha256": sha}
    if keep is not None:
        entry["keep"] = keep
    doc = {
        "pack_schema": 1,
        "id": "omega-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": redistributable},
        "platforms": {"win-64": entry},
    }
    sdir = tmp_path / "packs" / "omega-suite" / "1.0.0"
    sdir.mkdir(parents=True)
    (sdir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    if notices:
        (sdir / "licenses" / "win-64").mkdir(parents=True)
        (sdir / "licenses" / "win-64" / "THIRD-PARTY-NOTICES.txt").write_text("libcore: MIT\n", encoding="utf-8")
        (sdir / "licenses" / "linux-64").mkdir()
        (sdir / "licenses" / "linux-64" / "OTHER.txt").write_text("not for win\n", encoding="utf-8")
    pre = tmp_path / "packs" / "_release" / "preinstall.yml"
    pre.parent.mkdir()
    pre.write_text(
        yaml.safe_dump({"schema_version": 1, "platforms": {"win-64": ["omega-suite@1.0.0"]}}), encoding="utf-8"
    )
    return tmp_path / "packs", archives, sha


def _members(archive: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    with (
        archive.open("rb") as raw,
        zstandard.ZstdDecompressor().stream_reader(raw) as zfh,
        tarfile.open(fileobj=zfh, mode="r|") as tf,
    ):
        for m in tf:
            if m.isfile():
                fh = tf.extractfile(m)
                assert fh is not None
                out[m.name] = fh.read()
    return out


def _run(packs: Path, out: Path, *extra: str, mode: str = "--preinstall") -> int:
    return packer.main(
        ["--platform", "win-64", "--packs-dir", str(packs), mode, "--execute", "--out", str(out), *extra]
        if mode == "--preinstall"
        else ["--platform", "win-64", "--packs-dir", str(packs), "--only", "omega-suite@1.0.0", "--execute",
              "--out", str(out), *extra]
    )


def test_manual_archive_found_and_verified_is_packed_with_prune_and_notices(tmp_path: Path) -> None:
    packs, archives, sha = _tree(tmp_path, keep=KEEP)
    out = tmp_path / "out"
    assert _run(packs, out, "--manual-archives", str(archives)) == 0

    arc = out / "omega-suite@1.0.0-win-64.tar.zst"
    members = _members(arc)
    meta = json.loads(members["omega-suite/1.0.0/pack-manifest.json"])
    assert meta["backend"] == "manual"
    inner = zipfile.ZipFile(io.BytesIO(members[f"omega-suite/1.0.0/env/{ARCHIVE_NAME}"]))
    assert sorted(inner.namelist()) == sorted(
        [f"{TOP}/{n}" for n in ("LICENSE", "omega.exe", "libcore.dll", "data/table.txt", "data/deep/more.txt")]
    )
    assert members["omega-suite/1.0.0/env/licenses/THIRD-PARTY-NOTICES.txt"] == b"libcore: MIT\n"
    assert not [n for n in members if "OTHER.txt" in n or "win-64/" in n.split("env/")[-1]]
    manifest = json.loads((out / "manifest-win-64.json").read_text(encoding="utf-8"))
    assert manifest["packages"][0]["status"] == "packaged"
    assert manifest["packages"][0]["filename"] == arc.name
    assert packer.main(
        ["--platform", "win-64", "--packs-dir", str(packs), "--preinstall", "--verify", str(out)]
    ) == 0
    assert sha  # the source archive digest is what the suite declares, not the pruned zip


def test_pruned_pack_is_deterministic(tmp_path: Path) -> None:
    packs, archives, _ = _tree(tmp_path, keep=KEEP)
    assert _run(packs, tmp_path / "a", "--manual-archives", str(archives)) == 0
    assert _run(packs, tmp_path / "b", "--manual-archives", str(archives)) == 0
    name = "omega-suite@1.0.0-win-64.tar.zst"
    assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_manual_archive_without_keep_is_packed_verbatim(tmp_path: Path) -> None:
    packs, archives, _ = _tree(tmp_path)
    out = tmp_path / "out"
    assert _run(packs, out, "--manual-archives", str(archives)) == 0
    members = _members(out / "omega-suite@1.0.0-win-64.tar.zst")
    assert members[f"omega-suite/1.0.0/env/{ARCHIVE_NAME}"] == (archives / ARCHIVE_NAME).read_bytes()


def test_sha_mismatch_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    packs, archives, sha = _tree(tmp_path, keep=KEEP)
    (archives / ARCHIVE_NAME).write_bytes(_zip_bytes({"x/y": b"tampered"}))
    out = tmp_path / "out"
    assert _run(packs, out, "--manual-archives", str(archives)) == 1
    err = capsys.readouterr().err
    assert ARCHIVE_NAME in err and sha in err and "mismatch" in err
    assert not list(out.glob("*.tar.zst"))


def test_missing_archive_in_dir_is_actionable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    packs, archives, sha = _tree(tmp_path, keep=KEEP)
    (archives / ARCHIVE_NAME).unlink()
    assert _run(packs, tmp_path / "out", "--manual-archives", str(archives)) == 1
    err = capsys.readouterr().err
    assert ARCHIVE_NAME in err and sha in err and str(archives) in err


def test_preinstall_without_manual_archives_dir_fails_with_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packs, _, sha = _tree(tmp_path, keep=KEEP)
    assert _run(packs, tmp_path / "out") == 1
    err = capsys.readouterr().err
    assert ARCHIVE_NAME in err and sha in err and "--manual-archives" in err


def test_only_selection_without_dir_still_records_manual_entry_only(tmp_path: Path) -> None:
    packs, _, _ = _tree(tmp_path, keep=KEEP)
    out = tmp_path / "out"
    assert _run(packs, out, mode="--only") == 0
    manifest = json.loads((out / "manifest-win-64.json").read_text(encoding="utf-8"))
    assert manifest["packages"][0]["status"] == "manual"
    assert not list(out.glob("*.tar.zst"))


def test_keep_pattern_matching_nothing_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    packs, archives, _ = _tree(tmp_path, keep=[*KEEP, f"{TOP}/renamed.dll"])
    assert _run(packs, tmp_path / "out", "--manual-archives", str(archives)) == 1
    assert "renamed.dll" in capsys.readouterr().err


def test_keep_is_rejected_on_non_manual_source(tmp_path: Path) -> None:
    packs, _, _ = _tree(tmp_path, keep=KEEP)
    suite = packs / "omega-suite" / "1.0.0" / "suite.yml"
    doc = yaml.safe_load(suite.read_text(encoding="utf-8"))
    doc["platforms"]["win-64"].update(source="fetch", url="https://example.invalid/a.zip")
    suite.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(PackerError, match="keep"):
        packer.plan_packs("win-64", packs_dir=packs)


def test_offline_import_unpacks_manual_backend_payload(tmp_path: Path) -> None:
    from topdown_agent.launcher import offline_packs

    packs, archives, _ = _tree(tmp_path, keep=KEEP)
    out = tmp_path / "out"
    assert _run(packs, out, "--manual-archives", str(archives)) == 0
    tools = tmp_path / "tools"
    result = offline_packs.import_offline_pack(out / "omega-suite@1.0.0-win-64.tar.zst", tools_root=tools)
    assert result.status == "imported"
    assert (tools / "omega-suite" / "1.0.0" / "payload" / TOP / "omega.exe").read_bytes() == b"MZ-cli"
    assert not (tools / "omega-suite" / "1.0.0" / "payload" / TOP / "Qt5Core.dll").exists()


def test_non_redistributable_manual_suite_is_never_packed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    packs, archives, _ = _tree(tmp_path, keep=KEEP, redistributable=False)
    out = tmp_path / "out"
    assert _run(packs, out, "--manual-archives", str(archives), mode="--only") == 1
    assert "redistributable" in capsys.readouterr().err
    assert not list(out.glob("*.tar.zst")) and not list(out.glob("manifest-*.json"))


def test_only_selection_can_require_the_archive(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    packs, _, sha = _tree(tmp_path, keep=KEEP)
    assert _run(packs, tmp_path / "out", "--require-manual", mode="--only") == 1
    err = capsys.readouterr().err
    assert ARCHIVE_NAME in err and sha in err and "--manual-archives" in err


def test_schema_rejects_keep_on_non_manual_source() -> None:
    from topdown_agent.service.packs import suite_problems

    doc = {
        "pack_schema": 1, "id": "omega-suite", "version": "1.0.0", "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"win-64": {"source": "fetch", "url": "https://example.invalid/a.zip", "keep": ["a"]}},
    }
    assert any("keep" in msg for msg in suite_problems(doc))
    doc["platforms"]["win-64"] = {"source": "manual", "file": "a.zip", "sha256": "0" * 64, "keep": ["a"]}
    assert suite_problems(doc) == []
