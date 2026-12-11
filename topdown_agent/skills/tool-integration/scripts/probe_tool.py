#!/usr/bin/env python3
"""Probe an external tool binary or script in the bash sandbox (L5S section 2.5).

Saves raw introspection outputs (-write_ini, --help/-h/--version) and probe.json
under .msryzen/integrations/<name>/ so the agent keeps logs on disk while
reading a bounded JSON receipt with scope='bash_sandbox'.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir

INTROSPECTION_TIMEOUT_S = 20.0
INTEGRATIONS_DIR = Path(".msryzen") / "integrations"
_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_CFBF_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_INSTALLER_MARKERS: tuple[tuple[bytes, str], ...] = (
    (b"NullsoftInst", "nsis"),
    (b"Nullsoft.NSIS", "nsis"),
    (b"Inno Setup", "inno"),
    (b"InnoSetupLdrWindow", "inno"),
    (b"InstallShield", "installshield"),
)
_SCAN_CHUNK = 65536


def _resolve_program(raw: str) -> Path | None:
    if os.sep in raw or (os.altsep and os.altsep in raw) or Path(raw).is_absolute():
        candidate = Path(raw)
        return candidate if candidate.exists() else None
    found = shutil.which(raw)
    return Path(found) if found else None


def _match_installer_marker(buf: bytes) -> str | None:
    for marker, kind in _INSTALLER_MARKERS:
        if marker in buf:
            return kind
    return None


def _scan_pe_installer(path: Path) -> str | None:
    overlap = max(len(m) for m, _ in _INSTALLER_MARKERS)
    tail = b""
    try:
        fh = path.open("rb")
    except OSError:
        return None
    with fh:
        while chunk := fh.read(_SCAN_CHUNK):
            found = _match_installer_marker(tail + chunk)
            if found is not None:
                return found
            tail = (tail + chunk)[-overlap:]
    return None


def _is_valid_pe(path: Path, head: bytes) -> bool:
    if len(head) < 0x40 or head[:2] != b"MZ":
        return False
    pe_off = int.from_bytes(head[0x3C:0x40], "little")
    try:
        with path.open("rb") as fh:
            fh.seek(pe_off)
            return fh.read(4) == b"PE\x00\x00"
    except OSError:
        return False


def _is_jar_archive(path: Path) -> bool:
    if path.suffix.lower() == ".jar":
        return zipfile.is_zipfile(path)
    try:
        with zipfile.ZipFile(path) as zf:
            return "META-INF/MANIFEST.MF" in zf.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def _detect_binary_kind(path: Path) -> tuple[str | None, bool, str | None]:
    """Return ``(kind, needs_wine, installer_kind)`` from file headers."""
    try:
        with path.open("rb") as fh:
            head = fh.read(512)
    except OSError:
        return None, False, None
    if not head:
        return None, False, None
    if head.startswith(b"\x7fELF"):
        return "elf", False, None
    if head.startswith(_CFBF_MAGIC):
        return None, False, "msi"
    if _is_valid_pe(path, head):
        installer = _scan_pe_installer(path)
        return (None, False, installer) if installer else ("pe32", True, None)
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")) and _is_jar_archive(path):
        return "jar", False, None
    if head.startswith(b"#!"):
        return "script", False, None
    return None, False, None


def _sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1048576)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _rel_display(path: Path, ws: Path) -> str:
    try:
        return str(path.resolve().relative_to(ws.resolve()))
    except ValueError:
        return str(path)


def _probe_base_cmd(program: Path, kind: str) -> list[str] | None:
    if kind in ("elf", "script"):
        return [str(program)] if os.access(program, os.X_OK) else None
    if kind == "jar":
        java = shutil.which("java")
        return [java, "-jar", str(program)] if java else None
    if kind == "pe32":
        wine = shutil.which("wine")
        return [wine, str(program)] if wine else None
    return None


def _decode_bytes(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return raw


def _run_bounded(argv: list[str], cwd: Path) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=INTROSPECTION_TIMEOUT_S,
        )
        return {
            "ran": True,
            "timed_out": False,
            "exit_code": proc.returncode,
            "output": (proc.stdout + proc.stderr),
        }
    except subprocess.TimeoutExpired as exc:
        partial = _decode_bytes(exc.stdout) + _decode_bytes(exc.stderr)
        return {"ran": True, "timed_out": True, "exit_code": None, "output": partial}
    except OSError as exc:
        return {"ran": False, "timed_out": False, "exit_code": None, "output": str(exc)}


def _is_openms_ini(path: Path) -> bool:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return False
    return root.tag == "PARAMETERS" and (root.find(".//ITEM") is not None or root.find(".//NODE") is not None)


def _try_write_ini(base_cmd: list[str] | None, out_dir: Path, ws: Path) -> tuple[dict[str, Any], bool]:
    if base_cmd is None:
        return {"ran": False, "timed_out": False, "exit_code": None, "path": None}, False
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp_ini = Path(tmp) / "probe.ini"
        res = _run_bounded([*base_cmd, "-write_ini", str(tmp_ini)], out_dir)
        if not res["timed_out"] and tmp_ini.is_file() and _is_openms_ini(tmp_ini):
            dest = out_dir / "tool.ini"
            shutil.copyfile(tmp_ini, dest)
            return {
                "ran": True,
                "timed_out": False,
                "exit_code": res["exit_code"],
                "path": _rel_display(dest, ws),
            }, True
    return {
        "ran": res["ran"],
        "timed_out": res["timed_out"],
        "exit_code": res["exit_code"],
        "path": None,
    }, False


def _extract_version(version_out: str, help_out: str) -> str:
    for text in (version_out, help_out):
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped[:200]
    return ""


def _collect_help_and_version(base_cmd: list[str] | None, out_dir: Path, ws: Path) -> tuple[dict[str, Any], str]:
    if base_cmd is None:
        return {"ran": False, "timed_out": False, "exit_code": None, "path": None}, ""
    sections: list[str] = []
    help_meta: dict[str, Any] = {"ran": False, "timed_out": False, "exit_code": None}
    help_text = ""
    for flag in ("--help", "-h"):
        res = _run_bounded([*base_cmd, flag], out_dir)
        help_meta = {"ran": res["ran"], "timed_out": res["timed_out"], "exit_code": res["exit_code"]}
        if res["output"].strip():
            help_text = res["output"]
            sections.append(f"=== {flag} (exit={res['exit_code']}) ===\n{help_text}")
            break
    ver_res = _run_bounded([*base_cmd, "--version"], out_dir)
    if ver_res["output"].strip():
        sections.append(f"=== --version (exit={ver_res['exit_code']}) ===\n{ver_res['output']}")
    help_file = out_dir / "help.txt"
    help_file.write_text("\n\n".join(sections) if sections else "", encoding="utf-8")
    return {**help_meta, "path": _rel_display(help_file, ws)}, _extract_version(ver_res["output"], help_text)


def _resolve_safe_out_dir(name: str, out_override: Path | None, ws: Path) -> Path:
    if any(sep in name for sep in ("/", "\\")) or ".." in name:
        raise OutPathError("name contains path traversal characters")
    raw_target = out_override if out_override is not None else (INTEGRATIONS_DIR / name)
    resolved = resolve_out_dir(raw_target, workspace=ws)
    if out_override is None and not resolved.is_relative_to(ws.resolve()):
        raise OutPathError("probe output must stay inside workspace")
    return resolved


def _script_path(name: str) -> str:
    return str((Path(__file__).resolve().parent / name).resolve())


def _next_step_for(kind: str, name: str, program: str, ini_rel: str | None) -> str:
    scaffold = _script_path("scaffold_manifest.py")
    lint = _script_path("lint_pack.py")
    if kind == "openms" and ini_rel:
        return (
            f"run python3 {scaffold} --openms-ini {ini_rel} --binary {program}, "
            f"then python3 {lint} .msryzen/toolpacks/{name}"
        )
    return (
        f"run python3 {scaffold} --schema to inspect suite.yml and meta.yml fields, "
        f"write .msryzen/toolpacks/{name}/<version>/{{suite.yml, tools/{name}/meta.yml}}, "
        f"then run python3 {lint} .msryzen/toolpacks/{name}"
    )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inspect a tool binary or script in the bash sandbox.")
    ap.add_argument("--program", required=True, help="Absolute/relative path or executable name on PATH")
    ap.add_argument("--name", required=True, help="Kebab-case tool name for integration records")
    ap.add_argument("--source-url", default=None, help="Optional official source URL for provenance")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional output directory (must stay in workspace)")
    return ap


def _probe_and_write(
    args: argparse.Namespace,
    resolved: Path,
    kind: str,
    needs_wine: bool,
    out_dir: Path,
    ws: Path,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    sha256, size_bytes = _sha256_and_size(resolved)
    base_cmd = _probe_base_cmd(resolved, kind)
    ini_info, is_openms = _try_write_ini(base_cmd, out_dir, ws)
    final_kind = "openms" if is_openms else kind
    help_info, version_text = _collect_help_and_version(base_cmd, out_dir, ws)
    payload: dict[str, Any] = {
        "program": str(resolved),
        "kind": final_kind,
        "needs_wine": needs_wine,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "version_text": version_text,
        "introspection": {"write_ini": ini_info, "help": help_info},
        "source_url": args.source_url,
        "scope": "bash_sandbox",
    }
    probe_file = out_dir / "probe.json"
    probe_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["probe_path"] = _rel_display(probe_file, ws)
    return emit_ok(payload, next=_next_step_for(final_kind, args.name, str(resolved), ini_info.get("path")))


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    ws = Path.cwd().resolve()
    try:
        out_dir = _resolve_safe_out_dir(args.name, args.out_dir, ws)
    except OutPathError as exc:
        return emit_error(
            "OUT_PATH_OUTSIDE_WORKSPACE",
            f"output directory is outside the allowed workspace: {exc}",
            "pass a valid kebab-case --name and keep --out-dir inside the workspace",
            field="out_dir",
        )
    if not _NAME_RE.match(args.name):
        return emit_error(
            "INVALID_NAME",
            f"tool name {args.name!r} must match {_NAME_RE.pattern}",
            "pass --name in lowercase kebab-case (e.g. decoy-demo)",
            field="name",
        )
    located = _resolve_program(args.program)
    if located is None:
        return emit_error(
            "PROGRAM_NOT_FOUND",
            f"program {args.program!r} was not found on disk or PATH",
            "obtain a Linux-native binary from the official release (download requires approval) "
            "or ask the user where to fetch the missing executable",
            field="program",
        )
    if not located.is_file():
        return emit_error(
            "NOT_A_PROGRAM",
            f"{located} is not a regular file",
            "pass the path to the executable binary, script, or .jar rather than a directory",
            field="program",
        )
    resolved = located.resolve()
    kind, needs_wine, installer = _detect_binary_kind(resolved)
    if installer is not None:
        return emit_error(
            "INSTALLER_NOT_SUPPORTED",
            f"{resolved.name} appears to be a {installer.upper()} installer, which cannot run on this platform",
            "stop and report to the user that only an installer was given and an unpacked binary is needed",
            field="program",
            needs_human=True,
            data={"installer_kind": installer, "program": str(resolved), "scope": "bash_sandbox"},
        )
    if kind is None:
        return emit_error(
            "NOT_A_PROGRAM",
            f"{resolved} does not have a recognized executable header (ELF, PE32, JAR, or #! script)",
            "pass the real tool executable or launcher script rather than a data or documentation file",
            field="program",
        )
    return _probe_and_write(args, resolved, kind, needs_wine, out_dir, ws)


if __name__ == "__main__":
    raise SystemExit(main())
