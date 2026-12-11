"""Sandboxed external-program probing and draft-pack linting for register_toolpack actions.

Replaces bash-invoked helper scripts inside ``integrate_tool``:
- ``probe_program_in_sandbox`` runs ``--help``/``-h``, ``--version``, and optional OpenMS
  ``-write_ini`` strictly inside ``toolsandbox`` (fail-closed when bwrap is unavailable).
- ``lint_draft_pack`` checks schema, ``TODO(subagent)`` placeholders, probe-text overlap,
  and advisory manifest warnings inside ``check``/``verify``.
- ``record_smoke_trial`` writes ``trial-<n>.json`` and ``integration_record.jsonl`` from
  a completed ``check-<n>/.run`` directory without invoking bash.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import yaml
from jsonschema import Draft202012Validator

from topdown_agent import path_bounds, platform_layer
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope, own_message
from topdown_agent.agent.tools.toolpack_link import LinkError, validate_program_file
from topdown_agent.common import timeutil
from topdown_agent.platform_layer import bwrap_probe
from topdown_agent.service import beneath_io, toolpacks, toolsandbox
from topdown_agent.workspace import layout

_PROBE_TIMEOUT_S = 20.0
_MAX_HELP_RETURN_CHARS = 12_000
_MAX_SMOKE_BYTES = 262_144
_SCAN_CHUNK = 65_536
_CFBF_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_INSTALLER_MARKERS: tuple[tuple[bytes, str], ...] = (
    (b"NullsoftInst", "nsis"),
    (b"Nullsoft.NSIS", "nsis"),
    (b"Inno Setup", "inno"),
    (b"InnoSetupLdrWindow", "inno"),
    (b"InstallShield", "installshield"),
)
_SAFE_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_CHECK_DIR_RE = re.compile(r"^check-(\d+)$")

_SCHEMA_FILE = Path(__file__).resolve().parents[2] / "skills" / "tool-integration" / "schema.json"
_PLACEHOLDER = "TODO(subagent)"
_TILE = 40
_MIN_ALNUM = 24
_PROBE_FILES = ("help.txt", "tool.ini")
_DEFAULT_MAX_BYTES = 200 * 1024 * 1024

_MODE_NAME_RE = re.compile(
    r"(?:^|_)(?:dry_run|check_only|validate_only|only_check|only_validate|"
    r"version|version_check|print_version|show_version|help|show_help|print_help|"
    r"write_ini|no_run|just_check)$",
    re.I,
)
_MODE_DESC_RE = re.compile(
    r"\b(?:dry[- ]?run|check[- ]?only|validate[- ]?only|only (?:validate|check)|"
    r"show version|print version|show help|print help|write[_ ]ini|exit after)\b"
    r"|仅校验|仅检查|只检查|试运行|显示版本|打印帮助",
    re.I,
)


@dataclass(frozen=True, slots=True)
class DraftLintResult:
    """Structured outcome of platform-side draft linting during check/verify."""

    errors: tuple[dict[str, str], ...]
    warnings: tuple[dict[str, str], ...]
    probe_text_check: str


# ── binary kind & installer detection (read-only) ────────────────────────


def _match_installer_marker(buf: bytes) -> str | None:
    return next((kind for marker, kind in _INSTALLER_MARKERS if marker in buf), None)


def _scan_pe_installer(path: Path) -> str | None:
    overlap = max(len(m) for m, _ in _INSTALLER_MARKERS)
    tail = b""
    try:
        fh = path.open("rb")
    except OSError:
        return None
    with fh:
        while chunk := fh.read(_SCAN_CHUNK):
            buf = tail + chunk
            if (found := _match_installer_marker(buf)) is not None:
                return found
            tail = buf[-overlap:]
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
        inst = _scan_pe_installer(path)
        return (None, False, inst) if inst else ("pe32", True, None)
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")) and _is_jar_archive(path):
        return "jar", False, None
    if head.startswith(b"#!"):
        return "script", False, None
    return None, False, None


# ── sandboxed program probing ────────────────────────────────────────────


def _sandbox_unavailable_envelope(reason: str = "") -> dict[str, Any]:
    if platform_layer.IS_WINDOWS:
        msg = "Tool sandbox is unavailable on Windows; refusing to probe untrusted program unsandboxed."
        nxt = "Inspect the program documentation manually or ask the user for CLI options and sample data."
        return error_envelope("SANDBOX_UNAVAILABLE", msg, nxt)
    hint = bwrap_probe.bwrap_remediation(reason)
    detail = f": {reason}" if reason else ""
    msg = f"Tool sandbox is unavailable{detail}; refusing to probe untrusted program unsandboxed."
    return error_envelope("SANDBOX_UNAVAILABLE", msg, hint)


def _check_toolsandbox_ready() -> dict[str, Any] | None:
    if platform_layer.IS_WINDOWS:
        return _sandbox_unavailable_envelope("Windows host has no bwrap tool sandbox")
    if toolsandbox.disabled():
        return _sandbox_unavailable_envelope(f"{toolsandbox.ENV_DISABLE} is set")
    if not toolsandbox.available():
        return _sandbox_unavailable_envelope("bubblewrap (bwrap) is not installed")
    ok, why = toolsandbox.bwrap_functional()
    return None if ok else _sandbox_unavailable_envelope(why)


def _base_command_for(program: Path, kind: str) -> tuple[list[str] | None, str | None, str | None]:
    """Return ``(argv, launcher, refusal_message)`` for probing *program*."""
    if kind in ("elf", "script"):
        if not os.access(program, os.X_OK):
            return None, None, f"{program} is not executable (missing +x permission)"
        return [str(program)], None, None
    if kind == "jar":
        java = toolpacks.resolve_bare_program("java")
        return ([java, "-jar", str(program)], java, None) if java else (None, None, "java is not installed on PATH")
    if kind == "pe32":
        if wine_err := toolsandbox.missing_wine_prefix_message():
            return None, None, wine_err
        wine = toolpacks.resolve_bare_program("wine")
        return ([wine, str(program)], wine, None) if wine else (None, None, "wine is not installed on PATH")
    return None, None, f"unsupported program kind {kind!r}"


def _run_in_toolsandbox(
    cmd: list[str],
    scratch: Path,
    *,
    binary: str,
    launcher: str | None,
    wine: bool,
) -> dict[str, Any]:
    argv = toolsandbox.build_argv(
        cmd, output_root=scratch, binary=binary, launcher=launcher, allow_network=False, wine=wine,
    )
    toolsandbox.verify_launch_mounts(argv, programs=(binary, launcher), wine=wine, mounts=((), (), None))
    try:
        proc = subprocess.run(
            argv, cwd=scratch, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=_PROBE_TIMEOUT_S,
        )
        return {"ran": True, "timed_out": False, "exit_code": proc.returncode, "output": proc.stdout + proc.stderr}
    except subprocess.TimeoutExpired as exc:
        out = "".join(b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")
                      for b in (exc.stdout, exc.stderr))
        return {"ran": True, "timed_out": True, "exit_code": None, "output": out}
    except OSError as exc:
        return {"ran": False, "timed_out": False, "exit_code": None, "output": str(exc)}


def _is_openms_ini(path: Path) -> bool:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return False
    return root.tag == "PARAMETERS" and (root.find(".//ITEM") is not None or root.find(".//NODE") is not None)


def _extract_version_line(version_out: str, help_out: str) -> str:
    for text in (version_out, help_out):
        for line in text.splitlines():
            if stripped := line.strip():
                return stripped[:200]
    return ""


def _write_probe_artifacts(
    ws_root: Path,
    record_name: str,
    payload: dict[str, Any],
    help_blob: str,
    ini_text: str | None,
) -> tuple[str | None, str | None, str | None]:
    if not _SAFE_ID_RE.match(record_name):
        return None, None, None
    ws_real = Path(os.path.realpath(ws_root))
    base_rel = f"{layout.INTEGRATIONS_DIR}/{record_name}"
    help_rel = f"{base_rel}/help.txt"
    probe_rel = f"{base_rel}/probe.json"
    ini_rel = f"{base_rel}/tool.ini" if ini_text is not None else None
    try:
        with beneath_io.anchor_scope(ws_real):
            beneath_io.write_text_atomic(ws_real, help_rel, help_blob, mode=0o644, mkdir_parents=True)
            if ini_rel is not None and ini_text is not None:
                beneath_io.write_text_atomic(ws_real, ini_rel, ini_text, mode=0o644, mkdir_parents=True)
            beneath_io.write_text_atomic(
                ws_real, probe_rel, json.dumps(payload, indent=2) + "\n", mode=0o644, mkdir_parents=True,
            )
    except (OSError, beneath_io.BeneathPathError):
        return None, None, None
    return probe_rel, help_rel, ini_rel


def _collect_sandbox_probe(
    base_cmd: list[str], scratch: Path, *, binary: str, launcher: str | None, wine: bool,
) -> tuple[str, str, str | None, dict[str, Any]]:
    sections: list[str] = []
    help_text = ""
    help_meta: dict[str, Any] = {"ran": False, "timed_out": False, "exit_code": None}
    for flag in ("--help", "-h"):
        res = _run_in_toolsandbox([*base_cmd, flag], scratch, binary=binary, launcher=launcher, wine=wine)
        help_meta = {"ran": res["ran"], "timed_out": res["timed_out"], "exit_code": res["exit_code"]}
        if res["output"].strip():
            help_text = res["output"]
            sections.append(f"=== {flag} (exit={res['exit_code']}) ===\n{help_text}")
            break
    ver = _run_in_toolsandbox([*base_cmd, "--version"], scratch, binary=binary, launcher=launcher, wine=wine)
    if ver["output"].strip():
        sections.append(f"=== --version (exit={ver['exit_code']}) ===\n{ver['output']}")
    ini_path = scratch / "probe.ini"
    ini_res = _run_in_toolsandbox(
        [*base_cmd, "-write_ini", str(ini_path)], scratch, binary=binary, launcher=launcher, wine=wine,
    )
    ini_text = None
    if not ini_res["timed_out"] and ini_path.is_file() and not ini_path.is_symlink() and _is_openms_ini(ini_path):
        ini_text = ini_path.read_text(encoding="utf-8", errors="replace")
    return "\n\n".join(sections), _extract_version_line(ver["output"], help_text), ini_text, help_meta


def _build_probe_envelope(
    ws_root: Path,
    prog_path: Path,
    prog_sha256: str,
    meta: tuple[str, bool, str | None],
    probe_out: tuple[str, str, str | None, dict[str, Any]],
) -> dict[str, Any]:
    kind, needs_wine, record_name = meta
    help_blob, version_text, ini_text, help_meta = probe_out
    final_kind = "openms" if ini_text is not None else kind
    payload = {
        "program": str(prog_path), "kind": final_kind, "needs_wine": needs_wine,
        "sha256": prog_sha256, "size_bytes": prog_path.stat().st_size,
        "version_text": version_text, "scope": "tool_sandbox",
        "introspection": {"help": help_meta, "has_openms_ini": ini_text is not None},
    }
    probe_rel, help_rel, ini_rel = (
        _write_probe_artifacts(ws_root, record_name, payload, help_blob, ini_text)
        if record_name else (None, None, None)
    )
    data = {
        **payload,
        "help_text": help_blob[:_MAX_HELP_RETURN_CHARS],
        "help_truncated": len(help_blob) > _MAX_HELP_RETURN_CHARS,
        "has_openms_ini": ini_text is not None,
        "probe_path": probe_rel,
        "help_path": help_rel,
        "ini_path": ini_rel,
    }
    return _make_envelope(
        ok=True, kind="toolpack_help_probed",
        message=f"Probed {prog_path.name} ({final_kind}) in tool sandbox.",
        data=data,
    )


def probe_program_in_sandbox(
    ws_root: Path,
    program_path: str,
    *,
    record_name: str | None = None,
) -> dict[str, Any]:
    """Validate and probe an external executable strictly inside ``toolsandbox``."""
    try:
        prog = validate_program_file(program_path)
    except LinkError as exc:
        return error_envelope(exc.code, own_message(exc),
                              "Pass the normalized absolute path of the executable file.", field="program_path")
    kind, needs_wine, installer = _detect_binary_kind(prog.path)
    if installer is not None:
        return error_envelope(
            "INSTALLER_NOT_SUPPORTED",
            f"{prog.path.name} appears to be a {installer.upper()} installer, which cannot run on this platform.",
            "Report via submit_result(status='needs_user') that an unpacked executable is needed.",
            field="program_path", needs_human=True,
            data={"installer_kind": installer, "program": str(prog.path), "scope": "tool_sandbox"},
        )
    if kind is None:
        return error_envelope(
            "NOT_A_PROGRAM",
            f"{prog.path} does not have a recognized executable header (ELF, PE32, JAR, or #! script).",
            "Pass the real executable or launcher script rather than a data or text file.", field="program_path",
        )
    if (sbx_err := _check_toolsandbox_ready()) is not None:
        return sbx_err
    base_cmd, launcher, cmd_err = _base_command_for(prog.path, kind)
    if base_cmd is None:
        return error_envelope("NOT_A_PROGRAM", cmd_err or "program cannot be started",
                              "Ensure the executable and required runtime are present.", field="program_path")
    scratch = Path(tempfile.mkdtemp(prefix="msryzen-help-probe-"))
    try:
        probe_out = _collect_sandbox_probe(
            base_cmd, scratch, binary=str(prog.path), launcher=launcher, wine=needs_wine,
        )
    except toolsandbox.ProgramLocationRefused as exc:
        return error_envelope("TOOL_LOCATION_REFUSED", str(exc),
                              "Place the program under an allowed installation directory.", field="program_path")
    except toolsandbox.SandboxUnavailable as exc:
        return _sandbox_unavailable_envelope(str(exc))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return _build_probe_envelope(ws_root, prog.path, prog.sha256, (kind, needs_wine, record_name), probe_out)


# ── draft pack linting (inside check/verify) ─────────────────────────────


def _iter_strings(node: Any, path: str):
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for key, val in node.items():
            yield from _iter_strings(val, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for idx, val in enumerate(node):
            label = str(val.get("name") or val.get("role") or idx) if isinstance(val, dict) else str(idx)
            yield from _iter_strings(val, f"{path}.{label}" if path else label)


def _fold_text(text: str, drop: set[str]) -> str:
    norm = re.sub(r"\s+", " ", re.sub(r"\\[nrt]", " ", text or "").replace('\\"', '"')).strip()
    for token in sorted({x for x in drop if x}, key=len, reverse=True):
        norm = re.sub(re.escape(token), " ", norm, flags=re.I)
    norm = re.sub(r"(?<![\w.])--?[A-Za-z][A-Za-z0-9_:.-]*", " ", norm)
    norm = re.sub(r'\bname="[^"]*"', " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _text_windows(text: str) -> set[str]:
    return {
        text[i : i + _TILE]
        for i in range(max(0, len(text) - _TILE + 1))
        if sum(ch.isalnum() for ch in text[i : i + _TILE]) >= _MIN_ALNUM
    }


def _plain_file(path: Path) -> bool:
    return path.is_file() and os.path.realpath(path) == os.path.abspath(path)


def _plain_dir(path: Path) -> bool:
    return path.is_dir() and os.path.realpath(path) == os.path.abspath(path)


def _find_probe_dir(ws_root: Path, suite_dir: Path, doc: dict[str, Any]) -> Path:
    integ_root = Path(os.path.realpath(ws_root)) / layout.INTEGRATIONS_DIR
    suite_name = suite_dir.resolve().parent.name
    tool_id = str(doc.get("id") or "")
    binary = doc.get("binary") if isinstance(doc.get("binary"), dict) else {}
    prog = Path(str(binary.get("program") or "")).name
    for cand in (tool_id, suite_name, prog):
        if cand and cand == Path(cand).name:
            d = integ_root / cand
            if _plain_dir(d) and any(_plain_file(d / f) for f in _PROBE_FILES):
                return d
    return integ_root / (tool_id or suite_name)


def _check_probe_overlap(
    suite_dir: Path, doc: dict[str, Any], probe_dir: Path, prefix: str,
) -> tuple[list[dict[str, str]], str]:
    found = [probe_dir / n for n in _PROBE_FILES if _plain_dir(probe_dir) and _plain_file(probe_dir / n)]
    if not found:
        return [], f"skipped: no {' or '.join(_PROBE_FILES)} under {probe_dir.name}"
    binary = doc.get("binary") if isinstance(doc.get("binary"), dict) else {}
    prog = str(binary.get("program") or "")
    drop = {suite_dir.resolve().parent.name, str(doc.get("id") or ""), prog, Path(prog).name}
    tiles: dict[str, str] = {}
    for fp in found:
        for tile in _text_windows(_fold_text(fp.read_text(encoding="utf-8", errors="replace"), drop)):
            tiles.setdefault(tile, fp.name)
    errors: list[dict[str, str]] = []
    for field, text in _iter_strings(doc, prefix):
        hit = _text_windows(_fold_text(text, drop)) & tiles.keys()
        if hit:
            sample = sorted(hit)[0]
            errors.append({
                "code": "PROBE_TEXT_COPIED",
                "field": field,
                "message": (
                    f"{field} repeats {tiles[sample]} wording "
                    f"({len(hit)} overlapping {_TILE}-char windows, e.g. {sample!r})"
                ),
                "next_step": f"Rewrite {field} in your own words, then retry register_toolpack(action='check', ...).",
            })
    return errors, f"checked against {', '.join(f.name for f in found)}: {len(errors)} field(s) overlap"


def _check_placeholders(doc: dict[str, Any], prefix: str = "") -> list[dict[str, str]]:
    return [
        {
            "code": "DRAFT_PLACEHOLDER_LEFT",
            "field": field,
            "message": f"{field} still holds the {_PLACEHOLDER} placeholder.",
            "next_step": (
                f"Replace {field} with your own description, "
                "then retry register_toolpack(action='check', ...)."
            ),
        }
        for field, text in _iter_strings(doc, prefix)
        if _PLACEHOLDER in text
    ]


def _check_advisory_warnings(suite_dir: Path, doc: dict[str, Any]) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    for item in doc.get("params") or ():
        if not isinstance(item, dict):
            continue
        name, ptype, desc = str(item.get("name") or ""), str(item.get("type") or ""), str(item.get("description") or "")
        if _MODE_NAME_RE.search(name) or (ptype == "bool" and _MODE_DESC_RE.search(desc)):
            warnings.append({
                "code": "MODE_SWITCH_EXPOSED",
                "field": f"params.{name}",
                "message": f"parameter {name!r} looks like a help/version/dry-run mode switch",
                "next_step": f"Remove {name!r} from params so callers cannot toggle off real execution.",
            })
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    tokens: list[str] = []
    if isinstance(run.get("argv"), dict):
        tokens.extend(str(t) for t in (run["argv"].get("args") or ()))
    steps_blk = run.get("steps")
    step_list = steps_blk.get("steps") if isinstance(steps_blk, dict) else steps_blk
    if isinstance(step_list, list):
        for step in step_list:
            if isinstance(step, dict):
                tokens.extend(str(t) for t in (step.get("args") or ()))
    seen: set[str] = set()
    for tok in tokens:
        if tok.startswith("const:-") and tok not in seen:
            seen.add(tok)
            warnings.append({
                "code": "RESULT_SETTING_HARDCODED",
                "field": "run",
                "message": f"hardcoded option {tok[len('const:'):]!r} cannot be changed by any tool parameter",
                "next_step": f"Expose a parameter in params and replace {tok!r} with opt:/flag:/switch:.",
            })
    return warnings


def _schema_errors(suite_doc: dict[str, Any], metas: list[tuple[Path, dict[str, Any]]]) -> list[dict[str, str]]:
    if not _SCHEMA_FILE.is_file():
        return []
    raw = json.loads(_SCHEMA_FILE.read_text(encoding="utf-8"))
    out: list[dict[str, str]] = []
    for label, validator, doc in [
        ("suite.yml", Draft202012Validator(raw["suite"]), suite_doc),
        *((f"tools/{d.name}/meta.yml", Draft202012Validator(raw["meta"]), m) for d, m in metas),
    ]:
        for err in sorted(validator.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path))):
            where = ".".join(str(p) for p in err.absolute_path) or "<top level>"
            out.append({
                "code": "SCHEMA_INVALID",
                "field": f"{label}:{where}",
                "message": f"{label}: {where}: {err.message}",
                "next_step": f"Fix {where} in {label} and retry register_toolpack(action='check', ...).",
            })
    return out


def _safe_file_size(fp: Path) -> int:
    if fp.is_symlink():
        return 0
    try:
        return fp.stat().st_size
    except OSError:
        return 0


def _pack_size_warnings(suite_dir: Path, max_bytes: int) -> list[dict[str, str]]:
    total = sum(
        _safe_file_size(Path(root) / fname)
        for root, _, files in os.walk(suite_dir, followlinks=False)
        for fname in files
    )
    if total <= max_bytes:
        return []
    return [{
        "code": "PACK_TOO_LARGE",
        "field": "pack_dir",
        "message": f"tool pack size is {total / (1024 * 1024):.2f} MB (limit {max_bytes / (1024 * 1024):.1f} MB)",
        "next_step": "Keep only the finished executable and minimal example inside the pack.",
    }]


def lint_draft_pack(ws_root: Path, suite_dir: Path, *, max_bytes: int = _DEFAULT_MAX_BYTES) -> DraftLintResult:
    """Run deterministic draft lint checks (schema, placeholders, probe-text overlap, warnings)."""
    suite_doc = yaml.safe_load((suite_dir / "suite.yml").read_text(encoding="utf-8"))
    if not isinstance(suite_doc, dict):
        return DraftLintResult(
            errors=({"code": "SCHEMA_INVALID", "field": "suite.yml",
                     "message": "suite.yml must be a YAML mapping", "next_step": "Fix suite.yml syntax."},),
            warnings=(), probe_text_check="skipped",
        )
    tools_dir = suite_dir / "tools"
    metas: list[tuple[Path, dict[str, Any]]] = []
    if tools_dir.is_dir():
        for tdir in sorted(p for p in tools_dir.iterdir() if p.is_dir() and (p / "meta.yml").is_file()):
            doc = yaml.safe_load((tdir / "meta.yml").read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                metas.append((tdir, doc))
    errors = _schema_errors(suite_doc, metas)
    errors.extend(_check_placeholders(suite_doc, "suite"))
    warnings: list[dict[str, str]] = []
    statuses: list[str] = []
    multi = len(metas) > 1
    for tdir, mdoc in metas:
        prefix = f"tools.{tdir.name}" if multi else ""
        errors.extend(_check_placeholders(mdoc, prefix))
        p_errs, p_status = _check_probe_overlap(suite_dir, mdoc, _find_probe_dir(ws_root, suite_dir, mdoc), prefix)
        errors.extend(p_errs)
        statuses.append(p_status)
        warnings.extend(_check_advisory_warnings(suite_dir, mdoc))
    warnings.extend(_pack_size_warnings(suite_dir, max_bytes))
    return DraftLintResult(tuple(errors), tuple(warnings), "; ".join(statuses) or "skipped")


# ── platform smoke trial record persistence ──────────────────────────────


def _read_json_nofollow(path: Path) -> dict[str, Any]:
    if os.path.islink(path):
        return {}
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return {}
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_SMOKE_BYTES:
            return {}
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
            fd = -1
            data = json.loads(fh.read(_MAX_SMOKE_BYTES + 1))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}
    finally:
        if fd >= 0:
            os.close(fd)


def record_smoke_trial(ws_root: Path, check_dir: Path, *, smoke_ok: bool) -> None:
    """Persist ``trial-<n>.json`` and append ``integration_record.jsonl`` from a smoke check run."""
    ws_real = Path(os.path.realpath(ws_root))
    dot_run = check_dir / ".run"
    if not dot_run.is_dir() or path_bounds.is_link_or_junction(dot_run):
        return
    status_doc = _read_json_nofollow(dot_run / "status.json")
    exec_doc = _read_json_nofollow(dot_run / "execution.json")
    facts_doc = _read_json_nofollow(dot_run / "facts.json")
    obs = exec_doc.get("observation") if isinstance(exec_doc.get("observation"), dict) else {}
    facts = facts_doc or (exec_doc.get("facts") if isinstance(exec_doc.get("facts"), dict) else {})
    exit_code = obs.get("exit_code")
    if exit_code is None:
        exit_code = status_doc.get("exit_code")
    products = facts.get("products") if isinstance(facts.get("products"), list) else []
    processed = facts.get("processed") if isinstance(facts.get("processed"), list) else []
    m = _CHECK_DIR_RE.match(check_dir.name)
    idx = int(m.group(1)) if m else 1
    integ_rel = check_dir.parent.resolve().relative_to(ws_real).as_posix()
    trial_payload = {
        "job_id": exec_doc.get("job_id") or status_doc.get("job_id"),
        "argv": list(exec_doc.get("argv") or ()),
        "exit_code": exit_code if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None,
        "products": products,
        "processed": processed,
        "verdict": "passed" if smoke_ok else "failed",
        "recorded_at": timeutil.utcnow(),
    }
    try:
        with beneath_io.anchor_scope(ws_real):
            beneath_io.write_text_atomic(
                ws_real, f"{integ_rel}/trial-{idx}.json",
                json.dumps(trial_payload, indent=2, ensure_ascii=False) + "\n",
                mode=0o644, mkdir_parents=True,
            )
            rec_path = check_dir.parent / "integration_record.jsonl"
            existing = ""
            if rec_path.is_file() and not path_bounds.is_link_or_junction(rec_path):
                existing = rec_path.read_text(encoding="utf-8", errors="replace")
            line = json.dumps(trial_payload, ensure_ascii=False) + "\n"
            beneath_io.write_text_atomic(
                ws_real, f"{integ_rel}/integration_record.jsonl",
                existing + line, mode=0o644, mkdir_parents=True,
            )
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return
