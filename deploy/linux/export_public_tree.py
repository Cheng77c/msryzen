#!/usr/bin/env python3
"""Export a reproducible public source snapshot from a git commit with leak scanning."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024

_GENERIC_AUTHOR_TOKENS = frozenset(
    {
        "admin",
        "agent",
        "agy",
        "bot",
        "builder",
        "claude",
        "codex",
        "cx-implementer",
        "dependabot",
        "dev",
        "developer",
        "github",
        "gpt-6",
        "implementer",
        "local",
        "msryzen",
        "msryzen-agent",
        "msryzen-dev",
        "noreply",
        "refactor",
        "renovate",
        "root",
        "runner",
        "test",
        "topdown",
        "ubuntu",
        "user",
    }
)
_BUILTIN_PERSONAL_NAMES = ("Cheng77c", "ffclmandi")

_GENERIC_EMAIL_DOMAINS = frozenset(
    {
        "example.com",
        "example.invalid",
        "example.net",
        "example.org",
        "example.test",
        "evil.invalid",
        "localhost",
        "msryzen.local",
        "test.local",
        "topdown.local",
        "users.noreply.github.com",
    }
)
_NON_EMAIL_TLDS = frozenset(
    {
        "fixture",
        "integration",
        "js",
        "json",
        "lock",
        "mark",
        "md",
        "parametrize",
        "patch",
        "py",
        "sh",
        "ts",
        "txt",
        "yaml",
        "yml",
    }
)

_SECRET_LINE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("secret_api_key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b")),
    ("secret_aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "secret_github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    ),
    ("secret_bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b")),
)

_INTERNAL_LINE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal_bohrium", re.compile(r"bohrium\.tech", re.IGNORECASE)),
    ("internal_share_jubao", re.compile(r"/share/jubao")),
    ("internal_data_topdown", re.compile(r"/data/topdown-agent")),
    ("internal_root_path", re.compile(r"(?<![A-Za-z0-9_])/root/")),
    ("internal_td_dev", re.compile(r"\btd-dev\d*\b", re.IGNORECASE)),
    ("internal_cai2019", re.compile(r"\bcai2019\b", re.IGNORECASE)),
    ("internal_stkx", re.compile(r"\bstkx\b", re.IGNORECASE)),
    ("internal_khala", re.compile(r"\bkhala\b", re.IGNORECASE)),
    ("internal_proxy_port", re.compile(r":(?:10838|10808|10809|7890|7897)\b")),
)

_PRIVATE_IP_RE = re.compile(
    r"(?<![0-9.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3})(?![0-9.])"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PACKAGE_ARCHIVE_DOMAIN_RE = re.compile(
    r"^v?\d+\.\d+(?:\.\d+)?(?:\.\d+)?"
    r"(?:-[a-z0-9]+){0,4}"
    r"\.(?:tar(?:\.(?:zst|gz|xz))?|tgz|txz|zip|whl)$"
)
_PROVIDERS_FILE_RE = re.compile(r"^providers.*\.ya?ml$", re.IGNORECASE)


class ExportError(RuntimeError):
    """Raised when export configuration, git input, or target directory is invalid."""


@dataclass(frozen=True)
class ExcludeRule:
    """Single exclude glob paired with its one-line justification."""

    pattern: str
    reason: str


@dataclass(frozen=True)
class ExportConfig:
    """Parsed include/exclude selection rules from public-tree.toml."""

    include: tuple[str, ...]
    exclude: tuple[ExcludeRule, ...]


@dataclass(frozen=True)
class AllowEntry:
    """Explicitly approved scanner hit for a specific path and rule."""

    path: str
    rule: str
    reason: str


@dataclass(frozen=True)
class ScanHit:
    """Single deterministic scan finding (never stores secret values)."""

    path: str
    line: int
    rule: str


@dataclass(frozen=True)
class ManifestFile:
    """Exported file record stored in the manifest."""

    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class ExportOptions:
    """Parameters controlling a single public-tree export run."""

    repo: Path
    commit: str
    out_dir: Path
    config_path: Path
    allowlist_path: Path
    manifest_path: Path | None = None
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES


@dataclass(frozen=True)
class ExportResult:
    """Outcome summary returned by export_public_tree."""

    commit: str
    file_count: int
    total_bytes: int
    excluded_count: int
    allowed_hits: tuple[ScanHit, ...]
    unallowed_hits: tuple[ScanHit, ...]
    manifest_path: Path | None


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob pattern supporting ``**``, ``*``, and ``?``."""
    parts: list[str] = ["^"]
    idx = 0
    length = len(pattern)
    while idx < length:
        if pattern.startswith("**/", idx):
            parts.append("(?:.*/)?")
            idx += 3
        elif pattern.startswith("**", idx):
            parts.append(".*")
            idx += 2
        elif pattern[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif pattern[idx] == "?":
            parts.append("[^/]")
            idx += 1
        else:
            parts.append(re.escape(pattern[idx]))
            idx += 1
    parts.append("$")
    return re.compile("".join(parts))


def _require_nonempty_line(value: Any, field: str, source: Path) -> str:
    if not isinstance(value, str) or not value.strip() or "\n" in value:
        raise ExportError(f"{source}: {field} must be a non-empty single-line string")
    return value.strip()


def load_export_config(path: Path) -> ExportConfig:
    """Load and validate ``public-tree.toml`` include and exclude rules."""
    if not path.is_file():
        raise ExportError(f"config file not found: {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw_include = data.get("include")
    if not isinstance(raw_include, list) or not raw_include:
        raise ExportError(f"{path}: 'include' must be a non-empty list of globs")
    include = tuple(_require_nonempty_line(item, "include[]", path) for item in raw_include)

    raw_exclude = data.get("exclude", [])
    if not isinstance(raw_exclude, list):
        raise ExportError(f"{path}: 'exclude' must be a list of tables")
    excludes: list[ExcludeRule] = []
    for item in raw_exclude:
        if not isinstance(item, dict):
            raise ExportError(f"{path}: each exclude entry must be a table with pattern and reason")
        excludes.append(
            ExcludeRule(
                pattern=_require_nonempty_line(item.get("pattern"), "exclude.pattern", path),
                reason=_require_nonempty_line(item.get("reason"), "exclude.reason", path),
            )
        )
    return ExportConfig(include=include, exclude=tuple(excludes))


def load_allowlist(path: Path) -> tuple[AllowEntry, ...]:
    """Load and validate accepted scanner hit entries from TOML."""
    if not path.is_file():
        raise ExportError(f"allowlist file not found: {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw_allow = data.get("allow", [])
    if not isinstance(raw_allow, list):
        raise ExportError(f"{path}: 'allow' must be a list of tables")
    entries: list[AllowEntry] = []
    for item in raw_allow:
        if not isinstance(item, dict):
            raise ExportError(f"{path}: each allow entry must be a table with path, rule, reason")
        entries.append(
            AllowEntry(
                path=_require_nonempty_line(item.get("path"), "allow.path", path),
                rule=_require_nonempty_line(item.get("rule"), "allow.rule", path),
                reason=_require_nonempty_line(item.get("reason"), "allow.reason", path),
            )
        )
    return tuple(entries)


def select_paths(all_paths: Sequence[str], config: ExportConfig) -> tuple[list[str], int]:
    """Filter repository paths by include globs minus exclude globs."""
    inc_res = tuple(glob_to_regex(pat) for pat in config.include)
    exc_res = tuple(glob_to_regex(rule.pattern) for rule in config.exclude)
    selected: list[str] = []
    for path in all_paths:
        if any(rx.match(path) for rx in inc_res) and not any(rx.match(path) for rx in exc_res):
            selected.append(path)
    return selected, len(all_paths) - len(selected)


def _run_git(repo: Path, args: Sequence[str]) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ExportError(f"git {' '.join(args)} failed: {err}")
    return proc.stdout


def resolve_commit(repo: Path, commit: str) -> str:
    """Resolve a git ref or SHA to its canonical 40-character commit hash."""
    out = _run_git(repo, ["rev-parse", "--verify", f"{commit}^{{commit}}"])
    return out.decode("ascii").strip()


def list_commit_files(repo: Path, commit: str) -> list[str]:
    """List regular file paths committed in ``commit`` using ``git ls-tree``."""
    raw = _run_git(repo, ["ls-tree", "-r", "-z", commit])
    paths: list[str] = []
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, path_bytes = entry.split(b"\t", 1)
        mode = meta.split()[0]
        if mode in (b"100644", b"100755"):
            paths.append(path_bytes.decode("utf-8", errors="surrogateescape"))
    return sorted(paths)


def extract_personal_author_names(repo: Path, commit: str) -> tuple[str, ...]:
    """Collect non-generic git author names from commit history for leak scanning."""
    raw = _run_git(repo, ["shortlog", "-sn", commit]).decode("utf-8", errors="ignore")
    names: set[str] = set(_BUILTIN_PERSONAL_NAMES)
    for line in raw.splitlines():
        parts = line.strip().split("\t", 1)
        if len(parts) != 2:
            continue
        author = parts[1].strip()
        if not author:
            continue
        tokens = [tok for tok in re.split(r"[^A-Za-z0-9_-]+", author) if tok]
        if all(tok.lower() in _GENERIC_AUTHOR_TOKENS for tok in tokens):
            continue
        if len(author) >= 4 and author.lower() not in _GENERIC_AUTHOR_TOKENS:
            names.add(author)
    return tuple(sorted(names))


def compile_author_pattern(names: Sequence[str]) -> re.Pattern[str] | None:
    """Build a word-boundary regex matching any personal author name."""
    cleaned = [name for name in names if len(name) >= 4]
    if not cleaned:
        return None
    joined = "|".join(re.escape(name) for name in sorted(cleaned, key=len, reverse=True))
    return re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)


def _is_valid_private_ip(candidate: str) -> bool:
    octets = candidate.split(".")
    return len(octets) == 4 and all(part.isdigit() and 0 <= int(part) <= 255 for part in octets)


def _is_personal_email(address: str) -> bool:
    local, _, domain = address.lower().partition("@")
    if not local or not domain:
        return False
    if _PACKAGE_ARCHIVE_DOMAIN_RE.match(domain):
        return False
    tld = domain.rsplit(".", 1)[-1]
    if tld in _NON_EMAIL_TLDS:
        return False
    if local in {"noreply", "no-reply"} or local.endswith("+noreply"):
        return False
    if domain in _GENERIC_EMAIL_DOMAINS:
        return False
    return not domain.endswith((".local", ".invalid", ".test"))


def scan_filename(path: str) -> list[ScanHit]:
    """Check a repository path against forbidden secret-bearing filename rules."""
    name = PurePosixPath(path).name
    hits: list[ScanHit] = []
    if name == ".env" or name.startswith(".env."):
        hits.append(ScanHit(path=path, line=0, rule="secret_env_file"))
    if name.endswith(".auth.header"):
        hits.append(ScanHit(path=path, line=0, rule="secret_auth_header_file"))
    if _PROVIDERS_FILE_RE.match(name):
        hits.append(ScanHit(path=path, line=0, rule="secret_providers_file"))
    return hits


def _scan_line(
    path: str,
    lineno: int,
    line: str,
    author_pattern: re.Pattern[str] | None,
) -> list[ScanHit]:
    hits: list[ScanHit] = []
    for rule, pattern in _SECRET_LINE_RULES:
        if pattern.search(line):
            hits.append(ScanHit(path=path, line=lineno, rule=rule))
    for rule, pattern in _INTERNAL_LINE_RULES:
        if pattern.search(line):
            hits.append(ScanHit(path=path, line=lineno, rule=rule))
    if any(_is_valid_private_ip(m.group(0)) for m in _PRIVATE_IP_RE.finditer(line)):
        hits.append(ScanHit(path=path, line=lineno, rule="internal_private_ip"))
    if any(_is_personal_email(m.group(0)) for m in _EMAIL_RE.finditer(line)):
        hits.append(ScanHit(path=path, line=lineno, rule="personal_email"))
    if author_pattern is not None and author_pattern.search(line):
        hits.append(ScanHit(path=path, line=lineno, rule="personal_name"))
    return hits


def scan_blob(
    path: str,
    data: bytes,
    *,
    max_file_bytes: int,
    author_pattern: re.Pattern[str] | None,
) -> list[ScanHit]:
    """Run all deterministic leak and size rules against one committed blob."""
    hits = scan_filename(path)
    if len(data) > max_file_bytes:
        hits.append(ScanHit(path=path, line=0, rule="file_too_large"))
    if b"\x00" in data[:8192]:
        return hits
    text = data.decode("utf-8", errors="ignore")
    for lineno, line in enumerate(text.splitlines(), 1):
        hits.extend(_scan_line(path, lineno, line, author_pattern))
    return hits


def _validate_out_dir(out_dir: Path) -> bool:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ExportError(f"output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise ExportError(f"output directory must be empty: {out_dir}")
        return True
    return False


def _write_staged_file(stage_dir: Path, rel_path: str, data: bytes, mode: int) -> None:
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or ".." in posix.parts:
        raise ExportError(f"unsafe archive path: {rel_path}")
    dest = stage_dir.joinpath(*posix.parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    os.chmod(dest, 0o755 if (mode & 0o111) else 0o644)


def _stream_stage_and_scan(
    options: ExportOptions,
    commit_sha: str,
    selected_set: set[str],
    stage_dir: Path,
    author_pattern: re.Pattern[str] | None,
) -> tuple[list[ManifestFile], list[ScanHit]]:
    manifest_files: list[ManifestFile] = []
    all_hits: list[ScanHit] = []
    proc = subprocess.Popen(
        ["git", "-C", str(options.repo), "archive", "--format=tar", commit_sha],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
        for member in archive:
            if not member.isfile() or member.name not in selected_set:
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            all_hits.extend(
                scan_blob(
                    member.name,
                    data,
                    max_file_bytes=options.max_file_bytes,
                    author_pattern=author_pattern,
                )
            )
            _write_staged_file(stage_dir, member.name, data, member.mode)
            manifest_files.append(
                ManifestFile(
                    path=member.name,
                    sha256=hashlib.sha256(data).hexdigest(),
                    bytes=len(data),
                )
            )
    stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
    if proc.wait() != 0:
        raise ExportError(f"git archive failed: {stderr_text}")
    manifest_files.sort(key=lambda item: item.path)
    return manifest_files, all_hits


def _partition_hits(
    hits: Sequence[ScanHit],
    allowlist: Sequence[AllowEntry],
) -> tuple[tuple[ScanHit, ...], tuple[ScanHit, ...]]:
    allowed_keys = {(entry.path, entry.rule) for entry in allowlist}
    allowed: list[ScanHit] = []
    unallowed: list[ScanHit] = []
    for hit in hits:
        if (hit.path, hit.rule) in allowed_keys:
            allowed.append(hit)
        else:
            unallowed.append(hit)
    return tuple(allowed), tuple(unallowed)


def _publish_stage(stage_dir: Path, out_dir: Path, out_existed: bool) -> None:
    if out_existed:
        for child in stage_dir.iterdir():
            shutil.move(str(child), str(out_dir / child.name))
        stage_dir.rmdir()
    else:
        stage_dir.rename(out_dir)


def _write_manifest(
    manifest_path: Path,
    commit_sha: str,
    manifest_files: Sequence[ManifestFile],
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "commit": commit_sha,
        "file_count": len(manifest_files),
        "total_bytes": sum(item.bytes for item in manifest_files),
        "files": [
            {"path": item.path, "sha256": item.sha256, "bytes": item.bytes}
            for item in manifest_files
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def export_public_tree(options: ExportOptions) -> ExportResult:
    """Export selected files of ``options.commit`` into ``options.out_dir`` if scan passes."""
    out_dir = options.out_dir.resolve()
    out_existed = _validate_out_dir(out_dir)
    config = load_export_config(options.config_path)
    allowlist = load_allowlist(options.allowlist_path)
    commit_sha = resolve_commit(options.repo, options.commit)
    all_paths = list_commit_files(options.repo, commit_sha)
    selected_paths, excluded_count = select_paths(all_paths, config)
    author_pattern = compile_author_pattern(extract_personal_author_names(options.repo, commit_sha))

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".public-export-stage-", dir=out_dir.parent))
    try:
        manifest_files, all_hits = _stream_stage_and_scan(
            options,
            commit_sha,
            set(selected_paths),
            stage_dir,
            author_pattern,
        )
        allowed_hits, unallowed_hits = _partition_hits(all_hits, allowlist)
        if unallowed_hits:
            return ExportResult(
                commit=commit_sha,
                file_count=0,
                total_bytes=0,
                excluded_count=excluded_count,
                allowed_hits=allowed_hits,
                unallowed_hits=unallowed_hits,
                manifest_path=None,
            )
        manifest_path = (
            options.manifest_path.resolve()
            if options.manifest_path is not None
            else out_dir.parent / f"{out_dir.name}.manifest.json"
        )
        _publish_stage(stage_dir, out_dir, out_existed)
        _write_manifest(manifest_path, commit_sha, manifest_files)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)

    return ExportResult(
        commit=commit_sha,
        file_count=len(manifest_files),
        total_bytes=sum(item.bytes for item in manifest_files),
        excluded_count=excluded_count,
        allowed_hits=allowed_hits,
        unallowed_hits=(),
        manifest_path=manifest_path,
    )


def _format_summary(result: ExportResult) -> dict[str, Any]:
    return {
        "commit": result.commit,
        "status": "FAIL" if result.unallowed_hits else "PASS",
        "file_count": result.file_count,
        "total_bytes": result.total_bytes,
        "excluded_count": result.excluded_count,
        "allowed_hit_count": len(result.allowed_hits),
        "unallowed_hit_count": len(result.unallowed_hits),
        "manifest_path": str(result.manifest_path) if result.manifest_path else None,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Export a scanned public source tree from a git commit.")
    parser.add_argument("--commit", required=True, help="Git commit SHA or ref to export")
    parser.add_argument("--out", type=Path, required=True, help="Destination directory (must not exist or be empty)")
    parser.add_argument("--repo", type=Path, default=here.parents[1], help="Git repository root")
    parser.add_argument("--config", type=Path, default=here / "public-tree.toml", help="Include/exclude TOML")
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=here / "public-tree-allowlist.toml",
        help="Accepted scan-hit allowlist TOML",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Output manifest JSON path")
    parser.add_argument("--summary", type=Path, default=None, help="Optional summary JSON output path")
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help="Maximum allowed single-file size in bytes (default: 5 MiB)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for reproducible public-tree export."""
    args = _parse_args(argv)
    try:
        result = export_public_tree(
            ExportOptions(
                repo=args.repo,
                commit=args.commit,
                out_dir=args.out,
                config_path=args.config,
                allowlist_path=args.allowlist,
                manifest_path=args.manifest,
                max_file_bytes=args.max_file_bytes,
            )
        )
    except ExportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = _format_summary(result)
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if result.unallowed_hits:
        print(
            f"REFUSED export of {result.commit}: {len(result.unallowed_hits)} unallowed scan hit(s) "
            f"(nothing written to {args.out})",
            file=sys.stderr,
        )
        for hit in result.unallowed_hits:
            loc = f"{hit.path}:{hit.line}" if hit.line > 0 else hit.path
            print(f"  {loc} [{hit.rule}]", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
