"""Suite discovery, validation, platform filtering, and plan construction."""
from __future__ import annotations

import re
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.service.packs import (
    PACKS_DIR,
    SUITE_FILENAME,
    iter_suite_dirs,
    suite_problems,
)
from topdown_agent.service.packs.loader import _read_yaml_mapping
from topdown_agent.service.toolpacks import ToolpackError

from .archive import sha256_file
from .models import (
    BACKENDS,
    TARGET_PLATFORMS,
    BuildSource,
    BuildSpec,
    FetchSpec,
    LinkSpec,
    ManualSpec,
    PackerError,
    PackPlan,
    PackPlanItem,
    PixiSpec,
    SkippedSuite,
    archive_filename,
)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_SAFE_FILENAME_RE = re.compile(r"^[^\x00-\x1f/\\]+$")
_PINNED_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}$")
PREINSTALL_REL_PATH = Path("_release") / "preinstall.yml"
PREINSTALL_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class _LoadedSuite:
    suite_id: str
    version: str
    pack_rev: int
    suite_dir: Path
    data: Mapping[str, Any]

    @property
    def selector(self) -> str:
        return f"{self.suite_id}@{self.version}"

    @property
    def pack_key(self) -> str:
        return f"{self.suite_id}@{self.version}+r{self.pack_rev}"


def validate_platform(platform: str) -> str:
    """Validate that ``platform`` is a supported packaging target."""
    if platform not in TARGET_PLATFORMS:
        raise PackerError(f"unsupported target platform {platform!r}; expected one of {TARGET_PLATFORMS}")
    return platform


def _validate_pack_token(value: str, field: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not value:
        raise PackerError(f"invalid {field}: must be a non-empty string")
    if "/" in value or "\\" in value or ".." in value or value == "." or "\x00" in value:
        raise PackerError(f"unsafe {field} {value!r}: path separators and '..' are forbidden")
    if not pattern.fullmatch(value):
        raise PackerError(f"invalid {field} {value!r}")
    return value


def _validate_sha256(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not _HEX64_RE.fullmatch(raw.strip()):
        raise PackerError(f"{label}: expected 64-character hex sha256")
    return raw.strip().lower()


def _validate_filename(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise PackerError(f"{label}: filename must be a non-empty string")
    name = raw.strip()
    if name in (".", "..") or ".." in name or not _SAFE_FILENAME_RE.fullmatch(name):
        raise PackerError(f"{label}: unsafe filename {raw!r}")
    return name


def _validate_url(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise PackerError(f"{label}: fetch source requires a non-empty url")
    url = raw.strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise PackerError(f"{label}: invalid fetch url {url!r}")
    return url


def _resolve_suite_ref(suite_dir: Path, ref: str, label: str) -> Path:
    if not isinstance(ref, str) or not ref.strip():
        raise PackerError(f"{label}: ref must be a non-empty relative path")
    cleaned = ref.strip()
    if cleaned.startswith("/") or "\\" in cleaned or "\x00" in cleaned:
        raise PackerError(f"{label}: unsafe ref path {ref!r}")
    parts = cleaned.split("/")
    if any(seg in ("", ".", "..") for seg in parts):
        raise PackerError(f"{label}: ref path must not contain traversal segments: {ref!r}")
    target = suite_dir.joinpath(*parts)
    if not path_bounds.is_within_nofollow(suite_dir, target):
        raise PackerError(f"{label}: ref path escapes suite directory: {ref!r}")
    return target


def _validate_selector_tokens(tokens: Sequence[str], *, label: str) -> tuple[str, ...]:
    seen: set[str] = set()
    normalized: list[str] = []
    for tok in tokens:
        if "@" not in tok or tok.count("@") != 1:
            raise PackerError(f"invalid {label} token {tok!r}: expected 'id@version'")
        raw_id, raw_ver = tok.split("@", 1)
        suite_id = _validate_pack_token(raw_id, "id", _SAFE_ID_RE)
        version = _validate_pack_token(raw_ver, "version", _SAFE_VERSION_RE)
        key = f"{suite_id}@{version}"
        if key in seen:
            raise PackerError(f"duplicate id@version in {label}: {key}")
        seen.add(key)
        normalized.append(key)
    return tuple(normalized)


def parse_only_selector(raw: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """Parse and validate ``--only id@version,...`` tokens."""
    if raw is None:
        return None
    items = [raw] if isinstance(raw, str) else list(raw)
    tokens: list[str] = []
    for entry in items:
        for part in entry.split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    if not tokens:
        raise PackerError("--only must name at least one id@version entry")
    return _validate_selector_tokens(tokens, label="--only")


def _read_preinstall_platforms(preinstall_path: Path) -> Mapping[str, Any]:
    if preinstall_path.is_symlink() or not preinstall_path.is_file():
        raise PackerError(f"missing preinstall manifest: {preinstall_path}")
    try:
        data = _read_yaml_mapping(preinstall_path, preinstall_path.name)
    except ToolpackError as exc:
        raise PackerError(f"invalid preinstall manifest: {exc}") from exc
    extra = sorted(str(k) for k in data if k not in ("schema_version", "platforms"))
    if extra:
        raise PackerError(f"{preinstall_path}: unexpected top-level keys: {', '.join(extra)}")
    version = data.get("schema_version")
    if type(version) is not int or version != PREINSTALL_SCHEMA_VERSION:
        raise PackerError(f"{preinstall_path}: invalid schema_version {version!r}; expected 1")
    platforms = data.get("platforms")
    if not isinstance(platforms, Mapping) or not platforms:
        raise PackerError(f"{preinstall_path}: platforms must be a non-empty mapping")
    for key in platforms:
        if key not in TARGET_PLATFORMS:
            raise PackerError(
                f"{preinstall_path}: unsupported platform {key!r}; expected one of {TARGET_PLATFORMS}",
            )
    return platforms


def load_preinstall_entries(
    platform: str,
    *,
    packs_dir: Path | None = None,
) -> tuple[str, ...]:
    """Load and validate preinstall ``id@version`` entries for ``platform`` from ``packs/_release/preinstall.yml``."""
    target = validate_platform(platform)
    root = Path(packs_dir) if packs_dir is not None else PACKS_DIR
    preinstall_path = root / PREINSTALL_REL_PATH
    platforms = _read_preinstall_platforms(preinstall_path)
    if target not in platforms:
        raise PackerError(f"{preinstall_path}: missing preinstall entries for platform {target!r}")
    raw_entries = platforms[target]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise PackerError(f"{preinstall_path}: preinstall list for {target!r} must be a non-empty list")
    cleaned: list[str] = []
    for item in raw_entries:
        if not isinstance(item, str) or not item.strip():
            raise PackerError(f"{preinstall_path}: preinstall entry for {target!r} must be a non-empty string")
        cleaned.append(item.strip())
    entries = _validate_selector_tokens(cleaned, label=f"preinstall ({target})")
    available = {suite.selector for suite in _discover_suites(root)}
    missing = [key for key in entries if key not in available]
    if missing:
        raise PackerError(
            f"{preinstall_path}: preinstall suite(s) not found under {root}: {', '.join(missing)}",
        )
    return entries


def _read_suite(suite_dir: Path) -> _LoadedSuite:
    suite_path = suite_dir / SUITE_FILENAME
    try:
        data = _read_yaml_mapping(suite_path, SUITE_FILENAME)
    except ToolpackError as exc:
        raise PackerError(str(exc)) from exc
    problems = suite_problems(data)
    if problems:
        raise PackerError(f"{suite_path}: " + "; ".join(problems))
    suite_id = _validate_pack_token(str(data["id"]), "id", _SAFE_ID_RE)
    version = _validate_pack_token(str(data["version"]), "version", _SAFE_VERSION_RE)
    return _LoadedSuite(
        suite_id=suite_id,
        version=version,
        pack_rev=int(data["pack_rev"]),
        suite_dir=suite_dir,
        data=data,
    )


def _discover_suites(packs_dir: Path) -> list[_LoadedSuite]:
    if not packs_dir.is_dir():
        raise PackerError(f"packs directory does not exist: {packs_dir}")
    suites: list[_LoadedSuite] = []
    seen: dict[str, Path] = {}
    for suite_dir in iter_suite_dirs(packs_dir):
        suite = _read_suite(suite_dir)
        if suite.selector in seen:
            raise PackerError(
                f"duplicate suite id@version {suite.selector}: {seen[suite.selector]} and {suite_dir}",
            )
        seen[suite.selector] = suite_dir
        if suite_dir.parent.name != suite.suite_id or suite_dir.name != suite.version:
            raise PackerError(
                f"{suite_dir / SUITE_FILENAME}: id/version {suite.selector!r} does not match directory path",
            )
        suites.append(suite)
    suites.sort(key=lambda item: (item.suite_id, item.version))
    return suites


def _build_pixi_spec(suite: _LoadedSuite, entry: Mapping[str, Any], platform: str) -> PixiSpec:
    raw_ref = entry.get("ref")
    ref = str(raw_ref) if raw_ref is not None else f"env/{platform}/pixi.lock"
    label = f"{suite.selector} ({platform})"
    lock_file = _resolve_suite_ref(suite.suite_dir, ref, label)
    if not lock_file.is_file():
        raise PackerError(f"{label}: missing pixi lockfile {ref}")
    return PixiSpec(lock_file=lock_file, ref=ref)


def _merge_fetch_fields(suite: _LoadedSuite, entry: Mapping[str, Any], platform: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    label = f"{suite.selector} ({platform})"
    if "ref" in entry and entry["ref"] is not None:
        ref_path = _resolve_suite_ref(suite.suite_dir, str(entry["ref"]), label)
        try:
            ref_data = _read_yaml_mapping(ref_path, ref_path.name)
        except ToolpackError as exc:
            raise PackerError(f"{label}: {exc}") from exc
        merged.update(ref_data)
    for key in ("url", "sha256", "file"):
        if key in entry and entry[key] is not None:
            merged[key] = entry[key]
    return merged


def _build_fetch_spec(suite: _LoadedSuite, entry: Mapping[str, Any], platform: str) -> FetchSpec:
    label = f"{suite.selector} ({platform})"
    fields = _merge_fetch_fields(suite, entry, platform)
    url = _validate_url(fields.get("url"), label)
    if "sha256" not in fields or fields["sha256"] is None:
        raise PackerError(f"{label}: fetch source is missing required sha256")
    sha256 = _validate_sha256(fields["sha256"], label)
    raw_file = fields.get("file")
    if raw_file is None:
        raw_file = Path(urllib.parse.urlparse(url).path).name
    filename = _validate_filename(raw_file, label)
    return FetchSpec(url=url, sha256=sha256, file=filename)


def _opt_str(primary: Mapping[str, Any], fallback: Mapping[str, Any], key: str) -> str | None:
    raw = primary.get(key)
    if raw is None:
        raw = fallback.get(key)
    return str(raw) if raw is not None else None


def _build_manual_spec(suite: _LoadedSuite, entry: Mapping[str, Any], platform: str) -> ManualSpec:
    label = f"{suite.selector} ({platform})"
    acquire = suite.data.get("acquire")
    fallback: Mapping[str, Any] = acquire if isinstance(acquire, Mapping) else {}
    license_obj = suite.data.get("license")
    license_terms = license_obj.get("terms_url") if isinstance(license_obj, Mapping) else None

    raw_file = _opt_str(entry, fallback, "file")
    raw_sha = _opt_str(entry, fallback, "sha256")
    file_name = _validate_filename(raw_file, label) if raw_file is not None else None
    sha256 = _validate_sha256(raw_sha, label) if raw_sha is not None else None
    terms_url = _opt_str(entry, fallback, "terms_url") or (str(license_terms) if license_terms else None)
    return ManualSpec(
        file=file_name,
        sha256=sha256,
        url=_opt_str(entry, fallback, "url"),
        terms_url=terms_url,
        instructions=_opt_str(entry, fallback, "instructions"),
        keep=tuple(str(pattern) for pattern in entry.get("keep") or ()),
        redistributable=bool(license_obj.get("redistributable")) if isinstance(license_obj, Mapping) else False,
    )


def _build_link_spec(entry: Mapping[str, Any]) -> LinkSpec:
    return LinkSpec(
        runtime=str(entry["runtime"]) if entry.get("runtime") is not None else None,
        target=str(entry["target"]) if entry.get("target") is not None else None,
        wine=str(entry["wine"]) if entry.get("wine") is not None else None,
    )


_DOCKERFILE_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+(\S+))?\s*$",
    re.IGNORECASE,
)


def _is_dockerfile_ref(value: str) -> bool:
    if ":" in value or "@" in value:
        return False
    base = value.rsplit("/", 1)[-1]
    return base == "Dockerfile" or base.startswith("Dockerfile.") or base.endswith(".Dockerfile")


def _validate_dockerfile_pinned_from(dockerfile_path: Path, rel: str, label: str) -> None:
    stages: set[str] = set()
    found_from = False
    for raw_line in dockerfile_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _DOCKERFILE_FROM_RE.match(stripped)
        if not match:
            continue
        found_from = True
        base_image, alias = match.group(1), match.group(2)
        if (
            base_image.lower() != "scratch"
            and base_image.lower() not in stages
            and not _PINNED_IMAGE_RE.fullmatch(base_image)
        ):
            raise PackerError(
                f"{label}: Dockerfile {rel!r} base image {base_image!r} must pin @sha256:<64-hex> digest",
            )
        if alias:
            stages.add(alias.lower())
    if not found_from:
        raise PackerError(f"{label}: Dockerfile {rel!r} is missing a FROM instruction with pinned @sha256 digest")


def _resolve_build_image(
    suite: _LoadedSuite,
    raw_image: Any,
    label: str,
) -> tuple[str, str | None, Path | None, str | None]:
    if not isinstance(raw_image, str) or not raw_image.strip():
        raise PackerError(f"{label}: build image must be a pinned @sha256:<64-hex> digest or Dockerfile path")
    cleaned = raw_image.strip()
    if _PINNED_IMAGE_RE.fullmatch(cleaned):
        return cleaned, None, None, None
    if not _is_dockerfile_ref(cleaned):
        raise PackerError(f"{label}: build image must include a pinned @sha256:<64-hex> digest")
    df_path = _resolve_suite_ref(suite.suite_dir, cleaned, label)
    if df_path.is_symlink() or not df_path.is_file():
        raise PackerError(f"{label}: missing build Dockerfile {cleaned!r}")
    _validate_dockerfile_pinned_from(df_path, cleaned, label)
    return cleaned, cleaned, df_path, sha256_file(df_path)


def _parse_build_sources(raw_src: Any, label: str) -> tuple[BuildSource, ...]:
    items = [raw_src] if isinstance(raw_src, Mapping) else (raw_src if isinstance(raw_src, list) else None)
    if not items:
        raise PackerError(f"{label}: build source requires src mapping or non-empty list")
    sources: list[BuildSource] = []
    seen_files: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise PackerError(f"{label}: each build src entry must be a mapping")
        src_url = _validate_url(item.get("url"), label)
        src_sha256 = _validate_sha256(item.get("sha256"), label)
        raw_file = item.get("file") or Path(urllib.parse.urlparse(src_url).path).name
        src_file = _validate_filename(raw_file, label)
        if src_file in seen_files:
            raise PackerError(f"{label}: duplicate build source filename {src_file!r}")
        seen_files.add(src_file)
        sources.append(BuildSource(url=src_url, sha256=src_sha256, file=src_file))
    return tuple(sources)


def _build_build_spec(suite: _LoadedSuite, entry: Mapping[str, Any], platform: str) -> BuildSpec:
    label = f"{suite.selector} ({platform})"
    sources = _parse_build_sources(entry.get("src"), label)
    image, dockerfile, dockerfile_path, dockerfile_sha256 = _resolve_build_image(suite, entry.get("image"), label)
    recipe = str(entry.get("recipe") or "").strip()
    recipe_path = _resolve_suite_ref(suite.suite_dir, recipe, label)
    if recipe_path.is_symlink() or not recipe_path.is_file():
        raise PackerError(f"{label}: missing build recipe {recipe!r}")
    raw_patches = entry.get("patches") or ()
    if not isinstance(raw_patches, list) and raw_patches != ():
        raise PackerError(f"{label}: patches must be a list of relative paths")
    patches: list[str] = []
    patch_paths: list[Path] = []
    for raw_patch in raw_patches:
        rel = str(raw_patch).strip()
        ppath = _resolve_suite_ref(suite.suite_dir, rel, label)
        if ppath.is_symlink() or not ppath.is_file():
            raise PackerError(f"{label}: missing build patch {rel!r}")
        patches.append(rel)
        patch_paths.append(ppath)
    return BuildSpec(
        sources=sources,
        image=image,
        recipe=recipe,
        recipe_path=recipe_path,
        dockerfile=dockerfile,
        dockerfile_path=dockerfile_path,
        dockerfile_sha256=dockerfile_sha256,
        patches=tuple(patches),
        patch_paths=tuple(patch_paths),
    )


def _plan_one_suite(suite: _LoadedSuite, platform: str) -> PackPlanItem:
    entry = suite.data["platforms"][platform]
    backend = str(entry["source"])
    if backend not in BACKENDS:
        raise PackerError(f"{suite.selector} ({platform}): unsupported backend {backend!r}")
    archivable = backend in ("pixi", "fetch", "build", "manual")
    archive_name = archive_filename(suite.selector, platform) if archivable else None
    return PackPlanItem(
        suite_id=suite.suite_id,
        version=suite.version,
        pack_rev=suite.pack_rev,
        pack_key=suite.pack_key,
        platform=platform,
        backend=backend,
        suite_dir=suite.suite_dir,
        filename=archive_name,
        pixi=_build_pixi_spec(suite, entry, platform) if backend == "pixi" else None,
        fetch=_build_fetch_spec(suite, entry, platform) if backend == "fetch" else None,
        build=_build_build_spec(suite, entry, platform) if backend == "build" else None,
        manual=_build_manual_spec(suite, entry, platform) if backend == "manual" else None,
        link=_build_link_spec(entry) if backend == "link" else None,
    )


def _select_suites(all_suites: list[_LoadedSuite], only: tuple[str, ...] | None) -> list[_LoadedSuite]:
    if only is None:
        return all_suites
    by_key = {suite.selector: suite for suite in all_suites}
    missing = [key for key in only if key not in by_key]
    if missing:
        raise PackerError(f"unknown pack(s) in --only: {', '.join(missing)}")
    selected = [by_key[key] for key in only]
    selected.sort(key=lambda item: (item.suite_id, item.version))
    return selected


def plan_packs(
    platform: str,
    *,
    packs_dir: Path | None = None,
    only: Sequence[str] | str | None = None,
    out_dir: Path | None = None,
) -> PackPlan:
    """Discover suites under ``packs_dir`` and construct a validated platform plan."""
    target = validate_platform(platform)
    root = Path(packs_dir) if packs_dir is not None else PACKS_DIR
    selector = parse_only_selector(only)
    suites = _select_suites(_discover_suites(root), selector)

    packages: list[PackPlanItem] = []
    skipped: list[SkippedSuite] = []
    for suite in suites:
        platforms = suite.data["platforms"]
        unsupported = suite.data.get("unsupported") or {}
        if target in platforms and target in unsupported:
            raise PackerError(f"{suite.selector}: platform {target!r} listed in both platforms and unsupported")
        if target in unsupported:
            skipped.append(
                SkippedSuite(
                    suite_id=suite.suite_id,
                    version=suite.version,
                    pack_rev=suite.pack_rev,
                    platform=target,
                    status="unsupported",
                    reason=str(unsupported[target]),
                ),
            )
        elif target in platforms:
            packages.append(_plan_one_suite(suite, target))
        elif selector is not None:
            raise PackerError(f"{suite.selector}: target platform {target!r} is not declared")

    return PackPlan(
        platform=target,
        packs_dir=root,
        out_dir=Path(out_dir) if out_dir is not None else None,
        packages=tuple(packages),
        skipped=tuple(skipped),
    )
