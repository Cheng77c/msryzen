"""Protocol error mapping, safe output-dir validation, and mount resolution for wrapper packs."""
from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO

from topdown_agent.path_bounds import is_device_name, is_link_or_junction, str_within

from .. import beneath_io, checks, input_rules, sandbox, staging, toolsandbox, toolsandbox_host, toolsandbox_mounts
from ..declarative import DeclarationError
from ..models import InputError, ParamError
from ..packs import param_rules
from . import script_io

SANDBOX_SCRIPT_IO_DIR = "/run/msryzen"
SANDBOX_SCRIPT_IO = f"{SANDBOX_SCRIPT_IO_DIR}/script_io.py"
BeneathIOError = script_io.BeneathIOError

WRAPPER_ERROR_EXIT_CODE = 2
# The message goes to the model and the UI as it is: bounded like other wrapper failure text.
WRAPPER_ERROR_MAX_CHARS = 400
_LINE_SEP_RE = re.compile(r"\r\n|\n|\r")
_SPACE_CTRL_RE = re.compile(r"[\t\n\r]")
_OTHER_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WRAPPER_ERROR_TYPES: dict[str, type[InputError | ParamError]] = {
    "InputError": InputError,
    "ParamError": ParamError,
}


def parse_wrapper_error(
    returncode: int | None,
    stderr_text: str | bytes,
) -> InputError | ParamError | None:
    """Map exit code 2 plus last non-empty stderr JSON line to InputError/ParamError.

    The message is decoded, stripped of C0/C1 control characters (tabs and line breaks
    become spaces) and capped at ``WRAPPER_ERROR_MAX_CHARS``.
    """
    if returncode != WRAPPER_ERROR_EXIT_CODE:
        return None
    text = (
        stderr_text.decode("utf-8", errors="replace")
        if isinstance(stderr_text, bytes)
        else stderr_text
    )
    # Only real line breaks end a line: str.splitlines would also cut at U+0085 and
    # friends that a JSON encoder may leave raw inside the message.
    last_line = next((ln.strip() for ln in reversed(_LINE_SEP_RE.split(text)) if ln.strip()), "")
    if not last_line.startswith("{"):
        return None
    try:
        obj = json.loads(last_line)
    except ValueError:
        return None
    if not isinstance(obj, Mapping) or set(obj.keys()) != {"error"}:
        return None
    err = obj["error"]
    if not isinstance(err, Mapping) or set(err.keys()) != {"type", "message"}:
        return None
    err_type, msg = err["type"], err["message"]
    exc_cls = _WRAPPER_ERROR_TYPES.get(err_type) if isinstance(err_type, str) else None
    if exc_cls is None or not isinstance(msg, str):
        return None
    return exc_cls(_OTHER_CTRL_RE.sub("", _SPACE_CTRL_RE.sub(" ", msg))[:WRAPPER_ERROR_MAX_CHARS])


def _valid_sibling_name(name: Any) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and "\x00" not in name
    )


def parse_mount_siblings(
    tool_name: str,
    raw: Any,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Validate and freeze ``run.mount_siblings: {<role>: [names]}``."""
    if raw is None:
        return ()
    if not isinstance(raw, Mapping) or not raw:
        raise DeclarationError(f"{tool_name}: run.mount_siblings must be a non-empty mapping")
    parsed: list[tuple[str, tuple[str, ...]]] = []
    for role, names in raw.items():
        if not isinstance(role, str) or not role:
            raise DeclarationError(f"{tool_name}: run.mount_siblings role keys must be non-empty strings")
        if not isinstance(names, Sequence) or isinstance(names, (str, bytes)) or not names:
            raise DeclarationError(f"{tool_name}: run.mount_siblings[{role!r}] must be a non-empty list")
        if any(not _valid_sibling_name(n) for n in names) or len(set(names)) != len(names):
            raise DeclarationError(
                f"{tool_name}: run.mount_siblings[{role!r}] entries must be unique plain filenames",
            )
        parsed.append((role, tuple(str(n) for n in names)))
    return tuple(parsed)


def _valid_mount_root_path(path: Any) -> bool:
    if not isinstance(path, str) or not path or "\x00" in path:
        return False
    if path.startswith(("/", "\\")) or (len(path) >= 2 and path[1] == ":" and path[0].isalpha()):
        return False
    return ".." not in re.split(r"[\\/]", path)


def parse_mount_roots(tool_name: str, raw: Any) -> tuple[tuple[str, str], ...]:
    """Validate and freeze ``run.mount_roots: [{root, path?}]``."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise DeclarationError(f"{tool_name}: run.mount_roots must be a non-empty list")
    parsed: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw:
        if not isinstance(entry, Mapping) or set(entry) - {"root", "path"}:
            raise DeclarationError(f"{tool_name}: run.mount_roots entries must be {{root, path?}} mappings")
        rname = entry.get("root")
        if not isinstance(rname, str) or not rname.strip():
            raise DeclarationError(f"{tool_name}: run.mount_roots entries require a non-empty 'root'")
        rel = entry.get("path")
        if rel is not None and not _valid_mount_root_path(rel):
            raise DeclarationError(f"{tool_name}: run.mount_roots path must be a safe relative path, got {rel!r}")
        pair = (rname.strip(), "" if rel is None else rel)
        if pair in seen:
            raise DeclarationError(f"{tool_name}: duplicate run.mount_roots entry {pair!r}")
        seen.add(pair)
        parsed.append(pair)
    return tuple(parsed)


def script_io_source() -> str:
    """Return the absolute path to the standalone stdlib ``script_io.py`` helper."""
    return os.path.realpath(script_io.__file__)


def script_io_dir() -> Path:
    """Return the directory containing ``script_io.py`` for non-bwrap wrapper runs."""
    return Path(script_io_source()).parent


def wrapper_script_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an environment mapping with ``script_io`` discoverable on ``PYTHONPATH``."""
    env = dict(base_env or {})
    io_dir = str(script_io_dir())
    existing = env.get("PYTHONPATH", "").strip()
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if io_dir not in parts:
        parts.insert(0, io_dir)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def ensure_safe_output_dir(
    output_dir: Path,
    workspace_root: str | Path | None = None,
) -> Path:
    """Refuse symlinked or disallowed output directories before any host write or bind."""
    raw = Path(os.path.abspath(os.fspath(output_dir)))
    if is_link_or_junction(str(raw)):
        raise toolsandbox.ProgramLocationRefused(
            f"output directory refused: symlink or invalid path ({output_dir})",
        )
    real = toolsandbox_mounts.validate_host_output_dir(raw, workspace_root=workspace_root)
    with beneath_io.anchor_scope(workspace_root):
        try:
            beneath_io.ensure_root_dir(raw)
        except beneath_io.BeneathPathError as exc:
            raise toolsandbox.ProgramLocationRefused(
                f"output directory refused: symlink or invalid path ({output_dir})",
            ) from exc
    return Path(real)


def make_input_resolver(
    spec: Any,
    params: Mapping[str, Any],
    output_dir: Path | None,
) -> Callable[[Path], Path | None]:
    """Return a policy-validated mount-path resolver matching ``toolsandbox.build_argv``."""
    workspace_root = params.get("_workspace_root")
    pack_root, _, use_picked = toolsandbox.resolve_wrapper_sandbox_scope(spec, workspace_root)

    def _resolve(path: Path) -> Path | None:
        picked = use_picked and pack_root is not None
        with toolsandbox.picked_pack_scope(pack_root) if picked else nullcontext():
            return toolsandbox.resolve_mountable_input(
                path, pack_root=pack_root, workspace_root=workspace_root, output_root=output_dir,
            )

    return _resolve


def mount_siblings_for_spec(spec: Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return validated ``run.mount_siblings`` entries declared on a wrapper ``ToolSpec``."""
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    run = meta.get("run") if isinstance(meta, Mapping) else None
    raw = run.get("mount_siblings") if isinstance(run, Mapping) else None
    return parse_mount_siblings(str(getattr(spec, "name", "")), raw) if raw is not None else ()


def align_wrapper_inputs(
    inputs: tuple[Path, ...],
    output_dir: Path | None,
    resolve: Callable[[Path], Path | None],
) -> tuple[Path, ...]:
    """Align wrapper input paths to the validated real paths bound inside the sandbox."""
    out_real = os.path.realpath(str(output_dir)) if output_dir is not None else None
    aligned: list[Path] = []
    for item in inputs:
        if not os.path.exists(item):
            aligned.append(item)
            continue
        mounted = resolve(item)
        if mounted is None:
            aligned.append(item)
            continue
        if (
            out_real is not None
            and item.is_symlink()
            and str_within(out_real, parent_real := os.path.realpath(str(item.parent)))
            and os.path.normpath(os.path.join(parent_real, os.readlink(item))) == str(mounted)
        ):
            aligned.append(Path(parent_real) / item.name)
            continue
        aligned.append(mounted)
    return tuple(aligned)


def align_inputs_for_spec(
    spec: Any,
    params: Mapping[str, Any],
    inputs: tuple[Path, ...],
    output_dir: Path,
    *,
    ensure_safe_out: bool = False,
) -> tuple[Path, ...]:
    """Resolve and align wrapper inputs against the sandbox mount policy for ``spec``."""
    target_out = ensure_safe_output_dir(output_dir, params.get("_workspace_root")) if ensure_safe_out else output_dir
    return align_wrapper_inputs(inputs, target_out, make_input_resolver(spec, params, target_out))


def collect_validated_inputs(
    inputs: Sequence[Path],
    resolve: Callable[[Path], Path | None],
) -> list[str]:
    """Return deduplicated paths for inputs validated by the sandbox mount policy."""
    out: list[str] = []
    for item in inputs:
        mounted = resolve(item)
        if mounted is None:
            continue
        for cand in (str(item), str(mounted)):
            if cand not in out:
                out.append(cand)
    return out


def collect_staged_sources(
    output_dir: Path,
    inputs: tuple[Path, ...],
    *,
    resolve: Callable[[Path], Path | None] | None = None,
) -> dict[str, str]:
    """Map each staged input path to its validated upstream mount path before `.run/` is masked."""
    if not output_dir.exists() or not inputs:
        return {}
    out: dict[str, str] = {}
    for item in inputs:
        src = staging.staged_source(output_dir, item)
        if src is None:
            continue
        if resolve is not None:
            mounted = resolve(src)
            if mounted is None:
                continue
            out[str(item)] = str(mounted)
        else:
            out[str(item)] = str(src)
    return out


def bind_wrapper_inputs(spec: Any, inputs: Sequence[Path]) -> dict[str, tuple[Path, ...]]:
    """Group inputs by projected non-param role, honoring pack-native matchers when available."""
    if getattr(spec, "pack", None) is not None:
        return input_rules.bind_inputs(spec, tuple(inputs), include_validate_only=False)
    return checks.bind_spec_inputs(spec, inputs)


def _candidate_parent_dirs(
    item: Path,
    output_dir: Path | None,
    resolve: Callable[[Path], Path | None],
) -> tuple[Path, ...]:
    parents: list[Path] = []
    if output_dir is not None and output_dir.exists():
        orig = staging.staged_source(output_dir, item)
        if orig is not None:
            if os.path.exists(orig) and (orig_real := resolve(orig)) is not None:
                parents.append(orig_real.parent)
            parents.append(orig.parent)
    if item.is_symlink() and os.path.exists(item) and (item_real := resolve(item)) is not None:
        parents.append(item_real.parent)
    parents.append(item.parent)
    return tuple(dict.fromkeys(parents))


def _collect_parent_siblings(
    parent_dir: Path,
    names: tuple[str, ...],
    seen: list[Path],
    resolve: Callable[[Path], Path | None],
) -> None:
    # Siblings are optional: one that is not a regular file once resolved (broken link,
    # directory) or that the sandbox policy would refuse is left out, not fatal.
    for name in names:
        cand = parent_dir / name
        if not os.path.isfile(os.path.realpath(cand)):
            continue
        mounted = resolve(cand)
        if mounted is None or mounted in seen:
            continue
        seen.append(mounted)


def wrapper_siblings_by_role(
    spec: Any,
    mount_siblings: tuple[tuple[str, tuple[str, ...]], ...],
    inputs: Sequence[Path],
    output_dir: Path | None,
    resolve: Callable[[Path], Path | None],
) -> dict[str, tuple[Path, ...]]:
    """Resolve validated real sibling paths per role beside matched inputs or staged sources."""
    if not mount_siblings or not inputs:
        return {}
    by_role = bind_wrapper_inputs(spec, inputs)
    out: dict[str, tuple[Path, ...]] = {}
    for role, names in mount_siblings:
        role_seen: list[Path] = []
        for item in by_role.get(role, ()):
            for parent_dir in _candidate_parent_dirs(item, output_dir, resolve):
                _collect_parent_siblings(parent_dir, names, role_seen, resolve)
        if role_seen:
            out[role] = tuple(role_seen)
    return out


def wrapper_sibling_inputs(
    spec: Any,
    mount_siblings: tuple[tuple[str, tuple[str, ...]], ...],
    inputs: Sequence[Path],
    output_dir: Path | None,
    resolve: Callable[[Path], Path | None],
) -> tuple[Path, ...]:
    """Resolve usable named sibling files beside matched inputs (or their staged sources)."""
    by_role = wrapper_siblings_by_role(spec, mount_siblings, inputs, output_dir, resolve)
    return tuple(dict.fromkeys(p for paths in by_role.values() for p in paths))


def _param_slot_name(slot: Any) -> str | None:
    if not checks.is_param_slot(slot):
        return None
    raw = (
        slot.get("as_") or slot.get("as") or slot.get("as_param")
        if isinstance(slot, Mapping)
        else getattr(slot, "as_", None)
    )
    return raw[6:] if isinstance(raw, str) and raw.startswith("param:") else None


def _iter_param_path_values(params: Mapping[str, Any], name: str) -> tuple[str, ...]:
    raw = params.get(name)
    if raw is None:
        return ()
    if isinstance(raw, (str, Path)):
        items: Sequence[Any] = (raw,)
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes):
        items = raw
    else:
        return ()
    return tuple(s for item in items if isinstance(item, (str, Path)) and (s := str(item).strip()) and "\x00" not in s)


def _resolve_param_candidate(raw: str, workspace_root: str | Path | None) -> Path | None:
    if os.path.isabs(raw) or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        return Path(raw)
    if not workspace_root or not str(workspace_root).strip():
        return None
    try:
        parts = beneath_io.split_rel(raw)
    except beneath_io.BeneathPathError:
        return None
    return Path(os.path.abspath(os.fspath(workspace_root))).joinpath(*parts)


def _allowed_param_roots(
    workspace_root: str | Path | None,
    output_dir: Path | None,
) -> tuple[toolsandbox_host.HostPathPolicy, tuple[tuple[str, str], ...]] | None:
    try:
        hp = toolsandbox_host.build_host_policy(workspace_root=workspace_root, output_root=output_dir)
    except toolsandbox_host.ProgramLocationRefused:
        return None
    ep = hp.exec_policy
    roots_out: list[tuple[str, str]] = []
    if ep.own_ws_real:
        if workspace_root and str(workspace_root).strip():
            ws_lex = os.path.normpath(os.path.abspath(os.fspath(workspace_root)))
            roots_out.append((ws_lex, ep.own_ws_real))
        roots_out.append((ep.own_ws_real, ep.own_ws_real))
    if ep.ws_root:
        for shared in sandbox.THREAD_WORKSPACE_SHARED:
            shared_p = os.path.join(ep.ws_root, shared)
            roots_out.append((shared_p, shared_p))
    for reg in hp.registered_roots:
        roots_out.append((reg, reg))
    for ext in ep.extra_exec:
        roots_out.append((ext, ext))
    deduped = tuple(dict.fromkeys(roots_out))
    return (hp, deduped) if deduped else None


def _no_follow_within_root(cand_norm: str, real: str, root_lex: str, root_real: str) -> bool:
    if not str_within(root_real, real) or not str_within(root_lex, cand_norm):
        return False
    cur = Path(root_lex)
    for seg in Path(cand_norm).relative_to(root_lex).parts:
        cur = cur / seg
        if is_link_or_junction(str(cur)):
            return False
    return True


def _param_candidate_allowed(
    cand: Path,
    want_dir: bool,
    hp: toolsandbox_host.HostPathPolicy,
    allowed_roots: tuple[tuple[str, str], ...],
) -> bool:
    cand_raw = str(cand).rstrip("/\\") or str(cand)
    if not os.path.isabs(cand_raw) or ".." in re.split(r"[\\/]", cand_raw):
        return False
    if not os.path.lexists(cand_raw) or is_link_or_junction(cand_raw):
        return False
    real = os.path.realpath(cand_raw)
    if not (os.path.isdir(real) if want_dir else os.path.isfile(real)):
        return False
    cand_norm = os.path.normpath(cand_raw)
    if not any(_no_follow_within_root(cand_norm, real, rl, rr) for rl, rr in allowed_roots):
        return False
    ep = hp.exec_policy
    scope = replace(
        toolsandbox_host._input_scope_for(real, ep),
        allow_other_ws=not hp.isolate_sessions,
        allow_source=ep.own_ws_real is None,
    )
    return toolsandbox_host._hard_refuse_reason(real, ep, wide=want_dir, scope=scope) is None


def _iter_keyed_param_paths(params: Mapping[str, Any], name: str) -> Iterator[str]:
    for raw in _iter_param_path_values(params, name):
        key_raw, sep, path_raw = raw.partition("=")
        if sep and key_raw.strip() and (val := path_raw.strip()) and "\x00" not in val:
            yield val


def _iter_input_rule_param_paths(spec: Any, params: Mapping[str, Any]) -> Iterator[tuple[str, bool]]:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    ir = meta.get("input_rules") if isinstance(meta, Mapping) else None
    pp = ir.get("path_params") if isinstance(ir, Mapping) else None
    if not isinstance(pp, list):
        return
    cond_params: dict[str, Any] = {
        name: pd.default for name, pd in getattr(spec, "param_defs", {}).items()
    }
    cond_params.update(params)
    for entry in pp:
        if not isinstance(entry, Mapping):
            continue
        when = entry.get("when")
        if isinstance(when, Mapping) and not param_rules.matches_condition(when, cond_params):
            continue
        pname = str(entry.get("param") or "")
        if not pname:
            continue
        want_dir = str(entry.get("mode") or "path") == "dir"
        raws = _iter_keyed_param_paths(params, pname) if entry.get("keyed") else _iter_param_path_values(params, pname)
        for val in raws:
            yield val, want_dir


def _iter_slot_param_paths(spec: Any, params: Mapping[str, Any]) -> Iterator[tuple[str, bool]]:
    for slot in getattr(spec, "inputs", ()):
        pname = _param_slot_name(slot)
        if not pname:
            continue
        want_dir = checks.is_directory_slot(slot)
        for raw in _iter_param_path_values(params, pname):
            yield raw, want_dir


def wrapper_param_inputs(
    spec: Any,
    params: Mapping[str, Any],
    workspace_root: str | Path | None,
    mountable: Callable[[Path], bool],
    *,
    output_dir: Path | None = None,
) -> tuple[Path, ...]:
    """Resolve usable read-only paths declared on ``as: param:*`` slots and ``input_rules.path_params``."""
    bound = _allowed_param_roots(workspace_root, output_dir)
    if bound is None:
        return ()
    hp, allowed_roots = bound
    seen: list[Path] = []
    pairs = (*_iter_slot_param_paths(spec, params), *_iter_input_rule_param_paths(spec, params))
    for raw, want_dir in pairs:
        cand = _resolve_param_candidate(raw, workspace_root)
        if cand is None or cand in seen:
            continue
        if _param_candidate_allowed(cand, want_dir, hp, allowed_roots) and mountable(cand):
            seen.append(cand)
    return tuple(seen)


def wrapper_sandbox_inputs(
    spec: Any,
    mount_siblings: tuple[tuple[str, tuple[str, ...]], ...],
    inputs: Sequence[Path],
    params: Mapping[str, Any],
    output_dir: Path | None,
    resolve: Callable[[Path], Path | None],
) -> tuple[Path, ...]:
    """Combine positional inputs, ``as: param:*`` paths, and ``run.mount_siblings`` for sandbox binding."""
    ws = params.get("_workspace_root")
    param_paths = wrapper_param_inputs(spec, params, ws, lambda p: resolve(p) is not None, output_dir=output_dir)
    siblings = wrapper_sibling_inputs(spec, mount_siblings, inputs, output_dir, resolve)
    return tuple(dict.fromkeys((*inputs, *param_paths, *siblings)))


@contextmanager
def _map_beneath_err() -> Iterator[None]:
    try:
        yield
    except beneath_io.BeneathPathError as exc:
        raise BeneathIOError(str(exc)) from exc


def _validate_rel_for_beneath(rel: str | os.PathLike[str], *, allow_root: bool = False) -> tuple[str, ...]:
    with _map_beneath_err():
        parts = beneath_io.split_rel(rel, allow_root=allow_root)
    for seg in parts:
        if is_device_name(seg):
            raise BeneathIOError(f"path refused: unsafe device name {seg!r}")
    return parts


def _drop_symlink_leaf(root: str | os.PathLike[str], rel: str | os.PathLike[str], replace_symlink: bool) -> None:
    if not replace_symlink:
        return
    with _map_beneath_err(), suppress(FileNotFoundError):
        st = beneath_io.stat_entry(root, rel, follow=False)
        if stat.S_ISLNK(st.st_mode):
            beneath_io.drop_entry(root, rel)


def ensure_dir_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str] = ".",
    *,
    mode: int = 0o755,
) -> Path:
    """Create/verify directory ``rel`` beneath ``root`` via ``beneath_io`` without following links."""
    parts = _validate_rel_for_beneath(rel, allow_root=True)
    with _map_beneath_err():
        beneath_io.ensure_root_dir(root, mode=mode)
        if parts:
            beneath_io.mkdir_p(root, rel, mode=mode)
    return Path(root).joinpath(*parts) if parts else Path(root)


def atomic_write_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    write_fn: Callable[[BinaryIO], None],
    *,
    mode: int = 0o644,
    mkdir_parents: bool = True,
    replace_symlink: bool = False,
) -> Path:
    """Atomically write ``rel`` beneath ``root`` using ``beneath_io`` exclusive temp + replace."""
    parts = _validate_rel_for_beneath(rel)
    with _map_beneath_err():
        if mkdir_parents:
            beneath_io.ensure_root_dir(root)
        _drop_symlink_leaf(root, rel, replace_symlink)

        def _write_fd(fd: int) -> None:
            with os.fdopen(fd, "wb", closefd=False) as fh:
                write_fn(fh)
                fh.flush()

        beneath_io._atomic_replace_child(root, rel, mode, mkdir_parents, _write_fd)
    return Path(root).joinpath(*parts)


def write_bytes_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    data: bytes,
    *,
    mode: int = 0o644,
    mkdir_parents: bool = True,
    replace_symlink: bool = False,
) -> Path:
    """Atomically write ``data`` to ``rel`` beneath ``root`` via ``beneath_io``."""
    parts = _validate_rel_for_beneath(rel)
    with _map_beneath_err():
        if mkdir_parents:
            beneath_io.ensure_root_dir(root)
        _drop_symlink_leaf(root, rel, replace_symlink)
        beneath_io.write_bytes_atomic(root, rel, data, mode=mode, mkdir_parents=mkdir_parents)
    return Path(root).joinpath(*parts)


def write_text_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    text: str,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    replace_symlink: bool = False,
) -> Path:
    """Atomically write encoded ``text`` to ``rel`` beneath ``root`` via ``beneath_io``."""
    return write_bytes_beneath(root, rel, text.encode(encoding, errors=errors), replace_symlink=replace_symlink)


def copy_file_beneath(
    src: str | os.PathLike[str],
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    *,
    follow_src: bool = True,
    preserve_stat: bool = False,
    replace_symlink: bool = False,
) -> Path:
    """Copy regular file ``src`` into ``rel`` beneath ``root`` via ``beneath_io``."""
    parts = _validate_rel_for_beneath(rel)
    with _map_beneath_err():
        beneath_io.ensure_root_dir(root)
        _drop_symlink_leaf(root, rel, replace_symlink)
        beneath_io.copy_into_beneath(src, root, rel, follow_src=follow_src, mode=0o644, preserve_stat=preserve_stat)
    return Path(root).joinpath(*parts)


def preview_program(raw: str | None, pack_root: Path | None, use_picked: bool) -> str | None:
    """``raw`` when it is an existing file the program-location policy accepts, else None.

    A dry-run or validate sandbox binds the directory of the programs it is given but
    never launches them, so a missing or refused program is left unbound instead of
    failing the preview; the real run applies the policy and refuses it.
    """
    if not raw or not os.path.isfile(raw):
        return None
    scope = toolsandbox.picked_pack_scope(pack_root) if use_picked and pack_root is not None else nullcontext()
    try:
        with scope:
            toolsandbox.check_program(raw, pack_root=pack_root)
    except toolsandbox.ProgramLocationRefused:
        return None
    return raw
