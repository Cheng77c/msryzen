"""Helpers to guard ancestor directories of product secrets under writable roots and state directories."""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ..path_bounds import str_within
from ..workspace.layout import PRODUCT_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WritableRootPlan:
    """Candidate writable roots with configured studio workspace and session-root metadata."""

    roots: tuple[str, ...]
    studio_ws: str | None = None
    explicit_roots: tuple[str, ...] = ()
    explicit_session_roots: tuple[str, ...] = ()
    product_session_roots: tuple[str, ...] = ()

    @property
    def session_roots(self) -> tuple[str, ...]:
        """All explicit and product-derived session roots in order."""
        return tuple(dict.fromkeys((*self.explicit_session_roots, *self.product_session_roots)))


def _state_roots(state_root: str | Path) -> tuple[str, str] | None:
    raw = os.path.expanduser(str(state_root))
    if not raw or not os.path.isabs(raw):
        return None
    abs_root = os.path.normpath(raw)
    if abs_root == os.sep:
        return None
    return abs_root, os.path.realpath(abs_root)


def _secret_rel_parts(secret_path: str | Path, roots: tuple[str, str]) -> tuple[str, ...] | None:
    sec_abs = os.path.normpath(os.path.expanduser(str(secret_path)))
    for root in roots:
        if sec_abs != root and str_within(root, sec_abs):
            rel = os.path.relpath(sec_abs, root)
            if rel != "." and not rel.startswith(".."):
                return Path(rel).parts
    return None


def _append_prefix_ancestors(out: list[str], seen: set[str], base: str, parts: tuple[str, ...]) -> None:
    for idx in range(1, len(parts)):
        cand = os.path.join(base, *parts[:idx])
        if cand not in seen:
            seen.add(cand)
            out.append(cand)


def _has_symlink(abs_path: str) -> bool:
    parts = Path(abs_path).parts
    cur = Path(parts[0])
    for seg in parts[1:]:
        cur = cur / seg
        if os.path.islink(cur):
            return True
    return False


def _match_writable_prefix(roots: tuple[str, str], w_raw: str | Path) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    raw = os.path.expanduser(str(w_raw))
    if not raw or not os.path.isabs(raw):
        return None
    s_abs, s_real = roots
    w_abs = os.path.normpath(raw)
    if str_within(w_abs, s_abs):
        w_real = w_abs if s_abs == s_real else os.path.realpath(w_abs)
        return tuple(dict.fromkeys((w_abs, w_real))), Path(s_abs).parts[len(Path(w_abs).parts) :]
    if s_abs == s_real and not _has_symlink(w_abs):
        return None
    w_real = os.path.realpath(w_abs)
    parts = Path(s_abs).parts
    cur = Path(parts[0])
    for idx, seg in enumerate(parts[1:], start=1):
        cur = cur / seg
        cur_s = os.path.normpath(str(cur))
        if cur_s == w_abs or os.path.realpath(cur_s) == w_real:
            return tuple(dict.fromkeys((cur_s, w_abs, w_real))), parts[idx + 1 :]
    return None


def warn_if_symlink(path: str, *, context: str) -> None:
    """Emit a warning log when refusing a symlinked state dir or secret ancestor."""
    logger.warning("Refusing symlinked secret ancestor (%s): %s", context, path)


def _first_rel_symlink(base: str, rel: tuple[str, ...]) -> str | None:
    cur = base
    for seg in rel:
        cur = os.path.join(cur, seg)
        if os.path.islink(cur):
            return cur
        if not os.path.exists(cur):
            return None
    return None


def _studio_ws_superseded(
    cfg_entry: tuple[str, tuple[str, ...], tuple[str, ...]],
    by_root: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
    plan: WritableRootPlan,
) -> bool:
    cfg_str, cfg_bases, cfg_rel = cfg_entry
    candidates = [s for s in plan.session_roots if s in by_root]
    if not candidates or (cfg_pair := _tw_candidates(cfg_str)) is None:
        return False
    if any(_same_root(cfg_str, pair) for e in plan.explicit_roots if (pair := _tw_candidates(e))):
        return False
    lnk = _first_rel_symlink(cfg_bases[-1], cfg_rel)
    for s in candidates:
        _, s_rel = by_root[s]
        if not s_rel and s in plan.product_session_roots and s not in plan.explicit_session_roots:
            continue
        s_pair = _tw_candidates(s)
        if s_pair is None or _same_root(cfg_str, s_pair):
            continue
        if not (str_within(cfg_pair[0], s_pair[0]) or str_within(cfg_pair[1], s_pair[1])):
            continue
        if lnk is None or str_within(s_pair[0], lnk) or str_within(s_pair[1], lnk):
            return True
    return False


def _deepest_matches(
    roots: tuple[str, str],
    writable_roots: Iterable[str | Path] | WritableRootPlan,
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    plan = (
        writable_roots
        if isinstance(writable_roots, WritableRootPlan)
        else WritableRootPlan(tuple(str(w) for w in writable_roots))
    )
    matched: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    for w in plan.roots:
        if (m := _match_writable_prefix(roots, w)) is not None:
            matched.append((w, m[0], m[1]))
    if not plan.studio_ws:
        return [(bases, ws_rel) for _, bases, ws_rel in matched]
    by_root = {w: (bases, ws_rel) for w, bases, ws_rel in matched}
    cfg_entry = next((entry for entry in matched if entry[0] == plan.studio_ws), None)
    drop = cfg_entry is not None and _studio_ws_superseded(cfg_entry, by_root, plan)
    return [(bases, ws_rel) for w, bases, ws_rel in matched if not (drop and w == plan.studio_ws)]


def find_writable_state_symlink(
    state_root: str | Path,
    secret_paths: Iterable[str | Path],
    writable_roots: Iterable[str | Path] | WritableRootPlan,
) -> str | None:
    """Return the first symlink along any lexical path from a writable root down to secret parents."""
    roots = _state_roots(state_root)
    if roots is None:
        return None
    all_parts = [p for secret in secret_paths if (p := _secret_rel_parts(secret, roots)) and len(p) >= 2]
    for bases, ws_rel in _deepest_matches(roots, writable_roots):
        for parts in all_parts:
            if (lnk := _first_rel_symlink(bases[-1], (*ws_rel, *parts[:-1]))) is not None:
                return lnk
    return None


def _tw_candidates(thread_ws_root: str | Path | None) -> tuple[str, str] | None:
    if not thread_ws_root:
        return None
    tw_abs = os.path.normpath(os.path.expanduser(str(thread_ws_root)))
    return tw_abs, os.path.realpath(tw_abs)


def _same_root(candidate: str | Path, tw_pair: tuple[str, str]) -> bool:
    c_abs = os.path.normpath(os.path.expanduser(str(candidate)))
    return c_abs == tw_pair[0] or os.path.realpath(c_abs) == tw_pair[1]


def _expand_session_roots(raw: str, tw_pair: tuple[str, str], shared_names: tuple[str, ...]) -> list[str]:
    r_abs = os.path.normpath(os.path.expanduser(raw))
    r_real = os.path.realpath(r_abs)
    expanded: list[str] = []
    for tw_base, cand in ((t, c) for t in dict.fromkeys(tw_pair) for c in dict.fromkeys((r_abs, r_real))):
        if cand == tw_base or not str_within(tw_base, cand):
            continue
        first = Path(cand).relative_to(tw_base).parts[0]
        if first not in shared_names:
            expanded.extend((os.path.join(tw_pair[0], first), os.path.join(tw_pair[1], first)))
    return expanded


def _workspace_from_product_dir(raw: str | Path) -> str | None:
    raw_s = os.path.expanduser(str(raw))
    if not raw_s or not os.path.isabs(raw_s):
        return None
    parts = Path(os.path.normpath(raw_s)).parts
    for idx, seg in enumerate(parts):
        if seg == PRODUCT_DIR and idx > 1:
            return os.path.join(*parts[:idx])
    return None


def writable_state_roots(
    *extra: str | Path | None,
    studio_ws: str | Path | None = None,
    thread_ws_root: str | Path | None = None,
    shared_names: tuple[str, ...] = (),
    session_roots: tuple[str | Path | None, ...] = (),
) -> WritableRootPlan:
    """Build candidate writable roots plus studio-workspace and session-root metadata."""
    tw_pair = _tw_candidates(thread_ws_root)
    explicit_extra = [str(item) for item in extra if item]
    explicit_sessions = [str(item) for item in session_roots if item]
    explicit = list(dict.fromkeys((*explicit_sessions, *explicit_extra)))
    include_studio = studio_ws is not None and (tw_pair is None or not _same_root(studio_ws, tw_pair))
    cfg_ws = str(studio_ws) if include_studio else None
    sess_out = list(explicit_sessions)
    prod_out: list[str] = []
    if tw_pair is not None:
        for r in dict.fromkeys((*((str(studio_ws),) if include_studio else ()), *explicit)):
            sess_out.extend(_expand_session_roots(r, tw_pair, shared_names))
    else:
        for r in explicit_extra:
            if (prod_ws := _workspace_from_product_dir(r)) is not None:
                prod_out.append(prod_ws)
    all_roots = tuple(dict.fromkeys((*((cfg_ws,) if cfg_ws else ()), *explicit, *sess_out, *prod_out)))
    return WritableRootPlan(
        roots=all_roots,
        studio_ws=cfg_ws,
        explicit_roots=tuple(explicit),
        explicit_session_roots=tuple(dict.fromkeys(sess_out)),
        product_session_roots=tuple(dict.fromkeys(prod_out)),
    )


def secret_ancestor_dirs(
    state_root: str | Path,
    secret_paths: Iterable[str | Path],
    *,
    include_lexical: bool = False,
    writable_roots: Iterable[str | Path] | WritableRootPlan = (),
) -> list[str]:
    """Return secret ancestor dirs from secret entries up to *writable_roots* (or *state_root*).

    Stops below each deepest matched writable root (or below *state_root* when outside writable roots),
    preserving lexical child paths inside writable roots so symlinked state dirs cannot evade checks.
    """
    roots = _state_roots(state_root)
    if roots is None:
        return []
    abs_root, real_root = roots
    all_parts = [p for secret in secret_paths if (p := _secret_rel_parts(secret, roots)) and len(p) >= 2]
    ancestors: list[str] = []
    seen: set[str] = set()
    for bases, ws_rel in _deepest_matches(roots, writable_roots):
        if not ws_rel:
            continue
        picked = bases if include_lexical else (bases[-1],)
        for base in picked:
            for parts in all_parts:
                _append_prefix_ancestors(ancestors, seen, base, ws_rel + parts)
    bases = (real_root, abs_root) if include_lexical and abs_root != real_root else (real_root,)
    for base in bases:
        for parts in all_parts:
            _append_prefix_ancestors(ancestors, seen, base, parts)
    return ancestors


def merge_protected_ancestors(
    protected: tuple[str, ...],
    ancestors: Iterable[str],
    *,
    require_nonempty: bool = False,
) -> tuple[str, ...]:
    """Extend a protected tuple with secret ancestor dirs without dropping symlinked leaves."""
    if require_nonempty and not protected:
        return protected
    out = list(protected)
    seen = set(out)
    for anc in ancestors:
        for cand in (anc, os.path.realpath(anc)) if not os.path.islink(anc) else (anc,):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def core_protected_set(expanded_core: Iterable[str], ancestors: Iterable[str]) -> set[str]:
    """Build the un-skippable core protected set for toolsandbox checks."""
    return set(merge_protected_ancestors(tuple(os.path.realpath(p) for p in expanded_core), ancestors))


def protected_with_ancestors(
    protected: tuple[str, ...] | None,
    raw_default: Iterable[str],
    ancestors: Iterable[str],
) -> tuple[str, ...]:
    """Assemble base protected paths, appending secret ancestors when defaults apply or protected is non-empty."""
    if protected is None:
        base = tuple(os.path.realpath(p) for p in raw_default)
        return merge_protected_ancestors(base, ancestors)
    return merge_protected_ancestors(protected, ancestors, require_nonempty=True)


@dataclass(frozen=True, slots=True)
class DenyMountHooks:
    """Callbacks and sentinel sources passed from sandbox for deny-write mount planning."""

    within: Callable[[str, list[str]], bool]
    file_ancestor: Callable[[str], str | None]
    first_missing: Callable[[str], str]
    registry_dir: str
    registry_source: str
    empty_source: str
    error_cls: type[Exception]


def _merge_mount_entry(
    mounts: dict[str, str],
    path: str,
    hooks: DenyMountHooks,
    *,
    is_dir_target: bool,
) -> None:
    if os.path.islink(path):
        warn_if_symlink(path, context="sandbox")
        # bwrap follows symlinks when creating mount points, leaving the name mutable.
        raise hooks.error_cls(
            f"deny-write target is a symlink and cannot be enforced: {path} "
            "— remove or replace the link before running the sandbox."
        )
    blocker = hooks.file_ancestor(path)
    if os.path.exists(path):
        target, source = path, path
    elif blocker is not None:
        # E.g. a git worktree where `.git` is a regular file blocking `.git/hooks`.
        target, source = blocker, blocker
    else:
        target = hooks.first_missing(path)
        source = (
            hooks.registry_source if path.endswith(os.sep + hooks.registry_dir)
            else (hooks.empty_source if is_dir_target or target != path else "/dev/null")
        )
    previous = mounts.get(target)
    if previous is not None and source == "/dev/null":
        return
    if previous == hooks.registry_source and source == hooks.empty_source:
        return
    mounts[target] = source


def _has_child_mount(parent: str, candidates: Iterable[str], creatable_dirs: set[str]) -> bool:
    return any(
        sub != parent and str_within(parent, sub) and (sub in creatable_dirs or os.path.exists(sub))
        for sub in candidates
    )


def append_deny_read_masks(
    argv: list[str],
    paths: Iterable[str],
    creatable_dirs: set[str],
    ro_dirs: set[str],
    empty: str,
    *,
    read_backs: Iterable[str] = (),
) -> None:
    """Append bwrap read-mask flags and read-only overlays for writable secret directories."""
    mask_list = list(paths)
    rb_list = [p for p in read_backs if os.path.isdir(p)]
    for idx, p in enumerate(mask_list):
        if p in creatable_dirs and not os.path.islink(p) and not os.path.exists(p):
            with suppress(OSError):
                os.makedirs(p, mode=0o700, exist_ok=True)
        if not os.path.exists(p):
            continue
        if os.path.isdir(p):
            argv += ["--tmpfs", p]
            if p in ro_dirs and not _has_child_mount(p, (*mask_list[idx + 1 :], *rb_list), creatable_dirs):
                argv += ["--ro-bind", empty, p]
        else:
            argv += ["--ro-bind", "/dev/null", p]


def plan_deny_mounts(
    expanded_entries: Iterable[str],
    allowed: list[str],
    secret_ancestors: Iterable[str],
    hooks: DenyMountHooks,
) -> dict[str, str]:
    """Plan deny-write mounts across expanded entries and writable secret ancestor directories."""
    mounts: dict[str, str] = {}
    for p in expanded_entries:
        if hooks.within(p, allowed):
            _merge_mount_entry(mounts, p, hooks, is_dir_target=False)
    covered_dirs: list[str] = []
    for anc in secret_ancestors:
        if not hooks.within(anc, allowed):
            continue
        if os.path.islink(anc):
            warn_if_symlink(anc, context="sandbox")
            raise hooks.error_cls(
                f"deny-write target is a symlink and cannot be enforced: {anc} "
                "— remove or replace the link before running the sandbox."
            )
        if hooks.within(anc, covered_dirs):
            continue
        _merge_mount_entry(mounts, anc, hooks, is_dir_target=True)
        covered_dirs.append(anc)
    return mounts


def default_state_secret_paths(state_root: str | Path) -> tuple[str, ...]:
    """Platform-owned default state paths beneath ``state_root`` (single source of truth)."""
    from topdown_agent.db import bootstrap

    root = Path(state_root)
    db_dir = bootstrap.data_dir_of(root)
    db = db_dir / "jobs.db"
    return (
        str(root / "secrets" / "models"),
        str(root / "config" / "models.yaml"),
        str(root / "backups"),
        str(db_dir / "completion_reviews"),
        *(str(db.with_name(n + s)) for n in (db.name, "checkpoints.db") for s in ("", "-wal", "-shm", "-journal")),
    )
