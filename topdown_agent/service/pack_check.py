"""Can this machine start a registered tool — and if not, why, in words a user reads.

The design (docs/design/tool-layer-unification.md §5.4) replaces the signed
baseline with a check program: a pack that passes is usable. The static half of
that check is the loader itself — `toolpacks.load_toolpack` refuses a malformed
manifest with a ToolpackError, and `registry.view` turns that refusal into a
reason instead of an exception. This module is the other half: is the program
there, and can it be started. When a pack ships `example/example.yaml`, it can
also be run once for real on that example (`smoke_run`, §5.4 step 3).

A tool that fails here stays registered and is marked unavailable. Dropping it
would make "not installed" look the same as "never existed".

`available` answers "can this machine start it", and nothing more. Whether it
is *allowed* to run is a separate verdict (design §5.1, `service/trust.py`): on
Windows a program can be present and still refused because nobody confirmed
it, and a present, confirmed program in an agent-written pack still asks every
run. Callers show the two side by side (`tool_catalog.describe` adds an
`authorization` block where the matrix applies); neither implies the other.
"""
from __future__ import annotations

from . import bounded_walk

import asyncio
import hashlib
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from topdown_agent import platform_layer
from topdown_agent.path_bounds import is_within
from topdown_agent.platform_layer import foreign_absolute, fs

from . import claiming, toolpacks
from .models import ValidationError


#: Reason codes of an unverified tool whose program was never located: detection has no result yet
#: (or is running) / detection finished without finding it.
DETECTION_PENDING = "DETECTION_PENDING"
PROGRAM_NOT_LOCATED = "PROGRAM_NOT_LOCATED"


@dataclass(frozen=True, slots=True)
class Availability:
    available: bool
    reasons: tuple[str, ...] = ()
    # False when the check could not see the program that actually runs, so
    # neither True nor False would be honest. For example, a pack declared
    # `default_binary: /bin/bash` and hid the real tool inside a `const:-c`
    # script; the check looked at bash — which always exists — and reported
    # available. Replacing the inner path with /nonexistent changed nothing:
    # `available=True, reasons=()` both ways, word for word. A boolean cannot
    # carry "not installed" and "cannot tell" apart, so this third value says
    # which one the caller is looking at, and `available` stays conservative.
    verified: bool = True
    # Where the program comes from (service/tool_supply.py) and, when that
    # source itself is the problem, which kind: `missing` or `broken`. None when
    # the locator carries no source information (a bare registry locator).
    source: str | None = None
    state: str | None = None
    #: A machine-readable cause when the source says one (BLOCKED_BY_SMART_APP_CONTROL).
    reason_code: str | None = None
    #: A remark on a tool that can run (a Smart App Control preflight hint): shown, never a refusal.
    note: str | None = None
    #: False when the program was never located (only a default name is known): a run cannot start.
    located: bool = True


#: `default_binary` naming one of these means the argv's first element is an
#: interpreter and the real program is an argument the check cannot read.
#: Measured across every source before this went in: none of the 32 in-tree
#: specs, none of the repo's toolpacks. A pack that legitimately runs through
#: an interpreter names the interpreter and its script with `script:`, which
#: the checker can see. (Any `bash -c` that a tool wrapper or step plan
#: builds lives in the executor — the product writes it, not the
#: manifest, and it is not affected.)
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "csh", "tcsh", "fish"})


def _find(command: str) -> Path | None:
    """A path as given, or a bare name looked up on PATH."""
    if os.sep in command or (os.altsep is not None and os.altsep in command):
        p = Path(command)
        return p if p.exists() else None
    found = toolpacks.resolve_bare_program(command)
    return Path(found) if found else None


def effective_launcher(cfg_launcher: str | None, spec_launcher: str | None) -> str | None:
    """Resolve launcher clearing explicit '', dropping POSIX wine on Windows, and binding bare Windows Python."""
    if cfg_launcher is not None:
        launcher = cfg_launcher or None
    elif platform_layer.IS_WINDOWS and os.path.basename(str(spec_launcher or "")).lower() in ("wine", "wine64"):
        launcher = None
    else:
        launcher = spec_launcher
    return toolpacks.bind_bare_program(launcher) if launcher else None


def check_environment(binary: str, launcher: str | None) -> Availability:
    """Whether `binary` (run through `launcher` when given) can be started here.

    Sync and touches the filesystem: call it through asyncio.to_thread from
    async code, or LangGraph dev's blockbuster rejects the probe.
    """
    if not launcher and Path(binary).name in _SHELLS:
        # The first argv element is an interpreter, so whatever actually runs
        # is an argument this function never sees. Saying "available" would
        # assert something it did not check — the shell's own presence proves
        # nothing about the tool. Conservative on purpose (cx's call): a caller
        # that only reads the boolean gets the safe answer, and `verified`
        # lets a caller that can show three states say which one this is.
        return Availability(
            False,
            (f"无法确认依赖：`default_binary` 声明的是 {Path(binary).name}，"
             f"真正要跑的程序写在参数里，环境检查看不到它。"
             f"把程序本身写进 `default_binary`；确实要跑一段脚本就放进包内 "
             f"`scripts/` 并用 `script:` 引用。",),
            verified=False,
        )
    if foreign_absolute(binary):
        # The path is a Linux one that this package never rewrote, i.e. the
        # program was not bundled; say that, not the platform jargon.
        return Availability(False, (
            f"本机未安装「{Path(binary).name}」（安装包未附带该程序，需要自行安装后才能使用）",))
    reasons: list[str] = []
    if launcher:
        lp = _find(launcher)
        if lp is None:
            reasons.append(f"找不到运行它所需的启动器 {launcher}")
        elif not os.access(lp, os.X_OK):
            reasons.append(f"启动器 {lp} 没有执行权限")
    bp = _find(binary)
    if bp is None:
        reasons.append(f"找不到程序 {binary}")
    elif not launcher and bp.suffix.lower() == ".jar":
        # A jar tool builds its own `java -jar <jar>` command (specs.py), so the
        # jar's mode bits are beside the point — java has to be on PATH.
        if _find("java") is None:
            reasons.append(f"找不到 java，运行 {bp.name} 需要它")
    elif not launcher and bp.suffix.lower() == ".dll":
        # Likewise `<dotnet_bin> <dll>`; dotnet_bin is a per-tool parameter this
        # check cannot see, so only the dll's presence is checked.
        pass
    elif not launcher and not os.access(bp, os.X_OK):
        # A jar / .exe / .dll run through a launcher is data, not a program.
        reasons.append(f"程序 {bp} 没有执行权限")
    return Availability(not reasons, tuple(reasons))


@dataclass(frozen=True, slots=True)
class SmokeResult:
    # Three states, because there are three realities: the example ran and
    # passed (True), it ran and failed (False), and it never ran (None). A
    # boolean has to fold "never ran" into one of the other two, and it folded
    # it into True — `SmokeResult(True, (SMOKE_SKIPPED,))` said "passed" about
    # a run that did not happen. Passing True forced `user_packs.register` to
    # work around it downstream while leaving this producing the wrong value;
    # the next caller would have had to read SMOKE_SKIPPED out of `reasons`
    # to tell the two apart. The rule this obeys
    # is already stated in this module's own tests: "this was not checked"
    # never hides behind a pass.
    ok: bool | None
    reasons: tuple[str, ...] = ()
    output_files: tuple[str, ...] = ()
    # What the run actually produced, in numbers (see `_facts`). Machine
    # readable on purpose: no prose, so the same structure serves the settings
    # page, the agent's answer and a report.
    facts: dict[str, Any] = field(default_factory=dict)


# Callers compare against this constant (not the literal text), so the wording can change freely.
SMOKE_SKIPPED = "No example provided; example run skipped"


# ── what the run actually touched ────────────────────────────────────────
#
# A run can complete, write every required product, and still have tested
# nothing: Kojak read no spectrum at all and wrote a results table holding only
# its header, which "the required outputs are there" passed as a success. Two
# numbers say so — the data rows in each product, and the count the tool itself
# reports having processed.
#
# They are reported whether or not they change the verdict: a
# judgement can be read off the source and worked around, a number printed next
# to the run cannot hide that the run touched nothing.

#: Products counted as text tables. Everything else is reported by size alone —
#: a binary or a format this cannot parse must never fail the run for that.
#: `.txt` is deliberately NOT here: it promises nothing about being a table, and
#: a single-line `.txt` product would be read as a header with no rows and fail
#: a run for its file extension.
_TABLE_SUFFIXES = (".tsv", ".csv", ".tab")
_SAMPLE_BYTES = 64 * 1024
_LOG_BYTES = 256 * 1024
_MAX_LINES = 200_000

#: "0 spectra ... will be analyzed" — the tool's own count of what it read.
#: Deliberately the only pattern here: a per-tool parser is exactly the
#: tool-specific knowledge this check may not carry.
_COUNT_RE = re.compile(r"(\d[\d,]*)\s+(spectra|spectrum|scans|scan)\b", re.I)
_UNITS = {"spectra": "spectra", "spectrum": "spectra", "scan": "scans", "scans": "scans"}


def _data_rows(path: Path) -> tuple[int | None, str | None]:
    """(data rows, why they were not counted).

    A header row, blank lines and `#` comments do not count. Nothing here knows
    which tool wrote the file — only whether it reads as a text table.
    """
    if not path.is_file():
        return None, "not a file"
    if path.suffix.lower() not in _TABLE_SUFFIXES:
        return None, "not a text table (by extension)"
    try:
        head = path.read_bytes()[:_SAMPLE_BYTES]
    except OSError as exc:
        return None, f"unreadable: {exc}"
    if b"\0" in head:
        return None, "binary"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return None, "not UTF-8 text"
    rows, header_seen = 0, False
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i > _MAX_LINES:
                break
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if not header_seen:
                header_seen = True
                continue
            rows += 1
    return rows, None


def _product_facts(spec: Any, result: Any) -> list[dict[str, Any]]:
    """Size and data rows of every product, and which of them are required."""
    files = tuple(result.output_files)
    required = set(claiming.required_products(spec, files, result.output_dir))
    facts: list[dict[str, Any]] = []
    for f in files:
        p = Path(f)
        rows, why = _data_rows(p)
        fact: dict[str, Any] = {
            "file": p.name,
            "required": f in required,
            "bytes": p.stat().st_size if p.is_file() else None,
            "data_rows": rows,
        }
        if why is not None:
            fact["not_counted"] = why
        facts.append(fact)
    return facts


def _read_result_log_text(result: Any) -> str:
    """Return bounded log head plus tail from a ToolResult."""
    text = ""
    log = getattr(result, "log_file", None)
    if log:
        try:
            with open(log, "rb") as fh:
                text = fh.read(_LOG_BYTES).decode("utf-8", errors="ignore")
        except OSError:
            text = ""
    return f"{text}\n{result.log_tail or ''}"


def _processed_counts(result: Any) -> list[dict[str, Any]]:
    """What the tool says it read, from its own log. Empty when it says nothing.

    The head of the log is read (bounded) plus the tail the runner kept: tools
    print this line as they start, and the tail covers a summary at the end.
    """
    text = _read_result_log_text(result)
    best: dict[str, int] = {}
    for m in _COUNT_RE.finditer(text):
        unit = _UNITS[m.group(2).lower()]
        best[unit] = max(best.get(unit, 0), int(m.group(1).replace(",", "")))
    return [{"unit": u, "count": n} for u, n in sorted(best.items())]


def _facts(spec: Any, result: Any) -> dict[str, Any]:
    facts: dict[str, Any] = {"products": _product_facts(spec, result)}
    processed = _processed_counts(result)
    if processed:
        facts["processed"] = processed
    return facts




def _nothing_was_tested(facts: dict[str, Any]) -> list[str]:
    """Why this run tested nothing, when it did. Empty means it tested something.

    Two questions, both tool-agnostic, and they are not equals: the products
    are evidence, the log is a sentence. So whenever a required product CAN be
    counted, its rows decide alone. The tool's own count is the fallback for
    the case where nothing countable came back — which is also the case that
    would otherwise have no evidence at all.

    Ordering them this way is what keeps a line like `0 scans skipped` from
    overruling a table full of results: this reads logs without knowing any
    tool, so it cannot tell that sentence from a real one, and it does not have
    to. A product whose rows could not be counted is never a failure by itself.
    """
    reasons: list[str] = []
    products = facts.get("products") or []
    countable = [p for p in products
                 if p.get("required") and p.get("data_rows") is not None]
    if countable:
        empty = [p["file"] for p in countable if p["data_rows"] == 0]
        if empty:
            reasons.append(
                f"Required product(s) hold only a header and no data rows: {', '.join(empty)}. "
                "The smoke run finished but tested nothing: a product being written does not mean "
                "the tool processed the input.")
        return reasons
    zero = [c for c in facts.get("processed") or [] if c.get("count") == 0]
    if zero:
        units = ", ".join(str(c.get("unit")) for c in zero)
        reasons.append(
            f"The tool itself reports 0 {units} processed: the input was not read, so the smoke run "
            "tested nothing. (No required product had countable rows, so the verdict rests on "
            "the tool's own processed count.)")
    return reasons


def _example_path_guidance(raw: str, *, fallback: str = "in.tsv") -> str:
    """Return English guidance on placing an example file inside example/."""
    name = Path(raw).name
    suggested = name if name not in {"", ".", ".."} else fallback
    return (
        "Copy the file (or a minimal subset) into example/ and write its path relative "
        f"to example/ (for example {suggested!r}), without an 'example/' prefix or '../'."
    )


def _read_example(example_dir: Path) -> tuple[list[Path], dict[str, Any]] | str | None:
    """(inputs, params) from example.yaml; a reason when it is unusable; None when absent."""
    f = example_dir / "example.yaml"
    if not f.is_file():
        return None
    try:
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return (
            f"example.yaml is not valid YAML: {exc}. "
            "Write valid YAML such as {inputs: [in.tsv], params: {...}}, "
            "with paths relative to example/ and files placed inside example/."
        )
    if (not isinstance(data, dict) or not isinstance(data.get("inputs"), list)
            or not isinstance(data.get("params") or {}, dict)):
        return (
            "example.yaml must be a mapping with an 'inputs' list (paths relative to example/) "
            "and an optional 'params' mapping, e.g. {inputs: [in.tsv], params: {...}}; "
            "place example files inside example/."
        )
    root = example_dir.resolve()
    inputs: list[Path] = []
    for rel in data["inputs"]:
        raw = str(rel)
        p = (example_dir / raw).resolve()
        if root not in p.parents:
            return (
                f"Example input {raw!r} points outside example/: "
                "paths in example.yaml are resolved relative to the pack's example/ directory "
                f"and cannot leave it. {_example_path_guidance(raw)}"
            )
        if not p.exists():
            rel_in_example = p.relative_to(root).as_posix()
            return (
                f"Example input {raw!r} does not exist: "
                "paths in example.yaml are resolved relative to the pack's example/ directory "
                f"(resolved to {example_dir.name}/{rel_in_example}). {_example_path_guidance(raw)}"
            )
        inputs.append(p)
    return inputs, dict(data.get("params") or {})


_PARAM_DATA_SUFFIXES = (
    ".raw", ".d", ".wiff", ".mzml", ".mzxml", ".mgf", ".ms1", ".ms2", ".sqt",
    ".fasta", ".fa", ".fas", ".fna", ".faa",
    ".tsv", ".csv", ".tab", ".txt",
    ".pepxml", ".pep.xml", ".protxml", ".prot.xml", ".xml", ".mzid", ".pin", ".pbf",
    ".msalign", ".feature", ".dat", ".json", ".yaml", ".yml",
    ".params", ".ini", ".cfg", ".conf", ".db", ".sqlite", ".sqlite3",
    ".speclib", ".dlib", ".elib", ".blib", ".ssl", ".parquet",
    ".gz", ".zip",
)


_UNREADABLE_FILE_RE = re.compile(
    r"\b(?:(?:cannot|can(?:'|\u2019)t|can\s+not|could\s+not|couldn(?:'|\u2019)t)\s+(?:read|open)|(?:unable|failed)\s+to\s+(?:read|open)"
    r"|no\s+such\s+file"
    # A bare "not found" / "does not exist" is too common in benign log lines: require a file-ish noun.
    r"|(?:file|path|directory|folder)\b[^\n]{0,80}?\b(?:does\s+not\s+exist|not\s+found))\b",
    re.IGNORECASE,
)


def _has_data_suffix(value: str) -> bool:
    low = value.lower()
    return any(low.endswith(ext) and len(low) > len(ext) for ext in _PARAM_DATA_SUFFIXES)


def _looks_like_file_path(value: str) -> bool:
    if "://" in value:
        return False
    if "/" in value or (os.sep != "/" and os.sep in value):
        return True
    return _has_data_suffix(value)


def _slash_value_is_path(example_dir: Path, value: str) -> bool:
    """Whether a value containing a separator reads as a path, not a ratio or a label.

    `1/2` and `target/decoy` carry a slash but name no file; only an explicit path prefix,
    a data-file suffix, or a file that really sits inside example/ makes one a path.
    """
    if value.startswith(("/", "./", "../", "\\")) or _is_home_path(value) or (os.sep != "/" and os.sep in value):
        return True
    if ".." in re.split(r"[/\\]", value):
        return True  # `a/../../x` climbs out of example/ whether or not the target exists
    if _has_data_suffix(value):
        return True
    return (example_dir / value).exists()


def _input_slot_param_guidance(key: str, val: str, detail: str) -> str:
    """Return English guidance to move a file-like param into an inputs slot."""
    name = Path(val).name
    suggested = name if name not in {"", ".", ".."} else "db.fasta"
    return (
        f"Example param {key}={val!r} {detail}: files passed in params are not mounted "
        "into the tool sandbox and cannot be read by the tool. "
        "Declare it as an input slot in <suite>/<version>/tools/<tool>/meta.yml "
        "(`inputs` and `run.argv.inputs` / `run.steps.inputs`) "
        "instead of a param; for config-file tools, set `config_only: true` on the input slot and bind "
        "the template field with `from: input:<role>`. "
        "Place the file (or a minimal subset) inside example/ and list its path relative to example/ "
        f"(for example {suggested!r}, without an 'example/' prefix or '../') in example.yaml's `inputs` list."
    )


def _is_home_path(val: str) -> bool:
    """`~`, `~/x` and `~user/x` are home paths; a name that merely starts with `~` is not."""
    return val == "~" or re.match(r"~[^/\\]*[/\\]", val) is not None


def _param_path_detail(example_dir: Path, val: str) -> str:
    root = example_dir.resolve()
    if _is_home_path(val) and not (root / val).exists():
        cand = Path(os.path.expanduser(val))
        return "points to a host file path" if cand.exists() else "looks like a file path (outside example/)"
    if os.path.isabs(val):
        cand = Path(val).resolve()
        if not is_within(root, cand):
            return "points to a host file path" if cand.exists() else "looks like a file path (outside example/)"
    else:
        cand = (root / val).resolve()
    if not is_within(root, cand):
        return "looks like a file path pointing outside example/"
    rel = f"{example_dir.name}/{cand.relative_to(root).as_posix()}"
    if cand.exists():
        return f"points to a data file inside example/ ({rel})"
    return f"looks like a file path (resolved to {rel})"


def _param_path_hint(example_dir: Path, key: str, raw: str) -> str | None:
    val = raw.strip()
    if not val or "\n" in val or "\r" in val or not _looks_like_file_path(val):
        return None
    if "/" in val and not _slash_value_is_path(example_dir, val):
        return None
    if not os.path.isabs(val) and (example_dir.resolve() / val).resolve() == example_dir.resolve():
        return None  # `./` names example/ itself, not a file
    return _input_slot_param_guidance(key, val, _param_path_detail(example_dir, val))


def _param_path_hints_by_key(example_dir: Path, params: dict[str, Any]) -> dict[str, str]:
    hints: dict[str, str] = {}
    for key, value in params.items():
        if not isinstance(value, str):
            continue
        k = str(key)
        hint = _param_path_hint(example_dir, k, value)
        if hint is not None:
            hints[k] = hint
    return hints


def _probe_failure_param_hints(
    example_dir: Path,
    raw_params: dict[str, Any],
    moved_params: dict[str, Any],
    probe_dir: Path,
    result: Any,
    existing_keys: set[str],
) -> tuple[str, ...]:
    """Attach input-slot hints when unreadable-file failures match a probe-rewritten param."""
    failure_text = f"{result.error_message or ''}\n{_read_result_log_text(result)}"
    if not _UNREADABLE_FILE_RE.search(failure_text):
        return ()
    probe_root = probe_dir.resolve()
    hints: list[str] = []
    for key, new_val in moved_params.items():
        k = str(key)
        old_val = raw_params.get(key)
        if k in existing_keys or not isinstance(old_val, str) or not isinstance(new_val, str) or new_val == old_val:
            continue
        if is_within(probe_root, Path(new_val).resolve()):
            val = old_val.strip()
            hints.append(_input_slot_param_guidance(k, val, _param_path_detail(example_dir, val)))
    return tuple(hints)


# ── example smoke probe diff (L2b §3.5, L5S §2.4) ────────────────────────
#
# Example inputs live in a scratch probe copy and are symlinked into the step
# directory by default. Snapshotting probe_dir before and after the run
# surfaces newly created files beside inputs and SHA-256 modifications to inputs.

EXAMPLE_NEW_FILES_KEY = "example_new_files"
EXAMPLE_MODIFIED_FILES_KEY = "example_modified_files"
EXAMPLE_PROBE_KEYS = (EXAMPLE_NEW_FILES_KEY, EXAMPLE_MODIFIED_FILES_KEY)


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
    """{relative path: (size, mtime_ns, sha256)} of every file under `root` (folders: a marker),
    links not followed."""
    snap: dict[str, tuple[int, int, str]] = {}
    for dp, dirs, files in bounded_walk.walk(root):
        for d in dirs:
            if not os.path.islink(os.path.join(dp, d)):     # a folder made beside the inputs counts
                snap[str((Path(dp) / d).relative_to(root))] = (0, 0, "dir")
        for name in [*files, *(d for d in dirs if os.path.islink(os.path.join(dp, d)))]:
            p = Path(dp) / name
            st = p.lstat()
            if p.is_symlink():
                digest = f"link:{os.readlink(p)}"
            else:
                digest = _file_digest(p)
            snap[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns, digest)
    return snap


def _probe_copy(example_dir: Path, inputs: list[Path], params: dict[str, Any],
                probe_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    """Copy example/ into `probe_dir`; the inputs and any param naming a file there, re-pointed."""
    root = example_dir.resolve()
    shutil.copytree(root, probe_dir, symlinks=True, dirs_exist_ok=True)
    moved = [probe_dir / p.relative_to(root) for p in inputs]
    out: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, str) and value and not os.path.isabs(value):
            cand = (root / value).resolve()
            if cand != root and is_within(root, cand) and cand.exists():
                value = str(probe_dir / cand.relative_to(root))
        out[key] = value
    return moved, out


def _example_probe_changes(
    probe_dir: Path, before: dict[str, tuple[int, int, str]]
) -> tuple[list[str], list[str]]:
    """Return ``(new_files, modified_files_by_sha)`` under ``probe_dir`` after ``smoke_run``."""
    after = _probe_snapshot(probe_dir)
    new_files = sorted(set(after) - set(before))
    modified_files = sorted(
        rel for rel, snap in before.items()
        if after.get(rel, (None, None, None))[2] != snap[2]
    )
    return new_files, modified_files


def _smoke_facts(
    spec: Any, result: Any, probe_dir: Path, before: dict[str, tuple[int, int, str]]
) -> dict[str, Any]:
    new_files, modified_files = _example_probe_changes(probe_dir, before)
    facts = _facts(spec, result)
    facts[EXAMPLE_NEW_FILES_KEY] = new_files
    facts[EXAMPLE_MODIFIED_FILES_KEY] = modified_files
    return facts


async def smoke_run(spec: Any, example_dir: str | Path, *, service: Any,
                    work_root: str | Path | None = None) -> SmokeResult:
    """Run `spec` once on its example through `service.submit` and wait for it.

    Passing means the run completed AND it tested something: a required product
    that came back holding only its header, or a tool reporting that it read
    nothing, does not pass. "The run finished and every required product
    exists" was the whole of the old rule, and a search engine that never read
    its input satisfies it. What the run produced is reported either way,
    in `facts` (`example_new_files` and `example_modified_files`).

    The run directory is made under `work_root` (default: the system temp dir)
    and kept, because `output_files` point into it. The tool gets copies of the
    example in `probe_dir`, never the pack's own files.
    """
    from topdown_agent.runtime.models import InputSpec, InputType

    ex_dir = Path(example_dir)
    example = await asyncio.to_thread(_read_example, ex_dir)
    if example is None:
        return SmokeResult(None, (SMOKE_SKIPPED,))
    if isinstance(example, str):
        return SmokeResult(False, (example,))
    inputs, raw_params = example
    param_hints_by_key = await asyncio.to_thread(_param_path_hints_by_key, ex_dir, raw_params)
    param_hints = tuple(param_hints_by_key.values())
    work = await asyncio.to_thread(
        fs.mkdtemp, prefix=f"smoke-{spec.name}-", dir=work_root)   # a restricted-token tool writes here
    probe_dir = Path(await asyncio.to_thread(fs.mkdtemp, prefix=f"probe-{spec.name}-", dir=work_root))
    inputs, params = await asyncio.to_thread(_probe_copy, ex_dir, inputs, raw_params, probe_dir)
    before = await asyncio.to_thread(_probe_snapshot, probe_dir)
    input_specs = [InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.stem) for p in inputs]
    try:
        handle = await service.submit(spec.name, input_specs, work, params)
    except ValidationError as exc:
        return SmokeResult(False, (f"The example failed pre-submit validation: {exc}", *param_hints))
    result = await handle.wait()
    if result.status == "completed":
        facts = await asyncio.to_thread(_smoke_facts, spec, result, probe_dir, before)
        empty = _nothing_was_tested(facts)
        if empty:
            return SmokeResult(False, (*empty, *param_hints), tuple(result.output_files), facts)
        return SmokeResult(True, param_hints, tuple(result.output_files), facts)
    reasons = [
        f"Example run failed ({result.error_code or result.status}): "
        f"{result.error_message or 'no error message'}"
    ]
    tail = (result.log_tail or "").strip().splitlines()[-5:]
    if tail:
        reasons.append("Last log lines:\n" + "\n".join(tail))
    probe_hints = await asyncio.to_thread(
        _probe_failure_param_hints, ex_dir, raw_params, params, probe_dir, result, set(param_hints_by_key)
    )
    reasons.extend((*param_hints, *probe_hints))
    # A failed run's products are reported too: "it wrote a 0-row table and then
    # died" and "it wrote nothing" are different failures to repair.
    facts = await asyncio.to_thread(_smoke_facts, spec, result, probe_dir, before)
    return SmokeResult(False, tuple(reasons), tuple(result.output_files), facts)
