from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping

from topdown_agent.service import staging as _staging
from topdown_agent.workspace.names import name_key

from . import limits, stepplan
from .checks import ParamRule
from .hookkit import extra_argv as _extra_argv
from .hookkit import launcher_prefix as _ip_launcher_prefix
from .hookkit import previewing as _previewing
from .limits import HeapDecision, size_heap
from .models import InputError, MultiParentPolicy, ParamDef, ToolInfo, ToolName
from .stepplan import StepPlan

if TYPE_CHECKING:
    from .tooldefs.fields import (
        Analyzer, EscapeHatch, FileParam, KnownFailure, Modifications, ParentInput, Samples, Viewer)


@dataclass(frozen=True, slots=True)
class InputRole:
    """One named input a tool needs, and what may fill it.

    `supported_input_extensions` says what a tool can read; it does not say
    that the tool needs *both* a spectrum file and a sequence database, nor
    which is which. A DAG root step therefore had no way to know what to hand a
    search engine, and dag_runner answered by name: `philosopher-database` got
    the FASTA and everything else got the raw files. That works only for tools
    someone edited dag_runner for — the exact thing this channel exists to
    remove.

    A declarative toolpack already states its slots, so it can state this.
    In-tree specs leave `input_roles` empty and keep the old path untouched.
    """
    role: str
    extensions: tuple[str, ...]
    required: bool = True
    # A slot that accepts a set of files (a run's spectra) rather than one.
    # Without it a single-file slot would swallow every match — a search engine
    # would take both the upstream decoyed database and the user's plain one.
    multiple: bool = False
    # Typed-slot fields (design §7.4). Batch 2 carries them as data only: the
    # DAG still binds inputs the old way, and `input_roles` stays empty for
    # in-tree tools. `from_` / `as_` are the manifest's `from` / `as`.
    type: str = "file"
    from_: str = "nearest"
    as_: str | None = None
    stage_as: str | None = None
    # `inputs[].checks`: what the planner checks a file bound here for (schema.INPUT_CHECKS).
    checks: tuple[str, ...] = ()
    # `inputs[].place`: "link" (default) symlinks into step dir; "copy" copies into
    # step dir; "path" passes the original path without staging.
    place: str = "link"
    # `inputs[].copy_reason`: why this slot needs special staging handling.
    copy_reason: str | None = None
    # `inputs[].refined_only`: the slot takes only a refinement of its type; the refusal reason.
    refined_only: str = ""
    # `inputs[].derive`: which upstream product fills this slot on a canvas node.
    derive: ParentInput | None = None


@dataclass(frozen=True, slots=True)
class OutputDecl:
    """One declared output pattern and the artifact type it produces (§5.1)."""
    pattern: str
    type: str = "file"
    # True only where the run genuinely failed if no file matches: a missing
    # required output is what makes the framework judge the run failed (C11).
    required: bool = False
    # A required output of 0 bytes counts as not produced (D1) — unless a real
    # run showed the tool writing this file empty on purpose. Set True only with
    # that evidence, and say where it is in a comment next to the declaration.
    allow_empty: bool = False
    # A file the tool keeps as a cache and does not rewrite when it is already there
    # ("already exists; will not re-generate"): in a reused directory an existing,
    # non-empty one counts as the product (reported as reused, not as new). Set True
    # only with evidence that the tool skips rather than rewrites; say where.
    reuse_ok: bool = False
    # A file the spec's builder writes into the output directory before the program starts
    # (msfragger-closed's fragger.params). The 'before' snapshot is taken after the builder,
    # so it looks unchanged; it is still this run's product and downstream steps read it.
    builder_written: bool = False


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: ToolName
    default_binary: str
    version: str
    supported_input_extensions: tuple[str, ...]
    param_defs: dict[str, ParamDef]
    expected_output_patterns: tuple[str, ...]
    build_command: Callable[[dict[str, Any], tuple[Path, ...], Path], "list[str] | StepPlan"]
    # The callables checks/judge/facts/runner/claiming run by name (parse_progress,
    # validate_inputs, verify_run, verify_params, log_facts, required_alt_when):
    # a builtin's hooks.py function, else the run executor's own. Read through hook().
    hooks: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    # tool.yaml `progress.patterns`: regexes tried in order on each log line (checks.py).
    progress_patterns: tuple[str, ...] = ()
    # tool.yaml `validate`: rules on parameter values, run after the input validation.
    validate_rules: tuple[ParamRule, ...] = ()
    staged_input_indexes: tuple[int, ...] = ()
    # The tool reads what lies beside its inputs (abacus, freequant, labelquant: each report
    # directory's `.meta`), so an input is never moved to another directory: two inputs with one
    # file name are refused (INPUT_NAME_CLASH) instead of staged apart.
    keeps_input_directories: bool = False
    # The tool rewrites its inputs: always copied.
    modifies_inputs: bool = False
    # Why inputs need special staging: writes_beside_inputs | modifies_inputs | resolves_links.
    copy_reason: Literal["writes_beside_inputs", "modifies_inputs", "resolves_links"] | None = None
    # Intrinsically single-input tools can opt into workflow-root fan-out when
    # a template is launched with several raw files.
    auto_fanout_inputs: bool = False
    # Parameters that make the tool combine its inputs into one product
    # (msconvert's --merge / --outfile): set, the step is not fanned out.
    fanout_blocked_by_params: tuple[str, ...] = ()
    # A workflow step reuses the thread's earlier run of this tool on the same,
    # unchanged inputs with the same parameters instead of running it again.
    # Opt-in: sound only for a tool whose products depend on nothing but its
    # inputs and parameters, and whose inputs are not staged under new names.
    reuse_completed_runs: bool = False
    # Parameters naming files the tool reads (a config file, a file list):
    # their contents are not part of what a reuse compares, so a step that
    # sets one always runs.
    reuse_blocked_by_params: tuple[str, ...] = ()
    # Run once per shard when a direct upstream step was fanned out. For tools
    # that take one spectrum file (topfd → toppic): without it the step got
    # every shard's output at once and failed its one-input check.
    fanout_with_upstream: bool = False
    # When True, a non-zero exit does not by itself fail the run: if every
    # required output was still produced, the run is treated as completed
    # with a warning carrying the exit code. Used by tools that signal
    # partial-success conditions through stderr + non-zero exit while still
    # writing usable result files (e.g. MSPathFinderT raises on FDR-merge
    # failure but already wrote _IcTarget.tsv).
    accept_nonzero_exit_if_output_valid: bool = False
    # The program's exit code is a hash of its error message, not a status:
    # Informed Proteomics tools end `-|message.GetHashCode()|` (monodis of
    # MSPathFinderT / ProMex / PbfGen), so any 32-bit value can be a plain failure,
    # about half of them in the Windows crash range. The judge does not read that
    # range as a crash for these, and the failure message does not name one.
    exit_code_is_hash: bool = False
    # Started by the JVM: on SIGTERM/SIGINT/SIGHUP it exits by itself with 128+n
    # instead of dying of the signal, so 129..192 is a signal for these.
    java_launched: bool = False
    # DAG upgrade (docs/design/dag-upgrade.md §2.5): merge policy. All
    # current top-down tools default to SINGLE (one parent). Bottom-up
    # tools that consume N upstream artifacts (IonQuant, iProphet,
    # Abacus) declare OPTIONAL / REQUIRED at their spec definition.
    multi_parent: MultiParentPolicy = MultiParentPolicy.SINGLE
    # When True, the runner captures stdout via a pseudo-terminal (PTY) instead
    # of a pipe. Programs that block-buffer stdout when it isn't a TTY (the
    # .NET/wine InformedProteomics suite, C++ iostream tools) then flush
    # line-by-line, so live progress reaches the log_tail / Logs panel during
    # the run instead of only at exit. Native Linux tools that already
    # line-flush leave this False and keep the cheaper pipe path.
    tty_output: bool = False
    # Launcher to exec the binary through (wine / mono / dotnet / java). A
    # non-executable artifact (.exe, .dll, .jar) run bare exits 126, so a tool
    # that needs one must declare it here or in tool_service.toml. The toml
    # entry wins when both are present; before this field existed the toml was
    # the only channel, and it only reached the eight tools hardcoded in
    # service._tool_order().
    launcher: str | None = None
    # A runtime the tool needs beyond its own program, for a pack whose program
    # is not the launcher of that runtime: a Python script that calls a Windows
    # program through wine declares `runtime: wine`, so the tool sandbox binds
    # the wine prefix even though the argv it is handed starts with python.
    # "" = nothing beyond the program. Only "wine" is accepted (toolpacks.py).
    runtime: str = ""
    # How the declared command line starts, as written in the manifest
    # (`java -jar /opt/x/t.jar`, `python3 script:scripts/run.py`), shown by
    # find_tools describe. Set by the loader, never declared — see `origin`.
    invocation: tuple[str, ...] = ()
    # Run a .NET tool with DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1, i.e. with
    # culture-independent string handling whatever the machine's locale is.
    # For example, MaxQuant 2.8 under a zh-CN locale spent 1713 s in its
    # CPU-bound "Preparing searches" vs 383-512 s with this set, with identical
    # outputs. Only tools whose runtime benefits from it enable it.
    invariant_globalization: bool = False
    # What the platform adds to this tool's call that no parameter shows (msconvert's
    # `--outfile <input name>`). Part of the step identity (runtime/identity.py), so a
    # result made before the policy changed is not reused as if it were the same call.
    # Empty = nothing added: the identity document is then what it always was.
    identity_policy: str = ""
    # Where this declaration came from. NOT declarable in tool.yaml — a
    # package that could name its own origin could name itself trusted, which
    # is the same hole `status.json` had when it could claim
    # "migrated-from-specs". Set by the loader, never by the file it loads.
    #   "builtin"   — service/tooldefs/<name>/, reviewed and committed; may have hooks.py
    #   "user"      — a pack the user registered; global, never hooks.py
    #   "workspace" — a draft in the workspace, written by a customer or an
    #                 agent at runtime. Never production, always sandboxed.
    origin: str = "builtin"
    registry_root: str | None = None
    # Declared input slots, in declaration order. Populated from a declarative
    # toolpack's `command.inputs`; empty for every in-tree spec, which is what
    # keeps the DAG's existing root-binding behaviour unchanged for them.
    input_roles: tuple["InputRole", ...] = ()
    # Whether this tool is entitled to reach the network. Default False, and no
    # in-tree spec sets it: a search engine that phones home is doing telemetry
    # or a licence check. When True — and only when the deployment also runs the
    # allowlisting proxy — service/toolsandbox.py binds the proxy socket into
    # the sandbox and points HTTP_PROXY at it. False means the namespace stays
    # empty, which is what "no network" has to mean to be worth saying.
    network: bool = False
    # `requires.license`: a customer-supplied program needs the customer's license (tool_supply).
    license_required: bool = False

    # Catalogue metadata served by the registry (/api/tools) and read by the
    # agent. Every tool declares them in its tool.yaml.
    label: str = ""
    summary: str = ""
    family: tuple[str, ...] = ()
    # manifest v2 `inputs` (§5.1): typed input slots. Batch 2: data only, execution takes the old path.
    inputs: tuple[InputRole, ...] = ()
    # Input role groups in the order required by an adapter that reads by index.
    # Each group is described by `inputs`, including its accepted extensions.
    positional_roles: tuple[str, ...] = ()
    # manifest v2 `outputs` (§5.1): typed output patterns. Batch 2: data only, execution takes the old path.
    outputs: tuple[OutputDecl, ...] = ()
    # Patterns that together form ONE requirement: at least one of them has to
    # match a claimed path, or the run failed. A per-declaration `required` flag
    # cannot say this for a tool whose products move between run shapes —
    # philosopher-report writes its tables at the top level, or under
    # `<experiment>/` when `experiments` is set, and `claiming._hit` matches
    # segment-wise, so no single glob covers both. Marking each declaration
    # required fails the other shape; marking them all optional, which is what
    # happened, leaves the step with nothing required at all.
    required_any: tuple[tuple[str, ...], ...] = ()
    # Where this tool says why it failed when the log does not: glob patterns
    # under the run's directory (MaxQuant: `combined/proc/*.error.txt`). The first
    # lines of what they match are quoted in the failed run's error_message,
    # before the log's own failure lines (failure_words.py).
    failure_sources: tuple[str, ...] = ()
    # Result-fact extraction config (§5.1 `contract.facts`, §10.2): what service/facts.py counts.
    facts: dict[str, Any] = field(default_factory=dict)
    # `analysis.analyzers`: what a completed run's products are passed through (runner).
    analyzers: tuple[Analyzer, ...] = ()
    # `capabilities` (schema.CAPABILITIES): what the tool can do, for preflight and derivation.
    capabilities: tuple[str, ...] = ()
    # `required_groups`: input groups (base roles) the tool cannot run without (binding).
    required_groups: tuple[str, ...] = ()
    # `escape_hatch` (one or a list): native-option passthroughs, at most one per program.
    escape_hatches: tuple[EscapeHatch, ...] = ()
    # `binary.shares_program_with`: the known program id (tool_discovery) this tool runs.
    shares_program_with: str = ""
    # `binary.runtime_version.dotnet`: (lowest, highest or None) .NET major the program needs.
    dotnet_requires: tuple[int, int | None] | None = None
    # `compare`: {overlap: {role, pattern, metric, key_rule, method}} or {unsupported: role}.
    compare: dict[str, Any] = field(default_factory=dict)
    # `params[].file_format`: the params whose value is a file of a known format.
    file_params: tuple[FileParam, ...] = ()
    # The params declaring `report: true`: what a completed run reports as its key settings.
    report_params: tuple[str, ...] = ()
    # `success.known_failures`: failures of the tool's runtime, with the note to give.
    known_failures: tuple[KnownFailure, ...] = ()
    # `success.log_noise`: log lines that look like failure words and are not (failure_words).
    log_noise: tuple[str, ...] = ()
    # `viewer`: how the external viewer shows the products (None: the loader always sets it).
    viewer: Viewer | None = None
    # `samples`: the parameter this step takes from the run's sample manifest.
    samples: Samples | None = None
    # `modifications`: the run's modification record and the consistency hints.
    modifications: Modifications | None = None
    # hook `observe_modifications(log_file) -> (stages, {Variable|Fixed|Localization: rows})`.
    observe_modifications: Callable[[Path], tuple[list[str], dict[str, list]]] | None = None
    # hook `preflight(step, graph) -> [Issue]`: this tool's cross-step checks (tooldefs/graph.py).
    preflight: Callable[[Any, Any], list[Any]] | None = None
    # hook `key_parameters(values, parameters) -> parameters`: unit conversions of the report.
    key_parameters: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None
    # Externalized root / PATH resolution metadata (L2b §7.1, §7.3).
    binary_program: str | None = None
    binary_under: tuple[str, str] | None = None
    requires_resources: tuple[tuple[str, str], ...] = ()
    resource_params: dict[str, tuple[str, str]] = field(default_factory=dict)
    wine: dict[str, Any] | None = None

    def hook(self, name: str) -> Callable[..., Any] | None:
        """The callable this tool runs for step ``name``, or None when it has none."""
        return self.hooks.get(name)

    def tool_info(self, binary: str) -> ToolInfo:
        return ToolInfo(
            name=self.name,
            binary=binary,
            version=self.version,
            supported_input_extensions=self.supported_input_extensions,
            expected_output_patterns=self.expected_output_patterns,
            param_schema=build_json_schema(self.param_defs),
            multi_parent=self.multi_parent,
        )


def build_json_schema(param_defs: dict[str, ParamDef]) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, p in param_defs.items():
        schema: dict[str, Any] = {"description": p.description}
        if p.type == "str":
            schema["type"] = "string"
            if p.enum_values:
                schema["enum"] = list(p.enum_values)
        elif p.type == "int":
            schema["type"] = "integer"
            if p.enum_values:
                schema["enum"] = list(p.enum_values)
        elif p.type == "float":
            schema["type"] = "number"
        elif p.type == "bool":
            schema["type"] = "boolean"
        elif p.type == "enum":
            schema["type"] = "string"
            if p.enum_values:
                schema["enum"] = list(p.enum_values)
        elif p.type == "str_list":
            schema["type"] = "array"
            schema["items"] = {"type": "string"}
        if p.default is not None:
            schema["default"] = p.default
        if p.primary:
            schema["primary"] = True
        properties[name] = schema
        if p.required:
            required.append(name)
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def _msconvert_open_format_outfile(params: dict[str, Any], inputs: tuple[Path, ...], fmt: str) -> str:
    """Output name for one mzML/mzXML converted to mzML/mzXML, else ''.

    For an open-format input msconvert names the output after the file's own
    source name, not after the input (measured: sampleA.mzML came out as
    `_20170612_..._sample04.mzML`). Two copies of one run then write the same name
    and the next step refuses them (INPUT_NAME_CLASH). The input's own name is
    what a user expects; a vendor file already converts to its own stem. Left
    alone when the name could not be passed safely (non-ASCII), the output is
    not a plain mzML/mzXML, or the node takes several inputs / merges / lists.
    """
    ext = {"mzML": ".mzML", "mzXML": ".mzXML"}.get(fmt)
    if (ext is None or len(inputs) != 1 or inputs[0].suffix.lower() not in {".mzml", ".mzxml"}
            or any(params.get(k) for k in ("merge", "filelist", "extension", "gzip"))):
        return ""
    name = inputs[0].stem + ext
    return name if name.isascii() else ""


def _few(names: list[str], limit: int = 5) -> str:
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _relative_to_cwd(path: Path, cwd: Path) -> str:
    """Bare file name when `path` sits directly in `cwd`, else the path as given."""
    return path.name if path.parent == cwd else str(path)


def _build_promex_command(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
    cmd = _ip_launcher_prefix(params)
    # ProMex.exe crashes whenever -i/-o resolves to a non-ASCII absolute path;
    # staged inputs sit in output_dir (= cwd), so bare name / "." suffices.
    cmd.append(f"-i={_relative_to_cwd(inputs[0], output_dir)}")
    cmd.append("-o=.")
    for key, flag in (
        ("min_charge",     "-MinCharge"),
        ("max_charge",     "-MaxCharge"),
        ("min_mass",       "-MinMass"),
        ("max_mass",       "-MaxMass"),
        ("threads",        "-MaxThreads"),
        ("bin_res_ppm",    "-BinResPPM"),
        ("score_threshold", "-ScoreThreshold"),
    ):
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])
    # ProMex flags use ":true"/":false" inline form
    if (v := params.get("feature_map")) is not None:
        cmd.append(f"-FeatureMap:{'true' if v else 'false'}")
    if (v := params.get("score_extended")) is not None:
        cmd.append(f"-Score:{'true' if v else 'false'}")
    if (v := params.get("write_csv")) is not None:
        cmd.append(f"-csv:{'true' if v else 'false'}")
    if param_file := params.get("param_file"):
        cmd.append(f"-ParamFile={param_file}")
    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    return cmd


def _stash_heap(decision: HeapDecision) -> None:
    """Hand a JVM tool's heap decision to the runner (`limits.take_decision`), which re-reads free
    memory when each JVM starts and writes an explicit ``ram_gb`` the system changed into the run's
    parameters (shown by the parameter record as TOOL_ADJUSTED). Nothing in ``params`` is touched."""
    limits.note_decision(decision)


def _jvm_ram(requested: Any, declared: int, tool: str) -> int:
    """The -Xmx (GB) of a JVM tool: its explicit ``ram_gb`` or the machine-sized default, bounded
    by the memory free now (see limits.size_heap); raises InsufficientMemoryError."""
    decision = size_heap(declared, tool=tool, requested=requested)
    if not _previewing():
        _stash_heap(decision)
    return decision.heap_gb


def _ascii_database(fasta: Path, output_dir: Path, prepare: list) -> Path:
    """The FASTA as Philosopher is to be told it. Philosopher writes the database path
    into the pepXML/protXML it makes (``database=``, ``reference_database=``) with every
    non-ASCII byte turned into a space, and the report step then cannot open it
    ("Cannot find database specified: .../   /x.fasta" for a folder named in Chinese). A path with
    non-ASCII characters is linked into the step's directory under an ASCII name first."""
    if str(fasta).isascii():
        return fasta
    staged = output_dir / (fasta.name if fasta.name.isascii() else "database" + fasta.suffix)
    prepare.append(stepplan.Link(str(fasta), str(staged)))
    return staged


_PEPXML_ROOT = "msms_pipeline_analysis"


_PEPXML_TAIL_WINDOW = 1 << 20


def _pepxml_tail_closed(tail: bytes) -> bool:
    """Find a root closure followed only by complete XML Misc, in linear time."""
    whitespace = b" \t\r\n"
    root = _PEPXML_ROOT.encode("ascii")
    candidates = []
    position = tail.find(b"<")
    tag_end = -1
    while position != -1:
        # Root-looking text inside comments or PI data is not a closure.
        is_comment = tail.startswith(b"<!--", position)
        if is_comment or tail.startswith(b"<?", position):
            closer = b"-->" if is_comment else b"?>"
            end = tail.find(closer, position + (4 if is_comment else 2))
            if end == -1:
                break
            position = tail.find(b"<", end + len(closer))
            continue
        next_start = tail.find(b"<", position + 1)
        if tail.startswith(b"</" + root, position):
            end = position + len(root) + 2
            while end < len(tail) and tail[end] in whitespace:
                end += 1
            if tail[end:end + 1] == b">":
                candidates.append(end + 1)
        elif tail.startswith(b"<" + root, position):
            end = position + len(root) + 1
            if tail[end:end + 1] in (b"/", b" ", b"\t", b"\r", b"\n"):
                if tag_end < end:
                    found = tail.find(b">", end)
                    tag_end = found if found != -1 else len(tail)
                if (tag_end < len(tail) and tail[tag_end - 1] == ord("/")
                        and (next_start == -1 or tag_end < next_start)):
                    candidates.append(tag_end + 1)
        position = next_start
    if not candidates:
        return False

    # Both searches advance monotonically. Nested opener text reuses the
    # first forward closer; it must not cause repeated searches of its data.
    misc_ends = {}
    for opener, closer in ((b"<!--", b"-->"), (b"<?", b"?>")):
        position = tail.find(opener, candidates[0])
        end = -1
        while position != -1:
            content = position + len(opener)
            if end < content:
                end = tail.find(closer, content)
                if end == -1:
                    break
            misc_ends[position] = end + len(closer)
            position = tail.find(opener, content)

    suffixes = {len(tail): True}

    def misc_suffix(position: int) -> bool:
        visited = []
        while position not in suffixes:
            visited.append(position)
            if tail[position] in whitespace:
                while position < len(tail) and tail[position] in whitespace:
                    position += 1
            elif position in misc_ends:
                position = misc_ends[position]
            else:
                suffixes[position] = False
        result = suffixes[position]
        for start in visited:
            suffixes[start] = result
        return result

    # Cached lexical boundaries make all candidate suffixes together linear.
    return any(misc_suffix(end) for end in reversed(candidates))


def _pepxml_closed(path: Path) -> bool:
    """Check input root closure within at most 1 MiB of EOF, without parsing results."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            position = fh.tell()
            remaining = min(position, _PEPXML_TAIL_WINDOW)
            chunks = []
            root = _PEPXML_ROOT.encode("ascii")
            overlap = b""

            def read_block() -> bytes:
                nonlocal position, remaining
                length = min(4096, remaining)
                position -= length
                remaining -= length
                fh.seek(position)
                block = fh.read(length)
                chunks.append(block)
                return block

            # Healthy short tails stop after their first candidate. An
            # unsuccessful suffix gets one further pass over the full window.
            while remaining:
                block = read_block() + overlap
                if b"</" + root in block or b"<" + root in block:
                    if _pepxml_tail_closed(b"".join(reversed(chunks))):
                        return True
                    break
                overlap = block[:len(root) + 1]
            if not remaining:
                return False
            while remaining:
                read_block()
            return _pepxml_tail_closed(b"".join(reversed(chunks)))
    except OSError:
        return False


_EXPERIMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,+-]*")


def _pepxml_run(path: Path) -> str:
    """The LC-MS run a pepXML belongs to: `interact-<run>[_rankN].pep.xml`,
    `interact-<run>.mod.pep.xml`, or a search engine's `<run>.pepXML`."""
    name = path.name
    for suffix in (".mod.pep.xml", ".pep.xml", ".pepxml"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return re.sub(r"_rank\d+$", "", name.removeprefix("interact-"))


_GLOB_CHARS = frozenset("*?[")


def _experiment_of(run: str, rules: list[tuple[str, str]]) -> tuple[str, str | None] | None:
    """`(experiment, entry)` for a run; None when no entry matches. `entry` is None when the
    run matched an entry as a whole name (pass 1) and the entry's pattern when the run was
    only taken in as a prefix match (pass 2), so the caller can say so.

    Case-insensitive (Windows hands names back lower-cased). Pass 1 is the glob on
    the whole run name, first entry wins. Pass 2 is runtime.samples.attribute's rule:
    a literal entry that prefixes the run at a `. _ -` boundary, so a tool's suffix
    (crystalc writes `<run>_c.pepXML`) does not make the run another sample; the
    longest such entry wins, and `A1` never takes `A10_c`.
    """
    from fnmatch import fnmatchcase

    from topdown_agent.runtime.sharding import has_key_prefix

    low = run.casefold()
    for name, pattern in rules:
        if fnmatchcase(low, pattern.casefold()):
            return name or run, None
    best: tuple[int, str, str] | None = None
    for name, pattern in rules:
        key = pattern.casefold()
        if not _GLOB_CHARS.intersection(key) and has_key_prefix(low, key) \
                and (best is None or len(key) > best[0]):
            best = (len(key), name or run, pattern)
    return (best[1], best[2]) if best else None


def _report_experiments(
    pepxmls: list[Path], entries: Any, notes: list[str] | None = None,
) -> dict[str, list[Path]] | None:
    """Group a report's pepXMLs into experiments by its `experiments` param.

    None when the param is empty: every run is reported as one experiment, the
    behaviour every migrated template relies on. `<experiment>=<glob>` pools the
    runs whose name matches; a bare `<glob>` makes each matching run its own
    experiment, named after the run. The first matching entry wins. A run that
    no entry matches is refused rather than dropped: leaving it out would
    silently remove a sample from the matrix. A run taken in only as a prefix of an
    entry (`ctrl` takes `ctrl_treat_mix`) is never silent: one line per such run goes
    into `notes` for the caller to show.
    """
    if not entries:
        return None
    rules: list[tuple[str, str]] = []
    for entry in entries:
        name, sep, pattern = str(entry).partition("=")
        name, pattern = (name.strip(), pattern.strip()) if sep else ("", name.strip())
        if not pattern or (sep and not _EXPERIMENT_NAME.fullmatch(name)):
            raise InputError(
                f"philosopher-report experiments entry {entry!r}: expected "
                "'<experiment>=<run glob>' or '<run glob>'; an experiment name is "
                "letters, digits and _ . , + -"
            )
        rules.append((name, pattern))
    groups: dict[str, list[Path]] = {}
    unmatched: list[str] = []
    for pep in pepxmls:
        run = _pepxml_run(pep)
        got = _experiment_of(run, rules)
        if got is None:
            unmatched.append(run)
        else:
            groups.setdefault(got[0], []).append(pep)
            if got[1] is not None and notes is not None:
                notes.append(f"{run} -> {got[0]} (matched by prefix of entry {got[1]!r})")
    if unmatched:
        # One pepXML against several experiments is a combined PeptideProphet
        # output: the per-run names are gone and no edit here can match them.
        # Without this note the agent keeps rewiring the downstream steps instead.
        combined = (
            " Only one pepXML arrived: the upstream peptideprophet step ran with "
            "combine=true, which merges every run into one file. Set combine=false "
            "on that step so each run keeps its own interact-<run>.pep.xml."
            if len(pepxmls) == 1 and len(rules) > 1 else "")
        raise InputError(
            f"philosopher-report experiments: no entry matches run(s) "
            f"{sorted(set(unmatched))}; entries are {list(entries)}.{combined}"
        )
    return groups


logger = logging.getLogger(__name__)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def _place_spectra_file(src: Path, dst: Path) -> str:
    """Place ``src`` at ``dst`` via CoW clone, hardlink, or copy (D-340)."""
    if _staging.try_clone(src, dst):
        kind = "cow"
    else:
        try:
            os.link(src, dst)
            kind = "hardlink"
        except OSError:
            _staging.copy_path(src, dst)
            kind = "copy"
    _staging.register_created(src, dst, kind)
    return kind


def _gather_spectra_dir(mzmls: list[Path], output_dir: Path, tool: str) -> Path:
    """The one directory a tool that names a single spectra directory can read.

    Inputs sharing a directory stay where they are. Runs converted into
    separate per-file directories (one convert node per raw) are hard-linked
    (copied when linking is refused) into ``<output_dir>/spectra``; nothing is
    written during validation preview. Same name from two places is refused:
    these tools tell runs apart by file name.
    """
    if len({p.parent for p in mzmls}) <= 1:
        return mzmls[0].parent
    # Identity uses portable name_key (case-folded NFC): A.mzML and a.mzML or
    # NFC/NFD forms collide across all platforms. The same file reached by two
    # paths (hard link, alias) is one file, not two.
    names: dict[str, Path] = {}
    for p in mzmls:
        key = name_key(p.name)
        prior = names.get(key)
        if prior is not None and not _same_file(prior, p):
            raise InputError(
                f"{tool}: two spectra inputs share the name {p.name!r} "
                f"({prior} vs {p}); runs are told apart by file name, rename one")
        names.setdefault(key, p)
    dst_dir = output_dir / "spectra"
    if _previewing() or not os.path.lexists(output_dir):
        return dst_dir
    import stat

    from . import beneath_io

    with beneath_io.open_root(output_dir):
        pass
    beneath_io.mkdir_p(output_dir, "spectra")
    for src in names.values():
        beneath_io.split_rel(src.name)
        dst = dst_dir / src.name
        real = src.resolve()
        try:
            st_dst = beneath_io.stat_entry(output_dir, f"spectra/{src.name}", follow=False)
        except FileNotFoundError:
            st_dst = None
        if st_dst is not None and not stat.S_ISLNK(st_dst.st_mode) and os.path.samestat(st_dst, os.stat(real)):
            continue
        try:
            if st_dst is not None:
                _staging.replace_staged(dst, real, lambda t: _place_spectra_file(real, t),
                                        output_root=_staging.creation_root(dst),
                                        manifest=_staging.created_manifest(_staging.creation_root(dst)))
            else:
                _place_spectra_file(real, dst)
        except OSError as exc:
            raise InputError(
                f"{tool}: could not stage {src.name!r} into {dst_dir} "
                f"(hard link refused, copy failed: {exc}); free disk space or "
                "use a workspace on one volume") from exc
    return dst_dir


# Declared under tooldefs/<name>/ (tool.yaml, hooks.py), loaded once at import. Last in this
# module, because the hooks modules import the helpers above.
from .tooldefs import load_builtin

TOOL_SPECS: dict[ToolName, ToolSpec] = load_builtin()
