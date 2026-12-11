"""Confined output resolution, content-addressed cache, parsers, and pipeline executor."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
import os
import stat
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from topdown_agent.common import jsonio
from topdown_agent.path_bounds import check_ident, is_link_or_junction, is_within, is_within_nofollow
from topdown_agent.service import beneath_io

from .contracts import EvidenceRecord, PipelineSpec, PipelineStepSpec, TrialStatus
from .input_binding import resolve_step_inputs
from .protocols import (
    ParsedResult,
    PipelineOutcome,
    ResultParser,
    StepExecutionOutcome,
    StepExecutionRequest,
    StepExecutor,
)
from .tool_adapter import RegistryToolAdapter, ValidationOptions


def _check_existing_prefixes(
    step_work_dir: Path,
    parts: tuple[str, ...],
    raw_file: str,
    anchor: str | Path | None,
) -> None:
    def _walk() -> None:
        with beneath_io.open_root(step_work_dir) as rfd:
            for idx in range(len(parts)):
                prefix_rel = "/".join(parts[: idx + 1])
                try:
                    st = beneath_io.stat_entry(rfd, prefix_rel, follow=False)
                except FileNotFoundError:
                    break
                if stat.S_ISLNK(st.st_mode):
                    raise beneath_io.BeneathPathError(f"output path symlink refused: {raw_file!r}")
                if idx < len(parts) - 1 and not stat.S_ISDIR(st.st_mode):
                    raise beneath_io.BeneathPathError(f"output path non-directory prefix: {raw_file!r}")

    beneath_io.call_with_anchor(anchor, _walk)


def resolve_confined_output(
    step_work_dir: Path,
    raw_file: str,
    *,
    anchor: str | Path | None = None,
) -> tuple[Path, str]:
    """Validate that *raw_file* stays strictly beneath *step_work_dir* without symlink escapes."""
    bad_bs = isinstance(raw_file, str) and "\\" in raw_file and not beneath_io._accept_backslash()
    if not isinstance(raw_file, str) or not raw_file or "\x00" in raw_file or bad_bs:
        raise beneath_io.BeneathPathError(f"invalid output path: {raw_file!r}")
    if os.path.isabs(raw_file) or raw_file.startswith("/"):
        if not is_within_nofollow(step_work_dir, raw_file) or is_link_or_junction(raw_file):
            raise beneath_io.BeneathPathError(f"output path escapes step directory: {raw_file!r}")
        if not is_within(step_work_dir, raw_file):
            raise beneath_io.BeneathPathError(f"output path resolves outside step directory: {raw_file!r}")
        rel = beneath_io.rel_from_path(step_work_dir, raw_file)
        parts = beneath_io.split_rel(rel)
    else:
        parts = beneath_io.split_rel(raw_file)
        rel = "/".join(parts)
    candidate = step_work_dir / rel
    if os.path.lexists(step_work_dir):
        _check_existing_prefixes(step_work_dir, parts, raw_file, anchor)
        if not is_within(step_work_dir, candidate):
            raise beneath_io.BeneathPathError(f"output path resolves outside step directory: {raw_file!r}")
    return candidate, rel


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """Cached step outcome paired with the actual directory holding its produced files."""

    outcome: StepExecutionOutcome
    work_dir: Path
    cache_key: str


class ArtifactCache:
    """Content-addressed cache for deterministic pipeline step outcomes."""

    def __init__(self) -> None:
        self._entries: dict[str, CacheEntry] = {}

    @staticmethod
    def make_key(
        tool_name: str,
        params: Mapping[str, Any],
        inputs: tuple[str, ...],
        split: str,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str:
        """Compute a stable SHA-256 cache key for a step execution."""
        body: dict[str, Any] = {
            "tool": tool_name,
            "params": dict(params),
            "inputs": list(inputs),
            "split": split,
        }
        if extra:
            body["extra"] = dict(extra)
        payload = jsonio.dumps(body, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        """Look up a previously cached step entry."""
        entry = self._entries.get(key)
        return entry if entry is not None and entry.cache_key == key else None

    def put(self, key: str, outcome: StepExecutionOutcome, work_dir: Path) -> None:
        """Store a successful step outcome and its source work_dir under *key*."""
        if outcome.status == "ok":
            self._entries[key] = CacheEntry(outcome=outcome, work_dir=work_dir, cache_key=key)


_HARNESS_CONTEXT_KEYS = frozenset({"baseline_tsv_path", "root", "anchor", "source_trial_id", "artifact_rel"})


class _BuiltinAnalyzerAdapter:
    """Adapts a generic topdown_agent.analysis.registry analyzer into ResultParser."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        sig = inspect.signature(fn)
        self._accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        self._accepted_kw = frozenset(
            name
            for name, p in sig.parameters.items()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )

    def parse(self, artifact_path: Path, *, context: Mapping[str, Any] | None = None) -> ParsedResult:
        raw_ctx = context or {}
        if self._accepts_var_kw:
            kwargs = {k: v for k, v in raw_ctx.items() if k not in _HARNESS_CONTEXT_KEYS}
        else:
            kwargs = {k: v for k, v in raw_ctx.items() if k in self._accepted_kw}
        result = self._fn(str(artifact_path), **kwargs)
        err = getattr(result, "error", None)
        if err:
            raise RuntimeError(f"analyzer failed on {artifact_path.name}: {err}")
        metrics: dict[str, float] = {}
        for item in getattr(result, "metrics", ()):
            val = getattr(item, "value", None)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                metrics[str(item.id)] = float(val)
        return ParsedResult(metrics=metrics, raw={"file_type": getattr(result, "file_type", "")})


class ResultParserRegistry:
    """Maps analyzer IDs declared on ToolSpec.analyzers to one or more ResultParsers."""

    def __init__(self, *, load_builtins: bool = False) -> None:
        self._parsers: dict[str, list[ResultParser]] = {}
        self._builtins: dict[str, ResultParser] = {}
        self._replaced_builtins: set[str] = set()
        self._load_builtins = load_builtins
        self._builtins_loaded = False

    def _ensure_builtins(self) -> None:
        if self._builtins_loaded:
            return
        from topdown_agent.analysis.registry import ANALYZERS

        for analyzer_id, fn in ANALYZERS.items():
            self._builtins[analyzer_id] = _BuiltinAnalyzerAdapter(fn)
        self._builtins_loaded = True

    def register(self, analyzer_id: str, parser: ResultParser, *, replace: bool = False) -> None:
        """Attach *parser* to *analyzer_id* (or replace existing parsers when *replace* is True)."""
        if replace:
            self._parsers[analyzer_id] = [parser]
            self._replaced_builtins.add(analyzer_id)
            return
        bucket = self._parsers.setdefault(analyzer_id, [])
        if all(existing is not parser for existing in bucket):
            bucket.append(parser)

    def register_extra(self, analyzer_id: str, parser: ResultParser) -> None:
        """Attach or replace an extra domain parser by concrete type for *analyzer_id*."""
        bucket = self._parsers.setdefault(analyzer_id, [])
        target_type = type(parser)
        first_idx = next((i for i, existing in enumerate(bucket) if type(existing) is target_type), None)
        if first_idx is None:
            bucket.append(parser)
            return
        bucket[first_idx] = parser
        self._parsers[analyzer_id] = [
            item for i, item in enumerate(bucket) if i == first_idx or type(item) is not target_type
        ]

    @contextmanager
    def scoped_extras(
        self,
        extras: Mapping[str, ResultParser | Sequence[ResultParser]],
    ) -> Iterator[None]:
        """Temporarily mount *extras* via register_extra and restore the prior registry state on exit."""
        saved = {aid: list(bucket) for aid, bucket in self._parsers.items()}
        pairs = [
            (str(analyzer_id), parser)
            for analyzer_id, parser_or_seq in extras.items()
            for parser in (parser_or_seq if isinstance(parser_or_seq, (list, tuple)) else (parser_or_seq,))
        ]
        try:
            for analyzer_id, parser in pairs:
                self.register_extra(analyzer_id, parser)
            yield
        finally:
            self._parsers = saved

    def get_all(self, analyzer_id: str) -> tuple[ResultParser, ...]:
        """Return all parsers (builtin first when enabled, then custom parsers) for *analyzer_id*."""
        if self._load_builtins:
            self._ensure_builtins()
        out: list[ResultParser] = []
        if self._load_builtins and analyzer_id not in self._replaced_builtins:
            builtin = self._builtins.get(analyzer_id)
            if builtin is not None:
                out.append(builtin)
        out.extend(self._parsers.get(analyzer_id, ()))
        return tuple(out)

    def get(self, analyzer_id: str) -> ResultParser | None:
        """Retrieve the primary parser for *analyzer_id*, loading built-ins lazily when enabled."""
        all_parsers = self.get_all(analyzer_id)
        return all_parsers[-1] if all_parsers else None

    def parse_step_outputs(
        self,
        spec: Any,
        output_files: tuple[str, ...],
        work_dir: Path,
        *,
        explicit_ids: tuple[str, ...] = (),
        anchor: str | Path | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> ParsedResult:
        """Run all registered parsers for declared analyzers on confined *output_files*."""
        metrics: dict[str, float] = {}
        paired_keys: dict[str, tuple[str, ...]] = {}
        evidence: list[EvidenceRecord] = []
        raw: dict[str, Any] = {}
        call_ctx = _build_parser_context(context, anchor)
        for analyzer_decl in getattr(spec, "analyzers", ()):
            if explicit_ids and analyzer_decl.analyzer not in explicit_ids:
                continue
            parsers = self.get_all(analyzer_decl.analyzer)
            if not parsers:
                continue
            picked = analyzer_decl.pick(output_files)
            if picked is None:
                continue
            safe_path, _rel = resolve_confined_output(work_dir, picked, anchor=anchor)
            for parser in parsers:
                parsed = (
                    beneath_io.call_with_anchor(anchor, parser.parse, safe_path, context=call_ctx)
                    if call_ctx is not None
                    else beneath_io.call_with_anchor(anchor, parser.parse, safe_path)
                )
                metrics.update(parsed.metrics)
                paired_keys.update(parsed.paired_keys)
                evidence.extend(parsed.evidence)
                raw[analyzer_decl.analyzer] = parsed.raw
        return ParsedResult(metrics=metrics, paired_keys=paired_keys, evidence=tuple(evidence), raw=raw)


def _build_parser_context(
    context: Mapping[str, Any] | None,
    anchor: str | Path | None,
) -> Mapping[str, Any] | None:
    base: dict[str, Any] = {k: v for k, v in (context or {}).items() if not (k in ("root", "anchor") and not v)}
    if anchor and not base.get("anchor"):
        base["anchor"] = anchor
    return base or None


_HASH_CHUNK_BYTES = 65536
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _sha256_file_prefix(path: Path, *, anchor: str | Path | None = None) -> str | None:
    """Hash a regular file strictly via confined O_NOFOLLOW I/O, refusing symlinks or escapes."""
    raw = os.fspath(path)
    if not raw or "\x00" in raw or ".." in Path(raw).parts:
        return None

    def _open_and_hash() -> str | None:
        if anchor is not None:
            anc = Path(anchor)
            rel = beneath_io.rel_from_path(anc, path) if path.is_absolute() else "/".join(beneath_io.split_rel(path))
            with beneath_io.open_root(anc, anchor=anc) as rfd:
                fd = beneath_io.open_file(rfd, rel, os.O_RDONLY | _O_NONBLOCK)
        else:
            fd = beneath_io.open_file(path.parent, path.name, os.O_RDONLY | _O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return None
            digest = hashlib.sha256()
            with os.fdopen(fd, "rb") as fh:
                while chunk := fh.read(_HASH_CHUNK_BYTES):
                    digest.update(chunk)
            return digest.hexdigest()[:16]
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    try:
        return beneath_io.call_with_anchor(anchor, _open_and_hash)
    except (beneath_io.BeneathPathError, OSError, ValueError):
        return None


def _hash_reuse_blocked_files(
    spec: Any,
    params: Mapping[str, Any],
    authorized_file_params: tuple[str, ...] = (),
    *,
    anchor: str | Path | None = None,
) -> dict[str, str] | None:
    file_param_map = {fp.param: fp for fp in getattr(spec, "file_params", ())}
    param_names = sorted(
        set(getattr(spec, "reuse_blocked_by_params", ()))
        | set(file_param_map.keys())
        | set(authorized_file_params)
    )
    hashes: dict[str, str] = {}
    for pname in param_names:
        val = params.get(pname)
        if not isinstance(val, str) or not val.strip():
            continue
        fp_decl = file_param_map.get(pname)
        if fp_decl is not None and not fp_decl.names_a_file(val):
            continue
        digest = _sha256_file_prefix(Path(val), anchor=anchor)
        if digest is None:
            return None
        hashes[pname] = digest
    return hashes


class _StepAccumulator:
    """Mutable per-pipeline execution accumulator keeping method signatures compact."""

    def __init__(self) -> None:
        self.outcomes: list[StepExecutionOutcome] = []
        self.metrics: dict[str, float] = {}
        self.paired_keys: dict[str, tuple[str, ...]] = {}
        self.artifacts: dict[str, str] = {}
        self.evidence: list[EvidenceRecord] = []


@dataclass(frozen=True, slots=True)
class ExecuteOptions:
    """Optional lock, authorization, anchor, and parser-context settings for pipeline execution."""

    locked_params: Mapping[str, tuple[str, ...]] = ()  # type: ignore[assignment]  # empty fallback checked via dict()
    authorized_file_params: Mapping[str, tuple[str, ...]] = ()  # type: ignore[assignment]  # empty fallback
    anchor: str | Path | None = None
    parser_context: Mapping[str, Any] | None = None


class DeclarativePipelineExecutor:
    """Executes declarative pipelines step-by-step with content-addressed caching and parsing."""

    def __init__(
        self,
        *,
        adapter: RegistryToolAdapter,
        step_executor: StepExecutor,
        cache: ArtifactCache | None = None,
        parsers: ResultParserRegistry | None = None,
    ) -> None:
        self._adapter = adapter
        self._executor = step_executor
        self._cache = cache if cache is not None else ArtifactCache()
        self._parsers = parsers if parsers is not None else ResultParserRegistry(load_builtins=True)

    @property
    def parsers(self) -> ResultParserRegistry:
        """Return the active ResultParserRegistry for mounting domain extra parsers."""
        return self._parsers

    async def execute(
        self,
        pipeline: PipelineSpec,
        *,
        config: Mapping[str, Mapping[str, Any]],
        inputs: tuple[str, ...],
        split: str,
        work_dir: Path,
        options: ExecuteOptions | None = None,
    ) -> PipelineOutcome:
        """Run all steps in *pipeline* with step-level caching and off-loop analyzer parsing."""
        for step in pipeline.steps:
            check_ident(step.step_id, what="step_id")
        await asyncio.to_thread(self._adapter.validate_pipeline, pipeline)
        t0 = time.monotonic()
        opts = options or ExecuteOptions(locked_params={}, authorized_file_params={})
        step_outputs: dict[str, tuple[Path, tuple[str, ...]]] = {}
        step_cache_keys: dict[str, str] = {}
        acc = _StepAccumulator()
        cache_hits = 0

        for step in pipeline.steps:
            step_inputs = await asyncio.to_thread(self._bind_step_inputs, step, inputs, step_outputs, opts.anchor)
            if step_inputs is None:
                return _failed_pipeline(
                    acc, cache_hits, t0, f"upstream step produced no outputs for {step.step_id!r}",
                )
            outcome, hit, source_dir, ckey = await self._run_single_step(
                step, config, step_inputs, (split, work_dir, step_cache_keys, opts),
            )
            cache_hits += int(hit)
            acc.outcomes.append(outcome)
            if ckey is not None:
                step_cache_keys[step.step_id] = ckey
            if outcome.output_files:
                step_outputs[step.step_id] = (source_dir, outcome.output_files)
                await asyncio.to_thread(self._record_step_artifacts, step, outcome, source_dir, work_dir, acc)
            await asyncio.to_thread(self._merge_step_data, step, outcome, source_dir, acc, opts)
            if outcome.status != "ok":
                status = TrialStatus.INCOMPARABLE if outcome.status == "incomparable" else TrialStatus.FAILED
                return _failed_pipeline(
                    acc, cache_hits, t0, outcome.error or f"step {step.step_id} status={outcome.status}", status=status,
                )

        return PipelineOutcome(
            status=TrialStatus.OK,
            metrics=acc.metrics,
            artifacts=acc.artifacts,
            paired_keys=acc.paired_keys,
            evidence=tuple(acc.evidence),
            step_outcomes=tuple(acc.outcomes),
            cache_hits=cache_hits,
            elapsed_s=time.monotonic() - t0,
        )

    def _bind_step_inputs(
        self,
        step: PipelineStepSpec,
        initial_inputs: tuple[str, ...],
        step_outputs: Mapping[str, tuple[Path, tuple[str, ...]]],
        anchor: str | Path | None,
    ) -> tuple[str, ...] | None:
        spec = self._adapter.get_spec(self._adapter.resolve_step_tool(step))
        return resolve_step_inputs(
            step, spec, initial_inputs, step_outputs, resolve_output=resolve_confined_output, anchor=anchor,
        )

    def _prepare_step(
        self,
        step: PipelineStepSpec,
        config: Mapping[str, Mapping[str, Any]],
        step_inputs: tuple[str, ...],
        ctx: tuple[str, Path, dict[str, str], ExecuteOptions],
    ) -> tuple[str, dict[str, Any], str | None]:
        split, _work_dir, upstream_keys, opts = ctx
        tool_name = self._adapter.resolve_step_tool(step)
        locked_map = dict(opts.locked_params) if opts.locked_params else {}
        auth_map = dict(opts.authorized_file_params) if opts.authorized_file_params else {}
        auth_params = tuple(auth_map.get(step.step_id, ()))
        merged = self._adapter.validate_params(
            tool_name,
            config.get(step.step_id, {}),
            options=ValidationOptions(
                locked=(*step.locked_params, *locked_map.get(step.step_id, ())),
                base_params=step.base_params,
                authorized_file_params=auth_params,
                enforce_non_tunable=True,
            ),
        )
        spec = self._adapter.get_spec(tool_name)
        file_hashes = _hash_reuse_blocked_files(spec, merged, auth_params, anchor=opts.anchor)
        if file_hashes is None:
            return tool_name, merged, None
        extra = {
            "version": getattr(spec, "version", ""),
            "upstream": {u: upstream_keys.get(u, "") for u in step.input_from},
            "file_hashes": file_hashes,
        }
        ckey = self._cache.make_key(tool_name, merged, step_inputs, split, extra=extra)
        return tool_name, merged, ckey

    async def _run_single_step(
        self,
        step: PipelineStepSpec,
        config: Mapping[str, Mapping[str, Any]],
        step_inputs: tuple[str, ...],
        ctx: tuple[str, Path, dict[str, str], ExecuteOptions],
    ) -> tuple[StepExecutionOutcome, bool, Path, str | None]:
        split, work_dir, _upstream_keys, opts = ctx
        tool_name, merged, ckey = await asyncio.to_thread(self._prepare_step, step, config, step_inputs, ctx)
        if ckey is not None:
            entry = self._cache.get(ckey)
            if entry is not None:
                return replace(entry.outcome, cached=True), True, entry.work_dir, ckey
        step_dir = work_dir / step.step_id
        req = StepExecutionRequest(
            step_id=step.step_id,
            tool_name=tool_name,
            params=merged,
            inputs=step_inputs,
            split=split,
            work_dir=step_dir,
            anchor=str(opts.anchor) if opts.anchor is not None else None,
        )
        outcome = await self._executor.execute_step(req)
        if ckey is not None:
            self._cache.put(ckey, outcome, step_dir)
        return outcome, False, step_dir, ckey

    def _record_step_artifacts(
        self,
        step: PipelineStepSpec,
        outcome: StepExecutionOutcome,
        source_dir: Path,
        work_dir: Path,
        acc: _StepAccumulator,
    ) -> None:
        spec = self._adapter.get_spec(outcome.tool_name)
        in_trials = work_dir.parent.name == "trials" and source_dir.parent.parent.name == "trials"
        prefix = f"trials/{source_dir.parent.name}/{source_dir.name}/" if in_trials else ""
        picked_primary: str | None = None
        for decl in getattr(spec, "analyzers", ()):
            picked = decl.pick(outcome.output_files)
            if picked is None:
                continue
            acc.artifacts[f"{step.step_id}:{decl.analyzer}"] = f"{prefix}{picked}"
            if picked_primary is None or decl.analyzer == "proteoform_table":
                picked_primary = picked
        if picked_primary is None:
            picked_primary = next(
                (f for f in outcome.output_files if f.lower().endswith(".tsv")), outcome.output_files[0],
            )
        acc.artifacts[step.step_id] = f"{prefix}{picked_primary}"

    def _merge_step_data(
        self,
        step: PipelineStepSpec,
        outcome: StepExecutionOutcome,
        source_dir: Path,
        acc: _StepAccumulator,
        opts: ExecuteOptions,
    ) -> None:
        acc.metrics.update(outcome.metrics)
        acc.paired_keys.update(outcome.paired_keys)
        acc.evidence.extend(outcome.evidence)
        if outcome.status != "ok" or not outcome.output_files:
            return
        spec = self._adapter.get_spec(outcome.tool_name)
        parsed = self._parsers.parse_step_outputs(
            spec,
            outcome.output_files,
            source_dir,
            explicit_ids=step.analyzer_ids,
            anchor=opts.anchor,
            context=opts.parser_context,
        )
        acc.metrics.update(parsed.metrics)
        acc.paired_keys.update(parsed.paired_keys)
        acc.evidence.extend(parsed.evidence)


def _failed_pipeline(
    acc: _StepAccumulator,
    cache_hits: int,
    t0: float,
    error: str,
    *,
    status: TrialStatus = TrialStatus.FAILED,
) -> PipelineOutcome:
    return PipelineOutcome(
        status=status,
        metrics=acc.metrics,
        artifacts=acc.artifacts,
        paired_keys=acc.paired_keys,
        evidence=tuple(acc.evidence),
        step_outcomes=tuple(acc.outcomes),
        cache_hits=cache_hits,
        elapsed_s=time.monotonic() - t0,
        error=error,
    )
