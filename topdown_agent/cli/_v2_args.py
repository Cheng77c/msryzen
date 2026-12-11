"""Fail-closed CLI parsing for Search Harness v2 scenario overrides (--program/--pipeline/--template/--phases)."""
from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path
from typing import Any

import yaml

from topdown_agent.path_bounds import is_within, is_within_nofollow
from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist import config as exp_config
from topdown_agent.runtime.experimentalist import runner_proc
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.service import beneath_io

MAX_CLI_JSON_BYTES = 1 * 1024 * 1024
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def add_v2_start_args(parser: argparse.ArgumentParser) -> None:
    """Register Search Harness v2 scenario CLI flags on the ``start`` subparser."""
    parser.add_argument("--program", default=None, help="Search Harness v2 program name")
    parser.add_argument("--pipeline", default=None, help="v2 PipelineSpec JSON or confined JSON/YAML file")
    parser.add_argument("--template", default=None, help="v2 official template name")
    parser.add_argument("--phases", default=None, help="v2 custom phases JSON list or confined JSON/YAML file")


def has_v2_cli_overrides(args: argparse.Namespace) -> bool:
    """Return True when any v2 scenario CLI override flag was passed."""
    return any(
        getattr(args, attr, None) is not None
        for attr in ("program", "pipeline", "template", "phases")
    )


def _read_regular_beneath(anchor: Path, rel: str, *, field: str, raw_path: str) -> str:
    with beneath_io.open_root(anchor, anchor=anchor) as rfd:
        fd = beneath_io.open_file(rfd, rel, os.O_RDONLY | _O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise beneath_io.BeneathPathError(f"--{field} file is not a regular file: {raw_path!r}")
        if st.st_size > MAX_CLI_JSON_BYTES:
            raise ValueError(f"--{field} file exceeds max size ({st.st_size} > {MAX_CLI_JSON_BYTES} bytes)")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as fh:
        raw_bytes = fh.read(MAX_CLI_JSON_BYTES + 1)
    if len(raw_bytes) > MAX_CLI_JSON_BYTES:
        raise ValueError(f"--{field} file exceeds max size (> {MAX_CLI_JSON_BYTES} bytes)")
    return raw_bytes.decode("utf-8")


def _read_confined_structured_file(raw_path: str, *, field: str, anchors: tuple[Path, ...]) -> Any:
    if not raw_path or "\x00" in raw_path or ".." in Path(raw_path).parts:
        raise ValueError(f"--{field} refused unsafe path: {raw_path!r}")
    if not os.path.isabs(raw_path):
        raise ValueError(f"--{field} file path must be absolute: {raw_path!r}")
    anchor = next((a for a in anchors if is_within_nofollow(a, raw_path) and is_within(a, raw_path)), None)
    if anchor is None:
        raise exp_config.ScopedInputRefused(f"--{field} file escapes verified workspace: {raw_path!r}")
    cand = Path(raw_path)
    exp_config.validate_input_read_path(cand, field=field)
    rel = beneath_io.rel_from_path(anchor, cand)
    try:
        content = beneath_io.call_with_anchor(
            anchor, _read_regular_beneath, anchor, rel, field=field, raw_path=raw_path,
        )
    except OSError as exc:
        raise ValueError(f"cannot read --{field} file {raw_path!r}: {exc}") from exc
    try:
        return yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ValueError(f"--{field} file {raw_path!r} is not valid JSON/YAML: {exc}") from exc


def _parse_json_or_confined_file(
    raw: str, *, field: str, expect_type: type, anchors: tuple[Path, ...],
) -> Any:
    text = raw.strip()
    if not text:
        raise ValueError(f"--{field} must not be empty")
    inline_prefix = "{" if expect_type is dict else "["
    if text.startswith(inline_prefix):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"--{field} invalid JSON: {exc}") from exc
    else:
        parsed = _read_confined_structured_file(text, field=field, anchors=anchors)
    if not isinstance(parsed, expect_type):
        raise ValueError(f"--{field} must decode to a {expect_type.__name__}, got {type(parsed).__name__}")
    return parsed


def load_start_config_with_v2_overrides(
    args: argparse.Namespace,
    anchors: tuple[Path, ...],
) -> tuple[RunConfig, str | None]:
    """Load start RunConfig, applying any v2 CLI overrides fail-closed and returning merged YAML text."""
    if not has_v2_cli_overrides(args):
        with runner_proc.multi_anchor_scope(anchors):
            return RunConfig.from_yaml(args.config), None
    with runner_proc.multi_anchor_scope(anchors):
        root, rel = run_io.beneath_loc(args.config)
        loaded = yaml.safe_load(run_io.read_text_beneath(root, rel))
    if not isinstance(loaded, dict):
        raise ValueError(f"Run config root must be a dict, got {type(loaded).__name__}")
    merged = dict(loaded)
    cli_program = getattr(args, "program", None)
    cli_pipeline = getattr(args, "pipeline", None)
    cli_template = getattr(args, "template", None)
    cli_phases = getattr(args, "phases", None)
    if cli_pipeline is not None and cli_template is not None:
        raise ValueError("cannot pass both --pipeline and --template")
    if cli_program is not None and cli_phases is not None:
        raise ValueError("cannot pass both --program and --phases")
    if cli_program is not None:
        merged.pop("program", None)
        merged.pop("phases", None)
        merged["program_name"] = cli_program
    if cli_phases is not None:
        merged.pop("program", None)
        merged.pop("program_name", None)
        merged["phases"] = _parse_json_or_confined_file(
            cli_phases, field="phases", expect_type=list, anchors=anchors,
        )
    if cli_pipeline is not None:
        merged.pop("template", None)
        merged["pipeline"] = _parse_json_or_confined_file(
            cli_pipeline, field="pipeline", expect_type=dict, anchors=anchors,
        )
    if cli_template is not None:
        merged.pop("pipeline", None)
        merged["template"] = cli_template
    cfg = RunConfig.from_dict(merged)
    merged_yaml = yaml.safe_dump(merged, sort_keys=False, allow_unicode=True)
    return cfg, merged_yaml
