"""Hooks of the builtin tool labelquant (see tool.yaml `hooks:`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import philosopher_milestone as _philosopher_milestone
from topdown_agent.service.hookkit import validate_quant_inputs as _validate_quant_inputs
from topdown_agent.service.models import InputError, ToolProgress


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    return _philosopher_milestone("labelquant", (
        "quantification", "Indexing PSM information", "Reading spectra",
        "Processing", "Calculating", "Creating reports", "Done",
    ), line, elapsed)


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    _validate_quant_inputs("labelquant", inputs)
    annot = str(params.get("annotation_file") or "").strip()
    if annot and not Path(annot).exists():
        raise InputError(f"labelquant annotation file does not exist: {annot}")
