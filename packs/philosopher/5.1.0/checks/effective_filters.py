"""Advisory L4 facts script for philosopher-report effective FDR thresholds."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_DEFAULTS: dict[str, Any] = {
    "inference": True,
    "psm_fdr": 0.01,
    "peptide_fdr": 0.01,
    "ion_fdr": 0.01,
    "protein_fdr": 0.01,
    "sequential": False,
    "report_decoys": False,
}


def _effective_filters(params: Mapping[str, Any]) -> dict[str, Any]:
    def val(name: str) -> Any:
        raw = params.get(name)
        return _DEFAULTS[name] if raw is None else raw

    inference = bool(val("inference"))
    out: dict[str, Any] = {
        "psm_fdr": float(val("psm_fdr")),
        "peptide_fdr": float(val("peptide_fdr")),
        "ion_fdr": float(val("ion_fdr")),
        "protein_fdr": float(val("protein_fdr")) if inference else None,
        "sequential": bool(val("sequential")) and inference,
        "report_decoys": bool(val("report_decoys")),
    }
    note = (
        f"psm.tsv holds the PSMs that pass the PSM, peptide and ion thresholds ({out['psm_fdr']}, "
        f"{out['peptide_fdr']}, {out['ion_fdr']}) all at once"
        + (f", and the protein one ({out['protein_fdr']})" if out["protein_fdr"] is not None else "")
        + " (and the PSM/protein synchronisation), not the count at psm_fdr alone: loosening psm_fdr "
        "changes nothing while the peptide, ion or protein threshold is tighter"
    )
    if out["report_decoys"]:
        note += (
            "; report_decoys only prints decoys that survive that filtering, so psm.tsv "
            "may still hold no decoy rows (Philosopher drops decoy PSMs whose peptide or "
            "protein did not pass)"
        )
    out["note"] = note
    return out


def main(cli_args: list[str] | None = None) -> int:
    """Compute effective filter facts when a run log is present."""
    parser = argparse.ArgumentParser(description="Philosopher report effective filters L4 facts")
    parser.add_argument("--context", default=None, help="Path to L4 context JSON")
    ns = parser.parse_args(cli_args)
    raw = Path(ns.context).read_text(encoding="utf-8") if ns.context else sys.stdin.read()
    ctx = json.loads(raw)
    if ctx.get("log_file") is None:
        print(json.dumps({"status": "passed", "reason": "no log file provided", "facts": {}}))
        return 0
    params = ctx.get("params") if isinstance(ctx.get("params"), Mapping) else {}
    facts = {"effective_filters": _effective_filters(params)}
    print(json.dumps({"status": "passed", "reason": "computed effective filter thresholds", "facts": facts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
