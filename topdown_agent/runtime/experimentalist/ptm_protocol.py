"""PTM dictionary loader + scenario → TopPIC protocol translator.

Experimentalist-local PTM contract, kept separate from the knowledge-base
``runtime/ptm_loader.py`` (which the chat/knowledge tools use with a different
API). The sweep's Design/Execute stages speak this ``ptm_strategy`` vocabulary;
decoupling them stops a future knowledge-base migration from clobbering it again.

ptm_strategy convention:
  - "unknown_only"           → no var-mod, num_shift = caller-provided (default 1)
  - "<scenario>_var_only"    → scenario var-mod, num_shift = 0
  - "<scenario>_hybrid"      → scenario var-mod, num_shift = scenario["num_shift_hybrid"]

The mod-file text follows TopPIC's variable-PTM file format (one row per
modifiable site), exactly 5 comma-separated fields:
  # comment lines start with '#'
  Name,Mass,Residues,Position,UnimodID
where Residues is concatenated one-letter AA codes (or '*' for all 20, which
may not be combined with Position=any) and Position is one of any/N-term/C-term.
UnimodID is an integer (-1 when unknown). See toppic mod_util.cpp::readModTxt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from topdown_agent.runtime.ptm_format import (
    format_modifications, modifications_for_sites, parse_modifications,
)

_DICT_PATH = Path(__file__).resolve().parent / "ptm_dictionary.json"


class PTMLoaderError(Exception):
    """Raised on invalid ptm_strategy or malformed dictionary."""


@dataclass(frozen=True, slots=True)
class Protocol:
    """A materialized PTM strategy ready for TopPIC CLI."""
    num_shift: int
    var_mod_lines: list[str] = field(default_factory=list)
    mod_file_text: str = ""
    scenario: str | None = None

    @property
    def variable_modifications(self) -> list[dict]:
        return parse_modifications(self.mod_file_text) if self.var_mod_lines else []


@lru_cache(maxsize=1)
def load_dictionary() -> dict:
    if not _DICT_PATH.exists():
        raise PTMLoaderError(f"dictionary not found at {_DICT_PATH}")
    with open(_DICT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _mod_lines(ptm_ids: list[str]) -> list[str]:
    d = load_dictionary()
    modifications = []
    for ptm_id in ptm_ids:
        if ptm_id not in d["atomic_ptms"]:
            raise PTMLoaderError(f"unknown PTM {ptm_id!r}")
        p = d["atomic_ptms"][ptm_id]
        modifications.extend(modifications_for_sites(p["name"], p["mass"], p["residues"],
                                                    unimod_id=int(p.get("unimod_id", -1))))
    return format_modifications(modifications).splitlines()


def _scenario_var_mod_text(scenario_key: str) -> tuple[list[str], str]:
    """Render a scenario through the shared versioned writer."""
    d = load_dictionary()
    if scenario_key not in d["scenarios"]:
        raise PTMLoaderError(f"unknown scenario: {scenario_key!r}")
    scn = d["scenarios"][scenario_key]
    lines = _mod_lines(scn["variable_ptm_ids"])
    header = f"# Variable modifications — scenario={scenario_key}\n# {scn['rationale_cn']}\n"
    return lines, header + "\n".join(lines) + "\n"


def _composed_var_mod_text(ptm_ids: list[str]) -> tuple[list[str], str]:
    """Sort composed sets so the run fingerprint does not depend on ordering."""
    ids = sorted(set(ptm_ids))
    lines = _mod_lines(ids)
    header = f"# Variable modifications — composed set: {'+'.join(ids)}\n"
    return lines, header + "\n".join(lines) + "\n"


def suggest_protocol(strategy: str, num_shift: int = 1) -> Protocol:
    """Translate a ptm_strategy symbol into an executable Protocol.

    Args:
        strategy: one of:
            - "unknown_only"            : no var-mod
            - "<scenario>_var_only"     : scenario var-mod, num_shift = 0
            - "<scenario>_hybrid"       : scenario var-mod, num_shift = scenario default
            - "<ptm_id>+<ptm_id>+..."   : an explicit set of atomic PTMs, caller's
                                          num_shift. Composition is orthogonal to
                                          the shift budget, so it does not set one.
        num_shift: used for "unknown_only" and for composed sets (default 1)
    """
    if strategy == "unknown_only":
        return Protocol(num_shift=num_shift, scenario=None)

    if not strategy.endswith(("_var_only", "_hybrid")):
        ptm_ids = [t for t in strategy.split("+") if t.strip()]
        if ptm_ids:
            lines, text = _composed_var_mod_text(ptm_ids)
            return Protocol(num_shift=num_shift, var_mod_lines=lines,
                            mod_file_text=text, scenario=None)

    if strategy.endswith("_var_only"):
        scenario_key = strategy.removesuffix("_var_only")
        lines, text = _scenario_var_mod_text(scenario_key)
        return Protocol(num_shift=0, var_mod_lines=lines, mod_file_text=text, scenario=scenario_key)

    if strategy.endswith("_hybrid"):
        scenario_key = strategy.removesuffix("_hybrid")
        lines, text = _scenario_var_mod_text(scenario_key)
        d = load_dictionary()
        ns = int(d["scenarios"][scenario_key].get("num_shift_hybrid", 1))
        return Protocol(num_shift=ns, var_mod_lines=lines, mod_file_text=text, scenario=scenario_key)

    raise PTMLoaderError(
        f"unknown ptm_strategy {strategy!r}; expected 'unknown_only' or '<scenario>_var_only|_hybrid'"
    )


__all__ = ["Protocol", "PTMLoaderError", "load_dictionary", "suggest_protocol"]
