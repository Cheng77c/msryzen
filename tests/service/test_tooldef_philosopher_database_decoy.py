"""Execution-time fallback checks preventing philosopher-database from double-adding decoys."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.hookkit import fasta_has_decoys
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize(
    ("headers", "expected_tokens"),
    [
        ([">P1", ">P2", ">rev_P1", ">rev_P2"], ("rev_", "2/4", "50.0%")),
        ([">P1", ">DECOY_P1"], ("DECOY_", "1/2", "50.0%")),
        ([">P1", ">P2", ">rev_P1", ">decoy_P2"], ("rev_", "decoy_", "2/4", "50.0%")),
    ],
)
def test_philosopher_database_rejects_fasta_with_existing_decoys(
    tmp_path: Path, headers: list[str], expected_tokens: tuple[str, ...]
) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text("".join(f"{h}\nMKVLAAG\n" for h in headers), encoding="utf-8")
    spec = TOOL_SPECS["philosopher-database"]
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (fa,), {"decoy_prefix": "rev_", "add_contam": True})
    msg = str(exc_info.value)
    for tok in expected_tokens:
        assert tok in msg, msg
    assert "next_step" in msg and "add_contam" in msg


def test_philosopher_database_allows_target_only_and_unreadable_fasta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = TOOL_SPECS["philosopher-database"]
    clean = tmp_path / "target.fasta"
    clean.write_text(">sp|P1|A\nMKVLAAG\n>sp|P2|B\nMSTNPKP\n", encoding="utf-8")
    checks.validate_inputs(spec, (clean,), {"decoy_prefix": "rev_", "add_contam": True})

    unreadable = tmp_path / "unreadable.fasta"
    unreadable.write_text(">P1\nMKV\n", encoding="utf-8")
    from topdown_agent.service import beneath_io

    real_open = beneath_io.open_file

    def deny_open(root, rel, *args, **kwargs):
        if Path(rel).name == unreadable.name:
            raise OSError("transient read error")
        return real_open(root, rel, *args, **kwargs)

    monkeypatch.setattr(beneath_io, "open_file", deny_open)
    # Unlike legacy fasta_has_decoys (which returned True on OSError), unreadable must not falsely reject.
    assert fasta_has_decoys(unreadable, "rev_") is True
    checks.validate_inputs(spec, (unreadable,), {"decoy_prefix": "rev_"})
