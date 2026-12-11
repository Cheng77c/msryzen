"""Per-suite tests split from tests/runtime/test_samples_aggregate_fix1.py."""
from __future__ import annotations

from tests.runtime.test_samples_aggregate import (  # noqa: F401  reason: pytest fixtures and helpers imported by name
    FASTA,
    PLEXES,
    TH,
    TMT,
    Rig,
    _files,
    _row,
    _set,
    store,
)
from topdown_agent.runtime import sample_derive as sd


def test_rule_tmtintegrator_gets_an_annotation_file_unless_one_is_set(tmp_path):
    got = sd.derive("tmtintegrator", {}, _set(TMT, PLEXES), tmp_path)
    (first, *_), = [list(got.files)]
    assert got.params == {"annotation_file": str(first)}
    assert sd.derive("tmtintegrator", {"annotation_file": "/my.txt"}, _set(TMT, PLEXES), tmp_path).params == {}
    # the group names do not matter to it: custom groups leave it alone
    assert "annotation_file" in sd.derive("tmtintegrator", {}, _set(TMT, PLEXES), tmp_path, custom_groups=True).params
