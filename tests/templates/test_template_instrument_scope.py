"""L2-F2: BU search templates say which instrument and acquisition they fit, and when not to use them.

In e2 the model repeatedly picked fp-stellar-dda (Stellar ion-trap, 0.3 Da fragment tolerance) for Orbitrap data
because the description held only migration boilerplate. The description now leads with the instrument and the
acquisition mode, and that lead must survive the compact row find_tools(op="templates") shows the model.
Only descriptions change; steps, edges and metadata are pinned by hash.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from topdown_agent.agent.tools.find_tools import _compact_template

DIR = Path(__file__).resolve().parents[2] / "templates/official/migrated"

# sha256 of json.dumps([steps, edges, metadata], sort_keys=True) at base ad14f7f60.
WIRING = {
    "fp-basic-search": "100d149b5fae8dcde8f310a393da76aa34d2879ac686dd978558f78788937392",
    "fp-stellar-dda": "fd598803342b6edd82fdbf438505bba3479ed4957bcf5555d18dfc5fd1bb8f18",
    "fp-stellar-gpfdia": "b1f8db0e31a7b1cf61a238fa32c138d651613eba0c99c3c3cc36b7e768fa1b5e",
}
# (words that must be in the compact row the model sees)
MODEL_VIEW = {
    "fp-basic-search": ("Orbitrap", "high-res", "not for", "Stellar"),
    "fp-stellar-dda": ("Stellar", "ion-trap", "0.3 Da", "not for", "Orbitrap", "fp-basic-search"),
    "fp-stellar-gpfdia": ("Stellar", "GPF-DIA", "not for", "fp-basic-search"),
}


def _load(name: str) -> dict:
    return yaml.safe_load((DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(WIRING))
def test_compact_row_shows_instrument_and_when_not_to_use(name):
    doc = _load(name)
    row = _compact_template({**doc, "raw_types": doc["metadata"]["raw_types"]})
    for word in MODEL_VIEW[name]:
        assert word in row["description"], (word, row["description"])
    # the database requirement the census test demands still reaches the model
    assert "target FASTA" in row["description"]


@pytest.mark.parametrize("name", sorted(WIRING))
def test_description_has_chinese_summary_for_users(name):
    assert re.search(r"[一-鿿]{4,}", _load(name)["description"])


def test_stellar_dda_states_its_applicability():
    desc = _load("fp-stellar-dda")["description"]
    assert desc.index("Stellar") < desc.index("Migrated")
    assert "Orbitrap" in desc and "fp-basic-search" in desc


@pytest.mark.parametrize("name", sorted(WIRING))
def test_steps_edges_metadata_unchanged(name):
    d = _load(name)
    digest = hashlib.sha256(
        json.dumps([d["steps"], d["edges"], d["metadata"]], sort_keys=True).encode()).hexdigest()
    assert digest == WIRING[name]
