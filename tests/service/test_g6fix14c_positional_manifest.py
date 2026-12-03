"""A positional contract must be complete and checkable at load time."""
from __future__ import annotations

import pytest

from tests.service._toolyaml import load_pack
from tests.service.test_toolpacks_loader import _clone
from topdown_agent.service.toolpacks import ToolpackError


def _manifest(data):
    data.update(
        supported_input_extensions=[".mzML", ".fasta"],
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                {"role": "database", "type": "fasta", "extensions": [".fasta"]}],
        positional_roles=["spectra", "database"],
    )


def test_positional_contract_is_loaded_in_order(tmp_path):
    _, spec, _ = load_pack(_clone(tmp_path, _manifest))
    assert spec.positional_roles == ("spectra", "database")


@pytest.mark.parametrize("bad", ["unknown", "no_suffix", "duplicate", "unlisted", "optional_first", "string"])
def test_incomplete_positional_contract_is_refused(tmp_path, bad):
    def change(data):
        _manifest(data)
        if bad == "unknown":
            data["positional_roles"] = ["spectra", "unknown"]
        elif bad == "no_suffix":
            data["inputs"][0]["extensions"] = []
        elif bad == "duplicate":
            data["positional_roles"] = ["spectra", "spectra", "database"]
        elif bad == "unlisted":
            data["positional_roles"] = ["spectra"]
        elif bad == "optional_first":
            data["inputs"][0]["required"] = False
        else:
            data["positional_roles"] = "spectra"

    with pytest.raises(ToolpackError, match="positional"):
        load_pack(_clone(tmp_path, change))
