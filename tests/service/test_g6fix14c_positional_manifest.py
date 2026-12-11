"""A positional contract must be complete and checkable at load time."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.user_pack import clone_pack_fixture
from topdown_agent.service import packs
from topdown_agent.service.toolpacks import ToolpackError

DEMO_SUITE = Path(__file__).parent / "_toolpack_fixtures" / "demotool" / "9.9.9"


def _manifest(data):
    data.update(
        supported_input_extensions=[".mzML", ".fasta"],
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                {"role": "database", "type": "fasta", "extensions": [".fasta"]}],
        positional_roles=["spectra", "database"],
    )


def test_positional_contract_is_loaded_in_order(tmp_path):
    spec = packs.load_suite(
        clone_pack_fixture(DEMO_SUITE, tmp_path, _manifest), origin="user", strict=False,
    )["demotool"]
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
        packs.load_suite(clone_pack_fixture(DEMO_SUITE, tmp_path, change), origin="user", strict=False)
