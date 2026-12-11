"""Per-suite tests split from tests/service/test_input_protection.py."""
from __future__ import annotations

import os

import pytest

from tests.service.test_input_protection import _file
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def test_diann_temp_defaults_into_the_node_dir_and_refuses_one_elsewhere(tmp_path):
    """--temp is fixed to the node directory."""
    raw = _file(tmp_path / "in" / "s.mzML", "x")
    lib = _file(tmp_path / "in" / "library.tsv", "x")
    out = tmp_path / "diann"
    out.mkdir()
    base = {"library_path": str(lib), "binary_path": "diann"}
    argv = TOOL_SPECS["diann"].build_command(dict(base), (raw,), out)
    assert argv[argv.index("--temp") + 1].startswith(str(out) + os.sep)
    with pytest.raises(InputError):
        TOOL_SPECS["diann"].build_command({**base, "temp_dir": "/somewhere/else"}, (raw,), out)
