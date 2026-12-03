"""DEC-337 conversion state names and owner-based recovery."""
import json
import re
import subprocess
import sys

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion


def test_new_state_uses_random_suffix_and_owner_recovery(tmp_path):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output)
    state = conversion.state_dir(output)
    assert re.fullmatch(re.escape(output.name) + r"\.conversion-[0-9a-f]{32}", state.name)
    owner = json.loads((state / "owner.json").read_text())
    assert owner["directory"] == str(state) and owner["output"] == str(output)
    command = [sys.executable, "-c", (
        "import pathlib,sys; from topdown_agent.service import library_conversion as c; "
        "print(c.checked_state(pathlib.Path(sys.argv[1]), source=pathlib.Path(sys.argv[2])))"
    ), str(output), str(source)]
    recovered = subprocess.run(command, capture_output=True, text=True, check=True)
    assert recovered.stdout.strip() == str(state)
    assert conversion.convert_library(source, output, resume=True)["verified"]


def test_interrupted_conversion_recovers_the_same_random_state(tmp_path):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    def interrupt(_):
        raise RuntimeError("neutral interruption")
    with pytest.raises(RuntimeError, match="neutral interruption"):
        conversion.convert_library(source, output, on_progress=interrupt)
    state = conversion.state_dir(output)
    assert state.name.startswith(output.name + ".conversion-")
    assert conversion.convert_library(source, output, resume=True)["output_rows"] == 2
    assert conversion.state_dir(output) == state
