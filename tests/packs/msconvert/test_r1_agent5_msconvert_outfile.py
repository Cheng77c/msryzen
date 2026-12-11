"""msconvert names an mzML's output after its own source name, so copies collide (R1-AGENT5).

Measured on A100 (ProteoWizard under wine): converting sampleA.mzML wrote
`_20170612_..._sample04.mzML`; the same call with `--outfile sampleA.mzML` wrote
sampleA.mzML. In tpl-lfq-v2 (sampleB is a copy of sampleA) the two convert nodes
wrote the same name and the search refused them (INPUT_NAME_CLASH); the agent
could not fix it with parameters. One mzML/mzXML to mzML/mzXML now gets the input's name.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS

OUT = Path("/out")


def _outfile(cmd: list[str]) -> str | None:
    return cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else None


@pytest.mark.parametrize("name,params,expected", [
    ("sampleA.mzML", {}, "sampleA.mzML"),
    ("sampleA.mzML", {"output_format": "mzML"}, "sampleA.mzML"),
    ("run 1.mzXML", {"output_format": "mzXML"}, "run 1.mzXML"),
    ("a.b.mzML", {}, "a.b.mzML"),
    ("S.MZML", {}, "S.mzML"),
    ("sampleA.mzML", {"outfile": "mine.mzML"}, "mine.mzML"),         # the user's own name wins
    # left as before
    ("sampleA.raw", {}, None),
    ("sampleA.mzML", {"output_format": "mgf"}, None),
    ("sampleA.mzML", {"merge": True}, None),
    ("sampleA.mzML", {"gzip": True}, None),
    ("sampleA.mzML", {"extension": "mgf"}, None),
    ("sampleA.mzML", {"filelist": "/l.txt"}, None),
    ("样品1.mzML", {}, None),                                          # not passed in argv
])
def test_outfile_for_one_open_format_input(name, params, expected):
    cmd = TOOL_SPECS["msconvert"].build_command({"binary_path": "msconvert", **params}, (Path("/in") / name,), OUT)
    assert _outfile(cmd) == expected


def test_several_inputs_in_one_node_get_none():
    ins = (Path("/in/a.mzML"), Path("/in/b.mzML"))
    assert _outfile(TOOL_SPECS["msconvert"].build_command({"binary_path": "msconvert"}, ins, OUT)) is None


def test_two_copies_no_longer_share_an_output_name():
    names = {_outfile(TOOL_SPECS["msconvert"].build_command({"binary_path": "msconvert"}, (Path("/in") / n,), OUT))
             for n in ("sampleA.mzML", "sampleB.mzML")}
    assert names == {"sampleA.mzML", "sampleB.mzML"}
