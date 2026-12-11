"""A section naming a param the tool does not declare fails the load (L2b §2 K2; review P2-1)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.user_pack import clone_pack_fixture
from topdown_agent.service import packs
from topdown_agent.service.toolpacks import ToolpackError

DEMO_SUITE = Path(__file__).parent / "_toolpack_fixtures" / "demotool" / "9.9.9"


def _pack(tmp_path: Path, mutate) -> Path:
    return clone_pack_fixture(DEMO_SUITE, tmp_path / "packs", mutate)


_TYPOS = [
    ("samples.param", lambda d: d.update(samples={"derives": "experiments", "param": "nope"})),
    ("samples.when", lambda d: d.update(samples={"derives": "by_group", "param": "label", "when": "nope"})),
    ("modifications.limit_param", lambda d: d.update(modifications={"params": ["mode"], "limit_param": "nope"})),
    ("modifications.definitions", lambda d: d.update(modifications={
        "params": ["mode"], "definitions": [{"param": "nope", "as": "entries"}]})),
    ("modifications.files", lambda d: d.update(modifications={"params": ["mode"], "files": ["nope"]})),
    ("escape_hatch.not_keys", lambda d: d["extra"].update(not_keys=["nope"])),
    ("escape_hatch.aliases", lambda d: d["extra"].update(aliases={"-x": "nope"})),
    ("escape_hatch.conflict_patterns", lambda d: d["extra"].update(conflict_patterns=["["])),
]


@pytest.mark.parametrize("field, mutate", _TYPOS, ids=[t[0] for t in _TYPOS])
def test_a_reference_to_an_undeclared_param_is_refused(tmp_path, field, mutate):
    with pytest.raises(ToolpackError, match=field.replace(".", r"\.")):
        packs.load_suite(_pack(tmp_path, mutate), origin="user", strict=False)


def test_the_same_sections_naming_declared_params_load(tmp_path):
    def mutate(d: dict) -> None:
        d.update(samples={"derives": "by_group", "param": "label", "when": "mode"},
                 modifications={"params": ["mode"], "limit_param": "threads",
                                "definitions": [{"param": "label", "as": "entries"}]})
        d["extra"].update(aliases={"-t": "threads"}, value_options=["-t"], conflict_patterns=["^x_\\d$"])
    spec = packs.load_suite(_pack(tmp_path, mutate), origin="user", strict=False)["demotool"]
    assert spec.samples.param == "label" and spec.modifications.limit_param == "threads"
