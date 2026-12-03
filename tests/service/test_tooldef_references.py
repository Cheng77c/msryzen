"""A section naming a param the tool does not declare fails the load (L2b §2 K2; review P2-1)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import tooldefs
from topdown_agent.service.toolpacks import ToolpackError

DEMO = Path(__file__).parent / "_toolpack_fixtures" / "demotool"


def _pack(tmp_path: Path, mutate) -> Path:
    dst = tmp_path / "demotool"
    shutil.copytree(DEMO, dst)
    f = dst / "tool.yaml"
    data = yaml.safe_load(f.read_text())
    mutate(data)
    f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return dst


_TYPOS = [
    ("samples.param", lambda d: d.update(samples={"derives": "experiments", "param": "nope"})),
    ("samples.when", lambda d: d.update(samples={"derives": "by_group", "param": "label", "when": "nope"})),
    ("modifications.limit_param", lambda d: d.update(modifications={"params": ["mode"], "limit_param": "nope"})),
    ("modifications.definitions", lambda d: d.update(modifications={
        "params": ["mode"], "definitions": [{"param": "nope", "as": "entries"}]})),
    ("modifications.files", lambda d: d.update(modifications={"params": ["mode"], "files": ["nope"]})),
    ("escape_hatch.not_keys", lambda d: d["escape_hatch"].update(not_keys=["nope"])),
    ("escape_hatch.aliases", lambda d: d["escape_hatch"].update(aliases={"-x": "nope"})),
    ("escape_hatch.conflict_patterns", lambda d: d["escape_hatch"].update(conflict_patterns=["["])),
]


@pytest.mark.parametrize("field, mutate", _TYPOS, ids=[t[0] for t in _TYPOS])
def test_a_reference_to_an_undeclared_param_is_refused(tmp_path, field, mutate):
    with pytest.raises(ToolpackError, match=field.replace(".", r"\.")):
        tooldefs.load(_pack(tmp_path, mutate), origin="user", strict=False)


def test_the_same_sections_naming_declared_params_load(tmp_path):
    def mutate(d: dict) -> None:
        d.update(samples={"derives": "by_group", "param": "label", "when": "mode"},
                 modifications={"params": ["mode"], "limit_param": "threads",
                                "definitions": [{"param": "label", "as": "entries"}]})
        d["escape_hatch"].update(aliases={"-t": "threads"}, conflict_patterns=["^x_\\d$"])
    spec = tooldefs.load(_pack(tmp_path, mutate), origin="user", strict=False)
    assert spec.samples.param == "label" and spec.modifications.limit_param == "threads"
