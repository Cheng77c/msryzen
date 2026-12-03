"""R1-AGENT9 fix1: the file keys extra_params is checked against are the shipped template's."""
from __future__ import annotations

import re
from pathlib import Path

from topdown_agent.runtime import extra_keys
from topdown_agent.service.specs import TOOL_SPECS

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "fixtures" / "closed_fragger.params"


_SPEC = TOOL_SPECS["msfragger-closed"]
_FILE_KEYS = extra_keys.file_keys(_SPEC)
_PROGRAM_KEYS = set(_SPEC.escape_hatches[0].program_keys)


def _template_keys() -> set[str]:
    """Every key of the template, the commented-out ones (``# variable_mod_10 = ...``) included."""
    return {m.group(1) for l in TEMPLATE.read_text(encoding="utf-8").splitlines()
            if (m := re.match(r"\s*#?\s*([A-Za-z0-9_.]+)\s*=", l))}


def test_the_msfragger_key_table_is_the_shipped_template_keys_and_the_4_4_extras() -> None:
    assert set(_FILE_KEYS) == _template_keys() | _PROGRAM_KEYS
    assert {"variable_mod_10", "variable_mod_16"} <= _template_keys()       # commented out in the template
    assert not _PROGRAM_KEYS & _template_keys()              # the extras are only what it lacks


def test_every_key_the_builder_renders_is_in_the_table(tmp_path) -> None:
    from tests.runtime import _tool_render as tr
    rendered: set[str] = set()
    for profile in tr.PROFILES["msfragger-closed"]:
        rendered |= set(tr.file_keys(tr.render(
            "msfragger-closed", {**tr.defaults_of("msfragger-closed"), **profile}, tmp_path)))
    assert rendered and rendered <= set(_FILE_KEYS), \
        sorted(rendered - set(_FILE_KEYS))
