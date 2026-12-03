"""R1-AGENT2 AB-9：fixed_mods / extra_params 与 tmt_label_mass、C 固定修饰写出同一个键时，
fragger.params 里每个键只能出现一次（d1-tmt-minchannel r1：三次重试都带着重复的 add_K_lysine）。"""
from __future__ import annotations

from collections import Counter

import pytest

from topdown_agent.service.tooldefs import hooks_module


def _render(**p) -> str:
    return hooks_module("msfragger-closed")._render_msfragger_closed_params(p, "/db.fas", 4)


def _keys(text: str) -> Counter:
    return Counter(ln.split("=", 1)[0].strip() for ln in text.splitlines() if "=" in ln)


def _dups(text: str) -> list[str]:
    return sorted(k for k, n in _keys(text).items() if n > 1)


@pytest.mark.parametrize("params", [
    {"tmt_label_mass": 229.16293, "fixed_mods": "add_K_lysine = 304.20715"},
    {"tmt_label_mass": 304.20715, "fixed_mods": "add_K_lysine = 304.20715; add_Nterm_peptide = 304.20715"},
    {"tmt_label_mass": 304.20715, "fixed_mods": "add_K_lysine = 304.20715",
     "extra_params": "add_K_lysine = 304.20715"},
    {"fixed_mods": "add_C_cysteine = 58.0"},                      # against the default Cys toggle
    {"tmt_label_mass": 229.16293, "extra_params": "add_Nterm_peptide = 1.0\nadd_Nterm_peptide = 2.0"},
])
def test_no_key_is_written_twice(params) -> None:
    assert _dups(_render(**params)) == []


def test_the_explicit_fixed_mod_wins_over_the_label_shortcut() -> None:
    text = _render(tmt_label_mass=229.16293, fixed_mods="add_K_lysine = 304.20715")
    assert "add_K_lysine = 304.20715" in text and "add_K_lysine = 229.16293" not in text
    assert "add_Nterm_peptide = 229.16293" in text            # the part not overridden stays


def test_the_checker_itself_catches_a_duplicate() -> None:
    """⑰：判据先对一份人为造的重复文本报红。"""
    assert _dups("add_K_lysine = 1\nadd_K_lysine = 2\nfoo = 3\n") == ["add_K_lysine"]
