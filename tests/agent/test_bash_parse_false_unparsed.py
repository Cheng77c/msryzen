"""Legal bash must not land on "bash_unparsed" (reviewer machine, Comet card).

tree-sitter-bash reports a syntax error for a bare `==` / `=~` argument (`echo ==`)
although the shell accepts it; the parser retries with that token swapped for a word.
"""
from __future__ import annotations

import pytest

from topdown_agent.agent import bash_rules

COMET = (
    "cd /w/analysis/comet-probe && sed -i 's|^scan_range = .*|scan_range = 13979 14500|' "
    "probe.params && time ./comet.bin -Pprobe.params -N\"$PWD/probe\" "
    "\"../../data/day30a_1_2-C,1_01_11339.mzML\" > run.log 2>&1; echo \"rc=$?\"; "
    "tail -12 run.log; ls -la; echo ==; head -3 probe.pep.xml 2>/dev/null; "
    "grep -c '<spectrum_query ' probe.pep.xml 2>/dev/null; "
    "grep -c 'protein=\"rev_' probe.pep.xml 2>/dev/null; "
    "grep -c 'decoy=\"true\"' probe.pep.xml 2>/dev/null"
)

LEGAL = [
    COMET,
    "time ./comet.bin -Pprobe.params > run.log 2>&1",
    "grep -c '<spectrum_query ' a.xml | cat; ls && echo ok",
    "echo ==",
    "echo =~",
    "ls; echo == ; ls",
]


@pytest.mark.parametrize("cmd", LEGAL)
def test_legal_bash_is_parsed(cmd):
    verdict = bash_rules.evaluate(cmd, workspace_root="/w")
    assert verdict.commands, verdict.reason
    assert bash_rules.UNPARSEABLE not in verdict.reason


def test_comet_command_commands_are_all_seen():
    names = [c[0] if isinstance(c, (list, tuple)) else str(c) for c in
             bash_rules.evaluate(COMET, workspace_root="/w").commands]
    assert any("sed" in str(n) for n in names) and any("grep" in str(n) for n in names)


@pytest.mark.parametrize("cmd", ["echo 'abc", "echo \"== ", "ls && echo '<x ", "[[ a == ]]"])
def test_real_syntax_error_still_unparsed(cmd, monkeypatch):
    verdict = bash_rules.evaluate(cmd, workspace_root="/w")
    assert verdict.parsed is False
    assert verdict.decision == "allow"
    assert verdict.read_only is False
    assert len(verdict.commands) == 1 and verdict.commands[0].grant == ""
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    desk = bash_rules.evaluate(cmd, workspace_root="/w")
    assert not desk.commands
    assert bash_rules.UNPARSEABLE in desk.reason


def test_real_syntax_error_with_delete_literal_asks(monkeypatch):
    verdict = bash_rules.evaluate("rm -rf 'abc", workspace_root="/w")
    assert not verdict.commands
    assert bash_rules.UNPARSEABLE in verdict.reason
