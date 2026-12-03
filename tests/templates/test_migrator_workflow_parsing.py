"""FragPipe `.workflow` files are Java Properties files.

That means `=` and `:` inside a *value* are backslash-escaped, and lines use
CRLF. `parse_workflow()` used to split on the first `=` and hand the raw value
on, so escapes leaked downstream — see
docs/fragpipe/TEMPLATE-MIGRATION-AUDIT.md §4.4.

The visible damage was on `ptmprophet.cmdline`, which FragPipe writes as

    NOSTACK KEEPOLD STATIC FRAGPPMTOL\\=10 EM\\=1 NIONS\\=b STY\\:79.966331,M\\:15.9949 MINPROB\\=0.5

Un-unescaped, every `KEY\\=VALUE` token parses under the key `KEY\\`, so all of
PTMProphet's settings silently fell back to defaults, and the modification list
reached the tool with literal backslashes in it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows", REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def test_escaped_separators_are_unescaped(tmp_path: Path):
    wf = tmp_path / "x.workflow"
    wf.write_bytes(b"a.b=lhs\\=rhs\r\nc.d=key\\:value\r\n")
    cfg = migrator.parse_workflow(wf)
    assert cfg["a.b"] == "lhs=rhs"
    assert cfg["c.d"] == "key:value"


def test_ptmprophet_settings_survive_property_escaping(tmp_path: Path):
    """`override-defaults=true` is the only mode where `cmdline` is read at all.

    FragPipe reads that string only when the "override defaults" box is ticked
    (PtmProphetPanel.getCmdLineOpts); every official workflow leaves it false and
    gets a line derived from MSFragger's mods instead — see
    test_ptmprophet_matches_captured_runs.py. This test is about the property
    escaping, so it opts into the branch that still consumes the string.
    """
    wf = tmp_path / "x.workflow"
    wf.write_bytes(
        b"ptmprophet.override-defaults=true\r\n"
        b"ptmprophet.cmdline=NOSTACK KEEPOLD STATIC FRAGPPMTOL\\=15 EM\\=2 "
        b"NIONS\\=by STY\\:79.966331,M\\:15.9949 MINPROB\\=0.7\r\n"
    )
    params = migrator.map_ptmprophet(migrator.parse_workflow(wf))
    assert params["fragppmtol"] == 15.0
    assert params["em"] == 2
    assert params["nions"] == "by"
    assert params["minprob"] == 0.7
    assert params["mods"] == "STY:79.966331,M:15.9949"
    assert "extra_cmdline" not in params
