"""L4 artifact check messages may name the matched files with ``{files}``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import packs
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks.models import CheckStatus
from topdown_agent.service.toolpacks import ToolpackError

_SUITE = {
    "pack_schema": 1, "id": "l4-msg-suite", "version": "1.0.0", "pack_rev": 1,
    "license": {"spdx": "MIT", "redistributable": True},
    "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
    "requires_types": ["_formats>=1"],
}


def _meta(checks: list[Any]) -> dict[str, Any]:
    return {
        "id": "l4-msg-tool", "label": "L4 Message Demo", "summary": "Synthetic tool for L4 message tests",
        "family": ["convert"], "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.xml", "type": "file", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "min": 1}],
        "run": {"form": "command", "kind": "argv", "argv": {
            "param_style": "gnu", "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
            "output": {"name": "out.xml"}}},
        "checks": checks,
    }


def _build(tmp_path: Path, checks: list[Any], check_files: dict[str, str] | None = None) -> Any:
    suite_dir = tmp_path / "packs" / "l4-msg-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / "l4-msg-tool"
    tool_dir.mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_SUITE), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(_meta(checks), sort_keys=False), encoding="utf-8")
    for rel, body in (check_files or {}).items():
        (suite_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (suite_dir / rel).write_text(body, encoding="utf-8")
    return packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64",
                            packs_root=tmp_path / "packs")["l4-msg-tool"]


def _scored(tmp_path: Path, spec: Any, names: list[str]) -> l4.L4CheckResult:
    out = tmp_path / "out"
    out.mkdir()
    files = []
    for name in names:
        (out / name).write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
        files.append(str(out / name))
    return l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out, output_files=tuple(files))).results[0]


_SCORED = {"id": "scored", "kind": "artifact", "glob": "*.pep.xml", "scope": "any",
           "require_contains": "<peptideprophet_result",
           "message": "scored no PSMs (none in {files}); rescore it"}


def test_files_placeholder_names_every_matched_artifact_in_output_order(tmp_path: Path) -> None:
    res = _scored(tmp_path, _build(tmp_path, [_SCORED]), ["b.pep.xml", "a.pep.xml"])
    assert res.status is CheckStatus.FAILED
    assert res.reason == "scored no PSMs (none in b.pep.xml, a.pep.xml); rescore it"


def test_files_placeholder_truncates_long_lists(tmp_path: Path) -> None:
    names = [f"r{i}.pep.xml" for i in range(7)]
    res = _scored(tmp_path, _build(tmp_path, [_SCORED]), names)
    assert res.reason == ("scored no PSMs (none in r0.pep.xml, r1.pep.xml, r2.pep.xml, r3.pep.xml, "
                          "r4.pep.xml and 2 more); rescore it")


def test_escaped_braces_render_literally(tmp_path: Path) -> None:
    check = {**_SCORED, "message": "{{files}} {files}"}
    res = _scored(tmp_path, _build(tmp_path, [check]), ["a.pep.xml"])
    assert res.reason == "{files} a.pep.xml"


@pytest.mark.parametrize("message", ["bad {tool}", "bad {files:>5}", "unbalanced {"])
def test_unknown_or_unsafe_placeholders_are_refused_at_load(tmp_path: Path, message: str) -> None:
    with pytest.raises(ToolpackError, match=r"checks\.0\.message"):
        _build(tmp_path, [{**_SCORED, "message": message}])


def test_placeholders_in_a_check_file_are_refused_when_it_is_read(tmp_path: Path) -> None:
    bad_body = yaml.safe_dump({**_SCORED, "message": "bad {nope}"})
    with pytest.raises(ToolpackError, match=r"unknown placeholder '\{nope\}'"):
        _build(tmp_path / "load", [{"file": "checks/scored.yml"}], {"checks/scored.yml": bad_body})
    ok_body = yaml.safe_dump(_SCORED)
    spec = _build(tmp_path / "rt", [{"file": "checks/scored.yml"}], {"checks/scored.yml": ok_body})
    (spec.pack.suite_dir / "checks" / "scored.yml").write_text(bad_body, encoding="utf-8")
    res = _scored(tmp_path, spec, ["a.pep.xml"])
    assert res.status is CheckStatus.FAILED
    assert "unknown placeholder '{nope}'" in res.reason


def test_control_characters_in_file_names_are_escaped(tmp_path: Path) -> None:
    res = _scored(tmp_path, _build(tmp_path, [_SCORED]), ["a\nb.pep.xml", "c\x1b.pep.xml"])
    assert "\n" not in res.reason and "\x1b" not in res.reason
    assert res.reason == r"scored no PSMs (none in a\nb.pep.xml, c\x1b.pep.xml); rescore it"


def test_files_placeholder_names_only_failing_artifacts_when_some_pass(tmp_path: Path) -> None:
    check = {
        "id": "closed",
        "kind": "artifact",
        "glob": "*.xml",
        "require_contains": "</done>",
        "message": "truncated: {files}",
    }
    spec = _build(tmp_path, [check])
    out = tmp_path / "out"
    out.mkdir()
    files: list[str] = []
    for idx in range(6):
        good = out / f"ok{idx}.xml"
        good.write_text("<done></done>\n", encoding="utf-8")
        files.append(str(good))
    bad = out / "bad.xml"
    bad.write_text("<done>cut", encoding="utf-8")
    files.append(str(bad))
    res = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out, output_files=tuple(files))).results[0]
    assert res.status is CheckStatus.FAILED
    assert res.reason == "truncated: bad.xml"
