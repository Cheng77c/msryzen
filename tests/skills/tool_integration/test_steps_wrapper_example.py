"""Acceptance and smoke tests for declarative steps + scripts/ wrapper example in SUBAGENT.md (L5S-F8)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import registry, toolsandbox, user_packs
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.service import ToolService

ROOT = Path(__file__).resolve().parents[3]
SKILL_DIR = ROOT / "topdown_agent" / "skills" / "tool-integration"
SUBAGENT_MD = SKILL_DIR / "SUBAGENT.md"
LINT_SCRIPT = SKILL_DIR / "scripts" / "lint_pack.py"

_SECTION_HEADING = "### `steps` + `scripts/` 包装示例（保表头、范围参数）"
_FENCE_RE = re.compile(r"```(?:yaml|python)\n(.*?)```", re.DOTALL)


def _extract_example_section() -> str:
    text = SUBAGENT_MD.read_text(encoding="utf-8")
    assert _SECTION_HEADING in text, "SUBAGENT.md missing steps + scripts/ wrapper example section"
    tail = text.split(_SECTION_HEADING, 1)[1]
    next_h2 = re.search(r"^##\s+", tail, re.MULTILINE)
    return tail[: next_h2.start()] if next_h2 else tail


def _materialize_sort_pack(root: Path, *, name: str = "sort-table") -> Path:
    section = _extract_example_section()
    assert "<w>.py" in section and "sort_table.py" in section
    blocks = _FENCE_RE.findall(section)
    assert len(blocks) == 5, (
        f"expected 5 code blocks (1 suite.yml, 2 meta.yml, 1 python wrapper, 1 example.yaml), got {len(blocks)}"
    )

    suite_yaml = blocks[0]
    meta_yaml = "\n".join(blocks[1:3]).replace("<w>.py", "sort_table.py")
    wrapper_py = blocks[3]
    example_yaml = blocks[4]

    suite_dir = root / ".msryzen" / "toolpacks" / name / "1.0"
    tool_dir = suite_dir / "tools" / name
    (tool_dir / "scripts").mkdir(parents=True)
    (tool_dir / "example").mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(suite_yaml, encoding="utf-8")
    (tool_dir / "meta.yml").write_text(meta_yaml, encoding="utf-8")
    (tool_dir / "scripts" / "sort_table.py").write_text(wrapper_py, encoding="utf-8")
    (tool_dir / "example" / "example.yaml").write_text(example_yaml, encoding="utf-8")
    (tool_dir / "example" / "in.tsv").write_text(
        "item\tval\nzeta\t10\nalpha\t2\nbeta\t100\n",
        encoding="utf-8",
    )
    return suite_dir


def test_subagent_documents_steps_wrapper_for_ranges_and_header() -> None:
    """SUBAGENT.md explains parameter interpolation / header limits and the python3 + steps pattern."""
    section = _extract_example_section()
    for marker in ("steps.args", "python3", "run.kind: steps", "scripts/", "flag:", "switch:", "--help"):
        assert marker in section, marker


def test_steps_wrapper_example_passes_strict_loader_inspect_and_lint(tmp_path: Path) -> None:
    """Materialized example from SUBAGENT.md passes packs.load_suite, user_packs.inspect, and lint_pack."""
    pack_dir = _materialize_sort_pack(tmp_path / "ws")

    spec = pack_loader.load_suite(pack_dir, origin="workspace", strict=True)["sort-table"]
    assert spec.name == "sort-table"

    ins = user_packs.inspect(str(pack_dir), registry.default_locator, root=tmp_path / "reg")
    assert ins.report["ok"] is True, ins.report
    assert ins.report["errors"] == []
    assert ins.report["availability"]["available"] is True
    assert ins.report["availability"]["verified"] is True

    # Give lint a probe folder so no PROBE_FILES_NOT_FOUND warning appears.
    probe = pack_dir.parent.parent.parent / "integrations" / pack_dir.parent.name
    probe.mkdir(parents=True)
    (probe / "help.txt").write_text("sort_table: an unrelated help text\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(LINT_SCRIPT), str(pack_dir)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lint_payload = json.loads(proc.stdout)
    assert lint_payload["data"]["warnings"] == []

    help_proc = subprocess.run(
        [sys.executable, str(pack_dir / "tools" / "sort-table" / "scripts" / "sort_table.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--column" in help_proc.stdout and "--numeric" in help_proc.stdout


@pytest.mark.skipif(
    not toolsandbox.available() or not Path("/usr/bin/sort").exists(),
    reason="bubblewrap or /usr/bin/sort unavailable",
)
@pytest.mark.asyncio
async def test_steps_wrapper_example_smoke_preserves_header_and_sorts_numerically(tmp_path: Path) -> None:
    """Smoke run preserves header row 1 and sorts column 2 numerically inside the tool sandbox."""
    ws = tmp_path / "ws"
    pack_dir = _materialize_sort_pack(ws)
    ins = user_packs.inspect(str(pack_dir), registry.default_locator, root=tmp_path / "reg")
    assert ins.spec is not None and ins.report["ok"] is True, ins.report

    smoke_res = await user_packs.smoke(ins.spec, str(pack_dir), ToolService())
    assert smoke_res.ok is True, smoke_res.reasons
    assert smoke_res.facts["products"][0]["data_rows"] == 3

    out_num = tmp_path / "out_num"
    out_num.mkdir()
    in_tsv = str(pack_dir / "tools" / "sort-table" / "example" / "in.tsv")
    handle = await ToolService().submit(
        "sort-table",
        [InputSpec(path=in_tsv, input_type=InputType.PRIMARY, name="in")],
        str(out_num),
        {"column": 2, "numeric": True},
        workspace=ws,
    )
    res = await handle.wait()
    assert res.status == "completed", res
    assert Path(res.output_files[0]).read_text(encoding="utf-8") == (
        "item\tval\nalpha\t2\nzeta\t10\nbeta\t100\n"
    )

    # Without numeric flag, GNU sort compares lexicographically ("10" < "100" < "2"), still keeping header first.
    out_lex = tmp_path / "out_lex"
    out_lex.mkdir()
    lex_handle = await ToolService().submit(
        "sort-table",
        [InputSpec(path=in_tsv, input_type=InputType.PRIMARY, name="in")],
        str(out_lex),
        {"column": 2, "numeric": False},
        workspace=ws,
    )
    lex_res = await lex_handle.wait()
    assert lex_res.status == "completed", lex_res
    assert Path(lex_res.output_files[0]).read_text(encoding="utf-8") == (
        "item\tval\nzeta\t10\nbeta\t100\nalpha\t2\n"
    )
