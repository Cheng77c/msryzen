"""A pack names a file it ships with `pack:<path>`, never with the draft's absolute path.

Measured in a bottom-up integration round: the MS-GF+ draft wrote its jar as
`const:<workspace>/toolpacks/msgfplus/bin/MSGFPlus.jar`. A relative spelling failed
at run time (the working directory is the node's output directory), the absolute one
passed every check — and registration copies the pack elsewhere and deletes the
draft, so the registered tool would have pointed at a directory that no longer
exists. `pack:` expands to the directory the pack is loaded from, so it follows
the pack; an absolute path into the draft is refused at inspection.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.service._toolyaml import load_pack, write_tool_yaml
from topdown_agent.service import registry, toolpacks, user_packs
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps

FIXTURE = Path(__file__).parent / "_pack_ref_fixtures" / "msgfplus_round7" / "tool.yaml"
SKILL = (Path(__file__).resolve().parents[2] / "topdown_agent" / "skills"
         / "tool-integration" / "SUBAGENT.md")
ABS_JAR = ("const:/share/jubao/reviewer-demo-ws-mini/bu_selfgrow/.msryzen/toolpacks/msgfplus"
           "/bin/MSGFPlus.jar")


def _draft(root: Path, manifest_text: str | None = None) -> Path:
    """`<root>/.msryzen/toolpacks/msgfplus` holding the round-7 manifest and a stand-in jar."""
    d = root / ".msryzen" / "toolpacks" / "msgfplus"
    (d / "bin").mkdir(parents=True)
    (d / "bin" / "MSGFPlus.jar").write_bytes(b"PK\x03\x04stand-in")
    (d / "tool.yaml").write_text(manifest_text or FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    return d


def _errors(d: Path) -> list[str]:
    return list(user_packs.inspect(str(d), registry.default_locator).report["errors"])


def _with_pack_ref(text: str) -> str:
    assert ABS_JAR in text
    return text.replace(ABS_JAR, "pack:bin/MSGFPlus.jar")


def test_the_round7_manifest_is_refused_and_told_the_pack_spelling(tmp_path: Path) -> None:
    errs = [e for e in _errors(_draft(tmp_path / "ws")) if "pack:" in e]
    assert len(errs) == 1 and "MSGFPlus.jar" in errs[0]


def test_an_absolute_path_into_the_draft_directory_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    text = FIXTURE.read_text(encoding="utf-8").replace(
        ABS_JAR, f"const:{ws}/.msryzen/toolpacks/msgfplus/bin/MSGFPlus.jar")
    assert [e for e in _errors(_draft(ws, text)) if "pack:" in e]


def test_an_absolute_path_under_the_workspace_root_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    text = FIXTURE.read_text(encoding="utf-8").replace(
        ABS_JAR, f"const:{ws}/analysis/MSGFPlus.jar")
    assert [e for e in _errors(_draft(ws, text)) if "pack:" in e]


def test_a_program_installed_on_the_machine_is_not_refused(tmp_path: Path) -> None:
    text = FIXTURE.read_text(encoding="utf-8").replace(ABS_JAR, "const:/opt/msgfplus/MSGFPlus.jar")
    assert [e for e in _errors(_draft(tmp_path / "ws", text)) if "pack:" in e] == []


def test_a_config_value_naming_the_draft_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    d = tmp_path / "ws" / ".msryzen" / "toolpacks" / "cfgtool"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump({
        "schema_version": 1, "name": "cfgtool", "version": "1", "label": "C", "summary": "s",
        "family": ["utility"], "default_binary": "/bin/true",
        "supported_input_extensions": [".fasta"], "expected_output_patterns": ["*.out"],
        "params": [{"name": "t", "type": "int", "default": 1, "primary": True, "description": "t"}],
        "command": {"inputs": [{"role": "db", "flag": "-in", "extensions": [".fasta"]}],
                    "output": {"flag": "-out", "name": "{stem}.out"},
                    "config": {"filename": "c.json", "flag": "-c", "fields": [
                        {"key": "lib", "from": f"const:{ws}/toolpacks/cfgtool/lib.dat"}]}},
    }, sort_keys=False))
    [problem] = [e for e in _errors(d) if "lib.dat" in e]
    assert "pack:" in problem


def test_the_pack_spelling_passes_inspection(tmp_path: Path) -> None:
    d = _draft(tmp_path / "ws", _with_pack_ref(FIXTURE.read_text(encoding="utf-8")))
    # Round 7 also left decoy_prefix unreferenced; that is now an error of its own.
    assert [e for e in _errors(d) if "decoy_prefix" not in e] == []


def test_pack_expands_to_the_directory_the_pack_is_loaded_from(tmp_path: Path) -> None:
    """Registration copies the pack and deletes the draft: the expansion must follow."""
    draft = _draft(tmp_path / "ws", _with_pack_ref(FIXTURE.read_text(encoding="utf-8")))
    params = {"precursor_tolerance": "20ppm", "threads": 2, "instrument": 3}
    ins = (tmp_path / "s.mzML", tmp_path / "db.fasta")

    def jar_of(directory: Path) -> Path:
        _name, spec, _core = load_pack(directory, origin="user")
        argv = spec.build_command(params, ins, tmp_path / "out")
        return Path(argv[argv.index("-jar") + 1])

    assert jar_of(draft) == (draft / "bin" / "MSGFPlus.jar").resolve()
    registered = tmp_path / "registry" / "msgfplus"
    shutil.copytree(draft, registered)
    shutil.rmtree(draft)

    jar = jar_of(registered)
    assert jar == (registered / "bin" / "MSGFPlus.jar").resolve()
    assert jar.is_file() and not draft.exists()


@pytest.mark.parametrize("piece,match", [
    ("pack:../outside.jar", "inside the toolpack"),
    ("pack:/etc/hostname", "inside the toolpack"),
    ("pack:bin/missing.jar", "inside the toolpack"),
    ("pack:", "names no file"),
])
def test_a_pack_reference_must_be_an_existing_file_inside_the_pack(tmp_path, piece, match) -> None:
    d = _draft(tmp_path)
    with pytest.raises(DeclarationError, match=match):
        steps.build_callbacks(d, "demo", {"kind": "steps", "steps": [{"args": ["binary", piece]}]})


def test_an_in_tree_adapter_cannot_use_pack() -> None:
    with pytest.raises(DeclarationError, match="in-tree adapter"):
        steps.build_callbacks(None, "demo", {"kind": "steps",
                                             "steps": [{"args": ["binary", "pack:bin/x.jar"]}]})


def test_java_is_still_checked_against_a_pack_reference(tmp_path: Path) -> None:
    text = FIXTURE.read_text(encoding="utf-8").replace(ABS_JAR, "pack:bin/note.txt")
    d = _draft(tmp_path / "ws", text)
    (d / "bin" / "note.txt").write_text("x")
    with pytest.raises(toolpacks.ToolpackError, match=r"\.jar"):
        load_pack(d, origin="user")


class TestSkillCard:
    @pytest.fixture(scope="class")
    def body(self) -> str:
        return SKILL.read_text(encoding="utf-8")

    def test_the_jvm_row_uses_the_pack_spelling(self, body: str) -> None:
        assert "自携程序 `binary.program` 写包内相对路径（如 `bin/tool`）" in body
        assert "`pack:` 只用于 `steps.args` 与 `config.fields`" in body
        assert "绝不要写工作区里的绝对路径" in body

    def test_the_example_does_not_teach_an_absolute_jar(self, body: str) -> None:
        assert "const:/opt/mytool/mytool.jar" not in body
        assert "const:<jar 绝对路径>" not in body

    def test_the_piece_table_lists_pack(self, body: str) -> None:
        assert "`pack:` 只用于 `steps.args` 与 `config.fields`" in body
        assert "全看 `--schema` 与 `check` 报错" in body
        assert "pack:" in steps._HEADS or "pack" in steps._HEADS


def test_a_config_field_can_name_a_pack_file(tmp_path: Path) -> None:
    from topdown_agent.service import declarative
    d = _draft(tmp_path)
    got = declarative._resolve_from("pack:bin/MSGFPlus.jar", {}, {}, tmp_path, d)
    assert got == str((d / "bin" / "MSGFPlus.jar").resolve())
    with pytest.raises(DeclarationError, match="inside the toolpack"):
        declarative._resolve_from("pack:../x", {}, {}, tmp_path, d)
