from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.service import declarative, hookkit, packs, toolpacks
from topdown_agent.service.executors import argv, steps


def _pack(tmp_path: Path) -> tuple[Path, dict, Path, Path, Path]:
    pack = tmp_path / "generic-demo"
    pack.mkdir()
    (pack / "main.xml").write_text(
        '<task mapping="{{directory}}/mapping.xml">'
        '<input>{{spectra}}</input><output>{{result}}</output>'
        '<option>{{setting}}</option></task>', encoding="utf-8")
    (pack / "mapping.xml").write_text(
        '<mapping file="{{database}}"><option>{{setting}}</option></mapping>',
        encoding="utf-8")
    (pack / "notes.txt").write_text("location={{directory}}/mapping.xml\n", encoding="utf-8")
    binary = pack / "fake-tool"
    binary.write_text(
        f'#!{sys.executable}\n'
        'import pathlib, sys, xml.etree.ElementTree as ET\n'
        'main = ET.parse(sys.argv[1]).getroot()\n'
        'mapping = ET.parse(main.attrib["mapping"]).getroot()\n'
        'assert pathlib.Path(main.findtext("input")).is_file()\n'
        'assert pathlib.Path(mapping.attrib["file"]).is_file()\n'
        'assert main.findtext("option") == mapping.findtext("option")\n'
        'pathlib.Path(main.findtext("output")).write_text("completed")\n', encoding="utf-8")
    binary.chmod(0o755)
    inp = tmp_path / 'sample & <one>.dat'
    db = tmp_path / 'source & "two".db'
    inp.write_text("input")
    db.write_text("database")
    run = tmp_path / 'run & outputs'
    run.mkdir()
    cfg = {
        "filename": "input.xml", "template": "main.xml", "format": "xml",
        "resources": [
            {"filename": "mapping.xml", "template": "mapping.xml", "format": "xml"},
            {"filename": "notes.txt", "template": "notes.txt", "format": "text"},
        ],
        "fields": [
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "result", "from": "output_file"},
            {"key": "directory", "from": "output_dir"},
            {"key": "setting", "from": "param:setting"},
        ],
    }
    return pack, cfg, inp, db, run


def _manifest(cfg: dict) -> dict:
    return {
        "schema_version": 1, "name": "generic-demo", "version": "1",
        "default_binary": "fake-tool", "supported_input_extensions": [".dat", ".db"],
        "expected_output_patterns": ["result.txt"],
        "params": [{"name": "setting", "type": "str", "default": "normal",
                    "primary": True, "description": "Run setting"}],
        "command": {
            "inputs": [
                {"role": "spectra", "extensions": [".dat"], "config_only": True},
                {"role": "database", "extensions": [".db"], "config_only": True},
            ],
            "config": cfg,
            "output": {"name": "result.txt"},
        },
    }


def _write_suite(pack_files_dir: Path, manifest: dict) -> tuple[Path, Path]:
    files = {
        str(p.relative_to(pack_files_dir)): p.read_bytes()
        for p in pack_files_dir.rglob("*")
        if p.is_file()
    }
    suite_dir = write_pack_from_legacy(
        pack_files_dir.parent / "_suites",
        manifest,
        tool_files=files,
        fill_empty_params=False,
    )
    tool_dir = suite_dir / "tools" / manifest["name"]
    for exe in tool_dir.iterdir():
        if exe.name == "fake-tool":
            exe.chmod(0o755)
    return suite_dir, tool_dir


def _carrier_errors(tool_dir: Path) -> list[tuple[str, str]]:
    meta = yaml.safe_load((tool_dir / "meta.yml").read_text(encoding="utf-8"))
    return toolpacks.carrier_problems(tool_dir, packs.executor_view(meta))


def test_xml_and_auxiliary_templates_supply_real_paths_to_a_cli(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    suite_dir, tool_dir = _write_suite(pack, _manifest(cfg))
    spec = packs.load_suite(suite_dir, origin="user", strict=False)["generic-demo"]
    problems = _carrier_errors(tool_dir)
    assert problems == []
    value = 'sample "A&B" <checked>'
    argv = spec.build_command({"binary_path": str(tool_dir / "fake-tool"), "setting": value},
                              (inp, db), run)
    assert argv == [str(tool_dir / "fake-tool"), str(run / "input.xml")]
    subprocess.run(argv, cwd=run, check=True, capture_output=True, text=True)
    main = ET.parse(run / "input.xml").getroot()
    mapping = ET.parse(main.attrib["mapping"]).getroot()
    assert main.findtext("input") == str(inp)
    assert main.findtext("output") == str(run / "result.txt")
    assert main.findtext("option") == mapping.findtext("option") == value
    assert mapping.attrib["file"] == str(db)
    assert (run / "notes.txt").read_text() == f"location={run}/mapping.xml\n"
    assert (run / "result.txt").read_text() == "completed"


def test_xml_placeholders_must_be_bound_before_any_file_is_written(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    with pytest.raises(declarative.DeclarationError, match="setting"):
        declarative.render_config(cfg, {"spectra": [inp], "database": [db]}, {}, run, pack,
                                  output_file=run / "result.txt")
    assert list(run.iterdir()) == []


def test_preview_checks_all_templates_without_writing(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    with hookkit.preview():
        declarative.render_config(cfg, {"spectra": [inp], "database": [db]},
                                  {"setting": "ok"}, run, pack,
                                  output_file=run / "result.txt")
    assert list(run.iterdir()) == []


def test_a_value_containing_braces_is_data_not_another_placeholder(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    declarative.render_config(cfg, {"spectra": [inp], "database": [db]},
                              {"setting": "literal {{source}}"}, run, pack,
                              output_file=run / "result.txt")
    assert ET.parse(run / "input.xml").getroot().findtext("option") == "literal {{source}}"


def test_xml_placeholders_cannot_appear_in_comments(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    (pack / "main.xml").write_text('<task><!-- {{setting}} --></task>', encoding="utf-8")
    with pytest.raises(declarative.DeclarationError, match="outside a value"):
        declarative.render_config(cfg, {"spectra": [inp], "database": [db]},
                                  {"setting": "ok"}, run, pack,
                                  output_file=run / "result.txt")
    assert list(run.iterdir()) == []


def test_duplicate_resource_destinations_are_refused(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    cfg["resources"][0]["filename"] = cfg["filename"]
    with pytest.raises(declarative.DeclarationError, match="duplicate"):
        declarative.render_config(cfg, {"spectra": [inp], "database": [db]},
                                  {"setting": "ok"}, run, pack,
                                  output_file=run / "result.txt")
    assert list(run.iterdir()) == []


def test_a_resource_cannot_leave_the_run_directory(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    cfg["resources"][0]["filename"] = "../outside.xml"
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {"spectra": [inp], "database": [db]},
                                  {"setting": "ok"}, run, pack,
                                  output_file=run / "result.txt")
    assert not (tmp_path / "outside.xml").exists()


def test_a_resource_template_must_stay_in_the_pack(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    (tmp_path / "outside.xml").write_text("<mapping />", encoding="utf-8")
    cfg["resources"][0]["template"] = "../outside.xml"
    with pytest.raises(declarative.DeclarationError, match="inside the toolpack"):
        declarative.render_config(cfg, {"spectra": [inp], "database": [db]},
                                  {"setting": "ok"}, run, pack,
                                  output_file=run / "result.txt")
    assert list(run.iterdir()) == []


def test_old_template_mode_explains_xml_format_in_run_and_inspection(tmp_path):
    pack, cfg, inp, db, run = _pack(tmp_path)
    legacy = {"filename": "input.xml", "template": "main.xml",
              "fields": [{"key": "input", "from": "input:spectra"}]}
    with pytest.raises(declarative.DeclarationError, match=r"(?i)xml.*key\s*=\s*value"):
        declarative.render_config(legacy, {"spectra": [inp]}, {}, run, pack)
    _, tool_dir = _write_suite(pack, _manifest(legacy))
    errors = _carrier_errors(tool_dir)
    assert any("xml" in en.lower() and "key = value" in en.lower() for _, en in errors)
    (pack / "static.xml").write_text('<task><fixed>value</fixed></task>', encoding="utf-8")
    static = {"filename": "static.xml", "template": "static.xml", "fields": []}
    path = declarative.render_config(static, {}, {}, run, pack)
    assert ET.parse(path).getroot().findtext("fixed") == "value"
    _, tool_dir = _write_suite(pack, _manifest(static))
    assert _carrier_errors(tool_dir) == []


def test_integration_guidance_covers_structured_templates_and_argv():
    skill_dir = Path(__file__).resolve().parents[2] / "topdown_agent/skills/tool-integration"
    skill = (skill_dir / "SUBAGENT.md").read_text(encoding="utf-8")
    schema = (skill_dir / "schema.json").read_text(encoding="utf-8")
    assert "`config` 先确认 `flag`/`attached` 且 `fields[].key` 在模板存在" in skill
    assert "构建放 `/tmp/build-<名>/`，包里只放最终可执行文件" in skill
    assert "查 `.run/execution.json` 的 `argv`" in skill
    assert "resources" in schema and "config" in schema and "output_file" in steps._HEADS


def _simple_config(pack, fmt, filename, resource=None):
    cfg = {"filename": filename, "format": fmt, "fields": []}
    if fmt in ("xml", "text"):
        (pack / "main.txt").write_text("<main />", encoding="utf-8")
        cfg["template"] = "main.txt"
        if resource is not None:
            (pack / "extra.txt").write_text("<extra />", encoding="utf-8")
            cfg["resources"] = [{"filename": resource, "template": "extra.txt"}]
    return cfg


@pytest.mark.parametrize("fmt,target", [
    ("json", "main"), ("keyvalue", "main"), ("xml", "main"),
    ("text", "main"), ("xml", "resource"), ("text", "resource"),
])
def test_config_destinations_preserve_hardlinked_inputs(tmp_path, fmt, target):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    upstream = tmp_path / "upstream.dat"
    upstream.write_text("original input", encoding="utf-8")
    staged = run / "source.dat"
    os.link(upstream, staged)
    cfg = _simple_config(pack, fmt, "source.dat" if target == "main" else "main.xml",
                         "source.dat" if target == "resource" else None)
    error = None
    try:
        declarative.render_config(cfg, {"source": [staged]}, {}, run, pack)
    except declarative.DeclarationError as exc:
        error = exc
    assert upstream.read_text(encoding="utf-8") == "original input"
    assert staged.read_text(encoding="utf-8") == "original input"
    assert error is not None


@pytest.mark.parametrize("fmt,target", [
    ("json", "main"), ("keyvalue", "main"), ("xml", "main"),
    ("text", "main"), ("xml", "resource"), ("text", "resource"),
])
def test_config_destinations_do_not_replace_existing_files(tmp_path, fmt, target):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    existing = run / "existing.dat"
    existing.write_text("keep this", encoding="utf-8")
    cfg = _simple_config(pack, fmt, "existing.dat" if target == "main" else "main.xml",
                         "existing.dat" if target == "resource" else None)
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {}, {}, run, pack)
    assert existing.read_text(encoding="utf-8") == "keep this"


@pytest.mark.parametrize("fmt,target", [
    ("json", "main"), ("xml", "main"), ("xml", "resource"),
])
def test_config_destination_cannot_match_a_bound_input_path(tmp_path, fmt, target):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    bound_input = run / "future.dat"
    cfg = _simple_config(pack, fmt, "future.dat" if target == "main" else "main.xml",
                         "future.dat" if target == "resource" else None)
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {"source": [bound_input]}, {}, run, pack)
    assert not bound_input.exists()


@pytest.mark.parametrize("target", ["main", "resource"])
def test_config_destination_rejects_directory_link_inside_run(tmp_path, target):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    (run / "actual").mkdir()
    (run / "alias").symlink_to(run / "actual", target_is_directory=True)
    cfg = _simple_config(pack, "xml", "alias/file.xml" if target == "main" else "main.xml",
                         "alias/file.xml" if target == "resource" else None)
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {}, {}, run, pack)
    assert not (run / "actual" / "file.xml").exists()


def test_resource_rechecks_directory_after_templates_are_read(tmp_path, monkeypatch):
    pack, run, outside = tmp_path / "pack", tmp_path / "run", tmp_path / "outside"
    pack.mkdir()
    run.mkdir()
    outside.mkdir()
    (run / "location").mkdir()
    cfg = _simple_config(pack, "xml", "main.xml", "location/extra.xml")
    original = declarative._template_source

    def swap_directory(root, rel):
        if rel == "extra.txt":
            (run / "location").rename(run / "old-location")
            (run / "location").symlink_to(outside, target_is_directory=True)
        return original(root, rel)

    monkeypatch.setattr(declarative, "_template_source", swap_directory)
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {}, {}, run, pack)
    assert not (outside / "extra.xml").exists()


def test_config_creates_nested_ordinary_directories(tmp_path):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    cfg = _simple_config(pack, "xml", "one/main.xml", "one/two/extra.xml")
    result = declarative.render_config(cfg, {}, {}, run, pack)
    assert result.read_text(encoding="utf-8") == "<main />"
    assert (run / "one" / "two" / "extra.xml").read_text(encoding="utf-8") == "<extra />"


@pytest.mark.parametrize("fmt", [None, "keyvalue"])
def test_keyvalue_lines_in_xml_wrapper_work_in_render(tmp_path, fmt):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    (pack / "source.xml").write_text("<config>\nalpha = old\n</config>\n", encoding="utf-8")
    cfg = {"filename": "config.xml", "template": "source.xml",
           "fields": [{"key": "alpha", "from": "const:new"}]}
    if fmt is not None:
        cfg["format"] = fmt
    rendered = declarative.render_config(cfg, {}, {}, run, pack)
    assert rendered.read_text(encoding="utf-8") == "<config>\nalpha = new\n</config>\n"


@pytest.mark.parametrize("fmt", [None, "keyvalue"])
def test_keyvalue_lines_in_xml_wrapper_work_in_inspection(tmp_path, fmt):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "source.xml").write_text("<config>\nalpha = old\n</config>\n", encoding="utf-8")
    cfg = {"filename": "config.xml", "template": "source.xml",
           "fields": [{"key": "alpha", "from": "const:new"}]}
    if fmt is not None:
        cfg["format"] = fmt
    _, tool_dir = _write_suite(pack, _manifest(cfg))
    assert _carrier_errors(tool_dir) == []
    assert not declarative.template_is_xml(cfg, pack)


def test_xml_wrapper_reports_format_when_only_some_keys_match(tmp_path):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    (pack / "source.xml").write_text("<config>\nalpha = old\n</config>\n", encoding="utf-8")
    cfg = {"filename": "config.xml", "template": "source.xml", "format": "keyvalue",
           "fields": [{"key": "alpha", "from": "const:new"},
                      {"key": "beta", "from": "const:new"}]}
    _, tool_dir = _write_suite(pack, _manifest(cfg))
    errors = _carrier_errors(tool_dir)
    assert any("xml" in en.lower() and "key = value" in en.lower() for _, en in errors)
    assert declarative.template_is_xml(cfg, pack)
    with pytest.raises(declarative.DeclarationError, match=r"(?i)xml.*key\s*=\s*value"):
        declarative.render_config(cfg, {}, {}, run, pack)


def test_config_creation_preserves_file_created_just_before_open(tmp_path, monkeypatch):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    destination = run / "config.json"
    cfg = _simple_config(pack, "json", destination.name)
    original_open = os.open

    def create_before_open(path, flags, mode=0o777, *, dir_fd=None):
        if flags & os.O_CREAT:
            destination.write_text("keep this", encoding="utf-8")
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", create_before_open)
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {create_before_open})
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {}, {}, run, pack)
    assert destination.read_text(encoding="utf-8") == "keep this"


def test_config_rejects_a_link_as_the_run_directory(tmp_path):
    pack, actual, run = tmp_path / "pack", tmp_path / "actual", tmp_path / "run"
    pack.mkdir()
    actual.mkdir()
    run.symlink_to(actual, target_is_directory=True)
    cfg = _simple_config(pack, "json", "config.json")
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {}, {}, run, pack)
    assert not (actual / "config.json").exists()


def test_config_rejects_a_directory_link_loop(tmp_path):
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    (run / "first").symlink_to("second", target_is_directory=True)
    (run / "second").symlink_to("first", target_is_directory=True)
    cfg = _simple_config(pack, "json", "first/config.json")
    with pytest.raises(declarative.DeclarationError):
        declarative.render_config(cfg, {}, {}, run, pack)


_INVALID_SOURCES = ["output_file_typo", "output_dir_extra", "output_file:extra", "",
                    "input:", "inputs:", "param:", "params:", "const:", "pack:",
                    "unknown:name"]


@pytest.mark.parametrize("source", _INVALID_SOURCES)
def test_invalid_source_is_rejected_during_declaration(tmp_path, source):
    cmd = {"inputs": [{"role": "source", "extensions": [".dat"]}],
           "output": {"name": "result.txt"},
           "config": {"filename": "config.json",
                      "fields": [{"key": "value", "from": source}]}}
    with pytest.raises(declarative.DeclarationError):
        argv.callbacks(tmp_path / "manifest.yaml", "example", cmd)


@pytest.mark.parametrize("source", _INVALID_SOURCES)
def test_invalid_source_is_rejected_during_resolution(tmp_path, source):
    with pytest.raises(declarative.DeclarationError):
        declarative._resolve_from(source, {}, {}, tmp_path, tmp_path)


@pytest.mark.parametrize("source", ["output_dir", "output_file", "input:role", "inputs:role",
                                    "param:name", "params:name", "const:value:part", "pack:item"])
def test_supported_sources_are_accepted_at_both_stages(tmp_path, source):
    (tmp_path / "item").write_text("data", encoding="utf-8")
    cmd = {"inputs": [{"role": "source", "extensions": [".dat"]}],
           "output": {"name": "result.txt"},
           "config": {"filename": "config.json",
                      "fields": [{"key": "value", "from": source}]}}
    argv.callbacks(tmp_path / "manifest.yaml", "example", cmd)
    declarative._resolve_from(source, {"role": [tmp_path / "item"]}, {"name": "value"},
                              tmp_path, tmp_path, tmp_path / "result.txt")


def test_fake_tool_uses_current_python_interpreter(tmp_path):
    pack, _, _, _, _ = _pack(tmp_path)
    assert (pack / "fake-tool").read_text(encoding="utf-8").splitlines()[0] == f"#!{sys.executable}"
