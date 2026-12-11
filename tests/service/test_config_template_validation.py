"""Fix 1 tests: static validation of command.config templates and pack: refs on draft/inspect paths only."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests import _trust_doubles
from topdown_agent.service import declarative, executors, packs, registry, toolpacks, user_packs
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec
from tests.helpers.tool_dirs import tool_decl, tool_dir
from tests.helpers.user_pack import write_pack_from_legacy


def _write_pack(
    root: Path,
    name: str,
    manifest: dict,
    files: dict[str, str] | None = None,
) -> Path:
    return write_pack_from_legacy(root, {**manifest, "name": name}, suite=name, tool_files=files)


def _base_manifest(name: str, cfg: dict, *, params: list[dict] | None = None) -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "1.0",
        "label": "Config Tool",
        "summary": "generic config validation test pack",
        "family": ["utility"],
        "default_binary": _trust_doubles.STAND_IN,
        "supported_input_extensions": [".dat", ".db"],
        "expected_output_patterns": ["*.out"],
        "params": params if params is not None else [
            {"name": "threads", "type": "int", "default": 2, "primary": True, "description": "worker threads"},
        ],
        "command": {
            "param_style": "gnu",
            "inputs": [
                {"role": "spectra", "extensions": [".dat"], "config_only": True},
                {"role": "database", "extensions": [".db"], "config_only": True},
            ],
            "output": {"name": "{stem}.out", "flag": "-o"},
            "config": cfg,
        },
    }


def _xml_manifest(
    name: str = "structured-demo",
    *,
    fields: list[dict] | None = None,
    resources: list[dict] | None = None,
) -> dict:
    cfg = {
        "filename": "main.xml",
        "format": "xml",
        "template": "main.xml",
        "fields": fields if fields is not None else [
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "threads", "from": "param:threads"},
        ],
    }
    if resources is not None:
        cfg["resources"] = resources
    return _base_manifest(name, cfg)


def _locate(spec: ToolSpec) -> tuple[str, str | None]:
    return spec.default_binary, getattr(spec, "launcher", None)


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)


# ── pack:<rel> pointing to missing file or template with {{...}} ────────────


def test_pack_ref_to_template_with_placeholders_fails_draft_and_inspect(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _xml_manifest(
        "pack-tpl-bad",
        resources=[{"filename": "sub.xml", "template": "sub_template.xml", "format": "xml"}],
        fields=[
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "threads", "from": "param:threads"},
            {"key": "sub_ref", "from": "pack:sub_template.xml"},
        ],
    )
    files = {
        "main.xml": '<job sub="{{sub_ref}}"><in>{{spectra}}</in><t>{{threads}}</t></job>\n',
        "sub_template.xml": '<sub db="{{database}}"/>\n',
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "pack-tpl-bad", manifest, files)

    draft = registry.draft_view(ws)
    assert "pack-tpl-bad" not in draft.tools
    assert "pack-tpl-bad" in draft.invalid
    draft_err = draft.invalid["pack-tpl-bad"]
    assert "sub_ref" in draft_err
    assert "pack:sub_template.xml" in draft_err
    assert "output_dir" in draft_err

    inspected = user_packs.inspect(str(pack_dir), _locate)
    assert inspected.report["ok"] is False
    assert any("sub_ref" in e and "output_dir" in e for e in inspected.report["errors"])


def test_pack_ref_to_missing_file_fails_draft_and_inspect(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _xml_manifest(
        "pack-missing",
        fields=[
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "threads", "from": "param:threads"},
            {"key": "table_ref", "from": "pack:absent_table.tsv"},
        ],
    )
    files = {
        "main.xml": '<job tbl="{{table_ref}}" db="{{database}}"><in>{{spectra}}</in><t>{{threads}}</t></job>\n',
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "pack-missing", manifest, files)

    draft = registry.draft_view(ws)
    assert "pack-missing" in draft.invalid
    assert "absent_table.tsv" in draft.invalid["pack-missing"]
    assert user_packs.inspect(str(pack_dir), _locate).report["ok"] is False


def test_pack_ref_to_static_file_and_output_dir_resource_pass(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _xml_manifest(
        "pack-static-ok",
        resources=[{"filename": "sub.xml", "template": "sub_template.xml", "format": "xml"}],
        fields=[
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "threads", "from": "param:threads"},
            {"key": "run_dir", "from": "output_dir"},
            {"key": "lookup_tbl", "from": "pack:static_map.tsv"},
        ],
    )
    files = {
        "main.xml": (
            '<job sub="{{run_dir}}/sub.xml" map="{{lookup_tbl}}">'
            '<in>{{spectra}}</in><t>{{threads}}</t></job>\n'
        ),
        "sub_template.xml": '<sub db="{{database}}"/>\n',
        "static_map.tsv": "k\tv\na\t1\n",
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "pack-static-ok", manifest, files)

    draft = registry.draft_view(ws)
    assert "pack-static-ok" in draft.tools and "pack-static-ok" not in draft.invalid
    assert user_packs.inspect(str(pack_dir), _locate).report["ok"] is True


# ── Bidirectional placeholder checks & XML structure validation ──────────────


def test_undeclared_placeholder_in_main_or_resource_fails_draft_and_inspect(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _xml_manifest(
        "undeclared-ph",
        resources=[{"filename": "sub.xml", "template": "sub.xml", "format": "xml"}],
    )
    files = {
        "main.xml": '<job sub="{{work_dir}}/sub.xml"><in>{{spectra}}</in><t>{{threads}}</t></job>\n',
        "sub.xml": '<sub db="{{database}}"/>\n',
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "undeclared-ph", manifest, files)

    draft = registry.draft_view(ws)
    assert "undeclared-ph" in draft.invalid
    err = draft.invalid["undeclared-ph"]
    assert "{{work_dir}}" in err
    assert "run.config.fields" in err
    assert "output_dir" in err

    inspected = user_packs.inspect(str(pack_dir), _locate)
    assert inspected.report["ok"] is False
    assert any("{{work_dir}}" in e for e in inspected.report["errors"])


def test_undeclared_placeholder_in_text_template_fails_draft_and_inspect(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _base_manifest(
        "text-undeclared",
        {
            "filename": "run.ini",
            "format": "text",
            "template": "run.ini.tpl",
            "fields": [
                {"key": "spectra", "from": "input:spectra"},
                {"key": "database", "from": "input:database"},
                {"key": "threads", "from": "param:threads"},
            ],
        },
    )
    files = {
        "run.ini.tpl": "input={{spectra}}\ndb={{database}}\nthreads={{threads}}\nextra={{missing_key}}\n",
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "text-undeclared", manifest, files)

    draft = registry.draft_view(ws)
    assert "text-undeclared" in draft.invalid
    assert "{{missing_key}}" in draft.invalid["text-undeclared"]
    assert user_packs.inspect(str(pack_dir), _locate).report["ok"] is False


def test_declared_unused_field_fails_both_draft_and_inspect(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _xml_manifest(
        "declared-unused",
        fields=[
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "threads", "from": "param:threads"},
            {"key": "orphan_key", "from": "const:unused"},
        ],
    )
    files = {
        "main.xml": '<job><in>{{spectra}}</in><db>{{database}}</db><t>{{threads}}</t></job>\n',
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "declared-unused", manifest, files)

    draft = registry.draft_view(ws)
    assert "declared-unused" in draft.invalid
    assert "orphan_key" in draft.invalid["declared-unused"]

    inspected = user_packs.inspect(str(pack_dir), _locate)
    assert inspected.report["ok"] is False
    assert any("orphan_key" in e for e in inspected.report["errors"])


def test_malformed_xml_template_fails_draft_and_inspect_while_sibling_tags_pass(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = _xml_manifest("bad-xml")
    bad_files = {
        # Nested unclosed duplicate wrapper tag <group><group>...</group>
        "main.xml": (
            '<config><group><group><in>{{spectra}}</in><db>{{database}}</db>'
            '<t>{{threads}}</t></group></config>\n'
        ),
    }
    bad_dir = _write_pack(ws / ".msryzen" / "toolpacks", "bad-xml", manifest, bad_files)

    draft = registry.draft_view(ws)
    assert "bad-xml" in draft.invalid
    assert "main.xml" in draft.invalid["bad-xml"]
    assert user_packs.inspect(str(bad_dir), _locate).report["ok"] is False

    # Valid sibling tags with identical element names must NOT trigger false positives.
    good_manifest = _xml_manifest("good-sibling-xml")
    good_files = {
        "main.xml": (
            '<config>'
            '<group name="a"><item>{{spectra}}</item></group>'
            '<group name="b"><item>{{database}}</item><item>{{threads}}</item></group>'
            '</config>\n'
        ),
    }
    good_dir = _write_pack(ws / ".msryzen" / "toolpacks", "good-sibling-xml", good_manifest, good_files)
    assert "good-sibling-xml" in registry.draft_view(ws).tools
    assert user_packs.inspect(str(good_dir), _locate).report["ok"] is True


@pytest.mark.parametrize("raw_bytes", [
    b"# tol = 10 \xb1 ppm\nspectra = {{spectra}}\n",
    b"\xff\xfet\x00=\x00{\x00{\x00s\x00p\x00e\x00c\x00t\x00r\x00a\x00}\x00}\x00",
])
def test_non_utf8_template_fails_with_structured_error_instead_of_crashing(
    tmp_path: Path, raw_bytes: bytes,
) -> None:
    ws = tmp_path / "ws"
    manifest = _base_manifest(
        "vendor-bad-enc",
        {
            "filename": "run.cfg",
            "format": "text",
            "template": "params.tpl",
            "fields": [{"key": "spectra", "from": "input:spectra"}],
        },
    )
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "vendor-bad-enc", manifest)
    (pack_dir / "tools" / "vendor-bad-enc" / "params.tpl").write_bytes(raw_bytes)

    draft = registry.draft_view(ws)
    assert "vendor-bad-enc" not in draft.tools
    assert "vendor-bad-enc" in draft.invalid
    assert "params.tpl" in draft.invalid["vendor-bad-enc"]

    inspected = user_packs.inspect(str(pack_dir), _locate)
    assert inspected.report["ok"] is False
    assert any("params.tpl" in e for e in inspected.report["errors"])

    # P1-1 parity: registered / validate_bindings=False skips new static checks cleanly.
    assert pack_loader.load_suite(pack_dir, origin="user", strict=False)


# ── P1-1: Registered & default execution paths MUST skip new validation ─────


def test_registered_and_execution_paths_skip_new_config_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    reg_root = tmp_path / ".msryzen/state/registry" / "toolpacks"
    manifest = _xml_manifest(
        "legacy-registered-xml",
        resources=[{"filename": "sub.xml", "template": "sub.xml", "format": "xml"}],
        fields=[
            {"key": "spectra", "from": "input:spectra"},
            {"key": "database", "from": "input:database"},
            {"key": "threads", "from": "param:threads"},
            {"key": "sub_ref", "from": "pack:sub.xml"},
        ],
    )
    files = {
        "main.xml": '<bad><group><group sub="{{sub_ref}}" dir="{{undeclared}}">{{spectra}}{{threads}}</group></bad>\n',
        "sub.xml": '<sub db="{{database}}"/>\n',
    }
    d = _write_pack(reg_root, "legacy-registered-xml", manifest, files)

    assert pack_loader.load_suite(d, origin="user", strict=False)
    assert executors.build_callbacks(
        "config_file", d / "tools" / "legacy-registered-xml", "legacy-registered-xml", manifest["command"],
    )
    reg_view = registry.view(None)
    assert "legacy-registered-xml" in reg_view.tools and "legacy-registered-xml" not in reg_view.invalid

    with pytest.raises(toolpacks.ToolpackError):
        pack_loader.load_suite(d, origin="user", strict=True)
    assert user_packs.inspect(str(d), _locate).report["ok"] is False


# ── Zero false positives across all repository built-in & fixture assets ─────


def _declared_steps_dirs(root: Path) -> list[Path]:
    """Return all built-in pack directories whose manifest declares ``steps``."""
    manifests = (root / "packs").glob("*/*/tools/*/meta.yml")
    dirs: list[Path] = []
    for manifest in sorted(manifests):
        raw = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        run = raw.get("run") or {}
        if run.get("kind") == "steps":
            dirs.append(manifest.parent)
    return sorted(dirs)


def test_all_repo_assets_have_zero_false_positives(tmp_path: Path) -> None:
    from topdown_agent.runtime.skills import parse_manifest
    from topdown_agent.templates import loader as tpl_loader

    root = Path(__file__).resolve().parents[2]
    assert len(TOOL_SPECS) >= 32
    assert not registry.view(None).invalid

    builtin = {tool_dir(n): tool_decl(n) for n in sorted(TOOL_SPECS)}
    steps_tools = sorted(d for d, data in builtin.items() if data and packs.run_kind(data["run"]) == "steps")
    assert steps_tools, "no run.kind: steps tool found; the loop below would pass vacuously"
    assert steps_tools == _declared_steps_dirs(root)
    for d in steps_tools:
        data = builtin[d]
        assert data is not None
        executors.build_callbacks("steps", d, d.name, {"kind": "steps", **data["run"]["steps"]},
                                  validate=True)

    argv_tools = [d for d, data in builtin.items() if data and packs.run_kind(data["run"]) == "argv"]
    assert len(argv_tools) >= 2
    for d in argv_tools:
        data = builtin[d]
        assert data is not None
        errs: list[tuple[str, str]] = []
        for zh, en in toolpacks.carrier_problems(d, packs.executor_view(data)):
            errs.append((zh, en))
        assert errs == [], (d, errs)

    pack_suites = sorted((root / "tests/service/_toolpack_fixtures").glob("*/*/suite.yml"))
    assert len(pack_suites) >= 1
    for suite_yml in pack_suites:
        src = suite_yml.parent
        dst = Path(shutil.copytree(src, tmp_path / "fixtures" / src.parent.name / src.name))
        pack_loader.load_suite(dst, origin="user", strict=True)
        for meta_yml in sorted(dst.glob("tools/*/meta.yml")):
            meta = yaml.safe_load(meta_yml.read_text(encoding="utf-8"))
            errs = list(toolpacks.carrier_problems(meta_yml.parent, packs.executor_view(meta)))
            assert errs == [], (meta_yml, errs)

    for suite_yml in sorted((root / "tests/service/_pack_ref_fixtures").glob("*/*/suite.yml")):
        src = suite_yml.parent
        ref_suite = Path(shutil.copytree(src, tmp_path / "refs" / src.parent.name / src.name))
        for meta_yml in sorted(ref_suite.glob("tools/*/meta.yml")):
            ref_meta = yaml.safe_load(meta_yml.read_text(encoding="utf-8"))
            ref_data = packs.executor_view(ref_meta)
            ad = ref_data.get("adapter")
            if isinstance(ad, dict) and ad.get("kind"):
                executors.build_callbacks(ad["kind"], meta_yml.parent, ref_data["name"], ad, validate=True)
            ref_errs = list(toolpacks.carrier_problems(meta_yml.parent, ref_data))
            if src.parent.name == "msgfplus_round7":
                assert len(ref_errs) == 1 and "MSGFPlus.jar" in ref_errs[0][1] and "pack:" in ref_errs[0][1]
            else:
                assert ref_errs == []

    workflow_templates = sorted((root / "templates").rglob("*.yaml"))
    loaded_templates, tpl_warnings = tpl_loader.load_all(root / "templates")
    assert len(loaded_templates) >= 80
    assert len(loaded_templates) == len(workflow_templates)
    assert not tpl_warnings

    skill_files = sorted((root / "topdown_agent/skills").rglob("SKILL.md"))
    assert len(skill_files) >= 20
    for sf in skill_files:
        parsed = parse_manifest(sf.parent)
        assert parsed.name and parsed.body.strip()


def test_validate_config_declaration_catches_broken_adapter_config_section(tmp_path: Path) -> None:
    broken_adapter = {
        "kind": "config_file",
        "config": {"filename": "a.xml", "format": "xml", "template": "missing.xml"},
    }
    with pytest.raises(declarative.DeclarationError, match="missing.xml"):
        declarative.validate_config_declaration(broken_adapter["config"], tmp_path)
