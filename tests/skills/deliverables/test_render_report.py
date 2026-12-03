"""Exercise render_report.py as a standalone renderer."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

from tests.skills.conftest import SKILLS_ROOT, TESTS_SKILLS_ROOT, run_python_script
from tests.skills.test_card_structure import _extract_section, _split_card, validate_card
from topdown_agent.agent.prompt_budget import SKILL_CODE_BLOCK_MAX_LINES, SKILL_PROCEDURE_MAX_CHARS

SCRIPT = SKILLS_ROOT / "deliverables" / "scripts" / "render_report.py"
SKILL_MD = SKILLS_ROOT / "deliverables" / "SKILL.md"
ARGUMENTS = ["--input", "report.json", "--out-dir", "report"]

_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)


def _load_render_report_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("deliverables_render_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_card_json_example(card_body: str) -> str:
    section = _extract_section(card_body, "调用哪个脚本")
    matches = _JSON_FENCE_RE.findall(section)
    assert len(matches) == 1, f"expected 1 json example in deliverables SKILL.md, found {len(matches)}"
    block = matches[0]
    line_count = len(block.splitlines())
    assert line_count <= SKILL_CODE_BLOCK_MAX_LINES, f"example block has {line_count} lines"
    return block


def _extract_help_json_example(help_stdout: str) -> str:
    marker = "Minimal valid JSON example:"
    assert marker in help_stdout, "missing minimal JSON example section in --help"
    after = help_stdout.split(marker, 1)[1]
    lines: list[str] = []
    for raw in after.splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        if stripped.startswith(("Inline SVG", "SVG ")):
            break
        lines.append(stripped)
    assert lines, "empty minimal JSON example in --help"
    return "\n".join(lines)


def _assert_minimal_example_shape(payload: object) -> None:
    assert isinstance(payload, dict)
    title = payload.get("title")
    assert isinstance(title, str) and title.strip()
    sections = payload.get("sections")
    assert isinstance(sections, dict) and sections
    has_paragraphs = any(isinstance(s.get("paragraphs"), list) and s["paragraphs"] for s in sections.values())
    has_table = any(isinstance(s.get("table"), list) and len(s["table"]) >= 2 for s in sections.values())
    has_svg = any(isinstance(s.get("svg"), str) and "<svg" in s["svg"] for s in sections.values())
    assert has_paragraphs and has_table and has_svg


def _extract_card_backtick_tokens(section: str, label: str) -> set[str]:
    line = next((ln for ln in section.splitlines() if label in ln), None)
    assert line is not None, f"missing {label!r} line in deliverables SKILL.md"
    tokens = re.findall(r"`([^`]+)`", line)
    assert len(tokens) == len(set(tokens)), f"duplicate tokens on {label!r} line"
    return set(tokens)


def _extract_help_csv_block(help_stdout: str, start_prefix: str, end_prefix: str) -> set[str]:
    lines = help_stdout.splitlines()
    start_idx = next((i for i, ln in enumerate(lines) if ln.strip().startswith(start_prefix)), None)
    assert start_idx is not None, f"missing {start_prefix!r} in --help"
    collected: list[str] = []
    header_tail = lines[start_idx].split(":", 1)[1].strip()
    if header_tail:
        collected.append(header_tail)
    for ln in lines[start_idx + 1 :]:
        if ln.strip().startswith(end_prefix):
            break
        collected.append(ln.strip())
    items = [part.strip() for part in ",".join(collected).split(",") if part.strip()]
    assert len(items) == len(set(items)), f"duplicate items in {start_prefix!r}"
    return set(items)


def _whitelist_mismatches(
    code_tags: set[str],
    code_attrs: set[str],
    card_body: str,
    help_stdout: str,
) -> list[str]:
    errors: list[str] = []
    section = _extract_section(card_body, "调用哪个脚本")
    try:
        card_tags = _extract_card_backtick_tokens(section, "允许标签")
        card_attrs = _extract_card_backtick_tokens(section, "允许属性")
        help_tags = _extract_help_csv_block(help_stdout, "SVG tags (", "SVG attributes (")
        help_attrs = _extract_help_csv_block(help_stdout, "SVG attributes (", "SVG constraints:")
    except AssertionError as exc:
        return [str(exc)]
    for label, actual, expected in (
        ("card SVG tags", card_tags, code_tags),
        ("card SVG attributes", card_attrs, code_attrs),
        ("help SVG tags", help_tags, code_tags),
        ("help SVG attributes", help_attrs, code_attrs),
    ):
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            errors.append(f"{label} mismatch: missing={missing}, extra={extra}")
    return errors


def test_report_escapes_text_and_embeds_inline_svg(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text(json.dumps({
        "title": "Analysis <with details>",
        "sections": {
            "summary": {"paragraphs": ["First result <&>"]},
            "qc": {
                "table": [["Sample", "Coverage"], ["sample A", 0.67]],
                "svg": '<svg viewBox="0 0 10 10"><path d="M0 0L10 10"/></svg>',
            },
            "risks": {},
        },
    }))
    result = run_python_script(SCRIPT, ARGUMENTS, cwd=tmp_path)

    assert result.returncode == 0 and result.stderr == ""
    data = json.loads(result.stdout)["data"]
    path = Path(data["path"])
    assert path == tmp_path / "report/analysis_report.html"
    html = path.read_text()
    assert "<title>Analysis &lt;with details&gt;</title>" in html
    assert "First result &lt;&amp;&gt;" in html and "<td>0.67</td>" in html
    assert "<svg " in html and "<path " in html
    assert 'id="risks"' not in html
    assert "https://" not in html and "http://" not in html
    assert "<button" not in html and "<script" not in html


def test_report_rejects_svg_with_an_external_reference(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text(json.dumps({
        "sections": {"results": {"svg": '<svg><use href="https://example.invalid/fig.svg#a"/></svg>'}},
    }))
    result = run_python_script(SCRIPT, ARGUMENTS, cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    assert json.loads(result.stdout)["error_code"] == "INVALID_REPORT"
    assert not (tmp_path / "report/analysis_report.html").exists()


def test_skill_card_minimal_json_example_renders_valid_html(tmp_path: Path) -> None:
    mod = _load_render_report_module()
    _, body = _split_card(SKILL_MD.read_text(encoding="utf-8"))
    section = _extract_section(body, "调用哪个脚本")
    for field in ("title", "sections", "paragraphs", "table", "svg", *mod.SECTIONS):
        assert field in section, f"missing field documentation for {field!r} in deliverables SKILL.md"

    raw_example = _extract_card_json_example(body)
    payload = json.loads(raw_example)
    _assert_minimal_example_shape(payload)

    (tmp_path / "card_example.json").write_text(raw_example, encoding="utf-8")
    result = run_python_script(SCRIPT, ["--input", "card_example.json", "--out-dir", "out"], cwd=tmp_path)
    assert result.returncode == 0 and result.stderr == "", result.stdout
    out_data = json.loads(result.stdout)
    assert out_data["ok"] is True
    html = Path(out_data["data"]["path"]).read_text(encoding="utf-8")
    assert payload["title"] in html
    assert "<p>" in html and "<table>" in html and "<svg " in html


def test_help_epilog_documents_sections_example_and_renders_cleanly(tmp_path: Path) -> None:
    mod = _load_render_report_module()
    help_proc = run_python_script(SCRIPT, ["--help"], cwd=tmp_path)
    assert help_proc.returncode == 0 and help_proc.stderr == ""
    for token in ("title", "sections", "paragraphs", "table", "svg", *mod.SECTIONS):
        assert token in help_proc.stdout, f"missing {token!r} in --help output"

    raw_example = _extract_help_json_example(help_proc.stdout)
    payload = json.loads(raw_example)
    _assert_minimal_example_shape(payload)

    (tmp_path / "help_example.json").write_text(raw_example, encoding="utf-8")
    result = run_python_script(SCRIPT, ["--input", "help_example.json", "--out-dir", "out"], cwd=tmp_path)
    assert result.returncode == 0 and result.stderr == "", result.stdout
    out_data = json.loads(result.stdout)
    assert out_data["ok"] is True
    assert Path(out_data["data"]["path"]).is_file()


def test_svg_whitelist_matches_between_code_help_and_skill_card(tmp_path: Path) -> None:
    mod = _load_render_report_module()
    _, body = _split_card(SKILL_MD.read_text(encoding="utf-8"))
    help_proc = run_python_script(SCRIPT, ["--help"], cwd=tmp_path)
    assert help_proc.returncode == 0

    mismatches = _whitelist_mismatches(mod.SVG_TAGS, mod.SVG_ATTRIBUTES, body, help_proc.stdout)
    assert mismatches == [], "\n".join(mismatches)

    section = _extract_section(body, "调用哪个脚本")
    for text in (section, help_proc.stdout):
        for needle in ("xlink:href", "href", "fill", "stroke", "clip-path", "url(#"):
            assert needle in text, f"missing SVG constraint {needle!r}"


def test_svg_whitelist_guard_detects_code_doc_mismatch(tmp_path: Path) -> None:
    mod = _load_render_report_module()
    _, body = _split_card(SKILL_MD.read_text(encoding="utf-8"))
    help_proc = run_python_script(SCRIPT, ["--help"], cwd=tmp_path)
    assert help_proc.returncode == 0

    assert _whitelist_mismatches(mod.SVG_TAGS, mod.SVG_ATTRIBUTES, body, help_proc.stdout) == []

    # Simulate changing code constants without updating docs (T-5).
    assert _whitelist_mismatches(mod.SVG_TAGS | {"marker"}, mod.SVG_ATTRIBUTES, body, help_proc.stdout)
    assert _whitelist_mismatches(mod.SVG_TAGS, mod.SVG_ATTRIBUTES - {"href"}, body, help_proc.stdout)
    assert _whitelist_mismatches(mod.SVG_TAGS, mod.SVG_ATTRIBUTES, body.replace("`clipPath`", ""), help_proc.stdout)
    assert _whitelist_mismatches(
        mod.SVG_TAGS, mod.SVG_ATTRIBUTES, body, help_proc.stdout.replace("aria-label", ""),
    )


def test_deliverables_skill_card_within_budget_and_structure() -> None:
    _, body = _split_card(SKILL_MD.read_text(encoding="utf-8"))
    assert len(body) <= SKILL_PROCEDURE_MAX_CHARS
    errors = validate_card(SKILLS_ROOT / "deliverables", skills_root=SKILLS_ROOT, tests_skills_root=TESTS_SKILLS_ROOT)
    assert errors == [], "\n".join(errors)


def _render_with_lang(tmp_path: Path, extra: list[str]) -> str:
    (tmp_path / "report.json").write_text(json.dumps({
        "title": "Lang check",
        "sections": {
            "summary": {"paragraphs": ["x"]},
            "qc": {"paragraphs": ["y"]},
            "limitations": {"paragraphs": ["z"]},
        },
    }))
    result = run_python_script(SCRIPT, [*ARGUMENTS, *extra], cwd=tmp_path)
    assert result.returncode == 0 and result.stderr == "", result.stdout
    return Path(json.loads(result.stdout)["data"]["path"]).read_text(encoding="utf-8")


def test_render_report_lang_en_uses_english_headings_and_html_lang(tmp_path: Path) -> None:
    html = _render_with_lang(tmp_path, ["--lang", "en"])
    assert '<html lang="en">' in html
    assert "<h2>Executive summary</h2>" in html and "<h2>Quality control</h2>" in html
    assert "<h2>Limitations</h2>" in html
    assert "执行摘要" not in html and "质量控制" not in html


def test_render_report_lang_zh_uses_chinese_headings_and_html_lang(tmp_path: Path) -> None:
    html = _render_with_lang(tmp_path, ["--lang", "zh"])
    assert '<html lang="zh-CN">' in html
    assert "<h2>执行摘要</h2>" in html and "<h2>质量控制</h2>" in html and "<h2>限制</h2>" in html
    assert "Executive summary" not in html


def test_render_report_default_lang_keeps_the_chinese_convention(tmp_path: Path) -> None:
    html = _render_with_lang(tmp_path, [])
    assert '<html lang="zh-CN">' in html and "<h2>执行摘要</h2>" in html


def test_render_report_rejects_an_unknown_lang(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text(json.dumps({"sections": {"summary": {"paragraphs": ["x"]}}}))
    result = run_python_script(SCRIPT, [*ARGUMENTS, "--lang", "fr"], cwd=tmp_path)
    assert result.returncode != 0


def test_render_report_default_title_follows_lang(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text(json.dumps({"sections": {"summary": {"paragraphs": ["x"]}}}))
    result = run_python_script(SCRIPT, [*ARGUMENTS, "--lang", "en"], cwd=tmp_path)
    assert result.returncode == 0, result.stdout
    html = Path(json.loads(result.stdout)["data"]["path"]).read_text(encoding="utf-8")
    assert "<title>Experiment analysis report</title>" in html
    assert "<h1>Experiment analysis report</h1>" in html
    assert "实验结果分析报告" not in html
    zh = _render_with_lang(tmp_path, [])
    assert "<title>Lang check</title>" in zh
    (tmp_path / "report.json").write_text(json.dumps({"sections": {"summary": {"paragraphs": ["x"]}}}))
    result = run_python_script(SCRIPT, ARGUMENTS, cwd=tmp_path)
    page = Path(json.loads(result.stdout)["data"]["path"]).read_text(encoding="utf-8")
    assert "<title>实验结果分析报告</title>" in page


def _render_figure_html(tmp_path: Path, section: dict, extra: list[str] | None = None) -> str:
    (tmp_path / "report.json").write_text(json.dumps({"sections": {"results": section}}), encoding="utf-8")
    result = run_python_script(SCRIPT, [*ARGUMENTS, *(extra or [])], cwd=tmp_path)
    assert result.returncode == 0, result.stdout
    return Path(json.loads(result.stdout)["data"]["path"]).read_text(encoding="utf-8")


def test_figure_without_a_title_gets_a_default_caption_and_svg_title(tmp_path: Path) -> None:
    html = _render_figure_html(tmp_path, {"svg": '<svg viewBox="0 0 10 10"><path d="M0 0L10 10"/></svg>'})
    assert "<figcaption>图：关键结果</figcaption>" in html
    assert "<title>图：关键结果</title>" in html.split("<svg", 1)[1]
    assert 'aria-label="图：关键结果"' in html


def test_figure_title_is_rendered_as_caption_and_svg_title(tmp_path: Path) -> None:
    html = _render_figure_html(tmp_path, {
        "svg": '<svg viewBox="0 0 10 10"><path d="M0 0L10 10"/></svg>',
        "svg_title": "火山图：上调 12 个蛋白",
    })
    assert "<figcaption>火山图：上调 12 个蛋白</figcaption>" in html
    assert "<title>火山图：上调 12 个蛋白</title>" in html.split("<svg", 1)[1]


def test_figure_keeps_an_existing_svg_title_as_caption(tmp_path: Path) -> None:
    html = _render_figure_html(tmp_path, {
        "svg": '<svg viewBox="0 0 10 10"><title>Venn 图：交集 5</title><path d="M0 0L10 10"/></svg>',
    })
    assert "<figcaption>Venn 图：交集 5</figcaption>" in html
    assert html.count("<title>Venn 图：交集 5</title>") == 1


def test_english_report_uses_an_english_default_figure_title(tmp_path: Path) -> None:
    html = _render_figure_html(
        tmp_path, {"svg": '<svg viewBox="0 0 10 10"><path d="M0 0L10 10"/></svg>'}, ["--lang", "en"],
    )
    assert "<figcaption>Figure: Key results</figcaption>" in html


def test_blank_figure_title_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text(json.dumps({"sections": {"results": {
        "svg": '<svg viewBox="0 0 10 10"><path d="M0 0L10 10"/></svg>', "svg_title": "  ",
    }}}), encoding="utf-8")
    result = run_python_script(SCRIPT, ARGUMENTS, cwd=tmp_path)
    assert json.loads(result.stdout)["error_code"] == "INVALID_REPORT"


def test_skill_card_requires_every_figure_to_name_its_type_and_point() -> None:
    _, body = _split_card(SKILL_MD.read_text(encoding="utf-8"))
    assert "图题" in body and "火山图：" in body and "<title>" in body and "手拼" in body
