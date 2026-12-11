#!/usr/bin/env python3
"""Render a requested analysis report as a self-contained HTML document."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import textwrap
from html import escape
from pathlib import Path
from string import Template
from xml.etree import ElementTree

skills_dir = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(skills_dir / "result-analysis" / "scripts"), str(skills_dir)]

from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir
from _write_table import atomic_text_writer

SECTIONS = {
    "summary": "执行摘要",
    "overview": "实验与数据概览",
    "qc": "质量控制",
    "results": "关键结果",
    "risks": "异常与风险",
    "method": "参数与方法解释",
    "next_steps": "建议的下一步",
    "limitations": "限制",
}
SECTIONS_EN = {
    "summary": "Executive summary",
    "overview": "Experiment and data overview",
    "qc": "Quality control",
    "results": "Key results",
    "risks": "Anomalies and risks",
    "method": "Parameters and methods",
    "next_steps": "Recommended next steps",
    "limitations": "Limitations",
}
DEFAULT_TITLES = {"zh": "实验结果分析报告", "en": "Experiment analysis report"}
FIGURE_PREFIX = {"zh": "图：", "en": "Figure: "}
LANGUAGES = {"zh": ("zh-CN", SECTIONS), "en": ("en", SECTIONS_EN)}
SVG_NS = "{http://www.w3.org/2000/svg}"
XLINK_NS = "{http://www.w3.org/1999/xlink}"
SVG_TAGS = {
    "svg", "g", "defs", "clipPath", "use", "path", "rect", "line", "circle", "ellipse", "polygon", "polyline",
    "text", "tspan", "title", "desc",
}
SVG_ATTRIBUTES = {
    "id", "viewBox", "width", "height", "x", "y", "dx", "dy", "x1", "x2", "y1", "y2", "cx", "cy", "r", "rx", "ry",
    "d", "points", "transform", "fill", "fill-opacity", "stroke", "stroke-width", "stroke-opacity", "stroke-linecap",
    "stroke-linejoin", "stroke-dasharray", "clip-path", "opacity", "text-anchor", "dominant-baseline", "font-family",
    "font-size", "font-weight", "role", "aria-label", "href",
}
LOCAL_PAINT = re.compile(r"url\(#[\w.-]+\)", re.IGNORECASE)
LOCAL_LINK = re.compile(r"#[\w.-]+")
MINIMAL_REPORT_EXAMPLE: dict[str, object] = {
    "title": "分析报告",
    "sections": {
        "summary": {
            "paragraphs": ["结果要点。"],
            "table": [["项目", "指标"], ["A", 1]],
            "svg": (
                "<svg viewBox='0 0 80 24'>"
                "<rect width='80' height='24' fill='#edf3f6'/>"
                "<text x='6' y='16' font-size='12'>A: 1</text>"
                "</svg>"
            ),
        },
    },
}


def _svg_attributes(node: ElementTree.Element) -> dict[str, str]:
    attributes = {}
    for key, value in node.attrib.items():
        key = key.removeprefix(XLINK_NS)
        if key not in SVG_ATTRIBUTES:
            raise ValueError(f"unsupported SVG attribute {key}")
        if key == "href" and not LOCAL_LINK.fullmatch(value):
            raise ValueError("SVG links must refer to IDs in the document")
        if key in {"fill", "stroke", "clip-path"} and not (
            LOCAL_PAINT.fullmatch(value) or re.fullmatch(r"[\w#.,%() \t+-]+", value) and "url" not in value.lower()
        ):
            raise ValueError("SVG paint must be a color or an internal reference")
        attributes[key] = value
    return attributes


def _inline_svg(source: str, caption: str | None, default_caption: str) -> tuple[str, str]:
    """Return the sanitized SVG and its caption; every figure carries a <title> and aria-label."""
    svg = ElementTree.fromstring(source)
    if svg.tag.removeprefix(SVG_NS) != "svg":
        raise ValueError("figure must have an svg root")
    for node in svg.iter():
        node.tag = node.tag.removeprefix(SVG_NS)
        if node.tag not in SVG_TAGS:
            raise ValueError(f"unsupported SVG element {node.tag}")
        node.attrib = _svg_attributes(node)
    title = next((child for child in svg if child.tag == "title"), None)
    if title is None:
        title = ElementTree.Element("title")
        svg.insert(0, title)
    if caption:
        title.text = caption
    elif not (title.text or "").strip():
        title.text = default_caption
    title.text = title.text.strip()
    svg.set("role", "img")
    svg.set("aria-label", title.text)
    return ElementTree.tostring(svg, encoding="unicode"), title.text


def _table(rows: list) -> str:
    if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
        raise ValueError("table must be an array of rows")
    if len(rows) < 2:
        return ""
    if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("table rows must match the header width")
    headings = "".join(f'<th scope="col">{escape(str(value))}</th>' for value in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{escape('' if value is None else str(value))}</td>" for value in row) + "</tr>"
        for row in rows[1:]
    )
    return f'<div class="table"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def _section(section: dict, figure_prefix: str = "") -> str:
    if not isinstance(section, dict) or section.keys() - {"paragraphs", "table", "svg", "svg_title"}:
        raise ValueError("sections accept paragraphs, table, svg and svg_title")
    paragraphs = section.get("paragraphs", [])
    if not isinstance(paragraphs, list) or any(not isinstance(text, str) for text in paragraphs):
        raise ValueError("paragraphs must be an array of strings")
    parts = [f"<p>{escape(text)}</p>" for text in paragraphs if text.strip()]
    if "table" in section:
        parts.append(_table(section["table"]))
    if "svg" in section:
        if not isinstance(section["svg"], str):
            raise ValueError("svg must be an SVG string")
        caption = section.get("svg_title")
        if caption is not None and (not isinstance(caption, str) or not caption.strip()):
            raise ValueError("svg_title must be a nonempty string")
        svg, caption = _inline_svg(section["svg"], caption and caption.strip(), figure_prefix)
        parts.append(f"<figure>{svg}<figcaption>{escape(caption)}</figcaption></figure>")
    return "\n".join(part for part in parts if part)


def _render(report: dict, lang: str = "zh") -> str:
    if not isinstance(report, dict) or not isinstance(report.get("sections"), dict):
        raise ValueError("report must contain a sections object")
    title = report.get("title", DEFAULT_TITLES[lang])
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a nonempty string")
    sections = report["sections"]
    if unknown := sections.keys() - SECTIONS.keys():
        raise ValueError(f"unknown sections: {', '.join(sorted(unknown))}")
    html_lang, headings = LANGUAGES[lang]
    rendered = []
    for key, heading in headings.items():
        if content := _section(sections.get(key, {}), f"{FIGURE_PREFIX[lang]}{heading}"):
            rendered.append(
                f'<details id="{key}" open><summary><h2>{heading}</h2></summary>\n{content}\n</details>'
            )
    if not rendered:
        raise ValueError("report has no populated sections")
    template = Path(__file__).resolve().parents[1] / "assets" / "report.html.tmpl"
    page = Template(template.read_text(encoding="utf-8")).substitute(title=escape(title), sections="\n".join(rendered))
    return page.replace('<html lang="zh-CN">', f'<html lang="{html_lang}">', 1)


def _help_epilog() -> str:
    tags = textwrap.fill(
        ", ".join(sorted(SVG_TAGS)), width=88, initial_indent="    ", subsequent_indent="    ",
    )
    attrs = textwrap.fill(
        ", ".join(sorted(SVG_ATTRIBUTES)), width=88, initial_indent="    ", subsequent_indent="    ",
    )
    example = json.dumps(MINIMAL_REPORT_EXAMPLE, ensure_ascii=False)
    return (
        "Input JSON schema:\n"
        "  Optional 'title' (non-empty string) and required 'sections' object.\n"
        f"  Allowed section keys: {', '.join(SECTIONS)}.\n"
        "  Each section accepts only:\n"
        "    paragraphs: array of strings (blank strings ignored)\n"
        "    table: array of rows (>=2 rows; row 0 is header, all rows same length)\n"
        "    svg: static inline <svg> string (single root <svg>, no scripts/external URLs)\n"
        "    svg_title: figure title naming type and key point; default derived from the section\n"
        "\n"
        "Minimal valid JSON example:\n"
        f"  {example}\n"
        "\n"
        "Inline SVG whitelist (all other tags/attributes fail with INVALID_REPORT):\n"
        f"  SVG tags ({len(SVG_TAGS)}):\n"
        f"{tags}\n"
        f"  SVG attributes ({len(SVG_ATTRIBUTES)}):\n"
        f"{attrs}\n"
        "  SVG constraints:\n"
        "    - xlink:href is normalized to href; href must match #<id>.\n"
        "    - fill, stroke, clip-path allow color values (no url(...)) or local url(#<id>).\n"
    )


def main(argv: list[str] | None = None) -> int:
    """Render a report input and return the path to the complete HTML file."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=_help_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="Report content as JSON.")
    parser.add_argument(
        "--out-dir",
        default=str(Path(tempfile.gettempdir()) / "deliverables"),
        help="Directory for analysis_report.html.",
    )
    parser.add_argument(
        "--lang", choices=sorted(LANGUAGES), default="zh",
        help="Report language: section headings and html lang (default zh).",
    )
    args = parser.parse_args(argv)
    try:
        out_dir = resolve_out_dir(args.out_dir)
    except OutPathError as exc:
        return emit_error("OUT_PATH_OUTSIDE_WORKSPACE", str(exc), "Use a workspace-relative directory or /tmp.")
    try:
        content = _render(json.loads(args.input.read_text(encoding="utf-8")), args.lang)
    except (OSError, ValueError, ElementTree.ParseError) as exc:
        return emit_error("INVALID_REPORT", str(exc), "Check the section schema and use static, local SVG.")
    path = out_dir / "analysis_report.html"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with atomic_text_writer(path) as handle:
            handle.write(content)
    except OSError as exc:
        return emit_error("OUTPUT_WRITE_FAILED", str(exc), "Choose a writable output directory.")
    return emit_ok({"path": str(path)}, next="Check the rendered evidence before registering the report.")


if __name__ == "__main__":
    raise SystemExit(main())
