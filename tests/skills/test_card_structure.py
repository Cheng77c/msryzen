"""Progressive structure enforcement for skill cards declaring ``card-type`` (L5S section 5.4)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml

from tests.skills.conftest import (
    SKILLS_ROOT,
    TESTS_SKILLS_ROOT,
    run_python_script,
    write_skill_card,
    write_skill_script,
)
from topdown_agent.agent.prompt_budget import (
    SKILL_CODE_BLOCK_MAX_LINES,
    SKILL_KNOWLEDGE_MAX_CHARS,
    SKILL_MAIN_MAX_LINES,
    SKILL_PROCEDURE_MAX_CHARS,
    SKILL_STEP_LIST_MAX,
    SKILL_SUBAGENT_MAX_CHARS,
)

PROCEDURE_SECTIONS = ("何时使用", "调用哪个脚本", "结果怎么解读", "失败码含义")
KNOWLEDGE_REQUIRED = ("何时使用", "结果怎么解读")
VALID_CARD_TYPES = frozenset({"procedure", "knowledge", "vendored"})

_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")
_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_RE = re.compile(r"^###\s+(.+?)\s*$")
_STEP_RE = re.compile(r"^\s*\d+\.")
_SCRIPT_REF_RE = re.compile(r"(?:(?P<pkg>[a-z0-9]+(?:-[a-z0-9]+)*)/)?scripts/(?P<name>[A-Za-z0-9_.-]*[A-Za-z0-9_-])")
_CODE_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9_]{1,}\b")
_TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+\s*$")

_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kingdom p50", re.compile(r"kingdom\s+p50", re.IGNORECASE)),
    ("典型分布", re.compile(r"典型分布")),
    ("sources:.*corpus", re.compile(r"sources:.*corpus", re.IGNORECASE)),
    ("真实教训", re.compile(r"真实教训")),
    ("真实例子", re.compile(r"真实例子")),
    ("CRITICAL", re.compile(r"\bCRITICAL\b")),
    ("MANDATORY", re.compile(r"\bMANDATORY\b")),
    ("铁律", re.compile(r"铁律")),
    ("最高", re.compile(r"最高")),
)


def _split_card(text: str) -> tuple[dict[str, object], str]:
    if not text.startswith("---\n"):
        raise ValueError("SKILL.md missing frontmatter")
    end = text.find("\n---", 4)
    if end == -1:
        raise ValueError("SKILL.md frontmatter not terminated")
    data = yaml.safe_load(text[4:end]) or {}
    if not isinstance(data, dict):
        raise ValueError("SKILL.md frontmatter must be a mapping")
    body = text[end + 4 :]
    return data, body[1:] if body.startswith("\n") else body


def opted_in_cards(skills_root: Path = SKILLS_ROOT) -> list[Path]:
    """Return skill directories whose ``SKILL.md`` sets ``metadata.card-type``."""
    cards: list[Path] = []
    for skill_dir in sorted(p for p in skills_root.iterdir() if p.is_dir()):
        skill_md = skill_dir / "SKILL.md"
        if skill_dir.name.startswith("_") or not skill_md.is_file():
            continue
        data, _ = _split_card(skill_md.read_text(encoding="utf-8"))
        meta = data.get("metadata")
        if isinstance(meta, dict) and meta.get("card-type") is not None:
            cards.append(skill_dir)
    return cards


def _scan_markdown(body: str) -> tuple[list[str], int, int, bool]:
    """Return ``(h2_headings, max_step_run, max_code_lines, unclosed_fence)``."""
    h2s: list[str] = []
    step_run, max_step_run, max_code = 0, 0, 0
    fence_char, fence_len, code_lines = "", 0, 0

    for line in body.splitlines():
        if fence_char:
            stripped = line.strip()
            if stripped.startswith(fence_char * fence_len) and set(stripped) == {fence_char}:
                max_code = max(max_code, code_lines)
                fence_char, fence_len, code_lines = "", 0, 0
            else:
                code_lines += 1
            continue
        fence = _FENCE_RE.match(line)
        if fence:
            fence_char, fence_len, code_lines = fence.group(2)[0], len(fence.group(2)), 0
            if not fence.group(1):
                step_run = 0
            continue
        h2 = _H2_RE.match(line)
        if h2:
            h2s.append(h2.group(1))
            step_run = 0
        elif _STEP_RE.match(line):
            step_run += 1
            max_step_run = max(max_step_run, step_run)
        elif line.strip() and not line.startswith((" ", "\t")):
            step_run = 0

    return h2s, max_step_run, max_code, bool(fence_char)


def _entry_scripts(skill_dir: Path, *, vendored: bool) -> list[Path]:
    scripts_dir = skill_dir / "scripts"
    if not scripts_dir.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(scripts_dir.iterdir()):
        if not path.is_file() or path.name.startswith("_"):
            continue
        if not vendored or _is_cli_script(path):
            out.append(path)
    return out


def _is_cli_script(path: Path) -> bool:
    if path.suffix != ".py":
        return False
    source = path.read_text(encoding="utf-8", errors="replace")
    return "argparse" in source and "__main__" in source


def _has_test_reference(skill_name: str, script_name: str, tests_skills_root: Path) -> bool:
    for candidate_dir in (skill_name.replace("-", "_"), skill_name):
        test_dir = tests_skills_root / candidate_dir
        if not test_dir.is_dir():
            continue
        for test_file in sorted(test_dir.glob("test_*.py")):
            if script_name in test_file.read_text(encoding="utf-8"):
                return True
    return False


def _check_scripts(
    skill_dir: Path,
    body: str,
    skills_root: Path,
    tests_skills_root: Path,
    *,
    vendored: bool,
    platform_only: bool = False,
) -> list[str]:
    errors: list[str] = []
    entries = _entry_scripts(skill_dir, vendored=vendored)
    if platform_only:
        for script in entries:
            if script.name in body:
                errors.append(f"platform-action card must not expose script invocation: {script.name}")
    else:
        for match in _SCRIPT_REF_RE.finditer(body):
            pkg, name = match.group("pkg"), match.group("name")
            target_dir = skills_root / pkg if pkg and (skills_root / pkg).is_dir() else skill_dir
            if not (target_dir / "scripts" / name).is_file():
                errors.append(f"referenced script missing: {match.group(0)}")

    for script in entries:
        if not platform_only and script.name not in body:
            errors.append(f"entry script not mentioned in card: {script.name}")
        if script.suffix == ".py":
            proc = run_python_script(script, ["--help"], cwd=skill_dir, pythonpath="")
            if proc.returncode != 0:
                errors.append(f"{script.name} --help exited {proc.returncode}")
        if not _has_test_reference(skill_dir.name, script.name, tests_skills_root):
            expected_dir = skill_dir.name.replace("-", "_")
            errors.append(f"{script.name} has no test reference under tests/skills/{expected_dir}/")
    return errors


def _extract_section(body: str, title: str) -> str:
    lines: list[str] = []
    in_section = False
    in_fence = False
    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            if in_section:
                lines.append(line)
            continue
        h2 = None if in_fence else _H2_RE.match(line)
        if h2 and in_section:
            break
        if h2:
            in_section = h2.group(1) == title
            continue
        if in_section:
            lines.append(line)
    return "\n".join(lines)


def _is_script_source(cell: str, script_names: set[str]) -> bool:
    if any(name in cell for name in script_names):
        return True
    return any(marker in cell for marker in (".py", ".sh", ".R", "脚本"))


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_error_table_rows(
    lines: list[str],
    start: int,
    script_names: set[str],
) -> tuple[set[str], int]:
    headers = [h.lower() for h in _split_table_row(lines[start])]
    code_col = next((i for i, h in enumerate(headers) if "码" in h or "code" in h), 0)
    src_col = next((i for i, h in enumerate(headers) if "来自" in h or "source" in h or "脚本" in h), None)
    codes: set[str] = set()
    idx = start + 2
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        cells = _split_table_row(lines[idx])
        src_ok = src_col is None or (src_col < len(cells) and _is_script_source(cells[src_col], script_names))
        if src_ok and code_col < len(cells):
            codes.update(_CODE_TOKEN_RE.findall(cells[code_col]))
        idx += 1
    return codes, idx


def _extract_card_error_codes(body: str, script_names: set[str]) -> set[str]:
    section = _extract_section(body, "失败码含义")
    if not section:
        return set()
    codes: set[str] = set()
    in_platform_sub = False
    lines = section.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        h3 = _H3_RE.match(line)
        if h3:
            in_platform_sub = "平台" in h3.group(1)
        elif (
            not in_platform_sub
            and idx + 1 < len(lines)
            and line.strip().startswith("|")
            and _TABLE_SEP_RE.match(lines[idx + 1].strip())
        ):
            table_codes, idx = _parse_error_table_rows(lines, idx, script_names)
            codes.update(table_codes)
            continue
        idx += 1
    return codes


def _emit_error_code_arg(node: ast.Call) -> ast.expr | None:
    for kw in node.keywords:
        if kw.arg == "error_code":
            return kw.value
    return node.args[0] if node.args else None


def _extract_ast_error_codes(scripts_dir: Path) -> tuple[set[str], list[str]]:
    if not scripts_dir.is_dir():
        return set(), []
    codes: set[str] = set()
    errors: list[str] = []
    for script in sorted(scripts_dir.glob("*.py")):
        if script.name.startswith("_"):
            continue
        tree = ast.parse(script.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_emit = (isinstance(fn, ast.Name) and fn.id == "emit_error") or (
                isinstance(fn, ast.Attribute) and fn.attr == "emit_error"
            )
            if not is_emit:
                continue
            arg = _emit_error_code_arg(node)
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                codes.add(arg.value)
            else:
                errors.append(f"{script.name}: emit_error() error_code must be a string literal")
    return codes, errors


def _check_headings(h2s: list[str], card_type: str, has_own_scripts: bool) -> list[str]:
    if card_type == "procedure":
        if tuple(h2s) != PROCEDURE_SECTIONS:
            return [f"procedure H2 headings must be {list(PROCEDURE_SECTIONS)}, got {h2s}"]
        return []
    errors: list[str] = []
    unexpected = [h for h in h2s if h not in PROCEDURE_SECTIONS]
    if unexpected:
        errors.append(f"unexpected H2 headings: {unexpected}")
    if len(h2s) != len(set(h2s)):
        errors.append(f"duplicate H2 headings: {h2s}")
    if [s for s in PROCEDURE_SECTIONS if s in h2s] != h2s:
        errors.append(f"H2 headings out of order: {h2s}")
    for req in KNOWLEDGE_REQUIRED:
        if req not in h2s:
            errors.append(f"missing required H2 heading: {req}")
    if has_own_scripts:
        for req in ("调用哪个脚本", "失败码含义"):
            if req not in h2s:
                errors.append(f"knowledge card with scripts missing H2 heading: {req}")
    return errors


def _check_frontmatter_and_limits(
    data: dict[str, object],
    meta: dict[str, object],
    body: str,
    full_text: str,
    has_scripts_dir: bool,
) -> list[str]:
    errors: list[str] = []
    card_type = str(meta.get("card-type", ""))
    if not isinstance(meta.get("pack"), str) or not str(meta["pack"]).strip():
        errors.append("metadata.pack is required")
    if has_scripts_dir:
        comp = data.get("compatibility")
        if not isinstance(comp, str) or not comp.strip():
            errors.append("compatibility is required when scripts/ exists")

    char_limit = SKILL_PROCEDURE_MAX_CHARS if card_type == "procedure" else SKILL_KNOWLEDGE_MAX_CHARS
    if len(body) > char_limit:
        errors.append(f"body length {len(body)} exceeds {char_limit}")
    line_count = len(full_text.splitlines())
    if line_count > SKILL_MAIN_MAX_LINES:
        errors.append(f"total lines {line_count} exceeds {SKILL_MAIN_MAX_LINES}")
    return errors


def validate_card(
    skill_dir: Path,
    *,
    skills_root: Path = SKILLS_ROOT,
    tests_skills_root: Path = TESTS_SKILLS_ROOT,
) -> list[str]:
    """Validate one opted-in skill card against L5S section 5.4 and return errors."""
    full_text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    data, body = _split_card(full_text)
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    card_type = meta.get("card-type")
    if card_type not in VALID_CARD_TYPES:
        return [f"invalid metadata.card-type: {card_type!r}"]

    if card_type == "vendored":
        errors: list[str] = []
        line_count = len(full_text.splitlines())
        if line_count > SKILL_MAIN_MAX_LINES:
            errors.append(f"total lines {line_count} exceeds {SKILL_MAIN_MAX_LINES}")
        errors.extend(_check_scripts(skill_dir, body, skills_root, tests_skills_root, vendored=True))
        return errors

    own_scripts = _entry_scripts(skill_dir, vendored=False)
    errors = _check_frontmatter_and_limits(data, meta, body, full_text, bool(own_scripts))
    h2s, max_steps, max_code, unclosed = _scan_markdown(body)
    errors.extend(_check_headings(h2s, str(card_type), bool(own_scripts)))
    if max_steps > SKILL_STEP_LIST_MAX:
        errors.append(f"consecutive numbered steps {max_steps} exceeds {SKILL_STEP_LIST_MAX}")
    if max_code > SKILL_CODE_BLOCK_MAX_LINES:
        errors.append(f"code block lines {max_code} exceeds {SKILL_CODE_BLOCK_MAX_LINES}")
    if unclosed:
        errors.append("unclosed fenced code block")

    sub_md = skill_dir / "SUBAGENT.md"
    sub_text = sub_md.read_text(encoding="utf-8") if sub_md.is_file() else None
    sub_body = (_split_card(sub_text)[1] if sub_text and sub_text.startswith("---\n") else sub_text)
    if sub_text is not None and sub_body is not None:
        if len(sub_text) > SKILL_SUBAGENT_MAX_CHARS:
            errors.append(f"SUBAGENT.md length {len(sub_text)} exceeds {SKILL_SUBAGENT_MAX_CHARS}")
        if len(sub_text.splitlines()) > SKILL_MAIN_MAX_LINES:
            errors.append(f"SUBAGENT.md lines {len(sub_text.splitlines())} exceeds {SKILL_MAIN_MAX_LINES}")
        _, s_steps, s_code, s_unclosed = _scan_markdown(sub_body)
        if s_steps > SKILL_STEP_LIST_MAX:
            errors.append(f"SUBAGENT.md consecutive steps {s_steps} exceeds {SKILL_STEP_LIST_MAX}")
        if s_code > SKILL_CODE_BLOCK_MAX_LINES:
            errors.append(f"SUBAGENT.md code block lines {s_code} exceeds {SKILL_CODE_BLOCK_MAX_LINES}")
        if s_unclosed:
            errors.append("SUBAGENT.md unclosed fenced code block")

    platform_only = meta.get("script-invocation") == "platform"
    script_target = sub_body if sub_body is not None else body
    errors.extend(
        _check_scripts(
            skill_dir, script_target, skills_root, tests_skills_root, vendored=False, platform_only=platform_only,
        )
    )
    script_codes, ast_errors = _extract_ast_error_codes(skill_dir / "scripts")
    errors.extend(ast_errors)
    if not platform_only:
        card_codes = _extract_card_error_codes(script_target, {p.name for p in own_scripts})
        if script_codes - card_codes:
            errors.append(f"script error codes missing from card table: {sorted(script_codes - card_codes)}")
        if card_codes - script_codes:
            errors.append(f"card table error codes missing from scripts: {sorted(card_codes - script_codes)}")

    for label, pattern in _BANNED_PATTERNS:
        if pattern.search(full_text) or (sub_text is not None and pattern.search(sub_text)):
            errors.append(f"banned pattern matched: {label}")
    return errors


def test_opted_in_shipped_cards_pass_structure_checks() -> None:
    from topdown_agent.runtime import skills

    assert (SKILLS_ROOT / "tool-integration" / "SUBAGENT.md").is_file()
    card_dirs = list(opted_in_cards(SKILLS_ROOT))
    seen = set(card_dirs)
    for manifest in skills.discover().values():
        if manifest.dir not in seen and "card-type" in manifest.metadata:
            card_dirs.append(manifest.dir)
            seen.add(manifest.dir)
    for skill_dir in card_dirs:
        errors = validate_card(skill_dir, skills_root=SKILLS_ROOT, tests_skills_root=TESTS_SKILLS_ROOT)
        assert errors == [], f"{skill_dir.name}:\n" + "\n".join(errors)


def test_subagent_card_over_limit_turns_red(tmp_path: Path) -> None:
    proc_dir, skills_dir, tests_dir = _valid_procedure_card(tmp_path)
    (proc_dir / "SUBAGENT.md").write_text("x" * (SKILL_SUBAGENT_MAX_CHARS + 1), encoding="utf-8")
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("SUBAGENT.md length" in e for e in errs)


def _valid_procedure_card(tmp_path: Path) -> tuple[Path, Path, Path]:
    skills_dir = tmp_path / "skills"
    tests_dir = tmp_path / "tests_skills"
    (tests_dir / "demo_proc").mkdir(parents=True)
    (tests_dir / "demo_proc" / "test_run_demo.py").write_text("# tests run_demo.py\n", encoding="utf-8")

    fm = (
        "name: demo-proc\n"
        "description: Demo procedure card.\n"
        "compatibility: Python 3\n"
        "metadata:\n"
        "  pack: platform\n"
        "  card-type: procedure\n"
        "  sources: design/L5-skills-scripting.md\n"
    )
    body = (
        "## 何时使用\n\n- 适用：需要执行示例脚本。\n\n"
        "## 调用哪个脚本\n\n"
        "```bash\npython scripts/run_demo.py --input a.tsv\n```\n\n"
        "## 结果怎么解读\n\n- 只读 ok 与 data。\n\n"
        "## 失败码含义\n\n"
        "| 码 | 来自 | 含义 | 下一步 |\n|---|---|---|---|\n"
        "| `INPUT_MISSING` | `run_demo.py` | 缺少输入 | 传入有效文件 |\n"
        "| `PLATFORM_DENIED` | `register_toolpack` | 平台拒绝 | 检查权限 |\n"
    )
    skill_dir = write_skill_card(skills_dir, "demo-proc", fm, body)
    write_skill_script(
        skill_dir,
        "run_demo.py",
        "import argparse\n"
        "def emit_error(code, msg, nxt):\n    return 1\n"
        "def main():\n"
        "    p = argparse.ArgumentParser()\n"
        "    p.add_argument('--input', required=True)\n"
        "    p.parse_args()\n"
        "    return emit_error('INPUT_MISSING', 'missing', 'provide input')\n"
        "if __name__ == '__main__':\n    raise SystemExit(main())\n",
    )
    return skill_dir, skills_dir, tests_dir


def test_valid_procedure_knowledge_and_vendored_cards_pass(tmp_path: Path) -> None:
    proc_dir, skills_dir, tests_dir = _valid_procedure_card(tmp_path)
    assert validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir) == []

    know_fm = "name: demo-know\ndescription: Knowledge.\nmetadata:\n  pack: topdown\n  card-type: knowledge\n"
    know_body = "## 何时使用\n\n- 适用：解读指标。\n\n## 结果怎么解读\n\n- 结合上下文判断。\n"
    know_dir = write_skill_card(skills_dir, "demo-know", know_fm, know_body)
    assert validate_card(know_dir, skills_root=skills_dir, tests_skills_root=tests_dir) == []

    vend_fm = "name: demo-vend\ndescription: Vendored.\nmetadata:\n  pack: stats\n  card-type: vendored\n"
    vend_body = "# Custom Upstream Heading\n\nUse `scripts/cli_tool.py`.\n"
    vend_dir = write_skill_card(skills_dir, "demo-vend", vend_fm, vend_body)
    write_skill_script(
        vend_dir,
        "cli_tool.py",
        "import argparse\np = argparse.ArgumentParser()\np.parse_args()\n"
        "if __name__ == '__main__':\n    pass\n",
    )
    write_skill_script(vend_dir, "snippet.py", "x = 1 + 1\n")
    (tests_dir / "demo_vend").mkdir(parents=True)
    (tests_dir / "demo_vend" / "test_cli_tool.py").write_text("# covers cli_tool.py\n", encoding="utf-8")
    assert validate_card(vend_dir, skills_root=skills_dir, tests_skills_root=tests_dir) == []


def test_card_structure_turns_red_on_frontmatter_and_layout_violations(tmp_path: Path) -> None:
    proc_dir, skills_dir, tests_dir = _valid_procedure_card(tmp_path)
    skill_md = proc_dir / "SKILL.md"
    orig = skill_md.read_text(encoding="utf-8")

    # Missing pack and compatibility
    no_meta = orig.replace("  pack: platform\n", "").replace("compatibility: Python 3\n", "")
    skill_md.write_text(no_meta, encoding="utf-8")
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("pack" in e for e in errs) and any("compatibility" in e for e in errs)

    # Wrong H2 heading / order
    skill_md.write_text(orig + "\n## 额外章节\n\ntext\n", encoding="utf-8")
    assert validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)

    # Exceeds body char limit (4000) and line limit (500)
    skill_md.write_text(orig + ("x" * 4100), encoding="utf-8")
    assert any("body length" in e for e in validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir))
    skill_md.write_text(orig + ("\n" * 510), encoding="utf-8")
    assert any("total lines" in e for e in validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir))

    # Over 5 consecutive numbered items and over 8 code block lines
    six_steps = "\n".join(f"{i}. step {i}" for i in range(1, 7))
    nine_lines = "```bash\n" + "\n".join(f"echo {i}" for i in range(9)) + "\n```"
    skill_md.write_text(orig.replace("- 适用：需要执行示例脚本。", f"{six_steps}\n\n{nine_lines}"), encoding="utf-8")
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("numbered steps" in e for e in errs) and any("code block lines" in e for e in errs)


def test_card_structure_turns_red_on_script_and_error_code_mismatches(tmp_path: Path) -> None:
    proc_dir, skills_dir, tests_dir = _valid_procedure_card(tmp_path)
    skill_md = proc_dir / "SKILL.md"
    orig = skill_md.read_text(encoding="utf-8")

    # Missing referenced script
    skill_md.write_text(orig.replace("scripts/run_demo.py", "scripts/run_demo.py scripts/ghost.py"), encoding="utf-8")
    assert any("ghost.py" in e for e in validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir))

    # Unmentioned entry script, failing --help, and missing test reference
    write_skill_script(proc_dir, "extra_tool.py", "import sys; sys.exit(1)\n")
    skill_md.write_text(orig, encoding="utf-8")
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("not mentioned" in e for e in errs)
    assert any("--help" in e for e in errs)
    assert any("no test reference" in e for e in errs)
    (proc_dir / "scripts" / "extra_tool.py").unlink()

    # Bidirectional error code mismatch
    skill_md.write_text(orig.replace("`INPUT_MISSING`", "`OTHER_CODE`"), encoding="utf-8")
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("INPUT_MISSING" in e for e in errs) and any("OTHER_CODE" in e for e in errs)


@pytest.mark.parametrize(
    "poison",
    [
        "kingdom p50",
        "典型分布",
        "sources: corpus_analysis_findings",
        "真实教训",
        "真实例子",
        "CRITICAL",
        "MANDATORY",
        "铁律",
        "最高",
    ],
)
def test_card_structure_turns_red_on_banned_patterns(tmp_path: Path, poison: str) -> None:
    proc_dir, skills_dir, tests_dir = _valid_procedure_card(tmp_path)
    skill_md = proc_dir / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + f"\n{poison}\n", encoding="utf-8")
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("banned pattern" in e for e in errs), poison


def test_vendored_card_checks_line_limit_only_not_four_sections(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    tests_dir = tmp_path / "tests_skills"
    vend_fm = "name: v\ndescription: v\nmetadata:\n  pack: stats\n  card-type: vendored\n"
    vend_dir = write_skill_card(skills_dir, "v", vend_fm, "\n".join(["line"] * 505))
    errs = validate_card(vend_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("total lines" in e for e in errs)


@pytest.mark.parametrize(
    ("body", "expected_substr"),
    [
        (
            "## 何时使用\n\n- a\n\n## 额外章节\n\n- b\n\n## 结果怎么解读\n\n- c\n",
            "unexpected H2 headings",
        ),
        (
            "## 何时使用\n\n- a\n\n## 何时使用\n\n- b\n\n## 结果怎么解读\n\n- c\n",
            "duplicate H2 headings",
        ),
        (
            "## 结果怎么解读\n\n- a\n\n## 何时使用\n\n- b\n",
            "H2 headings out of order",
        ),
        (
            "## 何时使用\n\n- a\n",
            "missing required H2 heading",
        ),
    ],
)
def test_knowledge_card_turns_red_on_h2_violations(
    tmp_path: Path,
    body: str,
    expected_substr: str,
) -> None:
    skills_dir = tmp_path / "skills"
    tests_dir = tmp_path / "tests_skills"
    fm = "name: k\ndescription: k\nmetadata:\n  pack: topdown\n  card-type: knowledge\n"
    know_dir = write_skill_card(skills_dir, "k", fm, body)
    errs = validate_card(know_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any(expected_substr in e for e in errs), errs


def test_knowledge_card_with_scripts_requires_script_and_error_sections(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    tests_dir = tmp_path / "tests_skills"
    (tests_dir / "ks").mkdir(parents=True)
    (tests_dir / "ks" / "test_run_k.py").write_text("# run_k.py\n", encoding="utf-8")
    fm = (
        "name: ks\ndescription: ks\ncompatibility: Python 3\n"
        "metadata:\n  pack: topdown\n  card-type: knowledge\n"
    )
    body = "## 何时使用\n\n- use `scripts/run_k.py`\n\n## 结果怎么解读\n\n- ok\n"
    know_dir = write_skill_card(skills_dir, "ks", fm, body)
    write_skill_script(
        know_dir,
        "run_k.py",
        "import argparse\np = argparse.ArgumentParser()\np.parse_args()\n",
    )
    errs = validate_card(know_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert any("调用哪个脚本" in e for e in errs)
    assert any("失败码含义" in e for e in errs)


def test_card_structure_requires_literal_error_code_and_excludes_platform_subsection(tmp_path: Path) -> None:
    proc_dir, skills_dir, tests_dir = _valid_procedure_card(tmp_path)
    skill_md = proc_dir / "SKILL.md"
    orig = skill_md.read_text(encoding="utf-8")

    # Platform subsection without a source column must be excluded from script code matching.
    with_platform_sub = orig.replace(
        "| 码 | 来自 | 含义 | 下一步 |\n|---|---|---|---|\n"
        "| `INPUT_MISSING` | `run_demo.py` | 缺少输入 | 传入有效文件 |\n"
        "| `PLATFORM_DENIED` | `register_toolpack` | 平台拒绝 | 检查权限 |\n",
        "| 码 | 含义 | 下一步 |\n|---|---|---|\n"
        "| `INPUT_MISSING` | 缺少输入 | 传入有效文件 |\n\n"
        "### 平台动作\n\n"
        "| 码 | 含义 | 下一步 |\n|---|---|---|\n"
        "| `PLATFORM_DENIED` | 平台拒绝 | 检查权限 |\n",
    )
    skill_md.write_text(with_platform_sub, encoding="utf-8")
    assert validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir) == []

    # Non-literal error_code in emit_error() must fail on its own.
    no_script_rows = with_platform_sub.replace("| `INPUT_MISSING` | 缺少输入 | 传入有效文件 |\n", "")
    skill_md.write_text(no_script_rows, encoding="utf-8")
    write_skill_script(
        proc_dir,
        "run_demo.py",
        "import argparse\n"
        "def emit_error(code, msg, nxt):\n    return 1\n"
        "def main():\n"
        "    p = argparse.ArgumentParser()\n"
        "    p.add_argument('--input', required=True)\n"
        "    p.parse_args()\n"
        "    dyn = 'INPUT_MISSING'\n"
        "    return emit_error(dyn, 'missing', 'provide input')\n"
        "if __name__ == '__main__':\n    raise SystemExit(main())\n",
    )
    errs = validate_card(proc_dir, skills_root=skills_dir, tests_skills_root=tests_dir)
    assert len(errs) == 1 and "must be a string literal" in errs[0], errs
