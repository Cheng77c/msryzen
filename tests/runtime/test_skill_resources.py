"""Level-3 (resources) of the Agent Skills spec: scripts/references/assets.

Progressive disclosure invariant: resource *paths* enter the model context,
resource *contents* never do.
"""
import os
from pathlib import Path

from topdown_agent.runtime.knowledge_loader import load_card
from topdown_agent.runtime.skills import (
    discover,
    render_skill_for_llm,
    reset_cache_for_tests,
)


def _mk_skill(base: Path, name: str) -> Path:
    d = base / name
    (d / "scripts").mkdir(parents=True)
    (d / "references").mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: %s\ndescription: test skill\n---\n\n# body\n" % name,
        encoding="utf-8",
    )
    (d / "scripts" / "ebayes.py").write_text("# impl\n", encoding="utf-8")
    (d / "references" / "notes.md").write_text("notes\n", encoding="utf-8")
    return d


def test_resources_are_discovered(tmp_path):
    _mk_skill(tmp_path, "interp-stats")
    reset_cache_for_tests()
    m = discover(base_dir=tmp_path)["interp-stats"]
    assert "scripts/ebayes.py" in m.resources
    assert "references/notes.md" in m.resources


def test_resources_are_relative_and_sorted(tmp_path):
    d = _mk_skill(tmp_path, "s")
    (d / "scripts" / "a.py").write_text("", encoding="utf-8")
    reset_cache_for_tests()
    m = discover(base_dir=tmp_path)["s"]
    assert m.resources == ["references/notes.md", "scripts/a.py", "scripts/ebayes.py"]
    assert all(not r.startswith("/") for r in m.resources)


def test_skill_without_resource_dirs_gets_empty_list(tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: plain\ndescription: d\n---\n\nbody\n", encoding="utf-8"
    )
    reset_cache_for_tests()
    assert discover(base_dir=tmp_path)["plain"].resources == []


def test_resource_contents_are_not_loaded(tmp_path):
    _mk_skill(tmp_path, "s2")
    reset_cache_for_tests()
    m = discover(base_dir=tmp_path)["s2"]
    # Progressive disclosure: paths enter context, contents do not.
    assert "# impl" not in m.body
    assert all(isinstance(r, str) for r in m.resources)


def test_nested_resources_are_discovered(tmp_path):
    d = _mk_skill(tmp_path, "nested")
    (d / "assets" / "tpl").mkdir(parents=True)
    (d / "assets" / "tpl" / "report.html").write_text("<i>", encoding="utf-8")
    reset_cache_for_tests()
    m = discover(base_dir=tmp_path)["nested"]
    assert "assets/tpl/report.html" in m.resources


def test_adding_a_resource_invalidates_the_cache(tmp_path):
    """SKILL.md mtime alone cannot see resource churn — the cache must too."""
    d = _mk_skill(tmp_path, "churn")
    reset_cache_for_tests()
    assert discover(base_dir=tmp_path)["churn"].resources == [
        "references/notes.md",
        "scripts/ebayes.py",
    ]

    (d / "scripts" / "late.py").write_text("# added later\n", encoding="utf-8")
    # No reset_cache_for_tests() here: discovery itself must notice.
    assert "scripts/late.py" in discover(base_dir=tmp_path)["churn"].resources

    (d / "scripts" / "late.py").unlink()
    assert "scripts/late.py" not in discover(base_dir=tmp_path)["churn"].resources


# --- rendering: what actually reaches the model context -------------------


def test_rendered_skill_lists_resources_with_run_hint(tmp_path):
    _mk_skill(tmp_path, "interp-stats")
    reset_cache_for_tests()
    m = discover(base_dir=tmp_path)["interp-stats"]
    text = render_skill_for_llm(m)

    assert "# body" in text  # level 2 still verbatim
    assert os.path.join("scripts", "ebayes.py") in text  # level 3 paths listed (native)
    assert "bash" in text  # tells the agent how to run them
    assert "# impl" not in text  # level 3 contents still withheld


def test_rendered_skill_without_resources_has_no_empty_section(tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: plain\ndescription: d\n---\n\nbody\n", encoding="utf-8"
    )
    reset_cache_for_tests()
    text = render_skill_for_llm(discover(base_dir=tmp_path)["plain"])
    assert "可用资源" not in text


def test_rendered_resource_paths_are_absolute_so_bash_can_run_them(tmp_path):
    _mk_skill(tmp_path, "abs")
    reset_cache_for_tests()
    m = discover(base_dir=tmp_path)["abs"]
    assert str(m.dir / "scripts" / "ebayes.py") in render_skill_for_llm(m)


def test_load_card_is_the_wire_that_carries_resources_to_the_agent(tmp_path):
    """The tool path is load_skill → load_card; resources must survive it."""
    _mk_skill(tmp_path, "wired")
    reset_cache_for_tests()
    card = load_card("wired", base_dir=tmp_path)
    assert os.path.join("scripts", "ebayes.py") in card
    assert "# impl" not in card


def test_load_card_for_resourceless_skill_is_byte_identical_to_body(tmp_path):
    d = tmp_path / "plain2"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: plain2\ndescription: d\n---\n\nbody\n", encoding="utf-8"
    )
    reset_cache_for_tests()
    assert load_card("plain2", base_dir=tmp_path) == discover(base_dir=tmp_path)[
        "plain2"
    ].body


def test_shipped_skills_render_correctly_for_both_shapes(tmp_path):
    """Packaged skills used to carry no resources at all, so "render == body"
    was the whole invariant. Vendored skills ship scripts/ and references/, so
    the invariant now has two branches — and the resourceful one still must not
    inline any file content, only paths."""
    reset_cache_for_tests()
    shipped = discover()
    assert shipped, "expected packaged skills to be discoverable"
    bare = withres = 0
    for name, m in shipped.items():
        rendered = render_skill_for_llm(m)
        assert m.body in rendered, f"{name}: body was altered"
        if m.compatibility:
            # environment requirements are read before the instructions
            assert rendered.startswith("> 环境要求：" + m.compatibility), name
        if m.resources:
            withres += 1
            for rel in m.resources:
                assert str(m.dir / rel) in rendered, f"{name}: {rel} not listed"
                # paths only — a script's contents must never reach the prompt
                text = (m.dir / rel).read_text(encoding="utf-8", errors="ignore")
                first = next((ln for ln in text.splitlines() if len(ln) > 40), None)
                if first:
                    assert first not in rendered, f"{name}: inlined {rel}"
        elif not m.compatibility:
            bare += 1
            assert rendered == m.body, f"{name} render drifted"
    assert bare and withres, "expected both shapes among the shipped skills"


# ── allowed-tools: a YAML string is not a list of characters ────────────────

def test_allowed_tools_accepts_a_space_separated_string(tmp_path):
    """The spec's own examples write `allowed-tools: Read Write Edit`, which YAML
    hands us as one string. list() on that yields ['R','e','a','d',...] — 30
    single characters that then fail validate_allowed_tools as unknown tools.
    Ten of twelve third-party skills surveyed use the string form."""
    d = tmp_path / "s"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: s\ndescription: d\nallowed-tools: Read Write Edit Bash\n---\n\nbody\n"
    )
    from topdown_agent.runtime.skills import parse_manifest

    # ...and those are Claude Code's names, mapped onto ours.
    assert parse_manifest(d).allowed_tools == ["read_file", "write_file", "edit_file", "bash"]


def test_allowed_tools_accepts_a_comma_separated_string(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: s\ndescription: d\nallowed-tools: Read, Write,Edit\n---\n\nbody\n"
    )
    from topdown_agent.runtime.skills import parse_manifest

    assert parse_manifest(d).allowed_tools == ["read_file", "write_file", "edit_file"]


def test_allowed_tools_still_accepts_a_yaml_list(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: s\ndescription: d\nallowed-tools: [read_file, write_file]\n---\n\nbody\n"
    )
    from topdown_agent.runtime.skills import parse_manifest

    assert parse_manifest(d).allowed_tools == ["read_file", "write_file"]
