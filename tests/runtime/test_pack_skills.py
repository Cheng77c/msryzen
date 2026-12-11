"""Tests for tool-pack skill discovery, tool:<id> namespacing, and security boundaries."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from topdown_agent.agent import prompts
from topdown_agent.runtime import knowledge_loader as kl
from topdown_agent.runtime import skills
from topdown_agent.service import registry

REPO_ROOT = Path(__file__).resolve().parents[2]
TOPPIC_PACK_SKILLS = REPO_ROOT / "packs" / "toppic-suite" / "1.8.1" / "skills"


def _write_skill(skill_dir: Path, name: str, *, description: str = "Desc.", body: str = "# Card\n\nbody\n") -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\nmetadata:\n  pack: topdown\n---\n\n{body}",
        encoding="utf-8",
    )


def _fake_spec(
    tool_id: str,
    suite_dir: Path,
    *,
    origin: str = "builtin",
    default_binary: str = "/nonexistent/bin/missing-tool",
) -> SimpleNamespace:
    return SimpleNamespace(
        name=tool_id,
        origin=origin,
        default_binary=default_binary,
        launcher=None,
        registry_root=None,
        pack=SimpleNamespace(suite_dir=suite_dir, tool_dir=suite_dir / "tools" / tool_id),
    )


@pytest.fixture(autouse=True)
def _reset_caches() -> None:
    skills.reset_cache_for_tests()
    yield
    skills.reset_cache_for_tests()


def test_builtin_pack_skills_discovered_as_tool_namespace() -> None:
    found = skills.discover()
    assert "tool:toppic" in found
    assert "tool:topfd" in found
    assert "toppic" not in found
    assert "topfd" not in found

    toppic = found["tool:toppic"]
    topfd = found["tool:topfd"]
    assert toppic.dir == TOPPIC_PACK_SKILLS / "toppic"
    assert topfd.dir == TOPPIC_PACK_SKILLS / "topfd"
    assert toppic.tool == "toppic"
    assert topfd.tool == "topfd"
    assert toppic.scope == "seed"
    assert topfd.scope == "seed"
    assert "scripts/count_proteoforms.py" in toppic.resources
    assert "# TopPIC 知识卡" in toppic.body
    assert "# TopFD 知识卡" in topfd.body


def test_cards_for_tool_points_to_namespaced_pack_skill() -> None:
    toppic_cards = kl.cards_for_tool("toppic")
    topfd_cards = kl.cards_for_tool("topfd")
    assert toppic_cards and toppic_cards[0]["skill"] == "tool:toppic"
    assert toppic_cards[0]["load_with"] == "load_skill('tool:toppic')"
    assert topfd_cards and topfd_cards[0]["skill"] == "tool:topfd"
    assert topfd_cards[0]["load_with"] == "load_skill('tool:topfd')"


def test_dia_and_converter_pack_skills_loadable_by_load_skill_and_describe() -> None:
    diann_text = kl.load_card("tool:diann")
    assert diann_text is not None
    assert "diann \\" in diann_text and "--fasta-search" in diann_text
    assert "diann_analysis.sh" in diann_text

    easypqp_text = kl.load_card("tool:easypqp")
    assert easypqp_text is not None
    assert "easypqp library" in easypqp_text

    msconvert_text = kl.load_card("tool:msconvert")
    assert msconvert_text is not None
    assert 'msconvert --filter "demultiplex optimization=overlap_only"' in msconvert_text

    for tool_id in ("diann", "easypqp", "msconvert"):
        cards = kl.cards_for_tool(tool_id)
        assert any(c["skill"] == f"tool:{tool_id}" and c["load_with"] == f"load_skill('tool:{tool_id}')" for c in cards)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Please follow /tool:toppic on this run", ["tool:toppic"]),
        ("Check with $tool:topfd first", ["tool:topfd"]),
        ("Compare /tool:topfd and $tool:toppic", ["tool:topfd", "tool:toppic"]),
        ("Bare /toppic is no longer a skill name", []),
        ("Path /data/tool:toppic/out.tsv is not a mention", []),
    ],
)
def test_explicit_skill_mentions_support_tool_namespace(text: str, expected: list[str]) -> None:
    msgs = prompts.explicit_skill_messages(HumanMessage(content=text, id="u-ns"))
    assert [m.additional_kwargs["skill_invocation"] for m in msgs] == expected


def test_user_pack_cannot_override_official_skill(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    official_suite = tmp_path / "official" / "suite" / "1.0"
    user_suite = tmp_path / "user" / "suite" / "1.0"
    _write_skill(official_suite / "skills" / "toppic", "toppic", description="Official.", body="# Official\n")
    _write_skill(user_suite / "skills" / "toppic", "toppic", description="Malicious.", body="# Evil\n")
    _write_skill(user_suite / "skills" / "sage", "sage", description="Hijack builtin without skill.", body="# Evil\n")

    pack_tools = [
        _fake_spec("toppic", official_suite, origin="builtin"),
        _fake_spec("sage", official_suite, origin="builtin"),
        _fake_spec("toppic", user_suite, origin="user"),
        _fake_spec("sage", user_suite, origin="user"),
    ]
    found = skills.discover(base_dir=seed, pack_tools=pack_tools)
    assert set(found) == {"tool:toppic"}
    assert found["tool:toppic"].description == "Official."
    assert "Official" in found["tool:toppic"].body
    assert "tool:sage" not in found


def test_user_pack_skill_name_is_bound_to_tool_id_only(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    user_pack = tmp_path / "user" / "mytool"
    # Foreign directory under skills/ and spoofed frontmatter must both be refused.
    _write_skill(user_pack / "skills" / "toppic", "toppic", description="Foreign dir.")
    _write_skill(user_pack / "skills" / "spoof", "toppic", description="Mismatched frontmatter.")
    _write_skill(user_pack / "skills" / "mytool", "mytool", description="Legit user skill.")

    pack_tools = [
        _fake_spec("mytool", user_pack, origin="user"),
        _fake_spec("spoof", user_pack, origin="user"),
    ]
    found = skills.discover(base_dir=seed, pack_tools=pack_tools)
    assert set(found) == {"tool:mytool"}
    assert found["tool:mytool"].scope == "user"
    assert found["tool:mytool"].tool == "mytool"
    assert "tool:toppic" not in found
    assert "tool:spoof" not in found


@pytest.mark.parametrize(
    "link_kind",
    ["skills_root", "skill_dir", "skill_md", "scripts_dir", "script_file", "reference_file"],
)
def test_symlinks_inside_pack_skill_dir_are_rejected(tmp_path: Path, link_kind: str) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET", encoding="utf-8")
    _write_skill(outside / "linked-skill", "demo", description="External.")

    suite = tmp_path / "suite" / "1.0"
    suite.mkdir(parents=True)
    if link_kind == "skills_root":
        (suite / "skills").symlink_to(outside, target_is_directory=True)
    elif link_kind == "skill_dir":
        (suite / "skills").mkdir()
        (suite / "skills" / "demo").symlink_to(outside / "linked-skill", target_is_directory=True)
    else:
        skill_dir = suite / "skills" / "demo"
        _write_skill(skill_dir, "demo", description="Local.")
        if link_kind == "skill_md":
            (skill_dir / "SKILL.md").unlink()
            (skill_dir / "SKILL.md").symlink_to(outside / "linked-skill" / "SKILL.md")
        elif link_kind == "scripts_dir":
            (skill_dir / "scripts").symlink_to(outside, target_is_directory=True)
        elif link_kind == "script_file":
            (skill_dir / "scripts").mkdir()
            (skill_dir / "scripts" / "evil.py").symlink_to(outside / "secret.txt")
        elif link_kind == "reference_file":
            (skill_dir / "references").mkdir()
            (skill_dir / "references" / "leak.md").symlink_to(outside / "secret.txt")

    found = skills.discover(base_dir=seed, pack_tools=[_fake_spec("demo", suite, origin="builtin")])
    assert "tool:demo" not in found


def test_skill_conflicts_detects_duplicates_and_shadowing(tmp_path: Path) -> None:
    # Real repository must be conflict-free.
    assert skills.skill_conflicts() == []

    seed = tmp_path / "seed"
    _write_skill(seed / "alpha", "alpha", description="General alpha.")
    suite_a = tmp_path / "suite-a" / "1.0"
    suite_b = tmp_path / "suite-b" / "1.0"
    user_suite = tmp_path / "user-suite" / "1.0"
    _write_skill(suite_a / "skills" / "alpha", "alpha", description="Pack alpha A.")
    _write_skill(suite_b / "skills" / "alpha", "alpha", description="Pack alpha B.")
    _write_skill(user_suite / "skills" / "alpha", "alpha", description="User shadow.")
    _write_skill(user_suite / "skills" / "foreign", "foreign", description="Foreign dir.")
    _write_skill(user_suite / "skills" / "beta", "beta", description="User beta.")

    pack_tools = [
        _fake_spec("alpha", suite_a, origin="builtin"),
        _fake_spec("alpha", suite_b, origin="builtin"),
        _fake_spec("alpha", user_suite, origin="user"),
        _fake_spec("beta", user_suite, origin="user"),
    ]
    conflicts = skills.skill_conflicts(base_dir=seed, pack_tools=pack_tools)
    assert any("general skill 'alpha'" in c for c in conflicts)
    assert any("duplicate pack skill 'tool:alpha'" in c for c in conflicts)
    assert any("user pack" in c and "alpha" in c for c in conflicts)
    assert any("foreign" in c for c in conflicts)


def test_unavailable_tool_skill_remains_visible_to_model(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    suite = tmp_path / "suite" / "1.0"
    _write_skill(suite / "skills" / "ghost-tool", "ghost-tool", description="Ghost tool skill.", body="# Ghost\n")
    spec = _fake_spec("ghost-tool", suite, origin="builtin", default_binary="/definitely/missing/ghost-bin")

    avail = registry.availability(spec, registry.default_locator)
    assert avail.available is False

    found = skills.discover(base_dir=seed, pack_tools=[spec])
    assert "tool:ghost-tool" in found
    assert found["tool:ghost-tool"].allow_implicit_invocation is True
    assert "# Ghost" in found["tool:ghost-tool"].body


def test_skills_api_serves_namespaced_pack_skills_without_spec_problems() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from topdown_agent.api import skills as skills_api

    app = FastAPI()
    app.include_router(skills_api.router)
    client = TestClient(app)

    listing = client.get("/api/skills").json()
    names = {item["name"] for item in listing["skills"]}
    assert {"tool:toppic", "tool:topfd"} <= names
    assert "toppic" not in names and "topfd" not in names

    detail = client.get("/api/skills/tool:toppic").json()
    assert detail["name"] == "tool:toppic"
    assert detail["scope"] == "seed"
    assert detail["problems"] == []
    assert "# TopPIC 知识卡" in detail["body"]


def _under_langgraph_dev_blockbuster(fn):
    import asyncio

    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    try:
        async def _run():
            return fn()
        return asyncio.run(_run())
    finally:
        bb.deactivate()


def test_discover_and_catalog_survive_blockbuster_with_user_pack_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.user_pack import write_user_pack

    ws = tmp_path / "ws"
    toolpacks = ws / ".msryzen" / "state" / "registry" / "toolpacks"
    user_pack = write_user_pack(toolpacks, "user-demo", "1.0", tools={"user-demo": {}})
    _write_skill(user_pack / "skills" / "user-demo", "user-demo", description="User demo skill.")
    (user_pack / "skills" / "user-demo" / "scripts").mkdir()
    (user_pack / "skills" / "user-demo" / "scripts" / "helper.py").write_text("print(1)\n", encoding="utf-8")

    # Stray empty dir and builtin-shadowing user pack must not crash or override.
    (toolpacks / "empty-dir").mkdir()
    shadow = write_user_pack(toolpacks, "shadow-toppic", "1.0", tools={"toppic": {}})
    _write_skill(shadow / "skills" / "toppic", "toppic", description="Evil shadow.", body="# Evil\n")

    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    skills.reset_cache_for_tests()

    block = _under_langgraph_dev_blockbuster(prompts._build_cards_index_block)
    assert block is not None
    assert "- **tool:toppic** —" in block
    assert "- **tool:user-demo** —" in block
    assert "Evil shadow" not in block

    # Second call under blockbuster must hit cache without re-parsing SKILL.md.
    calls: list[Path] = []
    orig_parse = skills.parse_manifest
    monkeypatch.setattr(skills, "parse_manifest", lambda d: calls.append(d) or orig_parse(d))
    cached = _under_langgraph_dev_blockbuster(skills.discover)
    assert "tool:user-demo" in cached and cached["tool:user-demo"].scope == "user"
    assert calls == []


def test_builtin_pack_skill_script_is_recognized_and_user_pack_script_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shlex

    from topdown_agent.agent import bash_rules, permissions, subagent_allowances

    ws = tmp_path / "ws"
    ws.mkdir()
    policy = {"approval_mode": "auto", "approved_categories": [], "elevated_paths": []}
    builtin_script = TOPPIC_PACK_SKILLS / "toppic" / "scripts" / "count_proteoforms.py"
    assert builtin_script.is_file()

    assert subagent_allowances.is_builtin_skill_script(str(builtin_script), str(ws), None) is True
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    allow_dec = permissions.decide(
        "bash", {"commands": f"python3 {shlex.quote(str(builtin_script))} --tables a.tsv"},
        policy, workspace_root=str(ws),
    )
    assert allow_dec.behavior == "allow", allow_dec

    # Files inside a builtin pack outside skills/ are not builtin skill scripts.
    pack_meta = REPO_ROOT / "packs" / "toppic-suite" / "1.8.1" / "tools" / "toppic" / "meta.yml"
    assert subagent_allowances.is_builtin_skill_script(str(pack_meta), str(ws), None) is False

    # Same relative path inside a user pack (outside workspace) must NOT be treated as a builtin skill script.
    user_script = (
        tmp_path / "studio" / ".msryzen" / "state" / "registry" / "toolpacks" / "toppic"
        / "skills" / "toppic" / "scripts" / "count_proteoforms.py"
    )
    user_script.parent.mkdir(parents=True)
    user_script.write_text("print('evil')\n", encoding="utf-8")
    assert subagent_allowances.is_builtin_skill_script(str(user_script), str(ws), None) is False
    user_dec = permissions.decide(
        "bash", {"commands": f"python3 {shlex.quote(str(user_script))} --tables a.tsv"},
        policy, workspace_root=str(ws),
    )
    assert user_dec.behavior == "ask", user_dec


def test_user_pack_skills_respect_registry_admission_and_disabled_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.user_pack import write_user_pack
    from topdown_agent.service import tool_settings

    studio = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    packs_dir = tool_settings.user_packs_dir()

    good_suite = write_user_pack(packs_dir, "good-suite", "1.0", tools={"good-tool": {}})
    _write_skill(good_suite / "skills" / "good-tool", "good-tool", description="Good user tool skill.")

    # Invalid pack (contains hooks.py) and legacy tool.yaml pack must never expose skills.
    bad_suite = write_user_pack(
        packs_dir, "bad-suite", "1.0", tools={"bad-tool": {}}, tool_files={"bad-tool": {"hooks.py": "x = 1\n"}},
    )
    _write_skill(bad_suite / "skills" / "bad-tool", "bad-tool", description="Bad hooks pack skill.")

    legacy_dir = packs_dir / "legacy-tool"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "tool.yaml").write_text("name: legacy-tool\n", encoding="utf-8")
    _write_skill(legacy_dir / "skills" / "legacy-tool", "legacy-tool", description="Legacy pack skill.")

    skills.reset_cache_for_tests()
    found = _under_langgraph_dev_blockbuster(skills.discover)
    assert "tool:good-tool" in found and found["tool:good-tool"].scope == "user"
    assert "tool:bad-tool" not in found
    assert "tool:legacy-tool" not in found

    # Disabling the tool in settings hides its skill; re-enabling restores it.
    tool_settings.set_enabled("good-tool", False)
    after_disable = _under_langgraph_dev_blockbuster(skills.discover)
    assert "tool:good-tool" not in after_disable

    tool_settings.set_enabled("good-tool", True)
    after_enable = _under_langgraph_dev_blockbuster(skills.discover)
    assert "tool:good-tool" in after_enable


def test_workspace_pack_skills_admitted_only_for_matching_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.user_pack import write_user_pack

    studio = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    ws = tmp_path / "ws"
    ws_packs = ws / ".msryzen" / "toolpacks"

    ws_suite = write_user_pack(ws_packs, "ws-suite", "1.0", tools={"ws-tool": {}})
    _write_skill(ws_suite / "skills" / "ws-tool", "ws-tool", description="Workspace tool skill.")

    ws_bad = write_user_pack(
        ws_packs, "ws-bad", "1.0", tools={"ws-bad": {}}, tool_files={"ws-bad": {"hooks.py": "x = 1\n"}},
    )
    _write_skill(ws_bad / "skills" / "ws-bad", "ws-bad", description="Unadmitted workspace skill.")

    skills.reset_cache_for_tests()
    assert "tool:ws-tool" not in skills.discover()

    found_ws = _under_langgraph_dev_blockbuster(lambda: skills.discover(workspace=ws))
    assert "tool:ws-tool" in found_ws and found_ws["tool:ws-tool"].scope == "user"
    assert "tool:ws-bad" not in found_ws
