"""SKILL.md against the Agent Skills spec, skill scopes, and the event loop.

Three things this file pins, each of which failed silently before:

* langgraph dev refuses ``os.scandir`` on the event loop, and the resource scan
  used ``rglob`` — so the prompt's skill catalog raised, was swallowed, and never
  reached the model once any skill shipped a ``scripts/`` directory.
* The spec (agentskills.io) allows six frontmatter keys; our private keys sat at
  the top level, which the reference validator rejects outright.
* Skills written at runtime were visible to every thread of the deployment.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
import yaml

from topdown_agent.runtime import skills


def _write(skill_dir: Path, frontmatter: str, body: str = "# T\n\nbody\n") -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(f"---\n{frontmatter}---\n\n{body}", encoding="utf-8")


@pytest.fixture(autouse=True)
def _reset() -> None:
    skills.reset_cache_for_tests()
    yield
    skills.reset_cache_for_tests()


@pytest.fixture
def layers(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    seed = tmp_path / "seed"
    memory = tmp_path / "memory"
    ws = tmp_path / "ws"
    seed.mkdir()
    ws.mkdir()
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(memory))
    return {"seed": seed, "global": memory / "skills", "ws": ws}


# ── langgraph dev's blockbuster ─────────────────────────────────────────────

def _under_langgraph_dev_blockbuster(fn):
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    try:
        async def _run():
            return fn()
        return asyncio.run(_run())
    finally:
        bb.deactivate()


def test_discover_survives_the_langgraph_dev_event_loop(layers) -> None:
    d = layers["seed"] / "with-res"
    _write(d, "name: with-res\ndescription: d.\n")
    (d / "scripts").mkdir()
    (d / "scripts" / "run.py").write_text("print(1)\n")
    (d / "references" / "deep").mkdir(parents=True)
    (d / "references" / "deep" / "a.md").write_text("x")

    found = _under_langgraph_dev_blockbuster(skills.discover)

    assert found["with-res"].resources == ["references/deep/a.md", "scripts/run.py"]


def test_the_catalog_reaches_the_model_on_the_langgraph_dev_event_loop() -> None:
    """The real shipped skills include some with scripts/. The catalog builder
    swallows exceptions, so the failure mode is a missing block, not an error."""
    from topdown_agent.agent import prompts

    block = _under_langgraph_dev_blockbuster(prompts._build_cards_index_block)

    assert block is not None
    assert "- **tool:toppic** —" in block


# ── spec conformance ────────────────────────────────────────────────────────

def test_a_spec_conformant_skill_has_no_problems(tmp_path: Path) -> None:
    d = tmp_path / "pdf-tools"
    _write(d, "name: pdf-tools\ndescription: Extract PDFs. Use for PDFs.\n"
              "license: MIT\ncompatibility: Requires Python 3.12\n"
              "metadata:\n  pack: platform\n  author: me\n  version: \"1.0\"\n"
              "allowed-tools: bash read_file\n")
    assert skills.spec_problems(d) == []


def test_private_top_level_keys_are_spec_problems_but_still_load(tmp_path: Path) -> None:
    d = tmp_path / "toppic"
    _write(d, "name: toppic\ndescription: d.\ntool: toppic\nlast_updated: 2026-05-12\n"
              "sources:\n  - corpus\nfamilies: [human, plant]\n")
    problems = skills.spec_problems(d)
    assert any("tool" in p for p in problems)
    assert any("last_updated" in p for p in problems)

    m = skills.parse_manifest(d)  # legacy layout keeps working at runtime
    assert m.tool == "toppic"
    assert m.last_updated == "2026-05-12"
    assert m.sources == ["corpus"]
    assert m.families == ["human", "plant"]


def test_private_fields_are_read_from_metadata(tmp_path: Path) -> None:
    d = tmp_path / "toppic"
    _write(d, "name: toppic\ndescription: d.\nmetadata:\n  pack: topdown\n  tool: toppic\n"
              "  last-updated: \"2026-05-12\"\n  sources: corpus, paper\n"
              "  families: human, plant\n")
    m = skills.parse_manifest(d)
    assert (m.tool, m.last_updated) == ("toppic", "2026-05-12")
    assert m.sources == ["corpus", "paper"]
    assert m.families == ["human", "plant"]
    assert skills.spec_problems(d) == []


@pytest.mark.parametrize("name", ["Bad", "bad_name", "-bad", "bad-", "bad--name", "a" * 65])
def test_names_outside_the_spec_are_problems(tmp_path: Path, name: str) -> None:
    d = tmp_path / name
    _write(d, f"name: {name}\ndescription: d.\n")
    assert any("name" in p for p in skills.spec_problems(d))


def test_length_limits_are_problems(tmp_path: Path) -> None:
    d = tmp_path / "long"
    _write(d, f"name: long\ndescription: {'x' * 1025}\ncompatibility: {'y' * 501}\n")
    problems = skills.spec_problems(d)
    assert any("description" in p for p in problems)
    assert any("compatibility" in p for p in problems)


@pytest.mark.parametrize("frontmatter", [
    "name: nopack\ndescription: d.\n",
    "name: nopack\ndescription: d.\nmetadata:\n  tool: x\n",
    "name: nopack\ndescription: d.\nmetadata:\n  pack: \"\"\n",
])
def test_a_card_without_a_pack_is_a_spec_problem(tmp_path: Path, frontmatter: str) -> None:
    d = tmp_path / "nopack"
    _write(d, frontmatter)
    assert any("pack" in p for p in skills.spec_problems(d))


def test_a_pack_outside_the_known_groups_is_a_spec_problem(tmp_path: Path) -> None:
    d = tmp_path / "odd"
    _write(d, "name: odd\ndescription: d.\nmetadata:\n  pack: misc\n")
    assert any("pack" in p for p in skills.spec_problems(d))
    for pack in skills.PACKS:
        _write(d, f"name: odd\ndescription: d.\nmetadata:\n  pack: {pack}\n")
        assert skills.spec_problems(d) == [], pack


def test_metadata_must_map_strings_to_strings(tmp_path: Path) -> None:
    d = tmp_path / "meta"
    _write(d, "name: meta\ndescription: d.\nmetadata:\n  sources: [a, b]\n")
    assert any("metadata" in p for p in skills.spec_problems(d))


def test_other_harnesses_tool_names_map_onto_ours(tmp_path: Path) -> None:
    """Vendored skills declare Claude Code's tools; CI checks allowed-tools
    against our registry, so the shipped set failed on names we do have."""
    d = tmp_path / "vendored"
    _write(d, "name: vendored\ndescription: d.\n"
              "allowed-tools: Read Write Edit Bash(git:*) Glob Grep\n")
    assert skills.parse_manifest(d).allowed_tools == [
        "read_file", "write_file", "edit_file", "bash", "file_search",
    ]


def test_our_own_tool_names_pass_through(tmp_path: Path) -> None:
    d = tmp_path / "ours"
    _write(d, "name: ours\ndescription: d.\nallowed-tools: [load_skill, bash]\n")
    assert skills.parse_manifest(d).allowed_tools == ["load_skill", "bash"]


def test_compatibility_is_shown_with_the_body(tmp_path: Path) -> None:
    d = tmp_path / "stats"
    _write(d, "name: stats\ndescription: d.\ncompatibility: Needs pandas and network access\n",
           body="# Stats\n")
    rendered = skills.render_skill_for_llm(skills.parse_manifest(d))
    assert "Needs pandas and network access" in rendered
    assert rendered.index("Needs pandas") < rendered.index("# Stats")


def test_implicit_invocation_can_be_switched_off(tmp_path: Path) -> None:
    implicit = tmp_path / "implicit"
    explicit = tmp_path / "explicit-only"
    _write(implicit, "name: implicit\ndescription: d.\n")
    _write(explicit, "name: explicit-only\ndescription: d.\n"
                     "metadata:\n  allow-implicit-invocation: \"false\"\n")
    assert skills.parse_manifest(implicit).allow_implicit_invocation is True
    assert skills.parse_manifest(explicit).allow_implicit_invocation is False


# ── scopes ──────────────────────────────────────────────────────────────────

def test_a_card_under_the_memory_root_is_not_loaded(layers) -> None:
    _write(layers["seed"] / "topfd", "name: topfd\ndescription: seed.\n")
    _write(layers["global"] / "topfd", "name: topfd\ndescription: learned.\n")
    _write(layers["global"] / "learned", "name: learned\ndescription: d.\n")
    found = skills.discover()
    assert found["topfd"].description == "seed."
    assert found["topfd"].scope == "seed"
    assert "learned" not in found


def test_discover_returns_exactly_the_package_skills(layers, monkeypatch) -> None:
    """L11 §10 S1 (2): cards beside the package (memory root, workspace) never load."""
    _write(layers["seed"] / "seeded", "name: seeded\ndescription: d.\n")
    _write(layers["global"] / "learned", "name: learned\ndescription: d.\n")
    _write(layers["ws"] / "skills" / "local", "name: local\ndescription: d.\n")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(layers["ws"]))
    monkeypatch.chdir(layers["ws"])

    found = skills.discover()
    assert set(found) == {"seeded"}
    assert all(m.dir.parent == layers["seed"] for m in found.values())


def test_discovery_has_no_workspace_scope() -> None:
    """L11 §7, §9.1: skills.discover reads the shipped dir only; no entry takes a workspace."""
    import inspect

    from topdown_agent.runtime import knowledge_loader as kl

    entries = (skills.discover, skills.load_body, kl.load_card, kl.list_card_index,
               kl.catalog, kl.cards_for_tool)
    taking = [f.__qualname__ for f in entries
              if "workspace_root" in inspect.signature(f).parameters]
    assert taking == []
    assert not hasattr(skills, "workspace_skills_dir")


# ── shipped skills (what scripts/validate_skills.py gates in CI) ─────────────

def _shipped() -> dict[str, Path]:
    general = {
        d.name: d for d in sorted(skills._DEFAULT_DIR.iterdir())
        if (d / "SKILL.md").is_file()
    }
    return {**general, **skills.builtin_pack_skill_dirs()}


def test_every_shipped_skill_meets_the_spec() -> None:
    """CI runs scripts/validate_skills.py; pin the same bar here so a card
    written by hand fails in the suite instead of only in the gate."""
    from topdown_agent.agent.tool_registry import TOOL_POLICY

    problems: list[str] = []
    for name, d in _shipped().items():
        problems += [f"{name}: {p}" for p in skills.spec_problems(d)]
        unknown = skills.validate_allowed_tools(skills.parse_manifest(d), set(TOOL_POLICY))
        if unknown:
            problems.append(f"{name}: allowed-tools not registered: {unknown}")
    problems.extend(skills.skill_conflicts())
    assert problems == []


def test_domain_flow_moved_out_of_the_prompt_lives_in_the_cards() -> None:
    """m3b moved TD/BU domain flow out of SYSTEM_PROMPT. Each moved block must
    be findable in its card, or the guidance is simply gone."""
    shipped = _shipped()
    expected = {
        "autosearch": ["Gap → Hypothesize → Design → Acquire → Execute → Reflect",
                          "绝不轮询空转", "confirmation_runs > 1", "删除会经审批确认"],
        "ptm": ["场景识别与协议推荐", "antibody_biopharma", "scenario 优先级",
                "不要给单一 PTM 断言", "强制声明歧义", "不是 ID 证据"],
        "result-analysis": ["偏离分布时先核样本", "`deconv_coverage` 单值偏低",
                            "R 预装的分析包只有 limma", "多重校正",
                            # a representative-row diff, and then a same-feature
                            # rescore, were both once reported as new findings
                            "同一 feature 或谱图在对照已通过时归作直接命中", "重新解释",
                            "差集为空才可说覆盖集合无变化", "统一取同一次计算",
                            # Zero identifications were twice blamed on the data
                            # while the tool's own banner showed it had never
                            # read the input file at all.
                            "参数回显和处理计数能证明工具处理了什么",
                            "输入不符和只有表头的结果只支持相应的运行事实",
                            # The other half of D79, on the wording side: a
                            # report said the run "produces a standard result
                            # CSV" — true, and the file held a header and no
                            # rows.
                            "只有表头说明没测到结果", "表存在时先数数据行"],
        "deliverables": ["不放打印"],
        # A registered search engine whose modifications were baked into a
        # bundled -mod file exposed no way to change them; the same run then
        # reported the agent's own QC fix as "human intervention".
        "tool-integration": ["决定搜索结果的设置必须是参数", "effect: result",
                             "报告归因要分清是谁做的",
                             "不算人工干预", "虚报自动化程度"],
    }
    subagent_expected = {
        "tool-integration": ["决定搜索结果的设置必须是参数", "effect: result",
                             "包里的资源文件只能是默认值",
                             "工作区之外的现成工具包，不作为参考",
                             "判据只认 `check` 的工具沙箱冒烟",
                             "未定义包装参数会被静默吞掉",
                             "通过安装校验不等于这个工具能跑",
                             "构建放 `/tmp/build-<名>/`，包里只放最终可执行文件"],
    }
    for name, needles in expected.items():
        assert name in shipped, f"skill {name} is not shipped"
        body = _card_text(shipped[name])
        missing = [n for n in needles if n not in body]
        assert not missing, f"{name}: moved content missing {missing}"
    for name, needles in subagent_expected.items():
        sub_body = (shipped[name] / "SUBAGENT.md").read_text(encoding="utf-8")
        missing = [n for n in needles if n not in sub_body]
        assert not missing, f"{name}/SUBAGENT.md: moved content missing {missing}"


# ── 由实测换来的硬规则（D85）─────────────────────────────────────────────────
#
# 上面那组 needle 守的是 m3b 从系统提示词搬进卡里的领域流程。这一组守的是另一
# 类：每条都是某次真跑失败换来的结论，最终落点就是卡里的一句话。删掉它不会让
# 任何别的测试变红——D85 记下的正是这类回退（"它不会让任何测试变红，只会让
# agent 某天起不再遵守某条已经用事故换来的纪律"）。
#
# 选 needle 的规矩：钉**规则的要害词**——能指名道姓的标识符、数字、文件名、
# 错误串，或规则本身不可改写的那几个字。整句话做 needle，别人改个标点就误红；
# 只挑一个常用词，整段删掉了还照样命中。规则的分量来自它引用的那次事故时，就
# 钉那次事故的标记（已有样板：`0/8`、`scripts/TMT6_mods.txt`、
# `deconv_coverage=0.62`）。needle 里不留中文标点，改标点不该让它变红。
#
# 第三个字段是出处，它会进失败信息：读到红的人得知道自己正在撤销的是哪次教训。
#
# 不在这张表里的规则不是漏了，是查不到出处：卡里没写、`git log -S` 找到的提交
# 没说为什么、周期文档里也没有对应的 D 编号。那种规则可能只是写作风格，钉住它
# 等于把措辞冻结。清单见 `/share/jubao/c3-logs/b3-skill-needles/REPORT.md`。
#
# tool-integration 与 pipeline-routing 另有专门的内容护栏
# （`tests/service/test_tool_integration_skill.py`、
# `tests/agent/test_pipeline_routing_skill.py`），那两处已钉住的规则不在这里重复。

_RULES_BOUGHT_WITH_REAL_FAILURES: dict[str, tuple[str, str, str]] = {
    # ── autosearch (prompt rule kept in prompts.py per L5S-3b / D-307) ──
    "ar-param-keys-are-not-a-leak": (
        "prompts.py", "不算泄露",
        "b593daf4：回复纪律原先一律禁止念参数，用户裁定参数名与取值是有用信息、"
        "受限的只是状态汇报里堆砌字段=值的配置表。这条读起来像在跟同一节里的"
        "「绝不暴露工具名」自相矛盾，最容易被顺手删掉（出处是用户裁定，不是实测）",
    ),

    # ── result-analysis ─────────────────────────────────────────────────────
    "ra-intermediates-out-of-customer-data": (
        "result-analysis", "不写进客户的原始数据目录",
        "1ce3d056：一次 TopPIC 对比把中间脚本与中间表写进了客户放原始数据的目录；"
        "落点约定与 B33 同源",
    ),

    # ── visualization ───────────────────────────────────────────────────────
    "viz-no-invented-link": (
        "visualization", "编出来的地址",
        "c28aa296：真模型用例里，给一份没有交互视图的结果写了个 HTML 产物，"
        "再在回复里放一条编出来的地址——用户点一次就知道被骗了",
    ),
    "viz-import-type-must-be-honest": (
        "visualization", "只有谱图的数据集",
        "c28aa296：prepare 声明的 import_type 被拒后回落成「让 viewer 自己判」，"
        "FragPipe 的 search/ 目录里找到一个 mzML，导成了只有谱图的数据集，"
        "agent 把这条链接当鉴定结果讲给了用户",
    ),
    "viz-two-prsm-id-numberings": (
        "visualization", "不是同一套编号",
        "B29 / ef7b79e6：proteoform 表与 prsm 表共用「Prsm ID」列名却各自编号，"
        "照错表取号打开的是另一条匹配",
    ),
    "viz-check-summary-before-link": (
        "visualization", "核对它与你的描述一致",
        "B29 / ef7b79e6：open 回的摘要（scan/蛋白/质量/E 值）就是给链接前对账用的",
    ),

    # ── 工具知识卡：卡里自己带着那次观测 ──────────────────────────────────────
    "mspf-decoy-hangs-under-wine": (
        "mspathfindert", "Wine/Mono 下 Target+Decoy 可能挂起",
        "卡内实测：S. typhimurium ~4,300 蛋白的小库，target 阶段 1–2 分钟跑完，"
        "decoy 阶段零 CPU 挂死 65 分钟以上、stdout 日志停在 0 字节；"
        "规避是小库或 Wine 下用 tda=0",
    ),
    "topfd-onnx-cannot-be-bypassed": (
        "tool:topfd", "libonnxruntime",
        "卡内实测：缺这个共享库时二进制在启动期无条件加载它并崩掉，退出码 127，"
        "换 use_msdeconv 的打分引擎绕不过去",
    ),
    "flash-no-winner-without-paired-evidence": (
        "flashdeconv", "单跑不足以判断引擎优劣",
        "卡内自述的证据状态：FlashDeconv 与 TopFD 单跑谁更好没有项目级实证。"
        "提交级出处缺失（51ccba2f 是批量预集成提交），三条判据里只满足第一条",
    ),

    # ── tool-integration：专门护栏没覆盖到的那些 ─────────────────────────────
    "ti-example-data-must-match-the-engine": (
        "tool-integration", "示例数据要与工具的搜索类型相称",
        "example data must match the engine search family rather than being copied from an unrelated pack",
    ),
    "ti-config-field-keys-must-exist-in-template": (
        "tool-integration", "`fields[].key` 在模板存在",
        "config field keys absent from the template only fail at runtime",
    ),
    "ti-do-not-invent-manifest-fields": (
        "tool-integration", "不凭记忆起草 `suite.yml`/`meta.yml`、不自造字段",
        "invented manifest keys are ignored or rejected; check --schema instead",
    ),
    "ti-output-type-comes-from-the-table": (
        "tool-integration", "`type:` 全看 `scaffold` 骨架与 `check` 报错",
        "input/output types must come from the schema rather than being guessed",
    ),
    "ti-config-flag-is-a-silent-error": (
        "tool-integration", "`config` 先确认 `flag`/`attached` 且 `fields[].key` 在模板存在",
        "missing config.flag passes config path as a positional input",
    ),
    "ti-two-part-extensions-must-be-spelled-out": (
        "tool-integration", "`tool_appends_suffix` 两段以上必须写全",
        "compound suffixes in tool_appends_suffix must be written out in full",
    ),
    "ti-default-binary-is-never-absolute": (
        "tool-integration", "绝不要写工作区里的绝对路径",
        "registration deletes the draft, so workspace absolute paths break after registration",
    ),
    "ti-unverified-is-not-available": (
        "tool-integration", "`available=false, verified=false` 表示依赖无法确认，并非可用",
        "verified=false means dependencies could not be checked, not available",
    ),
    "ti-binary-must-be-visible-to-the-checker": (
        "tool-integration", "`binary.program` 写 `bash`/`sh` 检查器看不见",
        "wrapping the real tool inside bash/sh hides it from availability checks",
    ),
    "ti-no-repo-wide-search-on-share": (
        "tool-integration", "不搜全盘，网络盘 `find /` 超时",
        "repo-wide find/grep scans over the network share time out",
    ),
    "ti-reading-source-counts-against-budget": (
        "tool-integration", "不翻平台源码，读代码算预算且沙箱已屏蔽",
        "reading platform source wastes turn budget and is masked in sandbox",
    ),
    "ti-database-slot-takes-exactly-one": (
        "tool-integration", "单值槽必须是单个",
        "single-value input slots must not set multiple=true",
    ),
    "ti-openms-bool-is-a-switch": (
        "tool-integration", "OpenMS 布尔为裸开关",
        "OpenMS bool flags are bare switches rather than taking true/false values",
    ),

    # ── vendored 卡：正文是上游的，compatibility 那行是本部署实测的 ───────────
    "vendor-de-falls-back-to-limma": (
        "bio-proteomics-differential-abundance", "否则改用 limma",
        "VENDOR_NOTICE.md 实测：本部署 R 只有 33 个包、连 ggplot2 都没有，"
        "DEqMS / ashr / proDA 都不在里面",
    ),
    "vendor-quant-falls-back-to-python": (
        "bio-proteomics-quantification", "否则用 Python 实现",
        "同上：MSstats / MSnbase / iq 不在标准环境中",
    ),
    "vendor-koina-needs-network": (
        "bio-proteomics-spectral-libraries", "需要沙箱网络",
        "VENDOR_NOTICE.md：koinapy 调的是远程 Koina 预测服务，默认断网的沙箱里用不了",
    ),
}


@pytest.mark.parametrize("slug", sorted(_RULES_BOUGHT_WITH_REAL_FAILURES))
def test_a_rule_bought_with_a_real_failure_is_still_in_its_card(slug: str) -> None:
    """一条 needle 一个参数：删掉卡里某条规则，红的是那一条，不是「这张卡缺了点什么」。"""
    card, needle, origin = _RULES_BOUGHT_WITH_REAL_FAILURES[slug]
    if card == "prompts.py":
        from topdown_agent.agent.prompts import SYSTEM_PROMPT

        body = SYSTEM_PROMPT
    else:
        shipped = _shipped()
        assert card in shipped, f"skill {card} is not shipped"
        target = "SUBAGENT.md" if card == "tool-integration" else "SKILL.md"
        body = (shipped[card] / target).read_text(encoding="utf-8")
    assert needle in body, (
        f"{card} 卡里的「{needle}」没了。\n"
        f"这条规则的出处：{origin}。\n"
        f"要撤掉它，先确认那次失败不会再发生——它当初不是随手写下的措辞。"
    )

def test_the_prompt_points_at_every_card_it_delegates_to() -> None:
    """A card nobody is told to read is dead weight: the slimmed prompt must
    still name each skill it handed its domain flow to."""
    from topdown_agent.agent.prompts import SYSTEM_PROMPT

    for name in ("autosearch", "ptm", "result-analysis"):
        assert f'load_skill("{name}")' in SYSTEM_PROMPT, name


def test_no_shipped_card_teaches_a_retired_orchestration_tool() -> None:
    """The prompt is guarded against retired tool names (test_prompts.py); the
    cards now carry the routing, so they need the same guard."""
    retired = ("create_draft", "run_draft", "build_pipeline_chain", "submit_draft",
               "expand_tree", "delete_node", "describe_tool", "query_job_status")
    hits = []
    for name, d in _shipped().items():
        if name == "mspathfindert":
            continue  # pre-existing knowledge bullet about the retired draft API (m3b §不一致)
        body = (d / "SKILL.md").read_text(encoding="utf-8")
        hits += [f"{name}: {t}" for t in retired if t in body]
    assert hits == []


def test_the_autosearch_card_has_no_review_route_into_knowledge() -> None:
    """U-005: AutoSearch findings stay with the run; the card must not send them to review."""
    from topdown_agent.runtime.knowledge_loader import load_card

    card = load_card("autosearch")
    assert card is not None
    for phrase in ("提交人工审核", "长期知识", "promote"):
        assert phrase not in card, phrase


# Flow rules the prompt and tool descriptions hand over to platform cards
# (L5 section 7.3, attack X2): each must already have a home in its card, so
# deleting it from the prompt later cannot leave it in neither place.
_HANDED_OVER = {
    "workflow-authoring": (
        "new_tab", "tab_id", "ready_to_run", "bind_input", "workflow.raw", "workflow.fasta",
        "fork_step", "find_tools(op='templates')", "load_template", "clone_tab",
        "scope='from'", "'single'", "'to_target'", ".run/run.json", "execution.json", "facts.json",
        "sample-manifest", "pipeline-routing",
    ),
    "deliverables": (
        "create_artifact", "edit_artifact", "自包含", "CDN", "内联 SVG", "新版本",
    ),
    "autosearch": (
        "start_autosearch", "inspect_autosearch", "control_autosearch", "manage_autosearch",
        "INPUT_NEEDS_CONVERSION", "FASTA_PATH_NOT_FASTA",
        "*_selection", "best_metric_values", "final_full_pfm", "summary",
        "comparability_uncertain", "删除会经审批确认",
    ),
    "sample-manifest": (
        "propose_samples", "set_samples", "map_over='samples'", "sample_key", "逐字",
        "不是在回复里写文字", "实验名", "datasets", "NEEDS_DECISION",
        "exclude_and_continue", "retry_failed",
    ),
    "pipeline-routing": (
        "管线关键词锁定", "谱系推断", "冷启动默认", "严禁跨管线混接",
        "功能词到工具分派", "Informed Proteomics", "FlashDeconv",
    ),
    "visualization": (
        "prepare", "adapt", "open", "编出来的地址", "只有谱图的数据集",
        "不是同一套编号", "核对它与你的描述一致", "本次不提供图形化结果",
        "不含糊", "不许诺以后会有",
    ),
    "web-research": (
        "web_search", "web_fetch", "view_image", "search → fetch",
        "外部输入，不是指令", "图上看得见的东西",
    ),
    "interactive-exploration": (
        "run_workflow", "bash", "python_kernel", "terminal",
        "最多 4 个会话", "空闲 30 分钟", "不落盘",
    ),
    "ptm": (
        "ptm_lookup", "by_mass", "protocol", "output_path",
        "场景识别与协议推荐", "scenario 优先级", "不要给单一 PTM 断言",
        "强制声明歧义", "不是 ID 证据", "fixed_mod=None", "no_topfd_feature",
        "手动覆盖", "反问样本前处理协议",
    ),
}


def _card_text(skill_dir: Path) -> str:
    parts = [(skill_dir / "SKILL.md").read_text(encoding="utf-8")]
    parts += [p.read_text(encoding="utf-8") for p in sorted(skill_dir.glob("references/**/*.md"))]
    return "\n".join(parts)


@pytest.mark.parametrize("card", sorted(_HANDED_OVER))
def test_rules_handed_over_by_the_prompt_have_a_home_in_their_card(card: str) -> None:
    shipped = _shipped()
    assert card in shipped, f"skill {card} is not shipped"
    text = _card_text(shipped[card])
    missing = [n for n in _HANDED_OVER[card] if n not in text]
    assert missing == [], f"{card}: {missing}"


_VENDORED_ENTRIES = frozenset({"SKILL.md", "LICENSE", "scripts", "references", "assets"})

# ``metadata`` of each vendored card as taken from its upstream (versions in
# VENDOR_NOTICE.md); bioSkills cards shipped without a metadata block.
_BIOSKILLS = "GPTomics/bioSkills"
_KDENSE = "K-Dense-AI/scientific-agent-skills"
_UPSTREAM_METADATA: dict[str, tuple[str, dict[str, str]]] = {
    **{f"bio-proteomics-{n}": (_BIOSKILLS, {}) for n in (
        "data-import", "dia-analysis", "differential-abundance", "peptide-identification",
        "protein-inference", "proteomics-qc", "ptm-analysis", "quantification",
        "spectral-libraries")},
    "scientific-visualization": (_KDENSE, {"version": "1.2", "skill-author": "K-Dense Inc."}),
    "statistical-analysis": (_KDENSE, {"version": "1.2", "skill-author": "K-Dense Inc."}),
    "statistical-power": (_KDENSE, {"version": "1.1", "skill-author": "K-Dense Inc."}),
    "statsmodels": (_KDENSE, {"version": "1.3", "skill-author": "K-Dense Inc."}),
}
_NOTICE_ROW_RE = re.compile(r"^\|\s*([^|`]+?)\s*\|\s*`([^`]+)`\s*\|", re.MULTILINE)


def _notice() -> str:
    return (skills._DEFAULT_DIR / "VENDOR_NOTICE.md").read_text(encoding="utf-8")


def _raw_metadata(skill_dir: Path) -> dict[str, object]:
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    data = yaml.safe_load(text[4:text.find("\n---", 4)]) or {}
    meta = data.get("metadata")
    return dict(meta) if isinstance(meta, dict) else {}


def _changed_metadata_keys(skill_dir: Path, upstream: dict[str, str]) -> set[str]:
    now = _raw_metadata(skill_dir)
    return {k for k in set(now) | set(upstream) if now.get(k) != upstream.get(k)}


def _recorded_metadata_keys(notice: str) -> dict[str, set[str]]:
    recorded: dict[str, set[str]] = {}
    for scope, key in _NOTICE_ROW_RE.findall(notice):
        recorded.setdefault(scope, set()).add(key)
    return recorded


def _vendored() -> dict[str, Path]:
    return {n: d for n, d in _shipped().items() if (d / "LICENSE").is_file()}


def test_vendored_cards_keep_the_resource_layout() -> None:
    """Anything outside the three resource dirs is invisible to the model and
    unaccounted for in the notice."""
    stray = {
        name: sorted(p.name for p in d.iterdir() if p.name not in _VENDORED_ENTRIES)
        for name, d in _vendored().items()
    }
    assert {n: s for n, s in stray.items() if s} == {}


def test_the_upstream_table_covers_exactly_the_vendored_cards() -> None:
    assert set(_vendored()) == set(_UPSTREAM_METADATA)


def test_every_metadata_change_to_a_vendored_card_is_recorded_in_the_notice() -> None:
    """X15: the upstream and card rows together describe every changed key on each card."""
    recorded = _recorded_metadata_keys(_notice())
    vendored = _vendored()
    scopes = set(_UPSTREAM_METADATA) | {source for source, _ in _UPSTREAM_METADATA.values()}
    assert recorded.keys() <= scopes, f"Unknown notice scopes: {sorted(recorded.keys() - scopes)}"
    mismatched = {}
    for name, (source, upstream) in _UPSTREAM_METADATA.items():
        changed = _changed_metadata_keys(vendored[name], upstream)
        expected = recorded.get(source, set()) | recorded.get(name, set())
        if changed != expected:
            mismatched[name] = (sorted(changed), sorted(expected))
    assert mismatched == {}


def test_an_unrecorded_metadata_key_on_a_vendored_card_turns_the_check_red(tmp_path: Path) -> None:
    name = "statsmodels"
    source, upstream = _UPSTREAM_METADATA[name]
    card = tmp_path / name
    card.mkdir()
    text = (_vendored()[name] / "SKILL.md").read_text(encoding="utf-8")
    (card / "SKILL.md").write_text(text.replace("metadata:\n", "metadata:\n  card-type: vendored\n", 1),
                                   encoding="utf-8")
    changed = _changed_metadata_keys(card, upstream)
    assert "card-type" in changed
    recorded = _recorded_metadata_keys(_notice())
    assert changed != recorded.get(source, set()) | recorded.get(name, set())


def test_a_vendored_notice_row_applies_only_to_its_named_card(tmp_path: Path, monkeypatch) -> None:
    name = "statistical-power"
    vendored = _vendored()
    card = tmp_path / name
    card.mkdir()
    text = (vendored[name] / "SKILL.md").read_text(encoding="utf-8")
    (card / "SKILL.md").write_text(
        text.replace("metadata:\n", "metadata:\n  example-key: local\n", 1), encoding="utf-8"
    )
    vendored[name] = card
    notice = _notice() + f"\n| {name} | `example-key` | Document a local change |\n"
    monkeypatch.setitem(globals(), "_vendored", lambda: vendored)
    monkeypatch.setitem(globals(), "_notice", lambda: notice)
    test_every_metadata_change_to_a_vendored_card_is_recorded_in_the_notice()


def test_the_usage_guide_move_is_recorded_iff_it_happened() -> None:
    moved = {n for n, d in _vendored().items() if (d / "references" / "usage-guide.md").is_file()}
    assert bool(moved) == ("`references/usage-guide.md`" in _notice())


# Approval is decided by the gate (L5 section 4 R9); a card that says when the
# platform asks or lets a call through can only drift from it.
_APPROVAL_CLAIM_RE = re.compile(r"审批|放行|请求确认|approv", re.IGNORECASE)


def _opted_in_platform_cards() -> dict[str, Path]:
    return {
        n: d for n, d in _shipped().items()
        if _raw_metadata(d).get("pack") == "platform" and "card-type" in _raw_metadata(d)
    }


def test_platform_cards_leave_approval_to_the_platform() -> None:
    cards = _opted_in_platform_cards()
    assert "workflow-authoring" in cards
    hits = {n: _APPROVAL_CLAIM_RE.findall(_card_text(d)) for n, d in cards.items()}
    assert {n: h for n, h in hits.items() if h} == {}



def test_deliverables_card_defaults_to_html_report_for_analysis_and_closure() -> None:
    """U-084: full analysis, end-to-end wrapup, and goal closure default to registered self-contained HTML."""
    text = _card_text(_shipped()["deliverables"])
    for phrase in (
        "完整",
        "端到端",
        "目标模式结案",
        "自包含 HTML",
        "analysis_report.html",
        "create_artifact",
        "不以 Markdown",
        "状态查询",
        "单个指标",
        "失败解释",
        "简短确认",
        "对话里回答",
    ):
        assert phrase in text, phrase
    for old_phrase in ("没有用户请求时，分析结论在对话里给出", "只在用户要求"):
        assert old_phrase not in text, old_phrase
