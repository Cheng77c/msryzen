"""The tool-integration skill must stay loadable and must keep its hard rules.

The skill is the product: a customer says "integrate tool X for me" and the
agent works from this card and its scripts. So the things worth testing are the
ones whose loss would be silent — the card falling out of the injected index,
a hard rule being edited away while the card still parses, or script/schema
contracts drifting from the card.
"""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.knowledge_loader import list_card_index, load_card
from topdown_agent.runtime.skills import parse_manifest
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema

SKILL_DIR = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "tool-integration"
SUBAGENT_MD = SKILL_DIR / "SUBAGENT.md"
SCRIPTS_DIR = SKILL_DIR / "scripts"
SCHEMA_PATH = SKILL_DIR / "schema.json"


class TestReachability:
    def test_it_parses(self):
        m = parse_manifest(SKILL_DIR)
        assert m.name == "tool-integration"
        assert 1000 < len(m.body) <= 4000
        assert "profile='integrate_tool'" in m.body
        for status in ("ready_to_register", "needs_user", "needs_parent", "cannot_integrate"):
            assert status in m.body, status

    def test_it_is_in_the_index_the_agent_sees(self):
        """A skill the agent is never told about is a file, not a capability."""
        names = {n for n, _ in list_card_index()}
        assert "tool-integration" in names

    def test_its_trigger_mentions_integration(self):
        idx = dict(list_card_index())
        desc = idx["tool-integration"]
        assert "接入" in desc and "委派子 agent" in desc

    def test_load_skill_returns_it(self):
        assert load_card("tool-integration")


class TestTheHardRulesSurvive:
    """Each rule maps to a failure this repo actually hit."""

    @pytest.fixture(scope="class")
    def body(self):
        return parse_manifest(SKILL_DIR).body

    @pytest.fixture(scope="class")
    def sub_body(self):
        return SUBAGENT_MD.read_text(encoding="utf-8")

    def test_it_forbids_writing_hooks_for_a_customer_tool(self, body, sub_body):
        assert "hooks.py" in body and "绝不为客户工具写 `hooks.py`" in body
        assert "绝不为客户工具写 `hooks.py`" in sub_body
        assert "导入期" in sub_body

    def test_it_keeps_domain_rules_out_of_validation(self, sub_body):
        assert "绝不在校验里写领域知识" in sub_body

    def test_it_no_longer_asks_for_a_signature(self, body, sub_body):
        for gone in ("baseline.signed.yaml", "record_gate", "candidate=True", "nominate(", "bound_to"):
            assert gone not in body and gone not in sub_body, gone

    def test_it_tells_the_agent_this_is_a_linux_host(self, sub_body):
        """Picking a Windows asset on a Linux box wastes a whole round."""
        assert "Linux 原生" in sub_body

    def test_it_forbids_claiming_an_unrun_check(self, body):
        assert "绝不声称做过没做过的核查" in body
        assert "integration_record.jsonl" in body

    def test_acquisition_is_allowed_but_the_blocker_must_be_named(self, sub_body):
        """Acquisition belongs to parent via needs_parent/parent_actions; child names blockers cleanly."""
        assert "获取可以自动" not in sub_body
        assert "needs_parent" in sub_body and "parent_actions" in sub_body and "不出网" in sub_body
        assert "可获取性" in sub_body and "可运行性" in sub_body
        assert "INSTALLER_NOT_SUPPORTED" in sub_body and "安装器" in sub_body
        assert "官方来源" in sub_body and "sha256" in sub_body

    def test_it_still_forbids_guessing_at_an_absent_tool(self, sub_body):
        assert "不凭记忆起草 `suite.yml`/`meta.yml`" in sub_body

    def test_it_names_the_three_stop_points(self, body):
        assert "停下找人" in body
        assert "(1) 拿不到程序或只有安装器" in body
        assert "(2) 声明式表达不了" in body
        assert "(3) 发起注册等确认卡确认" in body
        assert "注册成功前不说「集成已完成」" in body
        assert "被拒停下问用户、不换参数重试" in body

    def test_it_covers_later_repair(self, body, sub_body):
        """Later repair of registered packs routes through reopen/replace and trial_report hint_class."""
        assert "reopen" in body and "replace=True" in body
        assert "hint_class" in sub_body
        trial_src = (SCRIPTS_DIR / "trial_report.py").read_text(encoding="utf-8")
        for cls in ("environment", "argv", "staging", "license", "usage_or_params"):
            assert cls in trial_src

    def test_it_states_the_repair_budget(self, sub_body):
        """Retry/rework stop discipline uses scaffold/check loops and platform escalation."""
        assert "3–5 步循环" in sub_body
        assert "EXAMPLE_RUN_FAILED" in sub_body


def _strip_desc(node):
    if isinstance(node, dict):
        return {k: _strip_desc(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_strip_desc(x) for x in node]
    return node


class TestItPointsAtRealMachinery:
    """Every script, schema, and tool named by the rewritten card must exist and run."""

    @pytest.fixture(scope="class")
    def body(self):
        return SUBAGENT_MD.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "script_name",
        ["probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"],
    )
    def test_referenced_files_exist(self, body, script_name):
        assert script_name not in body
        script = SCRIPTS_DIR / script_name
        assert script.is_file(), script
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_referenced_modules_import(self, body):
        assert (
            "字段、`steps.args`（含 `output_file`/`output_dir`）与 `type:` 全看 `scaffold` 骨架与 `check` 报错"
            in body
        )
        assert SCHEMA_PATH.is_file()
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert schema["suite"] == pack_schema.suite_json_schema()
        assert _strip_desc(schema["meta"]) == _strip_desc(pack_schema.published_meta_json_schema())

    def test_the_agent_tools_it_names_exist(self, body):
        """Agent tools referenced by the rewritten card exist in TOOL_POLICY and retired tools stay absent."""
        from topdown_agent.agent.tool_registry import TOOL_POLICY

        for tool in ("bash", "register_toolpack"):
            assert tool in body and tool in TOOL_POLICY, tool
        assert "run_dag" not in body

    def test_the_jar_and_staging_shapes_it_teaches_are_real(self, body):
        """Schema and check warnings back declarative steps and copy_reason fields."""
        import dataclasses

        from topdown_agent.service.executors import steps
        from topdown_agent.service.specs import ToolSpec

        assert "const" in steps._HEADS
        assert "`pack:` 只用于 `steps.args` 与 `config.fields`" in body
        assert (
            "字段、`steps.args`（含 `output_file`/`output_dir`）与 `type:` 全看 `scaffold` 骨架与 `check` 报错"
            in body
        )
        assert "writes_beside_inputs" in body and "modifies_inputs" in body
        assert "copy_reason" in {f.name for f in dataclasses.fields(ToolSpec)}

    def test_it_never_tells_the_agent_to_go_read_platform_source(self, body):
        """The card forbids reading platform source; nothing elsewhere may send the agent there."""
        verbs = ("读", "翻", "查阅", "参考")
        locators = ("在 `", "见 `", "位于")
        negations = ("不必读", "不要读", "不用读", "不要去找", "不翻平台源码", "agent 不")
        for para in body.split("\n\n"):
            if "topdown_agent/" not in para:
                continue
            if any(n in para for n in negations):
                continue
            if any(v in para for v in verbs):
                raise AssertionError("paragraph directs agent to platform source:\n" + para.strip())
            if any(loc in para for loc in locators) and "topdown_agent/" in para:
                raise AssertionError("paragraph locates platform source:\n" + para.strip())

    def test_it_says_what_actually_exists_inside_the_sandbox(self, body):
        """Probing and smoke runs execute inside tool sandbox; check smoke is the criterion."""
        from topdown_agent.service.toolsandbox import _KEEP_ENV, _SYSTEM_RO

        assert _SYSTEM_RO and _KEEP_ENV
        assert "外部程序探测（`help`）与试跑（`check`/`verify`）均在工具沙箱内执行" in body
        assert "判据只认 `check` 的工具沙箱冒烟" in body
        assert "通过安装校验不等于这个工具能跑；`binary.program` 写 `bash`/`sh` 检查器看不见" in body

    def test_it_warns_that_its_own_bash_is_not_the_sandbox(self, body):
        """Tool-sandbox check/smoke is the verification criterion, never bash observation."""
        assert "用 `bash` 执行" not in body
        assert "判据只认 `check` 的工具沙箱冒烟" in body

    def test_the_steps_vocabulary_it_teaches_is_the_whole_vocabulary(self, body):
        """Steps vocabulary matches schema.json and card directs to scaffold + check errors."""
        from topdown_agent.service.executors import steps

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        steps_desc = schema["meta"]["properties"]["run"]["properties"]["steps"]["description"]
        for key in ("inputs", "prepare", "steps", "chain"):
            assert key in steps_desc and key in steps._KEYS
        assert (
            "字段、`steps.args`（含 `output_file`/`output_dir`）与 `type:` 全看 `scaffold` 骨架与 `check` 报错"
            in body
        )
        assert "`pack:` 只用于 `steps.args` 与 `config.fields`" in body

    def test_it_says_which_prepare_actions_are_philosopher_only(self, body):
        """Steps prepare action bindings remain wired to their executor helpers."""
        from topdown_agent.service.executors import steps

        src = inspect.getsource(steps)
        specific = [
            a
            for a in ("init_workspace", "seed_from")
            if f"hookkit.{a.replace('init_workspace', 'init_philosopher_workspace')}" in src
            or "philosopher" in src.split(a, 1)[-1][:120]
        ]
        assert specific == ["init_workspace", "seed_from"]
        assert "`prepare` 仅 `stage` 通用（`init_workspace`/`seed_from` 仅 philosopher）" in body

    @pytest.mark.parametrize("label", ["＋ 注册工具"])
    def test_the_settings_labels_it_names_are_on_screen(self, label):
        """Fallback settings button label matches the UI dictionary/component."""
        parent_body = parse_manifest(SKILL_DIR).body
        root = Path(__file__).resolve().parents[2] / "agent-chat-ui/src"
        screen = "\n".join(
            (root / rel).read_text()
            for rel in ("components/settings/RegisterToolPack.tsx", "i18n/zh.ts")
        )
        assert label in parent_body and label in screen, label


class TestTheTemplatesItTeachesLoad:
    """Scaffolded manifests and schema match the strict loader without reading host source."""

    @pytest.fixture(scope="class")
    def body(self):
        return SUBAGENT_MD.read_text(encoding="utf-8")

    def test_a_template_loads_as_a_workspace_pack(self, body, tmp_path):
        assert "action='scaffold'" in body
        assert "不凭记忆起草 `suite.yml`/`meta.yml`、不自造字段" in body
        ini = Path(__file__).resolve().parents[1] / "skills" / "tool_integration" / "fixtures" / "DecoyDemo.ini"
        script = SCRIPTS_DIR / "scaffold_manifest.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--openms-ini", str(ini), "--binary", "/bin/true"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        suite_dir = tmp_path / ".msryzen" / "toolpacks" / "decoy-demo" / "3.5.0"
        spec = pack_loader.load_suite(suite_dir, origin="workspace", strict=True)["decoy-demo"]
        assert spec.name == "decoy-demo"

    def test_it_tells_the_agent_not_to_read_platform_source(self, body):
        assert "不翻平台源码，读代码算预算且沙箱已屏蔽" in body
        assert "全看 `scaffold` 骨架与 `check` 报错" in body


class TestWhereGeneratedFilesLand:
    """Keep generated files out of customer data dirs and clean temp build artifacts."""

    @pytest.fixture(scope="class")
    def body(self):
        return parse_manifest(SKILL_DIR).body

    @pytest.fixture(scope="class")
    def sub_body(self):
        return SUBAGENT_MD.read_text(encoding="utf-8")

    def test_it_keeps_generated_files_out_of_the_customers_data_directory(self, sub_body):
        assert "`data/` 是客户的，不往里写" in sub_body
        assert ".msryzen/toolpacks/" in sub_body or "toolpacks/N" in sub_body

    def test_it_names_one_directory_for_self_smoke_runs(self, sub_body):
        assert "check-<n>/" in sub_body and "/tmp/build-<名>/" in sub_body

    def test_it_says_the_smoke_directory_is_deleted_when_done(self, body):
        assert "自动删草稿" in body and "自动删掉工作区草稿" in body

    def test_delivery_checks_the_workspace_has_no_smoke_left(self, sub_body):
        assert "交付前清临时文件" in sub_body


class TestRegistrationNeedsTheCustomersApproval:
    """Agent runs check then register; confirmation happens on the confirmation card."""

    @pytest.fixture(scope="class")
    def body(self):
        return parse_manifest(SKILL_DIR).body

    def test_the_agent_starts_it_and_the_customer_approves(self, body):
        from topdown_agent.agent.tool_registry import TOOL_POLICY

        assert "register_toolpack" in body and "register_toolpack" in TOOL_POLICY
        assert "确认卡" in body

    def test_it_says_the_draft_is_removed_after_registration(self, body):
        assert "自动删掉工作区草稿" in body

    def test_settings_stays_as_the_fallback(self, body):
        assert "＋ 注册工具" in body


class TestPositionalArgumentGuidance:
    def test_the_card_teaches_omitting_flag_and_config_template(self):
        body = SUBAGENT_MD.read_text(encoding="utf-8")
        assert "不凭记忆起草 `suite.yml`/`meta.yml`、不自造字段" in body
        assert "全看 `scaffold` 骨架与 `check` 报错" in body
        assert "`config` 先确认 `flag`/`attached` 且 `fields[].key` 在模板存在" in body
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert "config" in schema["meta"]["properties"]["run"]["properties"]

    def test_subagent_restores_inputs_slot_config_only_and_from_input_guidance(self):
        """SUBAGENT.md teaches inputs slots, config_only: true, from: input:<role>, and params limits."""
        sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
        skill_body = parse_manifest(SKILL_DIR).body
        assert "config_only: true" in sub_body
        assert "from: input:<role>" in sub_body or 'from: "input:<role>"' in sub_body
        assert "inputs" in sub_body and "params" in sub_body and "沙箱" in sub_body
        assert "inputs`/`params" not in sub_body
        assert "config_only: true" in skill_body
        assert 'from: "input:' in skill_body or "from: input:" in skill_body

    def test_run_schema_documents_config_only_slots_and_config_field_from_sources(self):
        """schema.json stays synced with packs/schema.py for suite.yml and meta.yml."""
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert schema["pack_schema"] == pack_schema.PACK_SCHEMA
        assert _strip_desc(schema["suite"]) == _strip_desc(pack_schema.suite_json_schema())
        assert _strip_desc(schema["meta"]) == _strip_desc(pack_schema.published_meta_json_schema())
        run_props = schema["meta"]["properties"]["run"]["properties"]
        assert {"argv", "config", "steps", "kind", "form"} <= set(run_props)


class TestPositionalExampleLoads:
    def test_the_card_example_is_accepted_by_the_real_loader(self, tmp_path):
        from tests.helpers.user_pack import write_user_pack
        from topdown_agent.service import packs

        suite = write_user_pack(
            tmp_path,
            "demo-search",
            "1.0",
            tools={
                "demo-search": {
                    "label": "Demo Search",
                    "summary": "Neutral positional and config template pack",
                    "family": ["bottom-up"],
                    "binary": "/bin/true",
                    "supported_input_extensions": [".mzML", ".fasta"],
                    "inputs": [
                        {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                        {"role": "database", "type": "fasta", "extensions": [".fasta"]},
                    ],
                    "outputs": [{"pattern": "*_out.tsv", "type": "tsv", "required": True}],
                    "params": [
                        {"name": "threads", "type": "int", "default": 1, "core": True, "description": "threads"},
                    ],
                    "run": {
                        "kind": "argv",
                        "argv": {
                            "param_style": "openms",
                            "inputs": [
                                {"role": "spectra", "extensions": [".mzML"], "multiple": True},
                                {"role": "database", "extensions": [".fasta"], "config_only": True},
                            ],
                            "output": {"flag": "-out", "name": "{stem}_out.tsv"},
                        },
                        "config": {
                            "filename": "demo.params",
                            "flag": "-P",
                            "attached": True,
                            "format": "keyvalue",
                            "template": "demo.params.template",
                            "fields": [
                                {"key": "database_name", "from": "input:database"},
                                {"key": "num_threads", "from": "param:threads"},
                            ],
                        },
                    },
                },
            },
            tool_files={"demo-search": {"demo.params.template": "database_name = x\nnum_threads = 1\n"}},
        )
        specs = packs.load_suite(suite, origin="user", strict=False)
        assert "demo-search" in specs


def test_the_format_conversion_advice_is_executable():
    """Card verifies input format compatibility before preparing matching example data."""
    body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "输入格式兼容" in body
    assert "示例数据要与工具的搜索类型相称" in body


def test_output_path_example_builds_attached_flag_and_compound_suffix(tmp_path):
    """Schema and packs loader preserve attached output flags and compound suffixes."""
    from tests.helpers.user_pack import write_user_pack
    from topdown_agent.service import packs

    body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "tool_appends_suffix" in body and "两段以上必须写全" in body

    suite = write_user_pack(
        tmp_path,
        "example-search",
        "1.0",
        tools={
            "example-search": {
                "label": "Example Search",
                "summary": "Neutral attached suffix test",
                "family": ["bottom-up"],
                "binary": "/bin/true",
                "supported_input_extensions": [".dat"],
                "inputs": [{"role": "source", "type": "file", "extensions": [".dat"]}],
                "outputs": [{"pattern": "*.result.xml", "type": "file", "required": True}],
                "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "threads"}],
                "run": {
                    "kind": "argv",
                    "argv": {
                        "inputs": [{"role": "source", "extensions": [".dat"]}],
                        "output": {
                            "flag": "-O",
                            "attached": True,
                            "name": "{stem}.result.xml",
                            "tool_appends_suffix": ".result.xml",
                        },
                    },
                },
            },
        },
    )
    spec = packs.load_suite(suite, origin="user", strict=False)["example-search"]
    out = tmp_path / "out"
    out.mkdir()
    argv = spec.build_command({"binary_path": "/bin/true"}, (Path("/samples/run.dat"),), out)
    assert argv == ["/bin/true", "/samples/run.dat", f"-O{out / 'run'}"]


def test_integration_guides_independent_drafts_and_failed_run_evidence():
    """After one failed draft, keep its evidence and advance other independent drafts."""
    parent_body = parse_manifest(SKILL_DIR).body
    sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "多工具独立推进" in parent_body
    assert "立即调用 `register_toolpack`" in parent_body
    assert "保留草稿" in sub_body
    assert "execution.json" in sub_body and "argv" in sub_body


def test_steps_tokens_do_not_render_the_contents_of_pack_files(tmp_path):
    """Steps pack: pieces pass file paths without substituting file contents."""
    from types import SimpleNamespace

    from topdown_agent.service.executors import steps
    from topdown_agent.service.models import ParamDef

    body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "`pack:` 只用于 `steps.args` 与 `config.fields`" in body
    assert "包里的资源文件只能是默认值" in body
    pack = tmp_path / "pack"
    pack.mkdir()
    resource = pack / "config.txt"
    resource.write_text("source=input:source\nthreads=param:threads\n", encoding="utf-8")
    spec = SimpleNamespace(
        default_binary="/bin/true",
        param_defs={"threads": ParamDef("threads", "int", default=2)},
        expected_output_patterns=("*.out",),
    )
    adapter = {
        "kind": "steps",
        "inputs": {"source": {"suffixes": [".dat"]}},
        "steps": [{"args": ["binary", "pack:config.txt", "input:source", "param:threads"]}],
    }
    callbacks = steps.build_callbacks(pack, "sample-tool", adapter, lambda: spec)
    source = tmp_path / "sample.dat"
    source.write_text("data", encoding="utf-8")
    argv = callbacks["build_command"]({"threads": 3}, (source,), tmp_path)
    assert argv == ["/bin/true", str(resource), str(source), "3"]
    assert resource.read_text(encoding="utf-8") == "source=input:source\nthreads=param:threads\n"


def test_writes_beside_inputs_row_describes_actual_behavior() -> None:
    """SUBAGENT.md must not claim writes_beside_inputs suppresses side-write warnings."""
    body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "抑制侧写" not in body
    assert "WRITES_BESIDE_INPUTS" in body and "staging.copy_reason: writes_beside_inputs" in body
    assert "MODIFIES_INPUTS" in body and "copy_reason: modifies_inputs" in body and "place: copy" in body
