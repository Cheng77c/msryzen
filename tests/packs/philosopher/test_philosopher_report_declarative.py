"""Declarative, wrapper, L4 advisory facts, and preflight tests for philosopher-report."""
from __future__ import annotations

import copy
import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import unwrap_body
from topdown_agent.service import checks, specs
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template

_PACK_TOOL_DIR = Path("packs/philosopher/5.1.0/tools/philosopher-report")
_PACK_SUITE_DIR = Path("packs/philosopher/5.1.0")
_BIN = "/opt/golden/bin/philosopher"


def _defaults(**overrides: Any) -> dict[str, Any]:
    spec = TOOL_SPECS["philosopher-report"]
    params = {name: pd.default for name, pd in spec.param_defs.items() if pd.default is not None}
    params["binary_path"] = _BIN
    params.update(overrides)
    return params


def _make_inputs(src: Path, *runs: str, fasta_name: str = "db.fasta", decoy: str = "rev_") -> tuple[Path, ...]:
    src.mkdir(parents=True, exist_ok=True)
    fasta = src / fasta_name
    body = f">sp|P1|X\nMSEQ\n>{decoy}sp|P1|X\nQESM\n" if decoy else ">sp|P1|X\nMSEQ\n"
    fasta.write_text(body, encoding="utf-8")
    peps: list[Path] = []
    for run in runs or ("r1",):
        pep = src / f"interact-{run}.pep.xml"
        pep.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
        peps.append(pep)
    return (*peps, fasta)


def _main_runs(steps: tuple[dict[str, Any], ...]) -> list[list[str]]:
    return [list(s["run"]) for s in steps if s.get("run") and not s.get("prepare")]


def _filter_argv(steps: tuple[dict[str, Any], ...]) -> list[str]:
    (argv,) = [a for a in _main_runs(steps) if len(a) > 1 and a[1] == "filter"]
    return argv


class TestNoHooksAndWrapperDeclaration:
    def test_hooks_and_shared_helper_removed(self) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        assert not (_PACK_TOOL_DIR / "hooks.py").exists()
        assert not (_PACK_SUITE_DIR / "shared.py").exists()
        assert spec.pack is not None
        assert not spec.pack.meta.get("hooks")
        assert spec.pack.meta["run"]["form"] == "wrapper"
        assert spec.pack.meta["run"]["script"] == "scripts/run.py"
        assert not hasattr(specs, "_report_experiments")
        assert not hasattr(specs, "_pepxml_run")


class TestDeclarativeValidationExactMessages:
    @pytest.mark.parametrize(
        ("case_id", "setup_fn", "params", "expected_body"),
        [
            (
                "unsupported-input",
                lambda d: (*_make_inputs(d / "in"), (d / "in" / "psm.tsv").write_text("x\n") and d / "in" / "psm.tsv"),
                {},
                "philosopher-report received unsupported input(s): ['psm.tsv']; "
                "expected pepXML(s) plus one decoy fasta",
            ),
            (
                "no-inputs",
                lambda d: (),
                {},
                "philosopher-report requires a .pepXML/.pep.xml input, got []",
            ),
            (
                "no-pepxml",
                lambda d: (_make_inputs(d / "in")[-1],),
                {},
                "philosopher-report requires a .pepXML/.pep.xml input, got ['db.fasta']",
            ),
            (
                "no-fasta",
                lambda d: (_make_inputs(d / "in")[0],),
                {},
                "philosopher-report requires exactly one .fas/.fasta (target+decoy database) input, got 0",
            ),
            (
                "two-fastas",
                lambda d: (
                    _make_inputs(d / "in")[0],
                    _make_inputs(d / "in")[-1],
                    _make_inputs(d / "in", fasta_name="other.fasta")[-1],
                ),
                {},
                "philosopher-report requires exactly one .fas/.fasta (target+decoy database) input, got 2",
            ),
            (
                "pepxml-missing",
                lambda d: (d / "val" / "interact-r1.pep.xml", _make_inputs(d / "db")[-1]),
                {},
                "pepXML does not exist: {ROOT}/val/interact-r1.pep.xml",
            ),
            (
                "fasta-missing",
                lambda d: (_make_inputs(d / "val")[0], d / "db" / "db.fasta"),
                {},
                "decoy fasta does not exist: {ROOT}/db/db.fasta",
            ),
            (
                "target-only-database",
                lambda d: _make_inputs(d / "in", decoy=""),
                {},
                "database 'db.fasta' has no decoy sequences (no '>rev_' headers): "
                "Philosopher FDR filtering needs a target+decoy database whose decoy prefix matches "
                "this step's decoy_prefix ('rev_'). Wire the decoy FASTA produced upstream, "
                "or align decoy_prefix with how it was built.",
            ),
            (
                "decoy-prefix-mismatch",
                lambda d: _make_inputs(d / "in", decoy="rev_"),
                {"decoy_prefix": "DECOY_"},
                "database 'db.fasta' has no decoy sequences (no '>DECOY_' headers): "
                "Philosopher FDR filtering needs a target+decoy database whose decoy prefix matches "
                "this step's decoy_prefix ('DECOY_'). Wire the decoy FASTA produced upstream, "
                "or align decoy_prefix with how it was built.",
            ),
            (
                "experiment-entry-empty-pattern",
                lambda d: _make_inputs(d / "in", "r1"),
                {"experiments": ["A="]},
                "philosopher-report experiments entry 'A=': expected '<experiment>=<run glob>' or '<run glob>'; "
                "an experiment name is letters, digits and _ . , + -",
            ),
            (
                "experiment-entry-malformed",
                lambda d: _make_inputs(d / "in", "r1"),
                {"experiments": ["bad name=r1*"]},
                "philosopher-report experiments entry 'bad name=r1*': expected '<experiment>=<run glob>' "
                "or '<run glob>'; an experiment name is letters, digits and _ . , + -",
            ),
            (
                "experiment-matches-no-run",
                lambda d: _make_inputs(d / "in", "r1", "r2"),
                {"experiments": ["A=r1*"]},
                "philosopher-report experiments: no entry matches run(s) ['r2']; entries are ['A=r1*'].",
            ),
            (
                "experiment-combined-pepxml-hint",
                lambda d: _make_inputs(d / "in", "combined"),
                {"experiments": ["A=r1*", "B=r2*"]},
                "philosopher-report experiments: no entry matches run(s) ['combined']; "
                "entries are ['A=r1*', 'B=r2*']. Only one pepXML arrived: the upstream peptideprophet "
                "step ran with combine=true, which merges every run into one file. Set combine=false "
                "on that step so each run keeps its own interact-<run>.pep.xml.",
            ),
        ],
    )
    def test_exact_refusal_message(
        self, tmp_path: Path, case_id: str, setup_fn: Any, params: dict[str, Any], expected_body: str,
    ) -> None:
        del case_id
        spec = TOOL_SPECS["philosopher-report"]
        inputs = setup_fn(tmp_path)
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(spec, tuple(inputs), params)
        assert unwrap_body(str(exc_info.value), "philosopher-report") == expected_body.replace("{ROOT}", str(tmp_path))

    def test_accepts_fa_database_and_valid_experiments(self, tmp_path: Path) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        inputs = _make_inputs(tmp_path / "in", "ctrl_1", "ctrl_treat_mix", fasta_name="db.fa")
        checks.validate_inputs(spec, inputs, {"experiments": ["c=ctrl"]})


class TestDeclarativeProgressAndPreflight:
    def test_progress_patterns_match_milestones_and_ignore_noise(self) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        running = checks.parse_progress(spec, 'time="15:24:22" level=info msg="Executing Filter  v5.1.0"', {}, "", 5.0)
        assert running is not None and running.status == "running" and running.message == "Executing Filter  v5.1.0"
        assert running.timestamp
        done = checks.parse_progress(spec, 'time="15:24:26" level=info msg="Done"', {}, "", 9.0)
        assert done is not None and done.status == "completed" and done.message == "Done"
        assert checks.parse_progress(spec, 'time="15:24:19" level=info msg=Done', {}, "", 1.0) is None
        assert checks.parse_progress(spec, 'time="15:24:19" level=warning msg="Filter skipped"', {}, "", 1.0) is None

    @pytest.mark.parametrize("combine_params,expect_error", [
        ({}, True),
        ({"combine": True}, True),
        ({"combine": False}, False),
    ])
    def test_preflight_graph_requires_detects_combined_ancestor(
        self, combine_params: dict[str, Any], expect_error: bool,
    ) -> None:
        tpl = validate({
            "id": "t",
            "label": "t",
            "description": "t",
            "steps": [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "val", "tool": "peptideprophet", "params": combine_params},
                {"step_id": "rep", "tool": "philosopher-report", "params": {"experiments": ["*"]}},
            ],
            "edges": [
                {"from": "search", "to": "val"},
                {"from": "val", "to": "rep"},
            ],
        })
        issues = [i for i in preflight_template(tpl).errors if i.code == "EXPERIMENTS_NEED_PER_RUN_PSMS"]
        assert bool(issues) is expect_error
        if expect_error:
            assert issues[0].field == "steps.val.params.combine"
            assert issues[0].message == (
                "step 'rep' [experiments_need_per_run]: rep.experiments groups runs into experiments, "
                "but val combine=true merges every run into one pepXML; set val.combine=false, "
                "or clear rep.experiments to report a single experiment"
            )


class TestAdvisoryL4EffectiveFilters:
    def test_emits_effective_filters_with_log_and_skips_without_log(self, tmp_path: Path) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        assert spec.pack is not None
        l4_checks = spec.pack.meta.get("checks") or []
        assert any(isinstance(c, dict) and c.get("advisory") is True for c in l4_checks)

        no_log = compute_facts(spec, output_files=(), input_paths=(), params={"psm_fdr": 0.05}, log_file=None)
        assert "effective_filters" not in no_log

        log = tmp_path / "philosopher-report_stdout.log"
        log.write_text("", encoding="utf-8")
        with_log = compute_facts(
            spec,
            output_files=(),
            input_paths=(),
            params={"psm_fdr": 0.05, "sequential": True, "report_decoys": True},
            log_file=log,
        )
        eff = with_log["effective_filters"]
        assert eff["psm_fdr"] == 0.05
        assert eff["peptide_fdr"] == 0.01
        assert eff["ion_fdr"] == 0.01
        assert eff["protein_fdr"] == 0.01
        assert eff["sequential"] is True
        assert eff["report_decoys"] is True
        assert "report_decoys only prints decoys" in eff["note"]

        no_inf = compute_facts(
            spec, output_files=(), input_paths=(), params={"inference": False, "sequential": True}, log_file=log,
        )["effective_filters"]
        assert no_inf["protein_fdr"] is None
        assert no_inf["sequential"] is False


class TestWrapperDryRunAndExecution:
    def test_inference_on_and_off_plans(self, tmp_path: Path) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        inputs = _make_inputs(tmp_path / "src")
        out_on = tmp_path / "out_on"
        out_on.mkdir()
        res_on = wrapper_exec.dry_run(spec, _defaults(inference=True), inputs, out_on)
        assert [a[1] for a in _main_runs(res_on.steps)] == ["database", "proteinprophet", "filter", "report"]
        flt_on = _filter_argv(res_on.steps)
        assert flt_on[flt_on.index("--protxml") + 1] == str(out_on / "combined.prot.xml")
        assert "--prot" in flt_on and "--razor" in flt_on

        out_off = tmp_path / "out_off"
        out_off.mkdir()
        res_off = wrapper_exec.dry_run(spec, _defaults(inference=False, sequential=True), inputs, out_off)
        assert [a[1] for a in _main_runs(res_off.steps)] == ["database", "filter", "report"]
        assert not {"--prot", "--protxml", "--razor", "--sequential"} & set(_filter_argv(res_off.steps))

    def test_single_multi_and_experiments_layout_without_mutating_disk(self, tmp_path: Path) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        single_in = _make_inputs(tmp_path / "s1", "run1")
        out_s = tmp_path / "out_s"
        out_s.mkdir()
        res_s = wrapper_exec.dry_run(spec, _defaults(), single_in, out_s)
        assert _filter_argv(res_s.steps)[_filter_argv(res_s.steps).index("--pepxml") + 1] == str(single_in[0])
        assert not any("link" in s for s in res_s.steps)

        multi_in = _make_inputs(tmp_path / "s2", "run2", "run1")
        out_m = tmp_path / "out_m"
        out_m.mkdir()
        res_m = wrapper_exec.dry_run(spec, _defaults(), multi_in, out_m)
        links = [s["link"] for s in res_m.steps if "link" in s]
        assert links == [str(out_m / "pepxml" / f"interact-run{n}.pep.xml") for n in (1, 2)]
        assert _filter_argv(res_m.steps)[_filter_argv(res_m.steps).index("--pepxml") + 1] == str(out_m / "pepxml")

        exp_in = _make_inputs(tmp_path / "s3", "ctrl1", "treat1")
        out_e = tmp_path / "out_e"
        out_e.mkdir()
        params = _defaults(experiments=["ctrl=ctrl*", "treat=treat*"])
        before = copy.deepcopy(params)
        res_e = wrapper_exec.dry_run(spec, params, exp_in, out_e)
        assert params == before
        assert list(out_e.iterdir()) == []
        made = [s["mkdir"] for s in res_e.steps if "mkdir" in s]
        assert made == [str(out_e / e / d) for e in ("ctrl", "treat") for d in ("", "pepxml")]
        for exp in ("ctrl", "treat"):
            exp_runs = [s["run"] for s in res_e.steps if s.get("run") and s.get("cwd") == str(out_e / exp)]
            assert [a[1:3] for a in exp_runs[:2]] == [["workspace", "--init"], ["database", "--annotate"]]
            (flt,) = [a for a in exp_runs if len(a) > 1 and a[1] == "filter"]
            assert flt[flt.index("--pepxml") + 1] == str(out_e / exp / "pepxml")

    def test_null_numeric_param_maps_to_param_error_and_nonascii_relinks(self, tmp_path: Path) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        inputs = _make_inputs(tmp_path / "库", "r1", fasta_name="库.fasta")
        out = tmp_path / "out"
        out.mkdir()
        res = wrapper_exec.dry_run(spec, _defaults(), inputs, out)
        links = [s for s in res.steps if "link" in s]
        assert links == [{"link": str(out / "database.fasta"), "to": str(inputs[-1])}]

        with pytest.raises(ParamError, match="NoneType"):
            wrapper_exec.dry_run(spec, _defaults(psm_fdr=None), inputs, out)

    def test_real_wrapper_execution_runs_experiments_and_checks_nonempty_psm(self, tmp_path: Path) -> None:
        spec = TOOL_SPECS["philosopher-report"]
        inputs = _make_inputs(tmp_path / "in", "ctrl_1", "treat_1")
        out = tmp_path / "out"
        out.mkdir()
        log_file = tmp_path / "calls.log"
        fake_bin = tmp_path / "fake_philosopher.py"
        fake_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import os, pathlib, sys\n"
            f"log = pathlib.Path({str(log_file)!r})\n"
            "with log.open('a', encoding='utf-8') as fh:\n"
            "    fh.write(f'{os.getcwd()}|{\" \".join(sys.argv[1:])}\\n')\n"
            "if len(sys.argv) > 1 and sys.argv[1] == 'report':\n"
            "    pathlib.Path('psm.tsv').write_text('Spectrum\\tPeptide\\n1\\tAA\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
        cmd = spec.build_command(
            _defaults(binary_path=str(fake_bin), experiments=["ctrl=ctrl_*", "treat=treat_*"]),
            inputs,
            out,
        )
        env = {**os.environ, "PYTHONPATH": str(Path("topdown_agent/service/executors").resolve())}
        proc = subprocess.run(cmd, cwd=str(out), env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        assert (out / "ctrl" / "psm.tsv").is_file()
        assert (out / "treat" / "psm.tsv").is_file()
        ctrl_pep = out / "ctrl" / "pepxml" / "interact-ctrl_1.pep.xml"
        treat_pep = out / "treat" / "pepxml" / "interact-treat_1.pep.xml"
        assert ctrl_pep.is_file() and not ctrl_pep.is_symlink()
        assert treat_pep.is_file() and not treat_pep.is_symlink()
        assert log_file.is_file()
        lines = log_file.read_text(encoding="utf-8").splitlines()
        assert any("workspace --init --nocheck" in ln for ln in lines)
        assert any(ln.startswith(f"{out / 'ctrl'}|filter ") for ln in lines)

    def test_materialize_link_copies_regular_file_without_leaving_symlink(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        executors_dir = str(Path("topdown_agent/service/executors").resolve())
        monkeypatch.syspath_prepend(executors_dir)
        spec_mod = importlib.util.spec_from_file_location(
            "_philosopher_report_run_test",
            _PACK_TOOL_DIR / "scripts" / "run.py",
        )
        assert spec_mod is not None and spec_mod.loader is not None
        mod = importlib.util.module_from_spec(spec_mod)
        monkeypatch.setitem(sys.modules, spec_mod.name, mod)
        spec_mod.loader.exec_module(mod)

        src = tmp_path / "src" / "interact-r1.pep.xml"
        src.parent.mkdir(parents=True)
        src.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
        out = tmp_path / "out"
        out.mkdir()
        dst = out / "ctrl" / "pepxml" / "interact-r1.pep.xml"

        mod._materialize_link(src, dst, out)

        assert dst.is_file()
        assert not dst.is_symlink()
        assert not os.path.samefile(src, dst)
        assert dst.read_text(encoding="utf-8") == "<msms_pipeline_analysis/>\n"

    @pytest.mark.asyncio
    async def test_experiments_run_tool_process_leaves_no_escaping_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from topdown_agent.runtime.models import InputSpec, InputType
        from topdown_agent.service import toolsandbox
        from topdown_agent.service.models import ToolServiceConfig
        from topdown_agent.service.runner import run_tool_process

        monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
        inputs = _make_inputs(tmp_path / "in", "ctrl_1", "treat_1")
        out = tmp_path / "out"
        fake_bin = tmp_path / "fake_philosopher.py"
        fake_bin.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, sys\n"
            "if len(sys.argv) > 1 and sys.argv[1] == 'report':\n"
            "    pathlib.Path('psm.tsv').write_text('Spectrum\\tPeptide\\n1\\tAA\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
        specs_in = tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.name) for p in inputs)
        cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
        res = await run_tool_process(
            TOOL_SPECS["philosopher-report"],
            specs_in,
            out,
            _defaults(
                binary_path=str(fake_bin),
                experiments=["ctrl=ctrl_*", "treat=treat_*"],
                run_id="phil-exp-symlink-check",
                _workspace_root=str(tmp_path),
            ),
            cfg,
        )
        assert res.status == "completed", (res.error_code, res.error_message)
        assert (out / "ctrl" / "psm.tsv").is_file() and (out / "treat" / "psm.tsv").is_file()
        assert not (out / "ctrl" / "pepxml" / "interact-ctrl_1.pep.xml").is_symlink()
        assert not (out / "treat" / "pepxml" / "interact-treat_1.pep.xml").is_symlink()

