"""PeptideProphet spec — argv composition, output staging, validation.

Split out from philosopher-report so ptmprophet (and other TPP nodes) have
a clean injection point between MSFragger and FDR filtering. The spec
stages the input pepXML into output_dir via symlink (PeptideProphet writes
its interact-*.pep.xml next to the input, not to cwd) and runs
`database --custom`, then `peptideprophet`, as a step plan. workspace --init
is the plan's preparation, carried out here (tests/service/_plans.carry_out)
through a stubbed subprocess.run.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests._links import stands_for
from tests.service._plans import carry_out, chain, main_argvs
from topdown_agent.service import checks
from topdown_agent.service.models import InputError, MultiParentPolicy
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks.models import CheckStatus, L4Input
from topdown_agent.service.specs import TOOL_SPECS


def _build(params, inputs, out):
    """build_command, then what the runner does before the programs run."""
    return carry_out(TOOL_SPECS["peptideprophet"].build_command(params, inputs, out), out)


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["peptideprophet"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_pair(tmp_path: Path) -> tuple[Path, Path]:
    pep = tmp_path / "search.pepXML"
    pep.write_text("<msms_pipeline_analysis/>")
    fas = tmp_path / "decoy.fas"
    fas.write_text(">x\nM\n>rev_x\nM\n")
    return pep, fas


@pytest.fixture
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        calls.append((tuple(cmd), kwargs.get("cwd")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def _parse_chain(cmd) -> tuple[list[str], list[str]]:
    parts = main_argvs(cmd)
    assert len(parts) == 2, parts
    return parts[0], parts[1]


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "peptideprophet" in TOOL_SPECS

    def test_default_policy_single(self) -> None:
        assert TOOL_SPECS["peptideprophet"].multi_parent == MultiParentPolicy.SINGLE


class TestBuildCommand:
    def test_workspace_init_side_effect(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        _build(_defaults(), (pep, fas), out)
        assert any(
            c[0][-3:] == ("workspace", "--init", "--nocheck") for c in stub_subprocess
        )

    def test_chains_database_then_peptideprophet(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(_defaults(), (pep, fas), out)
        db, pp = _parse_chain(cmd)
        assert db[1] == "database" and "--custom" in db and str(fas) in db
        assert "--nodecoys" in db
        assert pp[1] == "peptideprophet"
        assert "--database" in pp
        assert "--nonparam" in pp
        assert "--decoyprobs" in pp
        assert "--combine" in pp

    def test_stages_pepxml_via_symlink(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        _build(_defaults(), (pep, fas), out)
        staged = out / pep.name
        assert stands_for(staged, pep)

    def test_peptideprophet_consumes_staged_pepxml(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(_defaults(), (pep, fas), out)
        _, pp = _parse_chain(cmd)
        # The trailing positional arg should be the staged pepXML in output_dir.
        assert pp[-1] == str(out / pep.name)

    def test_output_prefix_propagates(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(
            _defaults({"output_prefix": "interact-MYRUN"}), (pep, fas), out,
        )
        _, pp = _parse_chain(cmd)
        idx = pp.index("--output")
        assert pp[idx + 1] == "interact-MYRUN"

    def test_decoy_tag_propagates(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(
            _defaults({"decoy_prefix": "DECOY_"}), (pep, fas), out,
        )
        db, pp = _parse_chain(cmd)
        idx = db.index("--prefix"); assert db[idx + 1] == "DECOY_"
        idx = pp.index("--decoy");  assert pp[idx + 1] == "DECOY_"

    def test_optional_flags_off(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(
            _defaults({"ppm": False, "accmass": False, "nonparam": False,
                       "decoyprobs": False, "combine": False}),
            (pep, fas), out,
        )
        _, pp = _parse_chain(cmd)
        for flag in ("--ppm", "--accmass", "--nonparam", "--decoyprobs", "--combine"):
            assert flag not in pp


class TestValidateInputs:
    def test_rejects_missing_fasta(self, tmp_path: Path) -> None:
        # 匹配"缺 decoy fasta"这个语义，而不是旧的数量文案("got 1")——
        # 输入数量不再固定为 2(--combine 要收多份 pepXML)，报错改为按缺失类别给出。
        pep, _ = _make_pair(tmp_path)
        with pytest.raises(InputError, match=r"\.fas"):
            checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep,), _defaults())

    def test_rejects_non_pepxml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("")
        fas = tmp_path / "d.fas"; fas.write_text(">x\nM\n")
        with pytest.raises(InputError, match="pepXML"):
            checks.validate_inputs(TOOL_SPECS["peptideprophet"], (bad, fas), _defaults())

    def test_rejects_non_fasta(self, tmp_path: Path) -> None:
        pep, _ = _make_pair(tmp_path)
        bad = tmp_path / "notes.txt"; bad.write_text("")
        with pytest.raises(InputError, match=r"\.fas"):
            checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep, bad), _defaults())

    def test_passes_valid(self, tmp_path: Path) -> None:
        pep, fas = _make_pair(tmp_path)
        checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep, fas), _defaults())

    def test_rejects_target_only_fasta(self, tmp_path: Path) -> None:
        # Regression (H4): PeptideProphet FDR is meaningless without decoys.
        pep, _ = _make_pair(tmp_path)
        target_only = tmp_path / "target_only.fas"
        target_only.write_text(">sp|P1|X\nMSEQ\n>sp|P2|Y\nKKRE\n")
        with pytest.raises(InputError, match="no decoy sequences"):
            checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep, target_only), _defaults())

    def test_passes_reversed_order(self, tmp_path: Path) -> None:
        """Regression: inputs arrive in parent-edge order. When a
        ``database→peptideprophet`` edge is declared before
        ``msfragger→peptideprophet``, the runner yields ``[fasta, pepXML]``.
        validate_inputs must match by extension (like build_command) instead
        of positional unpacking, or the one-shot DAG dies with the opaque
        "input validation failed" while a manual submit_step succeeds."""
        pep, fas = _make_pair(tmp_path)
        checks.validate_inputs(TOOL_SPECS["peptideprophet"], (fas, pep), _defaults())


# ---------------------------------------------------------------------------
# --combine 必须真的能合并多份 pepXML
#
# 真实故障(作业 23148708 / 23148889，两个独立会话，模式逐字相同):
# 3 份 rep 的单作业跑到 validate 步崩溃——
#     InputError: validate-psm takes exactly 2 inputs (pepXML + decoy fasta), got 4
# 各跑了 45 / 41 分钟才失败，search 之前全部成功。
#
# 19 个模板(glyco/labile/open/HLA 系列)的 validate 步都带 `"combine": true`，
# 而 philosopher 对该标志的官方描述是:
#     --combine   combine the results from PeptideProphet into a single result file
# 也就是说模板意图本就是「多份 pepXML 合并成一份结果」。
#
# 但实现两头都不支持:校验层硬编码 `len(inputs) != 2` 直接拒收;
# 构建层即使收到多个也只取 pepxmls[0]。**`--combine` 标志一直在传，却从未生效。**
#
# 注:不能改用 map_over 逐份跑来"绕开"——那会让每份 rep 各自建一个 PeptideProphet
# 半监督模型。该模型需要足够 PSM 才拟合得好，合并建模是科学上正确的做法，
# 也是 FragPipe 的原生行为。
# ---------------------------------------------------------------------------


def _mk_pepxml(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.write_text("<?xml version='1.0'?><msms_pipeline_analysis/>")
    return p


def test_per_run_output_is_named_after_the_run(
    tmp_path: Path, stub_subprocess: list[tuple],
) -> None:
    """P17: without --combine Philosopher writes `<output>-<run>.pep.xml`. The
    output stays `interact`, so every run lands as interact-<run>.pep.xml — the
    name philosopher-report groups experiments by — not interact-PXD-<run>."""
    pep, fas = _make_pair(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    cmd = _build(_defaults({"combine": False}), (pep, fas), out)
    _, pp = _parse_chain(cmd)
    assert "--combine" not in pp
    assert pp[pp.index("--output") + 1] == "interact"


def test_combine_accepts_multiple_pepxml(tmp_path: Path) -> None:
    """校验层必须放行 N 份 pepXML + 1 份 decoy fasta。"""
    fasta = tmp_path / "decoys.fas"
    fasta.write_text(">rev_X\nPEPTIDE\n")
    peps = [_mk_pepxml(tmp_path, f"rep{i}.pepXML") for i in (1, 2, 3)]

    checks.validate_inputs(TOOL_SPECS["peptideprophet"], (*peps, fasta), _defaults())


def test_combine_passes_every_pepxml_to_philosopher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """构建层必须把每一份 pepXML 都交给 philosopher，而不是只给第一份。"""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    fasta = tmp_path / "decoys.fas"
    fasta.write_text(">rev_X\nPEPTIDE\n")
    peps = [_mk_pepxml(tmp_path, f"rep{i}.pepXML") for i in (1, 2, 3)]

    argv = _build(
        _defaults({"combine": True}), (*peps, fasta), tmp_path
    )
    chain_ = chain(argv)

    assert "--combine" in chain_
    for pep in peps:
        assert pep.name in chain_, f"{pep.name} 没有出现在命令里——--combine 无从合并"


def test_single_pepxml_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """单份输入的既有行为不能因这次放宽而改变。"""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    fasta = tmp_path / "decoys.fas"
    fasta.write_text(">rev_X\nPEPTIDE\n")
    pep = _mk_pepxml(tmp_path, "only.pepXML")

    checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep, fasta), _defaults())
    argv = _build(_defaults(), (pep, fasta), tmp_path)
    assert "only.pepXML" in chain(argv)


def test_still_rejects_input_without_any_pepxml(tmp_path: Path) -> None:
    """放宽数量不等于放弃校验:一份 pepXML 都没有仍须报错。"""
    fasta = tmp_path / "decoys.fas"
    fasta.write_text(">rev_X\nPEPTIDE\n")
    with pytest.raises(InputError):
        checks.validate_inputs(TOOL_SPECS["peptideprophet"], (fasta,), _defaults())


# ── 债务 D17：decoy 前缀校验必须用本步的 decoy_prefix ────────────────────────

def _write_fasta(tmp_path, prefix: str):
    fa = tmp_path / "db.fasta"
    fa.write_text(f">sp|P1|A\nMKV\n>{prefix}sp|P1|A\nVKM\n", encoding="utf-8")
    pep = tmp_path / "search.pepXML"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    return pep, fa


def test_peptideprophet_accepts_custom_decoy_prefix(tmp_path):
    from topdown_agent.service.specs import TOOL_SPECS

    pep, fa = _write_fasta(tmp_path, "DECOY_")
    checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep, fa), {"decoy_prefix": "DECOY_"})


def test_peptideprophet_rejects_prefix_mismatch_and_names_the_prefix(tmp_path):
    import pytest

    from topdown_agent.service.models import InputError
    from topdown_agent.service.specs import TOOL_SPECS

    pep, fa = _write_fasta(tmp_path, "DECOY_")
    with pytest.raises(InputError, match="rev_"):
        checks.validate_inputs(TOOL_SPECS["peptideprophet"], (pep, fa), {})


# ── a Comet-style `.pep.xml` input (real Philosopher 5.1.0 reads it and names
# its output interact-<run>.pep.xml, identical to a `.pepXML` input) ─────────


def test_peptideprophet_accepts_pep_xml_suffix(tmp_path, stub_subprocess):
    from topdown_agent.service.specs import TOOL_SPECS

    pep, fa = _write_fasta(tmp_path, "rev_")
    comet = tmp_path / "sample.pep.xml"
    comet.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    checks.validate_inputs(TOOL_SPECS["peptideprophet"], (comet, fa), {})
    out = tmp_path / "out"; out.mkdir()
    _, pp = _parse_chain(_build(_defaults({"combine": False}), (comet, fa), out))
    assert pp[-1] == str(out / "sample.pep.xml")
    assert pp[pp.index("--output") + 1] == "interact"


def test_peptideprophet_declares_pep_xml_extension() -> None:
    assert ".pep.xml" in TOOL_SPECS["peptideprophet"].supported_input_extensions
    role = next(r for r in TOOL_SPECS["peptideprophet"].inputs if r.role == "psms")
    assert ".pep.xml" in role.extensions


def test_a_run_that_scored_nothing_is_not_complete(tmp_path):
    """pruk2026 PXD060431 (real binaries): a Comet 2026.03 pepXML has no
    deltacnstar; PeptideProphet reads no data, writes an interact file with no
    peptideprophet_result and still says Done."""
    empty = tmp_path / "interact-a.pep.xml"
    empty.write_text('<msms_pipeline_analysis><spectrum_query spectrum="a.1.1.2">'
                     "</spectrum_query></msms_pipeline_analysis>")
    log = tmp_path / "pp.log"
    log.write_text("read in no data\nDone\n")
    spec = TOOL_SPECS["peptideprophet"]
    failed = l4.run_l4_checks(L4Input(spec=spec, output_root=tmp_path, output_files=(str(empty),), log_file=log))
    assert len(failed.results) == 1
    assert failed.results[0].status is CheckStatus.FAILED
    assert failed.results[0].fail_run is True
    assert "deltacnstar" in failed.results[0].reason and "Percolator" in failed.results[0].reason

    scored = tmp_path / "interact-b.pep.xml"
    scored.write_text('<msms_pipeline_analysis><peptideprophet_result probability="0.9"/>'
                      "</msms_pipeline_analysis>")
    passed = l4.run_l4_checks(
        L4Input(spec=spec, output_root=tmp_path, output_files=(str(empty), str(scored)), log_file=log),
    )
    assert len(passed.results) == 1
    assert passed.results[0].status is CheckStatus.PASSED
