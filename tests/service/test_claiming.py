"""Products are claimed by declared pattern; the verdict is exit code + required outputs (C11)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from topdown_agent.service.claiming import claim_outputs, judge, required_products
from topdown_agent.service.specs import TOOL_SPECS, OutputDecl


def _spec(accept_nonzero: bool = False, outputs=None, patterns=(),
          required_any=()) -> SimpleNamespace:
    return SimpleNamespace(
        name="fake",
        outputs=(OutputDecl("*.out", required=True), OutputDecl("*.log2")) if outputs is None else outputs,
        expected_output_patterns=patterns,
        accept_nonzero_exit_if_output_valid=accept_nonzero,
        required_any=required_any,
    )


def test_exit_zero_with_required_outputs_completes(tmp_path: Path) -> None:
    # 改写（P0-4，D1）：这里原来写空文件、断言「空文件也算产物，内容从不读」。
    # 现在必需产物为 0 字节算没生成（见 test_judge_p04.py 的 0 字节用例）；
    # 非空文件的内容仍然从不读，所以写一个内容无意义的非空文件。
    (tmp_path / "a.out").write_text("x")
    claimed = claim_outputs(_spec(), tmp_path)
    assert claimed == (str(tmp_path / "a.out"),)
    j = judge(_spec(), 0, claimed, tmp_path)
    assert (j.status, j.error_code) == ("completed", None)
    # *.log2 声明了却没生成，但它不是 required：判成功，且**不出任何提醒**——
    # 可选产物大多取决于参数，逐次罗列没有可操作性，只会淹没真正的警告（C11）。
    assert j.warnings == ()


def test_no_warning_either_way_about_optional_outputs(tmp_path: Path) -> None:
    """可选产物在与不在，都不产生提醒：产出了什么由认领清单和结果事实说明。"""
    for name in ("a.out", "b.log2"):
        (tmp_path / name).write_text("x")
    j = judge(_spec(), 0, claim_outputs(_spec(), tmp_path), tmp_path)
    assert (j.status, j.warnings) == ("completed", ())


def test_the_required_products_are_told_apart_from_the_optional_ones(tmp_path: Path) -> None:
    """The other half of missing_required: which of the files in hand IS the
    required product. A check that reports on the products needs that — an
    optional log saying nothing must not stand in for the results table."""
    for name in ("a.out", "b.log2"):
        (tmp_path / name).write_text("x")
    claimed = claim_outputs(_spec(), tmp_path)
    assert required_products(_spec(), claimed, tmp_path) == (str(tmp_path / "a.out"),)


def test_a_required_any_group_marks_every_shape_it_allows(tmp_path: Path) -> None:
    (tmp_path / "psm.tsv").write_text("x")
    spec = _spec(outputs=(), patterns=("psm.tsv",),
                 required_any=(("psm.tsv", "nested/psm.tsv"),))
    claimed = claim_outputs(spec, tmp_path)
    assert required_products(spec, claimed, tmp_path) == (str(tmp_path / "psm.tsv"),)


def test_missing_required_output_fails_and_names_the_pattern(tmp_path: Path) -> None:
    (tmp_path / "a.log2").write_text("x")
    j = judge(_spec(), 0, claim_outputs(_spec(), tmp_path), tmp_path)
    assert (j.status, j.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "missing required outputs" in j.message and "*.out" in j.message


def test_nonzero_exit_fails_unless_the_spec_opts_in(tmp_path: Path) -> None:
    (tmp_path / "a.out").write_text("x")
    j = judge(_spec(), 2, claim_outputs(_spec(), tmp_path), tmp_path)
    assert (j.status, j.error_code, j.message) == ("failed", "NON_ZERO_EXIT", "fake failed with exit code 2")


def test_nonzero_exit_opted_in_completes_with_a_warning(tmp_path: Path) -> None:
    (tmp_path / "a.out").write_text("x")
    spec = _spec(accept_nonzero=True)
    j = judge(spec, 1, claim_outputs(spec, tmp_path), tmp_path)
    assert j.status == "completed" and j.error_code is None
    # 只有退出码那一条提醒：缺了的可选产物 *.log2 不再单独提醒（C11）。
    assert len(j.warnings) == 1
    assert "exited with code 1" in j.warnings[0]


def test_nonzero_exit_opted_in_still_needs_the_required_outputs(tmp_path: Path) -> None:
    spec = _spec(accept_nonzero=True)
    j = judge(spec, 1, claim_outputs(spec, tmp_path), tmp_path)
    assert (j.status, j.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")


def test_run_records_are_never_claimed(tmp_path: Path) -> None:
    (tmp_path / ".run").mkdir()
    (tmp_path / ".run" / "x.out").write_text("x")
    spec = _spec(outputs=(OutputDecl("*.out"), OutputDecl(".run/*.out"), OutputDecl("*")))
    assert claim_outputs(spec, tmp_path) == ()


def test_topfd_nested_msalign_and_html_directory_are_claimed(tmp_path: Path) -> None:
    # 改写（P0-4，D1）：必需产物不能是 0 字节，所以写有内容的文件；内容本身仍不读。
    (tmp_path / "s_file").mkdir()
    (tmp_path / "s_file" / "s_ms1.msalign").write_text("x")
    (tmp_path / "s_html").mkdir()
    for name in ("s_ms2.msalign", "s_ms1.feature", "s_ms2.feature", "s_stdout.log"):
        (tmp_path / name).write_text("x")
    spec = TOOL_SPECS["topfd"]
    claimed = claim_outputs(spec, tmp_path)
    assert claimed == tuple(sorted(str(tmp_path / n) for n in (
        "s_file/s_ms1.msalign", "s_html", "s_ms1.feature", "s_ms2.feature", "s_ms2.msalign")))
    assert judge(spec, 0, claimed, tmp_path).status == "completed"


def test_a_star_does_not_cross_a_directory(tmp_path: Path) -> None:
    # "*.out" is required at the top level; one in a subdirectory does not count.
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.out").write_text("x")
    spec = _spec(outputs=(OutputDecl("*.out", required=True), OutputDecl("sub/*")))
    claimed = claim_outputs(spec, tmp_path)
    assert claimed == (str(tmp_path / "sub" / "a.out"),)
    assert judge(spec, 0, claimed, tmp_path).error_code == "OUTPUT_VALIDATION_FAILED"


def _report_spec():
    return TOOL_SPECS["philosopher-report"]


class TestARequirementSeveralShapesCanMeet:
    """`required_any`：一组里命中任意一条就算满足。

    philosopher-report 的表在单实验时写在顶层、`experiments` 那种形状写在
    `<实验>/` 下，`_hit` 逐段匹配，没有哪个 glob 同时覆盖两种；把十条声明全标成
    可选之后，这一步就没有任何 required 输出了——退出码 0、目录里什么都没有的
    运行判成 completed，空报告能顺着边流进定量。
    """

    @staticmethod
    def _group_spec():
        return _spec(
            outputs=(OutputDecl("psm.tsv", "psm_tsv"), OutputDecl("*/psm.tsv", "psm_tsv")),
            required_any=(("psm.tsv", "*/psm.tsv"),),
        )

    def test_either_shape_satisfies_the_group(self, tmp_path: Path) -> None:
        spec = self._group_spec()
        top, nested = tmp_path / "single", tmp_path / "per-experiment"
        top.mkdir()
        (top / "psm.tsv").write_text("Spectrum\n")
        (nested / "expA").mkdir(parents=True)
        (nested / "expA" / "psm.tsv").write_text("Spectrum\n")

        for root in (top, nested):
            assert judge(spec, 0, claim_outputs(spec, root), root).status == "completed", root

    def test_matching_nothing_fails_and_names_the_group(self, tmp_path: Path) -> None:
        spec = self._group_spec()
        (tmp_path / "unrelated.log").write_text("x")

        verdict = judge(spec, 0, claim_outputs(spec, tmp_path), tmp_path)

        assert (verdict.status, verdict.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
        assert "missing required outputs" in verdict.message
        assert "psm.tsv or */psm.tsv" in verdict.message

    def test_philosopher_report_that_wrote_nothing_is_a_failure(self, tmp_path: Path) -> None:
        """判定基线 philosopher-report/empty 记的就是这一条。"""
        spec = _report_spec()

        verdict = judge(spec, 0, claim_outputs(spec, tmp_path), tmp_path)

        assert (verdict.status, verdict.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")

    def test_philosopher_report_passes_in_both_of_its_run_shapes(self, tmp_path: Path) -> None:
        spec = _report_spec()
        single, per_experiment = tmp_path / "single", tmp_path / "experiments"
        single.mkdir()
        for name in ("psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv"):
            (single / name).write_text("header\n")
        for experiment in ("expA", "expB"):
            (per_experiment / experiment).mkdir(parents=True)
            for name in ("psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv"):
                (per_experiment / experiment / name).write_text("header\n")

        for root in (single, per_experiment):
            assert judge(spec, 0, claim_outputs(spec, root), root).status == "completed", root


def test_a_spec_without_outputs_claims_its_expected_patterns(tmp_path: Path) -> None:
    (tmp_path / "result.txt").write_text("ok")
    (tmp_path / "scratch.tmp").write_text("x")
    spec = _spec(outputs=(), patterns=("result.txt",))
    claimed = claim_outputs(spec, tmp_path)
    assert claimed == (str(tmp_path / "result.txt"),)
    assert judge(spec, 0, claimed, tmp_path).status == "completed"


def test_g4fix1_a_params_file_the_builder_writes_is_a_product_of_the_run(tmp_path: Path) -> None:
    """G4FIX-1 / C02: msfragger-closed's builder writes fragger.params before the
    'before' snapshot; the program only adds the pin and pepXML. The declared
    fragger.params output must still be claimed, or msbooster has no params input."""
    from topdown_agent.service.claiming import claim, snapshot_outputs

    (tmp_path / "fragger.params").write_text("database_name = x\n")          # builder
    before = snapshot_outputs(tmp_path)
    (tmp_path / "s.pin").write_text("a\n")                                    # the program
    (tmp_path / "s.pepXML").write_text("<x/>")
    claimed = claim(TOOL_SPECS["msfragger-closed"], tmp_path, before)
    assert {Path(p).name for p in claimed.fresh} == {"fragger.params", "s.pin", "s.pepXML"}


def test_g4fix1_an_ordinary_declared_output_left_by_an_earlier_run_stays_stale(tmp_path: Path) -> None:
    """The flag is per declaration: other outputs keep the 'unchanged = earlier run' rule."""
    from topdown_agent.service.claiming import claim, snapshot_outputs

    (tmp_path / "old.pin").write_text("a\n")
    before = snapshot_outputs(tmp_path)
    claimed = claim(TOOL_SPECS["msfragger-closed"], tmp_path, before)
    assert claimed.fresh == () and [Path(p).name for p in claimed.stale] == ["old.pin"]
