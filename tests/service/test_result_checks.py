"""Unit tests for L1/L2 result check engine and three-level verification status."""
from __future__ import annotations

import logging
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import artifact_types, claiming, declarative, hookkit
from topdown_agent.service.result_checks import (
    DEFAULT_FORMAT_CHECKERS,
    DEFAULT_LIMITS,
    CheckLayer,
    CheckLimits,
    CheckResult,
    CheckStatus,
    DomainCheckInput,
    L1Input,
    VerificationOutcome,
    VerificationStatus,
    check_fasta,
    check_msalign,
    check_mzml,
    check_tsv,
    determine_verification_status,
    resolve_format_checker,
    run_l1_checks,
    run_l2_check,
)
from topdown_agent.service.specs import OutputDecl


def _make_spec(
    *,
    outputs: tuple[OutputDecl, ...] | None = None,
    required_any: tuple[tuple[str, ...], ...] = (),
    accept_nonzero: bool = False,
    exit_code_is_hash: bool = False,
    known_failures: tuple[object, ...] = (),
    failure_sources: tuple[str, ...] = (),
    log_noise: tuple[str, ...] = (),
) -> SimpleNamespace:
    default_outputs = (OutputDecl("*.out", required=True), OutputDecl("*.opt"))
    return SimpleNamespace(
        name="sample-tool",
        outputs=default_outputs if outputs is None else outputs,
        expected_output_patterns=(),
        required_any=required_any,
        accept_nonzero_exit_if_output_valid=accept_nonzero,
        exit_code_is_hash=exit_code_is_hash,
        known_failures=known_failures,
        failure_sources=failure_sources,
        log_noise=log_noise,
    )


def _by_name(results: tuple[CheckResult, ...]) -> dict[str, list[CheckResult]]:
    grouped: dict[str, list[CheckResult]] = {}
    for item in results:
        grouped.setdefault(item.name, []).append(item)
    return grouped


def _res(layer: CheckLayer, status: CheckStatus, name: str = "chk") -> CheckResult:
    return CheckResult(layer=layer, name=name, status=status, reason=str(status))


class TestModels:
    def test_check_result_is_frozen_and_layers_exclude_unused_l4(self) -> None:
        assert [layer.value for layer in CheckLayer] == ["L1", "L2", "L3"]
        assert {status.value for status in CheckStatus} == {"passed", "failed", "skipped", "error"}
        res = CheckResult(
            layer=CheckLayer.L3,
            name="l3.domain",
            status=CheckStatus.PASSED,
            reason="ok",
            target="/tmp/a.tsv",
        )
        assert res.layer is CheckLayer.L3
        assert res.target == "/tmp/a.tsv"
        with pytest.raises(FrozenInstanceError):
            res.status = CheckStatus.FAILED  # type: ignore[misc] — verifying frozen dataclass

    def test_domain_check_input_rejects_unmapped_with_results(self) -> None:
        with pytest.raises(ValueError, match="unmapped"):
            DomainCheckInput(mapped=False, results=(_res(CheckLayer.L3, CheckStatus.PASSED),))

    def test_domain_check_input_rejects_wrong_layer(self) -> None:
        with pytest.raises(ValueError, match="L3"):
            DomainCheckInput(mapped=True, results=(_res(CheckLayer.L2, CheckStatus.PASSED),))

    def test_default_limits_are_positive_and_omit_time_budget(self) -> None:
        assert DEFAULT_LIMITS.max_head_bytes > 0
        assert DEFAULT_LIMITS.max_tail_bytes > 0
        assert DEFAULT_LIMITS.max_scan_bytes > 0
        assert not hasattr(DEFAULT_LIMITS, "time_budget_s")

    def test_artifact_types_extensions_of_inherits_parent(self) -> None:
        table = {
            "tsv": artifact_types.ArtifactType("tsv", (".tsv",), "table"),
            "tsv.sub": artifact_types.ArtifactType("tsv.sub", (), "refined table"),
            "custom": artifact_types.ArtifactType("custom", (".dat",), "custom"),
        }
        assert artifact_types.extensions_of(table, "tsv") == (".tsv",)
        assert artifact_types.extensions_of(table, "tsv.sub") == (".tsv",)
        assert artifact_types.extensions_of(table, "custom") == (".dat",)
        assert artifact_types.extensions_of(table, "unknown") == ()
        assert artifact_types.extensions_of(table, None) == ()


class TestL1Checks:
    def test_exit_zero_with_required_output_and_clean_log_passes(self, tmp_path: Path) -> None:
        out = tmp_path / "result.out"
        out.write_text("ok\n", encoding="utf-8")
        spec = _make_spec()
        results = run_l1_checks(
            L1Input(
                spec=spec,
                exit_code=0,
                claimed=(str(out),),
                output_root=tmp_path,
                log_lines=("INFO: finished 10 items",),
            )
        )
        grouped = _by_name(results)
        assert grouped["l1.exit_code"][0].status is CheckStatus.PASSED
        assert grouped["l1.required_outputs"][0].status is CheckStatus.PASSED
        assert grouped["l1.table_data_rows"][0].status is CheckStatus.SKIPPED
        assert grouped["l1.log_errors"][0].status is CheckStatus.PASSED

    def test_nonzero_exit_fails_exit_check_and_skips_output_check(self, tmp_path: Path) -> None:
        out = tmp_path / "result.out"
        out.write_text("ok\n", encoding="utf-8")
        results = run_l1_checks(
            L1Input(spec=_make_spec(), exit_code=2, claimed=(str(out),), output_root=tmp_path)
        )
        grouped = _by_name(results)
        assert grouped["l1.exit_code"][0].status is CheckStatus.FAILED
        assert "exit code 2" in grouped["l1.exit_code"][0].reason
        assert grouped["l1.required_outputs"][0].status is CheckStatus.SKIPPED
        assert grouped["l1.log_errors"][0].status is CheckStatus.SKIPPED

    def test_accepted_nonzero_exit_with_required_output_passes_with_warning(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "result.out"
        out.write_text("ok\n", encoding="utf-8")
        spec = _make_spec(accept_nonzero=True)
        results = run_l1_checks(
            L1Input(spec=spec, exit_code=1, claimed=(str(out),), output_root=tmp_path)
        )
        grouped = _by_name(results)
        assert grouped["l1.exit_code"][0].status is CheckStatus.PASSED
        assert "exited with code 1" in grouped["l1.exit_code"][0].reason
        assert grouped["l1.required_outputs"][0].status is CheckStatus.PASSED

    def test_unknown_exit_code_fails_process_check(self, tmp_path: Path) -> None:
        out = tmp_path / "result.out"
        out.write_text("ok\n", encoding="utf-8")
        results = run_l1_checks(
            L1Input(spec=_make_spec(), exit_code=None, claimed=(str(out),), output_root=tmp_path)
        )
        grouped = _by_name(results)
        assert grouped["l1.exit_code"][0].status is CheckStatus.FAILED
        assert "unknown" in grouped["l1.exit_code"][0].reason

    def test_missing_or_empty_required_output_fails_unless_allow_empty(
        self, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty.out"
        empty.write_text("", encoding="utf-8")
        strict_spec = _make_spec(outputs=(OutputDecl("*.out", required=True, allow_empty=False),))
        strict_results = _by_name(
            run_l1_checks(
                L1Input(spec=strict_spec, exit_code=0, claimed=(str(empty),), output_root=tmp_path)
            )
        )
        assert strict_results["l1.exit_code"][0].status is CheckStatus.PASSED
        assert strict_results["l1.required_outputs"][0].status is CheckStatus.FAILED
        assert "0 bytes" in strict_results["l1.required_outputs"][0].reason

        allow_spec = _make_spec(outputs=(OutputDecl("*.out", required=True, allow_empty=True),))
        allow_results = _by_name(
            run_l1_checks(
                L1Input(spec=allow_spec, exit_code=0, claimed=(str(empty),), output_root=tmp_path)
            )
        )
        assert allow_results["l1.required_outputs"][0].status is CheckStatus.PASSED

    def test_stale_only_required_output_reports_earlier_run(self, tmp_path: Path) -> None:
        old = tmp_path / "old.out"
        old.write_text("stale\n", encoding="utf-8")
        results = _by_name(
            run_l1_checks(
                L1Input(
                    spec=_make_spec(),
                    exit_code=0,
                    claimed=(),
                    stale=(str(old),),
                    output_root=tmp_path,
                )
            )
        )
        assert results["l1.required_outputs"][0].status is CheckStatus.FAILED
        assert "old.out" in results["l1.required_outputs"][0].reason

    def test_table_header_only_fails_and_table_with_rows_passes(self, tmp_path: Path) -> None:
        header_only = tmp_path / "psm.tsv"
        header_only.write_text("col_a\tcol_b\n", encoding="utf-8")
        spec = _make_spec(outputs=(OutputDecl("*.tsv", required=True, type="psm_tsv"),))
        bad = _by_name(
            run_l1_checks(
                L1Input(spec=spec, exit_code=0, claimed=(str(header_only),), output_root=tmp_path)
            )
        )
        assert bad["l1.required_outputs"][0].status is CheckStatus.PASSED
        assert bad["l1.table_data_rows"][0].status is CheckStatus.FAILED
        assert "0 data row" in bad["l1.table_data_rows"][0].reason

        header_only.write_text("col_a\tcol_b\n1\t2\n", encoding="utf-8")
        good = _by_name(
            run_l1_checks(
                L1Input(spec=spec, exit_code=0, claimed=(str(header_only),), output_root=tmp_path)
            )
        )
        assert good["l1.table_data_rows"][0].status is CheckStatus.PASSED

    def test_allow_empty_tsv_is_skipped_by_table_row_check(self, tmp_path: Path) -> None:
        empty_tsv = tmp_path / "opt.tsv"
        empty_tsv.write_text("col_a\tcol_b\n", encoding="utf-8")
        spec = _make_spec(
            outputs=(OutputDecl("*.tsv", required=True, type="tsv", allow_empty=True),)
        )
        results = _by_name(
            run_l1_checks(
                L1Input(spec=spec, exit_code=0, claimed=(str(empty_tsv),), output_root=tmp_path)
            )
        )
        assert results["l1.table_data_rows"][0].status is CheckStatus.SKIPPED

    def test_log_error_words_and_known_runtime_failure_fail_while_log_noise_passes(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "result.out"
        out.write_text("ok\n", encoding="utf-8")
        noisy_spec = _make_spec(log_noise=(r"^INFO: 0 errors$",))
        clean = _by_name(
            run_l1_checks(
                L1Input(
                    spec=noisy_spec,
                    exit_code=0,
                    claimed=(str(out),),
                    output_root=tmp_path,
                    log_lines=("INFO: 0 errors",),
                )
            )
        )
        assert clean["l1.log_errors"][0].status is CheckStatus.PASSED

        bad = _by_name(
            run_l1_checks(
                L1Input(
                    spec=_make_spec(),
                    exit_code=0,
                    claimed=(str(out),),
                    output_root=tmp_path,
                    log_lines=(
                        "ERROR: failed to write spectrum index",
                        "what(): filesystem error: cannot rename: Permission denied",
                    ),
                )
            )
        )
        assert bad["l1.log_errors"][0].status is CheckStatus.FAILED
        assert "failed to write spectrum index" in bad["l1.log_errors"][0].reason

    def test_l1_checker_exception_is_fail_open_and_marked_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        tsv = tmp_path / "data.tsv"
        tsv.write_text("a\tb\n1\t2\n", encoding="utf-8")
        spec = _make_spec(outputs=(OutputDecl("*.tsv", required=True, type="tsv"),))

        def _boom(*_args: object, **_kwargs: object) -> tuple[str | None, list[str]]:
            raise RuntimeError("simulated table check crash")

        monkeypatch.setattr(declarative, "run_check", _boom)
        with caplog.at_level(logging.ERROR):
            results = _by_name(
                run_l1_checks(
                    L1Input(spec=spec, exit_code=0, claimed=(str(tsv),), output_root=tmp_path)
                )
            )
        table_res = results["l1.table_data_rows"][0]
        assert table_res.status is CheckStatus.ERROR
        assert "RuntimeError" in table_res.reason
        assert "simulated table check crash" in caplog.text

    def test_l1_judge_exception_is_fail_open_and_marked_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("simulated judge crash")

        monkeypatch.setattr(claiming, "judge", _boom)
        with caplog.at_level(logging.ERROR):
            results = _by_name(
                run_l1_checks(
                    L1Input(spec=_make_spec(), exit_code=0, claimed=(), output_root=tmp_path)
                )
            )
        assert results["l1.exit_code"][0].status is CheckStatus.ERROR
        assert "simulated judge crash" in caplog.text


class TestL2Mzml:
    @pytest.mark.parametrize(
        "content",
        [
            '<?xml version="1.0" encoding="utf-8"?>\n<mzML version="1.1.0"><run/></mzML>\n',
            '<?xml version="1.0"?>\n<!-- header -->\n<indexedmzML><mzML></mzML></indexedmzML>\n',
            "\ufeff<mzML></mzML>",
        ],
    )
    def test_valid_mzml_passes(self, tmp_path: Path, content: str) -> None:
        p = tmp_path / "sample.mzML"
        p.write_text(content, encoding="utf-8")
        res = run_l2_check("mzml", p, root=tmp_path)
        assert res.layer is CheckLayer.L2
        assert res.status is CheckStatus.PASSED

    def test_large_mzml_reads_head_and_tail_only(self, tmp_path: Path) -> None:
        p = tmp_path / "large.mzML"
        p.write_bytes(b"<indexedmzML><mzML>" + (b"x" * 2048) + b"</mzML></indexedmzML>\n")
        limits = CheckLimits(max_head_bytes=64, max_tail_bytes=64, max_scan_bytes=128)
        res = check_mzml(p, limits, root=tmp_path)
        assert res.status is CheckStatus.PASSED

    @pytest.mark.parametrize(
        ("payload", "expected_fragment"),
        [
            (b"", "empty"),
            (b"<mzML><run>", "closing"),
            (b"<indexedmzML><mzML></mzML>", "closing"),
            (b"<mzML><run/></mzXML>", "closing"),
            (b"<html><body>hi</body></html>", "root"),
            (b"\x00\x01\x02binary", "binary"),
        ],
    )
    def test_invalid_mzml_fails(
        self, tmp_path: Path, payload: bytes, expected_fragment: str
    ) -> None:
        p = tmp_path / "bad.mzML"
        p.write_bytes(payload)
        res = run_l2_check("mzml", p, root=tmp_path)
        assert res.status is CheckStatus.FAILED
        assert expected_fragment in res.reason.lower()

    def test_missing_or_directory_mzml_fails(self, tmp_path: Path) -> None:
        sub = tmp_path / "subdir"
        sub.mkdir()
        assert run_l2_check("mzml", tmp_path / "missing.mzML", root=tmp_path).status is CheckStatus.FAILED
        assert run_l2_check("mzml", sub, root=tmp_path).status is CheckStatus.FAILED
        assert run_l2_check("mzml", tmp_path, root=tmp_path).status is CheckStatus.FAILED

    def test_hookkit_exports_public_mz_closers(self) -> None:
        assert hasattr(hookkit, "MZ_CLOSERS")
        assert b"</mzML>" in hookkit.MZ_CLOSERS
        assert b"</indexedmzML>" in hookkit.MZ_CLOSERS


class TestL2Msalign:
    def test_valid_msalign_and_refinements_pass(self, tmp_path: Path) -> None:
        p = tmp_path / "spec.msalign"
        p.write_text(
            "# generated header\nBEGIN IONS\nID=0\n100.0\t50.0\t1\nEND IONS\n\n"
            "BEGIN IONS\nID=1\n200.0\t80.0\t2\nEND IONS\n",
            encoding="utf-8",
        )
        for tid in ("msalign", "msalign.ms1", "msalign.ms2"):
            res = run_l2_check(tid, p, root=tmp_path)
            assert res.status is CheckStatus.PASSED

    def test_large_msalign_valid_and_truncated_use_head_tail(self, tmp_path: Path) -> None:
        block = "BEGIN IONS\nID=1\n100.0\t50.0\t1\nEND IONS\n"
        limits = CheckLimits(max_head_bytes=128, max_tail_bytes=128, max_scan_bytes=200)
        good = tmp_path / "big_ok.msalign"
        good.write_text(block * 20, encoding="utf-8")
        assert check_msalign(good, limits, root=tmp_path).status is CheckStatus.PASSED

        bad = tmp_path / "big_trunc.msalign"
        bad.write_text(block * 20 + "BEGIN IONS\nID=99\n100.0\t50.0\t1\n", encoding="utf-8")
        res = check_msalign(bad, limits, root=tmp_path)
        assert res.status is CheckStatus.FAILED
        assert "END IONS" in res.reason

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "# comment only\n\n",
            "BEGIN IONS\nID=0\n100.0\t50.0\t1\n",
            "END IONS\n",
            "BEGIN IONS\nBEGIN IONS\nEND IONS\n",
            "BEGIN IONS\nEND IONS\nEND IONS\n",
        ],
    )
    def test_invalid_msalign_fails(self, tmp_path: Path, content: str) -> None:
        p = tmp_path / "bad.msalign"
        p.write_text(content, encoding="utf-8")
        assert run_l2_check("msalign", p, root=tmp_path).status is CheckStatus.FAILED


class TestL2Fasta:
    def test_valid_fasta_and_target_decoy_refinement_pass(self, tmp_path: Path) -> None:
        p = tmp_path / "db.fasta"
        p.write_text("\ufeff>sp|P00001|PROT1\nMKTAYIAK\n>rev_sp|P00001|PROT1\nKAIYATKM\n", encoding="utf-8")
        for tid in ("fasta", "fasta.target_decoy"):
            assert run_l2_check(tid, p, root=tmp_path).status is CheckStatus.PASSED

    def test_large_fasta_passes_within_head_budget(self, tmp_path: Path) -> None:
        p = tmp_path / "big.fasta"
        p.write_text(">seq1\n" + ("ACDEFGHIK\n" * 100) + ">seq2\n", encoding="utf-8")
        limits = CheckLimits(max_head_bytes=64, max_tail_bytes=64, max_scan_bytes=128)
        assert check_fasta(p, limits, root=tmp_path).status is CheckStatus.PASSED

    @pytest.mark.parametrize(
        "payload",
        [
            b"",
            b"MKTAYIAK\n",
            b"col1\tcol2\n1\t2\n",
            b">\nMKTAYIAK\n",
            b">sp|P00001|NOSEQ\n",
            b">sp|P00001|EMPTY\n>sp|P00002|OK\nACDE\n",
            b"\x1f\x8b\x08\x00gzipped",
        ],
    )
    def test_invalid_fasta_fails(self, tmp_path: Path, payload: bytes) -> None:
        p = tmp_path / "bad.fasta"
        p.write_bytes(payload)
        assert run_l2_check("fasta", p, root=tmp_path).status is CheckStatus.FAILED


class TestL2Tsv:
    @pytest.mark.parametrize("type_id", ["tsv", "psm_tsv", "psm_tsv.quant", "prsm_tsv", "protein_tsv"])
    def test_valid_tsv_class_types_pass(self, tmp_path: Path, type_id: str) -> None:
        p = tmp_path / "table.tsv"
        p.write_text("col_a\tcol_b\n1\t2\n", encoding="utf-8")
        assert run_l2_check(type_id, p, root=tmp_path).status is CheckStatus.PASSED

    def test_tsv_with_comments_passes(self, tmp_path: Path) -> None:
        p = tmp_path / "commented.tsv"
        p.write_text("# comment line\ncol_a\tcol_b\tcol_c\n1\t2\t3\n", encoding="utf-8")
        assert check_tsv(p, root=tmp_path).status is CheckStatus.PASSED

    def test_single_column_tsv_without_tabs_passes(self, tmp_path: Path) -> None:
        p = tmp_path / "single_col.tsv"
        p.write_text("# comment\nprotein_id\nP00001\nP00002\n", encoding="utf-8")
        res = check_tsv(p, root=tmp_path)
        assert res.status is CheckStatus.PASSED

    def test_tsv_preamble_plus_header_without_data_fails(self, tmp_path: Path) -> None:
        p = tmp_path / "preamble_header.tsv"
        p.write_text("Parameters:\ncol_a\tcol_b\n", encoding="utf-8")
        res = check_tsv(p, root=tmp_path)
        assert res.status is CheckStatus.FAILED
        assert "column count" in res.reason.lower()

    def test_large_tsv_passes_with_small_head_budget(self, tmp_path: Path) -> None:
        p = tmp_path / "big.tsv"
        p.write_text("col_a\tcol_b\n" + ("val1\tval2\n" * 500), encoding="utf-8")
        limits = CheckLimits(max_head_bytes=64, max_tail_bytes=64, max_scan_bytes=128)
        assert check_tsv(p, limits, root=tmp_path).status is CheckStatus.PASSED

    def test_tsv_trailing_tabs_and_trailing_empty_header_cols_pass(self, tmp_path: Path) -> None:
        trailing_row_tabs = tmp_path / "trailing_row_tabs.tsv"
        trailing_row_tabs.write_text("col_a\tcol_b\n1\t2\t\t\n", encoding="utf-8")
        assert check_tsv(trailing_row_tabs, root=tmp_path).status is CheckStatus.PASSED

        trailing_header_empty = tmp_path / "trailing_header_empty.tsv"
        trailing_header_empty.write_text("col_a\tcol_b\t\t\n1\t2\n", encoding="utf-8")
        assert check_tsv(trailing_header_empty, root=tmp_path).status is CheckStatus.PASSED

        fewer_nonempty_row_cols = tmp_path / "fewer_row_cols.tsv"
        fewer_nonempty_row_cols.write_text("col_a\tcol_b\tcol_c\n1\t2\n", encoding="utf-8")
        assert check_tsv(fewer_nonempty_row_cols, root=tmp_path).status is CheckStatus.PASSED

    def test_tsv_hash_prefixed_header_passes(self, tmp_path: Path) -> None:
        direct = tmp_path / "hash_header.tsv"
        direct.write_text("#Scan\tPeptide\tScore\n101\tACDE\t0.01\n", encoding="utf-8")
        assert check_tsv(direct, root=tmp_path).status is CheckStatus.PASSED

        after_meta = tmp_path / "meta_and_hash_header.tsv"
        after_meta.write_text("# generated by tool\n#Scan\tPeptide\n101\tACDE\n", encoding="utf-8")
        assert check_tsv(after_meta, root=tmp_path).status is CheckStatus.PASSED

    def test_tsv_extra_nonempty_column_fails(self, tmp_path: Path) -> None:
        extra_col = tmp_path / "extra_col.tsv"
        extra_col.write_text("col_a\tcol_b\n1\t2\t3\n", encoding="utf-8")
        assert check_tsv(extra_col, root=tmp_path).status is CheckStatus.FAILED

        sparse_extra = tmp_path / "sparse_extra.tsv"
        sparse_extra.write_text("col_a\tcol_b\n1\t\t3\n", encoding="utf-8")
        assert check_tsv(sparse_extra, root=tmp_path).status is CheckStatus.FAILED

        hash_extra = tmp_path / "hash_extra.tsv"
        hash_extra.write_text("#Scan\tPeptide\n101\tACDE\n102\tFGHI\tEXTRA\n", encoding="utf-8")
        assert check_tsv(hash_extra, root=tmp_path).status is CheckStatus.FAILED

    @pytest.mark.parametrize(
        "payload",
        [
            b"",
            b"# comment only\n",
            b"single_header\n",
            b"col_a\tcol_b\n",
            b"Parameters:\ncol_a\tcol_b\n",
            b"Parameters summary\ncol_a\tcol_b\tcol_c\n1\t2\t3\n",
            b"col_a\tcol_b\n1\t\t3\n",
            b"col_a\tcol_b\n1\t2\t3\n",
            b"\x00\x01\x02\x03",
            b"\xff\xfeinvalid_utf8",
        ],
    )
    def test_invalid_tsv_fails(self, tmp_path: Path, payload: bytes) -> None:
        p = tmp_path / "bad.tsv"
        p.write_bytes(payload)
        assert run_l2_check("tsv", p, root=tmp_path).status is CheckStatus.FAILED


class TestL2DispatchSecurityAndIsolation:
    def test_unregistered_or_binary_type_is_skipped_not_passed(self, tmp_path: Path) -> None:
        p = tmp_path / "sample.raw"
        p.write_bytes(b"opaque")
        res = run_l2_check("raw", p, root=tmp_path)
        assert res.layer is CheckLayer.L2
        assert res.status is CheckStatus.SKIPPED
        assert res.status is not CheckStatus.PASSED

    def test_format_checkers_dict_and_resolve_function(self, tmp_path: Path) -> None:
        assert isinstance(DEFAULT_FORMAT_CHECKERS, dict)
        assert resolve_format_checker("msalign.ms2") is check_msalign
        assert resolve_format_checker("psm_tsv.quant") is check_tsv
        assert resolve_format_checker("raw") is None

        def _custom_json(
            path: Path, _limits: CheckLimits = DEFAULT_LIMITS, *, root: Path
        ) -> CheckResult:
            assert root == tmp_path
            ok = path.read_text(encoding="utf-8").strip().startswith("{")
            return CheckResult(
                layer=CheckLayer.L2,
                name="l2.json",
                status=CheckStatus.PASSED if ok else CheckStatus.FAILED,
                reason="json object check",
                target=str(path),
            )

        p = tmp_path / "a.json"
        p.write_text('{"k": 1}', encoding="utf-8")
        res = run_l2_check("json", p, root=tmp_path, checkers={"json": _custom_json})
        assert res.status is CheckStatus.PASSED

    def test_checker_exception_is_fail_open_logged_and_marked_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        def _exploding_checker(
            _path: Path, _limits: CheckLimits = DEFAULT_LIMITS, *, root: Path
        ) -> CheckResult:
            del root
            raise RuntimeError("parser exploded")

        p = tmp_path / "a.mzML"
        p.write_text("<mzML></mzML>", encoding="utf-8")
        with caplog.at_level(logging.ERROR):
            res = run_l2_check("mzml", p, root=tmp_path, checkers={"mzml": _exploding_checker})
        assert res.layer is CheckLayer.L2
        assert res.status is CheckStatus.ERROR
        assert res.status is not CheckStatus.PASSED
        assert "RuntimeError" in res.reason
        assert "parser exploded" in caplog.text

    def test_l2_omitting_root_raises_type_error(self, tmp_path: Path) -> None:
        p = tmp_path / "sample.mzML"
        p.write_text("<mzML></mzML>\n", encoding="utf-8")
        with pytest.raises(TypeError):
            run_l2_check("mzml", p)  # type: ignore[call-arg] — verifying required keyword-only root
        with pytest.raises(TypeError):
            check_mzml(p)  # type: ignore[call-arg] — verifying required keyword-only root
        with pytest.raises(TypeError):
            check_msalign(p)  # type: ignore[call-arg] — verifying required keyword-only root
        with pytest.raises(TypeError):
            check_fasta(p)  # type: ignore[call-arg] — verifying required keyword-only root
        with pytest.raises(TypeError):
            check_tsv(p)  # type: ignore[call-arg] — verifying required keyword-only root

    @pytest.mark.parametrize(
        ("type_id", "filename", "content"),
        [
            ("mzml", "secret.mzML", "<mzML></mzML>\n"),
            ("msalign", "secret.msalign", "BEGIN IONS\nID=0\nEND IONS\n"),
            ("fasta", "secret.fasta", ">sp|P1\nACDE\n"),
            ("tsv", "secret.tsv", "a\tb\n1\t2\n"),
        ],
    )
    def test_l2_refuses_leaf_symlink_escape(
        self, tmp_path: Path, type_id: str, filename: str, content: str
    ) -> None:
        outside = tmp_path / "outside"
        output_root = tmp_path / "run_out"
        outside.mkdir()
        output_root.mkdir()
        secret = outside / filename
        secret.write_text(content, encoding="utf-8")
        link = output_root / filename
        link.symlink_to(secret)

        with_root = run_l2_check(type_id, link, root=output_root)
        assert with_root.status is CheckStatus.FAILED
        assert "refused" in with_root.reason.lower()

    def test_l2_refuses_outside_root_absolute_path_and_symlink_parent(
        self, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside"
        output_root = tmp_path / "run_out"
        outside.mkdir()
        output_root.mkdir()
        secret = outside / "secret.tsv"
        secret.write_text("a\tb\n1\t2\n", encoding="utf-8")
        (output_root / "sub").symlink_to(outside)
        symlink_root = tmp_path / "root_link"
        symlink_root.symlink_to(outside)

        via_dir_link = run_l2_check("tsv", output_root / "sub" / "secret.tsv", root=output_root)
        assert via_dir_link.status in (CheckStatus.FAILED, CheckStatus.ERROR)

        outside_direct = run_l2_check("tsv", secret, root=output_root)
        assert outside_direct.status in (CheckStatus.FAILED, CheckStatus.ERROR)

        via_symlink_root = run_l2_check("tsv", symlink_root / "secret.tsv", root=symlink_root)
        assert via_symlink_root.status in (CheckStatus.FAILED, CheckStatus.ERROR)


class TestVerificationStatus:
    @pytest.mark.parametrize(
        ("l1", "l2", "l3", "expected"),
        [
            # L1-L3 all pass -> domain_verified
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (VerificationStatus.DOMAIN_VERIFIED, True, True, True),
            ),
            # Explicit L1 exception: optional skipped L1 sub-checks do not block L1
            (
                (
                    _res(CheckLayer.L1, CheckStatus.PASSED, "l1.exit_code"),
                    _res(CheckLayer.L1, CheckStatus.SKIPPED, "l1.table_data_rows"),
                ),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (VerificationStatus.DOMAIN_VERIFIED, True, True, True),
            ),
            # L2 partial skip (one PASSED + one SKIPPED) must NOT pass L2 -> unverified
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (
                    _res(CheckLayer.L2, CheckStatus.PASSED, "l2.mzml"),
                    _res(CheckLayer.L2, CheckStatus.SKIPPED, "l2.raw"),
                ),
                None,
                (VerificationStatus.UNVERIFIED, True, False, None),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (
                    _res(CheckLayer.L2, CheckStatus.PASSED, "l2.mzml"),
                    _res(CheckLayer.L2, CheckStatus.SKIPPED, "l2.raw"),
                ),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (VerificationStatus.UNVERIFIED, True, False, True),
            ),
            # Mapped L3 partial skip must NOT pass L3 -> unverified
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(
                    mapped=True,
                    results=(
                        _res(CheckLayer.L3, CheckStatus.PASSED),
                        _res(CheckLayer.L3, CheckStatus.SKIPPED),
                    ),
                ),
                (VerificationStatus.UNVERIFIED, True, True, False),
            ),
            # L1-L2 pass and unmapped (None or mapped=False) -> format_valid
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                None,
                (VerificationStatus.FORMAT_VALID, True, True, None),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=False),
                (VerificationStatus.FORMAT_VALID, True, True, None),
            ),
            # L1-L2 pass, mapped=True, L3 failed/error/skipped/empty -> unverified
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.FAILED),)),
                (VerificationStatus.UNVERIFIED, True, True, False),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.ERROR),)),
                (VerificationStatus.UNVERIFIED, True, True, False),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.SKIPPED),)),
                (VerificationStatus.UNVERIFIED, True, True, False),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=()),
                (VerificationStatus.UNVERIFIED, True, True, False),
            ),
            # L1 pass, L2 failed/error/skipped/empty -> unverified regardless of L3
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.FAILED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (VerificationStatus.UNVERIFIED, True, False, True),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.ERROR),),
                None,
                (VerificationStatus.UNVERIFIED, True, False, None),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.SKIPPED),),
                None,
                (VerificationStatus.UNVERIFIED, True, False, None),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (),
                None,
                (VerificationStatus.UNVERIFIED, True, False, None),
            ),
            # L1 failed/error/skipped/empty -> unverified even if L2 and L3 pass
            (
                (_res(CheckLayer.L1, CheckStatus.FAILED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (VerificationStatus.UNVERIFIED, False, True, True),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.ERROR),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                None,
                (VerificationStatus.UNVERIFIED, False, True, None),
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.SKIPPED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                None,
                (VerificationStatus.UNVERIFIED, False, True, None),
            ),
            (
                (),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                None,
                (VerificationStatus.UNVERIFIED, False, True, None),
            ),
        ],
    )
    def test_three_level_status_combinations(
        self,
        l1: tuple[CheckResult, ...],
        l2: tuple[CheckResult, ...],
        l3: DomainCheckInput | None,
        expected: tuple[VerificationStatus, bool, bool, bool | None],
    ) -> None:
        expected_status, expected_l1, expected_l2, expected_l3 = expected
        outcome = determine_verification_status(l1, l2, l3)
        assert isinstance(outcome, VerificationOutcome)
        assert outcome.status is expected_status
        assert outcome.l1_passed is expected_l1
        assert outcome.l2_passed is expected_l2
        assert outcome.l3_passed is expected_l3
        assert outcome.reason

    def test_status_rejects_mismatched_layers(self) -> None:
        with pytest.raises(ValueError, match="L1"):
            determine_verification_status((_res(CheckLayer.L2, CheckStatus.PASSED),), ())
        with pytest.raises(ValueError, match="L2"):
            determine_verification_status(
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
            )
