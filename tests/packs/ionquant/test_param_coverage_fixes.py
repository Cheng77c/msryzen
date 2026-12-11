"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def _ionquant_cmd(tmp_path: Path, overrides: dict | None = None) -> list[str]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    mz = src / "run.mzML"; mz.write_text("<mzML/>")
    psm = src / "psm.tsv"; psm.write_text("Assigned Modifications\n")
    return list(wrapper_exec.dry_run(
        TOOL_SPECS["ionquant"],
        _defaults("ionquant", overrides), (mz, psm), _out(tmp_path),
    ).inner_argv)

class TestIonQuantCoverage:
    def test_silac_labels(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path, {
            "light_labels": "K0.0;R0.0", "heavy_labels": "K8.014199;R10.008269",
            "label_formula": "C(2)H(2)O", "requantify": False,
        })
        pairs = list(zip(cmd, cmd[1:], strict=False))
        assert ("--light", "K0.0;R0.0") in pairs
        assert ("--heavy", "K8.014199;R10.008269") in pairs
        assert ("--formula", "C(2)H(2)O") in pairs
        assert ("--requantify", "0") in pairs

    def test_label_flags_absent_without_labels(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path)
        for flag in ("--light", "--medium", "--heavy", "--formula", "--requantify"):
            assert flag not in cmd

    def test_mbr_tuning_is_sent_whenever_it_is_set(self, tmp_path: Path) -> None:
        """Not gated on --mbr: FragPipe sends the block on every label-free run.

        chemprot-ABPP-ipIAA's captured run has `--mbr 0` and still carries
        `--mbrrttol 1 --mbrtoprun 10 --ionfdr 0.01 --proteinfdr 1 --peptidefdr 1`
        (IonQuant's transferred-ion FDR thresholds also bound the requantify
        pass). Gating them here dropped `--ionfdr 0.01` from six templates —
        see tests/templates/test_ionquant_matches_captured_runs.py.
        """
        off = _ionquant_cmd(tmp_path, {"mbrrttol": 2.0})
        assert ("--mbrrttol", "2.0") in list(zip(off, off[1:], strict=False))
        unset = _ionquant_cmd(tmp_path, {})
        assert "--mbrrttol" not in unset
        on = _ionquant_cmd(tmp_path, {"mbr": True, "mbrrttol": 2.0, "mbrtoprun": 5,
                                      "ionfdr": 0.05})
        pairs = list(zip(on, on[1:], strict=False))
        assert ("--mbrrttol", "2.0") in pairs
        assert ("--mbrtoprun", "5") in pairs
        assert ("--ionfdr", "0.05") in pairs

    def test_ion_mobility_and_quant_strategy(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path, {
            "ionmobility": True, "imtol": 0.03, "uniqueness": 1,
            "intensitymode": 1, "minions": 2, "locprob": 0.75,
        })
        pairs = list(zip(cmd, cmd[1:], strict=False))
        assert ("--ionmobility", "1") in pairs
        assert ("--imtol", "0.03") in pairs
        assert ("--uniqueness", "1") in pairs
        assert ("--intensitymode", "1") in pairs
        assert ("--minions", "2") in pairs
        assert ("--locprob", "0.75") in pairs

    def test_extra_cmdline(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path, {"extra_cmdline": "--excludemods K42.0106"})
        assert "--excludemods" in cmd
