"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _out,
    _seed,
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_msconvert_every_flag_is_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "sample.raw")
        params = _defaults("msconvert", {
            "precision": 32, "zlib": True, "verbose": True, "extension": "mzML",
            "mz_precision": 64, "inten_precision": 32, "mz_truncation": 3,
            "inten_truncation": 2, "numpress_linear": True, "numpress_pic": True,
            "numpress_slof": True, "numpress_all": True, "numpress_linear_abs_tol": 1e-5,
            "mz_delta": True, "inten_delta": True, "mz_linear": True, "inten_linear": True,
            "noindex": True, "single_threaded": True, "continue_on_error": True,
            "merge": True, "combine_ion_mobility_spectra": True, "dda_processing": True,
            "gzip": True, "sim_as_spectra": True, "srm_as_spectra": True,
            "ignore_calibration_scans": True, "accept_zero_length_spectra": True,
            "ignore_missing_zero_samples": True, "ignore_unknown_instrument_error": True,
            "strip_location_from_source_files": True, "strip_version_from_software": True,
            "outfile": "out.mzML", "contact_info": str(tmp_path / "c.txt"),
            "filelist": str(tmp_path / "f.txt"), "config_file": str(tmp_path / "cfg.txt"),
            "mzmlb_chunk_size": 1, "mzmlb_compression_level": 4, "run_index_set": "1",
        })
        argv = TOOL_SPECS["msconvert"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["sample.raw"],), _out(tmp_path))
        self._assert("msconvert", argv, "msconvert.flags")

    def test_msconvert_zlib_off_flag_is_real(self, tmp_path: Path) -> None:
        # `wine msconvert.exe --help`: "-z [ --zlib ] [=arg(=1)] ... (add =off to disable
        # compression)"; run on 3.0.25323 it gives Compression-None / MS:1000576.
        f = _seed(tmp_path, "sample.raw")
        argv = TOOL_SPECS["msconvert"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("msconvert", {"zlib": False}), (f["sample.raw"],), _out(tmp_path))
        assert "--zlib=off" in argv
        self._assert("msconvert", argv, "msconvert.flags")
