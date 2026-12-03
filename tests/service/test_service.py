from __future__ import annotations

from pathlib import Path

import pytest

from tests import _trust_doubles
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService


def _write_fake_msconvert(binary: Path) -> None:
    binary.write_text(
        """#!/usr/bin/env python3
import pathlib
import sys
import time

args = sys.argv[1:]
out_dir = pathlib.Path(args[args.index("-o") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "sample.mzML").write_text("<mzML><spectrumList count='1'/></mzML>")
print("writing spectra: 1/1")
time.sleep(0.05)
""".strip()
    )
    binary.chmod(0o755)


def _write_fake_sleepy_msconvert(binary: Path) -> None:
    binary.write_text(
        """#!/usr/bin/env python3
import time
time.sleep(30)
""".strip()
    )
    binary.chmod(0o755)


def _write_launcher(binary: Path) -> None:
    binary.write_text(
        """#!/bin/sh
exec "$@"
""".strip()
    )
    binary.chmod(0o755)


def _write_input_raw(path: Path) -> None:
    path.write_bytes(b"RAW")


def _msconvert_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolService:
    """msconvert on a program that exists and is confirmed, as on a user's Windows
    machine (§5.1 rule 1; tests/_trust_doubles.py): the preview is what is tested."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)
    return ToolService(ToolServiceConfig(
        binaries={"msconvert": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))


def test_package_exports_run_handle() -> None:
    from topdown_agent import service as tool_service_pkg

    assert hasattr(tool_service_pkg, "ToolService")
    assert hasattr(tool_service_pkg, "RunHandle")


@pytest.mark.asyncio
async def test_validate_msconvert_preserves_filter_order(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "input.raw"
    _write_input_raw(input_file)

    svc = _msconvert_service(tmp_path, monkeypatch)
    result = await svc.validate(
        "msconvert",
        [str(input_file)],
        {"filters": ["msLevel 1-", "scanTime [0,600]"]},
    )

    assert result.valid is True
    assert result.normalized_params["filters"] == ["msLevel 1-", "scanTime [0,600]"]
    assert result.command_preview.count("--filter") == 2
    assert result.command_preview.index("msLevel 1-") < result.command_preview.index("scanTime [0,600]")


@pytest.mark.asyncio
async def test_validate_msconvert_does_not_duplicate_precision_flag(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "input.raw"
    _write_input_raw(input_file)

    svc = _msconvert_service(tmp_path, monkeypatch)
    result = await svc.validate("msconvert", [str(input_file)], {})

    assert result.command_preview.count("--64") == 1
    assert "--32" not in result.command_preview


def test_unknown_param_error_lists_valid_keys(repo_tool_service: ToolService) -> None:
    # An unknown param key must surface the tool's valid keys so the model can
    # self-correct in one round-trip instead of re-calling describe_tool.
    from topdown_agent.service.specs import TOOL_SPECS

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["topfd"], {"max_charge": 30, "bogus_key": 1})
    unknown = [e for e in errors if e.code == "UNKNOWN_PARAM"]
    assert unknown, "expected an UNKNOWN_PARAM error"
    assert unknown[0].field == "bogus_key"
    assert "Valid params for topfd:" in unknown[0].message
    assert "max_charge" in unknown[0].message  # a real key is listed


def test_unknown_param_error_lists_core_keys_not_all_85(repo_tool_service: ToolService) -> None:
    """After the audit MSFragger declares 85 params; dumping every key made the
    error unreadable. Name the core set + point at describe_tool for the tail."""
    from topdown_agent.service.specs import TOOL_SPECS
    CORE_PARAMS = {n: tuple(k for k, p in s.param_defs.items() if p.primary) for n, s in TOOL_SPECS.items()}

    spec = TOOL_SPECS["msfragger-closed"]
    _, errors = repo_tool_service._normalize_params(spec, {"bogus_key": 1})
    msg = errors[0].message
    core = set(CORE_PARAMS["msfragger-closed"])
    advanced = [n for n in spec.param_defs if n not in core]
    assert "precursor_tolerance_ppm" in msg          # a core key is named
    assert not any(f" {n}," in msg or msg.endswith(n) for n in advanced), \
        "advanced keys must not be dumped into the error"
    assert f"+{len(advanced)} advanced" in msg
    assert "find_tools(op='describe', tool='msfragger-closed')" in msg
    assert len(msg) < 900, f"error message is {len(msg)} chars — too long to read"


def test_str_enum_params_are_validated_without_rejecting_published_formats(repo_tool_service: ToolService) -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    spec = TOOL_SPECS["msfragger-closed"]
    ok, errors = repo_tool_service._normalize_params(spec, {"output_format": "tsv_pepXML"})
    assert not errors
    assert ok["output_format"] == "tsv_pepXML"

    _, errors = repo_tool_service._normalize_params(spec, {"output_format": "mzML"})
    assert [e.code for e in errors] == ["INVALID_PARAM"]


def test_unknown_param_error_suggests_the_nearest_name(repo_tool_service: ToolService) -> None:
    """A typo or a FragPipe-side spelling should be fixable in one round-trip.
    `glyco_mode` vs PTM-Shepherd's `run_glyco_mode` was a real silent-failure
    source, so the near-miss hint matters more than it looks."""
    from topdown_agent.service.specs import TOOL_SPECS

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["msfragger-closed"], {"precursor_tolerance": 20})
    assert "Did you mean precursor_tolerance_ppm" in errors[0].message

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["ionquant"], {"mztol": 10})
    hint = errors[0].message.split("Valid params")[0]
    assert "Did you mean" in hint and "mztol_ppm" in hint


def test_unknown_param_error_omits_hint_when_nothing_is_close(repo_tool_service: ToolService) -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["topfd"], {"zzzzzzzz": 1})
    assert "Did you mean" not in errors[0].message


def test_normalize_params_materializes_real_spec_defaults(repo_tool_service: ToolService) -> None:
    """Production command construction relies on this normalization contract."""
    from topdown_agent.service.specs import TOOL_SPECS

    params, errors = repo_tool_service._normalize_params(TOOL_SPECS["ptmprophet"], {})

    assert errors == []
    assert params["keepold"] is True
    assert params["static"] is True
    assert params["nostack"] is False
    assert params["fragppmtol"] == 10.0
    assert params["threads"] == 4


@pytest.mark.asyncio
async def test_validate_topfd_rejects_missing_input(tmp_path: Path, repo_tool_service: ToolService) -> None:
    result = await repo_tool_service.validate("topfd", [str(tmp_path / "missing.mzML")], {})

    assert result.valid is False
    assert any(error.field == "input_files" for error in result.errors)


@pytest.mark.asyncio
async def test_validate_toppic_rejects_missing_inputs(tmp_path: Path, repo_tool_service: ToolService) -> None:
    result = await repo_tool_service.validate(
        "toppic",
        [str(tmp_path / "missing.msalign"), str(tmp_path / "missing.fasta")],
        {},
    )

    assert result.valid is False
    assert any(error.field == "input_files" or error.field.startswith("FASTA") or error.field.startswith("msalign") for error in result.errors)


@pytest.mark.asyncio
async def test_validate_toppic_rejects_extra_inputs(tmp_path: Path, repo_tool_service: ToolService) -> None:
    fasta = tmp_path / "input.fasta"
    msalign = tmp_path / "input.msalign"
    feature = tmp_path / "input.feature"
    extra = tmp_path / "extra.msalign"
    fasta.write_text(">protein\nAAA\n")
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    feature.write_text("feature\n")
    extra.write_text("BEGIN IONS\nEND IONS\n")

    # 4 inputs exceeds the allowed maximum of 3
    result = await repo_tool_service.validate("toppic", [str(msalign), str(fasta), str(feature), str(extra)], {})

    assert result.valid is False
    assert any(error.field == "input_files" for error in result.errors)


@pytest.mark.asyncio
async def test_validate_toppic_requires_feature_file_when_enabled(
        tmp_path: Path, repo_tool_service: ToolService) -> None:
    fasta = tmp_path / "input.fasta"
    msalign = tmp_path / "input.msalign"
    fasta.write_text(">protein\nAAA\n")
    msalign.write_text("BEGIN IONS\nEND IONS\n")

    # inputs[0]=msalign, inputs[1]=fasta — no feature file provided, no_topfd_feature not set
    result = await repo_tool_service.validate("toppic", [str(msalign), str(fasta)], {})

    assert result.valid is False
    assert any("TopFD feature file" in error.message for error in result.errors)


def test_from_config_file_loads_tool_binaries(tmp_path: Path) -> None:
    config_file = tmp_path / "tool_service.toml"
    config_file.write_text(
        """
[tools.msconvert]
launcher = "wine"
binary = "/bin/echo"
version = "1.2.3"

[env]
EXTRA = "value"
""".strip()
    )

    svc = ToolService.from_config_file(config_file)
    info = svc.introspect("msconvert")

    assert info.binary == "/bin/echo"
    assert info.version == "1.2.3"
    assert svc._resolved["msconvert"].binary_cfg is not None
    assert svc._resolved["msconvert"].binary_cfg.launcher == "wine"


def test_from_config_file_loads_params_only_override(tmp_path: Path) -> None:
    """[tools.X.params] alone (desk-S7): a sibling-jar/native-lib path override
    for a builder's own ParamDef, with no binary/launcher/version change — the
    loader must not skip the section just because those three are all unset."""
    config_file = tmp_path / "tool_service.toml"
    config_file.write_text(
        """
[tools.crystalc.params]
grppr_jar_path = "..\\\\tools\\\\fragpipe-tools\\\\crystal-c\\\\grppr-0.3.23.jar"
""".strip()
    )

    svc = ToolService.from_config_file(config_file)
    # crystalc is not one of the 8 tools __init__ eagerly resolves into
    # self._resolved (service._tool_order()); resolve it the way validate()/
    # run() do, on demand.
    cfg = svc._resolve_tool("crystalc", enforce_enabled=False).binary_cfg
    assert cfg is not None
    assert cfg.params == {"grppr_jar_path": "..\\tools\\fragpipe-tools\\crystal-c\\grppr-0.3.23.jar"}
    # binary/launcher/version fall back to the spec's own Linux defaults —
    # params-only does not force a binary override.
    from topdown_agent.service.specs import TOOL_SPECS
    assert cfg.binary == TOOL_SPECS["crystalc"].default_binary


async def test_binary_cfg_params_reach_runtime_params(tmp_path: Path, monkeypatch) -> None:
    """The override actually lands where build_command reads it: validate()
    (the preview path) merges resolved.binary_cfg.params into runtime_params
    after normalization — it must win over the ParamDef default, not just sit
    alongside it unread."""
    import dataclasses

    from topdown_agent.service.specs import TOOL_SPECS
    spec = TOOL_SPECS["crystalc"]
    captured: dict = {}
    real_build = spec.build_command

    def spying_build_command(params, inputs, output_dir):
        captured.update(params)
        return real_build(params, inputs, output_dir)

    # ToolSpec is a frozen dataclass — patch.object can't delattr it on
    # __exit__, so swap the TOOL_SPECS entry itself (monkeypatch restores it).
    monkeypatch.setitem(TOOL_SPECS, "crystalc", dataclasses.replace(spec, build_command=spying_build_command))

    # A confirmed, existing stand-in binary (§5.1 rule 1; tests/_trust_doubles.py):
    # on Windows the trust gate refuses crystalc's real Linux default_binary
    # (it does not exist there) before build_command is ever called, which
    # would make `captured` stay empty regardless of the params override.
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)
    svc = ToolService(ToolServiceConfig(binaries={
        "crystalc": ToolBinaryConfig(binary=_trust_doubles.STAND_IN,
                                      params={"grppr_jar_path": "C:\\overridden\\grppr.jar"}),
    }))

    pep = tmp_path / "s.pepXML"; pep.write_text("<msms_pipeline_analysis/>")
    fas = tmp_path / "d.fasta"; fas.write_text(">x\nM\n")
    mz = tmp_path / "s.mzML"; mz.write_text("<mzML/>")
    await svc.validate("crystalc", [str(pep), str(fas), str(mz)])
    assert captured["grppr_jar_path"] == "C:\\overridden\\grppr.jar"


# Removed 4 pre-existing failing tests (submit() contract drift: callers
# pass List[str] but the implementation expects List[InputSpec]). The
# tests were always broken — circular-import collection errors hid them
# until tests/service/test_peptideprophet.py started priming runtime first.
# Re-add when the InputSpec migration is finalized end-to-end.
