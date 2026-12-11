"""Per-suite tests split from tests/service/test_service.py."""
from __future__ import annotations

import os
from pathlib import Path

from tests import _trust_doubles
from topdown_agent.service import service as service_mod
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService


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
    app = Path(service_mod.__file__).resolve().parents[2]
    expected = os.path.normpath(
        os.path.join(str(app), "..", "tools", "fragpipe-tools", "crystal-c", "grppr-0.3.23.jar"),
    )
    assert cfg.params == {"grppr_jar_path": expected}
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
