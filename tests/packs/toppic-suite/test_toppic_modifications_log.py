"""Declarative L4 modifications_log check tests for toppic."""
from __future__ import annotations

import textwrap
from pathlib import Path

from topdown_agent.service.modification_contract import modification_configuration, observe_modifications
from topdown_agent.service.specs import TOOL_SPECS


def test_toppic_observes_modifications_via_declarative_l4_check(tmp_path: Path) -> None:
    spec = TOOL_SPECS["toppic"]
    assert not hasattr(spec, "observe_modifications")
    assert spec.pack is not None
    assert spec.pack.meta["modifications"]["evidence"] == "checks/mods_loaded.yml"

    var_table = tmp_path / "var.txt"
    var_table.write_text("Oxidation,15.994915,M,any,35\n", encoding="utf-8")
    loc_table = tmp_path / "loc.txt"
    loc_table.write_text("Acetyl,42.010565,K,N-term,1\n", encoding="utf-8")
    log_file = tmp_path / "toppic.log"
    log_file.write_text(
        textwrap.dedent(
            """\
            Fixed modifications BEGIN
            Carbamidomethylation 57.0215 C
            Fixed modifications END
            Variable modifications BEGIN
            Oxidation 15.994915 M
            Variable modifications END
            Localization modifications BEGIN
            Acetyl 42.010565 K
            Localization modifications END
            Zero unexpected shift search - started.
            Variable PTM search - finished.
            One unexpected shift search - started.
            Multiple unexpected shifts search - finished.
            PTM characterization - started.
            """
        ),
        encoding="utf-8",
    )
    record = modification_configuration(
        spec,
        {
            "fixed_mod": "C57",
            "variable_ptm_file_name": str(var_table),
            "mod_file_name": str(loc_table),
        },
        workspace=tmp_path,
    )
    assert record is not None
    observed = observe_modifications(record, log_file, spec=spec)
    assert observed is not None
    assert observed["load_verification"] == "engine_parameter_log"
    assert observed["variable_search_executed"] is True
    assert observed["observed_search_stages"] == [
        "zero_shift",
        "variable_ptm",
        "one_shift",
        "multiple_shifts",
        "local_ptm_characterization",
    ]
    assert [m["name"] for m in observed["loaded_fixed_modifications"]] == ["Carbamidomethylation"]
    assert [m["name"] for m in observed["loaded_variable_modifications"]] == ["Oxidation"]
    assert [m["name"] for m in observed["loaded_local_modifications"]] == ["Acetyl"]
