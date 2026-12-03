"""Previously accepted libraries remain eligible at every submission boundary."""
import csv
from pathlib import Path

import pytest

from tests import _trust_doubles
from topdown_agent.service import checks
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.mark.parametrize("kind", ["native", "long_tsv", "long_csv", "arbitrary", "no_suffix", "both_markers"])
@pytest.mark.parametrize("extra", [False, True])
async def test_baseline_libraries_remain_accepted(tmp_path, monkeypatch, kind, extra):
    # Native fixture: one neutral precursor, generated and read back by DIA-NN
    # 1.8.2 beta 8 in rvB4; not a hand-assembled approximation of that format.
    library = tmp_path / ("transitions" + {"native": ".speclib", "long_tsv": ".tsv",
        "long_csv": ".csv", "arbitrary": ".anything", "no_suffix": "", "both_markers": ".library"}[kind])
    if kind == "native":
        library.write_bytes((Path(__file__).parent / "fixtures/neutral-diann-1.8.2.speclib").read_bytes())
    else:
        header, row = ["ModifiedPeptide", "ProductMz"], ["PEPTIDEK", "391.1823"]
        if kind == "long_tsv":
            header.insert(0, "Annotation"); row.insert(0, "A" * 10000)
        elif kind == "long_csv":
            header.append("Annotation"); row.append("A," * 5000)
        elif kind == "both_markers":
            header.insert(0, "PAR1_annotation"); row.insert(0, "sample")
            header.append("Note"); row.append("PAR1")
        with library.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="," if kind == "long_csv" else "\t", lineterminator="\n")
            writer.writerows([header, row])
        if kind == "both_markers":
            library.write_bytes(library.read_bytes().rstrip(b"\n"))
    raw = tmp_path / "input.mzML"; raw.write_text("<mzML/>")
    good = tmp_path / "known.tsv"; good.write_text("ModifiedPeptide\tProductMz\nPEPTIDEK\t391.1823\n")
    params = {"library_path": str(good), "extra_cmdline": f'--lib "{library}"'} if extra else {"library_path": str(library)}
    checks.validate_inputs(TOOL_SPECS["diann"], (raw,), params)
    template = validate({"id": "neutral-library", "label": "neutral-library", "description": "Transition input",
        "steps": [{"step_id": "search", "tool": "diann", "params": params}], "edges": []}, origin="user")
    report = preflight_template(template)
    assert not [error for error in report.errors if error.code == "UNSUPPORTED_INPUT_FORMAT"]
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}), verify_binaries=False)
    result = await service.validate("diann", [str(raw)], params)
    assert result.valid, result.errors
    assert result.command_preview, "Accepted inputs must still build a command"
