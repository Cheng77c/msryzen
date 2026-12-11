"""R1-PROD PD-4: IonQuant's annotation file is checked before the run, and the Bruker
start-up noise is not quoted as the reason a run failed."""
from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from topdown_agent.service import checks, failure_words
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import layout


def _dry_chain(params: dict, inputs: tuple[Path, ...], out: Path) -> str:
    res = wrapper_exec.dry_run(TOOL_SPECS["ionquant"], params, inputs, out)
    return " && ".join(shlex.join(step["run"]) for step in res.steps)


def _params(**over) -> dict:
    base = {n: pd.default for n, pd in TOOL_SPECS["ionquant"].param_defs.items() if pd.default is not None}
    base.update({"perform_isoquant": True, "isotype": "TMT-16"}, **over)
    return base


def _workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws = tmp_path / "ws"
    step = ws / layout.PRODUCT_RUNS_DIR / "g" / "report"
    step.mkdir(parents=True)
    psm = step / "psm.tsv"
    psm.write_text("Peptide\tScore\n")
    mz = ws / "data.mzML"
    mz.write_text("<mzML/>")
    return ws, mz, psm


def test_a_missing_annotation_file_is_refused_with_its_path(tmp_path: Path) -> None:
    _ws, mz, psm = _workspace(tmp_path)
    missing = str(tmp_path / "nowhere" / "annotation.txt")
    with pytest.raises(InputError) as e:
        checks.validate_inputs(
            TOOL_SPECS["ionquant"], (mz, psm),
            _params(annotation_file=missing, _workspace_root=str(tmp_path)),
        )
    assert missing in str(e.value) and "annotation_file" in str(e.value)


def test_a_relative_annotation_file_is_resolved_against_the_workspace(tmp_path: Path) -> None:
    ws, mz, psm = _workspace(tmp_path)
    (ws / "数据").mkdir()
    (ws / "数据" / "annotation.txt").write_text("126\ts1\n")
    params = _params(annotation_file="数据/annotation.txt", _workspace_root=str(ws))
    checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm), params)           # found in the workspace
    cmd = _dry_chain(params, (mz, psm), psm.parent)
    # ... and the tool is handed the same absolute path, not the relative one
    assert f"{psm}={ws / '数据' / 'annotation.txt'}" in cmd


def test_a_relative_annotation_file_missing_in_the_workspace_is_refused(tmp_path: Path) -> None:
    ws, mz, psm = _workspace(tmp_path)
    with pytest.raises(InputError) as e:
        checks.validate_inputs(
            TOOL_SPECS["ionquant"], (mz, psm),
            _params(annotation_file="数据/annotation.txt", _workspace_root=str(ws)),
        )
    assert str(ws / "数据" / "annotation.txt") in str(e.value)


def test_an_existing_absolute_annotation_file_passes(tmp_path: Path) -> None:
    _ws, mz, psm = _workspace(tmp_path)
    annot = tmp_path / "annotation.txt"
    annot.write_text("126\ts1\n")
    checks.validate_inputs(
        TOOL_SPECS["ionquant"], (mz, psm),
        _params(annotation_file=str(annot), _workspace_root=str(tmp_path)),
    )


def test_no_annotation_or_no_isobaric_quant_is_not_checked(tmp_path: Path) -> None:
    _ws, mz, psm = _workspace(tmp_path)
    checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm), _params(annotation_file=""))
    checks.validate_inputs(TOOL_SPECS["ionquant"], 
        (mz, psm), _params(perform_isoquant=False, annotation_file="not/there.txt"))


_NOISE = ("2026-10-02 18:55:20 ERROR - JNA could not load native Bruker library \n"
          "2026-10-02 18:55:20 ERROR - The ext folder with timsdata-2-21-0-4.dll (Win) or "
          "libtimsdata-2-21-0-4.so (Linux) is needed. If you are using an old ext folder, "
          "please upgrade. \n"
          "IonQuant version IonQuant-1.11.20\n")
_REAL = "2026-10-02 18:55:20 [ERROR] - Cannot read file 数据/annotation.txt.\n"


def _words(spec_name: str, log: str, tmp_path: Path) -> str:
    class S:
        name = spec_name
        failure_sources = ()
        log_noise = getattr(TOOL_SPECS.get(spec_name), "log_noise", ())
    return failure_words.tool_words(S, tmp_path, log.splitlines())


def test_the_bruker_noise_is_not_in_the_ionquant_summary(tmp_path: Path) -> None:
    said = _words("ionquant", _NOISE + _REAL, tmp_path)
    assert "Cannot read file 数据/annotation.txt" in said
    assert "Bruker" not in said and "timsdata" not in said


def test_the_bruker_noise_alone_leaves_no_quote(tmp_path: Path) -> None:
    assert _words("ionquant", _NOISE, tmp_path) == ""


def test_the_same_line_from_another_tool_is_still_quoted(tmp_path: Path) -> None:
    """⑰ the filter is scoped: only IonQuant's known-harmless line."""
    assert "Bruker" in _words("diatracer", _NOISE + _REAL, tmp_path)


def test_other_ionquant_errors_next_to_noise_survive(tmp_path: Path) -> None:
    said = _words("ionquant", _NOISE + "java.lang.OutOfMemoryError: Java heap space\n", tmp_path)
    assert "OutOfMemoryError" in said


def test_validation_and_command_resolve_the_annotation_to_the_same_file(tmp_path: Path) -> None:
    """Validation sees the PSM where it came from (another workspace, an outside
    directory), the command sees it staged under this run's `.msryzen/runs`. Both are told the
    run's workspace, so a relative annotation is one file."""
    ws = tmp_path / "ws"
    staged = ws / layout.PRODUCT_RUNS_DIR / "g" / "quant" / "psm.tsv"
    staged.parent.mkdir(parents=True)
    staged.write_text("Peptide\n")
    outside = tmp_path / "elsewhere" / "report" / "psm.tsv"
    outside.parent.mkdir(parents=True)
    outside.write_text("Peptide\n")
    other_ws = tmp_path / "old" / layout.PRODUCT_RUNS_DIR / "g" / "report" / "psm.tsv"
    other_ws.parent.mkdir(parents=True)
    other_ws.write_text("Peptide\n")
    mz = ws / "data.mzML"
    mz.write_text("<mzML/>")
    (ws / "数据").mkdir()
    (ws / "数据" / "annotation.txt").write_text("126\ts1\n")
    params = _params(annotation_file="数据/annotation.txt", _workspace_root=str(ws))
    for source in (outside, other_ws):
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, source), params)      # found in THIS workspace
    cmd = _dry_chain(params, (mz, staged), staged.parent)
    assert f"{staged}={ws / '数据' / 'annotation.txt'}" in cmd


def test_a_workspace_that_lacks_the_file_refuses_even_if_the_psm_workspace_has_it(
        tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    old = tmp_path / "old"
    psm = old / layout.PRODUCT_RUNS_DIR / "g" / "report" / "psm.tsv"
    psm.parent.mkdir(parents=True)
    psm.write_text("Peptide\n")
    (old / "数据").mkdir()
    (old / "数据" / "annotation.txt").write_text("126\ts1\n")
    mz = ws / "data.mzML"
    mz.write_text("<mzML/>")
    with pytest.raises(InputError) as e:
        checks.validate_inputs(TOOL_SPECS["ionquant"], 
            (mz, psm), _params(annotation_file="数据/annotation.txt", _workspace_root=str(ws)))
    assert str(ws / "数据" / "annotation.txt") in str(e.value)


def test_a_noise_phrase_inside_a_real_error_line_does_not_hide_it(tmp_path: Path) -> None:
    line = ("2026-10-02 18:55:20 ERROR - JNA could not load native Bruker library; "
            "Cannot read file 数据/annotation.txt; aborting")
    assert "Cannot read file" in _words("ionquant", line + "\n", tmp_path)
    line = "2026-10-02 18:55:20 ERROR - The ext folder with timsdata-2-21-0-4.dll is missing, run stopped"
    assert "run stopped" in _words("ionquant", line + "\n", tmp_path)


def test_the_service_tells_validation_the_workspace(tmp_path: Path, repo_tool_service) -> None:
    """Through ToolService.validate: a PSM from outside the workspace, an annotation file
    that exists only under the workspace."""
    import asyncio

    ws = tmp_path / "ws"
    (ws / "数据").mkdir(parents=True)
    (ws / "数据" / "annotation.txt").write_text("126\ts1\n")
    mz = ws / "data.mzML"
    mz.write_text("<mzML/>")
    psm = tmp_path / "outside" / "psm.tsv"
    psm.parent.mkdir()
    psm.write_text("Peptide\n")

    def run(params):
        return asyncio.run(repo_tool_service.validate(
            "ionquant", [str(mz), str(psm)], params, workspace=str(ws)))

    ok = run({"perform_isoquant": True, "isotype": "TMT-16", "annotation_file": "数据/annotation.txt"})
    assert not [e for e in ok.errors if "annotation_file" in e.message], ok.errors
    bad = run({"perform_isoquant": True, "isotype": "TMT-16", "annotation_file": "数据/nope.txt"})
    assert any("annotation_file does not exist" in e.message for e in bad.errors), bad.errors
