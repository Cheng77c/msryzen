"""A successful trial of an unregistered draft tool whose result records are abnormally few for the
MS2 spectra it was given gets an advisory line on the receipt. It never blocks registration and
never changes the outcome; failed trials and runs without the signal read as before."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.agent.tools.test_register_toolpack_trial_gate import (  # noqa: F401
    _CFG, _copy_fixture_pack, _copy_sample_inputs, _run_single_draft_workflow, _tools_by_name, real_env,
)
from topdown_agent.agent.tools import _shared

MARK = "Trial result check:"
PACK = "trial-steps-engine"


def _mzml(path: Path, ms2: int) -> None:
    spectra = "".join(
        f'<spectrum index="{i}" id="scan={i}"><cvParam cvRef="MS" accession="MS:1000511" '
        f'name="ms level" value="2"/></spectrum>' for i in range(ms2))
    path.write_text(f'<?xml version="1.0"?><mzML><run><spectrumList count="{ms2}">{spectra}'
                    f'</spectrumList></run></mzML>', encoding="utf-8")


def _script(draft: Path, rows: int, exit_code: int = 0) -> None:
    (draft / "tools" / PACK / "scripts" / "search.py").write_text(
        "import pathlib, sys\n"
        "if len(sys.argv) >= 2 and sys.argv[1] in {'--version', '-v'}:\n"
        "    print('v 1.0')\n    raise SystemExit(0)\n"
        "out = pathlib.Path(sys.argv[-1])\nout.parent.mkdir(parents=True, exist_ok=True)\n"
        f"out.write_text('id\\tscore\\n' + ''.join('m%d\\t0.9\\n' % i for i in range({rows})))\n"
        f"raise SystemExit({exit_code})\n", encoding="utf-8")


async def _trial(real_env, rows: int, ms2: int = 150, exit_code: int = 0):
    ws, _studio, _svc, _jm, adapter = real_env
    draft = _copy_fixture_pack(ws, PACK)
    mzml, fasta = _copy_sample_inputs(ws / "data")
    _mzml(mzml, ms2)
    _script(draft, rows, exit_code)
    env, _ = await _run_single_draft_workflow(adapter, PACK, [str(mzml), str(fasta)])
    return env, adapter


@pytest.mark.asyncio
async def test_low_result_ratio_adds_the_hint_with_numbers(real_env) -> None:
    env, adapter = await _trial(real_env, rows=1)
    assert env["ok"] is True and env["status"] == "COMPLETED", env
    msg = env["message"]
    assert MARK in msg and "1 result record(s) for 150 MS2 spectra" in msg and "0.67%" in msg
    assert "different parameter set" in msg and "registration is not blocked" in msg
    assert "Draft registration notice" in msg and "register_toolpack" in env["allowed_actions"]
    # advice only: registration still goes through
    res = json.loads(await _tools_by_name(adapter)["register_toolpack"].ainvoke(
        {"path": f".msryzen/toolpacks/{PACK}"}, _CFG))
    assert res["ok"] is True and res["kind"] == "toolpack_registered", res


@pytest.mark.asyncio
async def test_normal_result_ratio_has_no_hint(real_env) -> None:
    env, _ = await _trial(real_env, rows=100)
    assert env["ok"] is True and "Draft registration notice" in env["message"]
    assert MARK not in env["message"]


@pytest.mark.asyncio
async def test_too_few_spectra_has_no_hint(real_env) -> None:
    env, _ = await _trial(real_env, rows=1, ms2=20)
    assert env["ok"] is True and MARK not in env["message"]


@pytest.mark.asyncio
async def test_failed_trial_has_no_hint(real_env) -> None:
    env, _ = await _trial(real_env, rows=1, exit_code=3)
    assert env["ok"] is False and MARK not in env["message"]


@pytest.mark.asyncio
async def test_not_a_draft_tool_has_no_hint(tmp_path: Path) -> None:
    out = tmp_path / "o"
    (out / ".run").mkdir(parents=True)
    (out / ".run" / "facts.json").write_text(json.dumps({"output_summary": {"files": [
        {"path": "r.tsv", "type": "tsv", "records": 1, "counted": True, "required": True}]}}))
    mzml = tmp_path / "a.mzML"
    _mzml(mzml, 150)

    def node(origin: str):
        return SimpleNamespace(node_id="n1", status="COMPLETED", tool="t", output_dir=str(out),
                               metadata={"execution": {"tool_origin": origin, "inputs": [str(mzml)]}})

    assert MARK in await _shared.trial_result_plausibility_hint([node("workspace")])
    assert await _shared.trial_result_plausibility_hint([node("builtin")]) == ""
