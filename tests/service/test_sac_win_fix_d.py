"""WIN-FIX-D, second version (DEC-087): recognising Smart App Control blocks (G1X-WINPC samples)
and the record model that turns them into a tool's state. One test group per row of the table."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.service import registry, sac, tool_status, tool_supply

RT = r"C:\ProgramData\Topdown-e2e-22cf12e7\runtime-0.1.0-ci.525e18aa-316422513c52a9a1"
PERC = RT + r"\tools\percolator\percolator.exe"
PERC_SPAWN_ERROR = f"启动失败：start {PERC}: 应用程序控制策略已阻止此文件。"      # l2/raw/l2/hla.json
FLASH = RT + r"\tools\flashdeconv\FLASHDeconv.exe"
AWS = RT + r"\tools\flashdeconv\aws-cpp-sdk-core.dll"
DECOY = RT + r"\tools\flashdeconv\DecoyDatabase.exe"
TABLE = {r"\device\harddiskvolume3": ["c:"], r"\device\harddiskvolume4": ["d:"]}


@pytest.fixture(autouse=True)
def _mounts(monkeypatch):
    monkeypatch.setattr(sac, "_win_device_table", lambda: TABLE)


def _ev(process, file):
    return (f"<Event><EventData><Data Name='File Name'>{file}</Data>"
            f"<Data Name='Process Name'>{process}</Data></EventData></Event>")


def test_3_the_diagnosis_names_the_refused_file_by_full_path():
    k = r"\Device\HarddiskVolume3" + FLASH[2:]
    f = r"\Device\HarddiskVolume3" + AWS[2:]
    d = sac.diagnose(0xC0E90002, [], program=FLASH, started=0.0, is_enforced=lambda: True,
                     reader=lambda s: [_ev(k, f)], sleep=lambda s: None)
    assert d.blocked_files == ("aws-cpp-sdk-core.dll",) and d.blocked_paths == (AWS,)
    assert "被拦截的文件：aws-cpp-sdk-core.dll" in d.message


def test_3_without_file_names_the_started_program_is_recorded():
    d = sac.diagnose(0xC0E90002, [], program=DECOY, started=0.0, is_enforced=lambda: True,
                     reader=lambda s: [], sleep=lambda s: None)
    assert d is not None and d.blocked_paths == (DECOY,)


# DEC-087-6  the code in the tools row, the template note, the refusal, the agent's block -----------

def _broken_view(monkeypatch, n=1):
    exe = tool_supply.Supply("x", tool_supply.BROKEN, FLASH, None, "r", None, None, sac.ERROR_CODE)
    class Owner:
        def supply(self, spec):
            return tool_supply.Supply(
                spec.name, tool_supply.BROKEN, RT + f"\\tools\\{spec.name}\\{spec.name}.exe", None,
                sac.block_message(spec.name + ".exe", (f"{spec.name}.dll",)), None, None, sac.ERROR_CODE)

        def locate(self, spec):
            return self.supply(spec).binary, None
    owner = Owner()
    specs = {f"tool{i}": SimpleNamespace(name=f"tool{i}", label=f"tool{i}", param_defs={}) for i in range(n)}
    monkeypatch.setattr(tool_status, "cached_status",
                        lambda s, svc: tool_status.from_availability(s, registry.availability(s, owner.locate)))
    return owner, specs, exe


def test_6_the_code_reaches_status_issue_and_refusal_text(monkeypatch):
    owner, specs, _ = _broken_view(monkeypatch)
    st = tool_status.from_availability(specs["tool0"], registry.availability(specs["tool0"], owner.locate))
    assert st.reason_code == sac.ERROR_CODE
    assert tool_status.unavailable_among(["tool0"], {"tool0": st})[0]["reason_code"] == sac.ERROR_CODE
    assert st.reason_with_code().endswith(f"（原因码：{sac.ERROR_CODE}）")
    plain = tool_status.ToolStatus("t", "missing", False, True, "找不到程序", "missing")
    assert plain.reason_with_code() == "找不到程序" and "reason_code" not in plain.as_issue()


def test_6_the_agents_block_names_the_code_and_keeps_the_advice_whole(monkeypatch):
    _owner, specs, _ = _broken_view(monkeypatch, n=18)
    view = SimpleNamespace(disabled={}, tools=specs)
    block = tool_status.build_unavailable_block(view, _owner)
    assert f"tool0（broken，{sac.ERROR_CODE}）：Windows 的「智能应用控制」拦截了 tool0.exe" in block
    assert sac.HANDLING in block                       # ①②③ complete, not cut to a line width
    assert block.count(sac.HANDLING) == 1              # said once, not 18 times


# DEC-087-7  a refused creation is decided by error 4551, not by the language of the message -------

def test_7_error_4551_decides_whatever_the_language():
    for kw in ({"detail": {"error_code": 4551}}, {"detail": {"error_code": "4551"}}):
        out = proc.Outcome(reason="spawn_failed", exit_code=None, wall_seconds=0.0,
                           error="cannot start: Die Anwendung wurde blockiert.", **kw)
        d = sac.diagnose_spawn(proc.SpawnFailed(out), program=PERC, is_enforced=lambda: True)
        assert d is not None and d.blocked_paths == (PERC,)
    e = OSError(4551, "x")
    e.winerror = 4551
    assert sac.diagnose_spawn(e, program=PERC, is_enforced=lambda: True) is not None


def test_7_the_sentence_only_supplements_and_other_failures_are_not_blocks():
    assert sac.diagnose_spawn(PERC_SPAWN_ERROR, program=PERC, is_enforced=lambda: True) is not None
    out = proc.Outcome(reason="spawn_failed", exit_code=None, wall_seconds=0.0, error="cannot start",
                       detail={"error_code": 5})
    assert sac.diagnose_spawn(proc.SpawnFailed(out), program=PERC, is_enforced=lambda: True) is None
    assert sac.diagnose_spawn("程序缺失：x", program=PERC, is_enforced=lambda: True) is None
    assert sac.diagnose_spawn(PERC_SPAWN_ERROR, program=PERC, is_enforced=lambda: False) is None


def test_7_exit_c0e90002_and_the_off_switches(monkeypatch):
    def diag(code, on=True):
        return sac.diagnose(code, ["Process exited"], program=DECOY, started=0.0,
                            is_enforced=lambda: on, reader=lambda s: [], sleep=lambda s: None)
    assert diag(0xC0E90002) is not None and diag(0xC0E90002 - (1 << 32)) is not None
    assert diag(0xC0E90002, on=False) is None
    monkeypatch.setattr(sac, "on_windows", lambda: False)
    assert sac.diagnose(0xC0E90002, [], program=DECOY, started=0.0) is None
    assert sac.diagnose_spawn(PERC_SPAWN_ERROR, program=PERC) is None


def _vol_diag(events, program=FLASH, code=1, mounts=TABLE):
    saved = sac._win_device_table
    sac._win_device_table = lambda: mounts
    try:
        return sac.diagnose(code, ["boom"], program=program, started=0.0, is_enforced=lambda: True,
                            reader=lambda s: list(events), sleep=lambda s: None)
    finally:
        sac._win_device_table = saved


def test_r3_only_the_program_or_a_file_in_its_directory_on_its_volume_counts():
    v3 = r"\Device\HarddiskVolume3"
    v4 = r"\Device\HarddiskVolume4"
    ok = _vol_diag([_ev(v3 + FLASH[2:], v3 + AWS[2:])])
    assert ok is not None and ok.blocked_paths == (AWS,)
    assert _vol_diag([_ev(v3 + FLASH[2:], v3 + FLASH[2:])]).blocked_paths == (FLASH,)    # the program itself
    # an ordinary exit code with events that are not this program's: no verdict, no invented file
    assert _vol_diag([_ev(v4 + FLASH[2:], v4 + AWS[2:])]) is None                         # another volume (D:)
    assert _vol_diag([_ev(v3 + FLASH[2:], v3 + r"\tools\elsewhere\bad.dll")]) is None  # right proc, other dir
    assert _vol_diag([_ev(v3 + FLASH[2:], r"\Device\HarddiskVolume9" + AWS[2:])]) is None  # unmapped volume
    assert _vol_diag([_ev(v3 + FLASH[2:], v3 + AWS[2:])], mounts={}) is None       # no mapping at all
    assert _vol_diag([_ev(v3 + FLASH[2:], v3 + AWS[2:])], code=0xC0E90002, mounts={}) is not None
