"""SAC kernel paths are mapped via the device-to-drive-letter table
through every comparison in service/sac.py."""
from __future__ import annotations

import ntpath
from types import SimpleNamespace

import pytest

from topdown_agent.service import sac, tool_status

V3, V4, V5, V99, MUP = (r"\Device\HarddiskVolume3", r"\Device\HarddiskVolume4", r"\Device\HarddiskVolume5",
                       r"\Device\HarddiskVolume99", r"\Device\Mup")
TABLE = {V3.lower(): ["c:", "e:"], V4.lower(): ["d:"]}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(sac, "_devices", TABLE, raising=False)
    monkeypatch.setattr(sac, "_win_device_table", lambda: dict(TABLE), raising=False)


def _ev(file, process="x"):
    return (f"<Event><EventData><Data Name='File Name'>{file}</Data>"
            f"<Data Name='Process Name'>{process}</Data></EventData></Event>")


CASES = [
    ("drive", r"C:\t\a.exe", "c:/T/A.EXE", V3 + r"\t\x.dll", True),
    ("extended-prefix", r"\\?\C:\t\a.exe", r"C:\t\a.exe", V3 + r"\t\x.dll", True),
    ("extended-unc", r"\\?\UNC\srv\share\t\a.exe", r"\\SRV\Share\t\a.exe", MUP + r"\srv\share\t\x.dll", False),
    ("one-volume-two-letters", r"E:\t\a.exe", r"e:/t/a.exe", V3 + r"\t\x.dll", True),
    ("one-volume-first-letter", r"C:\t\a.exe", r"\\?\c:\t\a.exe", V3 + r"\t\x.dll", True),
    ("event-already-in-drive-form", r"C:\t\a.exe", r"c:\t\a.exe", r"e:\t\x.dll", False),
    ("device-not-in-table", r"Z:\t\a.exe", r"z:/t/a.exe", V99 + r"\t\x.dll", False),
    ("directory-mount", r"D:\mnt\vol\t\a.exe", r"\\?\d:\MNT\vol\t\a.exe", V5 + r"\t\x.dll", False),
    ("other-volume", r"D:\t\a.exe", r"d:\t\a.exe", V3 + r"\t\x.dll", False),
]
IDS = [c[0] for c in CASES]
CODE = 0xC0E90002


def _diag(program, event_file):
    return sac.diagnose(CODE, [], program=program, started=0.0, is_enforced=lambda: True,
                        reader=lambda s: [_ev(event_file)], sleep=lambda s: None)


def _dll_beside(program):
    return ntpath.join(ntpath.dirname(program.replace("/", "\\")), "x.dll")


@pytest.mark.parametrize("name,program,alias,event,recognised", CASES, ids=IDS)
def test_1_recognise(name, program, alias, event, recognised):
    d = _diag(program, event)
    assert d is not None
    if recognised:
        assert d.blocked_files == ("x.dll",) and d.blocked_paths == (_dll_beside(program),) and d.file_known
        assert "未能确定被拦截的文件" not in d.message
    else:
        assert d.blocked_files == () and d.blocked_paths == (program,)
        assert "未能确定被拦截的文件" in d.message and not d.file_known


def test_8_a_table_that_could_not_be_read_recognises_nothing(monkeypatch):
    monkeypatch.setattr(sac, "_win_device_table", lambda: {})
    d = _diag(r"C:\t\a.exe", V3 + r"\t\x.dll")
    assert d is not None and d.blocked_files == () and not d.file_known


def test_9_the_table_is_rebuilt_at_every_diagnosis_a_letter_that_changed_volume_is_not_remembered(monkeypatch):
    monkeypatch.setattr(sac, "_devices", {V3.lower(): ["c:"]})
    monkeypatch.setattr(sac, "_win_device_table", lambda: {V3.lower(): ["d:"], V4.lower(): ["c:"]})
    ev = _ev(V3 + r"\t\x.dll", V3 + r"\t\a.exe")
    assert sac.diagnose(1, ["boom"], program=r"C:\t\a.exe", started=0.0, is_enforced=lambda: True,
                        reader=lambda s: [ev], sleep=lambda s: None) is None
    d = sac.diagnose(1, ["boom"], program=r"D:\t\a.exe", started=0.0, is_enforced=lambda: True,
                     reader=lambda s: [ev], sleep=lambda s: None)
    assert d is not None and d.blocked_files == ("x.dll",)


def test_10_a_table_never_built_is_built_on_the_spot_by_the_diagnosis(monkeypatch):
    monkeypatch.setattr(sac, "_devices", None)
    d = _diag(r"C:\t\a.exe", V3 + r"\t\x.dll")
    assert d is not None and d.blocked_files == ("x.dll",) and d.file_known


def _block(monkeypatch, *, hints, broken, warning=400):
    specs = {f"tool{i:02d}": SimpleNamespace(name=f"tool{i:02d}") for i in range(hints + broken)}
    sts = {}
    for i, n in enumerate(specs):
        if i < hints:
            sts[n] = SimpleNamespace(note="提示" * 100, blocks_run=False, blocks_submit=False, state="bundled", reason=None, reason_code=None)
        else:
            reason = sac.block_message(rf"C:\x\{n}.exe", (f"{n}.dll",)) if i % 2 else "缺少依赖 " * 30
            sts[n] = SimpleNamespace(note=None, blocks_run=True, blocks_submit=True, state="broken", reason=reason,
                                     reason_code=sac.ERROR_CODE if i % 2 else None)
    monkeypatch.setattr(tool_status, "cached_status", lambda spec, svc: sts[spec.name])
    monkeypatch.setattr(tool_status, "_settings_warning", lambda: "\n## 工具设置异常\n" + "警" * warning)
    return tool_status.build_unavailable_block(SimpleNamespace(disabled={}, tools=specs), None), sts


SHRINKS = {(8, 3), (30, 5), (12, 25)}


@pytest.mark.parametrize("hints,broken", [(8, 0), (30, 0), (8, 1), (8, 3), (30, 5), (0, 25), (12, 25)])
def test_5_block_within_2400_every_branch(monkeypatch, hints, broken):
    block, _ = _block(monkeypatch, hints=hints, broken=broken)
    assert len(block) <= tool_status.UNAVAILABLE_BLOCK_CHARS, len(block)
    shrank = "可能受影响的工具\n另有" in block
    if hints:
        assert shrank == ((hints, broken) in SHRINKS)
    if shrank:
        assert f"另有 {hints} 个工具可能受影响" in block
    if broken:
        assert "tool%02d" % hints in block
        if any(i % 2 for i in range(hints, hints + broken)):
            assert sac.HANDLING in block
