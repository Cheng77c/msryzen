"""A tool Windows Smart App Control blocked is reported as such (service/sac.py).

winpc (SAC on, desk-S3): the user's MaxQuantCmd.exe died with 0xE0434352 and the
node said "maxquant failed with exit code 3762504530". The CodeIntegrity log had
the answer (3077: MaxQuantCmd.exe attempted to load MaxQuantCmd.dll ...).
Windows is simulated here by patching; winpc runs the real thing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from topdown_agent.service import sac
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

MQ = r"C:\Users\u\topdown-s3\UserApps\MaxQuant_v2.8.1.0\bin\MaxQuantCmd.exe"
CLR = 0xE0434352
DOTNET_OUT = [
    "Unhandled exception. System.IO.FileLoadException: Could not load file or assembly "
    r"'C:\Users\u\topdown-s3\UserApps\MaxQuant_v2.8.1.0\bin\MaxQuantCmd.dll'. "
    "应用程序控制策略已阻止此文件。 (0x800711C7)",
]


def _event(process: str, file: str, eid: int = 3077) -> str:
    return (f"<Event><System><EventID>{eid}</EventID></System><EventData>"
            f"<Data Name='File NameLength'>93</Data><Data Name='File Name'>{file}</Data>"
            f"<Data Name='Process NameLength'>90</Data><Data Name='Process Name'>{process}</Data>"
            "</EventData></Event>")


MQ_EVENT = _event(r"\Device\HarddiskVolume3\Users\u\topdown-s3\UserApps\MaxQuant_v2.8.1.0\bin\MaxQuantCmd.exe",
                  r"\Device\HarddiskVolume3\Users\u\topdown-s3\UserApps\MaxQuant_v2.8.1.0\bin\MaxQuantCmd.dll")
OTHER_EVENT = _event(r"\Device\HarddiskVolume3\Tools\other\other.exe", r"\Device\HarddiskVolume3\Tools\other\x.dll")



@pytest.fixture(autouse=True)
def _mounts(monkeypatch):
    """What QueryDosDeviceW said when the detection built the table: C: is HarddiskVolume3."""
    monkeypatch.setattr(sac, "_win_device_table", lambda: {r"\device\harddiskvolume3": ["c:"]})


def _diag(exit_code, lines, *, on=True, events=(), program=MQ):
    return sac.diagnose(exit_code, lines, program=program, started=0.0,
                        is_enforced=lambda: on, reader=lambda s: list(events), sleep=lambda s: None)


def test_the_winpc_maxquant_failure_is_a_block_with_the_file_named():
    d = _diag(CLR, DOTNET_OUT, events=[MQ_EVENT])
    assert d is not None and d.blocked_files == ("MaxQuantCmd.dll",)
    assert "智能应用控制" in d.message and "MaxQuantCmd.exe" in d.message and "MaxQuantCmd.dll" in d.message
    assert "与本软件及数据本身无关" in d.message
    assert "稍后重新运行" in d.message
    assert d.as_metadata()["smart_app_control"]["exit_code"] == CLR


def test_the_output_alone_is_enough_and_an_unreadable_log_is_no_error():
    calls = []

    def broken(_s):
        calls.append(_s)
        raise PermissionError(13, "access denied")      # a normal user's token (winpc)
    d = sac.diagnose(CLR, DOTNET_OUT, program=MQ, started=0.0, is_enforced=lambda: True, reader=broken,
                     sleep=lambda s: None)
    assert d is not None and d.blocked_files == ()
    assert len(calls) == 1                              # unreadable: not asked again


def test_a_native_invalid_image_hash_is_a_block():
    assert _diag(0xC0000428, []) is not None
    assert _diag(-1073740760, []) is not None          # the same status, signed


def test_an_event_that_reaches_the_log_late_is_still_found():
    """winpc: the event was written the same second the tool exited, after the first look."""
    calls = []

    def late(seconds):
        calls.append(seconds)
        return [MQ_EVENT] if len(calls) >= 3 else []
    d = sac.diagnose(CLR, DOTNET_OUT, program=MQ, started=0.0, is_enforced=lambda: True,
                     reader=late, sleep=lambda s: None)
    assert d is not None and d.blocked_files == ("MaxQuantCmd.dll",) and len(calls) == 3


def test_events_for_the_program_alone_are_enough():
    assert _diag(CLR, ["boom"], events=[MQ_EVENT]) is not None


def test_sac_off_is_never_a_block():
    assert _diag(CLR, DOTNET_OUT, on=False, events=[MQ_EVENT]) is None
    assert _diag(0xC0000428, [], on=False) is None


def test_an_ordinary_dotnet_crash_with_sac_on_is_not_a_block():
    crash = ["Unhandled exception. System.IO.FileNotFoundException: Could not find file 'x.raw'."]
    assert _diag(CLR, crash) is None
    assert _diag(CLR, crash, events=[OTHER_EVENT]) is None      # another program's block
    assert _diag(0, DOTNET_OUT) is None and _diag(None, DOTNET_OUT) is None


def test_off_windows_it_says_nothing(monkeypatch):
    monkeypatch.setattr(sac, "on_windows", lambda: False)
    assert sac.diagnose(CLR, DOTNET_OUT, program=MQ, started=0.0) is None


def test_the_policy_value_is_read_from_the_registry():
    class Reg:
        HKEY_LOCAL_MACHINE, KEY_READ = "HKLM", 1

        def __init__(self, value):
            self.value = value

        def OpenKey(self, *a):
            import contextlib
            return contextlib.nullcontext(self)

        def QueryValueEx(self, key, name):
            assert name == sac.POLICY_VALUE
            if self.value is None:
                raise FileNotFoundError(name)
            return self.value, 4
    assert sac.enforced(Reg(1)) is True
    assert sac.enforced(Reg(0)) is False and sac.enforced(Reg(2)) is False
    assert sac.enforced(Reg(None)) is False


def _spec(script: str) -> ToolSpec:
    return ToolSpec(
        name="sactest", default_binary=sys.executable, version="0",
        supported_input_extensions=(), param_defs={}, expected_output_patterns=("out.txt",),
        build_command=lambda params, inputs, out: [sys.executable, "-c", script],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None})


@pytest.mark.asyncio
async def test_the_runner_reports_the_block_as_its_own_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sac, "on_windows", lambda: True)
    monkeypatch.setattr(sac, "enforced", lambda: True)
    monkeypatch.setattr(sac, "_event_xml", lambda seconds: [])
    monkeypatch.setattr(sac, "EVENT_RETRIES", 0)
    blocked = f"print({DOTNET_OUT[0]!r}); raise SystemExit(3)"
    res = await run_tool_process(_spec(blocked), (), tmp_path / "a",
                                 {"binary_path": sys.executable}, ToolServiceConfig())
    assert (res.status, res.error_code) == ("failed", sac.ERROR_CODE)
    assert "智能应用控制" in res.error_message
    assert res.metadata["smart_app_control"]["program"] == sys.executable
    crashed = "print('Unhandled exception. System.NullReferenceException'); raise SystemExit(3)"
    res = await run_tool_process(_spec(crashed), (), tmp_path / "b",
                                 {"binary_path": sys.executable}, ToolServiceConfig())
    assert res.error_code == "NON_ZERO_EXIT"
