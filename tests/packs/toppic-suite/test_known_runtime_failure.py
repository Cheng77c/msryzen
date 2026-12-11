"""Per-suite tests split from tests/service/test_known_runtime_failure.py."""
from __future__ import annotations

import pytest

from tests.service.test_known_runtime_failure import TOPPIC_LOG
from topdown_agent.service.claiming import known_runtime_failure
from topdown_agent.service.specs import TOOL_SPECS


def test_a_refused_rename_is_named_as_a_temporary_file_hold() -> None:
    note = known_runtime_failure(TOOL_SPECS["toppic"], TOPPIC_LOG)
    assert note and "临时占用" in note and "杀毒软件" in note and "重新运行" in note and "排除项" in note

@pytest.mark.parametrize("line", [
    "what(): filesystem error: CANNOT RENAME: PERMISSION DENIED [a_tmp] [a]",
    "filesystem error: cannot rename: permission denied",
    "Error renaming file a_tmp to a: Permission denied",
    "Failed to move a_tmp -> a: Access is denied.",
    "无法重命名文件 a_tmp：拒绝访问。",
    "重命名 a_tmp 时出错: 访问被拒绝",
    "移动文件失败：拒绝访问",
    "Access is denied. (while renaming a_tmp)",
    "PermissionError: [WinError 5] 拒绝访问。: 'a_tmp' -> 'a'",
    "PermissionError: [WinError 32] The process cannot access the file because it is "
    "being used by another process: 'a_tmp' -> 'a'",
])
def test_other_spellings_of_the_same_refusal_are_named_too(line: str) -> None:
    assert known_runtime_failure(TOOL_SPECS["toppic"], "starting\n" + line + "\n") is not None

@pytest.mark.parametrize("line", [
    "Error: cannot open input file: Permission denied [sample.mzML]",
    "无法读取输入文件：拒绝访问",
    "open(/data/x.fasta): Permission denied",
    "Access is denied.",
    "PermissionError: [Errno 13] Permission denied: 'x.mzML'",
    "cannot rename: file exists",
    "Warning: moved 3 files; connection denied by proxy",
])
def test_an_unrelated_denial_is_not_taken_for_a_file_hold(line: str) -> None:
    assert known_runtime_failure(TOOL_SPECS["toppic"], line) is None
