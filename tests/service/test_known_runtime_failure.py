"""A failure that comes from the tool's runtime is named as such."""
from __future__ import annotations

from topdown_agent.service.claiming import known_runtime_failure
from topdown_agent.service.specs import TOOL_SPECS

# ProMex on a 4.9 GB .pbf under Wine (2026-09-26, reproduced outside the service).
PROMEX_LOG = """Start loading MS1 data from Z:\\\\share\\\\d31_5.pbf
Caching peaks in MS1 spectra: 1,762 scans
* Assertion at /vagrant/mono/mono/utils/mono-mmap-windows.c:116, condition `aligned' not met
libgcc_s.so.1 must be installed for pthread_exit to work
"""


def test_the_wine_mono_mapping_assertion_is_explained() -> None:
    note = known_runtime_failure(TOOL_SPECS["promex"], PROMEX_LOG)
    assert note and "runtime limit" in note and "FLASHDeconv" in note


def test_other_tools_and_other_logs_get_no_note() -> None:
    assert known_runtime_failure(TOOL_SPECS["flashdeconv"], PROMEX_LOG) is None
    assert known_runtime_failure(TOOL_SPECS["promex"], "Error: Unrecognized argument name") is None


# ── WINFIX-G3D: a rename refused because another program holds the file ──────
import pytest

# The words toppic printed on winpc (G3-WINPC, L1 and G2 L2).
TOPPIC_LOG = """One unexpected shift filtering - processing 39.9%.
One unexpected shift filtering - processing 40%.
what(): filesystem error: cannot rename: Permission denied [st_1_ms2.toppic_one_filter_SUFFIX_combine_tmp] [st_1_ms2.toppic_one_filter_SUFFIX_combine]
"""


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
