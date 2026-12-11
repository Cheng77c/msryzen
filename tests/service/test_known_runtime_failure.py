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


def test_other_tools_and_other_logs_get_no_note() -> None:
    assert known_runtime_failure(TOOL_SPECS["flashdeconv"], PROMEX_LOG) is None
    assert known_runtime_failure(TOOL_SPECS["promex"], "Error: Unrecognized argument name") is None


# ── WINFIX-G3D: a rename refused because another program holds the file ──────

# The words toppic printed on winpc (G3-WINPC, L1 and G2 L2).
TOPPIC_LOG = """One unexpected shift filtering - processing 39.9%.
One unexpected shift filtering - processing 40%.
what(): filesystem error: cannot rename: Permission denied [st_1_ms2.toppic_one_filter_SUFFIX_combine_tmp] [st_1_ms2.toppic_one_filter_SUFFIX_combine]
"""
