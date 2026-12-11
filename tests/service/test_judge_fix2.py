"""P0-4 fix round 2 (review C1 and N-a..N-d, N9 broken link). Red on 3aab03ff."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import claiming, failure_words
from topdown_agent.service import specs as S
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.service.stepplan import run as step

CFG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _stub(code: str) -> StepPlan:
    return StepPlan((step([sys.executable, "-c", code]),))


# ── N-a: a cache stands only for THIS run's input ──


# ── N-b: the newest failures are kept ──

def test_the_digest_keeps_the_newest_failures() -> None:
    from topdown_agent.agent import adapter
    lines = [f"- node n{i:02d} (toppic) FAILED\n    → bash" for i in range(30)]    # oldest first
    out = adapter.cap_failure_lines(lines)
    body = [x for x in out if x.startswith("- node")]
    assert body[-1].startswith("- node n29")                       # the one being worked on stays
    assert "n00" not in "".join(body) and len(body) == adapter.FAILURE_LINES_MAX
    assert body == sorted(body)                                     # still oldest first
    assert "较早的失败节点未列出" in out[0]


# ── N-d: before the snapshot, nothing can be told apart from new ──


# ── N-c: masking: catch the credentials, leave the prose ──

MASK = [
    "https://alice:hunter2@example.org/db.fasta", "token=abc123XYZ789", "password: s3cretPW",
    "api_key=sk-ABCDEFGHIJKLMNOPQRSTUV", "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
    'secret="my secret value"', "license key: 1234-5678-abcd-ef01", "--license-key 1234-5678-abcd",
    "--license-key=1234-5678-abcd", "AKIAABCDEFGHIJKLMNOP", "Bearer abcdefghijklmnop12345",
    "ghp_ABCDEFGHIJKLMNOPQRSTUVWX",
]
KEEP = ["Unexpected token: '<'", "Basic validation failed", "key=1234", "sk-mel-28_rep1.raw",
        "AUTH_HUMAN: no", "/data/token_sets/a.fasta", "C:\\Users\\token\\x", "Error: key not found"]


@pytest.mark.parametrize("text", MASK)
def test_credentials_are_masked(text: str) -> None:
    out = failure_words.redact(text)
    assert "***" in out and out != text
    for secret in ("hunter2", "abc123XYZ789", "s3cretPW", "ABCDEFGHIJKLMNOPQRSTUV", "eyJhbGciOiJIUzI1NiJ9",
                   "my secret value", "1234-5678-abcd", "AKIAABCDEFGHIJKLMNOP", "abcdefghijklmnop12345"):
        assert secret not in out, (text, out)


@pytest.mark.parametrize("text", KEEP)
def test_ordinary_text_is_left_alone(text: str) -> None:
    assert failure_words.redact(text) == text


# PF-46: shapes the first masking round let through.
_LOWER_SK = "sk-" + "a1b2c3d4" * 4                      # DeepSeek: 32 lower-case hex
_LOWER_SK_LETTERS = "sk-" + "qwertyuiopasdfghjklzxcvbnmqwertyuiopasdfghjklzxc"   # SiliconFlow
_AIZA = "AIza" + "SyD-9tSrke72PouQMnMX-a7eZSW0jkFMBWY"
MASK2 = [(f"401 Unauthorized, key {_LOWER_SK}", _LOWER_SK),
         (f"bad key: {_LOWER_SK_LETTERS}", _LOWER_SK_LETTERS),
         ("API key: hunter2value", "hunter2value"), ("api key = hunter2value", "hunter2value"),
         ("Api-Key: hunter2value", "hunter2value"),
         (f"GET https://x.googleapis.com/v1/m?key={_AIZA}", _AIZA),
         (f"key={_AIZA}", _AIZA)]
KEEP2 = ["sk-mel-28", "sk-mel-28_rep1.raw", "sk-" + "abcdefghij" * 2, "sk-" + "a" * 31,
         "API key not found", "AIza is a prefix", "key=AIzaShort"]


@pytest.mark.parametrize("text,secret", MASK2)
def test_pf46_missed_credential_shapes_are_masked(text: str, secret: str) -> None:
    out = failure_words.redact(text)
    assert secret not in out and "***" in out, out


@pytest.mark.parametrize("text", KEEP2)
def test_pf46_sample_names_and_prose_are_still_left_alone(text: str) -> None:
    assert failure_words.redact(text) == text


# ── N9: a broken link is not content ──

def test_a_link_to_nowhere_is_not_a_product(tmp_path: Path) -> None:
    (tmp_path / "result.txt").symlink_to(tmp_path / "does-not-exist")
    spec = SimpleNamespace(name="fake", outputs=(S.OutputDecl("result.txt", required=True),),
                           expected_output_patterns=(), accept_nonzero_exit_if_output_valid=False,
                           required_any=())
    claim = claiming.claim(spec, tmp_path, {})
    j = claiming.judge(spec, 0, claim.fresh, tmp_path, stale=claim.stale)
    assert j.status == "failed" and "0 bytes" in j.message
