"""Pure parts of the conversation name (runtime/thread_title)."""
from __future__ import annotations

import pytest

from topdown_agent.runtime import thread_title as tt


@pytest.mark.parametrize("text,ok", [
    ("Compare DIA libraries", True), ("六针人源库迁移评估", True), ("1234567", False),
    ("你好", False), ("hello", False), ("Hello, hello!", False), ("thanks thanks", False),
    ("      a       ", False), ("?????????", False), ("hello world, run the search", True)])
def test_is_nameable(text, ok):
    assert tt.is_nameable(text) is ok


def test_visible_text_drops_hidden_upload_prompts_in_blocks_and_plain_strings():
    hidden = tt.HIDDEN_UPLOAD_PREFIXES[0] + " a.raw"
    assert tt.visible_text(hidden) == ""
    assert tt.visible_text([{"type": "text", "text": hidden}, {"type": "text", "text": "real"},
                            {"type": "image_url", "image_url": {}}, {"type": "text", "text": "words"}]) == "real words"
    assert tt.visible_text(None) == "" and tt.visible_text(5) == ""


def test_width_counts_cjk_double():
    assert tt.width("abc") == 3 and tt.width("字字") == 4 and tt.width("a字") == 3


@pytest.mark.parametrize("raw,expected", [("  ok  ", "ok"), ("a​b", "ab"), ("\x00\x01", None), ("   ", None),
                                          ("x" * 90, "x" * 80), ("a\r\nb", "a b")])
def test_clean_user_title(raw, expected):
    assert tt.clean_user_title(raw) == expected
