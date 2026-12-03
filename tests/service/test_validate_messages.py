"""A malformed validate[].message is the tool.yaml's error, not a crash (L2b §2 K2; M2 review P2-1).

The message is a format string over the rule's params. One the loader cannot format (an unpaired
brace, a conversion other than !r/!s/!a, a format spec a string cannot take) is reported as a
ToolpackError naming the field, so a draft lands in the registry's invalid list instead of
breaking draft_view and user_packs.inspect.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import registry, tooldefs
from topdown_agent.service.toolpacks import ToolpackError

_BAD = ["bad {decoy_string", "bad }", "{decoy_string!x}", "{decoy_string:d}", "{}"]


def _draft(root: Path, message: str) -> Path:
    dst = root / "badmsg"
    shutil.copytree(tooldefs.BUILTIN_DIR / "decoy-database", dst,
                    ignore=shutil.ignore_patterns("__pycache__"))
    f = dst / "tool.yaml"
    data = yaml.safe_load(f.read_text())
    data["name"] = "badmsg"
    data["validate"] = [{"rule": "file_exists", "params": ["decoy_string"], "message": message}]
    f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return dst


@pytest.mark.parametrize("message", _BAD)
@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_a_malformed_message_is_a_toolpack_error(tmp_path, message, origin):
    with pytest.raises(ToolpackError, match="validate"):
        tooldefs.load(_draft(tmp_path, message), origin=origin, strict=False)


def test_a_well_formed_message_loads(tmp_path):
    spec = tooldefs.load(_draft(tmp_path, "no file {decoy_string!r}"), origin="user", strict=True)
    assert [r.message for r in spec.validate_rules] == ["no file {decoy_string!r}"]


def test_draft_view_lists_a_malformed_draft_as_invalid(tmp_path):
    drafts = tmp_path / ".msryzen" / "toolpacks"
    drafts.mkdir(parents=True)
    _draft(drafts, "bad {decoy_string")
    view = registry.draft_view(tmp_path)
    assert "badmsg" in view.invalid and "badmsg" not in view.tools
