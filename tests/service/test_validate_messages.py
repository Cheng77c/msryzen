"""A malformed validate[].message is the meta.yml's error, not a crash (L2b §2 K2; M2 review P2-1).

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

from tests.helpers.tool_dirs import tool_decl, tool_dir
from tests.helpers.user_pack import default_suite_doc
from topdown_agent.service import packs, registry
from topdown_agent.service.toolpacks import ToolpackError

_BAD = ["bad {decoy_string", "bad }", "{decoy_string!x}", "{decoy_string:d}", "{}"]


def _draft(root: Path, message: str) -> Path:
    suite_dir = root / "badmsg" / "1.0.0"
    dst = suite_dir / "tools" / "badmsg"
    shutil.copytree(tool_dir("decoy-database"), dst,
                    ignore=shutil.ignore_patterns("__pycache__"))
    (suite_dir / "suite.yml").write_text(
        yaml.safe_dump(default_suite_doc("badmsg", "1.0.0"), sort_keys=False), encoding="utf-8",
    )
    data = tool_decl("decoy-database")
    assert data is not None
    data["id"] = "badmsg"
    data["validate"] = [{"rule": "file_exists", "params": ["decoy_string"], "message": message}]
    (dst / "meta.yml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return suite_dir


@pytest.mark.parametrize("message", _BAD)
@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_a_malformed_message_is_a_toolpack_error(tmp_path, message, origin):
    with pytest.raises(ToolpackError, match="validate"):
        packs.load_suite(_draft(tmp_path, message), origin=origin, strict=False)


def test_a_well_formed_message_loads(tmp_path):
    spec = packs.load_suite(_draft(tmp_path, "no file {decoy_string!r}"), origin="user", strict=True)["badmsg"]
    assert [r.message for r in spec.validate_rules] == ["no file {decoy_string!r}"]


def test_draft_view_lists_a_malformed_draft_as_invalid(tmp_path):
    drafts = tmp_path / ".msryzen" / "toolpacks"
    _draft(drafts, "bad {decoy_string")
    view = registry.draft_view(tmp_path)
    assert "badmsg" in view.invalid and "badmsg" not in view.tools
    assert "validate" in view.invalid["badmsg"]
