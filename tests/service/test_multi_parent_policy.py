"""DAG upgrade — MultiParentPolicy field on ToolSpec + ToolInfo.

Companion to docs/design/dag-upgrade.md §2.5. Verifies:
- Default policy is SINGLE for every existing top-down tool
- ToolSpec.tool_info() propagates the policy to ToolInfo
- The enum values are serialisable as strings (str enum)
"""

from __future__ import annotations

from topdown_agent.service.models import MultiParentPolicy
from topdown_agent.service.specs import TOOL_SPECS

ALL_EXISTING_SPECS = [
    TOOL_SPECS["msconvert"],
    TOOL_SPECS["topfd"],
    TOOL_SPECS["flashdeconv"],
    TOOL_SPECS["toppic"],
    TOOL_SPECS["pbfgen"],
    TOOL_SPECS["promex"],
    TOOL_SPECS["mspathfindert"],
]


class TestEnumValues:
    def test_three_policy_levels(self) -> None:
        # str enum: each value compares as the string literal.
        assert MultiParentPolicy.SINGLE.value == "single"
        assert MultiParentPolicy.OPTIONAL.value == "optional"
        assert MultiParentPolicy.REQUIRED.value == "required"

    def test_str_enum_serialisable(self) -> None:
        # Important for API serialisation: str enum survives json.dumps.
        import json
        assert json.dumps(MultiParentPolicy.OPTIONAL) == '"optional"'


class TestDefaultPolicy:
    def test_all_existing_top_down_tools_are_single(self) -> None:
        for spec in ALL_EXISTING_SPECS:
            assert spec.multi_parent == MultiParentPolicy.SINGLE, (
                f"{spec.name} should default to SINGLE for backward compat"
            )

    def test_tool_info_carries_single_default(self) -> None:
        info = TOOL_SPECS["msconvert"].tool_info("/usr/bin/msconvert")
        assert info.multi_parent == MultiParentPolicy.SINGLE


class TestPolicyOverride:
    """Verify a future bottom-up tool can declare its policy explicitly."""

    def test_optional_policy_propagates_to_tool_info(self) -> None:
        # Build a minimal ToolSpec to verify the override pathway, without
        # depending on any real bottom-up tool that isn't registered yet.
        # We mutate a copy via dataclasses.replace to keep frozen.
        from dataclasses import replace
        spec = replace(TOOL_SPECS["msconvert"], multi_parent=MultiParentPolicy.OPTIONAL)
        info = spec.tool_info("/usr/bin/msconvert")
        assert info.multi_parent == MultiParentPolicy.OPTIONAL

    def test_required_policy_propagates_to_tool_info(self) -> None:
        from dataclasses import replace
        spec = replace(TOOL_SPECS["msconvert"], multi_parent=MultiParentPolicy.REQUIRED)
        info = spec.tool_info("/usr/bin/msconvert")
        assert info.multi_parent == MultiParentPolicy.REQUIRED
