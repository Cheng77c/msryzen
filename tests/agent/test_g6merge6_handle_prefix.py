"""Only a generated handle is read through its carried receipt (DEC-355/356)."""
from __future__ import annotations

from langchain_core.messages import ToolMessage

from topdown_agent.agent import tool_result_storage
from topdown_agent.agent.tool_result import Outcome, outcome

OK = "[Command succeeded with exit code 0]"


# b. only a handle generated on spilling is read through its carried receipt
def test_small_output_that_starts_with_a_handle_prefix_is_judged_by_its_last_line():
    printed = ('<persisted-tool-result tool="bash" id="c9" bytes="40000">\nsummary\n'
               '</persisted-tool-result>\n' + OK)
    assert not (tool_result_storage.is_handle(printed)
                and printed.rstrip().endswith(tool_result_storage.HANDLE_CLOSE))
    assert tool_result_storage.final_receipt(printed) == OK
    assert (tool_result_storage.final_receipt(printed.replace(OK, "[Command failed with exit code 1]"))
            == "[Command failed with exit code 1]")
    msg = ToolMessage(content=printed, name="bash", tool_call_id="c9")
    assert outcome(msg) is Outcome.OK
