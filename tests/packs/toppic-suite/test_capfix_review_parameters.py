"""Per-suite tests split from tests/agent/test_capfix_review_parameters.py."""
from __future__ import annotations

import json

from tests.agent.test_capfix_review_parameters import _node
from topdown_agent.agent.tools._shared import key_run_parameters


async def test_command_extension_does_not_repeat_template_tolerance():
    node, _ = _node({"mass_error_tolerance": 20, "extra_cmdline": "-e 42"}, tool="toppic")
    parameters = (await key_run_parameters([node], None))[0]["parameters"]
    assert "mass_error_tolerance" not in parameters, parameters
    assert "已由扩展参数覆盖，见运行参数" in json.dumps(parameters, ensure_ascii=False)
