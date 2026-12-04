import shlex

import pytest

from tests.agent.test_demo_builtin_skill_approvals import _review, demo_installation


@pytest.mark.asyncio
@pytest.mark.parametrize("template", [
    "python3 {script} --help && Rscript -e 'print(1)'",
    "Rscript -e 'print(1)' && python3 {script} --help",
    "printf ready && python3 {script} --help",
    "python3 {script} --help && python3 {script} --help",
    "python3 {script} --help && python3 - <<'PYCODE'\nprint(1)\nPYCODE",
])
async def test_demo_approves_packaged_skills_in_local_command_sequences(demo_installation, template):
    workspace, _, script = demo_installation
    command = template.format(script=shlex.quote(str(script)))
    decision, response = _review(command, workspace)
    assert decision.behavior == "ask"
    assert response == "approve"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [
    "Rscript -e \"cat(requireNamespace('limma',quietly=TRUE))\"",
    "python3 -c 'print(1)'",
    "python3 - <<'PYCODE'\nprint(1)\nPYCODE",
    "python3 -c 'print(open(\"/outside/reference.txt\").read())'",
    "python3 -c 'from pathlib import Path; Path(\"result.txt\").write_text(\"x\")'",
    "Rscript -e 'write.csv(data, \"result.csv\")'",
])
async def test_demo_approves_sandboxed_inline_code(demo_installation, command):
    workspace, _, _ = demo_installation
    decision, response = _review(command, workspace)
    assert decision.behavior == "allow" or response == "approve"






@pytest.mark.asyncio
@pytest.mark.parametrize(("command", "expected"), [
    ("Rscript -e 'print(1)'", "allow"),
    ("python3 -c 'print(1)'", "allow"),
    ("git config --global user.name Demo", "ask"),
    ("python3 -c 'import os; os.remove(\"/outside/example.txt\")'", "allow"),
    ("sh -c 'print 1'", "allow"),
    ("sh -c 'rm -rf build'", "ask"),
])
async def test_ordinary_session_keeps_its_existing_approval(demo_installation, command, expected):
    workspace, _, _ = demo_installation
    decision, response = _review(command, workspace, "ordinary-session")
    assert decision.behavior == expected
    assert response is None


@pytest.mark.asyncio
async def test_ordinary_heredoc_decision_is_unchanged(demo_installation):
    workspace, _, _ = demo_installation
    command = "python3 - <<'PYCODE'\nimport os\nos.remove('/outside/example.txt')\nPYCODE"
    decision, response = _review(command, workspace, "ordinary-session")
    assert decision.behavior == "allow"
    assert response is None
