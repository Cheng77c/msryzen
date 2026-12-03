from pathlib import Path
import shlex

import pytest
import pytest_asyncio

import topdown_agent
from topdown_agent.agent import bash_rules, goal, permissions
from tests.helpers.state import make_thread_store, state_env


@pytest_asyncio.fixture
async def demo_installation(tmp_path, monkeypatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package = tmp_path / "installed" / "topdown_agent"
    scripts = package / "skills" / "example" / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "example.py"
    script.write_text("print('example')\n", encoding="utf-8")
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setattr(goal, "__file__", str(package / "agent" / "goal.py"))
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    store = await make_thread_store(studio)
    await store.set_workspace("demo-session", str(workspace))
    await store.mark_demo("demo-session", str(workspace))
    await store.set_workspace("ordinary-session", str(workspace))
    yield workspace, package, script
    await store.close()


def _review(command, workspace, thread_id="demo-session"):
    args = {"commands": command}
    decision = permissions.decide(
        "bash", args,
        {"approval_mode": "auto", "approved_categories": [], "elevated_paths": []},
        workspace_root=str(workspace), thread_id=thread_id,
    )
    response = None
    if decision.behavior == "ask":
        response = goal.review_ask(
            thread_id, decision.code, unsandboxed=False, tool="bash", args=args,
            code_args=decision.code_args, workspace_root=str(workspace),
        )
    return decision, response


@pytest.mark.asyncio
@pytest.mark.parametrize(("interpreter", "arguments"), [
    ("python3", "--help"),
    ("python3", "--input input.csv --output results/summary.csv"),
    ("python3 -I", "--output=results/summary.csv"),
    ("python3 --", "--help"),
    ("python", "--help"),
    ("node", "--help"),
    ("perl", "--help"),
    ("ruby", "--help"),
    ("Rscript", "--help"),
    ("julia", "--help"),
])
async def test_demo_approves_installed_skill_script(demo_installation, interpreter, arguments):
    workspace, _, script = demo_installation
    decision, response = _review(f"{interpreter} {shlex.quote(str(script))} {arguments}", workspace)
    assert decision.behavior == "ask"
    assert decision.category.startswith("bash:interpreter-script:")
    assert response == "approve"


@pytest.mark.asyncio
async def test_actual_installed_skill_path_is_approved(demo_installation, monkeypatch):
    workspace, _, _ = demo_installation
    monkeypatch.setattr(goal, "__file__", str(Path(topdown_agent.__file__).parent / "agent" / "goal.py"))
    skills = Path(goal.__file__).resolve().parent.parent / "skills"
    script = next(iter(sorted(skills.glob("*/scripts/*.py"))))
    decision, _response = _review(f"python3 {shlex.quote(str(script))} --help", workspace)
    assert decision.behavior == "allow"
    assert isinstance(decision.demo_sandbox_plan, dict)


@pytest.mark.asyncio
async def test_demo_approves_workspace_symlink_to_installed_skill(demo_installation):
    workspace, _, script = demo_installation
    (workspace / "skill.py").symlink_to(script)
    decision, response = _review("python3 skill.py --help", workspace)
    assert decision.behavior == "ask"
    assert response == "approve"


@pytest.mark.asyncio
async def test_ordinary_session_still_asks_for_installed_skill(demo_installation):
    workspace, _, script = demo_installation
    decision, response = _review(f"python3 {shlex.quote(str(script))} --help", workspace, "ordinary-session")
    assert decision.behavior == "ask"
    assert response is None












@pytest.mark.asyncio
async def test_skill_exception_respects_sandbox_and_workspace_identity(demo_installation):
    workspace, _, script = demo_installation
    args = {"commands": f"python3 {shlex.quote(str(script))} --help"}
    assert goal.review_ask("demo-session", "bash_command", unsandboxed=True, tool="bash", args=args,
                           workspace_root=str(workspace)) is None
    assert goal.review_ask("demo-session", "bash_command", unsandboxed=False, tool="bash", args=args,
                           workspace_root=str(workspace.parent)) is None
