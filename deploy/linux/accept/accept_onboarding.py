"""In-container onboarding acceptance checks (situation-1 online fetch and situation-4 new tool).

Drives real platform onboarding actions (``register_toolpack`` plan/acquire/verify/scaffold/check/register/catalog)
and execution (``ToolService.submit``) without hardcoding any registered tool names.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import yaml

_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
_CASE4_SUITE_ID = "accept-text-sort"
_CASE4_VERSION = "1.0.0"
_MISMATCH_SUITE_ID = "accept-fetch-mismatch"
_REQUIRED_CONFIRM_FIELDS = ("license", "inputs", "outputs", "params", "run", "summary", "SKILL.md")


@dataclass(frozen=True, slots=True)
class FetchTarget:
    """Discovered fetch-backed suite metadata."""

    suite_id: str
    version: str
    platform_entry: dict[str, Any]
    tool_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FetchContext:
    """Bundled runtime context for online fetch acceptance checks."""

    svc: Any
    tools_root: Path
    workspace: Path
    slices_dir: Path | None
    dag_spec: dict[str, Any] | None
    run_steps_fn: Callable[..., Awaitable[dict[str, Any]]]


def _make_toolpack_invoker(
    svc: Any,
    workspace: Path,
    thread_id: str,
) -> tuple[Any, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]]:
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools import toolpack

    adapter = AgentAdapter(Mock(), svc, workspace)
    rt = toolpack.build_toolpack_tools(adapter)[0]
    cfg = {"configurable": {"thread_id": thread_id}}

    async def invoke(args: dict[str, Any]) -> dict[str, Any]:
        return json.loads(await rt.ainvoke(args, config=cfg))

    return adapter, invoke


async def _wait_for_task(mgr: Any, task_id: str, timeout_s: float = 300.0) -> Any:
    elapsed = 0.0
    step = 0.25
    while elapsed < timeout_s:
        snap = await mgr.get_async(task_id)
        if snap is not None and snap.status in _TERMINAL_STATES:
            return snap
        await asyncio.sleep(step)
        elapsed += step
    raise AssertionError(f"acquire task {task_id} did not reach terminal state within {timeout_s}s")


def _select_fetch_pack(workspace: Path, requested_suite: str | None) -> FetchTarget:
    from topdown_agent.service import registry
    from topdown_agent.service.packs import loader as pack_loader

    host = pack_loader.host_platform()
    view = registry.view(workspace)
    by_suite: dict[str, list[Any]] = {}
    for name in sorted(view.tools):
        spec = view.tools[name]
        pack = getattr(spec, "pack", None)
        if pack is not None:
            by_suite.setdefault(str(pack.suite_id), []).append(spec)
    for sid, specs in sorted(by_suite.items()):
        if requested_suite and sid != requested_suite:
            continue
        pack = specs[0].pack
        plat = dict((pack.suite.get("platforms") or {}).get(host) or {})
        url = str(plat.get("url") or "")
        sha = str(plat.get("sha256") or "").lower()
        if plat.get("source") == "fetch" and url.startswith("https://") and len(sha) == 64:
            return FetchTarget(sid, str(pack.suite_version), plat, tuple(s.name for s in specs))
    raise AssertionError(f"no {host} fetch pack with https url + sha256 found (requested={requested_suite!r})")


def _flip_sha256(digest: str) -> str:
    return digest[:-1] + ("0" if digest[-1] != "0" else "1")


def _write_mismatch_user_pack(version: str, plat: dict[str, Any]) -> tuple[Path, str]:
    from topdown_agent.service import tool_settings
    from topdown_agent.service.packs import loader as pack_loader

    bad_sha = _flip_sha256(str(plat["sha256"]).lower())
    host = pack_loader.host_platform()
    suite_dir = tool_settings.user_packs_dir() / _MISMATCH_SUITE_ID / version
    tool_dir = suite_dir / "tools" / _MISMATCH_SUITE_ID
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": _MISMATCH_SUITE_ID,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            host: {"source": "fetch", "url": plat["url"], "file": plat.get("file"), "sha256": bad_sha},
        },
        "probe": {"files": [_MISMATCH_SUITE_ID]},
    }
    meta_doc = {
        "id": _MISMATCH_SUITE_ID,
        "label": "Accept Fetch Mismatch",
        "summary": "Temporary negative test pack for sha256 mismatch verification.",
        "family": ["utility"],
        "binary": {"program": _MISMATCH_SUITE_ID},
        "supported_input_extensions": [".txt"],
        "inputs": [{"role": "input", "extensions": [".txt"], "required": True}],
        "outputs": [{"pattern": "*.out", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "min": 1, "core": True, "description": "Threads"}],
        "run": {
            "kind": "steps",
            "steps": {
                "inputs": {"input": {"suffixes": [".txt"], "required": True}},
                "steps": [{"args": ["binary", "input:input", "output_dir"]}],
            },
        },
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    return suite_dir.parent, bad_sha


async def _verify_fetch_hash_mismatch(
    invoke: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    mgr: Any,
    tools_root: Path,
    target: FetchTarget,
) -> dict[str, Any]:
    from topdown_agent.service import tool_status, tool_supply

    pack_parent, bad_sha = _write_mismatch_user_pack(target.version, target.platform_entry)
    try:
        tool_supply.changed()
        tool_status.invalidate()
        plan = await invoke({"action": "plan", "suite": _MISMATCH_SUITE_ID})
        if plan.get("data", {}).get("source") != "fetch" or plan["data"].get("sha256") != bad_sha:
            raise AssertionError(f"unexpected mismatch plan: {plan}")
        sub = await invoke({"action": "acquire", "suite": _MISMATCH_SUITE_ID})
        if sub.get("kind") != "toolpack_acquire_submitted":
            raise AssertionError(f"mismatch acquire was not submitted: {sub}")
        snap = await _wait_for_task(mgr, sub["data"]["task_id"])
        if (snap.status, snap.error_code) != ("failed", "SHA256_MISMATCH"):
            raise AssertionError(f"expected failed/SHA256_MISMATCH, got {snap.status}/{snap.error_code}")
        leftovers = [p.name for p in tools_root.iterdir() if p.name.startswith(".acquire-stage-")]
        if (tools_root / _MISMATCH_SUITE_ID).exists() or leftovers:
            raise AssertionError(f"partial install or staging left behind: leftovers={leftovers}")
        return {"status": snap.status, "error_code": snap.error_code, "leftovers": leftovers}
    finally:
        shutil.rmtree(pack_parent, ignore_errors=True)
        tool_supply.changed()
        tool_status.invalidate()


async def _run_fetch_smoke_step(ctx: FetchContext, target: FetchTarget) -> dict[str, Any]:
    fetch_step = (ctx.dag_spec or {}).get("fetch_smoke_step")
    if isinstance(fetch_step, dict) and ctx.slices_dir is not None:
        return await ctx.run_steps_fn(
            ctx.svc, [fetch_step], ctx.slices_dir, ctx.workspace, ctx.workspace / "fetch-smoke-out",
        )
    from topdown_agent.service.specs import TOOL_SPECS

    binary, _ = ctx.svc.locate(TOOL_SPECS[target.tool_names[0]])
    proc = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"acquired binary {binary} --version exited {proc.returncode}: {proc.stderr}")
    return {"binary": binary, "version_output": (proc.stdout or proc.stderr).strip()}


async def _check_fetch_plan_and_card(
    adapter: Any,
    invoke: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    suite_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from topdown_agent.agent import approval

    plan = await invoke({"action": "plan", "suite": suite_id})
    pdata = plan.get("data") or {}
    if not pdata.get("found") or pdata.get("source") != "fetch" or not pdata.get("needs_network"):
        raise AssertionError(f"unexpected online fetch plan for {suite_id}: {plan}")
    if pdata.get("next_action") != "acquire":
        raise AssertionError(f"expected next_action=acquire for {suite_id}: {plan}")
    card, card_err = await approval.build_register_toolpack_approval(
        adapter, {"action": "acquire", "suite": suite_id}, "t-accept-fetch", "tc-accept-fetch",
    )
    if card_err is not None or card is None or not card["toolpack"].get("needs_network"):
        raise AssertionError(f"approval card invalid for online fetch {suite_id}: card={card} err={card_err}")
    return pdata, card


async def _execute_fetch_and_verify(
    invoke: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    mgr: Any,
    ctx: FetchContext,
    target: FetchTarget,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from topdown_agent.service import tool_status, tool_supply

    dest = ctx.tools_root / target.suite_id / target.version
    sub = await invoke({"action": "acquire", "suite": target.suite_id})
    if sub.get("kind") != "toolpack_acquire_submitted":
        raise AssertionError(f"online acquire failed to submit: {sub}")
    snap = await _wait_for_task(mgr, sub["data"]["task_id"])
    if snap.status != "completed" or not dest.is_dir():
        raise AssertionError(
            f"online acquire failed: status={snap.status} code={snap.error_code} msg={snap.error_message}"
        )
    tool_supply.changed()
    tool_status.invalidate()
    ver_res = await invoke({"action": "verify", "suite": target.suite_id})
    states = (ver_res.get("data") or {}).get("states") or {}
    if not states or not all(st == tool_status.OK for st in states.values()):
        raise AssertionError(f"tools not ok after online fetch verify: {ver_res}")
    run_res = await _run_fetch_smoke_step(ctx, target)
    return states, run_res


async def _run_online_fetch_with_db(ctx: FetchContext, target: FetchTarget) -> dict[str, Any]:
    from topdown_agent.agent.tools import toolpack_acquire
    from topdown_agent.db.bootstrap import open_state
    from topdown_agent.runtime.tool_tasks import ToolTaskManager
    from topdown_agent.service import tool_status, tool_supply

    dest = ctx.tools_root / target.suite_id / target.version
    if dest.exists():
        shutil.rmtree(dest)
    tool_supply.changed()
    tool_status.invalidate()

    adapter, invoke = _make_toolpack_invoker(ctx.svc, ctx.workspace, "t-accept-fetch")
    pdata, card = await _check_fetch_plan_and_card(adapter, invoke, target.suite_id)

    orig_mgr_fn = toolpack_acquire.task_manager
    with tempfile.TemporaryDirectory(prefix="accept-acquire-db-") as db_tmp:
        async with await open_state(Path(db_tmp)) as db:
            mgr = ToolTaskManager(db=db)
            toolpack_acquire.task_manager = lambda: mgr
            try:
                states, run_res = await _execute_fetch_and_verify(invoke, mgr, ctx, target)
                mismatch = await _verify_fetch_hash_mismatch(invoke, mgr, ctx.tools_root, target)
            finally:
                toolpack_acquire.task_manager = orig_mgr_fn
    return {
        "suite": f"{target.suite_id}@{target.version}",
        "url": pdata["url"],
        "sha256": pdata["sha256"],
        "approval_needs_network": card["toolpack"]["needs_network"],
        "verify_states": states,
        "smoke_run": run_res,
        "hash_mismatch_rejected": mismatch,
    }


def verify_case1_online_fetch(
    ctx: FetchContext,
    *,
    requested_suite: str | None = None,
) -> dict[str, Any]:
    """Run situation-1 online fetch (plan -> approval -> acquire -> verify -> real run + hash mismatch)."""
    target = _select_fetch_pack(ctx.workspace, requested_suite)
    return asyncio.run(_run_online_fetch_with_db(ctx, target))


def _skill_scripts_dir() -> Path:
    import topdown_agent

    return Path(topdown_agent.__file__).resolve().parent / "skills" / "tool-integration" / "scripts"


def _run_json_script(cmd: list[str], cwd: Path) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60, check=False)
    try:
        payload = json.loads(proc.stdout)
    except ValueError as exc:
        raise AssertionError(
            f"script {cmd} returned non-JSON (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
        ) from exc
    return proc.returncode, payload


def _assert_scaffold_marked_to_confirm(scaf: dict[str, Any], ver_dir: Path, scripts_dir: Path, workspace: Path) -> None:
    to_confirm = set(scaf.get("data", {}).get("to_confirm") or ())
    missing = [f for f in _REQUIRED_CONFIRM_FIELDS if f not in to_confirm]
    if missing:
        raise AssertionError(f"scaffold to_confirm missing fields {missing}: {scaf}")
    meta = yaml.safe_load((ver_dir / "tools" / _CASE4_SUITE_ID / "meta.yml").read_text(encoding="utf-8"))
    skill_text = (ver_dir / "skills" / _CASE4_SUITE_ID / "SKILL.md").read_text(encoding="utf-8")
    suite = yaml.safe_load((ver_dir / "suite.yml").read_text(encoding="utf-8"))
    if "TODO(subagent):" not in str(meta.get("summary") or "") or "TODO(subagent):" not in skill_text:
        raise AssertionError("scaffolded meta.yml or SKILL.md lacks TODO(subagent): confirmation markers")
    if suite.get("license", {}).get("redistributable") is not False:
        raise AssertionError(f"scaffolded license should default to non-redistributable until confirmed: {suite}")
    rc, raw_lint = _run_json_script([sys.executable, str(scripts_dir / "lint_pack.py"), str(ver_dir.parent)], workspace)
    if rc == 0 or raw_lint.get("error_code") != "DRAFT_PLACEHOLDER_LEFT":
        raise AssertionError(f"raw scaffold must fail lint with DRAFT_PLACEHOLDER_LEFT: rc={rc} out={raw_lint}")


def _populate_case4_draft(ver_dir: Path, program_path: str, workspace: Path) -> None:
    suite_doc = yaml.safe_load((ver_dir / "suite.yml").read_text(encoding="utf-8"))
    suite_doc["license"] = {"spdx": "GPL-3.0-or-later", "redistributable": True}
    suite_doc["probe"] = {
        "files": [Path(program_path).name],
        "version": {"cmd": [Path(program_path).name, "--version"], "regex": r"(\d+(?:\.\d+)+)"},
    }
    (ver_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")

    meta_doc = {
        "id": _CASE4_SUITE_ID,
        "label": "Accept Text Sort",
        "summary": "Arrange lines from a plain text file in lexical order.",
        "family": ["utility"],
        "binary": {"program": program_path},
        "supported_input_extensions": [".txt"],
        "inputs": [{"role": "input", "extensions": [".txt"], "required": True}],
        "outputs": [{"pattern": "*_sorted.txt", "required": True}],
        "params": [
            {
                "name": "reverse", "type": "bool", "default": False, "core": True, "effect": "result",
                "description": "Order lines from Z to A instead of A to Z.",
            },
            {
                "name": "unique", "type": "bool", "default": False, "core": True, "effect": "result",
                "description": "Keep only one copy of identical lines.",
            },
        ],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "param_flags": {"reverse": "-r", "unique": "-u"},
                "inputs": [{"role": "input", "extensions": [".txt"], "required": True}],
                "output": {"flag": "-o", "name": "{stem}_sorted.txt"},
            },
        },
    }
    (ver_dir / "tools" / _CASE4_SUITE_ID / "meta.yml").write_text(
        yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8",
    )
    (ver_dir / "skills" / _CASE4_SUITE_ID / "SKILL.md").write_text(
        f"# {_CASE4_SUITE_ID}\n\nArrange lines of a plain text file in lexical order.\n", encoding="utf-8",
    )
    help_src = workspace / ".msryzen" / "integrations" / _CASE4_SUITE_ID / "help.txt"
    if help_src.is_file():
        (ver_dir / "tests").mkdir(exist_ok=True)
        (ver_dir / "tests" / f"{_CASE4_SUITE_ID}.help.txt").write_text(
            help_src.read_text(encoding="utf-8"), encoding="utf-8",
        )
    ex_dir = ver_dir / "tools" / _CASE4_SUITE_ID / "example"
    ex_dir.mkdir(parents=True, exist_ok=True)
    (ex_dir / "sample.txt").write_text("cherry\napple\nbanana\napple\n", encoding="utf-8")
    (ex_dir / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["sample.txt"], "params": {"reverse": False, "unique": True}}, sort_keys=False),
        encoding="utf-8",
    )


async def _prepare_case4_draft(
    invoke: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    scripts_dir: Path,
    program_path: str,
    workspace: Path,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    plan = await invoke({"action": "plan", "suite": _CASE4_SUITE_ID})
    if plan.get("data", {}).get("next_action") != "scaffold":
        raise AssertionError(f"expected new_tool/scaffold plan, got: {plan}")
    rc_probe, probe_res = _run_json_script(
        [sys.executable, str(scripts_dir / "probe_tool.py"), "--program", program_path, "--name", _CASE4_SUITE_ID],
        workspace,
    )
    if rc_probe != 0 or not probe_res.get("ok"):
        raise AssertionError(f"probe_tool.py failed: rc={rc_probe} out={probe_res}")
    scaf = await invoke({
        "action": "scaffold", "suite": _CASE4_SUITE_ID, "version": _CASE4_VERSION, "program_path": program_path,
    })
    if scaf.get("kind") != "toolpack_scaffolded":
        raise AssertionError(f"scaffold failed: {scaf}")
    draft_rel = str(scaf["data"]["draft_path"])
    ver_dir = workspace / draft_rel / _CASE4_VERSION
    _assert_scaffold_marked_to_confirm(scaf, ver_dir, scripts_dir, workspace)
    _populate_case4_draft(ver_dir, program_path, workspace)
    rc_lint, lint_res = _run_json_script(
        [sys.executable, str(scripts_dir / "lint_pack.py"), str(workspace / draft_rel)], workspace,
    )
    if rc_lint != 0 or not lint_res.get("ok") or lint_res["data"].get("errors") or lint_res["data"].get("warnings"):
        raise AssertionError(f"lint_pack.py did not pass cleanly: rc={rc_lint} out={lint_res}")
    return draft_rel, scaf, lint_res


async def _verify_and_register_case4(
    adapter: Any,
    invoke: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    draft_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from topdown_agent.agent import approval

    ver_draft = await invoke({"action": "verify", "path": draft_rel})
    if not ver_draft.get("ok") or not ver_draft["data"].get("ready_to_register"):
        raise AssertionError(f"verify(draft) failed: {ver_draft}")
    chk = await invoke({"action": "check", "path": draft_rel})
    if not chk.get("ok") or not chk["data"].get("ready_to_register") or not chk["data"]["example"].get("ok"):
        raise AssertionError(f"check(draft) failed: {chk}")
    card, card_err = await approval.build_register_toolpack_approval(
        adapter, {"action": "register", "path": draft_rel}, "t-accept-case4", "tc-accept-case4",
    )
    if card_err is not None or card is None or card["toolpack"].get("operation") != "register":
        raise AssertionError(f"register approval card failed: card={card} err={card_err}")
    reg = await invoke({"action": "register", "path": draft_rel})
    if not reg.get("ok") or reg.get("kind") != "toolpack_registered" or not reg["data"].get("draft_removed"):
        raise AssertionError(f"register failed: {reg}")
    cat = await invoke({"action": "catalog", "suite": _CASE4_SUITE_ID})
    items = (cat.get("data") or {}).get("items") or []
    if len(items) != 1 or items[0].get("state") != "ok" or items[0].get("origin") != "user":
        raise AssertionError(f"registered user tool not ok in catalog: {cat}")
    ver_reg = await invoke({"action": "verify", "suite": _CASE4_SUITE_ID})
    if (ver_reg.get("data") or {}).get("states", {}).get(_CASE4_SUITE_ID) != "ok":
        raise AssertionError(f"verify(registered) not ok: {ver_reg}")
    return items[0], ver_reg


async def _run_case4_flow(svc: Any, workspace: Path) -> dict[str, Any]:
    from topdown_agent.runtime.models import InputSpec, InputType

    program_path = shutil.which("sort") or "/usr/bin/sort"
    if not Path(program_path).is_file():
        raise AssertionError(f"system CLI binary not found for case-4 test: {program_path}")

    adapter, invoke = _make_toolpack_invoker(svc, workspace, "t-accept-case4")
    draft_rel, scaf, lint_res = await _prepare_case4_draft(invoke, _skill_scripts_dir(), program_path, workspace)
    cat_item, ver_reg = await _verify_and_register_case4(adapter, invoke, draft_rel)

    inp = workspace / "case4_input.txt"
    inp.write_text("beta\nalpha\nbeta\ngamma\n", encoding="utf-8")
    out_dir = workspace / "case4-out"
    out_dir.mkdir(parents=True, exist_ok=True)
    handle = await svc.submit(
        _CASE4_SUITE_ID,
        [InputSpec(path=str(inp), input_type=InputType.PRIMARY, name="case4_input")],
        str(out_dir),
        {"reverse": True, "unique": True},
        workspace=workspace,
    )
    res = await handle.wait(timeout=60.0)
    if res.status != "completed" or not res.output_files:
        raise AssertionError(f"registered user tool run failed: {res.status} {res.error_code} {res.error_message}")
    content = Path(res.output_files[0]).read_text(encoding="utf-8")
    if content != "gamma\nbeta\nalpha\n":
        raise AssertionError(f"unexpected case-4 sorted output: {content!r}")
    return {
        "suite": f"{_CASE4_SUITE_ID}@{_CASE4_VERSION}",
        "program": program_path,
        "to_confirm": scaf["data"]["to_confirm"],
        "raw_scaffold_lint_rejected": "DRAFT_PLACEHOLDER_LEFT",
        "lint_warnings": lint_res["data"]["warnings"],
        "catalog_state": cat_item["state"],
        "catalog_origin": cat_item["origin"],
        "help_snapshot_present": ver_reg["data"]["help_snapshots"][_CASE4_SUITE_ID]["present"],
        "run_status": res.status,
        "output_lines": content.splitlines(),
    }


def verify_case4_no_bwrap(svc: Any, workspace: Path) -> dict[str, Any]:
    """Verify case-4 verify/check fail closed with bwrap remediation guidance when bwrap is absent."""
    return asyncio.run(_run_case4_no_bwrap(svc, workspace))


async def _run_case4_no_bwrap(svc: Any, workspace: Path) -> dict[str, Any]:
    program_path = shutil.which("sort") or "/usr/bin/sort"
    if not Path(program_path).is_file():
        raise AssertionError(f"system CLI binary not found for case-4 test: {program_path}")

    _, invoke = _make_toolpack_invoker(svc, workspace, "t-accept-case4-nobwrap")
    draft_rel, _, _ = await _prepare_case4_draft(invoke, _skill_scripts_dir(), program_path, workspace)
    try:
        res = await invoke({"action": "verify", "path": draft_rel})
        if res.get("ok") is not False or res.get("error_code") != "EXAMPLE_RUN_FAILED":
            raise AssertionError(f"expected fail-closed EXAMPLE_RUN_FAILED without bwrap, got: {res}")
        blob = json.dumps(res, ensure_ascii=False)
        for token in ("SANDBOX_UNAVAILABLE", "bubblewrap", "apt", "apparmor_restrict_unprivileged_userns"):
            if token not in blob:
                raise AssertionError(f"missing {token!r} in case-4 no-bwrap failure receipt: {res}")
        return {"error_code": res["error_code"], "next_step": res.get("next_step", "")}
    finally:
        shutil.rmtree(workspace / draft_rel, ignore_errors=True)
        shutil.rmtree(workspace / ".msryzen" / "integrations" / _CASE4_SUITE_ID, ignore_errors=True)


def verify_case4_new_tool(svc: Any, workspace: Path) -> dict[str, Any]:
    """Run situation-4 onboarding: plan -> probe -> scaffold -> lint -> verify -> check -> register -> run."""
    return asyncio.run(_run_case4_flow(svc, workspace))
