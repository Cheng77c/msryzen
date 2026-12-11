"""In-container acceptance verifier for Linux offline-installer checks.

Reads preinstalled offline pack metadata dynamically from ``packs-offline/manifest-linux-64.json``
and executes optional DAG smoke steps from a caller-supplied JSON spec, keeping platform deploy
scripts free of tool-specific identifiers.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


def _find_ports(state_dir: Path) -> dict[str, Any]:
    for cand in (state_dir / "run" / "supervisor.json", state_dir / "run" / "ports.json", state_dir / "ports.json"):
        if not cand.is_file():
            continue
        data = json.loads(cand.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("ports"), dict):
            return dict(data["ports"])
        if any(key in data for key in ("backend", "agent", "frontend", "viewer")):
            return data
    return {}


def _probe_backend_ok(state_dir: Path) -> dict[str, Any]:
    ports = _find_ports(state_dir)
    port = ports.get("backend") or ports.get("agent")
    if not port:
        raise AssertionError(f"backend port not found under {state_dir}/run (ports={ports!r})")
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/ok", timeout=10) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise AssertionError(f"backend /ok returned {resp.status}: {body}")
        return {"port": port, "status": resp.status, "body": body}


def _load_tool_service(state_dir: Path) -> Any:
    from topdown_agent.service.service import ToolService

    gen_toml = state_dir / "run" / "tool_service.toml"
    if gen_toml.is_file():
        return ToolService.from_config_file(gen_toml)
    return ToolService.auto()


def _verify_tamper_rejected(archive_path: Path, expected_sha: str) -> dict[str, Any]:
    from topdown_agent.launcher import offline_packs

    with tempfile.TemporaryDirectory() as tmp_dir:
        tampered = Path(tmp_dir) / archive_path.name
        raw = bytearray(archive_path.read_bytes())
        raw[-1] ^= 0xFF
        tampered.write_bytes(bytes(raw))
        try:
            offline_packs.import_offline_pack(tampered, tools_root=Path(tmp_dir) / "root", expected_sha256=expected_sha)
        except offline_packs.OfflineImportError as exc:
            return {"ok": True, "error": str(exc)}
    raise AssertionError(f"tampered archive was not rejected: {archive_path.name}")


def _verify_case1_import(
    manifest: dict[str, Any],
    packs_offline_dir: Path,
    tools_root: Path,
    state_dir: Path,
) -> dict[str, Any]:
    from topdown_agent.agent.tools import toolpack_acquire
    from topdown_agent.service import tool_status, tool_supply
    from topdown_agent.service.specs import TOOL_SPECS

    pkg = sorted(manifest["packages"], key=lambda item: item["size"])[0]
    sid, ver, fname = str(pkg["id"]), str(pkg["version"]), str(pkg["filename"])
    archive_path = packs_offline_dir / fname
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    tamper = _verify_tamper_rejected(archive_path, archive_sha)

    shutil.rmtree(tools_root / sid / ver)
    tool_supply.changed()
    tool_status.invalidate()

    class _NoopCtx:
        def check_cancelled(self) -> None:
            return None

        def set_stage(self, stage: str, msg: str) -> None:
            return None

        def report_progress(self, done: int, total: int | None) -> None:
            return None

    work = toolpack_acquire.AcquireWork(
        suite_id=sid,
        version=ver,
        source="offline_pack",
        tools_root=tools_root,
        sha256=archive_sha,
        archive_path=str(archive_path),
    )
    acquired = toolpack_acquire.run_acquire_worker(work, _NoopCtx())
    if not Path(acquired["install_dir"]).is_dir():
        raise AssertionError(f"acquired directory missing: {acquired}")

    tool_supply.changed()
    tool_status.invalidate()
    svc = _load_tool_service(state_dir)
    suite_tools = [
        name for name, spec in sorted(TOOL_SPECS.items())
        if getattr(getattr(spec, "pack", None), "suite_id", None) == sid
    ]
    statuses = {name: tool_status.status(TOOL_SPECS[name], svc).state for name in suite_tools}
    if not statuses or not all(st == tool_status.OK for st in statuses.values()):
        raise AssertionError(f"unexpected statuses after situation-1 import for {sid}@{ver}: {statuses}")
    return {"suite": f"{sid}@{ver}", "tamper_rejected": tamper, "acquire": acquired, "statuses": statuses}


def _resolve_step_inputs(
    raw_inputs: list[dict[str, Any]],
    slices_dir: Path,
    stage_dir: Path,
    outputs_by_step: dict[str, list[str]],
) -> list[Any]:
    from topdown_agent.runtime.models import InputSpec, InputType

    resolved: list[Any] = []
    stage_dir.mkdir(parents=True, exist_ok=True)
    for item in raw_inputs:
        if "slice" in item:
            src = slices_dir / str(item["slice"])
            dst = stage_dir / src.name
            shutil.copy2(src, dst)
            path = dst
        elif "from_step" in item:
            prior = outputs_by_step[str(item["from_step"])]
            suffix = str(item["suffix"])
            path = next(Path(p) for p in prior if p.endswith(suffix))
        else:
            raise AssertionError(f"unsupported input descriptor: {item!r}")
        resolved.append(InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.stem))
    return resolved


async def _run_dag_steps(
    svc: Any,
    steps: list[dict[str, Any]],
    slices_dir: Path,
    workspace: Path,
    out_root: Path,
) -> dict[str, Any]:
    if out_root.exists():
        shutil.rmtree(out_root)
    results: dict[str, Any] = {}
    outputs_by_step: dict[str, list[str]] = {}
    stage_dir = workspace / "inputs"
    for step in steps:
        step_id = str(step["id"])
        tool_id = str(step["tool"])
        step_dir = out_root / step_id
        step_dir.mkdir(parents=True, exist_ok=True)
        inputs = _resolve_step_inputs(list(step.get("inputs") or []), slices_dir, stage_dir, outputs_by_step)
        handle = await svc.submit(tool_id, inputs, str(step_dir), dict(step.get("params") or {}), workspace=workspace)
        res = await handle.wait(timeout=float(step.get("timeout", 300.0)))
        if res.status != "completed":
            tail = (res.log_tail or "")[-400:]
            raise AssertionError(f"step {step_id} ({tool_id}) failed: {res.error_code} {res.error_message}\n{tail}")
        if not any(Path(p).is_file() and Path(p).stat().st_size > 0 for p in res.output_files):
            raise AssertionError(f"step {step_id} ({tool_id}) produced no non-empty outputs")
        outputs_by_step[step_id] = list(res.output_files)
        results[step_id] = {"tool": tool_id, "status": res.status, "outputs": len(res.output_files)}
    return results


def _cmd_default(args: argparse.Namespace) -> dict[str, Any]:
    import accept_onboarding

    tools_root = args.data_dir / "tools"
    packs_offline = args.runtime / "app" / "packs-offline"
    manifest = json.loads((packs_offline / "manifest-linux-64.json").read_text(encoding="utf-8"))
    preinstalled = []
    for pkg in manifest["packages"]:
        dest = tools_root / str(pkg["id"]) / str(pkg["version"])
        if not dest.is_dir():
            raise AssertionError(f"preinstalled pack directory missing: {dest}")
        preinstalled.append({"id": pkg["id"], "version": pkg["version"], "dir": str(dest)})

    report: dict[str, Any] = {
        "runtime": str(args.runtime),
        "backend_ok": _probe_backend_ok(args.state_dir),
        "preinstalled": preinstalled,
        "case1": _verify_case1_import(manifest, packs_offline, tools_root, args.state_dir),
    }
    spec = json.loads(args.dag_spec.read_text(encoding="utf-8")) if args.dag_spec is not None else None
    svc = _load_tool_service(args.state_dir)
    if spec is not None and args.slices_dir is not None:
        steps = list(spec.get("default_steps") or [])
        report["dag_smoke"] = asyncio.run(
            _run_dag_steps(svc, steps, args.slices_dir, args.workspace, args.workspace / "dag-out"),
        )
    if not args.skip_online_fetch:
        ctx = accept_onboarding.FetchContext(
            svc=svc,
            tools_root=tools_root,
            workspace=args.workspace,
            slices_dir=args.slices_dir,
            dag_spec=spec,
            run_steps_fn=_run_dag_steps,
        )
        report["case1_online_fetch"] = accept_onboarding.verify_case1_online_fetch(
            ctx, requested_suite=args.fetch_suite,
        )
    if not args.skip_case4:
        report["case4_new_tool"] = accept_onboarding.verify_case4_new_tool(svc, args.workspace)
    return report


def _cmd_case4_no_bwrap(args: argparse.Namespace) -> dict[str, Any]:
    import accept_onboarding

    svc = _load_tool_service(args.state_dir)
    return {"case4_no_bwrap_refused": accept_onboarding.verify_case4_no_bwrap(svc, args.workspace)}


def _cmd_case4(args: argparse.Namespace) -> dict[str, Any]:
    import accept_onboarding

    svc = _load_tool_service(args.state_dir)
    return {"case4_new_tool": accept_onboarding.verify_case4_new_tool(svc, args.workspace)}


def _cmd_cn_space(args: argparse.Namespace) -> dict[str, Any]:
    report: dict[str, Any] = {"backend_ok": _probe_backend_ok(args.state_dir)}
    if args.dag_spec is not None and args.slices_dir is not None:
        spec = json.loads(args.dag_spec.read_text(encoding="utf-8"))
        cn_steps = list(spec.get("cn_space_steps") or [])
        if cn_steps:
            svc = _load_tool_service(args.state_dir)
            report["cn_space_smoke"] = asyncio.run(
                _run_dag_steps(svc, cn_steps, args.slices_dir, args.workspace, args.workspace / "结果 输出"),
            )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_def = sub.add_parser("default")
    p_def.add_argument("--runtime", type=Path, required=True)
    p_def.add_argument("--data-dir", type=Path, required=True)
    p_def.add_argument("--state-dir", type=Path, required=True)
    p_def.add_argument("--workspace", type=Path, required=True)
    p_def.add_argument("--slices-dir", type=Path, default=None)
    p_def.add_argument("--dag-spec", type=Path, default=None)
    p_def.add_argument("--fetch-suite", default=None)
    p_def.add_argument("--skip-online-fetch", action="store_true")
    p_def.add_argument("--skip-case4", action="store_true")

    p_c4n = sub.add_parser("case4-no-bwrap")
    p_c4n.add_argument("--state-dir", type=Path, required=True)
    p_c4n.add_argument("--workspace", type=Path, required=True)

    p_c4 = sub.add_parser("case4")
    p_c4.add_argument("--state-dir", type=Path, required=True)
    p_c4.add_argument("--workspace", type=Path, required=True)

    p_cn = sub.add_parser("cn-space")
    p_cn.add_argument("--state-dir", type=Path, required=True)
    p_cn.add_argument("--workspace", type=Path, required=True)
    p_cn.add_argument("--slices-dir", type=Path, default=None)
    p_cn.add_argument("--dag-spec", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "default":
        result = _cmd_default(args)
    elif args.cmd == "case4-no-bwrap":
        result = _cmd_case4_no_bwrap(args)
    elif args.cmd == "case4":
        result = _cmd_case4(args)
    else:
        result = _cmd_cn_space(args)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
