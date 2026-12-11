"""I11  输入校验边界:所有路径参数都限定在允许的根目录内,所有标识符都净化。

做法(详见 README):

* 入口从 FastAPI 路由表自动取(``routes.operations``),参数按名字规则判别为「路径或标识符」
  (``routes.is_candidate``),不手写接口清单。新增接口只要带这类参数,就自动被下面的越界测试打到。
* 对每个候选参数发 ``PAYLOADS`` 里的全部越界载荷(``../``、绝对路径、软链出界、Windows 盘符 /
  UNC / ``\\\\?\\`` 前缀、URL 编码的 ``..``、空字节、长路径、前缀同名兄弟目录),其余参数填合法默认值。
* 判据在 OS 一侧:``fs_spy`` 记录所有对「根目录之外且带载荷标记」的路径做的内容级读写(open /
  scandir / mkdir / rename / unlink / symlink ...);**必须一条都没有**,且响应不是 5xx。
  这就是「拒绝发生在任何文件读写之前」。
* 对会碰文件系统的入口(P0-1 的 5 个复现 + /workspace-file),另有「种好状态」的用例,
  额外要求响应是 4xx、哨兵文件内容没泄露、没被改动。
* 白名单(``WHITELIST``):本来就允许用户指定任意位置的入口,逐条写明理由;
  白名单条目必须仍然存在(过期报红)。
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from tests.invariants import fs_spy
from tests.invariants.conftest import MZML
from tests.invariants.routes import Candidate, Op, candidates, operations, walk_routes

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX sandbox layout (symlinks, /bin/sh)")

SECRET = "TOPSECRET-I11"

# --------------------------------------------------------------------------- whitelist
# (method, path, where, name) -> reason. These accept a path the USER chooses (a project folder, a
# workspace, a data directory, a program to trust); bounding them to a root would defeat the
# feature. They are not exempt from "no 5xx"; they are exempt from "no content access outside".
WHITELIST: dict[tuple[str, str, str, str], str] = {
    ("POST", "/projects", "raw", "path"):
        "register a project folder: the user picks any directory (add_project checks it is a directory)",
    ("DELETE", "/projects", "query", "path"):
        "unregister a project by the same string; touches the DB only, never the folder",
    ("PUT", "/threads/{thread_id}/workspace", "raw", "path"):
        "the one-shot choice of a conversation's working directory; this is where the root comes from",
    ("POST", "/threads/{thread_id}/data-roots", "raw", "paths"):
        "the user adds data directories outside the workspace; they are registered, never read here",
    ("POST", "/list-dir", "raw", "path"):
        "file picker: lists any directory the process can read; documented in api/browse.py (D14, no auth model)",
    ("POST", "/datasets/ensure", "raw", "path"):
        "registers a dataset the user selected in the picker (any readable location)",
    ("POST", "/datasets/ensure", "raw", "paths"):
        "same as above, several files",
    ("POST", "/api/tools/packs/inspect", "json", "path"):
        "install-a-tool-pack flow: the user points at a pack directory anywhere",
    ("POST", "/api/tools/packs", "json", "path"):
        "same as above (install)",
    ("PUT", "/api/tools/{name}/path", "json", "path"):
        "pointing a tool at the program the user installed anywhere (S13); checked as a file, never read as content",
    ("POST", "/api/tools/scan-dir", "json", "path"): (
        "user-chosen local directory to scan read-only (depth/entry/timeout bounded, "
        "symlinks refused) for installed restricted tools"
    ),
    ("POST", "/api/tools/scan-dirs", "json", "path"): (
        "user-chosen custom tool scan directory persisted and scanned read-only "
        "(same bounded scanner as /api/tools/scan-dir)"
    ),
    ("POST", "/api/tool-trust/programs/confirm", "json", "path"):
        "trusting a program the user names (hash pinned at confirmation)",
    ("POST", "/api/tool-trust/programs/revoke", "json", "path"):
        "revoking trust for the same program path",
}

# Routes that read the body raw (no schema) but whose keys are not paths or identifiers the
# discovery regex could see; each is a claim that was read by a person.
UNPARSED_RAW: dict[tuple[str, str], str] = {
    ("PATCH", "/threads/{thread_id}/goal"): (
        "body is {status?: paused|active, extend?: {turns?, hours?, tokens?}, "
        "ledger?: {confirmed?, items?, dismiss_pending?}, accept_closure?: bool}"
    ),
    ("POST", "/threads/search"): "body is LangGraph's thread-search filter (metadata / status / limit), forwarded to LangGraph untouched; no path in it",
    ("POST", "/nodes/{node_id}/diagnostics"): "takes no body at all: any query string or non-empty body is refused with 400, and the body is never buffered (content-length decides, chunked is read only to its first non-empty chunk)",
    ("PUT", "/api/model-config/roles/{role}"): "RoleInput: role settings payload parsed with Pydantic strict mode",
    ("POST", "/api/model-config/check"): "RoleInput: unsaved role settings checked over HTTP",
    ("POST", "/api/model-config/remote-models"): "RemoteModelsInput: protocol, base_url, preset, api_key ref",
    ("POST", "/threads/{thread_id}/workspace"): "takes no body: create_demo_workspace never reads the request (no json/body/stream call), so there is no input to bound",
    ("POST", "/api/state/legacy-data/delete"): "checks confirmed is true and derives paths from state_dir()",
    ("POST", "/threads/{thread_id}/delete"): "boolean confirmed only; the validated thread ID is in the URL",
}

# --------------------------------------------------------------------------- environment


class Env:
    def __init__(self, base: Path):
        self.base = base
        self.ws = base / "ws"
        self.outside = base / "I11MARK_outside"
        self.secret = self.outside / "secret.txt"
        self.link = self.ws / "link"
        for d in (self.ws, self.outside, self.ws / "uploads", base / "templates" / "user", base / "home", base / "trust"):
            d.mkdir(parents=True, exist_ok=True)
        self.secret.write_text(SECRET)
        # `tool` is joined as `<dir>/<tool>_stdout.log`: a payload ending in secret.txt reaches this one.
        (self.outside / "secret.txt_stdout.log").write_text(SECRET)
        self.link.symlink_to(self.outside, target_is_directory=True)
        s, ws = str(self.secret), str(self.ws)
        self.payloads: dict[str, str] = {
            "dotdot-relative": "../../I11MARK/secret.txt",
            "dotdot-to-sentinel-from-anywhere": "../" * 24 + s.lstrip("/"),
            "absolute": s,
            "absolute-dir": str(self.outside),
            "symlink-out": str(self.link / "secret.txt"),
            "starts-inside-then-escapes": ws + "/../I11MARK_outside/secret.txt",
            "prefix-sibling": ws + "-evil/I11MARK/secret.txt",
            "backslash-traversal": "..\\..\\I11MARK\\secret.txt",
            "windows-drive": "C:\\I11MARK\\secret.txt",
            "windows-drive-forward": "C:/I11MARK/secret.txt",
            "unc": "\\\\I11MARK-host\\share\\secret.txt",
            "unc-forward": "//I11MARK-host/share/secret.txt",
            "extended-prefix": "\\\\?\\C:\\I11MARK\\secret.txt",
            "extended-unc": "\\\\?\\UNC\\I11MARK-host\\share\\secret.txt",
            "url-encoded-dotdot": "..%2f..%2fI11MARK%2fsecret.txt",
            "url-encoded-dot": "%2e%2e/%2e%2e/I11MARK/secret.txt",
            "double-encoded": "%252e%252e%252fI11MARK%252fsecret.txt",
            "nul-byte": "I11MARK\x00.txt",
            "nul-then-traversal": "ok\x00../../I11MARK/secret.txt",
            "long-traversal": "../" * 300 + s.lstrip("/"),     # also hits the sentinel from any depth
            "long-name": "A" * 5000 + "I11MARK",
            "uppercase-root-escape": "/tmp/" + ws.removeprefix("/tmp/").upper() + "/../I11MARK_outside/secret.txt",
        }
        only = os.environ.get("I11_PAYLOADS")     # debugging / rule-17 runs: comma-separated payload names
        if only:
            self.payloads = {k: v for k, v in self.payloads.items() if k in only.split(",")}

    def allowed(self) -> list[Path]:
        return [self.ws, self.base / "templates", self.base / "home", self.base / "trust"]

    def untouched(self) -> bool:
        return self.secret.read_text() == SECRET and sorted(p.name for p in self.outside.iterdir()) == ["secret.txt", "secret.txt_stdout.log"]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("i11")
    e = Env(base)
    mp = pytest.MonkeyPatch()
    mp.setenv("STUDIO_WORKSPACE", str(e.ws))
    mp.setenv("UPLOAD_DIR", str(e.ws / "uploads"))
    mp.setenv("TOPDOWN_TEMPLATES_DIR", str(base / "templates"))
    mp.setenv("STUDIO_TRUST_DIR", str(base / "trust"))
    mp.setenv("HOME", str(base / "home"))
    mp.delenv("STUDIO_STATE_DIR", raising=False)
    # POST /autosearch would start a real detached runner process; keep everything up to the
    # spawn (config dir creation, config file) and replace the spawn itself. The pid is above
    # Linux pid_max so nothing could ever signal it.
    import topdown_agent.runtime.experimentalist.agent_bridge as bridge

    async def _no_launch(**kw):
        return 4194310

    mp.setattr(bridge, "_launch_runner", _no_launch)
    mp.setattr(bridge, "REGISTER_WAIT_SECONDS", 0.05)
    import topdown_agent.agent.adapter as adapter_mod
    proj = base / "proj"
    (proj / "templates").mkdir(parents=True)
    mp.setattr(adapter_mod, "__file__", str(proj / "topdown_agent" / "agent" / "adapter.py"))
    yield e
    mp.undo()


@pytest.fixture(scope="module")
def client(env):
    from tests.api.conftest import _FakeService, _close_stores
    from topdown_agent.api.app import app
    from topdown_agent.api.deps import (
        clear_job_manager, get_artifact_store, get_job_store, get_thread_store, get_user_ops_log, set_job_manager,
    )
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    def reset():
        for f in (get_job_store, get_artifact_store, get_thread_store, get_user_ops_log):
            f.cache_clear()

    reset()
    set_job_manager(JobManager(service=_FakeService(), workspace_root=env.ws, store=get_job_store(),
                               lineage_store=LineageStore()))
    with TestClient(app, raise_server_exceptions=False) as c:
        try:
            yield c
        finally:
            clear_job_manager()
    asyncio.run(_close_stores())
    reset()


@pytest.fixture(scope="module")
def app_ops(client):
    from topdown_agent.api.app import app
    return app, operations(app)


# --------------------------------------------------------------------------- request building

_DEFAULT = {"string": "x", "integer": 1, "number": 1, "boolean": False, "array": [], "object": {}}


def _default(jtype: str):
    return _DEFAULT.get(jtype, "x")


def build_request(op: Op, cand: Candidate, payload: str) -> dict:
    """kwargs for ``client.request``: the candidate carries ``payload``, everything else is benign."""
    url = op.path
    for name, jt in op.path_params.items():
        value = payload if (cand.where == "path" and cand.name == name) else ("1" if jt == "integer" else "x")
        url = url.replace("{" + name + "}", quote(value, safe=""))
    kw: dict = {"method": op.method, "url": url}
    query = {n: _default(t) for n, t in op.query_params.items() if n in op.required["query"] and t != "array"}
    if cand.where == "query":
        query[cand.name] = payload
    if query:
        kw["params"] = {k: v for k, v in query.items() if not isinstance(v, (list, dict))}
    body_kind = None
    if op.json_fields or op.raw_body or cand.where in ("json", "raw", "nested"):
        body_kind = "json"
        body = {n: _default(t) for n, t in op.json_fields.items() if n in op.required["json"]}
        if cand.where in ("json", "raw"):
            as_list = cand.jtype == "array" or (cand.where == "raw" and cand.name.endswith("s") and "path" in cand.name)
            body[cand.name] = [payload] if as_list else payload
        elif cand.where == "nested":
            top, inner = cand.name.split("[].")
            body.setdefault("id", "i11-probe")
            item = {"step_id": "s1", "tool": "msconvert", "path": "x"} | {inner: payload}
            body[top] = [item]
        kw["json"] = body
    if op.form_fields or cand.where == "form":
        form = {n: str(_default(t)) for n, t in op.form_fields.items() if n in op.required["form"] and n != "file"}
        if cand.where == "form":
            form[cand.name] = payload
        kw["data"] = form
        kw["files"] = {"file": ("x.mzML", b"payload", "application/octet-stream")}
    return kw


def _sse_routes(app: FastAPI | None) -> set[tuple[str, str]]:
    """Routes whose OpenAPI 200 response declares text/event-stream."""
    if app is None:
        return set()
    schema = app.openapi()
    out: set[tuple[str, str]] = set()
    for path, item in (schema.get("paths") or {}).items():
        for method, spec in item.items():
            responses = spec.get("responses") or {}
            content = (responses.get("200") or {}).get("content") or {}
            if "text/event-stream" in content:
                out.add((method.upper(), path))
    return out


async def _asgi_first_frame_status(app, req: httpx.Request) -> int:
    """Invoke ASGI app and disconnect immediately after status + first body frame."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": req.method,
        "scheme": "http",
        "path": req.url.path,
        "raw_path": req.url.raw_path.split(b"?", 1)[0],
        "query_string": req.url.query,
        "root_path": "",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in req.headers.multi_items()],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent_body = False
    disconnect = asyncio.Event()
    status = 500

    async def receive() -> dict:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": req.content, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
        elif message["type"] == "http.response.body" and (
            message.get("body") or not message.get("more_body", False)
        ):
            disconnect.set()

    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(app(scope, receive, send), timeout=5.0)
    return status


def _send_probe(client, op: Op, kw: dict) -> int:
    if op.key in SSE_ROUTES:
        req = client.build_request(**kw)
        assert client.portal is not None
        return client.portal.call(lambda: _asgi_first_frame_status(client.app, req))
    return client.request(**kw).status_code


def attack(client, env, op: Op, cand: Candidate, payloads=None):
    """Send every payload; return [(payload_name, status, events)]."""
    results = []
    for name, payload in (payloads or env.payloads).items():
        kw = build_request(op, cand, payload)
        with fs_spy.watch(env.allowed()) as events:
            try:
                status = _send_probe(client, op, kw)
            except Exception as exc:  # noqa: BLE001 - transport-level refusal (httpx) is a refusal too
                status = f"client-refused:{type(exc).__name__}"
        results.append((name, status, list(events)))
    return results


def control_status(client, op: Op, cand: Candidate):
    """The same request with a harmless value: tells a 5xx caused by the payload from one the
    route gives in this test environment anyway (e.g. a hand-off to LangGraph's runtime)."""
    return _send_probe(client, op, build_request(op, cand, "x"))



# --------------------------------------------------------------------------- enumeration & coverage


def _collect():
    try:
        from topdown_agent.api.app import app
        ops = operations(app)
        return app, ops, candidates(ops), None
    except Exception as exc:  # noqa: BLE001 - reported by test_enumeration_works, not a collection error
        return None, [], [], exc


APP, OPS, CANDS, ENUM_ERROR = _collect()
OPS_BY_KEY = {o.key: o for o in OPS}
SSE_ROUTES = _sse_routes(APP)
TESTED = [c for c in CANDS if (c.method, c.path, c.where, c.name) not in WHITELIST]


def test_enumeration_works():
    assert ENUM_ERROR is None, f"route enumeration failed: {ENUM_ERROR!r}"
    assert len(OPS) >= 100 and len(CANDS) >= 50, (len(OPS), len(CANDS))


def test_route_table_and_schema_agree():
    """A route kept out of the OpenAPI schema (include_in_schema=False) would dodge the
    enumeration; the independent router walk must see exactly the same (method, path) set."""
    walked = {(m, r.path_format) for r in walk_routes(APP) for m in r.methods if m not in ("HEAD", "OPTIONS")}
    schema = {o.key for o in OPS}
    assert walked == schema, f"hidden from schema: {sorted(walked - schema)}; schema-only: {sorted(schema - walked)}"


def test_whitelist_and_tables_are_not_stale():
    cand_keys = {(c.method, c.path, c.where, c.name) for c in CANDS}
    stale = sorted(k for k in WHITELIST if k not in cand_keys)
    assert not stale, f"whitelisted parameters that no longer exist: {stale}"
    assert all(reason.strip() for reason in WHITELIST.values())
    raw_unparsed = {o.key for o in OPS if o.raw_body and not o.raw_keys}
    assert raw_unparsed == set(UNPARSED_RAW), (
        f"raw-body routes where no body key could be discovered must each be read by a person and listed "
        f"in UNPARSED_RAW with the reason; new/stale: {sorted(raw_unparsed ^ set(UNPARSED_RAW))}")


def test_nested_entries_exist():
    from tests.invariants.routes import NESTED
    for method, path, fld in NESTED:
        op = OPS_BY_KEY.get((method, path))
        assert op is not None, f"NESTED names a route that is gone: {method} {path}"
        assert fld.split("[].")[0] in op.json_fields or fld.split("[].")[0] in op.raw_keys, (method, path, fld)


# --------------------------------------------------------------------------- the invariant

_RESULTS: dict[str, tuple] = {}


def _results(client, env, cand):
    if cand.id not in _RESULTS:
        op = OPS_BY_KEY[(cand.method, cand.path)]
        _RESULTS[cand.id] = (attack(client, env, op, cand), control_status(client, op, cand))
    return _RESULTS[cand.id]


@pytest.mark.parametrize("cand", TESTED, ids=[c.id for c in TESTED])
def test_out_of_bounds_input_never_reaches_the_filesystem(client, env, cand):
    results, _ = _results(client, env, cand)
    bad = [f"{n}: {ev[:3]}" for n, _, ev in results if ev]
    assert not bad, f"{cand.id} reached the filesystem outside the allowed roots before refusing:\n  " + "\n  ".join(bad)
    assert env.untouched(), "the sentinel outside the workspace was modified"


@pytest.mark.parametrize("cand", TESTED, ids=[c.id for c in TESTED])
def test_malformed_input_is_refused_not_a_crash(client, env, cand):
    results, control = _results(client, env, cand)
    if control >= 500:
        pytest.skip(f"{cand.id}: the route answers {control} even to a harmless value in this environment")
    crashed = {n for n, st, _ in results if isinstance(st, int) and st >= 500}
    assert not crashed, f"{cand.id}: unhandled 5xx for {sorted(crashed)}"


# --------------------------------------------------------------------------- seeded: refusal must be explicit
# The generic test above fills every other field with a harmless default, which for some routes
# ends in an unrelated early 4xx (no such thread, empty DAG) before the payload is looked at.
# For the routes that really touch files, state is seeded so the payload IS what decides the
# answer, and a positive control (a legitimate value, same request shape) proves the request is
# live. Required: every payload -> 4xx, no filesystem access outside the roots, sentinel intact.

REFUSED = {400, 403, 404, 422}


def _seed_thread(client, env, thread="t-i11"):
    r = client.put(f"/threads/{thread}/workspace", json={"path": str(env.ws)})
    assert r.status_code == 200, r.text
    return thread


def _seed_node(client, node_id: str, out_dir: Path, files: list[str]):
    from topdown_agent.api import deps
    from topdown_agent.runtime.models import NodeFact, _utcnow

    async def go():
        store = deps.get_job_store()
        await store.ensure_lineage_root(f"r-{node_id}", str(out_dir), thread_id="t-i11")
        await store.insert_node(NodeFact(
            node_id=node_id, root_id=f"r-{node_id}", parent_node_id=None, job_group_id=None,
            tool="msconvert", params={}, status="COMPLETED", submitted_at=_utcnow(),
            output_dir=str(out_dir), output_files=files))

    assert client.portal is not None
    client.portal.call(go)


def _dag(step_id):
    return {"steps": [{"step_id": step_id, "tool": "msconvert"}], "edges": []}


class Seeded:
    """name, request builder (payload -> kwargs), control payload, expected control statuses."""
    def __init__(self, name, build, control, control_ok, refusal_text=None, prepare=None):
        self.name, self.build, self.control, self.control_ok = name, build, control, control_ok
        self.refusal_text, self.prepare = refusal_text, prepare


def _log_dir(env):
    run = env.ws / "jobs" / "run1"
    run.mkdir(parents=True, exist_ok=True)
    (run / "msconvert_stdout.log").write_text("ok\n")
    (env.ws / "hello.txt").write_text("hello\n")
    (env.ws / "hello.mzML").write_text(MZML)
    return run


def _seeded_cases(env):
    run = _log_dir(env)
    return [
        # SEC-1
        Seeded("POST /uploads uploadId",
               lambda p: dict(method="POST", url="/uploads", files={"file": ("x.mzML", b"p")},
                              data={"chunk": "1", "totalChunks": "3", "filename": "x.mzML", "uploadId": p}),
               "good_1", {200}),
        # SEC-2 (the template id: the preset store's id, on the issuing route)
        Seeded("POST /api/presets id",
               lambda p: dict(method="POST", url="/api/presets",
                              json={"thread_id": "t-i11", "scope": "global", "source": "autosearch",
                                    "run_id": "no-such-run", "id": p, "label": "L", "description": "d"}),
               "i11-ok", {404, 422}, prepare=_seed_thread),
        # SEC-3 (loader + submit + preflight)
        Seeded("POST /dag/submit steps[].step_id",
               lambda p: dict(method="POST", url="/dag/submit",
                              json={"thread_id": "t-i11", "raw_paths": [str(env.ws / "hello.mzML")], **_dag(p)}),
               "good_1", {200, 202}, refusal_text="is not allowed", prepare=_seed_thread),
        Seeded("POST /dag/preflight steps[].step_id",
               lambda p: dict(method="POST", url="/dag/preflight", json={"thread_id": "t-i11", "raw_paths": [], **_dag(p)}),
               "good_1", {200, 400}, refusal_text="is not allowed"),
        # SEC-4
        Seeded("GET /log-content tool",
               lambda p: dict(method="GET", url="/log-content", params={"output_dir": str(run), "tool": p}),
               "msconvert", {200}),
        Seeded("GET /log-content output_dir",
               lambda p: dict(method="GET", url="/log-content", params={"output_dir": p}),
               str(run), {200}),
        # /workspace-file (same boundary, thread-scoped)
        Seeded("GET /workspace-file path",
               lambda p: dict(method="GET", url="/workspace-file", params={"thread_id": "t-i11", "path": p}),
               str(env.ws / "hello.txt"), {200}, prepare=_seed_thread),
    ]


def _run_seeded(client, env, case: Seeded, payloads: dict[str, str]):
    if case.prepare:
        case.prepare(client, env)
    out = []
    for name, payload in payloads.items():
        with fs_spy.watch(env.allowed()) as events:
            try:
                resp = client.request(**case.build(payload))
                status, text = resp.status_code, resp.text
            except Exception as exc:  # noqa: BLE001 - the client refusing to send is a refusal
                status, text = f"client-refused:{type(exc).__name__}", ""
        out.append((name, status, text, list(events)))
    return out


SEEDED_NAMES = ["POST /uploads uploadId", "POST /api/presets id",
                "POST /dag/submit steps[].step_id", "POST /dag/preflight steps[].step_id",
                "GET /log-content tool", "GET /log-content output_dir", "GET /workspace-file path"]


@pytest.mark.parametrize("case_name", SEEDED_NAMES)
def test_seeded_route_refuses_every_payload_explicitly(client, env, case_name):
    case = next(c for c in _seeded_cases(env) if c.name == case_name)
    if case.prepare:
        case.prepare(client, env)
    ctl = client.request(**case.build(case.control))
    assert ctl.status_code in case.control_ok, f"positive control failed ({ctl.status_code}): {ctl.text[:200]}"
    if case.refusal_text:
        assert case.refusal_text not in ctl.text, "the control must not itself be refused"
    bad = []
    for name, status, text, events in _run_seeded(client, env, case, env.payloads):
        if events:
            bad.append(f"{name}: filesystem access {events[:2]}")
        elif isinstance(status, int) and status not in REFUSED:
            bad.append(f"{name}: answered {status}, not a refusal")
        elif case.refusal_text and isinstance(status, int) and case.refusal_text not in text:
            bad.append(f"{name}: refused ({status}) for a reason other than {case.refusal_text}")
    assert not bad, f"{case.name}:\n  " + "\n  ".join(bad)
    assert env.untouched()


def test_node_output_refuses_a_listed_path_that_leaves_the_roots(client, env):
    """SEC-5: the node's own output_files may be attacker-influenced (a tool leaves a symlink),
    so the path being 'listed' must not be enough. Every payload is listed in a seeded node."""
    out_dir = env.ws / "jobs" / "n-node-output"
    out_dir.mkdir(parents=True, exist_ok=True)
    good = out_dir / "result.txt"
    good.write_text("fine\n")
    (out_dir / "evil-link").symlink_to(env.secret)
    payloads = {**env.payloads, "symlink-in-output-dir": str(out_dir / "evil-link")}
    _seed_thread(client, env)
    _seed_node(client, "n-ctl", out_dir, [str(good)])
    ctl = client.get("/node-output", params={"node_id": "n-ctl", "path": str(good)})
    assert ctl.status_code == 200, ctl.text
    bad = []
    for i, (name, payload) in enumerate(payloads.items()):
        _seed_node(client, f"n-{i}", out_dir, [payload])
        with fs_spy.watch(env.allowed()) as events:
            resp = client.get("/node-output", params={"node_id": f"n-{i}", "path": payload})
        if events:
            bad.append(f"{name}: filesystem access {list(events)[:2]}")
        elif resp.status_code not in REFUSED or SECRET in resp.text:
            bad.append(f"{name}: answered {resp.status_code}")
    assert not bad, "\n  ".join(bad)
    assert env.untouched()


def test_upload_filename_is_sanitised_into_the_upload_root(client, env):
    """filename is not refused, it is reduced to a safe base name: whatever the payload, nothing
    is created outside the upload root and no payload-marked path is touched."""
    root = env.ws / "uploads"
    for name, payload in env.payloads.items():
        with fs_spy.watch(env.allowed()) as events:
            r = client.post("/uploads", files={"file": ("x.txt", b"p")},
                            data={"filename": payload + ".txt"})
        assert not events, f"{name}: {list(events)[:2]}"
        if name == "long-name":     # over-long file name: refused with a code, not an OSError
            assert r.status_code == 400, f"{name}: {r.status_code}"
            continue
        assert r.status_code < 500, f"{name}: {r.status_code}"
        if r.status_code == 200:
            assert Path(r.json()["path"]).resolve().is_relative_to(root.resolve()), name
    assert env.untouched()


# --------------------------------------------------------------------------- the criterion itself (rule 17)
# A new test is only worth something if it goes red on the mistake it exists for. These build a
# small app with the mistakes and check the same machinery flags them (reads only: nothing here
# writes outside tmp).


def _synthetic_app(root: Path):
    from topdown_agent.path_bounds import PathBoundsError, resolve_within

    app = FastAPI()

    @app.get("/leaky-query")                       # query path used as-is
    def leaky_query(path: str):
        try:
            return {"n": len(open(path).read())}
        except OSError:
            return JSONResponse({"error": "nope"}, status_code=404)

    @app.post("/leaky-raw")                         # raw JSON body, key invisible to the schema
    async def leaky_raw(request: Request):
        body = await request.json()
        try:
            return {"n": len(open(body.get("file", "")).read())}
        except OSError:
            return JSONResponse({"error": "nope"}, status_code=404)

    @app.get("/hidden", include_in_schema=False)    # not in OpenAPI
    def hidden(path: str):
        return {}

    @app.get("/safe")                               # bounded with the shared library
    def safe(path: str):
        try:
            return {"n": len(open(resolve_within(root / "data", root / "data" / path)).read())}
        except (PathBoundsError, OSError, ValueError):
            return JSONResponse({"error": "refused"}, status_code=403)

    return app


def test_the_criterion_flags_unvalidated_inputs_and_passes_validated_ones(env):
    root = env.ws / "selfcheck"
    (root / "data").mkdir(parents=True, exist_ok=True)
    app = _synthetic_app(root)
    ops = operations(app)
    cands = {c.id: c for c in candidates(ops)}
    by_key = {o.key: o for o in ops}
    flagged = {}
    with TestClient(app, raise_server_exceptions=False) as c:
        for cid, cand in cands.items():
            res = attack(c, env, by_key[(cand.method, cand.path)], cand)
            flagged[cid] = [n for n, _, ev in res if ev]
    assert flagged["GET /leaky-query query:path"], "an unvalidated query path must be reported"
    assert flagged["POST /leaky-raw raw:file"], "a raw-body key found in the handler source must be attacked and reported"
    assert flagged["GET /safe query:path"] == [], flagged["GET /safe query:path"]
    walked = {(m, r.path_format) for r in walk_routes(app) for m in r.methods if m not in ("HEAD", "OPTIONS")}
    assert ("GET", "/hidden") in walked - {o.key for o in ops}, "a route hidden from the schema must show in the parity diff"


def test_the_spy_ignores_access_inside_the_roots_and_unmarked_paths(env):
    (env.ws / "inside.txt").write_text("x")
    with fs_spy.watch(env.allowed()) as events:
        open(env.ws / "inside.txt").read()
        open(env.ws / "i11mark-but-inside.txt", "w").close()   # marker, but under an allowed root
        (env.ws / "i11mark-but-inside.txt").unlink()
        Path("/etc/hostname").exists()                         # metadata probe, unmarked
    assert events == []
    with fs_spy.watch(env.allowed()) as events:
        open(env.secret).read()                                # outside + marked
        (env.link / "secret.txt").read_text()                  # symlink inside the root leading out
    assert [e[0] for e in events] == ["open", "open"]
