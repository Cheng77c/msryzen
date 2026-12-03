"""Tool management API: switch tools on and off, register and delete user packs.

Tool management design §2.4 — the frontend is built against the same contract,
so field names, status codes and the Chinese messages are asserted verbatim.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from tests import _trust_doubles
from tests._links import symlink_or_skip
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.api.deps import clear_job_manager, get_job_manager, get_thread_store
from topdown_agent.service import tool_settings
from topdown_agent.service.service import ToolService

# A program that exists here. Windows has no /bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"

PACK = {
    "schema_version": 1,
    "name": "user-demo",
    "version": "0.1",
    "label": "User Demo",
    "summary": "a declarative demo pack",
    "family": ["utility"],
    "default_binary": _TRUE,
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pack's program exists and is confirmed, as on a user's Windows machine
    (§5.1 rule 1; tests/_trust_doubles.py). The matrix itself stays on there."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _TRUE)


def _src(tmp_path: Path, name: str = "user-demo", *, files: dict[str, str] | None = None,
         example: dict | None = None) -> Path:
    d = tmp_path / "picked" / name
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump({**PACK, "name": name}, sort_keys=False))
    for rel, text in (files or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    if example is not None:
        (d / "example").mkdir()
        (d / "example" / "input.fasta").write_text(">p\nPEPTIDE\n")
        (d / "example" / "example.yaml").write_text(yaml.safe_dump(example))
    return d


def _installed(tmp_path: Path) -> list[str]:
    packs = tmp_path / ".msryzen/state/registry" / "toolpacks"
    return sorted(os.listdir(packs)) if packs.is_dir() else []


def _tools(api_client: TestClient, **params) -> dict[str, dict]:
    return {t["name"]: t for t in api_client.get("/api/tools", params=params).json()["tools"]}


# ── PUT /api/tools/{name}/enabled ────────────────────────────────────────────

def test_switching_a_tool_off_keeps_it_listed_as_disabled(api_client: TestClient) -> None:
    before = api_client.get("/api/tools").json()
    assert all(t["enabled"] is True for t in before["tools"])

    resp = api_client.put("/api/tools/msbooster/enabled", json={"enabled": False})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"name", "enabled", "rev"}
    assert body["name"] == "msbooster" and body["enabled"] is False

    after = api_client.get("/api/tools").json()
    assert body["rev"] == after["rev"] != before["rev"]
    assert _tools(api_client)["msbooster"]["enabled"] is False
    detail = api_client.get("/api/tools/msbooster")
    assert detail.status_code == 200 and detail.json()["enabled"] is False

    back = api_client.put("/api/tools/msbooster/enabled", json={"enabled": True}).json()
    assert back["enabled"] is True and _tools(api_client)["msbooster"]["enabled"] is True


def test_switching_an_unknown_tool_is_404(api_client: TestClient) -> None:
    assert api_client.put("/api/tools/no-such-tool/enabled", json={"enabled": False}).status_code == 404


def test_a_workspace_tool_is_not_under_global_management(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump({**PACK, "name": "ws-demo"}, sort_keys=False))

    async def _seed() -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace("t-ws", str(ws))

    api_client.portal.call(_seed)
    resp = api_client.put("/api/tools/ws-demo/enabled", params={"thread_id": "t-ws"},
                          json={"enabled": False})
    assert resp.status_code == 400
    assert resp.json()["detail"] == "项目里的工具不在全局管理范围"


def test_concurrent_switches_lose_no_write(api_client: TestClient) -> None:
    """Acceptance 7, through the API."""
    names = ["msbooster", "sage", "toppic", "topfd", "percolator", "decoy-database"]
    with ThreadPoolExecutor(len(names)) as pool:
        codes = list(pool.map(
            lambda n: api_client.put(f"/api/tools/{n}/enabled", json={"enabled": False}).status_code,
            names))
    assert codes == [200] * len(names)
    assert tool_settings.read_disabled() == set(names)
    listed = _tools(api_client)
    assert all(listed[n]["enabled"] is False for n in names)


# ── POST /api/tools/packs/inspect ───────────────────────────────────────────

def test_inspect_reports_a_pack_without_copying_it(api_client: TestClient, tmp_path: Path) -> None:
    src = _src(tmp_path, example={"inputs": ["input.fasta"], "params": {}})
    resp = api_client.post("/api/tools/packs/inspect", json={"path": str(src)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True and body["errors"] == []
    assert (body["name"], body["label"], body["version"], body["summary"], body["family"]) == (
        "user-demo", "User Demo", "0.1", "a declarative demo pack", ["utility"])
    assert body["params_count"] == 1
    assert body["inputs"][0]["role"] == "database"
    assert body["outputs"] == [{"pattern": "*_out.fasta"}]
    # `verified` travels with the boolean (D116): "not installed" and "the
    # check could not see the program" are different answers and a caller
    # that reads only `available` must still get the conservative one. True
    # here because the check did look and the program is there.
    assert body["availability"] == {"available": True, "verified": True, "reasons": []}
    assert body["has_example"] is True and body["size_bytes"] > 0
    assert _installed(tmp_path) == []


@pytest.mark.parametrize("case", ["not-a-dir", "no-manifest", "hooks", "symlink", "clash", "bad-manifest"])
def test_inspect_lists_what_is_wrong(api_client: TestClient, tmp_path: Path, case: str) -> None:
    if case == "not-a-dir":
        path = tmp_path / "nothing-here"
    elif case == "no-manifest":
        path = tmp_path / "empty"
        path.mkdir()
    elif case == "hooks":
        path = _src(tmp_path, files={"hooks.py": "raise SystemExit"})
    elif case == "symlink":
        path = _src(tmp_path)
        symlink_or_skip(path / "outside", "/etc/hostname")
    elif case == "clash":
        path = _src(tmp_path, "toppic")
    else:
        path = _src(tmp_path)
        write_tool_yaml(path, yaml.safe_dump({**PACK, "bogus": 1}))
    body = api_client.post("/api/tools/packs/inspect", json={"path": str(path)}).json()
    assert body["ok"] is False and len(body["errors"]) == 1, body["errors"]
    assert _installed(tmp_path) == []


# ── POST /api/tools/packs ───────────────────────────────────────────────────

def test_a_declarative_pack_registers_and_is_listed_as_user(api_client: TestClient, tmp_path: Path) -> None:
    """Acceptance 4, the success half."""
    rev = api_client.get("/api/tools").json()["rev"]
    resp = api_client.post("/api/tools/packs", json={"path": str(_src(tmp_path)), "smoke": False})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["tool"]["name"] == "user-demo"
    assert body["tool"]["origin"] == "user" and body["tool"]["enabled"] is True
    assert body["smoke"]["ran"] is False
    listed = api_client.get("/api/tools").json()
    assert listed["rev"] != rev
    assert _tools(api_client)["user-demo"]["origin"] == "user"
    assert _installed(tmp_path) == ["user-demo"]


@pytest.mark.parametrize("case,status", [("hooks", 400), ("symlink", 400), ("clash", 409)])
def test_a_refused_pack_leaves_nothing_behind(api_client: TestClient, tmp_path: Path,
                                              case: str, status: int) -> None:
    """Acceptance 4, the refusal half: hooks.py / symlink / same name as toppic."""
    if case == "hooks":
        src = _src(tmp_path, files={"hooks.py": "raise SystemExit"})
    elif case == "symlink":
        src = _src(tmp_path)
        symlink_or_skip(src / "outside", "/etc/hostname")
    else:
        src = _src(tmp_path, "toppic")
    resp = api_client.post("/api/tools/packs", json={"path": str(src), "smoke": False})
    assert resp.status_code == status, resp.text
    assert resp.json()["errors"]
    assert _installed(tmp_path) == []


def test_registering_the_same_name_twice_is_409(api_client: TestClient, tmp_path: Path) -> None:
    src = _src(tmp_path)
    assert api_client.post("/api/tools/packs", json={"path": str(src)}).status_code == 201
    assert api_client.post("/api/tools/packs", json={"path": str(src)}).status_code == 409
    assert _installed(tmp_path) == ["user-demo"]


def test_a_failing_example_is_422_and_nothing_is_registered(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance 5: the example is run for real, before anything is copied."""
    monkeypatch.setattr(get_job_manager(), "_service", ToolService())
    src = _src(tmp_path, example={"inputs": ["input.fasta"], "params": {"threads": "many"}})
    resp = api_client.post("/api/tools/packs", json={"path": str(src), "smoke": True})
    assert resp.status_code == 422, resp.text
    smoke = resp.json()["smoke"]
    assert smoke["ok"] is False and smoke["reasons"]
    assert _installed(tmp_path) == []
    assert "user-demo" not in _tools(api_client)


def test_a_passing_example_is_reported_as_run(api_client: TestClient, tmp_path: Path) -> None:
    src = _src(tmp_path, example={"inputs": ["input.fasta"], "params": {}})
    resp = api_client.post("/api/tools/packs", json={"path": str(src), "smoke": True})
    assert resp.status_code == 201, resp.text
    # `facts` carries what the run produced (D79): this stand-in service claims
    # no output file, so the product list is empty rather than absent.
    smoke = resp.json()["smoke"]
    new_files = smoke["facts"].pop("example_new_files")
    modified_files = smoke["facts"].pop("example_modified_files")
    assert new_files == [] and modified_files == []
    assert smoke == {"ran": True, "ok": True, "reasons": [], "facts": {"products": []}}
    call = get_job_manager()._service.calls[-1]
    assert call["tool"] == "user-demo"


def test_without_an_execution_service_the_smoke_run_is_skipped_with_a_reason(
        api_client: TestClient, tmp_path: Path) -> None:
    clear_job_manager()
    src = _src(tmp_path, example={"inputs": ["input.fasta"], "params": {}})
    resp = api_client.post("/api/tools/packs", json={"path": str(src), "smoke": True})
    assert resp.status_code == 201, resp.text
    smoke = resp.json()["smoke"]
    assert smoke["ran"] is False and smoke["reasons"]


def test_the_register_responses_keep_their_shapes(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The endpoint now calls user_packs.register, which the agent's tool shares;
    the status codes and bodies the settings page reads stay exactly as they were."""
    ok = api_client.post("/api/tools/packs", json={"path": str(_src(tmp_path)), "smoke": True})
    assert ok.status_code == 201 and set(ok.json()) == {"tool", "smoke"}
    # `ok` is None because no example ran: there is no verdict, and that is not
    # a failure. It used to be True, which made "verified good" and "never
    # tried" the same value — a pack with no example/example.yaml registered on
    # the strength of a check that never executed. Read `ran` to tell whether
    # it was tried (the settings page branches on exactly that); `ok` is False
    # only for an example that ran and failed, asserted at the end of this test.
    assert ok.json()["smoke"] == {"ran": False, "ok": None, "reasons": ["No example provided; example run skipped"]}
    assert set(ok.json()["tool"]) >= {"name", "label", "summary", "family", "version", "origin",
                                      "available", "unavailable_reason", "multi_parent",
                                      "inputs", "outputs", "enabled"}

    taken = api_client.post("/api/tools/packs", json={"path": str(tmp_path / "picked" / "user-demo")})
    assert taken.status_code == 409 and taken.json() == {"errors": ["与已有工具「user-demo」重名"]}

    bad = api_client.post("/api/tools/packs", json={
        "path": str(_src(tmp_path, "bad-demo", files={"hooks.py": "raise SystemExit"}))})
    assert bad.status_code == 400 and set(bad.json()) == {"errors"} and len(bad.json()["errors"]) == 1

    monkeypatch.setattr(get_job_manager(), "_service", ToolService())
    failing = api_client.post("/api/tools/packs", json={"path": str(_src(
        tmp_path, "fail-demo", example={"inputs": ["input.fasta"], "params": {"threads": "many"}})),
        "smoke": True})
    assert failing.status_code == 422 and set(failing.json()) == {"smoke"}
    assert set(failing.json()["smoke"]) == {"ran", "ok", "reasons", "facts"}
    assert failing.json()["smoke"]["ran"] is True and failing.json()["smoke"]["ok"] is False


# ── DELETE /api/tools/packs/{name} ──────────────────────────────────────────

def test_a_builtin_tool_cannot_be_deleted(api_client: TestClient) -> None:
    """Acceptance 6."""
    resp = api_client.delete("/api/tools/packs/toppic")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "内置工具只能停用，不能删除"
    assert api_client.delete("/api/tools/packs/no-such-pack").status_code == 404


def test_deleting_a_user_pack_removes_it_and_its_switch(api_client: TestClient, tmp_path: Path) -> None:
    """Acceptance 6."""
    assert api_client.post("/api/tools/packs", json={"path": str(_src(tmp_path))}).status_code == 201
    assert api_client.put("/api/tools/user-demo/enabled", json={"enabled": False}).status_code == 200
    assert "user-demo" in tool_settings.read_disabled()

    resp = api_client.delete("/api/tools/packs/user-demo")
    assert resp.status_code == 204
    assert "user-demo" not in _tools(api_client)
    assert "user-demo" not in tool_settings.read_disabled()
    assert _installed(tmp_path) == []
    assert api_client.delete("/api/tools/packs/user-demo").status_code == 404


def test_a_user_pack_that_failed_to_load_is_listed_and_can_be_deleted(
    api_client: TestClient, tmp_path: Path,
) -> None:
    """A broken pack has no spec, so it is in no palette and no tool list — the
    only place it can still be reached is the invalid list in settings."""
    broken = tmp_path / ".msryzen/state/registry" / "toolpacks" / "broken-demo"
    broken.mkdir(parents=True)
    write_tool_yaml(broken, yaml.safe_dump({**PACK, "name": "broken-demo",
                                                         "bogus": 1}, sort_keys=False))

    invalid = api_client.get("/api/tools").json()["invalid"]
    assert [p["name"] for p in invalid] == ["broken-demo"]
    assert "unknown keys" in invalid[0]["reason"]
    assert invalid[0]["origin"] == "user"

    assert api_client.delete("/api/tools/packs/broken-demo").status_code == 204
    assert api_client.get("/api/tools").json()["invalid"] == []
    assert _installed(tmp_path) == []


def test_a_browser_on_another_port_may_send_the_switch(api_client: TestClient) -> None:
    """The UI (another port) PUTs the switch straight to the backend. With PUT
    missing from the CORS preflight the browser blocks the request before it
    leaves, while every server-side test still passes — the preview stack
    showed 「停用失败：Failed to fetch」 and the tool stayed enabled."""
    resp = api_client.options(
        "/api/tools/msbooster/enabled",
        headers={
            "Origin": "http://127.0.0.1:50072",
            "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert resp.status_code == 200
    assert "PUT" in resp.headers["access-control-allow-methods"]


# ── 失败包的来源按真实位置报，删除认得出来（B5）──────────────────────────────


def _workspace_draft(tmp_path: Path, name: str, thread_id: str,
                     api_client: TestClient, *, broken: bool = True) -> Path:
    """工作区里放一个（默认坏掉的）同名草稿，并把线程指向这个工作区。"""
    ws = tmp_path / "ws"
    d = ws / ".msryzen" / "toolpacks" / name
    d.mkdir(parents=True)
    data = {**PACK, "name": name}
    if broken:
        data["bogus"] = 1
    write_tool_yaml(d, yaml.safe_dump(data, sort_keys=False))

    async def _seed() -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace(thread_id, str(ws))

    api_client.portal.call(_seed)
    return d


def test_a_workspace_draft_is_not_reported_as_a_user_pack(
    api_client: TestClient, tmp_path: Path,
) -> None:
    """来源从前是按"用户目录下有没有同名目录"猜的：注册过 X 之后，工作区里
    同名的坏草稿因为重名而加载失败，恰好有同名用户目录，于是被标成 user——
    设置页给它画了删除按钮，点下去删掉的是正式注册的那份。"""
    assert api_client.post("/api/tools/packs",
                           json={"path": str(_src(tmp_path))}).status_code == 201
    _workspace_draft(tmp_path, "user-demo", "t-draft", api_client)

    body = api_client.get("/api/tools", params={"thread_id": "t-draft"}).json()
    rows = {p["name"]: p for p in body["invalid"]}

    assert rows["user-demo"]["origin"] == "workspace"
    assert Path(rows["user-demo"]["path"]).parts[-4:] == ("ws", ".msryzen", "toolpacks", "user-demo")
    assert "user-demo" in _tools(api_client, thread_id="t-draft"), "注册的那份还在"
    assert _installed(tmp_path) == ["user-demo"]


def test_deleting_a_workspace_row_does_not_touch_the_registered_pack(
    api_client: TestClient, tmp_path: Path,
) -> None:
    assert api_client.post("/api/tools/packs",
                           json={"path": str(_src(tmp_path))}).status_code == 201
    _workspace_draft(tmp_path, "user-demo", "t-draft", api_client)

    resp = api_client.delete("/api/tools/packs/user-demo", params={"origin": "workspace"})

    assert resp.status_code == 400
    assert resp.json()["detail"] == "项目里的工具包不在设置的删除范围"
    assert _installed(tmp_path) == ["user-demo"]


def test_deleting_a_broken_user_pack_still_works(
    api_client: TestClient, tmp_path: Path,
) -> None:
    broken = tmp_path / ".msryzen/state/registry" / "toolpacks" / "broken-demo"
    broken.mkdir(parents=True)
    write_tool_yaml(broken, yaml.safe_dump({**PACK, "name": "broken-demo", "bogus": 1}, sort_keys=False))

    assert api_client.delete("/api/tools/packs/broken-demo",
                             params={"origin": "user"}).status_code == 204
    assert _installed(tmp_path) == []
