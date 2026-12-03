"""/workspace-file —— 「文件」标签页的预览端点。

The resolved path must be under the thread's own workspace root, or under one of the
data directories the user added for that workspace. Another thread's workspace, a
traversal and a link that leads out are refused.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from tests._links import symlink_or_skip
from topdown_agent.workspace.paths import PathContext, RootRef


def _thread_with_workspace(client: TestClient, tid: str, ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    r = client.put(f"/threads/{tid}/workspace", json={"path": str(ws)})
    assert r.status_code == 200


def test_a_file_in_the_thread_workspace_is_previewable(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-1"
    _thread_with_workspace(api_client, "t1", ws)
    target = ws / "results" / "psm.tsv"
    target.parent.mkdir()
    target.write_text("a\tb\n1\t2\n", encoding="utf-8")

    r = api_client.get(
        "/workspace-file", params={"thread_id": "t1", "path": str(target)},
    )

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["text"] == "a\tb\n1\t2"
    assert body["bytes"] == target.stat().st_size
    assert body["truncated"] is False


def test_only_the_first_n_lines_come_back_and_truncation_is_reported(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-2"
    _thread_with_workspace(api_client, "t2", ws)
    target = ws / "big.txt"
    target.write_text("\n".join(str(i) for i in range(50)), encoding="utf-8")

    r = api_client.get(
        "/workspace-file",
        params={"thread_id": "t2", "path": str(target), "lines": 5},
    )

    assert r.status_code == 200
    assert r.json()["text"].splitlines() == ["0", "1", "2", "3", "4"]
    assert r.json()["truncated"] is True


def test_another_threads_workspace_is_refused(
    api_client: TestClient, tmp_path: Path,
) -> None:
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    _thread_with_workspace(api_client, "t3", mine)
    theirs.mkdir()
    secret = theirs / "secret.txt"
    secret.write_text("not yours", encoding="utf-8")

    r = api_client.get(
        "/workspace-file", params={"thread_id": "t3", "path": str(secret)},
    )

    assert r.status_code == 403


def test_a_traversal_out_of_the_workspace_is_refused(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-4"
    _thread_with_workspace(api_client, "t4", ws)
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")

    r = api_client.get(
        "/workspace-file",
        params={"thread_id": "t4", "path": str(ws / ".." / "outside.txt")},
    )

    assert r.status_code == 403


def test_a_symlink_pointing_outside_the_workspace_is_refused(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-5"
    _thread_with_workspace(api_client, "t5", ws)
    outside = tmp_path / "outside-5.txt"
    outside.write_text("secret", encoding="utf-8")
    link = ws / "link.txt"
    symlink_or_skip(link, outside)

    r = api_client.get(
        "/workspace-file", params={"thread_id": "t5", "path": str(link)},
    )

    assert r.status_code == 403


def test_a_file_in_a_data_directory_outside_the_workspace_is_allowed(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    ws = tmp_path / "ws-6"
    _thread_with_workspace(api_client, "t6", ws)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws))
    fasta = tmp_path / "db" / "human.fasta"
    fasta.parent.mkdir()
    fasta.write_text(">sp|P1|X\nMKV\n", encoding="utf-8")
    assert api_client.post(
        "/threads/t6/data-roots", json={"paths": [str(fasta)]},
    ).status_code == 201

    r = api_client.get(
        "/workspace-file", params={"thread_id": "t6", "path": str(fasta)},
    )

    assert r.status_code == 200
    assert r.json()["text"].startswith(">sp|P1|X")


def test_a_binary_file_is_refused_with_415(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-7"
    _thread_with_workspace(api_client, "t7", ws)
    blob = ws / "index.pepindex"
    blob.write_bytes(b"MZ\x00\x00\x90binary")

    r = api_client.get(
        "/workspace-file", params={"thread_id": "t7", "path": str(blob)},
    )

    assert r.status_code == 415


def test_a_missing_file_is_404_and_a_directory_is_not_a_file(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-8"
    _thread_with_workspace(api_client, "t8", ws)
    (ws / "sub").mkdir()

    missing = api_client.get(
        "/workspace-file", params={"thread_id": "t8", "path": str(ws / "nope")},
    )
    directory = api_client.get(
        "/workspace-file", params={"thread_id": "t8", "path": str(ws / "sub")},
    )

    assert missing.status_code == 404
    assert directory.status_code == 404


def test_an_out_of_range_line_count_is_rejected(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-9"
    _thread_with_workspace(api_client, "t9", ws)
    target = ws / "a.txt"
    target.write_text("x", encoding="utf-8")

    for lines in (0, 501):
        r = api_client.get(
            "/workspace-file",
            params={"thread_id": "t9", "path": str(target), "lines": lines},
        )
        assert r.status_code == 400


# ── D107：thread_id 缺席时不再兜底到全局工作区 ────────────────────────────────
#
# 修之前：`thread_id` 为空时根目录兜底到 `$STUDIO_WORKSPACE`、暴露白名单同时变
# 成空集，于是「按线程限定」的两道闸一起失效，全局工作区下的任意文本文件（包括
# `memory_root()` 默认落脚的 `.memory/preferences.md`）都能经 HTTP 原文读出。
#
# 两条测试都成对写：同一个文件、同一条路径，只换 thread_id 这一个变量。判据必须
# 分得出阴阳——若两侧同样是 403，那只说明路径不可达，证明不了闸门按线程生效。


def test_an_empty_thread_id_is_refused_instead_of_reading_the_global_workspace(
    api_client: TestClient, tmp_path: Path,
) -> None:
    # api_client 把 STUDIO_WORKSPACE 设成 tmp_path；记忆默认就住在它下面。
    memory = tmp_path / ".memory" / "preferences.md"
    memory.parent.mkdir(parents=True)
    memory.write_text("用户偏好：提交前先跑测试。\n", encoding="utf-8")

    # 阴：没有线程，就没有「该线程的工作区」可言——拒绝，且正文一个字都不能漏。
    anonymous = api_client.get(
        "/workspace-file", params={"thread_id": "", "path": str(memory)},
    )

    assert anonymous.status_code == 400
    assert "用户偏好" not in anonymous.text

    # 阳：同一个文件，在把它纳入工作区的线程下照样读得出。
    _thread_with_workspace(api_client, "t-mem", tmp_path)
    owned = api_client.get(
        "/workspace-file", params={"thread_id": "t-mem", "path": str(memory)},
    )

    assert owned.status_code == 200
    assert "用户偏好" in owned.json()["text"]


def test_a_thread_without_a_workspace_gets_no_global_fallback(
    api_client: TestClient, tmp_path: Path,
) -> None:
    secret = tmp_path / "global-secret.txt"
    secret.write_text("全局工作区里的东西\n", encoding="utf-8")

    # A thread that never selected a workspace has no row (its PATCH is refused).
    assert api_client.patch(
        "/threads/t-nows", json={"panel_type": "top-down"},
    ).status_code == 409
    blind = api_client.get(
        "/workspace-file", params={"thread_id": "t-nows", "path": str(secret)},
    )

    assert blind.status_code == 403
    assert "全局工作区" not in blind.text

    # 阳：另一个线程选了这个目录当工作区，同一个文件就读得到。
    _thread_with_workspace(api_client, "t-ws", tmp_path)
    seeing = api_client.get(
        "/workspace-file", params={"thread_id": "t-ws", "path": str(secret)},
    )

    assert seeing.status_code == 200
    assert "全局工作区里的东西" in seeing.json()["text"]


def test_a_file_under_a_data_directory_is_previewable_but_not_its_escapes(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    """A data directory covers what is in it; a sibling that only shares the name prefix,
    and a link inside it that leads out, are not covered."""
    ws = tmp_path / "ws-d"
    _thread_with_workspace(api_client, "td", ws)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws))
    run_d = tmp_path / "data" / "x"
    run_d.mkdir(parents=True)
    (run_d / "analysis.tdf_note.txt").write_text("inside\n", encoding="utf-8")
    sibling = tmp_path / "data" / "x2"
    sibling.mkdir()
    (sibling / "n.txt").write_text("sibling\n", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret\n", encoding="utf-8")
    (run_d / "link.txt").symlink_to(secret)
    assert api_client.post("/threads/td/data-roots", json={"paths": [str(run_d)]}).status_code == 201

    def get(p: Path):
        return api_client.get("/workspace-file", params={"thread_id": "td", "path": str(p)})

    r = get(run_d / "analysis.tdf_note.txt")
    assert r.status_code == 200 and r.json()["text"].strip() == "inside"
    assert get(sibling / "n.txt").status_code == 403
    assert get(run_d / "link.txt").status_code == 403


def test_a_data_directory_replaced_by_a_link_does_not_grant_where_it_now_points(
    api_client: TestClient, tmp_path: Path,
) -> None:
    """The data directory is compared as stored, not re-resolved on every read."""
    ws = tmp_path / "ws-l"
    _thread_with_workspace(api_client, "tl", ws)
    run_d = tmp_path / "data" / "x"
    run_d.mkdir(parents=True)
    (run_d / "a.txt").write_text("a\n")
    home = tmp_path / "home"
    home.mkdir()
    (home / "secret.txt").write_text("secret\n")
    assert api_client.post("/threads/tl/data-roots", json={"paths": [str(run_d)]}).status_code == 201
    (run_d / "a.txt").unlink()
    run_d.rmdir()
    run_d.symlink_to(home, target_is_directory=True)

    r = api_client.get("/workspace-file", params={"thread_id": "tl", "path": str(run_d / "secret.txt")})
    assert r.status_code == 403


def test_adding_a_file_covers_its_directory_and_nothing_above_it(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    """A file added as data registers the directory that holds it; its parent stays closed."""
    ws = tmp_path / "ws-f"
    _thread_with_workspace(api_client, "tf", ws)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws))
    f = tmp_path / "data" / "inner" / "f.txt"
    f.parent.mkdir(parents=True)
    f.write_text("x")
    (f.parent / "beside.txt").write_text("beside\n")
    (tmp_path / "data" / "above.txt").write_text("secret\n")
    assert api_client.post("/threads/tf/data-roots", json={"paths": [str(f)]}).status_code == 201
    beside = api_client.get("/workspace-file", params={"thread_id": "tf", "path": str(f.parent / "beside.txt")})
    above = api_client.get("/workspace-file", params={"thread_id": "tf", "path": str(tmp_path / "data" / "above.txt")})
    assert beside.status_code == 200 and above.status_code == 403


def _swap_hook(monkeypatch, wf, swap):
    """Run ``swap`` once, between the name being resolved/authorized and the file being opened."""
    real_open = os.open
    done = []

    def hooked(path, flags, *a, **k):
        if not done:
            done.append(1)
            swap()
        return real_open(path, flags, *a, **k)
    monkeypatch.setattr(wf.os, "open", hooked)


def test_a_file_replaced_by_a_link_between_the_check_and_the_open_is_refused(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    """cx round 2: the last component is not followed when opening."""
    from topdown_agent.api import workspace_file as wf
    ws = tmp_path / "ws-s"
    _thread_with_workspace(api_client, "ts", ws)
    victim = ws / "v.txt"
    victim.write_text("authorized\n")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret\n")

    def swap():
        victim.unlink()
        victim.symlink_to(secret)
    _swap_hook(monkeypatch, wf, swap)
    r = api_client.get("/workspace-file", params={"thread_id": "ts", "path": str(victim)})
    assert r.status_code == 409 and "secret" not in r.text


def test_an_ancestor_replaced_by_a_link_between_the_check_and_the_open_is_refused(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    """The file itself stays a plain file, only a directory above it is swapped: authorization
    is made on the real path of what was opened, so it still fails."""
    from topdown_agent.api import workspace_file as wf
    ws = tmp_path / "ws-a"
    _thread_with_workspace(api_client, "ta", ws)
    sub = ws / "sub"
    sub.mkdir()
    (sub / "v.txt").write_text("authorized\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "v.txt").write_text("secret\n")

    def swap():
        (sub / "v.txt").unlink()
        sub.rmdir()
        sub.symlink_to(elsewhere, target_is_directory=True)
    _swap_hook(monkeypatch, wf, swap)
    r = api_client.get("/workspace-file", params={"thread_id": "ta", "path": str(sub / "v.txt")})
    assert r.status_code == 409 and "secret" not in r.text


def test_when_the_path_of_the_open_handle_cannot_be_had_the_read_is_refused(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    from topdown_agent.api import workspace_file as wf
    ws = tmp_path / "ws-h"
    _thread_with_workspace(api_client, "th", ws)
    (ws / "v.txt").write_text("authorized\n")

    def nope(fd):
        raise OSError("no /proc")
    monkeypatch.setattr(wf, "_handle_path", nope)
    r = api_client.get("/workspace-file", params={"thread_id": "th", "path": str(ws / "v.txt")})
    assert r.status_code == 403 and "authorized" not in r.text


def _win32_api_seam(tmp_path, monkeypatch):
    """Controlled Win32 IO at the real routes, not a Windows-machine acceptance test.

    Mirrors the saved winpc 275/279-character trigger: plain long stat/open fails,
    extended IO succeeds. File contents/fstat/read are real, and neither authorization
    nor the route is mocked. The final-handle name is supplied as the Windows kernel
    would supply it (the production _handle_path strips its native prefix).
    """
    import ntpath
    from pathlib import PureWindowsPath
    from types import SimpleNamespace
    from fastapi import FastAPI
    from topdown_agent.api import node_output as no, workspace_file as wf
    from topdown_agent import path_bounds as bounds, workspace
    from topdown_agent.runtime.models import NodeFact

    root = r"C:\owned"
    plain = root + "\\" + "\\".join(["p" * 50] * 4) + "\\" + "result" + "r" * 52 + ".tsv"
    extended = "\\\\?\\" + plain
    assert len(plain) == 275 and len(extended) == 279
    backing = tmp_path / "win32-backing.tsv"
    backing.write_bytes(b"a\tb\n1\t2\n")
    trace, opened = [], {}
    state = SimpleNamespace(root=root, path=plain, extended=extended,
                            short=root + r"\control.tsv", handle_path=None, data_roots=[])

    def disk_path(path):
        text = str(path)
        trace.append(("io", text))
        if len(text) >= 260 and not text.startswith("\\\\?\\"):
            raise FileNotFoundError(2, "Win32 plain long path is not found", text)
        text = text.removeprefix("\\\\?\\")
        if text not in (plain, state.short):
            raise FileNotFoundError(2, "file does not exist", text)
        return backing

    def win_open(path, flags, *args, **kwargs):
        fd = os.open(disk_path(path), flags, *args, **kwargs)
        opened[fd] = str(path).removeprefix("\\\\?\\")
        return fd

    def win_stat(path, *args, **kwargs):
        return os.stat(disk_path(path), *args, **kwargs)

    class WinPath(PureWindowsPath):
        def expanduser(self):
            return self

        def absolute(self):
            return self

        def resolve(self, strict=False):
            trace.append(("resolve", str(self)))
            return WinPath(ntpath.normpath(str(self)))

        def stat(self, *args, **kwargs):
            return win_stat(self, *args, **kwargs)

        def exists(self):
            return str(self).removeprefix("\\\\?\\") in (plain, state.short)

        def is_file(self):
            import stat
            try:
                return stat.S_ISREG(self.stat().st_mode)
            except OSError:
                return False

        def open(self, mode="r", *args, **kwargs):
            assert mode == "rb"
            return os.fdopen(win_open(self, os.O_RDONLY), mode)

    win_os = SimpleNamespace(name="nt", path=SimpleNamespace(
        normcase=ntpath.normcase, normpath=ntpath.normpath,
        isdir=lambda p: False), fspath=os.fspath, open=win_open, stat=win_stat,
        fstat=os.fstat, fdopen=os.fdopen, close=os.close, O_RDONLY=os.O_RDONLY,
        O_NOFOLLOW=getattr(os, "O_NOFOLLOW", 0), O_NONBLOCK=getattr(os, "O_NONBLOCK", 0),
        O_BINARY=0, SEEK_CUR=os.SEEK_CUR, sep="\\")
    for module in (wf, no, bounds):
        monkeypatch.setattr(module, "Path", WinPath)
        monkeypatch.setattr(module, "os", win_os)
    monkeypatch.setattr(workspace, "os", win_os)
    monkeypatch.setattr(wf, "_handle_path", lambda fd: WinPath(state.handle_path or opened[fd]))
    node = NodeFact(node_id="n-win32", root_id="r-win32", parent_node_id=None, job_group_id=None,
                    tool="topfd", status="COMPLETED",
                    output_dir=root, output_files=[plain])

    async def get_node(_):
        return node

    async def roots():
        return [WinPath(root)]

    async def initialize():
        pass

    async def get_thread(_):
        return SimpleNamespace(workspace_root=state.root)

    async def path_context(thread_id, database):
        root_path = WinPath(state.root.removeprefix("\\\\?\\"))
        roots = {"workspace": root_path}
        roots.update({f"data-{i}": WinPath(path.removeprefix("\\\\?\\")) for i, path in enumerate(state.data_roots)})
        return PathContext(thread_id, RootRef("workspace", root_path), roots, database)

    async def root_thread(_):
        return "t-win32"

    store = SimpleNamespace(get_node=get_node, get_root_thread=root_thread)
    threads = SimpleNamespace(initialize=initialize, get_thread=get_thread, database=None)
    monkeypatch.setattr(no, "get_job_store", lambda: store)
    monkeypatch.setattr(no, "allowed_read_roots", roots)
    monkeypatch.setattr(no, "get_thread_store", lambda: threads)
    monkeypatch.setattr(wf, "get_thread_store", lambda: threads)
    monkeypatch.setattr(wf, "path_context", path_context)
    monkeypatch.setattr(no.registry, "view", lambda _: SimpleNamespace(tools={}, disabled={}))
    app = FastAPI()
    app.include_router(wf.router)
    app.include_router(no.router)
    state.client, state.node, state.trace = TestClient(app), node, trace
    return state


@pytest.mark.parametrize("path_form", ["short", "path", "extended"])
def test_win32_workspace_file_long_path_io_seam(tmp_path, monkeypatch, path_form):
    seam = _win32_api_seam(tmp_path, monkeypatch)
    path = getattr(seam, path_form)
    with seam.client as client:
        response = client.get("/workspace-file", params={"thread_id": "t-win32", "path": path})
    assert response.status_code == 200, (response.text, seam.trace)
    assert response.json()["text"] == "a\tb\n1\t2"
    assert response.json()["bytes"] == 8
    assert response.json()["path"] == path.removeprefix("\\\\?\\")


@pytest.mark.parametrize("path", [
    r"C:\other\result.tsv", r"C:\owned-sibling\result.tsv", r"\\?\C:\other\result.tsv",
    r"\\server\share\result.tsv", r"\\?\UNC\server\share\result.tsv",
    r"\\.\C:\owned\control.tsv", r"\\?\GLOBALROOT\Device\HarddiskVolume1\owned\control.tsv",
    r"\\?\Volume{00000000-0000-0000-0000-000000000000}\owned\control.tsv",
    r"C:\owned\..\other\result.tsv", r"..\other\result.tsv", r"C:control.tsv",
    r"C:\owned\NUL.tsv", r"\\?\C:\owned\CON.txt",
])
def test_win32_workspace_file_namespace_does_not_grant_access(tmp_path, monkeypatch, path):
    seam = _win32_api_seam(tmp_path, monkeypatch)
    seam.node.output_files = [path]
    with seam.client as client:
        response = client.get("/workspace-file", params={"thread_id": "t-win32", "path": path})
        node_response = client.get("/node-output", params={"node_id": "n-win32", "path": path})
        artifact = client.get("/node-artifacts", params={"node_id": "n-win32"}).json()["artifacts"][0]
    assert 400 <= response.status_code < 500, (response.text, seam.trace)
    assert 400 <= node_response.status_code < 500, (node_response.text, seam.trace)
    assert artifact["kind"] == "missing" and artifact["size"] is None
    assert "a\tb" not in response.text


@pytest.mark.parametrize("handle_path", [r"C:\other\result.tsv", r"\\server\share\result.tsv"])
def test_win32_workspace_file_final_handle_stays_authorized(tmp_path, monkeypatch, handle_path):
    seam = _win32_api_seam(tmp_path, monkeypatch)
    seam.handle_path = handle_path
    with seam.client as client:
        response = client.get("/workspace-file", params={"thread_id": "t-win32", "path": seam.short})
    assert response.status_code == 409, response.text
    assert "a\tb" not in response.text


def test_root_internal_links_and_hardlinks_keep_the_existing_preview_contract(api_client, tmp_path):
    from tests.api.test_node_artifacts import save_node
    ws = tmp_path / "links"
    _thread_with_workspace(api_client, "t-links", ws)
    target = ws / "source.tsv"
    target.write_text("a\tb\n1\t2\n")
    soft, hard = ws / "soft.tsv", ws / "hard.tsv"
    symlink_or_skip(soft, target)
    os.link(target, hard)
    for i, path in enumerate((soft, hard)):
        save_node(tmp_path, node_id=f"n-link{i}", job_group_id=None, tool="topfd", status="COMPLETED",
                  output_files=[str(path)])
        wf = api_client.get("/workspace-file", params={"thread_id": "t-links", "path": str(path)})
        no = api_client.get("/node-output", params={"node_id": f"n-link{i}", "path": str(path)})
        assert wf.status_code == no.status_code == 200, (wf.text, no.text)
        assert wf.json()["text"] == no.json()["preview"] == "a\tb\n1\t2"


@pytest.mark.parametrize("grant", ["extended-root", "dir"])
def test_win32_existing_root_and_data_root_identity_is_shared(tmp_path, monkeypatch, grant):
    seam = _win32_api_seam(tmp_path, monkeypatch)
    if grant == "extended-root":
        seam.root = "\\\\?\\" + seam.root
    else:
        seam.root = r"C:\project"
        seam.data_roots = [r"\\?\C:\owned"]
    with seam.client as client:
        response = client.get("/workspace-file", params={"thread_id": "t-win32", "path": seam.path})
    assert response.status_code == 200, (response.text, seam.trace)
    assert response.json()["text"] == "a\tb\n1\t2"


def test_the_workspace_root_cannot_move_during_the_open(api_client, tmp_path, monkeypatch):
    from topdown_agent.api import workspace_file as wf
    ws = tmp_path / "root-swap"
    _thread_with_workspace(api_client, "t-root-swap", ws)
    victim = ws / "v.txt"
    victim.write_text("authorized\n")
    outside = tmp_path / "root-swap-outside"
    outside.mkdir()
    (outside / "v.txt").write_text("synthetic secret\n")

    def swap():
        victim.unlink()
        ws.rmdir()
        ws.symlink_to(outside, target_is_directory=True)

    _swap_hook(monkeypatch, wf, swap)
    response = api_client.get("/workspace-file", params={"thread_id": "t-root-swap", "path": str(victim)})
    assert response.status_code == 409 and "synthetic secret" not in response.text
