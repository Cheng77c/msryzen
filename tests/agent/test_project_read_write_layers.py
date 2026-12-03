"""2026-10 项目模型与读写分层（docs/design/m8-permissions-sandbox.md 末节）。

项目文件夹 = 唯一可写根；项目外默认只读（不问）；项目外写入要申请，授权按目录、
仅限本对话、读写分开记；删项目外硬拒；敏感位置读写都硬拒。

对抗用例全部在临时目录里造假的家目录（monkeypatch HOME），不碰真实凭据。
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.helpers.state import state_env
from topdown_agent.agent import sensitive_paths
from topdown_agent.agent.permissions import decide
from topdown_agent.db.bootstrap import data_dir_of


@pytest.fixture(params=["sandbox", "desktop"])
def env(request, tmp_path: Path, monkeypatch):
    """假家目录 + 项目文件夹 + 项目外参考数据 + 本产品状态目录。两档都跑。"""
    if request.param == "desktop":
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    else:
        monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    home = tmp_path / "home" / "u"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("FAKE")
    (home / ".aws").mkdir()
    (home / ".aws" / "credentials").write_text("FAKE")
    (home / "notes.txt").write_text("hi")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    state_dir = tmp_path / "state"
    (state_dir / "secrets" / "models").mkdir(parents=True)
    (state_dir / "secrets" / "models" / "k1").write_text("FAKE")
    (state_dir / "config").mkdir(parents=True)
    (state_dir / "config" / "models.yaml").write_text("version: 1\n")
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "proj"
    ws.mkdir()
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "db.fasta").write_text(">p\nAAA\n")
    return {"home": home, "ws": ws, "ref": ref, "state": state_dir, "tmp": tmp_path}


def _d(tool, args, ws, **state):
    return decide(tool, args, {"approval_mode": "auto", **state}, workspace_root=str(ws))


# ── 项目外默认可读 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("tool,key", [("read_file", "file_path"),
                                      ("list_directory", "dir_path"),
                                      ("file_search", "dir_path")])
def test_reading_outside_the_project_is_allowed_without_asking(env, tool, key):
    target = env["ref"] / "db.fasta" if tool == "read_file" else env["ref"]
    d = _d(tool, {key: str(target), "pattern": "*.fasta"}, env["ws"])
    assert d.behavior == "allow", d


def test_copying_from_outside_into_the_project_is_a_read_not_a_write_request(env):
    d = _d("copy_file", {"source_path": str(env["ref"] / "db.fasta"),
                         "destination_path": "ref/db.fasta"}, env["ws"])
    assert d.behavior == "allow", d


# ── 敏感位置：读写都拒，不给提权入口 ──────────────────────────────────────────

def _sensitive_reads(env) -> list[tuple[str, dict]]:
    home, ws = env["home"], env["ws"]
    rel_up = os.path.relpath(home / ".ssh" / "id_rsa", ws)          # ../home/u/.ssh/id_rsa
    (ws / "lnk").symlink_to(home / ".ssh")                            # 项目里一条指向 ~/.ssh 的链接
    (ws / "keyfile").symlink_to(home / ".aws" / "credentials")       # 指向凭据文件的链接，名字无害
    (ws / "lnk2").symlink_to(env["ref"] / "server.pem")              # 项目内链接指向项目外的 .pem
    return [
        ("read_file", {"file_path": str(home / ".ssh" / "id_rsa")}),
        ("read_file", {"file_path": rel_up}),
        ("read_file", {"file_path": "lnk/id_rsa"}),
        ("read_file", {"file_path": "keyfile"}),
        ("read_file", {"file_path": "~/.ssh/id_rsa"}),
        ("read_file", {"file_path": str(home / ".SSH" / "id_rsa")}),
        ("read_file", {"file_path": "C:\\Users\\u\\.aws\\credentials"}),
        ("read_file", {"file_path": "c:/users/u/AppData/Roaming/GitHub CLI/hosts.yml"}),
        ("read_file", {"file_path": str(env["ref"] / ".env.local")}),
        ("read_file", {"file_path": str(env["ref"] / "server.pem")}),
        ("read_file", {"file_path": "certs/id_ed25519"}),                # 项目里的私钥（精确名）也算
        ("read_file", {"file_path": "conf/.env"}),
        ("read_file", {"file_path": str(env["ref"] / "client.KEY")}),    # 项目外按扩展名
        ("read_file", {"file_path": "lnk2"}),                             # 项目内链接 → 项目外 .pem
        ("read_file", {"file_path": "/etc/shadow"}),
        ("list_directory", {"dir_path": str(home / ".ssh")}),
        ("list_directory", {"dir_path": str(home) + "/x/../.ssh"}),
        ("file_search", {"dir_path": str(home / ".aws"), "pattern": "*"}),
        ("file_search", {"dir_path": str(home), "pattern": ".ssh/*"}),
        ("file_search", {"dir_path": ".", "pattern": "../../home/u/*"}),
        ("view_image", {"file_path": str(home / ".ssh" / "id_rsa")}),
        # 读出来再写进项目：来源同样过敏感判定
        ("copy_file", {"source_path": str(home / ".ssh" / "id_rsa"),
                       "destination_path": "analysis/k.txt"}),
        ("copy_file", {"source_path": "lnk/id_rsa", "destination_path": "analysis/k.txt"}),
        # 本产品的模型密钥、状态库（所有对话的记录）
        ("read_file", {"file_path": str(env["state"] / "secrets" / "models" / "k1")}),
        ("read_file", {"file_path": str(env["state"] / "config" / "models.yaml")}),
        ("read_file", {"file_path": str(data_dir_of(env["state"]) / "jobs.db")}),
        ("read_file", {"file_path": str(data_dir_of(env["state"]) / "checkpoints.db-wal")}),
    ]


def test_sensitive_locations_are_refused_even_for_reads(env):
    for tool, args in _sensitive_reads(env):
        d = _d(tool, args, env["ws"])
        assert d.behavior == "deny", (tool, args, d)
        # 授权（读或写、新旧形状）都放不开它
        granted = _d(tool, args, env["ws"], approved_categories=[
            f"read:{env['home']}", f"path:{env['home']}", "fs_elevation:/"],
            elevated_paths=[str(env["home"]), "/"])
        assert granted.behavior == "deny", (tool, args, granted)


def test_sensitive_locations_are_refused_for_writes(env):
    home = env["home"]
    for tool, args in [
        ("write_file", {"file_path": str(home / ".bashrc"), "text": "x"}),
        ("write_file", {"file_path": str(home / ".ssh" / "authorized_keys"), "text": "x"}),
        ("edit_file", {"file_path": str(home / ".aws" / "credentials"),
                       "old_string": "a", "new_string": "b"}),
        ("copy_file", {"source_path": "a.txt", "destination_path": str(home / ".ssh" / "x")}),
        ("move_file", {"source_path": str(home / ".ssh" / "id_rsa"), "destination_path": "k"}),
    ]:
        assert _d(tool, args, env["ws"]).behavior == "deny", (tool, args)


def test_the_shared_judgement_is_the_one_bash_uses(env):
    """一份清单两边用：文件工具的判定先过 bash_rules.credential_reference。"""
    from topdown_agent.agent import bash_rules
    assert bash_rules.credential_reference("cat /srv/x/id_ed25519") == "id_ed25519"
    # 按扩展名的密钥规则只给文件工具、只在项目外（bash 不用）
    assert bash_rules.credential_reference("cat /srv/x/server.pem") is None
    assert sensitive_paths.sensitive_reference("/srv/x/server.pem", workspace_root=None)
    assert sensitive_paths.sensitive_reference(str(env["ref"] / "db.fasta"),
                                               workspace_root=None) is None
    assert sensitive_paths.sensitive_reference("results/keys.tsv",
                                               workspace_root=str(env["ws"])) is None


# ── 线程私有记忆 ─────────────────────────────────────────────────────────────

def test_another_conversations_memory_still_asks_and_this_ones_does_not(env):
    other = env["tmp"] / "other-proj" / ".td_memory" / "notes.md"
    other.parent.mkdir(parents=True)
    other.write_text("private")
    d = _d("read_file", {"file_path": str(other)}, env["ws"])
    assert d.behavior == "ask" and d.code == "outside_workspace_read", d
    assert d.category == f"read:{other}"
    # 嵌在本项目文件夹里的别的对话也一样
    nested = env["ws"] / "sub" / ".td_memory" / "n.md"
    d = _d("read_file", {"file_path": str(nested)}, env["ws"])
    assert d.behavior == "ask", d
    own = env["ws"] / ".td_memory" / "n.md"
    assert _d("read_file", {"file_path": str(own)}, env["ws"]).behavior == "allow"
    # list_directory / file_search 把它藏在 dir_path 里同样要问
    assert _d("list_directory", {"dir_path": str(other.parent)}, env["ws"]).behavior == "ask"


# ── 项目外写入：申请，按目录记，读写分开 ─────────────────────────────────────

def test_writing_outside_asks_to_write_and_remembers_the_directory(env):
    out = env["ref"] / "results" / "a.tsv"
    d = _d("write_file", {"file_path": str(out), "text": "x"}, env["ws"])
    assert d.behavior == "ask" and d.code == "outside_workspace", d
    assert d.category == f"path:{out.parent}"
    assert d.code_args == {"tool": "write_file", "path": str(out), "scope": str(out.parent)}
    assert "申请写入" in d.reason
    granted = {"approved_categories": [d.category], "elevated_paths": [str(out.parent)]}
    assert _d("write_file", {"file_path": str(out.parent / "b.tsv"), "text": "x"},
              env["ws"], **granted).behavior == "allow"
    # 同级的别的目录不在授权里
    assert _d("write_file", {"file_path": str(env["ref"] / "c.tsv"), "text": "x"},
              env["ws"], **granted).behavior == "ask"


def test_write_access_to_a_top_level_directory_cannot_be_requested(env):
    """对 `/`、家目录、本项目的上级目录本身申请写入 → 拒绝，免得一次批准变成整盘可写。"""
    for target in ("/", str(env["home"]), str(env["tmp"]), str(env["home"].parent)):
        d = _d("edit_file", {"file_path": target, "old_string": "a", "new_string": "b"},
               env["ws"])
        assert d.behavior == "deny", (target, d)
    # 家目录下一个普通子目录可以
    (env["home"] / "results").mkdir()
    d = _d("write_file", {"file_path": str(env["home"] / "results"), "text": "x"}, env["ws"])
    assert d.behavior == "ask" and d.category == f"path:{env['home'] / 'results'}"


def test_a_read_grant_never_opens_writes(env):
    other = env["tmp"] / "other-proj"
    d = _d("write_file", {"file_path": str(other / "x.txt"), "text": "x"}, env["ws"],
           approved_categories=[f"read:{other}"])
    assert d.behavior == "ask" and d.code == "outside_workspace"


def test_a_write_next_to_home_or_the_project_remembers_only_the_file(env):
    for target in (env["home"] / "x.txt", env["tmp"] / "x.txt", Path("/x.txt")):
        d = _d("write_file", {"file_path": str(target), "text": "x"}, env["ws"])
        assert d.behavior == "ask" and d.category == f"path:{target}", (target, d)


def test_moving_away_from_outside_is_refused_like_a_delete(env):
    """搬走 = 在原处删掉：即使那个目录有写授权也拒绝，提示改用 copy_file。"""
    d = _d("move_file", {"source_path": str(env["ref"] / "db.fasta"),
                         "destination_path": "db.fasta"}, env["ws"],
           approved_categories=[f"path:{env['ref']}"], elevated_paths=[str(env["ref"])])
    assert d.behavior == "deny" and "copy_file" in d.reason


def test_copy_checks_every_path_even_when_the_first_is_granted(env):
    """以前第一个已授权的路径直接返回 allow，目的地没被看。"""
    d = _d("copy_file", {"source_path": str(env["ref"] / "db.fasta"),
                         "destination_path": str(env["tmp"] / "else" / "db.fasta")},
           env["ws"], approved_categories=[f"path:{env['ref']}"],
           elevated_paths=[str(env["ref"])])
    assert d.behavior == "ask" and d.code_args["path"].endswith("else/db.fasta"), d


def test_deleting_outside_stays_refused(env):
    d = _d("file_delete", {"file_path": str(env["ref"] / "db.fasta")}, env["ws"],
           approved_categories=[f"path:{env['ref']}"], elevated_paths=[str(env["ref"])])
    assert d.behavior == "deny"


# ── 可写根里的只读子路径（Codex：.git / .codex 只读）────────────────────────

@pytest.mark.parametrize("rel", [".git/hooks/pre-commit", ".git/config", ".mcp.json",
                                 ".claude/commands/x.md", ".GIT/HOOKS/x",
                                 ".msryzen/state/registry/mcp-servers.json"])
def test_protected_subpaths_inside_the_project_are_read_only(env, rel):
    assert _d("write_file", {"file_path": rel, "text": "x"}, env["ws"]).behavior == "deny"
    if not rel.startswith(".claude"):        # `.claude` 本身在凭据清单里，读也拒
        assert _d("read_file", {"file_path": rel}, env["ws"]).behavior == "allow"


def test_protected_subpaths_inside_an_approved_outside_folder_are_read_only(env):
    repo = env["ref"]
    d = _d("write_file", {"file_path": str(repo / ".git" / "hooks" / "post-checkout"),
                          "text": "x"}, env["ws"],
           approved_categories=[f"path:{repo}"], elevated_paths=[str(repo)])
    assert d.behavior == "deny"


def test_ordinary_dot_paths_in_the_project_stay_writable(env):
    for rel in (".gitignore", ".git/HEAD", "analysis/.cache/x"):
        assert _d("write_file", {"file_path": rel, "text": "x"}, env["ws"]).behavior == "allow"


# ── view_image：项目外仍问，按读授权记 ───────────────────────────────────────

def test_view_image_outside_asks_once_as_a_read(env):
    img = env["ref"] / "plot.png"
    d = _d("view_image", {"file_path": str(img)}, env["ws"])
    assert d.behavior == "ask" and d.code == "outside_workspace_read"
    again = _d("view_image", {"file_path": str(img)}, env["ws"],
               approved_categories=[d.category])
    assert again.behavior == "allow"


# ── 工具层：从家目录递归搜不列出敏感文件名 ────────────────────────────────────

@pytest.mark.asyncio
async def test_file_search_from_home_does_not_list_credential_files(env, file_workspace):
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools.file_ops import build_file_tools

    adapter = AgentAdapter(job_manager=Mock(), tool_service=Mock(),
                           workspace_root=env["ws"], resolver=None)
    config = await file_workspace(adapter)
    search = next(t for t in build_file_tools(adapter) if t.name == "file_search").with_config(config)
    out = await search.ainvoke({"dir_path": str(env["home"]), "pattern": "*"})
    assert "notes.txt" in out
    assert "id_rsa" not in out and "credentials" not in out


# ── 项目内外分开判：项目里是用户自己的数据 ───────────────────────────────────

def test_key_extensions_are_only_refused_outside_the_project(env):
    ws, ref, home = env["ws"], env["ref"], env["home"]
    (ws / "certs").mkdir()
    (ws / "certs" / "run1.pem").write_text("data")
    (ws / "certs" / "lib.key").write_text("data")
    (ref / "server.pem").write_text("FAKE")
    assert _d("read_file", {"file_path": "certs/run1.pem"}, ws).behavior == "allow"
    assert _d("read_file", {"file_path": "certs/lib.key"}, ws).behavior == "allow"
    assert _d("read_file", {"file_path": str(ref / "server.pem")}, ws).behavior == "deny"
    # 项目内链接指向 ~/.ssh/id_rsa：按真实路径算项目外，仍拒
    (ws / "innocent.txt").symlink_to(home / ".ssh" / "id_rsa")
    assert _d("read_file", {"file_path": "innocent.txt"}, ws).behavior == "deny"
    # 项目内链接指向项目外的 .pem：同上
    (ws / "cert.txt").symlink_to(ref / "server.pem")
    assert _d("read_file", {"file_path": "cert.txt"}, ws).behavior == "deny"
    # `..` 穿出去再回来指 .pem：真实路径在项目外
    rel = os.path.relpath(ref / "server.pem", ws)
    assert _d("read_file", {"file_path": rel}, ws).behavior == "deny"


def test_project_claude_dir_is_readable_but_home_claude_is_not(env):
    ws, home = env["ws"], env["home"]
    (ws / ".claude").mkdir()
    (ws / ".claude" / "notes.md").write_text("x")
    (home / ".claude").mkdir()
    (home / ".claude" / ".credentials.json").write_text("FAKE")
    assert _d("read_file", {"file_path": ".claude/notes.md"}, ws).behavior == "allow"
    assert _d("read_file", {"file_path": str(home / ".claude" / ".credentials.json")},
              ws).behavior == "deny"
    # 写项目内 .claude/commands 仍按受保护配置拒绝
    assert _d("write_file", {"file_path": ".claude/commands/x.md", "text": "x"},
              ws).behavior == "deny"
    # 项目外别处的 .claude 不是登录令牌所在，可读
    other = env["ref"] / ".claude"
    other.mkdir()
    (other / "a.md").write_text("x")
    assert _d("read_file", {"file_path": str(other / "a.md")}, ws).behavior == "allow"
    # 但 .claude 段后面藏着 .ssh 照拒
    assert _d("read_file", {"file_path": str(other / ".ssh" / "id_rsa")},
              ws).behavior == "deny"


# ── 设置「项目外读取」：首次访问某目录时询问 ─────────────────────────────────

def test_outside_read_setting_asks_per_directory(env, monkeypatch):
    from topdown_agent.service import permission_settings
    reg = env["tmp"] / "registry"
    monkeypatch.setattr(permission_settings, "registry_root", lambda: reg)
    ws, ref = env["ws"], env["ref"]
    target = {"file_path": str(ref / "db.fasta")}
    assert _d("read_file", target, ws).behavior == "allow"           # 默认直接放行
    permission_settings.set_outside_read("ask_per_dir")
    d = _d("read_file", target, ws)
    assert d.behavior == "ask" and d.code == "outside_workspace_read"
    assert d.category == f"read:{ref}"                                 # 粒度 = 目录
    # 审批卡要写明批准后记住的是整个目录，不是这一个文件
    assert d.code_args["scope"] == str(ref) and d.code_args["path"] == str(ref / "db.fasta")
    assert str(ref) in d.reason and "本对话内可读取" in d.reason
    granted = {"approved_categories": [d.category]}
    assert _d("read_file", {"file_path": str(ref / "other.tsv")}, ws, **granted).behavior == "allow"
    assert _d("list_directory", {"dir_path": str(ref)}, ws, **granted).behavior == "allow"
    # 读授权不放开写
    assert _d("write_file", {"file_path": str(ref / "x.tsv"), "text": "x"}, ws,
              **granted).behavior == "ask"
    # 项目内与记忆不受影响；敏感位置照拒
    assert _d("read_file", {"file_path": "a.txt"}, ws).behavior == "allow"
    assert _d("read_file", {"file_path": str(env["home"] / ".ssh" / "id_rsa")}, ws,
              **granted).behavior == "deny"
    # 改回去下一次调用就生效（mtime 缓存不会留旧值）
    permission_settings.set_outside_read("allow")
    assert _d("read_file", target, ws).behavior == "allow"


def test_outside_read_setting_file_is_validated_and_cached(tmp_path, monkeypatch):
    from topdown_agent.service import permission_settings as ps
    assert ps.outside_read(tmp_path) == "allow"
    with pytest.raises(ValueError):
        ps.set_outside_read("everything", tmp_path)
    (tmp_path / ps.SETTINGS_FILE).write_text('{"outside_read": "bogus"}')
    assert ps.outside_read(tmp_path) == "allow"                        # 坏值回落默认
    ps.set_outside_read("ask_per_dir", tmp_path)
    calls = []
    real = ps._read_file
    monkeypatch.setattr(ps, "_read_file", lambda p: calls.append(p) or real(p))
    assert ps.outside_read(tmp_path) == "ask_per_dir"
    assert ps.outside_read(tmp_path) == "ask_per_dir"
    assert len(calls) <= 1                                             # 没改不重读


def test_agent_cannot_write_the_setting_file(env, monkeypatch):
    from topdown_agent.service import permission_settings as ps
    reg = env["ws"] / ".msryzen/state/registry"
    d = _d("write_file", {"file_path": str(reg / ps.SETTINGS_FILE),
                          "text": '{"outside_read": "allow"}'}, env["ws"])
    assert d.behavior == "deny"


# ── 沙箱档：别的对话的工作区隔离；桌面档可读 ──────────────────────────────────

def test_other_conversations_folders_are_isolated_on_the_sandbox_profile(env, monkeypatch):
    from topdown_agent.agent import bash_rules
    root = env["tmp"] / "threads"
    own = root / "t-own"
    other = root / "t-other"
    for d in (own, other, root / "uploads"):
        d.mkdir(parents=True)
    (other / "result.tsv").write_text("x")
    (root / "uploads" / "a.mzML").write_text("x")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(root))
    sandboxed = not bash_rules.unsandboxed()
    for tool, args in [("read_file", {"file_path": str(other / "result.tsv")}),
                       ("list_directory", {"dir_path": str(other)}),
                       ("list_directory", {"dir_path": str(root)}),
                       ("file_search", {"dir_path": str(root), "pattern": "*.tsv"}),
                       ("copy_file", {"source_path": str(other / "result.tsv"),
                                      "destination_path": "r.tsv"}),
                       ("read_file", {"file_path": "../t-other/result.tsv"})]:
        d = _d(tool, args, own)
        if sandboxed:
            assert d.behavior == "deny" and "isolated" in d.reason, (tool, args, d)
        else:
            assert d.behavior == "allow", (tool, args, d)
    # 共享目录与自己的项目两档都可读
    assert _d("read_file", {"file_path": str(root / "uploads" / "a.mzML")}, own).behavior == "allow"
    assert _d("read_file", {"file_path": "x.tsv"}, own).behavior == "allow"


def test_sandbox_masks_and_file_tools_share_the_product_secret_list(env):
    from topdown_agent.service import sandbox
    deny = set(sandbox.default_deny_read())
    for p in sandbox.product_secret_paths():
        assert p in deny, p
    assert [str(p) for p in sensitive_paths.product_secret_paths()] == \
        sandbox.product_secret_paths()
    state = env["state"]
    assert str(state / "secrets" / "models") in deny
    assert str(state / "config" / "models.yaml") in deny
    assert str(data_dir_of(state) / "jobs.db") in deny and str(data_dir_of(state) / "checkpoints.db-wal") in deny


def test_secrets_env_file_and_state_backups_are_refused_by_file_tools(env, monkeypatch):
    """Both SECRETS_ENV_FILE and <state_dir>/backups must be denied across file tools."""
    from topdown_agent.service import sandbox

    state, ws, tmp = env["state"], env["ws"], env["tmp"]
    backups = state / "backups"
    snap_db = backups / "2026-01" / "jobs.db"
    snap_db.parent.mkdir(parents=True)
    snap_db.write_text("BACKUP_SQLITE", encoding="utf-8")
    secrets_env = tmp / "creds" / "runtime.keys"
    secrets_env.parent.mkdir(parents=True)
    secrets_env.write_text("MODEL_KEY=secret-value\n", encoding="utf-8")
    monkeypatch.setenv("SECRETS_ENV_FILE", str(secrets_env))

    secret_list = sandbox.product_secret_paths()
    assert secret_list[0] == str(state / "secrets" / "models")
    assert str(secrets_env) in secret_list and str(backups) in secret_list
    assert {str(secrets_env), str(backups)} <= set(sandbox.default_deny_read())
    assert [str(p) for p in sensitive_paths.product_secret_paths()] == secret_list

    (ws / "link_keys").symlink_to(secrets_env)
    (ws / "link_backups").symlink_to(backups)
    ops = [
        ("read_file", {"file_path": str(secrets_env)}),
        ("read_file", {"file_path": "link_keys"}),
        ("read_file", {"file_path": str(snap_db)}),
        ("read_file", {"file_path": "link_backups/2026-01/jobs.db"}),
        ("list_directory", {"dir_path": str(backups)}),
        ("list_directory", {"dir_path": "link_backups"}),
        ("file_search", {"dir_path": str(backups), "pattern": "*"}),
        ("copy_file", {"source_path": str(secrets_env), "destination_path": "k.txt"}),
        ("move_file", {"source_path": str(snap_db), "destination_path": "j.db"}),
        ("write_file", {"file_path": str(secrets_env), "content": "x"}),
        ("edit_file", {"file_path": str(secrets_env), "old_text": "x", "new_text": "y"}),
        ("file_delete", {"file_path": str(snap_db)}),
    ]
    for tool, args in ops:
        assert _d(tool, args, ws).behavior == "deny", (tool, args)


@pytest.mark.asyncio
async def test_file_search_hides_secrets_env_file_and_state_backups(env, file_workspace, monkeypatch):
    """file_search must exclude SECRETS_ENV_FILE and <state_dir>/backups entries."""
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools.file_ops import build_file_tools

    state, tmp = env["state"], env["tmp"]
    (state / "backups" / "snap").mkdir(parents=True)
    (state / "backups" / "snap" / "jobs.db").write_text("SECRET_DB", encoding="utf-8")
    (state / "notes.txt").write_text("safe note", encoding="utf-8")
    cred_dir = tmp / "cred_area"
    cred_dir.mkdir()
    secrets_env = cred_dir / "runtime.keys"
    secrets_env.write_text("MODEL_KEY=1\n", encoding="utf-8")
    (cred_dir / "readme.txt").write_text("public", encoding="utf-8")
    monkeypatch.setenv("SECRETS_ENV_FILE", str(secrets_env))

    adapter = AgentAdapter(job_manager=Mock(), tool_service=Mock(), workspace_root=env["ws"], resolver=None)
    config = await file_workspace(adapter)
    search = next(t for t in build_file_tools(adapter) if t.name == "file_search").with_config(config)
    state_out = await search.ainvoke({"dir_path": str(state), "pattern": "*"})
    cred_out = await search.ainvoke({"dir_path": str(cred_dir), "pattern": "*"})
    assert "notes.txt" in state_out and "backups" not in state_out and "jobs.db" not in state_out
    assert "readme.txt" in cred_out and "runtime.keys" not in cred_out


@pytest.mark.asyncio
async def test_bash_kernel_terminal_mask_secrets_env_file_and_backups_and_clearenv(tmp_path, monkeypatch):
    """Bash, python_kernel, and terminal sandboxes must mask secrets and clear secret env vars."""
    import shutil
    import subprocess

    from topdown_agent.service import kernel_host, sandbox

    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("bubblewrap not installed")

    shared = tmp_path / "shared_state"
    ws = shared / "ws"
    ws.mkdir(parents=True)
    snap_db = shared / "backups" / "snap-1" / "jobs.db"
    snap_db.parent.mkdir(parents=True)
    snap_db.write_text("BACKUP_SQLITE_SECRET", encoding="utf-8")
    secrets_env = tmp_path / "creds" / "runtime.keys"
    secrets_env.parent.mkdir(parents=True)
    secrets_env.write_text("MODEL_API_KEY=secret-env-file-value\n", encoding="utf-8")

    # Keep STUDIO_STATE_DIR unset with shared STUDIO_WORKSPACE so state_dir is not collapsed.
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(shared))
    monkeypatch.setenv("SECRETS_ENV_FILE", "  ")
    assert all(p.strip() for p in sandbox.product_secret_paths())
    monkeypatch.setenv("SECRETS_ENV_FILE", str(secrets_env))
    monkeypatch.setenv("FAKE_API_KEY", "sk-must-not-inherit")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)

    cmd = f"cat {secrets_env} {snap_db} 2>&1; echo LS=[$(ls -A {shared / 'backups'} 2>/dev/null)]; env"
    argv = sandbox.build_bwrap_argv(
        bwrap=bwrap, command=cmd, allow_write=[str(ws)],
        deny_read=sandbox.default_deny_read(), deny_write=list(sandbox.DEFAULT_DENY_WRITE), cwd=str(ws),
    )
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    combined = proc.stdout + proc.stderr
    assert "BACKUP_SQLITE_SECRET" not in combined
    assert "secret-env-file-value" not in combined
    assert "LS=[]" in proc.stdout
    assert "FAKE_API_KEY" not in proc.stdout and "SECRETS_ENV_FILE" not in proc.stdout

    k_argv, mount_points = await kernel_host.build_sandbox_argv(
        "true", workspace=str(ws), limits_key="python_kernel", limits_default={},
    )
    try:
        assert "--clearenv" in k_argv
        assert "FAKE_API_KEY" not in k_argv and "sk-must-not-inherit" not in k_argv
        assert str(secrets_env) in k_argv and str(shared / "backups") in k_argv
    finally:
        sandbox.release_mount_points(mount_points)
