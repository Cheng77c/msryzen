"""同一条命令里的 cd 与相对路径操作数（DEC-374 P3），整次被拒时的回执（P4）。

一次 bash 调用里 `cd analysis/pkg && zip -qr ../out.zip .` 的 `../out.zip` 落在
`analysis/` 里，不在工作区外；以前相对路径一律拼在工作区根上，整次调用被拒，
回执还说的是「解压」。这里钉住：

* 字面量 cd（`&&`、`;`、子 shell）按顺序跟踪；`;` 之后 cd 可能失败，原目录也要查。
* 看不清的目录切换（变量、`~`、`-`、通配、`\\cd`、eval、管道、`||`、后台、函数、
  CDPATH……）之后，相对操作数至少 ask，绝不放行。
* cd 到工作区外（含 `..` 与符号链接，按真实路径）之后，相对操作数一律算越界。
* 创建归档与解压用不同文案；整次被拒的回执写明本次一条命令都没执行。
"""
from __future__ import annotations

import os

import pytest

from topdown_agent.agent import bash_rules as br
from topdown_agent.agent import permissions

pytestmark = pytest.mark.skipif(
    not br._parser_available(),
    reason="需要 tree_sitter + tree_sitter_bash（requirements.txt 已声明）",
)

CD_ZH = "同一条命令里的 cd 只在字面量路径、且以 ./、../ 或 / 开头时才被跟踪"
NOT_RUN = "No command in this call was executed"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.delenv("CDPATH", raising=False)
    monkeypatch.setattr(br, "_windows", lambda: False)
    root = tmp_path / "ws"
    (root / "analysis" / "pkg" / "deep").mkdir(parents=True)
    (root / "analysis" / "pkg" / "a.txt").write_text("x")
    (root / "a.txt").write_text("x")
    (tmp_path / "outside").mkdir()
    return str(root)


def _ev(command: str, ws: str) -> br.BashVerdict:
    return br.evaluate(command, workspace_root=ws)


def _cmd(v: br.BashVerdict, name: str) -> br.SimpleCmd:
    return next(c for c in v.commands if c.argv[0] == name)


# ── 1. 字面量 cd 被跟踪：修复前整次 deny ─────────────────────────────────────

@pytest.mark.parametrize("command", [
    "(cd ./analysis/pkg && zip -qr ../out.zip .)",
    "cd ./analysis/pkg && zip -qr ../out.zip .",
    'cd "./analysis/pkg" && zip -qr ../out.zip .',
    "cd ./analysis && cd ./pkg && zip -qr ../../out.zip .",
    "cd ./analysis/pkg && cd .. && zip -qr ../out.zip pkg",
])
def test_a_literal_cd_is_followed_for_the_archive_paths(ws, command):
    v = _ev(command, ws)
    assert v.decision != "deny", v.reason
    z = _cmd(v, "zip")
    assert z.decision == "ask" and z.reason == "", z      # 归档规则本身的 ask，不是越界


@pytest.mark.parametrize("command", [
    "(cd analysis/pkg && zip -qr ../out.zip .)",
    "cd analysis/pkg && zip -qr ../out.zip .",
    "cd analysis && cd pkg && zip -qr ../../out.zip .",
])
def test_a_bare_cd_name_still_asks_and_says_how_to_be_followed(ws, command):
    """`cd name` 可能被 CDPATH / cdable_vars 改去别处：不再越界拒，但要询问，并提示 ./ 写法。"""
    v = _ev(command, ws)
    assert v.decision == "ask", v.reason
    z = _cmd(v, "zip")
    assert z.decision == "ask" and CD_ZH in z.reason and "./analysis/pkg" in z.reason, z


@pytest.mark.parametrize("command", [
    "printf -v CD''PATH %s {out}; cd deep && echo x > ../o",
    "export CDP\\ATH={out}; cd deep && echo x > ../o",
    'declare -x CD"PATH"={out}; cd deep && echo x > ../o',
    "typeset CD'PATH'={out}; cd deep && touch ../o",
    'n=CDP; printf -v "${{n}}ATH" %s {out}; cd deep && cp ../a.txt ../o',
    "shopt -s cdable_\"\"vars; deep={out}/deep; cd deep && echo x > ../o",
])
def test_a_cdpath_set_in_a_way_the_rules_cannot_read_is_never_allowed(ws, tmp_path, command):
    out = tmp_path / "outside"
    (out / "deep").mkdir()
    command = command.format(out=out)
    v = _ev(command, ws)
    writer = v.commands[-1]
    assert v.decision != "allow" and writer.decision != "allow", (command, writer)
    # 已批准 cd 前缀、自动模式：整次也不得放行
    for mode in ("auto", "interactive"):
        dec = permissions._decide_bash({"commands": command},
                                       {"approved_categories": ["bash:default:cd"]}, mode,
                                       workspace_root=ws)
        assert dec.behavior != "allow", (mode, command, dec)


def test_a_subshell_gives_the_outer_directory_back(ws):
    v = _ev("(cd analysis && (cd pkg && zip -qr ../../in.zip .) && zip -qr ../o2.zip pkg)", ws)
    assert v.decision != "deny", v.reason
    # 子 shell 结束后回到工作区根：`../x.zip` 又在工作区外
    v = _ev("(cd analysis/pkg) && zip -qr ../x.zip .", ws)
    assert v.decision == "deny", v


# ── 2. cd 到工作区外、看不清的 cd：不放行 ────────────────────────────────────

@pytest.mark.parametrize("command", [
    "cd /tmp && zip -r ../x.zip .",
    "cd analysis/../../ && zip -r out.zip .",
    "cd ../outside && zip -r x.zip a.txt",
])
def test_a_cd_out_of_the_workspace_makes_relative_operands_outside(ws, command):
    v = _ev(command, ws)
    assert v.decision == "deny", v
    assert "outside the workspace" in v.reason


def test_cd_tmp_then_paths_that_lead_back_into_the_workspace_still_deny(ws):
    back = os.path.relpath(ws, "/tmp")
    v = _ev(f"cd /tmp && zip -r {back}/x.zip {back}/a.txt", ws)
    assert v.decision == "deny", v


def test_after_a_cd_out_even_a_path_that_leads_back_is_outside(ws):
    # 卡上的规则：cd 目标不在工作区内，其后的相对操作数一律按越界处理。
    v = _ev("cd ../outside && cp ../ws/a.txt ../ws/b.txt", ws)
    assert _cmd(v, "cp").decision == "ask" and "不在 workspace 内" in _cmd(v, "cp").reason


@pytest.mark.parametrize("command", [
    "cd $X && zip ../a.zip .",
    'cd "$X" && zip ../a.zip .',
])
def test_a_cd_to_a_variable_is_never_allowed(ws, command):
    v = _ev(command, ws)
    assert v.decision in ("ask", "deny")
    z = _cmd(v, "zip")
    assert z.decision in ("ask", "deny") and z.reason, z


@pytest.mark.parametrize("command", [
    "cd $X && cp a.txt b.txt",
    "cd ~ && cp a.txt b.txt",
    "cd && cp a.txt b.txt",
    "cd - && cp a.txt b.txt",
    "cd -P analysis && cp a.txt b.txt",
    "cd analy* && cp a.txt b.txt",
    "cd $(echo /tmp) && cp a.txt b.txt",
    "\\cd /tmp && cp a.txt b.txt",
    "c''d /tmp && cp a.txt b.txt",
    "builtin cd /tmp && cp a.txt b.txt",
    "command cd /tmp && cp a.txt b.txt",
    "pushd /tmp && cp a.txt b.txt",
    "eval 'cd /tmp' && cp a.txt b.txt",
    "source x.sh && cp a.txt b.txt",
    "$C /tmp && cp a.txt b.txt",
    "CDPATH=/tmp cd analysis && cp a.txt b.txt",
    "cd(){ :; }; cd analysis && cp a.txt b.txt",
    "enable -n cd; cd analysis && cp a.txt b.txt",
    "trap 'cd /tmp' DEBUG; cp a.txt b.txt",
])
def test_a_directory_change_the_rules_cannot_see_makes_relative_operands_ask(ws, command):
    v = _ev(command, ws)
    cp = _cmd(v, "cp")
    assert cp.decision in ("ask", "deny"), (command, cp)
    assert v.decision in ("ask", "deny")


def test_cdpath_from_the_environment_stops_the_tracking(ws, monkeypatch):
    monkeypatch.setenv("CDPATH", "/tmp")
    cp = _cmd(_ev("cd analysis && cp a.txt b.txt", ws), "cp")
    assert cp.decision in ("ask", "deny"), cp


@pytest.mark.parametrize("command", [
    "cd analysis/pkg | zip ../a.zip .",
    "cd analysis/pkg & zip ../a.zip .",
    "cd analysis/pkg || zip ../a.zip .",
    "if true; then cd analysis/pkg; fi; zip ../a.zip .",
    "for d in 1; do cd analysis/pkg; done; zip ../a.zip .",
])
def test_constructs_with_no_known_order_count_as_an_unknown_directory(ws, command):
    z = _cmd(_ev(command, ws), "zip")
    assert z.decision in ("ask", "deny"), (command, z)


@pytest.mark.parametrize("command", [
    "cd analysis/pkg | cp a.txt b.txt",
    "cd analysis/pkg || cp a.txt b.txt",
    "cd analysis & cp a.txt b.txt",
])
def test_an_unknown_directory_asks_even_where_the_rule_would_allow(ws, command):
    cp = _cmd(_ev(command, ws), "cp")
    assert cp.decision == "ask", (command, cp)


def test_after_semicolon_the_starting_directory_is_checked_too(ws):
    """`;` 之后 cd 可能失败，命令就在原目录里跑。"""
    assert _ev("cd analysis/pkg; zip -qr ../out.zip .", ws).decision == "deny"
    assert _ev("cd analysis/pkg\nzip -qr ../out.zip .", ws).decision == "deny"
    # 两处都在工作区内就不算越界
    assert _cmd(_ev("cd ./analysis; cp a.txt b.txt", ws), "cp").decision == "allow"


def test_a_cd_also_moves_where_a_redirect_lands(ws):
    assert _ev("cd /tmp && echo x > out.txt", ws).decision == "deny"
    assert _ev("cd ./analysis/pkg && echo x > ../out.txt", ws).decision != "deny"
    # 整条语句的重定向在 cd 之前打开
    assert _ev("(cd ./analysis/pkg && zip -qr ../o.zip .) > ../log.txt", ws).decision == "deny"


def test_a_cd_through_a_link_follows_the_real_directory(ws, tmp_path):
    root = tmp_path / "ws"
    os.symlink(tmp_path / "outside", root / "out_link")
    os.symlink(root / "analysis" / "pkg" / "deep", root / "deep_link")
    assert _ev("cd out_link && zip -r x.zip a.txt", ws).decision == "deny"
    # bash 的 cd 按逻辑路径处理 `..`：deep_link/../.. 是工作区的上一级
    assert _ev("cd deep_link && cd ../.. && zip -r x.zip a.txt", ws).decision == "deny"
    # 逻辑与物理都在工作区内
    assert _ev("cd ./deep_link && zip -r ../y.zip .", ws).decision != "deny"


def test_a_command_substitution_in_the_command_name_is_tracked_too(ws, tmp_path):
    os.symlink(tmp_path / "outside", tmp_path / "ws" / "out_link")
    for command in ("$(cd ./out_link && echo x > o)", "echo $(cd ./out_link && echo x > o)"):
        v = _ev(command, ws)
        assert v.decision == "deny", (command, v)


def test_a_command_substitution_does_not_move_the_outer_directory(ws):
    cp = _cmd(_ev("x=$(cd /tmp && pwd) && cp a.txt b.txt", ws), "cp")
    assert cp.decision == "allow", cp


# ── 3. 文案：创建与解压分开，P4 回执 ────────────────────────────────────────

def test_extracting_outside_keeps_the_extract_text(ws):
    v = _ev("unzip /etc/x.zip -d /opt", ws)
    assert v.decision == "deny"
    assert _cmd(v, "unzip").reason == br.ARCHIVE_EXTRACT_OUTSIDE


@pytest.mark.parametrize("command", [
    "zip -qr ../out.zip .",
    "cd /tmp && zip -r ../x.zip .",
    "tar -czf ../x.tgz .",
])
def test_creating_an_archive_outside_says_so(ws, command):
    v = _ev(command, ws)
    assert v.decision == "deny"
    reason = _cmd(v, command.split(" && ")[-1].split()[0]).reason
    assert reason == br.ARCHIVE_CREATE_OUTSIDE
    assert "cd" in reason and "relative to the workspace root" in reason
    assert "extract" not in reason


def test_the_chinese_create_text_is_the_one_for_cards(ws):
    z = _cmd(_ev("cd $X && zip ../a.zip .", ws), "zip")
    assert z.decision == "ask" and z.reason == br.ARCHIVE_CREATE_UNSURE_ZH and CD_ZH in z.reason


@pytest.mark.parametrize("command,path", [
    ("zip -q x.zip /etc/hosts", "/etc/hosts"),
    ("tar -czf x.tgz /etc/hosts", "/etc/hosts"),
    ("cd ./analysis && zip -q out.zip ../../outside/a.txt", "../../outside/a.txt"),
])
def test_an_input_outside_is_not_called_the_output(ws, command, path):
    v = _ev(command, ws)
    assert v.decision == "deny"
    reason = _cmd(v, command.split(" && ")[-1].split()[0]).reason
    assert reason == br.ARCHIVE_INPUT_OUTSIDE.format(path=path)
    assert "output" not in reason


def test_a_whole_call_refused_says_nothing_ran(ws):
    dec = permissions.decide("bash", {"commands": "mkdir -p pkg && cd /tmp && zip -r ../x.zip ."},
                             {}, workspace_root=ws)
    assert dec.behavior == "deny"
    assert NOT_RUN in dec.reason
    # 询问与放行不带这一句
    dec = permissions.decide("bash", {"commands": "cd analysis/pkg && zip -qr ../out.zip ."},
                             {}, workspace_root=ws)
    assert dec.behavior == "ask" and NOT_RUN not in dec.reason
