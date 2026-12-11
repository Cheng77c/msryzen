"""D159: the shell's private-home security-descriptor helper (platform_layer/securehome.py).

The real Windows calls (CreateDirectoryW with a security descriptor,
GetNamedSecurityInfoW, ACE enumeration) are exercised on winpc — see the D159
handoff for that log. Here is the platform-independent decision logic:
`can_reuse` is the one place that must reject a directory an attacker could
have pre-created (cx review of desk-D158, points 1 and 3), so every one of
its checks gets its own test, each proven to actually matter by flipping only
that one field.
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.platform_layer import securehome as sh

OWNER = "S-1-5-21-111-222-333-1001"
ATTACKER = "S-1-5-21-999-888-777-500"


def _good_info() -> dict:
    """Exactly what `_query_security` would report for a directory `create` just
    made for OWNER: not a reparse point, is a directory, owned by OWNER,
    protected DACL, and precisely the four expected ACEs."""
    return {
        "exists": True,
        "reparse_point": False,
        "is_directory": True,
        "owner_sid": OWNER,
        "protected": True,
        "aces": [{"sid": sid, "mask": mask} for sid, mask in sh.expected_ace_masks(OWNER)],
    }


def test_expected_sddl_is_protected_and_carries_exactly_the_four_aces():
    sddl = sh.expected_sddl(OWNER)
    assert sddl.startswith(f"O:{OWNER}D:P(")
    for sid, rights in sh.expected_aces(OWNER):
        assert f"(A;OICI;{rights};;;{sid})" in sddl
    # 恰好四条：不多不少
    assert sddl.count("(A;OICI;") == 4


def test_a_freshly_created_directory_is_reusable_by_its_own_owner():
    ok, reason = sh.can_reuse(_good_info(), OWNER)
    assert ok, reason
    assert reason == ""


def test_missing_directory_is_not_reusable():
    ok, reason = sh.can_reuse({"exists": False}, OWNER)
    assert not ok
    assert "不存在" in reason


def test_reparse_point_is_never_reusable_even_with_a_perfect_acl():
    # cx review point 3: a junction defeats path-based containment for anything
    # that follows — can_reuse must refuse before ever looking at owner/DACL
    info = {**_good_info(), "reparse_point": True}
    ok, reason = sh.can_reuse(info, OWNER)
    assert not ok
    assert "重解析点" in reason


def test_a_plain_file_is_not_reusable():
    info = {**_good_info(), "is_directory": False}
    ok, _ = sh.can_reuse(info, OWNER)
    assert not ok


def test_wrong_owner_is_not_reusable_even_with_a_perfect_acl():
    # cx review point 5 (adjacent): whoever holds the SID matters, not the ACL shape alone
    info = {**_good_info(), "owner_sid": ATTACKER}
    ok, reason = sh.can_reuse(info, OWNER)
    assert not ok
    assert "所有者" in reason


def test_unprotected_dacl_is_not_reusable_even_with_the_right_aces():
    # inherited-only ACEs happen to look identical in content but did not come
    # from *our* create — a hostile parent's ACL could produce the same four
    info = {**_good_info(), "protected": False}
    ok, reason = sh.can_reuse(info, OWNER)
    assert not ok
    assert "继承" in reason


def test_an_attackers_own_earlier_grant_makes_the_acl_not_match_exactly():
    # cx review point 1: icacls /grant:r does not strip a principal's earlier
    # explicit grant — the DACL then carries a fifth ACE the attacker put there
    info = _good_info()
    info["aces"] = info["aces"] + [{"sid": ATTACKER, "mask": sh.FULL_CONTROL_MASK}]
    ok, reason = sh.can_reuse(info, OWNER)
    assert not ok
    assert "不完全一致" in reason


def test_a_missing_ace_is_not_reusable():
    info = _good_info()
    info["aces"] = info["aces"][:-1]
    ok, _ = sh.can_reuse(info, OWNER)
    assert not ok


def test_a_weakened_right_on_one_of_the_four_principals_is_not_reusable():
    # 同一批 SID，但把 Users 的只读执行换成了完全控制：集合比较必须按 (sid, mask) 一起看
    info = _good_info()
    info["aces"] = [
        {"sid": sid, "mask": (sh.FULL_CONTROL_MASK if sid == sh.USERS_SID else mask)}
        for sid, mask in ((a["sid"], a["mask"]) for a in info["aces"])
    ]
    ok, _ = sh.can_reuse(info, OWNER)
    assert not ok


def test_full_control_and_read_execute_are_the_real_distinct_windows_masks():
    # 钉死具体数值，不能只靠自洽比较（否则改动 mask 常量、两头一起变，测试也看不出来）：
    # 0x1F01FF 是 FILE_ALL_ACCESS，0x1200A9 是 FILE_GENERIC_READ|FILE_GENERIC_EXECUTE
    assert sh.FULL_CONTROL_MASK == 0x1F01FF
    assert sh.READ_EXECUTE_MASK == 0x1200A9
    assert sh.FULL_CONTROL_MASK != sh.READ_EXECUTE_MASK


def test_users_getting_full_control_instead_of_read_execute_is_not_reusable():
    # BUILTIN\Users 被错配成完全控制：即便所有 SID 都对，也不能算「与期望一致」
    info = _good_info()
    info["aces"] = [
        {"sid": a["sid"], "mask": (sh.FULL_CONTROL_MASK if a["sid"] == sh.USERS_SID else a["mask"])}
        for a in info["aces"]
    ]
    assert any(a["sid"] == sh.USERS_SID and a["mask"] == sh.READ_EXECUTE_MASK for a in _good_info()["aces"])
    ok, _ = sh.can_reuse(info, OWNER)
    assert not ok


def test_expected_sddl_dacl_is_protected():
    assert ":P(" in sh.expected_sddl(OWNER)


def test_ace_order_does_not_matter():
    info = _good_info()
    info["aces"] = list(reversed(info["aces"]))
    ok, reason = sh.can_reuse(info, OWNER)
    assert ok, reason


def _good_private_dir_info() -> dict:
    return {
        "exists": True,
        "reparse_point": False,
        "is_directory": True,
        "owner_sid": OWNER,
        "protected": True,
        "aces": [{"sid": sid, "mask": mask} for sid, mask in sh.private_dir_ace_masks(OWNER)],
    }


def test_private_dir_sddl_is_protected_and_owner_only_three_aces() -> None:
    sddl = sh.private_dir_sddl(OWNER)
    assert sddl.startswith(f"O:{OWNER}D:P(")
    assert sddl.count("(A;OICI;") == 3
    for sid in (sh.SYSTEM_SID, sh.ADMINS_SID, OWNER):
        assert f"(A;OICI;{sh.FULL_CONTROL_SDDL};;;{sid})" in sddl
    assert sh.USERS_SID not in sddl


def test_can_use_private_dir_contracts() -> None:
    ok, _ = sh.can_use_private_dir(_good_private_dir_info(), OWNER)
    assert ok is True

    bad_cases = [
        {"exists": False},
        {**_good_private_dir_info(), "reparse_point": True},
        {**_good_private_dir_info(), "is_directory": False},
        {**_good_private_dir_info(), "owner_sid": ATTACKER},
        {**_good_private_dir_info(), "protected": False},
        {**_good_private_dir_info(), "aces": _good_info()["aces"]},
        {
            **_good_private_dir_info(),
            "aces": _good_private_dir_info()["aces"] + [{"sid": ATTACKER, "mask": sh.FULL_CONTROL_MASK}],
        },
    ]
    for case in bad_cases:
        allowed, reason = sh.can_use_private_dir(case, OWNER)
        assert allowed is False and reason


def test_launcher_posix_delegates_private_dir_to_securehome_on_windows(monkeypatch, tmp_path: Path) -> None:
    from topdown_agent.platform_layer import launcher_posix

    calls: list[tuple[str, Path]] = []
    monkeypatch.setattr(launcher_posix, "IS_WINDOWS", True)
    monkeypatch.setattr(sh, "create_private_dir", lambda p: calls.append(("create", Path(p))))
    monkeypatch.setattr(sh, "verify_private_dir", lambda p: (calls.append(("verify", Path(p))) is None, "ok"))

    target = tmp_path / "priv_win"
    launcher_posix.ensure_private_dir(target)
    ok, reason = launcher_posix.check_private_dir_mode(target)
    assert (ok, reason) == (True, "ok")
    assert calls == [("create", target), ("verify", target)]
