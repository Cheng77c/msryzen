"""securehome: private, immutable, ACL-protected component home directories.

D159 (cx review of desk-D158, full text /share/jubao/c3-logs/d158/cx-review.md).
Prior code copied database/tool binaries into a shared, default-ACL location under %PROGRAMDATA%
or %SystemDrive%, then tightened permissions with two `icacls` commands after
the fact. cx found that approach unfixable in place, not just buggy:

  * an `icacls /grant:r` exit code of 0 is not proof of exclusive access — it
    replaces the grants for the principals it names, but does not remove an
    attacker's own *earlier* explicit grant on a directory they created first
    (point 1), and ownership was never even inspected;
  * files were reachable (copied in, world-writable ACL still in effect)
    before the ACL commands ran, a window another account's open handle can
    survive past (point 2);
  * the cleanup that removed non-manifest files followed `stat`, which
    resolves a reparse point — a junction planted in the home would make it
    walk (and delete under) whatever the junction points at (point 3);
  * the location was shared by content and *not* by content-hash, so an
    upgrade with a same-numbered but different component could destructively
    edit a directory a still-live `previous` generation depends on (point 4).

The fix is not a better `icacls` invocation; it is to never again treat "a
directory some copy landed in" as something we can retroactively secure or
safely delete into. Every private home this module creates is named for its
own content (caller-supplied path, already including component+version+the
first 16 hex digits of a sha256 over the manifest's `<hash>  <rel>` lines,
and a short hash of the owner SID — computed by the caller, native.ts, which
already has the manifest and needs the name before it can even ask Windows
anything) and gets a *protected*, non-inherited DACL of exactly four ACEs at
the moment `CreateDirectoryW` makes it, before anything is copied in. A path
that already exists under that name is never adopted on trust: `verify`
inspects its real owner and DACL and refuses (leaving it untouched — this
module never deletes or modifies a directory it did not itself just create)
unless they already match exactly.

Run by the bundled, PSF-signed ``python.exe`` with ``-I`` through the launcher
(``--kind task``), like ``winlaunch.py`` and ``sacprobe.py``: standard library
only (plus ``ctypes`` for the Windows security APIs), one JSON object on
stdout (ASCII, ``\\u`` escapes), exit status 0 unless the arguments themselves
are wrong — a security decision (denied, not reusable, create failed) is a
normal *result*, not a script failure, so callers can always read stdout.

    python.exe -I securehome.py whoami
        {"sid": "S-1-5-21-...-1001"}
        The current process token's user SID (TokenUser), as a string — not
        the account name. A domain account's same-named local account may not
        exist, or may belong to someone else entirely (cx review point 5);
        resolving the token's own SID has no such ambiguity.

    python.exe -I securehome.py create PATH --owner-sid SID
        {"ok": true} | {"ok": false, "error": str}
        Creates PATH — the parent directory must already exist — with a
        protected (``D:P``), non-inherited DACL of exactly four ACEs: SYSTEM
        full control, Administrators full control, SID full control, and
        BUILTIN\\Users read+execute, the last two inheritable to whatever is
        later copied in ((OI)(CI)); owner is set to SID at creation. Fails
        with ``ok: false`` (PATH left exactly as it was — not touched, not
        adopted) if PATH already exists; callers must `verify` an existing
        path themselves and pick a different name rather than call `create`
        on top of it.

    python.exe -I securehome.py verify PATH --owner-sid SID
        {"exists": bool, "is_directory": bool, "reparse_point": bool,
         "owner_sid": str|null, "protected": bool|null,
         "aces": [{"sid": str|null, "mask": int|null}]|null,
         "reusable": bool, "reason": str}
        Whether PATH is safe to treat as one of our own private homes, i.e.
        exactly what `create` would have produced for SID: not a reparse
        point or symlink (a junction here would let a later sha256 walk or a
        future cleanup follow it outside PATH — cx review point 3), owned by
        SID, DACL-protected, and carrying precisely the four ACEs above — no
        more, no fewer (cx review point 1: an attacker's own earlier grant on
        a directory they created must make this *false*, not merely absent
        from what `icacls` was asked to add). Never modifies or deletes PATH;
        `reusable: false` just means the caller must use a different name.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ── pure logic (unit-tested on Linux; tests/runtime/test_securehome.py) ─────

#: NT AUTHORITY\SYSTEM, BUILTIN\Administrators, BUILTIN\Users — well-known SIDs,
#: not localized display names (desk-D158 already used these for the same reason).
SYSTEM_SID = "S-1-5-18"
ADMINS_SID = "S-1-5-32-544"
USERS_SID = "S-1-5-32-545"

#: SDDL rights abbreviations `create`'s SDDL string is built from.
FULL_CONTROL_SDDL = "FA"
READ_EXECUTE_SDDL = "0x1200a9"  # FILE_GENERIC_READ | FILE_GENERIC_EXECUTE

#: The same two rights as the numeric mask a real DACL read-back reports
#: (GetAce's ACCESS_ALLOWED_ACE.Mask) — `can_reuse` compares against these,
#: never against the SDDL text (a real ACL never contains SDDL syntax).
FULL_CONTROL_MASK = 0x1F01FF
READ_EXECUTE_MASK = 0x1200A9


def expected_aces(owner_sid: str) -> list[tuple[str, str]]:
    """The exact four (SID, SDDL-rights) pairs `create`'s DACL is built from, in
    the order the SDDL string lists them. Order is not meaningful once the DACL
    is real (Windows is free to store/report Allow ACEs on distinct principals
    in any order); `verify` compares the *set* `expected_ace_masks` returns."""
    return [
        (SYSTEM_SID, FULL_CONTROL_SDDL),
        (ADMINS_SID, FULL_CONTROL_SDDL),
        (owner_sid, FULL_CONTROL_SDDL),
        (USERS_SID, READ_EXECUTE_SDDL),
    ]


def expected_ace_masks(owner_sid: str) -> set[tuple[str, int]]:
    return {
        (SYSTEM_SID, FULL_CONTROL_MASK),
        (ADMINS_SID, FULL_CONTROL_MASK),
        (owner_sid, FULL_CONTROL_MASK),
        (USERS_SID, READ_EXECUTE_MASK),
    }


def expected_sddl(owner_sid: str) -> str:
    """``O:<owner>D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;<owner>)(A;OICI;0x1200a9;;;BU)``:
    owner is SID, the DACL is protected (``P`` — not inherited from the parent,
    so a hostile parent ACL cannot leak in) and non-inheriting-from-above, and
    every ACE it carries is (OI)(CI) so files/subdirectories later copied in
    inherit the same four rights without a second pass (desk-D158's `/reset /T`
    step no longer exists because nothing is ever copied in before this DACL
    is already in place)."""
    aces = "".join(f"(A;OICI;{rights};;;{sid})" for sid, rights in expected_aces(owner_sid))
    return f"O:{owner_sid}D:P{aces}"


ERROR_ALREADY_EXISTS = 183


def private_dir_aces(owner_sid: str) -> list[tuple[str, str]]:
    """Return owner-only ACE list (SYSTEM, Administrators, owner; excludes BUILTIN\\Users)."""
    return [
        (SYSTEM_SID, FULL_CONTROL_SDDL),
        (ADMINS_SID, FULL_CONTROL_SDDL),
        (owner_sid, FULL_CONTROL_SDDL),
    ]


def private_dir_ace_masks(owner_sid: str) -> set[tuple[str, int]]:
    """Return the numeric (SID, access mask) set expected for an owner-only private dir."""
    return {
        (SYSTEM_SID, FULL_CONTROL_MASK),
        (ADMINS_SID, FULL_CONTROL_MASK),
        (owner_sid, FULL_CONTROL_MASK),
    }


def private_dir_sddl(owner_sid: str) -> str:
    """Build protected SDDL allowing SYSTEM, Administrators, and ``owner_sid`` full control."""
    aces = "".join(f"(A;OICI;{rights};;;{sid})" for sid, rights in private_dir_aces(owner_sid))
    return f"O:{owner_sid}D:P{aces}"


def can_use_private_dir(info: dict, owner_sid: str) -> tuple[bool, str]:
    """Validate queried security info against owner-only private directory policy."""
    if not info.get("exists", True):
        return False, "directory does not exist"
    if info.get("reparse_point"):
        return False, "path is a symlink or reparse point"
    if not info.get("is_directory", True):
        return False, "path is not a directory"
    if info.get("owner_sid") != owner_sid:
        return False, "directory is not owned by current user"
    if not info.get("protected"):
        return False, "DACL is not protected against parent inheritance"
    aces = {(a.get("sid"), a.get("mask")) for a in (info.get("aces") or [])}
    if aces != private_dir_ace_masks(owner_sid):
        return False, "DACL does not match private owner-only policy"
    return True, "acl private"


def can_reuse(info: dict, owner_sid: str) -> tuple[bool, str]:
    """Whether an *existing* directory described by `info` (verify's own shape,
    minus "reusable"/"reason" — see the module docstring) may be adopted as one
    of our private homes for `owner_sid`. Every check independently blocks
    reuse and none of them ever mutates or deletes anything; a caller that gets
    ``False`` here must pick a different name and create fresh, never patch up
    or delete what it found (cx review point 1: treating a partial match, or an
    exit code, as good enough is exactly the bug being fixed)."""
    if not info.get("exists", True):
        return False, "目录不存在"
    if info.get("reparse_point"):
        return False, "是重解析点或符号链接，可能指向别处"
    if not info.get("is_directory", True):
        return False, "不是目录"
    if info.get("owner_sid") != owner_sid:
        return False, "所有者不是当前用户"
    if not info.get("protected"):
        return False, "DACL 未被保护，可能仍继承自父目录"
    aces = {(a.get("sid"), a.get("mask")) for a in (info.get("aces") or [])}
    if aces != expected_ace_masks(owner_sid):
        return False, "DACL 与期望不完全一致（缺少或多出授权项）"
    return True, ""


# ── Windows (real syscalls; exercised on winpc — see D159 handoff for the log) ─

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes as W

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)

    SDDL_REVISION_1 = 1
    TOKEN_QUERY = 0x0008
    TokenUser = 1
    SE_FILE_OBJECT = 1
    OWNER_SECURITY_INFORMATION = 0x1
    DACL_SECURITY_INFORMATION = 0x4
    SE_DACL_PROTECTED = 0x1000
    FILE_ATTRIBUTE_REPARSE_POINT = 0x400
    FILE_ATTRIBUTE_DIRECTORY = 0x10
    INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
    ACCESS_ALLOWED_ACE_TYPE = 0
    AclSizeInformation = 2

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", W.DWORD)]

    class SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("nLength", W.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                    ("bInheritHandle", W.BOOL)]

    class ACE_HEADER(ctypes.Structure):
        _fields_ = [("AceType", ctypes.c_ubyte), ("AceFlags", ctypes.c_ubyte), ("AceSize", W.WORD)]

    class ACL_SIZE_INFORMATION(ctypes.Structure):
        _fields_ = [("AceCount", W.DWORD), ("AclBytesInUse", W.DWORD), ("AclBytesFree", W.DWORD)]

    def _sig(dll, name, res, *argtypes):
        f = getattr(dll, name)
        f.restype, f.argtypes = res, list(argtypes)
        return f

    _GetCurrentProcess = _sig(k32, "GetCurrentProcess", W.HANDLE)
    _CloseHandle = _sig(k32, "CloseHandle", W.BOOL, W.HANDLE)
    _CreateDirectoryW = _sig(k32, "CreateDirectoryW", W.BOOL, W.LPCWSTR, ctypes.POINTER(SECURITY_ATTRIBUTES))
    _GetFileAttributesW = _sig(k32, "GetFileAttributesW", W.DWORD, W.LPCWSTR)
    _LocalFree = _sig(k32, "LocalFree", ctypes.c_void_p, ctypes.c_void_p)
    _OpenProcessToken = _sig(adv, "OpenProcessToken", W.BOOL, W.HANDLE, W.DWORD, ctypes.POINTER(W.HANDLE))
    _GetTokenInformation = _sig(adv, "GetTokenInformation", W.BOOL, W.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                 W.DWORD, ctypes.POINTER(W.DWORD))
    _ConvertSidToStringSidW = _sig(adv, "ConvertSidToStringSidW", W.BOOL, ctypes.c_void_p, ctypes.POINTER(W.LPWSTR))
    _ConvertSD = _sig(adv, "ConvertStringSecurityDescriptorToSecurityDescriptorW", W.BOOL, W.LPCWSTR, W.DWORD,
                       ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(W.DWORD))
    _GetNamedSecurityInfoW = _sig(adv, "GetNamedSecurityInfoW", W.DWORD, W.LPCWSTR, ctypes.c_int, W.DWORD,
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(ctypes.c_void_p))
    _GetSecurityDescriptorControl = _sig(adv, "GetSecurityDescriptorControl", W.BOOL, ctypes.c_void_p,
                                          ctypes.POINTER(W.WORD), ctypes.POINTER(W.DWORD))
    _GetAclInformation = _sig(adv, "GetAclInformation", W.BOOL, ctypes.c_void_p, ctypes.c_void_p, W.DWORD,
                               ctypes.c_int)
    _GetAce = _sig(adv, "GetAce", W.BOOL, ctypes.c_void_p, W.DWORD, ctypes.POINTER(ctypes.c_void_p))


class WinError(OSError):
    def __init__(self, what: str, code: int | None = None) -> None:
        if code is None:
            code = ctypes.get_last_error()
        super().__init__(f"{what}：{ctypes.FormatError(code).strip()}（错误 {code}）")
        self.code = code


def _check(ok, what: str):
    if not ok:
        raise WinError(what)
    return ok


def _current_user_sid() -> str:
    """TokenUser of the current process's own token, as a string SID."""
    cur = W.HANDLE()
    _check(_OpenProcessToken(_GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(cur)), "OpenProcessToken")
    try:
        n = W.DWORD()
        _GetTokenInformation(cur, TokenUser, None, 0, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        _check(_GetTokenInformation(cur, TokenUser, buf, n, ctypes.byref(n)), "GetTokenInformation(User)")
        sid = SID_AND_ATTRIBUTES.from_buffer(buf).Sid
        s = W.LPWSTR()
        _check(_ConvertSidToStringSidW(sid, ctypes.byref(s)), "ConvertSidToStringSid")
        text = s.value
        _LocalFree(s)
        return text
    finally:
        _CloseHandle(cur)


def _create_dir_with_sddl(path: str, sddl: str) -> None:
    sd = ctypes.c_void_p()
    _check(_ConvertSD(sddl, SDDL_REVISION_1, ctypes.byref(sd), None),
           "ConvertStringSecurityDescriptorToSecurityDescriptor")
    try:
        sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), sd, False)
        _check(_CreateDirectoryW(path, ctypes.byref(sa)), f"CreateDirectoryW({path})")
    finally:
        _LocalFree(sd)


def _create_protected_dir(path: str, owner_sid: str) -> None:
    """CreateDirectoryW with a security descriptor already attached — the DACL
    is in effect from the instant the object exists, so there is no window
    (cx review point 2) between "directory exists" and "directory is locked
    down" for another account's open handle to land in. Raises WinError,
    including when `path` already exists (ERROR_ALREADY_EXISTS): callers must
    `verify` an existing path themselves rather than call this on top of it —
    this function never adopts, inspects, or touches a pre-existing object."""
    _create_dir_with_sddl(path, expected_sddl(owner_sid))


def _ensure_new_private_dir(target: Path, owner_sid: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        _create_dir_with_sddl(os.fspath(target), private_dir_sddl(owner_sid))
    except WinError as exc:
        if exc.code != ERROR_ALREADY_EXISTS:
            raise PermissionError(f"cannot create private directory {target}: {exc}") from exc


def verify_private_dir(path: str | os.PathLike[str], *, owner_sid: str | None = None) -> tuple[bool, str]:
    """Verify ``path`` on Windows is an owner-only ACL-protected directory."""
    if sys.platform != "win32":
        raise NotImplementedError("securehome private dir verification is Windows-only")
    sid = owner_sid or _current_user_sid()
    return can_use_private_dir(_query_security(os.fspath(path)), sid)


def create_private_dir(path: str | os.PathLike[str], *, owner_sid: str | None = None) -> None:
    """Create ``path`` on Windows with owner-only protected DACL and verify its ACL."""
    if sys.platform != "win32":
        raise NotImplementedError("securehome private dir creation is Windows-only")
    target = Path(path)
    info = _query_security(os.fspath(target))
    if info.get("reparse_point"):
        raise PermissionError(f"refusing symlink or reparse point for private directory: {target}")
    sid = owner_sid or _current_user_sid()
    if not info.get("exists"):
        _ensure_new_private_dir(target, sid)
    ok, reason = verify_private_dir(target, owner_sid=sid)
    if not ok:
        raise PermissionError(f"private directory check failed for {target}: {reason}")


def _read_aces(dacl) -> list[dict]:
    info = ACL_SIZE_INFORMATION()
    _check(_GetAclInformation(dacl, ctypes.byref(info), ctypes.sizeof(info), AclSizeInformation),
           "GetAclInformation")
    out: list[dict] = []
    for i in range(info.AceCount):
        ace_ptr = ctypes.c_void_p()
        _check(_GetAce(dacl, i, ctypes.byref(ace_ptr)), f"GetAce({i})")
        header = ACE_HEADER.from_address(ace_ptr.value)
        if header.AceType != ACCESS_ALLOWED_ACE_TYPE:
            # 不是普通的允许型 ACE（拒绝型、审计型……）：期望的四条都是允许型，
            # 出现别的类型本身就够不上「与期望完全一致」，原样记下类型供诊断
            out.append({"sid": None, "mask": None, "type": header.AceType})
            continue
        mask = ctypes.c_uint32.from_address(ace_ptr.value + ctypes.sizeof(ACE_HEADER)).value
        sid_addr = ace_ptr.value + ctypes.sizeof(ACE_HEADER) + ctypes.sizeof(ctypes.c_uint32)
        s = W.LPWSTR()
        sid_str = None
        if _ConvertSidToStringSidW(ctypes.c_void_p(sid_addr), ctypes.byref(s)):
            sid_str = s.value
            _LocalFree(s)
        out.append({"sid": sid_str, "mask": mask})
    return out


def _query_security(path: str) -> dict:
    """`verify`'s raw material: never raises for "this path is not usable" —
    that is a normal, expected outcome (`can_reuse` decides what it means)."""
    attrs = _GetFileAttributesW(path)
    if attrs == INVALID_FILE_ATTRIBUTES:
        return {"exists": False}
    info: dict = {
        "exists": True,
        "reparse_point": bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT),
        "is_directory": bool(attrs & FILE_ATTRIBUTE_DIRECTORY),
    }
    if info["reparse_point"] or not info["is_directory"]:
        # 重解析点或者根本不是目录：不必也不该去读它的 owner/DACL——
        # 一个联接点可能指向别处，跟着它去读安全描述符已经是在信任它了
        return info
    owner, dacl, sd = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    rc = _GetNamedSecurityInfoW(path, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                                 ctypes.byref(owner), None, ctypes.byref(dacl), None, ctypes.byref(sd))
    if rc != 0:
        info["error"] = f"GetNamedSecurityInfo 失败（错误 {rc}）"
        return info
    try:
        s = W.LPWSTR()
        if _ConvertSidToStringSidW(owner, ctypes.byref(s)):
            info["owner_sid"] = s.value
            _LocalFree(s)
        control, rev = W.WORD(), W.DWORD()
        if _GetSecurityDescriptorControl(sd, ctypes.byref(control), ctypes.byref(rev)):
            info["protected"] = bool(control.value & SE_DACL_PROTECTED)
        info["aces"] = _read_aces(dacl)
    finally:
        _LocalFree(sd)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="securehome")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("whoami")
    c = sub.add_parser("create")
    c.add_argument("path")
    c.add_argument("--owner-sid", required=True)
    v = sub.add_parser("verify")
    v.add_argument("path")
    v.add_argument("--owner-sid", required=True)
    a = ap.parse_args(argv)
    if sys.platform != "win32":
        sys.stdout.write(json.dumps({"ok": False, "error": "securehome 只在 Windows 上运行"}) + "\n")
        return 0
    if a.cmd == "whoami":
        out: dict = {"sid": _current_user_sid()}
    elif a.cmd == "create":
        try:
            _create_protected_dir(a.path, a.owner_sid)
            out = {"ok": True}
        except OSError as e:
            out = {"ok": False, "error": str(e)}
    else:
        info = _query_security(a.path)
        ok, reason = can_reuse(info, a.owner_sid)
        out = {**info, "reusable": ok, "reason": reason}
    sys.stdout.write(json.dumps(out, ensure_ascii=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
