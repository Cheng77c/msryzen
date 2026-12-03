"""P5-E1: user-name / path redaction, one adversarial sample per class (design §4.4)."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.redaction import Redactor

USER = "chengxi"


def _r(**kw) -> Redactor:
    base = dict(usernames=[USER, "admin"], home=r"C:\Users\chengxi", workspace=r"D:\ws\proj",
                app_root=r"C:\Program Files\App", hostnames=["LAB-PC7"])
    base.update(kw)
    return Redactor(**base)


CASES = [
    ("case-insensitive",         r"C:\USERS\CHENGXI\Docs\a.txt",               "~/Docs/a.txt"),
    ("mixed slashes",            r"C:/Users\chengxi/Docs\a.txt",               "~/Docs/a.txt"),
    ("8.3 short name",           r"C:\Users\CHENGX~1\Docs\a.txt",              "~/Docs/a.txt"),
    ("url encoded",              "C:%5CUsers%5Cchengxi%5Cz.txt",               "~/z.txt"),
    ("file:/// form",            "file:///C:/Users/chengxi/a%20b.txt",         "~/a b.txt"),
    ("file:/// non-ascii",       "file:///C:/Users/%E5%BC%A0%E4%B8%89%E4%B8%B0/a", "C:/<path>"),
    ("unc",                      r"\\labsrv\share\Users\chengxi\f.txt",        "<unc>/~/f.txt"),
    ("long prefix",              r"\\?\C:\Users\chengxi\f.txt",                "~/f.txt"),
    ("long unc prefix",          r"\\?\UNC\labsrv\share\Users\chengxi\f.txt",  "<unc>/~/f.txt"),
    ("wsl",                      "/mnt/c/Users/chengxi/x",                     "~/x"),
    ("common word user",         "/home/admin/x",                              "~/x"),
    ("workspace root",           r"D:\ws\proj\out\chengxi\a.tsv",              "<ws>/out/<user>/a.tsv"),
    ("app root",                 r"C:\Program Files\App\bin\t.exe",            "<app>/bin/t.exe"),
    ("other absolute path",      r"C:\Windows\System32\x.dll",                 "C:/<path>"),
    ("other user's home",        r"C:\Users\bob\x",                            "C:/<path>"),
    ("relative path component",  "out/chengxi/a.tsv",                          "out/<user>/a.tsv"),
    ("hostname component",       "out/LAB-PC7/a",                              "out/<host>/a"),
]


@pytest.mark.parametrize("name,raw,want", CASES, ids=[c[0] for c in CASES])
def test_path_class(name, raw, want):
    got = _r().path(raw)
    assert got == want
    assert USER not in got.casefold()


def test_cjk_user_name():
    r = Redactor(usernames=["张三丰"], home=r"C:\Users\张三丰")
    assert r.path(r"\\?\C:\Users\张三丰\数据\a.raw") == "~/数据/a.raw"
    assert "张三丰" not in r.path(r"D:\项目\张三丰\a.raw")


def test_short_user_name_only_by_home_prefix():
    r = Redactor(usernames=["ab"], home=r"C:\Users\ab")
    assert r.path(r"C:\Users\ab\x") == "~/x"                    # home prefix still applies
    assert r.path("out/ab/x") == "out/ab/x"                     # no by-name replacement under 3 chars


def test_whole_component_only_and_file_name_trade_off():
    r = _r()
    assert r.path("out/chengxi2/a") == "out/chengxi2/a"         # not a substring match
    assert r.path("out/chengxi.txt") == "out/chengxi.txt"       # file name that merely contains the user name stays


def test_argv_key_value_and_free_text():
    r = _r()
    got = r.argv([r"--db=C:\Users\chengxi\x.fa", "-o", "/home/chengxi/o", "--threads=4", "plain"])
    assert got == ["--db=~/x.fa", "-o", "~/o", "--threads=4", "plain"]
    assert "chengxi" not in r.text(r"failed at C:\Users\chengxi\a.txt and /mnt/c/Users/chengxi/b")


def test_from_env_reads_names_but_output_has_none(monkeypatch):
    monkeypatch.setenv("USERNAME", "Zebrafish9")
    monkeypatch.setenv("HOME", "/home/Zebrafish9")
    r = Redactor.from_env()
    assert r.path("/home/zebrafish9/data/a") == "~/data/a"


# FABLE-1 B1: each of the seven reviewed inputs has its own regression case.
B1_CASES = [
    ("review-parent-system", r"C:\Users\chengxi\..\..\Windows\System32\x.dll", "<path>"),
    ("review-parent-user", r"C:\Users\chengxi\..\bob\x", "<path>"),
    ("review-parent-workspace", r"D:\ws\proj\..\..\secret\x", "<path>"),
    ("review-file-parent", "file:///C:/Users/chengxi/..%2Fbob/x", "<path>"),
    ("review-volume", r"\\?\Volume{3b1a0000-1111-2222-3333-444444446666}\Users\chengxi\x", "<path>"),
    ("review-drive-relative", r"C:Users\chengxi\x", "<path>"),
    ("review-double-encoding", "C:%255CUsers%255Cchengxi%255Cz.txt", "~/z.txt"),
    ("relative-parent", r"..\..\Users\bob\x", "<path>"),
    ("posix-parent", "/home/chengxi/../bob/x", "<path>"),
    ("unc-parent", r"\\server\share\Users\chengxi\..\bob\x", "<path>"),
    ("unc-share-parent", r"\\server\..\Users\chengxi\x", "<path>"),
    ("device-volume", r"\\.\Volume{fake-machine-id}\Users\chengxi\x", "<path>"),
    ("unknown-device", r"\\?\GLOBALROOT\Device\fake-machine-id\x", "<path>"),
    ("drive-relative-name", "C:private", "<path>"),
    ("drive-only", "C:", "<path>"),
    ("triple-encoding", "C:%25255CUsers%25255Cchengxi%25255Cz.txt", "~/z.txt"),
    ("encoded-parent", "C:%255CUsers%255Cchengxi%255C%252E%252E%255Cbob%255Cx", "<path>"),
    ("encoded-file-drive", "file:///C%253A%252FUsers%252Fchengxi%252Fx", "~/x"),
    ("encoded-volume", "%255C%255C%253F%255CVolume%257Bfake-id%257D%255Cx", "<path>"),
    # Round 6: decoding stops at 4 layers (linear cost); a deeper tower is not a path we can classify.
    ("deep-encoding", "C:%" + "25" * 32 + "5CUsers%5Cchengxi%5Cx", "<path>"),
    ("four-layer-encoding", "C:%2525255CUsers%5Cchengxi%5Cx", "~/x"),
]


@pytest.mark.parametrize("name,raw,want", B1_CASES, ids=[c[0] for c in B1_CASES])
def test_b1_unclassified_and_encoded_paths(name, raw, want):
    assert _r().path(raw) == want
