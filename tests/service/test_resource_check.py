"""G3-5: format checks of the reference files and the hints beside them (P3-C2).

Per kind of file (PTM file, FASTA, annotation) at least three malformed samples are refused
with the file and the line named, and one well-formed sample passes. Domain findings are hints.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import resource_check as rc

GOOD_PTM = "# comment\nPhospho,79.966331,STY,any,21\nAcetyl,42.010565,K,N-term,1\n"
BAD_PTM = {
    "four_columns": ("Acetyl,42.010565,K,N-term\n", "第 1 行", "5 列"),
    "bad_position": ("Phospho,79.966331,STY,middle,21\n", "第 1 行", "位置"),
    "mass_not_a_number": ("# c\nPhospho,seventy,STY,any,21\n", "第 2 行", "数字"),
    "space_separated": ("42.010565 Acetylation K\n", "第 1 行", "5 列"),
    "no_rows": ("# only a comment\n\n", "文件 f.txt", "没有任何修饰行"),
}
GOOD_FASTA = ">sp|P1|A_HUMAN a protein\nMKVLAAGIVG\nLLLAQ*\n>sp|P2|B_HUMAN\nMSTNPKPQRK\n"
BAD_FASTA = {
    "empty_file": ("", "文件为空"),
    "no_header_first": ("MKVLAAGIVG\n>sp|P2|B\nMSTN\n", "第 1 行"),
    "header_without_id": (">sp|P1|A\nMKV\n>\nMSTN\n", "第 3 行"),
    "empty_record": (">sp|P1|A\n>sp|P2|B\nMSTN\n", "第 1 行"),
    "empty_last_record": (">sp|P1|A\nMKV\n>sp|P2|B\n", "第 3 行"),
    "illegal_chars": (">sp|P1|A\nMKV12$\n", "第 2 行"),
}
GOOD_ANNOT = "".join(f"{c} {n}\n" for c, n in zip(
    ("126", "127N", "127C", "128N", "128C", "129N", "129C", "130N", "130C", "131"),
    ("c1", "c2", "c3", "t1", "t2", "t3", "t4", "t5", "t6", "pool")))


def _w(tmp_path: Path, text: str, name: str = "f.txt") -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_a_wellformed_ptm_file_passes(tmp_path: Path) -> None:
    assert rc.check_ptm_file(_w(tmp_path, GOOD_PTM)) == []


@pytest.mark.parametrize("name", list(BAD_PTM))
def test_a_malformed_ptm_file_is_refused_with_its_line(tmp_path: Path, name: str) -> None:
    text, where, why = BAD_PTM[name]
    found = rc.check_ptm_file(_w(tmp_path, text))
    assert found and all(f.blocking and f.code == "PTM_FILE_INVALID" for f in found)
    assert "文件 f.txt" in found[0].message and where in found[0].message and why in found[0].message


def test_a_wellformed_fasta_passes(tmp_path: Path) -> None:
    assert rc.check_fasta(_w(tmp_path, GOOD_FASTA, "db.fasta")) == []


@pytest.mark.parametrize("name", list(BAD_FASTA))
def test_a_malformed_fasta_is_refused_with_its_line(tmp_path: Path, name: str) -> None:
    text, where = BAD_FASTA[name]
    found = rc.check_fasta(_w(tmp_path, text, "db.fasta"))
    assert found and all(f.blocking and f.code == "FASTA_INVALID" for f in found), found
    assert "db.fasta" in found[0].message and where in found[0].message
    assert "TopPIC" not in found[0].message


def test_fasta_format_errors_are_capped(tmp_path: Path) -> None:
    found = rc.check_fasta(_w(tmp_path, ">a\n" + "1\n" * 40, "db.fasta"))
    assert len(found) == rc.MAX_LISTED + 1 and "另有" in found[-1].message


def test_only_the_head_of_a_huge_fasta_is_parsed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rc, "FASTA_HEAD_BYTES", 64)
    rec = "".join(f">p{i}\nMKV\n" for i in range(40))
    # a truncated last record is not an error; a fault beyond the read limit is not reached
    assert rc.check_fasta(_w(tmp_path, rec + ">late\n12345\n", "big.fasta")) == []
    assert rc.check_fasta(_w(tmp_path, "MKV\n" + rec, "big2.fasta"))   # a fault inside the head


def test_a_wellformed_annotation_passes(tmp_path: Path) -> None:
    assert rc.check_annotation(_w(tmp_path, GOOD_ANNOT), plex=10, ref_tag="pool") == []


BAD_ANNOT = {
    "one_column": ("126\n127N\n", "第 1 行", "应为 2 列"),
    "comma_separated": ("126,control\n127N,treat\n", "第 1 行", "逗号"),
    "three_columns": ("126 control 1\n", "第 1 行", "应为 2 列"),
    "second_line_bad": ("126 control\n127N\n", "第 2 行", "应为 2 列"),
    "comment_only": ("# nothing\n", "文件 f.txt", "没有任何"),
}


@pytest.mark.parametrize("name", list(BAD_ANNOT))
def test_a_malformed_annotation_is_refused_with_its_line(tmp_path: Path, name: str) -> None:
    text, where, why = BAD_ANNOT[name]
    found = rc.check_annotation(_w(tmp_path, text))
    assert found and all(f.blocking and f.code == "ANNOTATION_INVALID" for f in found)
    assert where in found[0].message and why in found[0].message


def test_domain_findings_are_hints_and_never_blocking(tmp_path: Path) -> None:
    # channels outside a 10-plex, no reference sample with add_Ref disabled
    found = rc.check_annotation(_w(tmp_path, "126 a\n132N b\n"), plex=10, ref_tag="pool", add_ref=-1)
    codes = {f.code for f in found}
    assert {"TMT_CHANNEL_MISMATCH", "TMT_REF_MISSING"} <= codes and not any(f.blocking for f in found)
    # plex count differs from the channels given
    assert {f.code for f in rc.check_annotation(_w(tmp_path, GOOD_ANNOT), plex=16, ref_tag="pool")} \
        == {"TMT_CHANNEL_MISMATCH"}
    # an artificial reference makes a missing "pool" fine
    assert rc.check_annotation(_w(tmp_path, "126 a\n127 b\n"), plex=6, add_ref=0) \
        == [rc.Finding("TMT_CHANNEL_MISMATCH", "文件 f.txt：共 2 个通道，步骤参数 channel_num 为 6；不影响本次运行", False)]


def test_fasta_hints(tmp_path: Path) -> None:
    dup = rc.check_fasta(_w(tmp_path, ">P1\nMKV\n>P1\nMSTN\n", "d.fasta"))
    assert [f.code for f in dup] == ["FASTA_DUPLICATE_ID"] and not dup[0].blocking
    has = ">P1\nMKV\n>rev_P1\nVKM\n"
    found = rc.check_fasta(_w(tmp_path, has, "h.fasta"), {"s1": "DECOY_"}, ["db"])
    assert {f.code for f in found} == {"FASTA_HAS_DECOY", "DECOY_PREFIX_MISMATCH"}
    by_code = {f.code: f for f in found}
    assert by_code["FASTA_HAS_DECOY"].blocking is True
    assert not by_code["DECOY_PREFIX_MISMATCH"].blocking
    msg = by_code["FASTA_HAS_DECOY"].message
    assert "rev_" in msg and "1/2" in msg and "50.0%" in msg
    assert "next_step" in msg and "①" in msg and "②" in msg and "add_contam" in msg
    assert rc.check_fasta(_w(tmp_path, has, "h2.fasta"), {"s1": "rev_"}, []) == []
    assert "FASTA_HAS_DECOY" not in rc.HINT_CODES


BOM = "﻿"


def test_a_utf8_bom_is_not_content(tmp_path: Path) -> None:
    """Notepad and Excel write UTF-8 with a BOM: wellformed files must still pass."""
    assert rc.check_ptm_file(_w(tmp_path, BOM + "# c\n" + GOOD_PTM)) == []
    assert rc.check_fasta(_w(tmp_path, BOM + GOOD_FASTA, "bom.fasta")) == []
    assert rc.check_annotation(_w(tmp_path, BOM + GOOD_ANNOT), plex=10, ref_tag="pool") == []


def test_a_bom_decoy_fasta_tail_is_read(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rc, "FASTA_HEAD_BYTES", 16)
    text = BOM + "".join(f">P{i}\nMKV\n" for i in range(5)) + ">rev_P1\nVKM\n"
    found = rc.check_fasta(_w(tmp_path, text, "t.fasta"), {"s": "DECOY_"}, [])
    assert [f.code for f in found] == ["DECOY_PREFIX_MISMATCH"]


def test_fasta_decoy_blocking_mixed_prefixes_and_midfile_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rc, "FASTA_HEAD_BYTES", 32)
    # Place decoys in the middle (neither first 32B nor last entry) to verify whole-file counting.
    text = (
        "".join(f">T{i}\nMKVLAAG\n" for i in range(3))
        + ">DECOY_A\nGAALVKM\n>rev_B\nMKLAV\n"
        + ">T_tail\nMSTNPKP\n"
    )
    found = rc.check_fasta(_w(tmp_path, text, "mix.fasta"), None, ["db"])
    assert len(found) == 1 and found[0].code == "FASTA_HAS_DECOY" and found[0].blocking
    msg = found[0].message
    assert "DECOY_" in msg and "rev_" in msg and "2/6" in msg and "33.3%" in msg
    assert "next_step" in msg and "①" in msg and "②" in msg


def test_fasta_unreadable_or_non_utf8_header_is_nonblocking_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from topdown_agent.service import beneath_io

    p_perm = _w(tmp_path, ">P1\nMKV\n", "perm.fasta")
    real_open = beneath_io.open_file

    def deny_open(root, rel, *args, **kwargs):
        if Path(rel).name == p_perm.name:
            raise PermissionError("denied")
        return real_open(root, rel, *args, **kwargs)

    monkeypatch.setattr(beneath_io, "open_file", deny_open)
    found_perm = rc.check_fasta(p_perm, None, ["db"])
    assert len(found_perm) == 1
    assert not found_perm[0].blocking and found_perm[0].code in rc.HINT_CODES
    assert "无法判断是否含诱饵" in found_perm[0].message

    p_hdr = tmp_path / "bad_header.fasta"
    p_hdr.write_bytes(b">P1\nMKV\n>P2_\xff\nMSTN\n")
    found_hdr = rc.check_fasta(p_hdr, None, ["db"])
    assert len(found_hdr) == 1
    assert not found_hdr[0].blocking and found_hdr[0].code in rc.HINT_CODES
    assert "无法判断是否含诱饵" in found_hdr[0].message


def test_binary_fasta_remains_blocking_with_decoy_adder(tmp_path: Path) -> None:
    for name, payload in (
        ("gzip.fasta", b"\x1f\x8b\x08\x00\x00\x00binary-corrupt-fasta"),
        ("nul.fasta", b"\x00>P1\nMKV\n"),
    ):
        p_bin = tmp_path / name
        p_bin.write_bytes(payload)
        for adders in (None, ["db"]):
            found = rc.check_fasta(p_bin, None, adders)
            assert len(found) == 1 and found[0].blocking and found[0].code == "FASTA_INVALID"


def test_sampled_large_fasta_keeps_final_header_without_trailing_newline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from topdown_agent.service import hookkit

    monkeypatch.setattr(hookkit, "FASTA_DECOY_SCAN_BYTES", 100)
    monkeypatch.setattr(hookkit, "_FASTA_SAMPLE_WINDOW_BYTES", 32)
    monkeypatch.setattr(hookkit, "_FASTA_SAMPLE_WINDOWS", 4)
    body = "".join(f">T{i}\nMKVLAAGIV\n" for i in range(18)) + ">rev_tail"
    p = tmp_path / "huge.fasta"
    p.write_bytes(body.encode("utf-8"))
    summary = hookkit.inspect_fasta_decoys(p)
    assert summary is not None and summary.sampled is True
    assert summary.decoys == 1 and "rev_" in summary.prefixes
