"""P0-2c 验证补测:DEC-039 取代规则的健壮性,以及 I1(psm/peptide/protein 三件跑前跑后哈希)。"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import ntpath
import os
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import specs as specs_mod
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import layout

_HDR = "Peptide\tAssigned Modifications\nAAA\tN-term(229.1629)\n"
_STUB = (
    "import os, sys\n"
    "ds = [l for l in open(sys.argv[1]) if l.startswith('dataset')][0].split()\n"
    "psm = ds[3]\n"
    "open(psm + '.anno.tmp', 'w').write(open(psm).read() + 'ANNOTATED\\n')\n"
    "os.replace(psm + '.anno.tmp', psm)\n"
    # P0-4: the real tool also writes its report tables, and that is what the run is
    # judged by (required_any global.*.tsv); the stub is a stand-in for the whole tool.
    "d = os.path.join(os.path.dirname(sys.argv[1]), 'ptm-shepherd-output')\n"
    "os.makedirs(d, exist_ok=True)\n"
    "open(os.path.join(d, 'global.profile.tsv'), 'w').write('PeakApex\\tPSMs\\n79.97\\t3\\n')\n"
)


def _params() -> dict:
    return {n: p.default for n, p in TOOL_SPECS["ionquant"].param_defs.items() if p.default is not None}


def _report(root: Path, exp: str) -> Path:
    d = root / "report" / exp
    d.mkdir(parents=True)
    (d / "psm.tsv").write_text(_HDR + exp + "\t1\n")
    (d / "peptide.tsv").write_text("pep-" + exp)
    (d / "protein.tsv").write_text("prot-" + exp)
    return d / "psm.tsv"


def _mz(root: Path) -> Path:
    mz = root / "spec" / "s.mzML"
    mz.parent.mkdir(exist_ok=True)
    mz.write_text("")
    return mz


def _shepherd(root: Path, psm: Path, tag: str) -> Path:
    out = root / f"ptm-{tag}"
    out.mkdir()
    TOOL_SPECS["ptmshepherd"].build_command({"binary_path": "x.jar"}, (psm, _mz(root)), out)
    return out / "psm.tsv"


def _psm_args(cmd):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == "--psm" and cmd[i + 1].endswith("psm.tsv")]


def _iq(root: Path, *inputs: Path):
    return _psm_args(TOOL_SPECS["ionquant"].build_command(_params(), (_mz(root), *inputs), root / "q"))


def _h(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- 3. 取代规则的健壮性 ---------------------------------------------------

def test_marker_pointing_at_a_missing_file_does_not_supersede(tmp_path, caplog):
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    (ann.parent / "ptmshepherd_source.txt").write_text(str(tmp_path / "gone" / "psm.tsv"))
    with caplog.at_level(logging.WARNING):
        staged = _iq(tmp_path, rep, ann)
    assert len(staged) == 2                      # 不取代:两份都在(安全方向:不丢数据)
    assert any(r.levelno >= logging.WARNING for r in caplog.records), "没有记警告"


def test_empty_marker_does_not_supersede(tmp_path, caplog):
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    (ann.parent / "ptmshepherd_source.txt").write_text("")
    with caplog.at_level(logging.WARNING):
        staged = _iq(tmp_path, rep, ann)
    assert len(staged) == 2
    assert any(r.levelno >= logging.WARNING for r in caplog.records), "没有记警告"


def test_marker_from_another_session_does_not_supersede_local_report(tmp_path, caplog):
    other = tmp_path / "otherSession"
    other.mkdir()
    other_rep = _report(other, "e1")
    ann = _shepherd(other, other_rep, "a")        # 注释自另一会话的 report
    local = tmp_path / "mine"
    local.mkdir()
    local_rep = _report(local, "e1")
    with caplog.at_level(logging.WARNING):
        staged = _iq(local, local_rep, ann)
    assert len(staged) == 2 and str(other_rep) not in "".join(staged)
    assert any(r.levelno >= logging.WARNING for r in caplog.records), "没有记警告"


def test_marker_with_invalid_utf8_does_not_break_the_build(tmp_path):
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    (ann.parent / "ptmshepherd_source.txt").write_bytes(b"\xff\xfe\x00bad")
    assert len(_iq(tmp_path, rep, ann)) == 2


def test_moved_session_directory_still_supersedes_by_hash(tmp_path):
    """Rule 17: the whole session directory is moved after the annotation ran."""
    old = tmp_path / "ws1" / layout.PRODUCT_RUNS_DIR / "run1"
    old.mkdir(parents=True)
    rep = _report(old, "e1")
    ann = _shepherd(old, rep, "a")
    import shutil
    shutil.move(str(tmp_path / "ws1"), str(tmp_path / "ws2"))
    new = tmp_path / "ws2" / layout.PRODUCT_RUNS_DIR / "run1"
    got = _iq(new, new / "report" / "e1" / "psm.tsv", new / "ptm-a" / "psm.tsv")
    assert len(got) == 1


def test_rel_marker_uses_product_runs_dir_without_hash_fallback(tmp_path, caplog):
    """Resolve `rel` under PRODUCT_RUNS_DIR directly (sha256=None) and ignore legacy `jobs/`."""
    ws_new = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    ws_new.mkdir(parents=True)
    rep = _report(ws_new, "e1")
    ann = _shepherd(ws_new, rep, "a")
    marker = {"rel": "run1/report/e1/psm.tsv", "abs": "/nonexistent/report/e1/psm.tsv", "sha256": None}
    (ann.parent / "ptmshepherd_source.txt").write_text(json.dumps(marker))
    with caplog.at_level(logging.WARNING):
        got = _iq(ws_new, rep, ann)
    assert len(got) == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "matched by content hash" not in caplog.text

    ws_old = tmp_path / "legacy" / "jobs" / "t1" / "run1"
    ws_old.mkdir(parents=True)
    old_rep = _report(ws_old, "e2")
    old_ann = _shepherd(ws_old, old_rep, "b")
    old_marker = {"rel": "t1/run1/report/e2/psm.tsv", "abs": "/nonexistent/old/psm.tsv", "sha256": None}
    (old_ann.parent / "ptmshepherd_source.txt").write_text(json.dumps(old_marker))
    assert len(_iq(ws_old, old_rep, old_ann)) == 2


def test_moved_session_with_only_absolute_path_matches_by_hash(tmp_path):
    """No product runs ancestor, so only abs + hash: after the move the abs path is gone."""
    old = tmp_path / "old"
    old.mkdir()
    rep = _report(old, "e1")
    ann = _shepherd(old, rep, "a")
    new = tmp_path / "new"
    old.rename(new)
    got = _iq(new, new / "report" / "e1" / "psm.tsv", new / "ptm-a" / "psm.tsv")
    assert len(got) == 1


def test_hash_mismatch_never_supersedes_a_different_file(tmp_path, caplog):
    old = tmp_path / "old"
    old.mkdir()
    rep = _report(old, "e1")
    ann = _shepherd(old, rep, "a")
    other = tmp_path / "other"
    other.mkdir()
    other_rep = _report(other, "different-content")
    old_rep_dir = rep.parent
    import shutil
    shutil.rmtree(old_rep_dir)
    with caplog.at_level(logging.WARNING):
        staged = _iq(tmp_path, other_rep, ann)
    assert len(staged) == 2
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


def test_user_graph_with_report_and_ptmshepherd_counts_once(tmp_path):
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    for order in ((rep, ann), (ann, rep)):        # 与连边顺序无关
        assert _iq(tmp_path, *order) == [s for s in _iq(tmp_path, ann)]
        assert len(_iq(tmp_path, *order)) == 1


def test_marker_matches_through_a_symlinked_path(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    rep = _report(real, "e1")
    ann = _shepherd(real, rep, "a")
    link = tmp_path / "link"
    link.symlink_to(real)
    assert len(_iq(tmp_path, link / "report" / "e1" / "psm.tsv", ann)) == 1


# ---- 3. 模拟 Windows:匹配只取决于 os.path.realpath 的规范化 --------------------

def _fake_windows_realpath(disk: dict[str, str]):
    """realpath 在 Windows 上对存在的文件返回盘上真实大小写、去掉 \\\\?\\ 前缀、统一反斜杠。"""
    def rp(p):
        s = os.fspath(p)
        if s.startswith("\\\\?\\"):
            s = s[4:]
        s = ntpath.normpath(s)
        return disk.get(ntpath.normcase(s), s)
    return rp


@pytest.mark.parametrize("text", [
    r"C:\Users\Me\ws\Report\e1\psm.tsv",
    r"c:\users\me\ws\report\e1\PSM.TSV",
    "C:/Users/Me/ws/Report/e1/psm.tsv",
    "\\\\?\\C:\\Users\\Me\\ws\\Report\\e1\\psm.tsv",
    "\\\\?\\c:/users/me/WS/report/e1/psm.tsv",
])
def test_windows_path_spellings_of_the_marker_still_match(tmp_path, monkeypatch, text):
    canon = r"C:\Users\Me\ws\Report\e1\psm.tsv"
    disk = {ntpath.normcase(canon): canon}
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    (ann.parent / "ptmshepherd_source.txt").write_text(text)
    orig = os.path.realpath
    win = _fake_windows_realpath(disk)

    def fake(p, **kw):
        if kw:                      # pathlib.resolve 的内部调用,走原函数
            return orig(p, **kw)
        return canon if str(p) == str(rep) else win(p)
    monkeypatch.setattr(specs_mod.os.path, "realpath", fake)
    assert _iq(tmp_path, rep, ann) == [s for s in _iq(tmp_path, ann)] and len(_iq(tmp_path, rep, ann)) == 1


# ---- 4. I1:psm/peptide/protein 跑前跑后哈希 ------------------------------------

def test_i1_upstream_three_tables_hash_identical_before_and_after(tmp_path):
    rep = _report(tmp_path, "e1")
    up = rep.parent
    before = {n: _h(up / n) for n in ("psm.tsv", "peptide.tsv", "protein.tsv")}
    mtimes = {n: (up / n).stat().st_mtime_ns for n in before}
    listing = sorted(os.listdir(up))
    raw = _mz(tmp_path)
    out = tmp_path / "ptmshepherd"

    def build(p, ins, output_root):
        TOOL_SPECS["ptmshepherd"].build_command(p, ins, output_root)
        return [sys.executable, "-c", _STUB, str(output_root / "ptmshepherd_config.txt")]

    spec = dataclasses.replace(TOOL_SPECS["ptmshepherd"], build_command=build,
        hooks={**TOOL_SPECS["ptmshepherd"].hooks, "validate_inputs": lambda *a: None})
    ins = tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.name) for p in (rep, raw))
    res = asyncio.run(run_tool_process(spec, ins, out, {"binary_path": sys.executable, "run_id": "t"},
                                       ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05,
                                                         kill_grace_seconds=1.0)))
    assert res.status == "completed", res
    # 下游 ionquant 取输入也不碰上游
    _iq(tmp_path, rep, out / "psm.tsv")
    assert {n: _h(up / n) for n in before} == before
    assert {n: (up / n).stat().st_mtime_ns for n in before} == mtimes
    assert sorted(os.listdir(up)) == listing
    assert (out / "psm.tsv").read_text().endswith("ANNOTATED\n")
    assert _h(out / "psm.tsv") != before["psm.tsv"]
