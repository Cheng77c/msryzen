"""P0-2 输入保护:暂存撞名即拒、命名优先级统一、三个越界写的工具、I1(上游目录逐字节不变)。

先红后绿见 /share/jubao/c2-logs/exec/phase1/p0-2/{red,green}.txt。
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import os
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.execution.staging_io import (
    _prepare_inputs,
    _stage_with_name,
    preview_inputs,
)
from topdown_agent.service.models import InputError, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

# --------------------------------------------------------------------------- helpers

def _spec(*, indexes=(), copy_reason=None) -> ToolSpec:
    return ToolSpec(
        name="msconvert",  # type: ignore[arg-type]
        default_binary="python", version="t", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(),
        build_command=lambda *a: [], hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a: None},
        staged_input_indexes=indexes, copy_reason=copy_reason,
    )


def _inp(path: Path, staged_as: str | None = None) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name, staged_as=staged_as)


def _file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
    """文件列表 + 大小 + 哈希(不跟随软链,链本身按目标字符串记)。"""
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            snap[rel] = (-1, "->" + os.readlink(p))
        elif p.is_file():
            snap[rel] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        else:
            snap[rel] = (0, "dir")
    return snap


# --------------------------------------------------------------------------- 暂存撞名

class TestStagingNameClash:
    def test_two_inputs_with_the_same_name_are_refused_not_overwritten(self, tmp_path):
        a = _file(tmp_path / "a" / "x.mzML", "sample-A")
        b = _file(tmp_path / "b" / "x.mzML", "sample-B")
        out = tmp_path / "node"
        out.mkdir()
        spec = _spec(copy_reason="writes_beside_inputs")
        with pytest.raises(FileExistsError) as ei:
            _prepare_inputs(spec, (_inp(a), _inp(b)), out)
        msg = str(ei.value)
        assert str(a) in msg and str(b) in msg and "x.mzML" in msg
        # 第一个样本没被第二个替换
        assert not (out / "x.mzML").exists()  # failed preparation cleans its own first staging
        assert a.read_text() == "sample-A"

    def test_same_input_twice_is_not_a_clash(self, tmp_path):
        a = _file(tmp_path / "a" / "x.mzML", "A")
        out = tmp_path / "node"
        out.mkdir()
        prepared, _ = _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(a), _inp(a)), out)
        assert prepared[0] == prepared[1] == out / "x.mzML"

    def test_restaging_the_same_source_after_a_retry_still_works(self, tmp_path):
        a = _file(tmp_path / "a" / "x.mzML", "A")
        out = tmp_path / "node"
        out.mkdir()
        _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(a),), out)
        prepared, _ = _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(a),), out)
        assert (out / "x.mzML").read_text() == "A"

    def test_recorded_staged_file_of_another_source_can_be_restaged(self, tmp_path):
        a = _file(tmp_path / "a" / "x.mzML", "A")
        b = _file(tmp_path / "b" / "x.mzML", "B")
        out = tmp_path / "node"
        out.mkdir()
        _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(a),), out)
        _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(b),), out)
        assert (out / "x.mzML").read_text() == "B" and a.read_text() == "A"

    def test_stage_with_name_does_not_reuse_a_different_file(self, tmp_path):
        old = _file(tmp_path / "old" / "f.feature", "OLD")
        new = _file(tmp_path / "new" / "f.feature", "NEW")
        out = tmp_path / "node"
        out.mkdir()
        _stage_with_name(old, out, "s.feature")
        _stage_with_name(new, out, "s.feature")
        assert (out / "s.feature").read_text() == "NEW" and old.read_text() == "OLD"

    def test_stage_with_name_reuses_the_same_file(self, tmp_path):
        f = _file(tmp_path / "old" / "f.feature", "OLD")
        out = tmp_path / "node"
        out.mkdir()
        first = _stage_with_name(f, out, "s.feature")
        assert _stage_with_name(f, out, "s.feature") == first

    def test_case_variants_always_clash_without_platform_flag(self, tmp_path):
        from topdown_agent.service.execution.staging_io import staged_name_clashes

        a = _file(tmp_path / "a" / "A.mzML", "A")
        b = _file(tmp_path / "b" / "a.mzML", "B")
        out = tmp_path / "node"
        out.mkdir()
        spec = _spec(copy_reason="writes_beside_inputs")
        assert staged_name_clashes(spec, (_inp(a), _inp(b)), out)
        with pytest.raises(FileExistsError):
            _prepare_inputs(spec, (_inp(a), _inp(b)), out)

    def test_unicode_nfc_and_nfd_variants_clash_on_staging(self, tmp_path):
        from topdown_agent.service.execution.staging_io import staged_name_clashes

        a = _file(tmp_path / "a" / "\u00e9.mzML", "NFC")
        b = _file(tmp_path / "b" / "e\u0301.mzML", "NFD")
        out = tmp_path / "node"
        out.mkdir()
        spec = _spec(copy_reason="writes_beside_inputs")
        assert staged_name_clashes(spec, (_inp(a), _inp(b)), out)
        with pytest.raises(FileExistsError):
            _prepare_inputs(spec, (_inp(a), _inp(b)), out)


class TestStagingNamePriority:
    """一条规则:声明了 staged_as 就用它,否则用源文件名;按索引暂存与按名暂存一致,预览与真暂存一致。"""

    def test_indexed_input_with_staged_as_is_staged_under_that_name(self, tmp_path):
        src = _file(tmp_path / "d" / "orig.mzML", "S")
        out = tmp_path / "node"
        out.mkdir()
        spec = _spec(indexes=(0,))
        ispec = _inp(src, staged_as="renamed.mzML")
        prepared, _ = _prepare_inputs(spec, (ispec,), out)
        assert prepared[0] == out / "renamed.mzML"
        assert (out / "renamed.mzML").read_text() == "S"
        assert preview_inputs(spec, (ispec,), out) == prepared

    def test_two_inputs_staged_to_one_declared_name_clash(self, tmp_path):
        a = _file(tmp_path / "a" / "p.tsv", "A")
        b = _file(tmp_path / "b" / "q.tsv", "B")
        out = tmp_path / "node"
        out.mkdir()
        with pytest.raises(FileExistsError):
            _prepare_inputs(_spec(indexes=(0,)), (_inp(a), _inp(b, staged_as="p.tsv")), out)


# --------------------------------------------------------------------------- 单工具提交前拒绝

def test_single_tool_validate_rejects_clashing_staged_names(tmp_path, repo_tool_service):
    a = _file(tmp_path / "a" / "x.mzML", "A")
    b = _file(tmp_path / "b" / "x.mzML", "B")
    # msfragger-closed has writes_beside_inputs, so same-named inputs clash in the node dir
    res = asyncio.run(repo_tool_service.validate(
        "msfragger-closed", [str(a), str(b)], {}, input_specs=[_inp(a), _inp(b)]))
    assert not res.valid
    assert any("x.mzML" in e.message and e.code == "INPUT_NAME_CLASH" for e in res.errors), res.errors


# --------------------------------------------------------------------------- 三个越界写的工具 + I1

def _stub_run(tmp_path, real_spec, params, inputs, out, upstream):
    """真实的暂存+执行路径;命令用桩(trivial python),但先调用真实 builder——
    builder 的副作用(就地补列、往上游目录建链)正是被测对象。"""
    def build(p, ins, output_root):
        real_spec.build_command(p, ins, output_root)
        return [sys.executable, "-c", "pass"]

    spec = dataclasses.replace(real_spec, build_command=build,
        hooks={**real_spec.hooks, "validate_inputs": lambda *a: None},
                               staged_input_indexes=(),
                               multi_parent=real_spec.multi_parent)
    params = {**params, "binary_path": sys.executable, "run_id": "t"}
    before = _snapshot(upstream)
    asyncio.run(run_tool_process(spec, tuple(_inp(i) for i in inputs), out, params,
                                 ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05,
                                                   kill_grace_seconds=1.0)))
    return before, _snapshot(upstream)


def test_tmtintegrator_leaves_the_upstream_psm_untouched(tmp_path):
    up = tmp_path / "philosopher-report"
    psm = _file(up / "psm.tsv", "Peptide\tPeptideProphet Probability\nAAA\t0.99\n")
    anno = _file(tmp_path / "anno.txt", "126\ts1\n")
    out = tmp_path / "tmt"
    before, after = _stub_run(tmp_path, TOOL_SPECS["tmtintegrator"], {"annotation_file": str(anno)}, [psm], out, up)
    assert before == after, "上游 psm.tsv 被就地改写"


def test_tmtintegrator_hands_the_tool_a_real_patched_copy(tmp_path):
    up = tmp_path / "philosopher-report"
    psm = _file(up / "psm.tsv", "Peptide\tPeptideProphet Probability\nAAA\t0.99\n")
    anno = _file(tmp_path / "anno.txt", "126\ts1\n")
    out = tmp_path / "tmt"
    out.mkdir()
    params = {"annotation_file": str(anno), "binary_path": "x.jar"}
    argv = TOOL_SPECS["tmtintegrator"].build_command(params, (psm,), out)
    handed = Path(argv[-1])
    assert handed != psm and out in handed.parents and handed.name == "psm.tsv"
    assert not handed.is_symlink() and handed.stat().st_nlink == 1
    assert handed.read_text().splitlines()[0].endswith("\tProbability")


def test_tmtintegrator_two_plexes_with_the_same_dirname_do_not_collide(tmp_path):
    p1 = _file(tmp_path / "n1" / "report" / "psm.tsv", "Peptide\tPeptideProphet Probability\nA\t0.9\n")
    p2 = _file(tmp_path / "n2" / "report" / "psm.tsv", "Peptide\tPeptideProphet Probability\nB\t0.8\n")
    anno = _file(tmp_path / "anno.txt", "126\ts1\n")
    out = tmp_path / "tmt"
    out.mkdir()
    argv = TOOL_SPECS["tmtintegrator"].build_command({"annotation_file": str(anno)}, (p1, p2), out)
    h1, h2 = Path(argv[-2]), Path(argv[-1])
    assert h1 != h2 and "A" in h1.read_text() and "B" in h2.read_text()


def _pepxml(path: Path, base: Path) -> Path:
    return _file(path, f'<msms_run_summary base_name="{base}/s1" raw_data="mzML"/>')


def test_ptmprophet_leaves_the_upstream_dir_untouched(tmp_path):
    up = tmp_path / "peptideprophet"
    pep = _pepxml(up / "interact-s1.pep.xml", up)
    mz = _file(tmp_path / "in" / "s1.mzML", "spectra")
    out = tmp_path / "ptm"
    before, after = _stub_run(tmp_path, TOOL_SPECS["ptmprophet"], {}, [pep, mz], out, up)
    assert before == after, f"上游目录变了: {set(after) ^ set(before)}"


def test_ptmprophet_node_dir_is_self_contained(tmp_path):
    """工具读到的 pepXML 与 mzML 都在本节点目录,pepXML 内嵌的 base_name 指向本节点目录。"""
    up = tmp_path / "peptideprophet"
    pep = _pepxml(up / "interact-s1.pep.xml", up)
    mz = _file(tmp_path / "in" / "s1.mzML", "spectra")
    out = tmp_path / "ptm"
    out.mkdir()
    argv = TOOL_SPECS["ptmprophet"].build_command({}, (pep, mz), out)
    handed = Path(argv[-2])
    assert handed.parent == out and not handed.is_symlink()
    assert (out / "s1.mzML").exists()
    assert f'base_name="{out}/s1"' in handed.read_text()
    assert up not in handed.parents


def test_diann_temp_defaults_into_the_node_dir_and_refuses_one_elsewhere(tmp_path):
    """P5-S3 (DEC-127 §4): --temp is fixed to the node directory."""
    raw = _file(tmp_path / "in" / "s.mzML", "x")
    lib = _file(tmp_path / "in" / "library.tsv", "x")
    out = tmp_path / "diann"
    out.mkdir()
    base = {"library_path": str(lib), "binary_path": "diann"}
    argv = TOOL_SPECS["diann"].build_command(dict(base), (raw,), out)
    assert argv[argv.index("--temp") + 1].startswith(str(out) + os.sep)
    with pytest.raises(InputError):
        TOOL_SPECS["diann"].build_command({**base, "temp_dir": "/somewhere/else"}, (raw,), out)


def test_recorded_copy_can_be_restaged_without_touching_either_source(tmp_path):
    a = _file(tmp_path / "a" / "x.mzML", "A")
    b = _file(tmp_path / "b" / "x.mzML", "B")
    os.utime(b, ns=(a.stat().st_atime_ns, a.stat().st_mtime_ns))
    out = tmp_path / "node"
    out.mkdir()
    spec = _spec(indexes=(0,), copy_reason="modifies_inputs")
    _prepare_inputs(spec, (_inp(a),), out)
    _prepare_inputs(spec, (_inp(b),), out)
    assert (out / "x.mzML").read_text() == "B" and a.read_text() == "A"


# --------------------------------------------------------------------------- DEC-025: 硬杀残留

def _killed_run(out: Path, srcs, run_id="r1", **kw):
    """第一次运行暂存完就被硬杀:finally 没跑,链接/拷贝和清单都留在节点目录里。"""
    _prepare_inputs(_spec(indexes=(0,), **kw), tuple(_inp(s) for s in srcs), out, run_id=run_id)


@pytest.mark.parametrize("copy", [False, True], ids=["symlink", "copy"])
def test_leftover_from_a_killed_run_is_reaped_and_the_new_input_wins(tmp_path, copy):
    old = _file(tmp_path / "old" / "x.mzML", "OLD")
    new = _file(tmp_path / "new" / "x.mzML", "NEW")
    out = tmp_path / "node"
    out.mkdir()
    reason = "modifies_inputs" if copy else None
    _killed_run(out, [old], copy_reason=reason)
    assert (out / ".run" / "staged-r1.json").exists()
    _prepare_inputs(_spec(indexes=(0,), copy_reason=reason), (_inp(new),), out, run_id="r2")
    assert (out / "x.mzML").read_text() == "NEW"
    assert old.read_text() == "OLD"                       # 只删链接本身
    assert (out / ".run" / "staged-r1.json").exists()  # history is retained, not claimed from its filename


def test_leftover_real_copy_is_reaped_when_size_and_mtime_match(tmp_path):
    from topdown_agent.service.execution import staging_io as R
    old = _file(tmp_path / "old" / "x.mzML", "OLD")
    new = _file(tmp_path / "new" / "x.mzML", "NEWER")
    out = tmp_path / "node"
    out.mkdir()
    (out / "x.mzML").write_text("OLD")                    # 一份真实拷贝
    os.utime(out / "x.mzML", ns=(0, old.stat().st_mtime_ns))
    R._write_staged_manifest(out, "r1", [R._staged_entry(old, out / "x.mzML")])
    assert R._staged_entry(old, out / "x.mzML")["kind"] == "copy"
    _prepare_inputs(_spec(indexes=(0,)), (_inp(new),), out, run_id="r2")
    assert (out / "x.mzML").read_text() == "NEWER"


def test_a_same_named_file_not_in_any_manifest_is_preserved(tmp_path):
    old = _file(tmp_path / "old" / "x.mzML", "OLD")
    new = _file(tmp_path / "new" / "x.mzML", "NEW")
    out = tmp_path / "node"
    out.mkdir()
    _killed_run(out, [old])
    stranger = _file(out / "y.mzML", "NOT OURS")           # 清单外
    _prepare_inputs(_spec(indexes=(0,)), (_inp(_file(tmp_path / "n2" / "y.mzML", "Z")),), out, run_id="r2")
    assert any(p.read_text() == "NOT OURS" for p in (out / ".staging-legacy").glob("*/y.mzML-*") if p.is_file() and p.suffix != ".json")
    assert stranger.read_text() == "Z"


def test_a_copy_changed_since_staging_is_preserved_before_restaging(tmp_path):
    from topdown_agent.service.execution import staging_io as R
    old = _file(tmp_path / "old" / "x.mzML", "OLD")
    new = _file(tmp_path / "new" / "x.mzML", "NEW")
    out = tmp_path / "node"
    out.mkdir()
    shutil_copy = out / "x.mzML"
    shutil_copy.write_text("OLD")
    os.utime(shutil_copy, ns=(0, old.stat().st_mtime_ns))
    R._write_staged_manifest(out, "r1", [R._staged_entry(old, shutil_copy)])
    shutil_copy.write_text("EDITED BY THE USER, longer")   # 大小和 mtime 都变了
    _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(new),), out, run_id="r2")
    assert any(p.read_text() == "EDITED BY THE USER, longer" for p in (out / ".staging-legacy").glob("*/x.mzML-*") if p.is_file() and p.suffix != ".json")
    assert shutil_copy.read_text() == "NEW"


def test_name_clash_is_a_failed_result_not_an_exception(tmp_path):
    a = _file(tmp_path / "a" / "x.mzML", "A")
    b = _file(tmp_path / "b" / "x.mzML", "B")
    spec = dataclasses.replace(
        _spec(copy_reason="writes_beside_inputs"),
        build_command=lambda *x: [sys.executable, "-c", "pass"],
    )
    res = asyncio.run(run_tool_process(
        spec, (_inp(a), _inp(b)), tmp_path / "node", {"binary_path": sys.executable, "run_id": "t"},
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
    assert res.status == "failed" and res.error_code == "INPUT_NAME_CLASH"
    assert str(a) in res.error_message and str(b) in res.error_message and "x.mzML" in res.error_message


# --------------------------------------------------------------------------- 复核:硬链被换成用户文件

def _hardlink_leftover(tmp_path):
    from topdown_agent.service import staging
    from topdown_agent.service.execution import staging_io as R
    old = _file(tmp_path / "old" / "x.mzML", "OLD-CONTENT")
    out = tmp_path / "node"
    out.mkdir()
    dst = out / "x.mzML"
    os.link(old, dst)
    staging.register_created(old, dst, "hardlink")
    entry = R._staged_entry(old, dst)
    entry["path"] = staging._ledger_key(out, dst)
    R._write_staged_manifest(out, "r1", [entry])
    assert R._staged_entry(old, out / "x.mzML")["kind"] == "hardlink"
    return old, out


@pytest.mark.parametrize("same_size", [False, True], ids=["different-size", "same-size-other-mtime"])
def test_a_hardlink_replaced_by_a_user_file_is_preserved(tmp_path, same_size):
    old, out = _hardlink_leftover(tmp_path)
    (out / "x.mzML").unlink()
    user = out / "x.mzML"
    user.write_text("OLD-CONTENT" if same_size else "the user's own, different file")
    os.utime(user, ns=(1, 2))
    new = _file(tmp_path / "new" / "x.mzML", "NEW")
    _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(new),), out, run_id="r2")
    assert any(p.read_text().startswith(("OLD-CONTENT", "the user's")) for p in (out / ".staging-legacy").glob("*/x.mzML-*") if p.is_file() and p.suffix != ".json")
    assert user.read_text() == "NEW"
    assert old.read_text() == "OLD-CONTENT"


def test_old_manifest_without_size_and_mtime_is_conservative(tmp_path):
    import json

    old, out = _hardlink_leftover(tmp_path)
    mf = out / ".run" / "staged-r1.json"
    data = json.loads(mf.read_text())
    for e in data["entries"]:
        e["kind"] = "copy"
        e.pop("size"); e.pop("mtime_ns")
        e.pop("device"); e.pop("inode")
    mf.write_text(json.dumps(data))
    # A separate creation ledger still proves this hardlink; old size/mtime data is not used.
    _prepare_inputs(_spec(copy_reason="writes_beside_inputs"),
                    (_inp(_file(tmp_path / "new" / "x.mzML", "N")),), out, run_id="r2")
    assert (out / "x.mzML").read_text() == "N" and old.read_text() == "OLD-CONTENT"


def test_missing_source_refuses_historical_hardlink_cleanup(tmp_path):
    old, out = _hardlink_leftover(tmp_path)
    old.unlink()                                            # DEC-137: failed source comparison refuses
    new = _file(tmp_path / "new" / "x.mzML", "NEW")
    from topdown_agent.service.staging import RemovalRefused
    with pytest.raises(RemovalRefused):
        _prepare_inputs(_spec(copy_reason="writes_beside_inputs"), (_inp(new),), out, run_id="r2")
    assert (out / "x.mzML").read_text() == "OLD-CONTENT"
