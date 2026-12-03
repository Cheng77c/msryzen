"""Cancel handling during copy staging and input staging coverage for writes_beside_inputs packs."""
from __future__ import annotations


import asyncio
import os
from pathlib import Path

import pytest

from tests._links import stands_for
from topdown_agent.service.execution import staging_io
from topdown_agent.service.execution.staging_io import (
    StagingCancelled,
    _prepare_inputs,
    _stage_input_path,
    preview_inputs,
)
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec
from topdown_agent.runtime.models import InputSpec, InputType
from tests.service._toolyaml import write_tool_yaml


def _spec(**kw) -> ToolSpec:
    base = dict(
        name="msfragger-closed",
        default_binary="/bin/true",
        version="test",
        supported_input_extensions=(".mzML",),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: ["/bin/true"],
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
        copy_reason="writes_beside_inputs",
    )
    base.update(kw)
    return ToolSpec(**base)  # type: ignore[arg-type]


def _inputs(*paths: Path) -> tuple[InputSpec, ...]:
    return tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.name)
                 for p in paths)


class TestCancelDuringStaging:
    def test_a_cancel_already_set_stages_nothing(self, tmp_path):
        src_dir = tmp_path / "data"
        src_dir.mkdir()
        a, b = src_dir / "a.mzML", src_dir / "b.mzML"
        a.write_text("A")
        b.write_text("B")
        out = tmp_path / "node"
        out.mkdir()
        cancel = asyncio.Event()
        cancel.set()

        with pytest.raises(StagingCancelled):
            _prepare_inputs(_spec(copy_reason="modifies_inputs"), _inputs(a, b), out, cancel)

        assert list(out.iterdir()) == [], "取消后不能留下半份副本"

    def test_a_cancel_midway_through_a_big_file_leaves_no_partial(self, tmp_path, monkeypatch):
        """单个大文件分块复制，每块之间看一次取消。"""
        src_dir = tmp_path / "data"
        src_dir.mkdir()
        src = src_dir / "big.mzML"
        src.write_bytes(b"x" * 4096)
        out = tmp_path / "node"
        out.mkdir()
        monkeypatch.setattr(staging_io, "_COPY_CHUNK_BYTES", 512)

        cancel = asyncio.Event()
        real_read = staging_io._copy_file_in_chunks

        def cancel_after_first_chunk(s, t, c):
            cancel.set()
            return real_read(s, t, c)

        monkeypatch.setattr(staging_io, "_copy_file_in_chunks", cancel_after_first_chunk)

        with pytest.raises(StagingCancelled):
            _prepare_inputs(_spec(copy_reason="modifies_inputs"), _inputs(src), out, cancel)

        assert list(out.iterdir()) == []
        assert src.read_bytes() == b"x" * 4096, "源文件不能被动过"

    async def test_run_tool_process_reports_cancelled_without_starting_the_tool(self, tmp_path):
        started: list[str] = []

        def build(params, inputs, out):
            started.append("built")
            return ["/bin/true"]

        src_dir = tmp_path / "data"
        src_dir.mkdir()
        src = src_dir / "a.mzML"
        src.write_text("A")
        cancel = asyncio.Event()
        cancel.set()

        result = await run_tool_process(
            _spec(build_command=build, copy_reason="modifies_inputs"),
            _inputs(src),
            tmp_path / "node",
            {"binary_path": "/bin/true", "run_id": "t"},
            ToolServiceConfig(),
            cancel_requested=cancel,
        )

        assert result.status == "cancelled" and result.error_code == "CANCELLED"
        assert started == [], "取消应在暂存阶段就生效，工具不该被启动"


class TestStageAllInputsCoversEveryInput:
    """writes_beside_inputs / symlink staging covers both PRIMARY and EXTERNAL inputs."""

    @staticmethod
    def _specs(mzml: Path, fasta: Path) -> tuple[InputSpec, ...]:
        """按 `_build_input_specs` 的分类：fasta → EXTERNAL，其余 PRIMARY。"""
        return (
            InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name=mzml.stem),
            InputSpec(path=str(fasta), input_type=InputType.EXTERNAL, name=fasta.stem),
        )

    @staticmethod
    def _tree(tmp_path: Path) -> tuple[Path, Path, Path]:
        data = tmp_path / "data"
        data.mkdir()
        mzml = data / "sample.mzML"
        mzml.write_text("spectra")
        fasta = data / "erwinia.fasta"
        fasta.write_text(">p\nPEPTIDE\n")
        out = tmp_path / "node"
        out.mkdir()
        return mzml, fasta, out

    def test_the_database_is_staged_like_the_spectra(self, tmp_path):
        mzml, fasta, out = self._tree(tmp_path)

        prepared, staged = _prepare_inputs(_spec(), self._specs(mzml, fasta), out)

        assert [p.parent for p in prepared] == [out, out]
        assert {p.name for p in staged} == {"sample.mzML", "erwinia.fasta"}

    def test_the_tool_writes_its_decoys_and_index_into_the_node_dir(self, tmp_path):
        """MS-GF+ 按 `-d` 给它的路径写 `<库>.revCat.fasta` 与索引。"""
        mzml, fasta, out = self._tree(tmp_path)

        prepared, _ = _prepare_inputs(_spec(), self._specs(mzml, fasta), out)
        db = prepared[1]
        (db.parent / f"{db.stem}.revCat.fasta").write_text(">rev_p\nEDITPEP\n")
        (db.parent / f"{db.stem}.revCat.canno").write_text("index")

        assert (out / "erwinia.revCat.fasta").exists()
        assert not (fasta.parent / "erwinia.revCat.fasta").exists()
        assert not (fasta.parent / "erwinia.revCat.canno").exists()
        assert fasta.read_text() == ">p\nPEPTIDE\n", "客户的库本身不能被动过"

    def test_a_tool_that_does_not_declare_it_still_reads_the_original(self, tmp_path):
        """A tool declaring keeps_input_directories keeps original paths unstaged."""
        mzml, fasta, out = self._tree(tmp_path)

        prepared, staged = _prepare_inputs(
            _spec(copy_reason=None, keeps_input_directories=True), self._specs(mzml, fasta), out)

        assert staged == []
        assert list(prepared) == [mzml, fasta]

    def test_the_command_preview_names_the_staged_database(self, tmp_path):
        mzml, fasta, out = self._tree(tmp_path)

        preview = preview_inputs(_spec(), self._specs(mzml, fasta), out)

        assert list(preview) == [out / "sample.mzML", out / "erwinia.fasta"]


class TestUnforcedStagingIsUnchanged:
    def test_a_writable_source_still_symlinks(self, tmp_path):
        src_dir = tmp_path / "data"
        src_dir.mkdir()
        src = src_dir / "a.mzML"
        src.write_text("A")
        out = tmp_path / "node"
        out.mkdir()

        staged = _stage_input_path(src, out)

        assert stands_for(staged, src)

    def test_a_readonly_source_still_copies(self, tmp_path, monkeypatch):
        src_dir = tmp_path / "mount"
        src_dir.mkdir()
        src = src_dir / "a.mzML"
        src.write_text("A")
        out = tmp_path / "node"
        out.mkdir()
        real_access = os.access

        def fake_access(path, mode, **kw):
            if mode == os.W_OK and os.fspath(path) == os.fspath(src_dir):
                return False
            return real_access(path, mode, **kw)

        monkeypatch.setattr(staging_io.os, "access", fake_access)
        staged = _stage_input_path(src, out)

        assert not staged.is_symlink() and staged.read_text() == "A"


class TestAWorkspacePackStagesItsDatabaseRole:
    """`writes_beside_inputs` on a workspace pack covers both PRIMARY and EXTERNAL inputs."""

    MANIFEST = """\
schema_version: 1
name: jar-search
version: "1.0"
label: Jar Search
summary: 冒充一个 jar 搜索引擎，只为钉住暂存行为
default_binary: java
supported_input_extensions: [".mzML", ".fasta"]
expected_output_patterns: ["*.mzid"]
copy_reason: writes_beside_inputs
params:
  - {name: tolerance, type: str, default: "20ppm", primary: true, description: 前体质量容差}
adapter:
  kind: steps
  inputs:
    spectra: {suffixes: [.mzml]}
    database: {suffixes: [.fasta]}
  steps:
    - args: [binary, "const:-jar", "const:/opt/x/x.jar",
             "const:-s", "input:spectra", "const:-d", "input:database",
             "flag:-t=str:tolerance"]
"""

    @pytest.fixture
    def pack(self, tmp_path, monkeypatch):
        from topdown_agent.service.toolpacks import load_workspace_pack

        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
        # java confirmed, as on a user's Windows machine (§5.1 rule 1; tests/_trust_doubles.py).
        from tests import _trust_doubles
        _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", "java")
        ws = tmp_path / "ws"
        d = ws / ".msryzen" / "toolpacks" / "jar-search"
        d.mkdir(parents=True)
        write_tool_yaml(d, self.MANIFEST)
        return load_workspace_pack(ws, "jar-search")

    @staticmethod
    def _tree(tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        mzml = data / "sample.mzML"
        mzml.write_text("spectra")
        fasta = data / "erwinia.fasta"
        fasta.write_text(">p\nPEPTIDE\n")
        out = tmp_path / "node"
        out.mkdir()
        return mzml, fasta, out

    @staticmethod
    def _specs(mzml, fasta):
        """客户那次运行记下来的次序：EXTERNAL 的库排在 ordinal 0，谱图在 1。

        次序不该影响结论——写成这一版正是因为出事那次就是这个次序。
        """
        return (
            InputSpec(path=str(fasta), input_type=InputType.EXTERNAL, name=fasta.stem),
            InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name=mzml.stem),
        )

    def test_the_manifest_flag_survives_the_loader(self, pack):
        assert pack is not None and pack.origin == "workspace"
        assert pack.copy_reason == "writes_beside_inputs"

    def test_both_roles_are_staged_into_the_node_dir(self, pack, tmp_path):
        mzml, fasta, out = self._tree(tmp_path)

        prepared, staged = _prepare_inputs(pack, self._specs(mzml, fasta), out)

        assert [p.parent for p in prepared] == [out, out]
        assert {p.name for p in staged} == {"sample.mzML", "erwinia.fasta"}

    def test_the_database_flag_points_into_the_node_dir(self, pack, tmp_path):
        """`-d` 是这条 bug 唯一看得见的地方：它指哪，衍生文件就写哪。"""
        mzml, fasta, out = self._tree(tmp_path)

        prepared, _ = _prepare_inputs(pack, self._specs(mzml, fasta), out)
        argv = pack.build_command({"binary_path": "java"}, prepared, out)

        assert argv[argv.index("-d") + 1] == str(out / "erwinia.fasta")
        assert argv[argv.index("-s") + 1] == str(out / "sample.mzML")

    def test_the_derived_index_lands_in_the_node_dir(self, pack, tmp_path):
        """MS-GF+ 按 `-d` 给的路径写 `<库>.revCat.fasta` 和后缀数组索引。"""
        mzml, fasta, out = self._tree(tmp_path)

        prepared, _ = _prepare_inputs(pack, self._specs(mzml, fasta), out)
        db = Path(prepared[0])
        for suffix in (".revCat.fasta", ".revCat.canno", ".revCat.csarr"):
            (db.parent / f"{db.stem}{suffix}").write_text("derived")

        assert (out / "erwinia.revCat.fasta").exists()
        assert sorted(p.name for p in fasta.parent.iterdir()) == [
            "erwinia.fasta", "sample.mzML"], "客户的数据目录只该有他自己的文件"
        assert fasta.read_text() == ">p\nPEPTIDE\n"

    def test_the_command_preview_agrees_with_what_will_run(self, pack, tmp_path):
        """审批卡上显示的就是 preview_inputs 的结果；它和真跑必须说同一件事。"""
        mzml, fasta, out = self._tree(tmp_path)

        preview = preview_inputs(pack, self._specs(mzml, fasta), out)

        assert list(preview) == [out / "erwinia.fasta", out / "sample.mzML"]
