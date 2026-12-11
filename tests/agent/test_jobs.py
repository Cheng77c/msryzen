"""Tests for topdown_agent.agent.adapter.AgentAdapter.

Covers all key adapter methods (tasks 3.1–3.16 verification).
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock
import pytest
from topdown_agent.agent.adapter import AgentAdapter, PreflightResult
from topdown_agent.runtime.models import AgentContextBundle, InputSpec, InputType, JobRef, LineageNodeSummary, LineageTree, NodeFact, NodeLineageError
from topdown_agent.service.models import FieldError, ToolInfo, ValidationResult
from topdown_agent.workspace import Workspace

def _make_job_ref(job_id: str='n-001', node_id: str='n-001', root_id: str='r-001', output_dir: str='/ws/jobs/n-001') -> JobRef:
    return JobRef(job_id=job_id, node_id=node_id, root_id=root_id, output_dir=output_dir, log_path=None, mode='job')

def _make_node_fact(node_id: str='n-001', tool: str='topfd', status: str='RUNNING', root_id: str='r-001') -> NodeFact:
    return NodeFact(node_id=node_id, root_id=root_id, parent_node_id=None, job_group_id=None, tool=tool, status=status)

def _make_tool_info(name: str='topfd') -> ToolInfo:
    return ToolInfo(name=name, binary='/usr/bin/topfd', version='1.0', supported_input_extensions=('.mzML',), expected_output_patterns=('*.msalign',), param_schema={'ms1_sn': {'type': 'float', 'default': 3.0}})

def _make_validation_result(valid: bool=True, warnings: tuple=(), errors: tuple=()) -> ValidationResult:
    return ValidationResult(valid=valid, tool_info=_make_tool_info(), resolved_binary='/usr/bin/topfd', normalized_params={'ms1_sn': 3.0}, command_preview=('topfd', '--input', 'sample.mzML'), errors=errors, warnings=warnings)

def _make_adapter(tmp_path: Path) -> tuple[AgentAdapter, Mock, Mock, Workspace]:
    ws = Workspace(str(tmp_path / 'workspace'))
    jm = Mock()
    jm.submit_step = AsyncMock(return_value=_make_job_ref())
    jm.cancel = AsyncMock(return_value=True)
    jm.get_job = AsyncMock(return_value=_make_node_fact())
    jm.get_lineage_tree = AsyncMock(return_value=LineageTree(root_id='r-001', root_input_path='/data/sample.raw', nodes=[]))
    jm.export_agent_context = AsyncMock(return_value=AgentContextBundle(node=LineageNodeSummary(node_id='n-001', parent_node_id=None, tool='topfd', status='COMPLETED', output_files=[], params_fingerprint='abc', submitted_at=None, finished_at=None), ancestors=[], children=[], inputs=[], outputs=[], params={}, params_fingerprint='abc', failure_summary=None, cancel_summary=None))
    svc = Mock()
    svc.introspect = Mock(return_value=_make_tool_info())
    svc.validate = AsyncMock(return_value=_make_validation_result())
    adapter = AgentAdapter(jm, svc, ws)
    return (adapter, jm, svc, ws)
JobRef.__new__

def _make_job_ref(job_id: str='n-001', node_id: str='n-001', root_id: str='r-001', output_dir: str='/ws/jobs/n-001', mode: str='job') -> JobRef:
    return JobRef(job_id=job_id, node_id=node_id, root_id=root_id, output_dir=output_dir, log_path=None, mode=mode)

class TestResolveDisplayPath:
    pass

class TestCancel:

    @pytest.mark.asyncio
    async def test_cancels_node_via_job_manager(self, tmp_path: Path) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        jm.cancel = AsyncMock(return_value=True)
        result = await adapter.cancel('n-001')
        assert result is True
        jm.cancel.assert_awaited_once_with('n-001', None)

    @pytest.mark.asyncio
    async def test_returns_false_when_already_terminal(self, tmp_path: Path) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        jm.cancel = AsyncMock(return_value=False)
        result = await adapter.cancel('n-completed')
        assert result is False

class TestQueryJob:

    @pytest.mark.asyncio
    async def test_returns_node_fact(self, tmp_path: Path) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        fact = await adapter.query_job('n-001')
        assert fact is not None
        assert fact.tool == 'topfd'

    @pytest.mark.asyncio
    async def test_returns_none_for_missing(self, tmp_path: Path) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        jm.get_job = AsyncMock(return_value=None)
        fact = await adapter.query_job('n-999')
        assert fact is None

class TestGetLineage:

    @pytest.mark.asyncio
    async def test_returns_tree_for_known_spectrum(self, tmp_path: Path, file_workspace) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        data = tmp_path / 'data'
        data.mkdir(exist_ok=True)
        f = data / 'sample.raw'
        f.touch()
        await file_workspace(adapter, "jobs-thread")
        tree = await adapter.get_lineage(str(f), thread_id="jobs-thread")
        assert tree is not None
        assert tree.root_id == 'r-001'

    @pytest.mark.asyncio
    async def test_returns_none_when_no_lineage(self, tmp_path: Path, file_workspace) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        jm.get_lineage_tree = AsyncMock(return_value=LineageTree(root_id='', root_input_path='/data/x.raw', nodes=[]))
        data = tmp_path / 'data'
        data.mkdir(exist_ok=True)
        f = data / 'unknown.raw'
        f.touch()
        await file_workspace(adapter, "jobs-thread")
        result = await adapter.get_lineage(str(f), thread_id="jobs-thread")
        assert result is None

class TestExportContext:

    @pytest.mark.asyncio
    async def test_returns_bundle(self, tmp_path: Path) -> None:
        adapter, _, _, _ = _make_adapter(tmp_path)
        bundle = await adapter.export_context('n-001')
        assert bundle is not None
        assert bundle.node.tool == 'topfd'

    @pytest.mark.asyncio
    async def test_returns_none_for_missing_node(self, tmp_path: Path) -> None:
        adapter, jm, _, _ = _make_adapter(tmp_path)
        jm.export_agent_context = AsyncMock(side_effect=KeyError('n-999'))
        result = await adapter.export_context('n-999')
        assert result is None

class TestPreflight:

    @pytest.mark.asyncio
    async def test_declared_file_params_are_resolved_before_validation(self, tmp_path, file_workspace):
        adapter, _, svc, _ = _make_adapter(tmp_path)
        await file_workspace(adapter, "jobs-thread")
        mods = adapter._workspace_root / "mods.txt"
        mods.write_text("fixture")
        params = {"variable_ptm_file_name": "mods.txt", "fixed_mod": "C57"}

        result = await adapter.preflight("toppic", [], params, thread_id="jobs-thread")

        assert result.valid
        svc.validate.assert_awaited_once_with(
            "toppic", [], {**params, "variable_ptm_file_name": str(mods)}, workspace=adapter._workspace_root,
        )
        assert params["variable_ptm_file_name"] == "mods.txt"

    @pytest.mark.asyncio
    async def test_tool_preflight_never_registers_input_roots(self, tmp_path, file_workspace):
        adapter, _, svc, _ = _make_adapter(tmp_path)
        await file_workspace(adapter, "jobs-thread")
        external = tmp_path / "external"
        external.mkdir()
        spectra, mods = external / "input.msalign", external / "mods.txt"
        spectra.touch()
        mods.touch()
        before = (await adapter.path_context("jobs-thread")).roots
        params = {"variable_ptm_file_name": "../external/mods.txt"}
        result = await adapter.preflight("toppic", ["../external/input.msalign"], params, thread_id="jobs-thread")
        assert result.valid
        svc.validate.assert_awaited_once_with(
            "toppic", [str(spectra)], {"variable_ptm_file_name": str(mods)}, workspace=adapter._workspace_root,
        )
        assert (await adapter.path_context("jobs-thread")).roots == before

    @pytest.mark.asyncio
    async def test_valid_params_returns_preflight_result(self, tmp_path: Path, file_workspace) -> None:
        adapter, _, svc, _ = _make_adapter(tmp_path)
        data = tmp_path / 'data'
        data.mkdir(exist_ok=True)
        f = data / 'sample.mzML'
        f.touch()
        await file_workspace(adapter, "jobs-thread")
        result = await adapter.preflight('topfd', [str(f)], {'ms1_sn': 3.0}, thread_id="jobs-thread")
        assert isinstance(result, PreflightResult)
        assert result.valid is True
        assert result.normalized_params == {'ms1_sn': 3.0}

    @pytest.mark.asyncio
    async def test_path_out_of_scope_returns_invalid(self, tmp_path: Path, file_workspace) -> None:
        adapter, _, _, _ = _make_adapter(tmp_path)
        await file_workspace(adapter, "jobs-thread")
        credential = tmp_path / '.ssh' / 'synthetic.txt'
        credential.parent.mkdir()
        credential.touch()
        result = await adapter.preflight('topfd', [str(credential)], {}, thread_id="jobs-thread")
        assert result.valid is False
        assert result.errors[0]['code'] == 'PATH_OUT_OF_SCOPE'

    @pytest.mark.asyncio
    async def test_validation_failure_propagated(self, tmp_path: Path, file_workspace) -> None:
        adapter, _, svc, _ = _make_adapter(tmp_path)
        data = tmp_path / 'data'
        data.mkdir(exist_ok=True)
        f = data / 'sample.mzML'
        f.touch()
        svc.validate = AsyncMock(return_value=_make_validation_result(valid=False, errors=(FieldError(field='ms1_sn', code='OUT_OF_RANGE', message='too high'),)))
        await file_workspace(adapter, "jobs-thread")
        result = await adapter.preflight('topfd', [str(f)], {'ms1_sn': 999.0}, thread_id="jobs-thread")
        assert result.valid is False
        assert result.errors[0]['code'] == 'OUT_OF_RANGE'

class TestWarningsToStructured:

    def test_maps_raw_warnings_to_dicts(self, tmp_path: Path) -> None:
        adapter, _, _, _ = _make_adapter(tmp_path)
        raw = ('high empty block ratio', 'ERROR: too many features')
        result = adapter.warnings_to_structured(raw)
        assert len(result) == 2
        assert result[0]['severity'] == 'warning'
        assert result[0]['message'] == 'high empty block ratio'
        assert result[1]['severity'] == 'error'

    def test_empty_warnings_returns_empty_list(self, tmp_path: Path) -> None:
        adapter, _, _, _ = _make_adapter(tmp_path)
        assert adapter.warnings_to_structured(()) == []
