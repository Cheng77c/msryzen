"""Observed output changes, skill discovery, and task-aware recommendations."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph, state  # noqa: F401
from tests.agent.test_find_tools import _adapter, _call
from topdown_agent.agent import continuation
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools._shared import StableStructuredTool
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.service.specs import TOOL_SPECS, build_json_schema


async def test_catalog_search_includes_matching_script_skill_as_candidate(tmp_path):
    result = await _call(_adapter(tmp_path), op='search',
                         query='top-down MS1 extracted ion chromatogram EIC quantification mzML',
                         family='top-down', response_format='detailed')
    assert result['ok']
    candidates = result['data']['related_skills']
    hit = next(item for item in candidates if item['name'] == 'topdown-intact-mass-isoforms')
    assert 'targeted_eic.py' in hit['scripts']
    assert hit['load_with'] == "load_skill('topdown-intact-mass-isoforms')"
    assert hit['workflow_step'] is False
    assert all('top-down' in item['family'] for item in result['data']['tools'])
    short = await _call(_adapter(tmp_path), op='search', query='extracted ion chromatogram', family='top-down')
    assert any(item['name'] == 'topdown-intact-mass-isoforms' for item in short['data']['related_skills'])


def test_protocol_recommendation_distinguishes_execution_from_requested_confirmation(setup_graph):
    description = next(t.description for t in build_knowledge_tools(setup_graph.adapter)
                       if t.name == 'ptm_lookup')
    assert '必须把推荐和 caveats 给用户确认' not in description
    assert '用户明确要求确认' in description
    assert '已授权' in description


def test_toppic_metadata_explains_report_levels_and_localization_limit():
    spec = TOOL_SPECS['toppic']
    schema = build_json_schema(spec.param_defs)
    props = schema['properties']
    assert 'protein-level' in props['proteoform_cutoff_type']['description'].lower()
    assert 'localization' in props['miscore_threshold']['description'].lower()
    assert 'parameter' in spec.summary.lower() and 'header' in spec.summary.lower()
