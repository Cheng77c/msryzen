"""Tree result keys read the result facts first, then the old metadata keys (C11)."""
from __future__ import annotations

from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.tree_builder import TreeBuilder

_KEYS = ("prsm_count", "prsm_proteins", "proteoform_count", "proteoform_proteins",
         "ms2_spectrum_blocks")


def _node(node_id: str, tool: str, metadata: dict) -> NodeFact:
    return NodeFact(node_id=node_id, root_id="r", parent_node_id=None, job_group_id=None,
                    tool=tool, status="COMPLETED", metadata=metadata)


def _summaries(*nodes: NodeFact) -> dict[str, dict]:
    dto = TreeBuilder(None)._build_tree_dto("r", "/data/s.mzML", list(nodes))
    return {n.node_id: {k: v for k, v in n.result_summary.items() if k in _KEYS}
            for n in dto.nodes}


def test_old_and_new_toppic_nodes_show_the_same_numbers() -> None:
    old = _node("old", "toppic", {"prsm_count": 14, "prsm_proteins": 4, "proteoform_count": 3,
                                  "proteoform_proteins": 2, "ms2_spectrum_blocks": 50})
    # A new run: the counts live in the facts; toppic's spectrum count (of its
    # input msalign) still comes from the callback's metadata key.
    new = _node("new", "toppic", {"ms2_spectrum_blocks": 50, "execution": {"facts": {
        "identifications": {"count": 14, "proteins": 4},
        "proteoforms": {"count": 3, "proteins": 2}}}})
    s = _summaries(old, new)
    assert s["old"] == s["new"] == {"prsm_count": 14, "prsm_proteins": 4, "proteoform_count": 3,
                                    "proteoform_proteins": 2, "ms2_spectrum_blocks": 50}


def test_old_and_new_topfd_nodes_show_the_same_spectrum_count() -> None:
    old = _node("old", "topfd", {"ms2_spectrum_blocks": 7})
    new = _node("new", "topfd", {"execution": {"facts": {"spectra": {"count": 7}}}})
    s = _summaries(old, new)
    assert s["old"] == s["new"] == {"ms2_spectrum_blocks": 7}
