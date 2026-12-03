"""Template loader spec — validate + load_all + cycle detection + warnings.

Spec: docs/design/template-system-design.md §2 / §4.
"""
from __future__ import annotations


from pathlib import Path

import pytest
import yaml

from topdown_agent.templates import (
    Template,
    TemplateValidationError,
    load_all,
    validate,
)


VALID_MIN = {
    "id": "t1",
    "label": "Test",
    "description": "minimal valid template",
    "steps": [
        {"step_id": "a", "tool": "msconvert", "params": {}},
        {"step_id": "b", "tool": "topfd", "params": {}},
    ],
    "edges": [{"from": "a", "to": "b"}],
}


class TestValidate:
    def test_minimal_valid(self) -> None:
        t = validate(dict(VALID_MIN))
        assert t.id == "t1"
        assert len(t.steps) == 2
        assert len(t.edges) == 1
        assert t.steps[0].tool == "msconvert"
        assert t.origin == "official"

    def test_missing_id(self) -> None:
        data = dict(VALID_MIN); data.pop("id")
        with pytest.raises(TemplateValidationError, match="id"):
            validate(data)

    def test_unknown_tool(self) -> None:
        data = dict(VALID_MIN)
        data["steps"] = [{"step_id": "x", "tool": "nope", "params": {}}]
        data["edges"] = []
        with pytest.raises(TemplateValidationError, match="unknown tool"):
            validate(data)

    def test_unknown_param(self) -> None:
        data = dict(VALID_MIN)
        data["steps"] = [
            {"step_id": "a", "tool": "msconvert", "params": {"not_a_real_param": 1}},
        ]
        data["edges"] = []
        with pytest.raises(TemplateValidationError, match="unknown param"):
            validate(data)

    def test_duplicate_step_id(self) -> None:
        data = dict(VALID_MIN)
        data["steps"] = [
            {"step_id": "a", "tool": "msconvert", "params": {}},
            {"step_id": "a", "tool": "topfd", "params": {}},
        ]
        data["edges"] = []
        with pytest.raises(TemplateValidationError, match="duplicate"):
            validate(data)

    def test_edge_to_unknown_step(self) -> None:
        data = dict(VALID_MIN)
        data["edges"] = [{"from": "a", "to": "ghost"}]
        with pytest.raises(TemplateValidationError, match="unknown step"):
            validate(data)

    def test_rejects_cycle(self) -> None:
        data = dict(VALID_MIN)
        data["steps"] = [
            {"step_id": "a", "tool": "msconvert", "params": {}},
            {"step_id": "b", "tool": "topfd", "params": {}},
        ]
        data["edges"] = [
            {"from": "a", "to": "b"},
            {"from": "b", "to": "a"},
        ]
        with pytest.raises(TemplateValidationError, match="cycle"):
            validate(data)

    def test_origin_propagates(self) -> None:
        t = validate(dict(VALID_MIN), origin="user")
        assert t.origin == "user"

    def test_metadata_optional(self) -> None:
        # Without metadata block, fields default to None / empty tuple.
        t = validate(dict(VALID_MIN))
        assert t.metadata.author is None
        assert t.metadata.raw_types == ()

    def test_metadata_populated(self) -> None:
        data = dict(VALID_MIN)
        data["metadata"] = {
            "author": "claude",
            "source": "FragPipe/Open.workflow",
            "raw_types": [".raw", ".mzML"],
        }
        t = validate(data)
        assert t.metadata.author == "claude"
        assert t.metadata.source == "FragPipe/Open.workflow"
        assert t.metadata.raw_types == (".raw", ".mzML")


class TestLoadAll:
    def test_loads_official_samples(self) -> None:
        # Real repo templates/ directory.
        root = Path(__file__).resolve().parent.parent.parent / "templates"
        idx, warnings = load_all(root)
        assert warnings == ()
        assert "topdown-topfd" in idx
        assert "topdown-informed" in idx
        assert "bottomup-closed" in idx
        assert "bottomup-lfq" in idx
        for t in idx.values():
            assert t.origin == "official"

    def test_bottomup_lfq_validates_psms_and_reads_spectra_directly(self) -> None:
        """Case ③: no msconvert on mzML input (P9), a PSM validator between the
        search and the report (P13), per-run PeptideProphet output grouped into
        experiments by the report (P17), and IonQuant reading the workflow's own
        spectra."""
        root = Path(__file__).resolve().parent.parent.parent / "templates"
        idx, _ = load_all(root)
        t = idx["bottomup-lfq"]
        assert [(s.step_id, s.tool) for s in t.steps] == [
            ("search", "msfragger-closed"), ("validate", "peptideprophet"),
            ("report", "philosopher-report"), ("quant", "ionquant"),
        ]
        assert [(e.src, e.dst) for e in t.edges] == [
            ("search", "validate"), ("validate", "report"), ("report", "quant")]
        steps = {s.step_id: s for s in t.steps}
        assert steps["validate"].params["combine"] is False
        assert "experiments" not in steps["report"].params
        assert [(b.name, b.source) for b in steps["quant"].inputs] == [
            ("spectra", "workflow.raw")]

    def test_topdown_toppic_consumes_only_topfd_ms2_msalign(self) -> None:
        root = Path(__file__).resolve().parent.parent.parent / "templates"
        idx, _ = load_all(root)
        template = idx["topdown-topfd"]
        search = next(step for step in template.steps if step.tool == "toppic")

        assert [(binding.name, binding.source) for binding in search.inputs] == [
            ("spectra", "deconv._ms2.msalign"),
            ("fasta", "workflow.fasta"),
            ("feature", "deconv._ms2.feature"),
        ]

    def test_skips_missing_subdirs(self, tmp_path: Path) -> None:
        # official/ does not exist — should return empty, no error.
        idx, warnings = load_all(tmp_path)
        assert idx == {}
        assert warnings == ()

    def test_broken_yaml_becomes_warning(self, tmp_path: Path) -> None:
        official = tmp_path / "official"
        official.mkdir()
        (official / "bad.yaml").write_text("not: valid: yaml: at: all")
        (official / "good.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "good"}))
        idx, warnings = load_all(tmp_path)
        assert "good" in idx
        assert len(warnings) == 1
        assert "bad.yaml" in warnings[0].file

    def test_invalid_template_becomes_warning(self, tmp_path: Path) -> None:
        official = tmp_path / "official"
        official.mkdir()
        bad = {**VALID_MIN, "id": "bad", "steps": [
            {"step_id": "x", "tool": "nope", "params": {}},
        ], "edges": []}
        (official / "bad.yaml").write_text(yaml.safe_dump(bad))
        (official / "good.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "good"}))
        idx, warnings = load_all(tmp_path)
        assert "good" in idx
        assert "bad" not in idx
        assert any("unknown tool" in w.message for w in warnings)

    def test_filename_id_mismatch_warns_but_loads(self, tmp_path: Path) -> None:
        official = tmp_path / "official"
        official.mkdir()
        # File named misnamed.yaml but declares id=correct.
        (official / "misnamed.yaml").write_text(
            yaml.safe_dump({**VALID_MIN, "id": "correct"})
        )
        idx, warnings = load_all(tmp_path)
        assert "correct" in idx
        assert any("filename stem" in w.message for w in warnings)

    def test_only_official_is_loaded(self, tmp_path: Path) -> None:
        official = tmp_path / "official"
        user = tmp_path / "user"
        official.mkdir(); user.mkdir()
        (official / "dupe.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "dupe", "label": "official"}))
        (user / "dupe.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "dupe", "label": "user"}))
        (user / "mine.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "mine"}))
        idx, warnings = load_all(tmp_path)
        assert set(idx) == {"dupe"} and idx["dupe"].origin == "official"
        assert idx["dupe"].label == "official"
        assert warnings == ()

    def test_duplicate_id_inside_official_first_wins(self, tmp_path: Path) -> None:
        official = tmp_path / "official"
        (official / "sub").mkdir(parents=True)
        (official / "a.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "dupe", "label": "first"}))
        (official / "sub" / "b.yaml").write_text(yaml.safe_dump({**VALID_MIN, "id": "dupe", "label": "second"}))
        idx, warnings = load_all(tmp_path)
        assert idx["dupe"].label == "first"
        assert any("duplicate" in w.message for w in warnings)


@pytest.mark.parametrize("template_id", ["fp-lfq-mbr", "fp-lfq-phospho", "fp-lfq-ubiquitin"])
def test_lfq_templates_quantify_each_run_as_its_own_experiment(template_id):
    """An empty `experiments` pools every run into one experiment; the migrated
    LFQ-MBR template then gave one Intensity column for 30 samples (pruk2026
    PXD060431) and MBR had nothing to match between."""
    import yaml
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "templates/official/migrated" / f"{template_id}.yaml"
    data = yaml.safe_load(path.read_text())
    reports = [s for s in data["steps"] if s["tool"] == "philosopher-report"]
    from topdown_agent.runtime import sample_derive
    from topdown_agent.templates import validate
    template = validate(data)
    fallback = sample_derive.lfq_report_steps(
        ((s.step_id, s.tool, s.params) for s in template.steps),
        ((e.src, e.dst) for e in template.edges))
    assert reports
    for report in reports:
        params = report.get("params") or {}
        assert "experiments" not in params
        derived = sample_derive.derive("philosopher-report", params, None, Path("."),
                                       per_run=report["step_id"] in fallback)
        assert derived.params["experiments"] == ["*"]


def test_template_from_preset_builds_a_user_template_from_a_stored_document() -> None:
    from topdown_agent.templates.loader import template_from_preset

    doc = {
        "id": "mine", "label": "Mine", "description": "d", "raw_types": [".mzML"],
        "steps": [{"step_id": "a", "tool": "msconvert"}, {"step_id": "b", "tool": "topfd"}],
        "edges": [{"from": "a", "to": "b"}],
    }
    tpl = template_from_preset(doc)
    assert (tpl.id, tpl.origin, tpl.label) == ("mine", "user", "Mine")
    assert [e.dst for e in tpl.edges] == ["b"] and tpl.metadata.raw_types == (".mzML",)
