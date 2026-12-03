"""Regeneration must never silently delete settings from an existing template.

docs/fragpipe/TEMPLATE-MIGRATION-AUDIT.md §4.4: the committed templates carry
hand-added parameters the migrator does not (yet) derive from the source
workflow — e.g. `ram_gb`, which has no representation in a `.workflow` file at
all. Re-running the migrator used to overwrite those files unconditionally, so
a single regeneration silently destroyed them.

The migrator now refuses to overwrite a template when doing so would drop
parameters, unless `--force` is passed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows", REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def _doc(**search_params):
    return {"steps": [{"step_id": "search", "tool": "msfragger-closed",
                       "params": dict(search_params)}]}


def test_dropping_a_parameter_is_reported_as_a_loss():
    existing = _doc(precursor_tolerance_ppm=20.0, ram_gb=96)
    regenerated = _doc(precursor_tolerance_ppm=20.0)
    assert migrator.params_lost(existing, regenerated) == ["search.ram_gb"]


def test_changing_a_parameter_value_is_not_a_loss():
    existing = _doc(precursor_tolerance_ppm=20.0)
    regenerated = _doc(precursor_tolerance_ppm=15.0)
    assert migrator.params_lost(existing, regenerated) == []


def test_dropping_a_whole_step_is_reported_as_a_loss():
    existing = {"steps": [{"step_id": "localize", "tool": "ptmprophet",
                           "params": {"minprob": 0.5}}]}
    regenerated = {"steps": []}
    assert migrator.params_lost(existing, regenerated) == ["localize.minprob"]


def test_regeneration_leaves_a_lossy_template_untouched(tmp_path: Path):
    workflows = tmp_path / "wf"
    workflows.mkdir()
    (workflows / "Demo.workflow").write_bytes(
        b"database.decoy-tag=rev_\r\n"
        b"msfragger.run-msfragger=true\r\n"
        b"percolator.run-percolator=true\r\n"
        b"protein-prophet.run-protein-prophet=true\r\n"
        b"phi-report.run-report=true\r\n"
        b"msfragger.table.var-mods=15.9949,M,true,3\r\n"
    )
    dst = tmp_path / "out"
    dst.mkdir()
    target = dst / "fp-demo.yaml"
    original = "# hand-tuned\n" + yaml.safe_dump(
        {"steps": [{"step_id": "search", "tool": "msfragger-closed",
                    "params": {"ram_gb": 96}}]}, sort_keys=False)
    target.write_text(original, encoding="utf-8")

    rc = migrator.run(src=workflows, dst=dst, prefix="fp-", force=False)

    assert rc == 1, "a lossy regeneration must fail loudly"
    assert target.read_text(encoding="utf-8") == original


def _demo_workflow(workflows: Path):
    workflows.mkdir()
    (workflows / "Demo.workflow").write_bytes(
        b"database.decoy-tag=rev_\r\n"
        b"msfragger.run-msfragger=true\r\n"
        b"percolator.run-percolator=true\r\n"
        b"protein-prophet.run-protein-prophet=true\r\n"
        b"phi-report.run-report=true\r\n"
    )


def test_force_preserves_underivable_params_instead_of_dropping_them(tmp_path: Path):
    # ram_gb has no source in a .workflow — a --force regeneration must carry it
    # forward from the existing template, not silently delete it.
    _demo_workflow(tmp_path / "wf")
    dst = tmp_path / "out"
    dst.mkdir()
    target = dst / "fp-demo.yaml"
    target.write_text(yaml.safe_dump(
        {"steps": [{"step_id": "search", "tool": "msfragger-closed",
                    "params": {"ram_gb": 96}}]}, sort_keys=False), encoding="utf-8")

    rc = migrator.run(src=tmp_path / "wf", dst=dst, prefix="fp-", force=True)

    assert rc == 0
    merged = yaml.safe_load(target.read_text(encoding="utf-8"))
    search = next(s for s in merged["steps"] if s["step_id"] == "search")
    assert search["params"]["ram_gb"] == 96                # preserved
    assert search["params"]["precursor_tolerance_ppm"]     # and regenerated


def test_preserve_does_not_resurrect_a_superseded_param(tmp_path: Path):
    # Regression: an old template's fixed_mods=add_K_lysine must NOT be carried
    # forward when the new build expresses the same label via tmt_label_mass —
    # doing so rendered add_K_lysine twice and crashed MSFragger. Only genuinely
    # un-derivable params (ram_gb) are preserved, not arbitrary stale ones.
    _demo_workflow(tmp_path / "wf")
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "fp-demo.yaml").write_text(yaml.safe_dump(
        {"steps": [{"step_id": "search", "tool": "msfragger-closed",
                    "params": {"fixed_mods": "add_K_lysine = 229.16293", "ram_gb": 64}}]}),
        encoding="utf-8")

    assert migrator.run(src=tmp_path / "wf", dst=dst, prefix="fp-", force=True) == 0
    search = next(s for s in yaml.safe_load((dst / "fp-demo.yaml").read_text())["steps"]
                  if s["step_id"] == "search")
    assert "fixed_mods" not in search["params"]   # superseded — not resurrected
    assert search["params"]["ram_gb"] == 64        # un-derivable — preserved


def test_preserve_does_not_resurrect_params_of_a_dropped_step(tmp_path: Path):
    # If a step no longer exists after regeneration, its old params must NOT be
    # carried forward — preservation is per surviving step only.
    _demo_workflow(tmp_path / "wf")
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "fp-demo.yaml").write_text(yaml.safe_dump(
        {"steps": [{"step_id": "search", "tool": "msfragger-closed", "params": {"ram_gb": 96}},
                   {"step_id": "quant", "tool": "ionquant", "params": {"ram_gb": 32}}]}),
        encoding="utf-8")

    assert migrator.run(src=tmp_path / "wf", dst=dst, prefix="fp-", force=True) == 0
    merged = yaml.safe_load((dst / "fp-demo.yaml").read_text())
    step_ids = {s["step_id"] for s in merged["steps"]}
    assert "quant" not in step_ids           # Demo has no ionquant → dropped
    search = next(s for s in merged["steps"] if s["step_id"] == "search")
    assert search["params"]["ram_gb"] == 96  # surviving step's tuning kept
