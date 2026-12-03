"""DEC-134: stage -> run (ok / failed) -> clean up, for every shape a source can take.

Whatever the source looks like to the staging directory (the very entry, a hard link, a symbolic
link, an alias through the parent, a junction that looks like a plain directory), the source and
the files inside it survive the whole life cycle.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import staging
from topdown_agent.service.execution.staging_io import StagedNameClash, _clean_staged, _prepare_inputs
from topdown_agent.service.specs import ToolSpec


def _spec(**kw) -> ToolSpec:
    base = dict(
        name="lifecycle-tool", default_binary="/bin/true", version="test",
        supported_input_extensions=(".mzML", ".d"), param_defs={}, expected_output_patterns=(),
        build_command=lambda params, inputs, out: ["/bin/true"],
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
        staged_input_indexes=(0, 1, 2), copy_reason="resolves_links",
    )
    base.update(kw)
    return ToolSpec(**base)  # type: ignore[arg-type]


def _inp(p: Path, staged_as: str | None = None) -> InputSpec:
    return InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.name, staged_as=staged_as)


def _file(p: Path, text: str = "DATA") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _tree(p: Path) -> Path:
    p.mkdir(parents=True)
    (p / "analysis.tdf").write_text("TDF")
    (p / "sub").mkdir()
    (p / "sub" / "bin").write_text("BIN")
    return p


def _intact(p: Path) -> None:
    if p.is_dir():
        assert (p / "analysis.tdf").read_text() == "TDF" and (p / "sub" / "bin").read_text() == "BIN"
    else:
        assert p.read_text() == "DATA"


def _lifecycle(spec, inputs, out: Path, outcome: str):
    """stage, then either a successful run's cleanup or a failed staging's own cleanup."""
    if outcome == "failed":
        clash = _file(out.parent / "other" / Path(inputs[0].path).name, "OTHER")
        with pytest.raises((StagedNameClash, FileExistsError, staging.RemovalRefused)):
            _prepare_inputs(spec, (*inputs, _inp(clash)), out)
        return
    _, staged = _prepare_inputs(spec, inputs, out)
    _clean_staged(staged)


OUTCOMES = ["ok", "failed"]


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_in_place_file_and_directory_are_never_cleaned_up(tmp_path, outcome):
    out = tmp_path / "node"
    f = _file(out / "run.mzML")
    d = _tree(out / "run.d")
    _lifecycle(_spec(), (_inp(f, "run.mzML"), _inp(d, "run.d")), out, outcome)
    _intact(f)
    _intact(d)


@pytest.mark.parametrize("outcome", OUTCOMES)
@pytest.mark.parametrize("shape", ["hardlink", "symlink"])
def test_a_stale_alias_of_the_source_is_replaced_and_the_source_survives(tmp_path, outcome, shape):
    out = tmp_path / "node"
    out.mkdir()
    src = _file(tmp_path / "data" / "run.mzML")
    (os.link if shape == "hardlink" else os.symlink)(src, out / "run.mzML")
    staging.register_created(src, out / "run.mzML", shape)
    _lifecycle(_spec(), (_inp(src),), out, outcome)
    _intact(src)


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_a_source_reached_through_a_parent_alias_is_not_cleaned_up(tmp_path, outcome):
    real = tmp_path / "real" / "node"
    d = _tree(real / "run.d")
    f = _file(real / "run.mzML")
    alias_parent = tmp_path / "alias"
    alias_parent.symlink_to(tmp_path / "real")
    out = alias_parent / "node"                 # the staging directory, spelled through the alias
    _lifecycle(_spec(), (_inp(real / "run.d", "run.d"), _inp(real / "run.mzML", "run.mzML")), out, outcome)
    _intact(d)
    _intact(f)


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_a_junction_that_looks_like_a_directory_is_not_deleted_through(tmp_path, outcome, monkeypatch):
    out = tmp_path / "node"
    out.mkdir()
    src = _tree(tmp_path / "data" / "run.d")
    junction = out / "run.d"
    junction.symlink_to(src, target_is_directory=True)
    real_islink = os.path.islink
    monkeypatch.setattr(os.path, "islink", lambda p: False if Path(p) == junction else real_islink(p))
    real_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: False if self == junction else real_is_symlink(self))
    with pytest.raises((OSError, StagedNameClash)):
        staging.remove_staged(junction, output_root=out, sources=(src,),
                              manifest=staging.manifest_of(out, junction, kind="copy"))
    _intact(src)
    monkeypatch.undo()
    _intact(src)


def test_remove_staged_refuses_the_source_a_missing_record_and_the_outside(tmp_path):
    out = tmp_path / "node"
    out.mkdir()
    src = _file(out / "run.mzML")
    mine = _file(out / "mine.mzML")
    elsewhere = _file(tmp_path / "elsewhere.mzML")
    ok = staging.manifest_of(out, src, mine, kind="copy")
    for path, manifest in ((src, ok), (mine, {}), (elsewhere, staging.manifest_of(out, elsewhere))):
        with pytest.raises(staging.RemovalRefused):
            staging.remove_staged(path, output_root=out, sources=(src,), manifest=manifest)
        assert path.exists()
    assert staging.remove_staged(mine, output_root=out, sources=(src,), manifest=ok) is True
    assert not mine.exists() and src.read_text() == "DATA"


def test_a_comparison_that_fails_refuses_the_removal(tmp_path, monkeypatch):
    out = tmp_path / "node"
    out.mkdir()
    mine = _file(out / "mine.mzML")
    src = _file(tmp_path / "src.mzML")
    manifest = staging.manifest_of(out, mine)
    monkeypatch.setattr(os.path, "realpath", lambda p, *a, **k: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(mine, output_root=out, sources=(src,), manifest=manifest)
    monkeypatch.undo()
    assert mine.exists()
