"""Escape hatches on ``run.form: wrapper`` packs load and are still validated."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import packs
from topdown_agent.service.toolpacks import ToolpackError

_SUITE = {
    "pack_schema": 1, "id": "hatch-suite", "version": "1.0.0", "pack_rev": 1,
    "license": {"spdx": "MIT", "redistributable": True},
    "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
    "requires_types": ["_formats>=1"],
}


def _hatch_param(name: str) -> dict[str, Any]:
    return {"name": name, "type": "str", "default": "", "description": "Native options"}


def _load(
    tmp_path: Path,
    *,
    extra: Any = None,
    params: list[dict[str, Any]] = (),  # type: ignore[assignment]  reason: default empty sequence copied into list
    run: dict[str, Any] | None = None,
) -> Any:
    meta: dict[str, Any] = {
        "id": "hatch-tool", "label": "Hatch Tool", "summary": "Synthetic wrapper with an escape hatch",
        "family": ["convert"], "binary": {"program": "python3"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "min": 1,
                    "description": "Threads"}, *params],
        "run": run if run is not None else {"form": "wrapper", "script": "scripts/run.py"},
    }
    if extra is not None:
        meta["extra"] = extra
    suite_dir = tmp_path / "hatch-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / "hatch-tool"
    (tool_dir / "scripts").mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_SUITE), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    (tool_dir / "scripts" / "run.py").write_text("print('ok')\n", encoding="utf-8")
    return packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64",
                            packs_root=tmp_path)["hatch-tool"]


def test_wrapper_with_one_escape_hatch_loads(tmp_path: Path) -> None:
    spec = _load(tmp_path, extra={"param": "extra_args", "style": "argv"},
                 params=[_hatch_param("extra_args")])
    assert [h.param for h in spec.escape_hatches] == ["extra_args"]


def test_wrapper_escape_hatch_naming_undeclared_param_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ToolpackError, match="not declared params"):
        _load(tmp_path, extra={"param": "extra_args", "style": "argv"}, params=[])


def test_wrapper_with_two_escape_hatches_is_refused(tmp_path: Path) -> None:
    hatches = [{"param": "extra_a", "style": "argv", "program": "a"},
               {"param": "extra_b", "style": "argv", "program": "b"}]
    with pytest.raises(ToolpackError, match="at most one escape hatch per program"):
        _load(tmp_path, extra={"hatches": hatches},
              params=[_hatch_param("extra_a"), _hatch_param("extra_b")])


def test_wrapper_with_programs_and_two_bound_hatches_loads(tmp_path: Path) -> None:
    hatches = [
        {"param": "extra_a", "style": "argv", "program": "alpha"},
        {"param": "extra_b", "style": "argv", "program": "beta"},
    ]
    spec = _load(
        tmp_path,
        run={"form": "wrapper", "script": "scripts/run.py", "programs": ["alpha", "beta"]},
        extra={"hatches": hatches},
        params=[_hatch_param("extra_a"), _hatch_param("extra_b")],
    )
    assert [(h.program, h.param) for h in spec.escape_hatches] == [
        ("alpha", "extra_a"),
        ("beta", "extra_b"),
    ]


def test_wrapper_with_programs_and_subset_or_zero_hatches_loads(tmp_path: Path) -> None:
    run = {"form": "wrapper", "script": "scripts/run.py", "programs": ["alpha", "beta"]}
    spec_one = _load(
        tmp_path / "one",
        run=run,
        extra={"param": "extra_a", "style": "argv", "program": "alpha"},
        params=[_hatch_param("extra_a")],
    )
    assert [(h.program, h.param) for h in spec_one.escape_hatches] == [("alpha", "extra_a")]
    spec_none = _load(tmp_path / "none", run=run)
    assert spec_none.escape_hatches == ()


@pytest.mark.parametrize(
    "bad_run",
    [
        {"form": "command", "argv": ["python3", "{inputs}"], "programs": ["alpha"]},
        {"form": "steps", "steps": {"steps": [{"args": ["binary"]}]}, "programs": ["alpha"]},
    ],
)
def test_non_wrapper_declaring_run_programs_is_refused(tmp_path: Path, bad_run: dict[str, Any]) -> None:
    with pytest.raises(ToolpackError, match=r"form.*'wrapper'|'wrapper' was expected"):
        _load(tmp_path, run=bad_run)


@pytest.mark.parametrize(
    "bad_programs",
    [
        [],
        [""],
        ["  "],
        ["bad name"],
        ["a/b"],
        ["-flag"],
        [".hidden"],
        ["alpha", "alpha"],
    ],
)
def test_wrapper_run_programs_empty_invalid_or_duplicate_is_refused(
    tmp_path: Path,
    bad_programs: list[str],
) -> None:
    with pytest.raises(ToolpackError, match=r"run\.programs"):
        _load(tmp_path, run={"form": "wrapper", "script": "scripts/run.py", "programs": bad_programs})


@pytest.mark.parametrize(
    "hatches",
    [
        [{"param": "extra_a", "style": "argv", "program": "alpha"}, {"param": "extra_b", "style": "argv"}],
        [{"param": "extra_a", "style": "argv", "program": "alpha"},
         {"param": "extra_b", "style": "argv", "program": "alpha"}],
    ],
)
def test_wrapper_multiple_hatches_missing_or_duplicate_program_is_refused(
    tmp_path: Path,
    hatches: list[dict[str, Any]],
) -> None:
    with pytest.raises(ToolpackError, match="every listed hatch names its own program"):
        _load(
            tmp_path,
            run={"form": "wrapper", "script": "scripts/run.py", "programs": ["alpha", "beta"]},
            extra={"hatches": hatches},
            params=[_hatch_param("extra_a"), _hatch_param("extra_b")],
        )


def test_wrapper_hatch_missing_program_when_run_programs_declared_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ToolpackError, match="every hatch must name a program"):
        _load(
            tmp_path,
            run={"form": "wrapper", "script": "scripts/run.py", "programs": ["alpha", "beta"]},
            extra={"param": "extra_a", "style": "argv"},
            params=[_hatch_param("extra_a")],
        )


def test_wrapper_hatch_program_not_in_run_programs_is_refused(tmp_path: Path) -> None:
    hatches = [
        {"param": "extra_a", "style": "argv", "program": "alpha"},
        {"param": "extra_b", "style": "argv", "program": "gamma"},
    ]
    with pytest.raises(ToolpackError, match="run.programs"):
        _load(
            tmp_path,
            run={"form": "wrapper", "script": "scripts/run.py", "programs": ["alpha", "beta"]},
            extra={"hatches": hatches},
            params=[_hatch_param("extra_a"), _hatch_param("extra_b")],
        )


def test_wrapper_single_hatch_naming_program_without_run_programs_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ToolpackError, match="run.programs"):
        _load(
            tmp_path,
            extra={"param": "extra_a", "style": "argv", "program": "alpha"},
            params=[_hatch_param("extra_a")],
        )


def test_wrapper_hatches_exceeding_run_programs_count_is_refused(tmp_path: Path) -> None:
    hatches = [
        {"param": "extra_a", "style": "argv", "program": "alpha"},
        {"param": "extra_b", "style": "argv", "program": "beta"},
        {"param": "extra_c", "style": "argv", "program": "gamma"},
    ]
    with pytest.raises(ToolpackError, match="at most one escape hatch per program"):
        _load(
            tmp_path,
            run={"form": "wrapper", "script": "scripts/run.py", "programs": ["alpha", "beta"]},
            extra={"hatches": hatches},
            params=[_hatch_param("extra_a"), _hatch_param("extra_b"), _hatch_param("extra_c")],
        )


@pytest.mark.parametrize(
    "programs",
    [
        ["alpha\n"],
        ["alpha", "alpha\n"],
        ["alpha\r"],
    ],
)
def test_wrapper_run_programs_rejects_line_breaks(tmp_path: Path, programs: list[str]) -> None:
    """Python regex $ matches before trailing \\n; meta_problems must still reject CR/LF."""
    with pytest.raises(ToolpackError, match="line breaks"):
        _load(tmp_path, run={"form": "wrapper", "script": "scripts/run.py", "programs": programs})
