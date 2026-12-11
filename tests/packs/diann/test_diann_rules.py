"""Declarative steps build_command and input_rules/validate_inputs contracts for DIA-NN."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from topdown_agent.service import checks, hookkit, input_rules
from topdown_agent.service.input_rules_checks import declared_required_groups
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS


def _params(**overrides: object) -> dict[str, object]:
    params: dict[str, object] = {
        name: pd.default
        for name, pd in TOOL_SPECS["diann"].param_defs.items()
        if pd.default is not None
    }
    params.update(overrides)
    return params


def _files(tmp_path: Path, *names: str) -> tuple[Path, ...]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    for name in names:
        p = src / name
        if name.endswith(".d"):
            p.mkdir(exist_ok=True)
        else:
            p.write_text("x\n", encoding="utf-8")
    return tuple(src / name for name in names)


def _values_after(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _build(params: dict[str, object], inputs: tuple[Path, ...], out: Path) -> list[str]:
    res = TOOL_SPECS["diann"].build_command(params, inputs, out)
    assert isinstance(res, list)
    return res


def test_library_and_fasta_fall_back_to_matching_inputs(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "library.tsv", "db.fasta")
    argv = _build(_params(library_path="", fasta_path=""), inputs, tmp_path / "out")
    assert _values_after(argv, "--lib") == [str(inputs[1])]
    assert _values_after(argv, "--fasta") == [str(inputs[2])]


def test_explicit_library_wins_over_a_library_input(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "library.tsv", "mine.speclib")
    argv = _build(_params(library_path=str(inputs[2])), inputs[:2], tmp_path / "out")
    assert _values_after(argv, "--lib") == [str(inputs[2])]


def test_every_spectra_input_gets_its_own_f(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "b.mzXML", "c.raw", "library.tsv")
    argv = _build(_params(), inputs, tmp_path / "out")
    assert _values_after(argv, "--f") == [str(p) for p in inputs[:3]]


def test_library_free_search_needs_no_library(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "db.fasta")
    argv = _build(_params(library_path="", fasta_search=True), inputs, tmp_path / "out")
    assert "--lib" not in argv and "--fasta-search" in argv


def test_temp_dir_is_created_inside_the_node_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    argv = _build(_params(), _files(tmp_path, "a.mzML", "library.tsv"), out)
    assert _values_after(argv, "--temp") == [str(out / "diann_temp")]
    assert (out / "diann_temp").is_dir()


def test_preview_writes_nothing(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "library.tsv")
    with hookkit.preview():
        _build(_params(), inputs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(library_path="")
    before = copy.deepcopy(params)
    inputs = _files(tmp_path, "a.mzML", "library.tsv")
    outside = _tree(tmp_path)
    _build(params, inputs, tmp_path / "out")
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_build_refusal_no_library_exact_message(tmp_path: Path) -> None:
    with pytest.raises(InputError) as exc:
        _build(_params(library_path=""), _files(tmp_path, "a.mzML"), tmp_path / "out")
    assert str(exc.value) == (
        "step 'diann' [REQUIRE_LIBRARY]: diann requires `library_path` (.tsv / .speclib), "
        "or set `fasta_search=true` with `fasta_path` for a library-free search"
    )


def test_build_refusal_libfree_no_fasta_exact_message(tmp_path: Path) -> None:
    with pytest.raises(InputError) as exc:
        _build(_params(library_path="", fasta_search=True), _files(tmp_path, "a.mzML"), tmp_path / "out")
    assert str(exc.value) == (
        "step 'diann' [REQUIRE_FASTA]: diann fasta_search=true requires `fasta_path` (or a .fasta input)"
    )


def test_build_refusal_library_param_missing_exact_message(tmp_path: Path) -> None:
    missing = tmp_path / "nope.tsv"
    with pytest.raises(InputError) as exc:
        _build(_params(library_path=str(missing)), _files(tmp_path, "a.mzML"), tmp_path / "out")
    assert str(exc.value) == f"step 'diann' [LIBRARY_EXISTS]: diann library_path does not exist: {missing}"


def test_build_refusal_no_spectra_exact_message(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "library.tsv")
    with pytest.raises(InputError) as exc:
        _build(_params(), inputs, tmp_path / "out")
    assert str(exc.value) == (
        "step 'diann' [REQUIRE_SPECTRA]: diann requires at least one spectra input (.mzML/.mzXML/.d/.raw)"
    )


@pytest.mark.parametrize("bad_temp", ["../elsewhere", "/elsewhere/t"])
def test_build_refusal_temp_dir_escape_exact_message(tmp_path: Path, bad_temp: str) -> None:
    out = tmp_path / "out"
    with pytest.raises(InputError) as exc:
        _build(_params(temp_dir=bad_temp), _files(tmp_path, "a.mzML", "library.tsv"), out)
    assert str(exc.value) == (
        f"step 'diann' [TEMP_DIR_CONTAINMENT]: diann temp_dir 必须在本节点目录内（{out}），不能是 {bad_temp}"
    )


def test_build_refusal_temp_dir_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "td").symlink_to(outside, target_is_directory=True)
    with pytest.raises(InputError) as exc:
        _build(_params(temp_dir="td"), _files(tmp_path, "a.mzML", "library.tsv"), out)
    assert str(exc.value) == (
        f"step 'diann' [TEMP_DIR_CONTAINMENT]: diann temp_dir 必须在本节点目录内（{out}），不能是 td"
    )


@pytest.mark.parametrize("extra", ["--temp /tmp/x", "--TEMP=/tmp/x", "'--temp x'"])
def test_build_refusal_extra_temp_exact_message(tmp_path: Path, extra: str) -> None:
    out = tmp_path / "out"
    with pytest.raises(InputError) as exc:
        _build(_params(extra_cmdline=extra), _files(tmp_path, "a.mzML", "library.tsv"), out)
    assert str(exc.value) == (
        "step 'diann' [FORBID_EXTRA_TEMP]: diann 的 --temp 固定在本节点目录，"
        "extra_cmdline 里不能再写 --temp；需要时改用 temp_dir"
    )
    assert not (out / "diann_temp").exists()


def test_build_refusal_extra_cfg_exact_message(tmp_path: Path) -> None:
    with pytest.raises(InputError) as exc:
        _build(_params(extra_cmdline="--cfg other.cfg"), _files(tmp_path, "a.mzML", "library.tsv"), tmp_path / "out")
    assert str(exc.value) == (
        "step 'diann' [FORBID_EXTRA_CFG]: diann 的 extra_cmdline 里不能用 --cfg："
        "配置文件里可以写 --temp，把临时文件引到本节点目录之外；请把需要的选项直接写进 extra_cmdline"
    )


def test_validate_refusal_declarative_rules_exact_messages(tmp_path: Path) -> None:
    spec = TOOL_SPECS["diann"]
    lib = _files(tmp_path, "library.tsv")[0]
    ghost_mzml = tmp_path / "ghost.mzML"
    ghost_fasta = tmp_path / "ghost.fasta"
    mzml = _files(tmp_path, "a.mzML")[0]

    with pytest.raises(InputError) as exc_empty:
        checks.validate_inputs(spec, (), _params())
    assert str(exc_empty.value) == "step 'diann' [inputs.count]: diann requires at least one spectra input"

    with pytest.raises(InputError) as exc_no_spec:
        checks.validate_inputs(spec, (lib,), _params())
    assert str(exc_no_spec.value) == (
        "step 'diann' [inputs.groups.spectra]: diann requires at least one spectra input (.mzML/.mzXML/.d/.raw)"
    )

    with pytest.raises(InputError) as exc_missing:
        checks.validate_inputs(spec, (ghost_mzml,), _params())
    assert str(exc_missing.value) == f"step 'diann' [inputs.spectra.exists]: input does not exist: {ghost_mzml}"

    with pytest.raises(InputError) as exc_missing_fa:
        checks.validate_inputs(spec, (mzml, ghost_fasta), _params(fasta_search=True))
    assert str(exc_missing_fa.value) == f"step 'diann' [inputs.fasta.exists]: input does not exist: {ghost_fasta}"


def test_missing_library_input_tsv_rejected_by_declarative_exists_not_build_guard(tmp_path: Path) -> None:
    """LIBRARY_EXISTS checks library_path only; missing library*.tsv input is caught by input_rules.exists."""
    spec = TOOL_SPECS["diann"]
    mzml = _files(tmp_path, "a.mzML")[0]
    missing_lib = tmp_path / "library.tsv"

    with pytest.raises(InputError) as exc:
        checks.validate_inputs(spec, (mzml, missing_lib), _params(library_path=""))
    assert str(exc.value) == f"step 'diann' [inputs.library.exists]: input does not exist: {missing_lib}"

    argv = _build(_params(library_path=""), (mzml, missing_lib), tmp_path / "out")
    assert _values_after(argv, "--lib") == [str(missing_lib)]


def test_validate_refusal_foreign_and_param_requirements_exact_messages(tmp_path: Path) -> None:
    spec = TOOL_SPECS["diann"]
    mzml, notes, psm, lib, fa = _files(tmp_path, "a.mzML", "notes.txt", "psm.tsv", "library.tsv", "db.fasta")
    nope = tmp_path / "nope.tsv"
    ghost_notes = tmp_path / "ghost.txt"

    with pytest.raises(InputError) as exc_foreign:
        checks.validate_inputs(spec, (mzml, notes), _params())
    assert str(exc_foreign.value) == (
        "step 'diann' [inputs.reject_unmatched]: "
        "diann inputs must be .mzML/.mzXML/.d/.raw, library*.tsv or .fasta (got notes.txt)"
    )

    with pytest.raises(InputError) as exc_foreign_before_param:
        checks.validate_inputs(spec, (mzml, ghost_notes), _params(fasta_search=True))
    assert str(exc_foreign_before_param.value) == (
        "step 'diann' [inputs.reject_unmatched]: "
        "diann inputs must be .mzML/.mzXML/.d/.raw, library*.tsv or .fasta (got ghost.txt)"
    )

    with pytest.raises(InputError) as exc_tsv:
        checks.validate_inputs(spec, (mzml, psm), _params())
    assert str(exc_tsv.value) == (
        "step 'diann' [inputs.reject_unmatched]: "
        "diann inputs must be .mzML/.mzXML/.d/.raw, library*.tsv or .fasta (got psm.tsv)"
    )

    with pytest.raises(ParamError) as exc_no_lib:
        checks.validate_inputs(spec, (mzml,), _params())
    assert str(exc_no_lib.value) == (
        "step 'diann' [MISSING_LIBRARY]: library_path param is required "
        "(or upstream easypqp must supply library*.tsv, or set fasta_search=true for a library-free search)"
    )

    with pytest.raises(ParamError) as exc_libfree:
        checks.validate_inputs(spec, (mzml,), _params(fasta_search=True))
    assert str(exc_libfree.value) == (
        "step 'diann' [MISSING_FASTA]: fasta_search=true requires fasta_path (or a .fasta input)"
    )

    with pytest.raises(ParamError) as exc_missing_lib:
        checks.validate_inputs(spec, (mzml,), _params(library_path=str(nope)))
    assert str(exc_missing_lib.value) == f"library_path does not exist: {nope}"

    checks.validate_inputs(spec, (mzml, lib), _params(fasta_search=True))
    checks.validate_inputs(spec, (mzml,), _params(fasta_search=True, library_path=str(lib)))
    checks.validate_inputs(spec, (mzml,), _params(fasta_search=True, fasta_path=str(fa)))


def test_library_slot_binds_library_tsv_and_required_groups_preserved(tmp_path: Path) -> None:
    spec = TOOL_SPECS["diann"]
    mzml, lib1, lib2, psm, bruker, fa = _files(
        tmp_path, "a.mzML", "library.tsv", "my_library.TSV", "psm.tsv", "s2.d", "db.fasta",
    )
    bound = input_rules.bind_inputs(spec, (mzml, lib1, lib2, psm, bruker, fa))
    assert bound["spectra"] == (mzml,)
    assert bound["spectra_bruker_d"] == (bruker,)
    assert bound["library"] == (lib1, lib2)
    assert bound["fasta"] == (fa,)
    assert [s.role for s in spec.inputs] == ["spectra", "spectra_raw", "spectra_bruker_d", "spectra_mzxml", "library"]
    assert declared_required_groups(spec) == ("spectra",)
    checks.validate_inputs(spec, (mzml, bruker, lib2, fa), _params())
    checks.validate_inputs(spec, (mzml, fa), _params(fasta_search=True))


def test_diann_has_no_hooks_module() -> None:
    spec = TOOL_SPECS["diann"]
    assert spec.pack is not None
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()
