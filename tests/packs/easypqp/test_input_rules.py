"""Declarative input_rules tests for easypqp via checks.validate_inputs."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, input_rules, input_rules_checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

_MSG_PEPPXML = (
    "easypqp requires (interact.pep.xml from peptideprophet/iprophet, "
    "≥1 mzML from msconvert, psm.tsv from philosopher-report); got {got}"
)
_MSG_PSM = "easypqp requires (≥1 mzML from msconvert, psm.tsv from philosopher-report); got {got}"


def _defaults(**overrides: object) -> dict[str, object]:
    spec = TOOL_SPECS["easypqp"]
    params = {name: pdef.default for name, pdef in spec.param_defs.items() if pdef.default is not None}
    params.update(overrides)
    return params


def _touch(root: Path, names: tuple[str, ...], *, missing: frozenset[str] = frozenset()) -> tuple[Path, ...]:
    paths: list[Path] = []
    for name in names:
        path = root / name
        if name not in missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        paths.append(path)
    return tuple(paths)


def test_easypqp_validate_inputs_is_declarative() -> None:
    spec = TOOL_SPECS["easypqp"]
    assert input_rules.has_input_rules(spec)
    assert spec.pack is not None
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()
    assert "spectra" in input_rules_checks.declared_required_groups(spec)


@pytest.mark.parametrize(
    ("names", "params", "expected"),
    [
        (
            (),
            {},
            "step 'easypqp' [inputs.groups.psms]: " + _MSG_PEPPXML.format(got=[]),
        ),
        (
            ("interact-a.pep.xml", "a.mzML"),
            {},
            "step 'easypqp' [inputs.groups.psms]: " + _MSG_PEPPXML.format(got=["interact-a.pep.xml", "a.mzML"]),
        ),
        (
            ("interact-a.pep.xml", "a.mzML", "peptide.tsv"),
            {},
            "step 'easypqp' [inputs.groups.psms]: "
            + _MSG_PEPPXML.format(got=["interact-a.pep.xml", "a.mzML", "peptide.tsv"]),
        ),
        (
            ("interact-a.pep.xml", "psm.tsv"),
            {},
            "step 'easypqp' [inputs.groups.spectra]: "
            + _MSG_PEPPXML.format(got=["interact-a.pep.xml", "psm.tsv"]),
        ),
        (
            ("a.mzML", "psm.tsv"),
            {},
            "step 'easypqp' [inputs.groups.pepxml_xml]: " + _MSG_PEPPXML.format(got=["a.mzML", "psm.tsv"]),
        ),
        (
            ("notes.xml", "a.mzML", "psm.tsv"),
            {},
            "step 'easypqp' [inputs.groups.pepxml_xml]: "
            + _MSG_PEPPXML.format(got=["notes.xml", "a.mzML", "psm.tsv"]),
        ),
        (
            ("psm.tsv",),
            {"convert_from_psm": True},
            "step 'easypqp' [inputs.groups.spectra]: " + _MSG_PSM.format(got=["psm.tsv"]),
        ),
        (
            ("a.mzML",),
            {"convert_from_psm": True},
            "step 'easypqp' [inputs.groups.psms]: " + _MSG_PSM.format(got=["a.mzML"]),
        ),
    ],
)
def test_group_refusals_match_exact_messages(
    tmp_path: Path,
    names: tuple[str, ...],
    params: dict[str, object],
    expected: str,
) -> None:
    inputs = _touch(tmp_path, names)
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(TOOL_SPECS["easypqp"], inputs, _defaults(**params))
    assert str(exc.value) == expected


@pytest.mark.parametrize(
    ("names", "missing_name", "role", "params"),
    [
        (("interact-a.pep.xml", "ghost.mzML", "psm.tsv"), "ghost.mzML", "spectra", {}),
        (("interact-a.pep.xml", "a.mzML", "psm.tsv"), "psm.tsv", "psms", {}),
        (("interact-zzz.pep.xml", "a.mzML", "psm.tsv"), "interact-zzz.pep.xml", "pepxml_xml",
         {"convert_from_psm": True}),
    ],
)
def test_missing_file_refusal_matches_exact_message(
    tmp_path: Path,
    names: tuple[str, ...],
    missing_name: str,
    role: str,
    params: dict[str, object],
) -> None:
    inputs = _touch(tmp_path, names, missing=frozenset({missing_name}))
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(TOOL_SPECS["easypqp"], inputs, _defaults(**params))
    assert str(exc.value) == f"step 'easypqp' [inputs.{role}.exists]: input does not exist: {tmp_path / missing_name}"


@pytest.mark.parametrize(
    ("names", "params"),
    [
        (("interact-a.pep.xml", "a.mzML", "psm.tsv"), {}),
        (("interact-a.pep.xml", "a.mzXML", "psm.tsv", "peptide.tsv"), {}),
        (("a.mzML", "b.mzML", "psm.tsv"), {"convert_from_psm": True}),
        (("interact-zzz.pep.xml", "a.mzML", "psm.tsv"), {"convert_from_psm": True}),
    ],
)
def test_valid_inputs_pass(tmp_path: Path, names: tuple[str, ...], params: dict[str, object]) -> None:
    inputs = _touch(tmp_path, names)
    checks.validate_inputs(TOOL_SPECS["easypqp"], inputs, _defaults(**params))


def test_non_pepxml_xml_file_is_not_matched_by_pepxml_slot(tmp_path: Path) -> None:
    """Only paths ending with .pep.xml bind pepxml_xml; x.pep.xml.bak.xml is ignored."""
    spec = TOOL_SPECS["easypqp"]
    pepxml_xml_slot = next(s for s in spec.inputs if s.role == "pepxml_xml")
    assert pepxml_xml_slot.extensions == (".xml",)

    # convert_from_psm: true must not refuse a nonexistent x.pep.xml.bak.xml via exists.
    psm_inputs = _touch(
        tmp_path / "psm_mode",
        ("x.pep.xml.bak.xml", "a.mzML", "psm.tsv"),
        missing=frozenset({"x.pep.xml.bak.xml"}),
    )
    checks.validate_inputs(spec, psm_inputs, _defaults(convert_from_psm=True))

    # convert_from_psm: false must still report missing .pep.xml (not missing file).
    only_bak = _touch(
        tmp_path / "no_pep",
        ("x.pep.xml.bak.xml", "a.mzML", "psm.tsv"),
        missing=frozenset({"x.pep.xml.bak.xml"}),
    )
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(spec, only_bak, _defaults())
    assert str(exc.value) == (
        "step 'easypqp' [inputs.groups.pepxml_xml]: "
        + _MSG_PEPPXML.format(got=["x.pep.xml.bak.xml", "a.mzML", "psm.tsv"])
    )

    # With a real .pep.xml present, a nonexistent x.pep.xml.bak.xml is ignored.
    with_real = _touch(
        tmp_path / "with_real",
        ("interact-a.pep.xml", "x.pep.xml.bak.xml", "a.mzML", "psm.tsv"),
        missing=frozenset({"x.pep.xml.bak.xml"}),
    )
    checks.validate_inputs(spec, with_real, _defaults())
