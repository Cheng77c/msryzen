"""Declarative steps, input_rules, and win-64 platform_overrides for informed-proteomics."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.specs import TOOL_SPECS

SUITE_DIR = Path(__file__).resolve().parents[3] / "packs" / "informed-proteomics" / "1.1.7867"


def test_promex_has_no_hooks_file_or_declaration() -> None:
    assert not (SUITE_DIR / "tools" / "promex" / "hooks.py").exists()
    spec = TOOL_SPECS["promex"]
    assert spec.pack is not None
    assert not spec.pack.meta.get("hooks")


@pytest.mark.parametrize(
    ("setup", "expected_fragment"),
    [
        ("empty", "promex requires exactly one input file"),
        ("two", "promex requires exactly one input file"),
        ("bad_ext", "promex input validation failed: unsupported extension: .mgf"),
        ("dot_d", "promex input validation failed: unsupported extension: .d"),
        ("missing", "does not exist"),
        ("zero_bytes", "is empty"),
        ("is_dir", "is not a file"),
    ],
)
def test_promex_declarative_validate_inputs_raises_wrapped_input_error(
    setup: str, expected_fragment: str, tmp_path: Path,
) -> None:
    if setup == "empty":
        inputs: tuple[Path, ...] = ()
    elif setup == "two":
        a, b = tmp_path / "a.pbf", tmp_path / "b.pbf"
        a.write_bytes(b"pbf")
        b.write_bytes(b"pbf")
        inputs = (a, b)
    elif setup == "bad_ext":
        p = tmp_path / "a.mgf"
        p.write_text("BEGIN IONS\n")
        inputs = (p,)
    elif setup == "dot_d":
        d = tmp_path / "a.d"
        d.mkdir()
        inputs = (d,)
    elif setup == "missing":
        inputs = (tmp_path / "a.pbf",)
    elif setup == "zero_bytes":
        p = tmp_path / "a.pbf"
        p.write_bytes(b"")
        inputs = (p,)
    else:
        d = tmp_path / "a.pbf"
        d.mkdir()
        inputs = (d,)

    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(TOOL_SPECS["promex"], inputs, {})
    assert isinstance(exc_info.value, ValueError)
    msg = str(exc_info.value)
    assert msg.startswith("step 'promex' [inputs.")
    assert expected_fragment in msg


@pytest.mark.parametrize("tool_id", ("pbfgen", "promex", "mspathfindert"))
def test_win64_platform_override_clears_wine_launcher_and_limits(tool_id: str) -> None:
    win_specs = pack_loader.load_suite(SUITE_DIR, origin="builtin", strict=True, platform="win-64")
    spec = win_specs[tool_id]
    assert spec.launcher is None
    assert spec.wine is None
