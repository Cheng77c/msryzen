"""Platform override contracts for the msconvert pack."""
from __future__ import annotations

from topdown_agent.service.packs import loader as pack_loader

_SUITE_DIR = pack_loader.PACKS_DIR / "msconvert" / "3.0.26058"


def test_msconvert_platform_overrides_linux_vs_windows() -> None:
    linux_spec = pack_loader.load_suite(_SUITE_DIR, origin="builtin", strict=True, platform="linux-64")["msconvert"]
    win_spec = pack_loader.load_suite(_SUITE_DIR, origin="builtin", strict=True, platform="win-64")["msconvert"]

    assert linux_spec.launcher == "wine"
    assert linux_spec.wine == {"path_limit": 250, "display": True}
    assert linux_spec.tty_output is True

    assert win_spec.launcher is None
    assert win_spec.wine is None
    assert win_spec.tty_output is False


def test_msconvert_uses_declarative_steps_and_l4_checks() -> None:
    spec = pack_loader.load_suite(_SUITE_DIR, origin="builtin", strict=True, platform="linux-64")["msconvert"]
    assert spec.pack is not None
    meta = spec.pack.meta
    assert meta["run"]["form"] == "steps"
    assert meta["run"]["kind"] == "steps"
    assert not meta.get("hooks")
    assert not (_SUITE_DIR / "tools" / "msconvert" / "hooks.py").exists()
    assert meta["input_rules"]["collect"] == {"include_checks": True}
    assert not hasattr(spec, "hooks")
    check_ids = [c["id"] for c in meta.get("checks") or ()]
    assert check_ids == ["conversion_failed_log", "mzml_closed", "mzxml_closed", "verify_zlib"]
    assert all(c.get("fail_run") is True for c in meta["checks"])
