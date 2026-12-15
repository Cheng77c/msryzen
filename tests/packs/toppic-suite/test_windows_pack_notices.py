"""Contract of the checked-in Windows TopPIC pack: pruned to the CLI programs, notices for what remains."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
SUITE_DIR = REPO / "packs/toppic-suite/1.8.1"


def test_windows_pack_prunes_to_cli_and_ships_notices_for_every_kept_dll() -> None:
    entry = yaml.safe_load((SUITE_DIR / "suite.yml").read_text(encoding="utf-8"))["platforms"]["win-64"]
    keep = entry["keep"]
    top = "toppic-windows-1.8.1"
    assert not any("_gui" in k or "Qt5" in k or k.endswith((".a", ".lib")) for k in keep)
    assert f"{top}/LICENSE" in keep
    assert {f"{top}/topfd.exe", f"{top}/toppic.exe"} <= set(keep)
    licenses = SUITE_DIR / "licenses" / "win-64"
    notices = (licenses / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    kept_dlls = [k.rsplit("/", 1)[1] for k in keep if k.endswith(".dll")]
    assert kept_dlls
    for dll in kept_dlls:
        assert dll in notices, f"{dll} is shipped but missing from THIRD-PARTY-NOTICES.txt"
    assert "SPDX" in notices


def test_notices_ship_the_texts_the_licenses_require() -> None:
    licenses = SUITE_DIR / "licenses" / "win-64"
    assert "Apache License" in (licenses / "LICENSE-Apache-2.0.txt").read_text(encoding="utf-8")
    assert "Version 2.0, January 2004" in (licenses / "LICENSE-Apache-2.0.txt").read_text(encoding="utf-8")
    assert "Xerces" in (licenses / "NOTICE-xerces-c.txt").read_text(encoding="utf-8")
    assert "onnxruntime" in (licenses / "ThirdPartyNotices-onnxruntime-1.14.1.txt").read_text(encoding="utf-8").lower()
    icu = (licenses / "LICENSE-icu-75.1.txt").read_text(encoding="utf-8")
    for needle in ("UNICODE LICENSE V3", "Lao", "Burmese", "IPA"):
        assert needle in icu, needle
    notices = (licenses / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "LICENSE-icu-75.1.txt" in notices
    assert "popper.js" in notices.lower() and "Federico Zivolo" in notices
    assert "toppic-windows-1.8.1/LICENSE and" not in notices
