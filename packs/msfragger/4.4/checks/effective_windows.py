"""Advisory L4 check deriving effective precursor and fragment windows for receipt reporting."""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

_OVERRIDDEN = "已由扩展参数覆盖，见运行参数"
_UNITS = {"0": "Da", "1": "ppm"}
_PRECURSOR_EXTRA_KEYS = ("precursor_mass_lower", "precursor_mass_upper", "precursor_mass_units")
_MAX_PARAMS_BYTES = 256 << 10


def _parse_extra_params(raw: Any) -> dict[str, str]:
    if not raw or not isinstance(raw, str):
        return {}
    out: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        for entry in line.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            if "=" not in entry:
                return {}
            key, _, value = entry.partition("=")
            key = key.strip()
            if not key:
                return {}
            out[key] = value.strip()
    return out


def _precursor_window_fact(values: dict[str, Any], extra: dict[str, str]) -> Any | None:
    da = (values.get("precursor_mass_lower_da"), values.get("precursor_mass_upper_da"))
    has_da = all(v is not None for v in da)
    if not has_da and not any(k in extra for k in _PRECURSOR_EXTRA_KEYS):
        return None
    try:
        if has_da:
            lower, upper, unit = float(da[0]), float(da[1]), "0"
        else:
            tolerance = float(values["precursor_tolerance_ppm"])
            lower, upper, unit = -tolerance, tolerance, "1"
        return {
            "lower": float(extra.get("precursor_mass_lower", lower)),
            "upper": float(extra.get("precursor_mass_upper", upper)),
            "unit": _UNITS[extra.get("precursor_mass_units", unit)],
        }
    except (KeyError, TypeError, ValueError):
        return _OVERRIDDEN


def _fragment_tolerance_fact(values: dict[str, Any], extra: dict[str, str]) -> Any | None:
    if "fragment_mass_units" not in extra:
        return None
    try:
        raw_tol = extra.get("fragment_mass_tolerance", values.get("fragment_tolerance_ppm"))
        return {
            "value": float(raw_tol),
            "unit": _UNITS[extra["fragment_mass_units"]],
        }
    except (KeyError, TypeError, ValueError):
        return _OVERRIDDEN


def _read_rendered_isotope_error(output_root: Any) -> str | None:
    if not isinstance(output_root, str) or not output_root:
        return None
    params_path = Path(output_root) / "fragger.params"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(params_path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_PARAMS_BYTES)
    except OSError:
        return None
    finally:
        if fd >= 0:
            os.close(fd)
    for line in raw.decode("utf-8", errors="replace").splitlines():
        key, sep, val = line.partition("=")
        if sep and key.strip() == "isotope_error":
            return val.split("#", 1)[0].strip()
    return None


def _effective_isotope_error_fact(
    values: dict[str, Any], extra: dict[str, str], output_root: Any,
) -> str | None:
    if "isotope_error" in extra:
        return None
    requested = str(values.get("isotope_error", "0/1/2"))
    rendered = _read_rendered_isotope_error(output_root)
    if rendered is not None:
        return rendered if rendered != requested else None
    try:
        file_data_type = int(values.get("data_type", 0))
    except (TypeError, ValueError):
        return None
    if "data_type" in extra:
        try:
            file_data_type = int(str(extra["data_type"]).split()[0])
        except ValueError:
            pass
    if file_data_type > 0 and requested not in ("0", ""):
        return "0"
    return None


def _load_context(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default=None)
    ns, _ = parser.parse_known_args(argv)
    if ns.context:
        return json.loads(Path(ns.context).read_text(encoding="utf-8"))
    raw = sys.stdin.read()
    return json.loads(raw) if raw.strip() else {}


def main(argv: list[str] | None = None) -> int:
    """Compute effective precursor/fragment windows and tool-adjusted params, printing L4 JSON."""
    ctx = _load_context(argv)
    values = ctx.get("params") if isinstance(ctx.get("params"), dict) else {}
    extra = _parse_extra_params(values.get("extra_params"))
    facts: dict[str, Any] = {}
    precursor = _precursor_window_fact(values, extra)
    if precursor is not None:
        facts["precursor_window"] = precursor
    fragment = _fragment_tolerance_fact(values, extra)
    if fragment is not None:
        facts["fragment_tolerance"] = fragment
    isotope = _effective_isotope_error_fact(values, extra, ctx.get("output_root"))
    if isotope is not None:
        facts["effective_isotope_error"] = isotope
    print(json.dumps({"status": "passed", "facts": facts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
