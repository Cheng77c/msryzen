"""Per-suite tests split from tests/service/test_staging_links.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.invariants.conftest import (
    run_stubbed,
    stubbed_spec,
)
from tests.service.test_staging_links import (
    _inp,
    _isolated_workspace,  # noqa: F401  reason: pytest autouse fixture
    _sha256,
)
from topdown_agent.service.execution import staging_io
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks and /bin/sh stubs")


@pytest.mark.parametrize(("ext", "fmt"), [(".mzML", "mzML"), (".mzXML", "mzXML")])
def test_msconvert_open_format_inputs_keep_original_path(tmp_path: Path, ext: str, fmt: str) -> None:
    """Open-format inputs keep original paths so --outfile does not collide with a symlink."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    src = src_dir / f"sample{ext}"
    src.write_text('<?xml version="1.0"?><mzML></mzML>\n', encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["msconvert"]

    assert staging_io.preview_inputs(spec, (_inp(src),), out) == (src,)
    prepared, staged = staging_io._prepare_inputs(spec, (_inp(src),), out, run_id=f"msc_{fmt}")
    assert prepared == (src,)
    assert staged == []
    assert not (out / f"sample{ext}").exists()
    assert not (out / f"sample{ext}").is_symlink()

    argv = spec.build_command({"binary_path": "msconvert", "output_format": fmt}, prepared, out)
    assert str(src) in argv and str(out / f"sample{ext}") not in argv
    assert argv[argv.index("--outfile") + 1] == f"sample{ext}"

@pytest.mark.parametrize(("ext", "fmt"), [(".mzML", "mzML"), (".mzXML", "mzXML")])
async def test_msconvert_open_format_run_writes_output_without_symlink_collision(
    tmp_path: Path, ext: str, fmt: str
) -> None:
    """End-to-end stubbed msconvert run receives original open-format path and claims output."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    src = src_dir / f"sample{ext}"
    tag = "mzML" if fmt == "mzML" else "mzXML"
    src.write_text(f'<?xml version="1.0"?><{tag}></{tag}>\n', encoding="utf-8")
    before_sha = _sha256(src)
    seen_inputs: list[Path] = []

    def stub(argv: list[str], _p: dict, ins: tuple[Path, ...], out_dir: Path) -> list[str]:
        seen_inputs.extend(ins)
        target_name = argv[argv.index("--outfile") + 1]
        script = (
            "import pathlib, sys\n"
            "in_p, out_p, body = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]\n"
            "if in_p == out_p or out_p.exists() or out_p.is_symlink():\n"
            "    sys.stderr.write('Output filepath is the same as input filepath\\n')\n"
            "    sys.exit(1)\n"
            "out_p.write_text(body, encoding='utf-8')\n"
        )
        return [sys.executable, "-c", script, str(ins[0]), str(out_dir / target_name),
                f'<?xml version="1.0"?><{tag}></{tag}>\n']

    spec, probe = stubbed_spec(TOOL_SPECS["msconvert"], stub)
    out = tmp_path / "node"
    res = await run_stubbed(spec, (src,), {"binary_path": sys.executable, "output_format": fmt, "run_id": fmt}, out)
    assert probe.reached, probe.error
    assert res.status == "completed", res.error_message
    assert seen_inputs == [src]
    assert (out / f"sample{ext}").is_file() and not (out / f"sample{ext}").is_symlink()
    assert str(out / f"sample{ext}") in res.output_files
    assert _sha256(src) == before_sha

@pytest.mark.parametrize("open_ext", [".mzML", ".mzXML"])
def test_msconvert_keeps_raw_symlinked_alongside_open_format_path(tmp_path: Path, open_ext: str) -> None:
    """In one mixed step, .raw is still symlinked while .mzML/.mzXML keeps its original path."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    raw = src_dir / "sample.raw"
    raw.write_bytes(b"RAW")
    open_in = src_dir / f"other{open_ext}"
    open_in.write_text('<?xml version="1.0"?><mzML></mzML>\n', encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["msconvert"]

    assert staging_io.preview_inputs(spec, (_inp(raw), _inp(open_in)), out) == (out / "sample.raw", open_in)
    prepared, staged = staging_io._prepare_inputs(spec, (_inp(raw), _inp(open_in)), out, run_id="msc_mix")
    try:
        assert prepared == (out / "sample.raw", open_in)
        assert staged == [out / "sample.raw"]
        assert (out / "sample.raw").is_symlink() and (out / "sample.raw").samefile(raw)
        assert not (out / f"other{open_ext}").exists()
        assert not (out / f"other{open_ext}").is_symlink()
    finally:
        staging_io._clean_staged(staged)
