"""maxquant hooks: what build_command does that a declaration cannot.

The argv and mqpar.xml are pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the reasons the builder stays a hook (L2b §3.4): spectra staged into the node
directory as real files, with content-dependent rewrites, and mqpar.xml rendered from the
shipped XML template with the staged paths.
"""
from __future__ import annotations

import ast
import copy
import inspect
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from topdown_agent.service import hookkit
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("maxquant")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["maxquant"].param_defs.items()
              if pd.default is not None}
    params.update(fasta_path="/db/target.fasta", binary_path="/opt/maxquant/MaxQuantCmd.dll")
    params.update(overrides)
    return params


def _inputs(src: Path, names: tuple[str, ...] = ("a.raw", "b.raw")) -> tuple[Path, ...]:
    src.mkdir()
    for name in names:
        (src / name).write_bytes(b"raw-bytes-" + name.encode())
    return tuple(src / name for name in names)


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    return out


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_spectra_are_staged_into_output_dir_as_real_files(tmp_path: Path) -> None:
    out = _out(tmp_path)
    HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    for name in ("a.raw", "b.raw"):
        staged = out / name
        assert staged.is_file() and not staged.is_symlink()
        assert staged.read_bytes() == b"raw-bytes-" + name.encode()


def test_mqpar_is_rendered_from_the_template_with_the_staged_paths(tmp_path: Path) -> None:
    out = _out(tmp_path)
    argv = HOOKS.build_command(_params(threads=3), _inputs(tmp_path / "src"), out)
    assert argv == ["/opt/maxquant/MaxQuantCmd.dll", str(out / "mqpar.xml")]
    root = ET.fromstring((out / "mqpar.xml").read_text(encoding="utf-8"))
    assert [e.text for e in root.findall("./filePaths/string")] == [str(out / "a.raw"), str(out / "b.raw")]
    assert [e.text for e in root.findall("./experiments/string")] == ["a", "b"]
    assert root.find("./numThreads").text == "3"
    assert root.find("./fastaFiles/FastaFileInfo/fastaFilePath").text == "/db/target.fasta"


def test_mzml_with_leading_ms2_is_staged_as_a_rewrite_and_noted(tmp_path: Path, monkeypatch) -> None:
    rewrites: list[tuple[Path, Path, bool, int]] = []

    def rewrite(src: Path, dst: Path, *, inflate: bool, drop_leading: int) -> None:
        rewrites.append((src, dst, inflate, drop_leading))
        dst.write_bytes(b"rewritten")

    monkeypatch.setattr(HOOKS, "has_zlib_arrays", lambda path: False)
    monkeypatch.setattr(HOOKS, "leading_orphan_count", lambda path: 2)
    monkeypatch.setattr(HOOKS, "decompress_indexed_copy", rewrite)
    out = _out(tmp_path)
    (src,) = _inputs(tmp_path / "src", ("cut.mzML",))
    HOOKS.build_command(_params(), (src,), out)
    assert rewrites == [(src.resolve(), out / "cut.mzML", False, 2)]
    assert (out / "cut.mzML").read_bytes() == b"rewritten"
    assert json.loads((out / "maxquant_staging_notes.json").read_text()) == {"cut.mzML": 2}
    assert src.read_bytes() == b"raw-bytes-cut.mzML"


def test_launcher_path_is_prepended_to_the_binary(tmp_path: Path) -> None:
    out = _out(tmp_path)
    argv = HOOKS.build_command(_params(launcher_path="/opt/dotnet/dotnet"), _inputs(tmp_path / "src"), out)
    assert argv == ["/opt/dotnet/dotnet", "/opt/maxquant/MaxQuantCmd.dll", str(out / "mqpar.xml")]


def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = _out(tmp_path)
    with hookkit.preview():
        argv = HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    assert argv[-1] == str(out / "mqpar.xml")
    assert list(out.iterdir()) == []


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params()
    before = copy.deepcopy(params)
    out = _out(tmp_path)
    inputs = _inputs(tmp_path / "src")
    outside = _tree(tmp_path)
    HOOKS.build_command(params, inputs, out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
