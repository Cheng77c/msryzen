"""Security red tests for validate-stage content checks (FIFO, symlink, and workspace confinement)."""
from __future__ import annotations

import contextlib
import errno
import os
import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_thread_store, seed_thread, state_env
from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import (
    beneath_io,
    beneath_read,
    checks,
    hookkit,
    input_formats,
    input_rules_checks,
    resource_check,
    specs,
)
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs import param_rules

_ALL_SLOT_CHECKS: list[tuple[str, str, str, str, dict[str, Any]]] = [
    ("fasta.header", ".fasta", ">sp|P1|A\nACDE\n", "not fasta\n", {}),
    ("xml.header", ".mzML", '<?xml version="1.0"?><mzML/>', "not xml\n", {}),
    ("fasta.has_decoys", ".fasta", ">sp|P1\nACDE\n>rev_P1\nEDCA\n", ">sp|P1\nACDE\n", {"prefix": "rev_"}),
    ("fasta.no_decoys", ".fasta", ">sp|P1\nACDE\n", ">sp|P1\nACDE\n>rev_P1\nEDCA\n", {}),
    (
        "pepxml.closed",
        ".pep.xml",
        "<msms_pipeline_analysis></msms_pipeline_analysis>\n",
        "<msms_pipeline_analysis>",
        {},
    ),
    ("msalign.ion_blocks", ".msalign", "BEGIN IONS\nID=1\nEND IONS\n", "# empty\n", {}),
    ("ptm.table", ".txt", "Phospho,79.966331,STY,any,21\n", "bad,row\n", {}),
    (
        "mzml.ion_mobility",
        ".mzML",
        '<mzML><spectrum index="0"><cvParam name="inverse reduced ion mobility"/></spectrum></mzML>',
        '<mzML><spectrum index="0"><cvParam name="ms level"/></spectrum></mzML>',
        {},
    ),
]


class _FifoBlockedError(BaseException):
    """Raised on SIGALRM when a check blocks on a FIFO (must bypass except OSError/Exception)."""


@contextlib.contextmanager
def _alarm_guard(seconds: int = 2) -> Iterator[None]:
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _on_alarm(_signum: int, _frame: object) -> None:
        raise _FifoBlockedError("content check blocked on FIFO")

    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def _tool_id(check_id: str) -> str:
    return f"sec-{check_id.replace('.', '-').replace('_', '-')}"


def _slot_check_spec(tmp_path: Path, check_id: str, ext: str, extra_cfg: dict[str, Any]) -> Any:
    safe_id = _tool_id(check_id)
    check_entry: dict[str, Any] = {"id": check_id, **extra_cfg}
    return load_synth(
        tmp_path / f"pack-{safe_id}",
        tool_id=safe_id,
        inputs=[
            {
                "role": "target",
                "type": "file",
                "extensions": [ext],
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
                "checks": [check_entry],
            },
        ],
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"), reason="POSIX FIFO/SIGALRM only")
@pytest.mark.parametrize(("check_id", "ext", "_good", "_bad", "extra_cfg"), _ALL_SLOT_CHECKS, ids=lambda x: str(x))
def test_content_check_refuses_fifo_without_blocking(
    tmp_path: Path, check_id: str, ext: str, _good: str, _bad: str, extra_cfg: dict[str, Any],
) -> None:
    """Every content check fails closed on a FIFO without blocking, with or without workspace_root."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fifo = ws / f"pipe{ext}"
    os.mkfifo(fifo)
    spec = _slot_check_spec(tmp_path, check_id, ext, extra_cfg)
    tool_id = _tool_id(check_id)

    for params in ({"_workspace_root": str(ws)}, {}):
        with _alarm_guard(2), pytest.raises(InputError) as exc_info:
            checks.validate_inputs(spec, (fifo,), params)
        body = unwrap_body(str(exc_info.value), tool_id)
        assert "not a regular file" in body
        assert fifo.name in body


@pytest.mark.parametrize(("check_id", "ext", "good", "_bad", "extra_cfg"), _ALL_SLOT_CHECKS, ids=lambda x: str(x))
def test_content_check_refuses_leaf_parent_symlink_outside_and_dotdot(
    tmp_path: Path, check_id: str, ext: str, good: str, _bad: str, extra_cfg: dict[str, Any],
) -> None:
    """Leaf symlinks, parent-dir symlinks, outside paths, and '..' segments fail closed (no oracle)."""
    ws = tmp_path / "ws"
    sub = ws / "sub"
    sub.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / f"secret{ext}"
    secret.write_text(good, encoding="utf-8")
    local_good = ws / f"local{ext}"
    local_good.write_text(good, encoding="utf-8")

    leaf_link = ws / f"leaf{ext}"
    leaf_link.symlink_to(secret)
    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)
    dotdot = sub / ".." / f"local{ext}"

    spec = _slot_check_spec(tmp_path, check_id, ext, extra_cfg)
    tool_id = _tool_id(check_id)

    for bad_path, params, needle in (
        (leaf_link, {"_workspace_root": str(ws)}, "outside workspace"),
        (dir_link / secret.name, {"_workspace_root": str(ws)}, "outside workspace"),
        (secret, {"_workspace_root": str(ws)}, "outside workspace"),
        (dotdot, {"_workspace_root": str(ws)}, ".."),
        (leaf_link, {}, "symlink"),
        (dir_link / secret.name, {}, "symlink"),
        (dotdot, {}, ".."),
    ):
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(spec, (bad_path,), params)
        body = unwrap_body(str(exc_info.value), tool_id)
        assert needle in body


@pytest.mark.parametrize(("check_id", "ext", "good", "bad", "extra_cfg"), _ALL_SLOT_CHECKS, ids=lambda x: str(x))
def test_content_check_accepts_regular_file_in_symlinked_workspace_and_rejects_bad_content(
    tmp_path: Path, check_id: str, ext: str, good: str, bad: str, extra_cfg: dict[str, Any],
) -> None:
    """Regular files inside a symlinked workspace pass; invalid content fails with the original message."""
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    alias_ws = tmp_path / "alias_ws"
    alias_ws.symlink_to(real_ws)

    good_file = real_ws / f"good{ext}"
    good_file.write_text(good, encoding="utf-8")
    bad_file = real_ws / f"bad{ext}"
    bad_file.write_text(bad, encoding="utf-8")

    spec = _slot_check_spec(tmp_path, check_id, ext, extra_cfg)
    checks.validate_inputs(spec, (alias_ws / good_file.name,), {"_workspace_root": str(alias_ws)})

    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (alias_ws / bad_file.name,), {"_workspace_root": str(alias_ws)})
    assert "cannot inspect" not in str(exc_info.value)


def test_sibling_unless_head_contains_refuses_fifo_and_symlinks(tmp_path: Path) -> None:
    """sibling_files.unless_head_contains fails closed on FIFO, leaf symlink, and parent symlink."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "marked.msalign"
    secret.write_text("#waiver-marker\nBEGIN IONS\nEND IONS\n", encoding="utf-8")

    leaf_link = ws / "leaf.msalign"
    leaf_link.symlink_to(secret)
    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)

    spec = load_synth(
        tmp_path / "pack-sib",
        tool_id="sec-sib",
        inputs=[{"role": "spectra", "type": "msalign", "extensions": [".msalign"], "exists": "path"}],
        extra={
            "input_rules": {
                "sibling_files": [
                    {
                        "from_role": "spectra",
                        "suffix": ".feature",
                        "unless_head_contains": "#waiver-marker",
                        "message": "missing sibling {name}",
                    },
                ],
            },
        },
    )

    for bad_path in (leaf_link, dir_link / "marked.msalign"):
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(spec, (bad_path,), {"_workspace_root": str(ws)})
        assert "outside workspace" in unwrap_body(str(exc_info.value), "sec-sib")

    if hasattr(os, "mkfifo") and hasattr(signal, "SIGALRM"):
        fifo = ws / "pipe.msalign"
        os.mkfifo(fifo)
        with _alarm_guard(2), pytest.raises(InputError) as exc_fifo:
            checks.validate_inputs(spec, (fifo,), {"_workspace_root": str(ws)})
        assert "not a regular file" in unwrap_body(str(exc_fifo.value), "sec-sib")


def test_ptm_params_refuses_fifo_and_symlinks(tmp_path: Path) -> None:
    """ptm_params fails closed with ParamError on FIFO, leaf symlink, and parent-dir symlink."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "valid.ptm"
    secret.write_text("Phospho,79.966331,STY,any,21\n", encoding="utf-8")
    leaf_link = ws / "leaf.ptm"
    leaf_link.symlink_to(secret)
    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)

    spec = load_synth(
        tmp_path / "pack-ptm-params",
        tool_id="sec-ptm-params",
        inputs=[{"role": "spectra", "type": "msalign", "extensions": [".msalign"], "exists": "none"}],
        params=[{"name": "var_mod", "type": "str", "default": "", "core": True}],
        extra={"input_rules": {"ptm_params": {"params": ["var_mod"]}}},
    )
    spectra = (ws / "a.msalign",)

    for bad_path in (leaf_link, dir_link / "valid.ptm"):
        with pytest.raises(ParamError) as exc_info:
            checks.validate_inputs(spec, spectra, {"var_mod": str(bad_path), "_workspace_root": str(ws)})
        assert "outside workspace" in unwrap_body(str(exc_info.value), "sec-ptm-params")

    if hasattr(os, "mkfifo") and hasattr(signal, "SIGALRM"):
        fifo = ws / "pipe.ptm"
        os.mkfifo(fifo)
        with _alarm_guard(2), pytest.raises(ParamError) as exc_fifo:
            checks.validate_inputs(spec, spectra, {"var_mod": str(fifo), "_workspace_root": str(ws)})
        assert "not a regular file" in unwrap_body(str(exc_fifo.value), "sec-ptm-params")


def test_resource_check_functions_refuse_symlinks(tmp_path: Path) -> None:
    """resource_check validators fail closed on leaf and parent-dir symlinks."""
    ws, outside, dir_link = _ws_and_outside(tmp_path)
    cases = [
        ("ptm", "ok.txt", "Phospho,79.966331,STY,any,21\n", resource_check.check_ptm_file),
        ("fasta", "ok.fasta", ">sp|P1\nACDE\n", resource_check.check_fasta),
        ("mzml", "ok.mzML", "<mzML/>", resource_check.check_mzml_not_merged),
        ("ann", "ok.tsv", "126 pool\n", resource_check.check_annotation),
    ]
    with hookkit.workspace_scope(ws):
        for label, name, content, fn in cases:
            secret = outside / name
            secret.write_text(content, encoding="utf-8")
            leaf = ws / f"leaf_{name}"
            leaf.symlink_to(secret)
            assert any(f.blocking for f in fn(leaf)), (label, leaf)
            assert any(f.blocking for f in fn(dir_link / name)), (label, dir_link / name)


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"), reason="POSIX FIFO/SIGALRM only")
def test_resource_check_functions_refuse_fifo_without_blocking(tmp_path: Path) -> None:
    """resource_check validators fail closed on a FIFO without blocking."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cases = [
        ("ptm", "pipe.txt", resource_check.check_ptm_file),
        ("fasta", "pipe.fasta", resource_check.check_fasta),
        ("mzml", "pipe.mzML", resource_check.check_mzml_not_merged),
        ("ann", "pipe.tsv", resource_check.check_annotation),
    ]
    with hookkit.workspace_scope(ws):
        for label, name, fn in cases:
            fifo = ws / name
            os.mkfifo(fifo)
            with _alarm_guard(2):
                findings = fn(fifo)
            assert any(f.blocking for f in findings), (label, fifo, findings)


def _ws_and_outside(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)
    return ws, outside, dir_link


def test_diann_library_format_refuses_fifo_and_symlinks(tmp_path: Path) -> None:
    """validate_diann_library_format never blocks on FIFO and never reads through symlinks."""
    ws, outside, dir_link = _ws_and_outside(tmp_path)
    secret = outside / "library.tsv"
    secret.write_text("ModifiedPeptide\tProductMz\nPEPTIDE\t500.2\n", encoding="utf-8")
    leaf = ws / "leaf.tsv"
    leaf.symlink_to(secret)

    for bad in (leaf, dir_link / "library.tsv"):
        note = input_formats.validate_diann_library_format(bad, workspace_root=ws)
        assert note is not None and "outside workspace" in note

    if hasattr(os, "mkfifo") and hasattr(signal, "SIGALRM"):
        fifo = ws / "pipe.tsv"
        os.mkfifo(fifo)
        with _alarm_guard(2):
            note = input_formats.validate_diann_library_format(fifo, workspace_root=ws)
        assert note is not None and "not a regular file" in note


def test_steps_input_head_preview_refuses_fifo_and_symlinks(tmp_path: Path) -> None:
    """Under hookkit.preview(), steps input_head refuses FIFO, leaf symlink, and parent symlink."""
    ws, outside, dir_link = _ws_and_outside(tmp_path)
    secret = outside / "secret.dat"
    secret.write_text("FORBIDDEN\n", encoding="utf-8")
    leaf = ws / "leaf.dat"
    leaf.symlink_to(secret)

    spec = load_synth(
        tmp_path / "pack-steps-head",
        tool_id="sec-steps-head",
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        params=[],
        extra={
            "run": {
                "form": "steps",
                "kind": "steps",
                "steps": {
                    "inputs": {"spectra": {"suffixes": [".dat"]}},
                    "build_guards": [
                        {
                            "code": "NO_MARKER",
                            "when": {"input_head": {"group": "spectra", "contains": "FORBIDDEN", "max_bytes": 64}},
                            "error": "input",
                            "message": "forbidden",
                        },
                    ],
                    "steps": [{"args": ["binary", "opt:--threads=int:threads", "input:spectra"]}],
                    "chain": "none",
                },
            },
        },
    )
    out = tmp_path / "out"
    params = {"binary_path": "bin", "_workspace_root": str(ws)}
    with hookkit.preview():
        for bad in (leaf, dir_link / "secret.dat"):
            with pytest.raises(InputError, match="outside workspace"):
                spec.build_command(params, (bad,), out)
    if hasattr(os, "mkfifo") and hasattr(signal, "SIGALRM"):
        fifo = ws / "pipe.dat"
        os.mkfifo(fifo)
        with hookkit.preview(), _alarm_guard(2), pytest.raises(InputError, match="not a regular file"):
            spec.build_command(params, (fifo,), out)


def test_direct_content_helpers_refuse_symlinks(tmp_path: Path) -> None:
    """Low-level helpers (hookkit, specs._pepxml_closed, msalign_has_ion_blocks, head_has_marker) refuse symlinks."""
    ws, outside, dir_link = _ws_and_outside(tmp_path)

    pep_secret = outside / "ok.pep.xml"
    pep_secret.write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n", encoding="utf-8")
    pep_leaf = ws / "leaf.pep.xml"
    pep_leaf.symlink_to(pep_secret)

    ms_secret = outside / "ok.msalign"
    ms_secret.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    ms_leaf = ws / "leaf.msalign"
    ms_leaf.symlink_to(ms_secret)

    fa_secret = outside / "ok.fasta"
    fa_secret.write_text(">P1\nACDE\n>rev_P1\nEDCA\n", encoding="utf-8")
    fa_leaf = ws / "leaf.fasta"
    fa_leaf.symlink_to(fa_secret)

    mz_secret = outside / "ok.mzML"
    mz_secret.write_text('<mzML><spectrum index="0"><cvParam name="ion mobility"/></spectrum></mzML>', encoding="utf-8")
    mz_leaf = ws / "leaf.mzML"
    mz_leaf.symlink_to(mz_secret)

    with hookkit.workspace_scope(ws):
        assert specs._pepxml_closed(pep_leaf) is False
        assert specs._pepxml_closed(dir_link / "ok.pep.xml") is False
        assert input_rules_checks.msalign_has_ion_blocks(ms_leaf) is False
        assert input_rules_checks.msalign_has_ion_blocks(dir_link / "ok.msalign") is False
        assert input_rules_checks.head_has_marker(fa_leaf, ">") is False
        assert input_rules_checks.head_has_marker(dir_link / "ok.fasta", ">") is False
        for fn, bad in (
            (hookkit.read_head, fa_leaf),
            (hookkit.read_head, dir_link / "ok.fasta"),
            (hookkit.fasta_has_decoys, fa_leaf),
            (hookkit.fasta_has_decoys, dir_link / "ok.fasta"),
            (hookkit.inspect_fasta_decoys, fa_leaf),
            (hookkit.inspect_fasta_decoys, dir_link / "ok.fasta"),
            (hookkit.mzml_ion_mobility, mz_leaf),
            (hookkit.mzml_ion_mobility, dir_link / "ok.mzML"),
            (hookkit.validate_fasta, fa_leaf),
            (hookkit.validate_fasta, dir_link / "ok.fasta"),
        ):
            with pytest.raises((InputError, RuntimeError)):
                fn(bad)


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"), reason="POSIX FIFO/SIGALRM only")
def test_direct_content_helpers_refuse_fifo_without_blocking(tmp_path: Path) -> None:
    """Low-level helpers refuse a FIFO without blocking."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fifo = ws / "pipe.dat"
    os.mkfifo(fifo)

    with hookkit.workspace_scope(ws), _alarm_guard(2):
        assert specs._pepxml_closed(fifo) is False
        assert input_rules_checks.msalign_has_ion_blocks(fifo) is False
        assert input_rules_checks.head_has_marker(fifo, ">") is False
        for fn in (
            hookkit.read_head,
            hookkit.fasta_has_decoys,
            hookkit.inspect_fasta_decoys,
            hookkit.mzml_ion_mobility,
        ):
            with pytest.raises((InputError, RuntimeError)):
                fn(fifo)


def test_r1_check_fasta_single_open_prevents_toctou_and_blocks_unsafe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check_fasta opens the file once so a post-open symlink swap cannot escape as an unhandled error."""
    ws, outside, _ = _ws_and_outside(tmp_path)
    fa = ws / "db.fasta"
    fa.write_text(">sp|P1\nACDE\n>rev_P1\nEDCA\n", encoding="utf-8")
    secret = outside / "secret.fasta"
    secret.write_text(">sp|P2\nAAAA\n", encoding="utf-8")

    real_open = beneath_read.open_regular_stream
    opens = 0

    @contextlib.contextmanager
    def swap_after_first_open(path: Path, *, workspace_root: Any = None) -> Iterator[Any]:
        nonlocal opens
        opens += 1
        with real_open(path, workspace_root=workspace_root) as fh:
            if opens == 1 and path == fa:
                fa.unlink()
                fa.symlink_to(secret)
            yield fh

    monkeypatch.setattr(beneath_read, "open_regular_stream", swap_after_first_open)
    with hookkit.workspace_scope(ws):
        findings = resource_check.check_fasta(fa, None, ["db"])
    assert opens == 1
    assert any(f.code == "FASTA_HAS_DECOY" and f.blocking for f in findings), findings


def test_r1_semantic_preflight_passes_workspace_root_to_diann_library_check(tmp_path: Path) -> None:
    """semantic_preflight passes workspace_root so symlinked workspaces pass and outside paths fail closed."""
    from topdown_agent.templates.loader import validate as validate_template
    from topdown_agent.templates.semantic_preflight import preflight_template

    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    alias_ws = tmp_path / "alias_ws"
    alias_ws.symlink_to(real_ws)
    outside = tmp_path / "outside"
    outside.mkdir()

    lib_text = "ModifiedPeptide\tProductMz\nPEPTIDEK\t500.2\n"
    (real_ws / "lib.tsv").write_text(lib_text, encoding="utf-8")
    outside_lib = outside / "secret.tsv"
    outside_lib.write_text(lib_text, encoding="utf-8")

    tpl_ws = validate_template(
        {
            "id": "r1-diann-ws",
            "label": "r1-diann-ws",
            "description": "diann library in symlinked workspace",
            "steps": [{"step_id": "s1", "tool": "diann", "params": {"library_path": "lib.tsv"}}],
            "edges": [],
        },
        origin="user",
    )
    rep_ws = preflight_template(tpl_ws, workspace=alias_ws)
    assert not [w for w in rep_ws.warnings if w.code == "INPUT_FORMAT_HINT"], rep_ws.warnings

    tpl_out = validate_template(
        {
            "id": "r1-diann-out",
            "label": "r1-diann-out",
            "description": "diann library outside workspace",
            "steps": [{"step_id": "s1", "tool": "diann", "params": {"library_path": str(outside_lib)}}],
            "edges": [],
        },
        origin="user",
    )
    rep_out = preflight_template(tpl_out, workspace=real_ws)
    hints = [w for w in rep_out.warnings if w.code == "INPUT_FORMAT_HINT"]
    assert len(hints) == 1 and "outside workspace" in hints[0].message, rep_out.warnings


@pytest.mark.asyncio
async def test_r1_beneath_read_allows_registered_external_data_root_and_refuses_unregistered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """beneath_read allows registered external data roots via host read policy and refuses unregistered paths."""
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    reg_dir = tmp_path / "reg_data"
    reg_dir.mkdir()
    reg_fa = reg_dir / "ext.fasta"
    reg_fa.write_text(">sp|P1\nACDE\n", encoding="utf-8")

    unreg_dir = tmp_path / "unreg_data"
    unreg_dir.mkdir()
    unreg_fa = unreg_dir / "secret.fasta"
    unreg_fa.write_text(">sp|P2\nACDE\n", encoding="utf-8")

    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-r1-ext-root", ws)
        await store.add_data_roots("t-r1-ext-root", [str(reg_dir.resolve())])
    finally:
        await store.close()

    spec = _slot_check_spec(tmp_path, "fasta.header", ".fasta", {})
    checks.validate_inputs(spec, (reg_fa,), {"_workspace_root": str(ws)})
    head, err = beneath_read.read_regular_head_bytes(reg_fa, 64, workspace_root=ws)
    assert err is None and head is not None and b">sp|P1" in head

    with pytest.raises(InputError) as exc_unreg:
        checks.validate_inputs(spec, (unreg_fa,), {"_workspace_root": str(ws)})
    assert "outside workspace" in unwrap_body(str(exc_unreg.value), _tool_id("fasta.header"))

    sym_ws = ws / "sym_to_reg.fasta"
    sym_ws.symlink_to(reg_fa)
    sym_reg = reg_dir / "sym_in_reg.fasta"
    sym_reg.symlink_to(reg_fa)
    for bad in (sym_ws, sym_reg):
        with pytest.raises(InputError):
            checks.validate_inputs(spec, (bad,), {"_workspace_root": str(ws)})


def test_r1_unified_reader_drops_duplicate_wrappers() -> None:
    """Only beneath_read implements regular-file opening; param_rules delegates and dead wrappers are gone."""
    assert not hasattr(input_rules_checks, "_open_regular_head_fd")
    assert not hasattr(input_rules_checks, "read_regular_head_bytes")
    assert not hasattr(param_rules, "_open_regular_head_fd")


def test_r1_windows_eacces_on_directory_classified_as_non_regular(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When os.open raises EACCES on a directory (Windows behavior), beneath_read classifies it as non_regular."""
    ws = tmp_path / "ws"
    ws.mkdir()
    dir_as_fasta = ws / "dir.fasta"
    dir_as_fasta.mkdir()
    reg_fasta = ws / "perm.fasta"
    reg_fasta.write_text(">P1\nACDE\n", encoding="utf-8")

    real_open = beneath_io.open_file

    def fake_win_open(root: Any, rel: Any, *args: Any, **kwargs: Any) -> int:
        if Path(rel).name in (dir_as_fasta.name, reg_fasta.name):
            raise PermissionError(errno.EACCES, "Access is denied")
        return real_open(root, rel, *args, **kwargs)

    monkeypatch.setattr(beneath_io, "open_file", fake_win_open)

    fd, err, kind, _eno = beneath_read.open_regular_fd_ex(dir_as_fasta, workspace_root=ws)
    assert fd is None and kind == "non_regular" and err and "not a regular file" in err

    spec = _slot_check_spec(tmp_path, "fasta.no_decoys", ".fasta", {})
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (dir_as_fasta,), {"_workspace_root": str(ws)})
    assert "not a regular file" in unwrap_body(str(exc_info.value), _tool_id("fasta.no_decoys"))

    with hookkit.workspace_scope(ws):
        findings = resource_check.check_fasta(dir_as_fasta, None, ["db"])
    assert any(f.code == "FASTA_INVALID" and f.blocking for f in findings), findings

    fd_reg, _err_reg, kind_reg, _eno_reg = beneath_read.open_regular_fd_ex(reg_fasta, workspace_root=ws)
    assert fd_reg is None and kind_reg == "io_error"


def test_r1_path_params_and_sibling_target_refuse_leaf_symlinks(tmp_path: Path) -> None:
    """path_params _type_detail and sibling_files target check use non-following lstat."""
    ws, outside, _ = _ws_and_outside(tmp_path)
    secret = outside / "secret.txt"
    secret.write_text("secret\n", encoding="utf-8")
    leaf = ws / "leaf.txt"
    leaf.symlink_to(secret)

    pp_spec = load_synth(
        tmp_path / "pack-r1-pp",
        tool_id="sec-r1-pp",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "annot", "type": "str", "default": "", "core": True}],
        extra={"input_rules": {"path_params": [{"param": "annot", "mode": "file", "base": "absolute"}]}},
    )
    with pytest.raises(ParamError) as exc_pp:
        checks.validate_inputs(pp_spec, (ws / "a.mzML",), {"annot": str(leaf)})
    assert "symlink" in unwrap_body(str(exc_pp.value), "sec-r1-pp")

    ms = ws / "run.msalign"
    ms.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    sib_link = ws / "run.feature"
    sib_link.symlink_to(secret)
    sib_spec = load_synth(
        tmp_path / "pack-r1-sib",
        tool_id="sec-r1-sib",
        inputs=[{"role": "spectra", "type": "msalign", "extensions": [".msalign"]}],
        extra={
            "input_rules": {
                "sibling_files": [
                    {"from_role": "spectra", "suffix": ".feature", "message": "missing sibling {name}"},
                ],
            },
        },
    )
    with pytest.raises(InputError) as exc_sib:
        checks.validate_inputs(sib_spec, (ms,), {"_workspace_root": str(ws)})
    assert unwrap_body(str(exc_sib.value), "sec-r1-sib") == "missing sibling run.feature"
