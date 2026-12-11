"""Red/regression tests for ionquant r1 dual-track review findings."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

from topdown_agent.service import checks, roots, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import layout

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

_PLAIN_MZML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">\n<mzML>\n'
    '<run id="r1"><spectrumList count="1">'
    '<spectrum index="0" id="controllerType=0 controllerNumber=1 scan=1" defaultArrayLength="0">'
    '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>'
    "</spectrum></spectrumList></run>\n</mzML>\n</indexedmzML>\n"
)


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ionquant"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed(root: Path, group: str = "rep", psm_text: str | None = None) -> tuple[Path, Path]:
    rep = root / group
    rep.mkdir(parents=True, exist_ok=True)
    psm = rep / "psm.tsv"
    psm.write_text(
        psm_text or "Spectrum\tPeptide\tAssigned Modifications\nr1.1.1.2\tPEPTIDEK\t5M(15.9949)\n",
        encoding="utf-8",
    )
    spec = root / "spec"
    spec.mkdir(parents=True, exist_ok=True)
    mz = spec / "a.mzML"
    if not mz.exists():
        mz.write_text(_PLAIN_MZML, encoding="utf-8")
    return psm, mz


def _init_registered_roots_db(state_dir: Path, ws: Path, ext_roots: list[Path]) -> None:
    from topdown_agent.db import bootstrap

    db_path = state_dir / f"db-v{bootstrap.SCHEMA_VERSION}" / "jobs.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sql = "INSERT INTO roots(root_id, kind, abs_path, workspace_id, origin, created_at) VALUES (?,?,?,?,?,'2026')"
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(bootstrap.SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute(sql, ("ws-1", "workspace", os.path.realpath(ws), None, None))
        for idx, ext in enumerate(ext_roots):
            conn.execute(sql, (f"ext-{idx}", "external", os.path.realpath(ext), "ws-1", "user"))


def test_bwrap_mounts_annotation_by_group_files_for_isoquant(tmp_path: Path) -> None:
    """Keyed path_params (annotation_by_group) must be mounted read-only inside bwrap."""
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"bwrap unavailable: {reason}")
    ws = tmp_path / "ws"
    ws.mkdir()
    psm1, mz = _seed(ws, "rep1")
    psm2, _ = _seed(ws, "rep2")
    ann_dir = ws / "ann"
    ann_dir.mkdir()
    a1 = ann_dir / "a1.txt"
    a2 = ann_dir / "a2.txt"
    a1.write_text("126 s1\n", encoding="utf-8")
    a2.write_text("126 s2\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("126 secret\n", encoding="utf-8")
    esc_link = ann_dir / "esc.txt"
    esc_link.symlink_to(outside)
    out = ws / "out"
    out.mkdir()

    params_on = _defaults({
        "perform_isoquant": True,
        "annotation_by_group": [f"rep1={a1}", "rep2=ann/a2.txt", f"bad={esc_link}"],
        "_workspace_root": str(ws),
    })
    sbx_on = wrapper_exec.wrapper_sandbox_inputs(TOOL_SPECS["ionquant"], (psm1, psm2, mz), params_on, out)
    resolved_on = {p.resolve() for p in sbx_on}
    assert a1.resolve() in resolved_on
    assert a2.resolve() in resolved_on
    assert outside.resolve() not in resolved_on

    # Inactive when perform_isoquant=False: annotation_by_group is not mounted.
    params_off = _defaults({
        "perform_isoquant": False,
        "annotation_by_group": [f"rep1={a1}"],
        "_workspace_root": str(ws),
    })
    sbx_off = wrapper_exec.wrapper_sandbox_inputs(TOOL_SPECS["ionquant"], (psm1, psm2, mz), params_off, out)
    assert a1.resolve() not in {p.resolve() for p in sbx_off}

    # Verify inside real bwrap that both annotation_by_group files exist and are readable.
    plan = toolsandbox.prepare_script_sandbox(
        toolsandbox.ScriptSandboxRequest(
            command=[
                "/bin/sh",
                "-c",
                f'test -f "{a1}" && test -f "{a2}" && test ! -e "{outside}"',
            ],
            origin="builtin",
            output_root=out,
            inputs=sbx_on,
            workspace_root=str(ws),
            binary="/bin/sh",
        ),
    )
    assert plan.sandboxed and plan.argv is not None
    proc = subprocess.run(plan.argv, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_jfreechart_glob_refuses_symlinks_and_parent_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """jfreechart discovery must not follow symlinks or climb above the mounted fragpipe root."""
    outside = tmp_path / "outside"
    (outside / "tools").mkdir(parents=True)
    ext_jar = outside / "tools" / "jfreechart-9.9.9.jar"
    ext_jar.write_text("", encoding="utf-8")

    # Case 1: symlinked fragpipe-99 sibling dir and symlinked jfreechart jar beside IonQuant.jar.
    tools1 = tmp_path / "tools1"
    (tools1 / "ionquant").mkdir(parents=True)
    jar1 = tools1 / "ionquant" / "IonQuant-1.11.20.jar"
    jar1.write_text("", encoding="utf-8")
    (tools1 / "ionquant" / "jfreechart-9.9.9.jar").symlink_to(ext_jar)
    (tools1 / "fragpipe-99").symlink_to(outside)
    (tools1 / "fragpipe-24.0").mkdir()
    (tools1 / "fragpipe-24.0" / "tools").symlink_to(outside / "tools")

    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tools1), str(tmp_path / "tools2")]))
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"fragpipe": str(tools1)})
    psm, mz = _seed(tmp_path / "ws1")
    out1 = tmp_path / "out1"
    out1.mkdir()
    argv1 = list(
        wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults({"binary_path": str(jar1)}), (psm, mz), out1).inner_argv,
    )
    assert argv1[2:4] == ["-jar", str(jar1)], argv1

    # Case 2: jar at fragpipe root top-level; sibling fragpipe-* in here.parent sits outside fragpipe root.
    parent = tmp_path / "tools2"
    fp_root = parent / "fp_root"
    fp_root.mkdir(parents=True)
    jar2 = fp_root / "IonQuant-1.11.20.jar"
    jar2.write_text("", encoding="utf-8")
    (parent / "fragpipe-24.0" / "tools").mkdir(parents=True)
    (parent / "fragpipe-24.0" / "tools" / "jfreechart-1.5.3.jar").write_text("", encoding="utf-8")
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"fragpipe": str(fp_root)})
    out2 = tmp_path / "out2"
    out2.mkdir()
    argv2 = list(
        wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults({"binary_path": str(jar2)}), (psm, mz), out2).inner_argv,
    )
    assert argv2[2:4] == ["-jar", str(jar2)], argv2


def test_non_bwrap_refuses_symlinked_glyco_masses_and_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In non-bwrap mode, symlinked glyco_masses_list.txt and ptmshepherd_source.txt must not be read."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_glyco = outside / "secret_glyco.txt"
    secret_glyco.write_text("999.9999\n", encoding="utf-8")

    rep_psm, mz = _seed(ws, "rep")
    ptm_psm, _ = _seed(ws, "ptm", "Spectrum\tPeptide\tAssigned Modifications\nr1.1.1.2\tPEPTIDEK\t\nr1.2.2.2\tANNK\t\n")
    ext_marker = outside / "marker.json"
    ext_marker.write_text(
        json.dumps({
            "rel": None,
            "abs": os.path.realpath(rep_psm),
            "sha256": hashlib.sha256(rep_psm.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )
    (ptm_psm.parent / "ptmshepherd_source.txt").symlink_to(ext_marker)

    glyco_leaf_link = ws / "rep" / "glyco_masses_list.txt"
    glyco_leaf_link.symlink_to(secret_glyco)
    escape_dir = ws / "escape_dir"
    escape_dir.symlink_to(outside)
    (outside / "glyco_masses_list.txt").write_text("888.8888\n", encoding="utf-8")
    glyco_dir_link = escape_dir / "glyco_masses_list.txt"

    out = ws / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(
        TOOL_SPECS["ionquant"],
        _defaults({"_workspace_root": str(ws)}),
        (rep_psm, ptm_psm, mz, glyco_leaf_link, glyco_dir_link),
        out,
    )
    modlist = (out / "modmasses_ionquant.txt").read_text(encoding="utf-8")
    assert "999.9999" not in modlist
    assert "888.8888" not in modlist
    # Symlinked marker must be ignored -> both PSMs remain.
    assert res.inner_argv.count("--psm") == 2


def test_external_data_root_annotation_allowed_while_unregistered_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registered external data roots must be accepted by base: workspace path_params and mounted in sandbox."""
    ws = tmp_path / "ws"
    ws.mkdir()
    ext_data = tmp_path / "ext_data"
    ext_data.mkdir()
    unreg = tmp_path / "unregistered"
    unreg.mkdir()
    state_dir = tmp_path / "state"
    _init_registered_roots_db(state_dir, ws, [ext_data])
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.delenv("STUDIO_DB_PATH", raising=False)
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)

    psm, mz = _seed(ws, "rep")
    ext_ann1 = ext_data / "ann1.txt"
    ext_ann2 = ext_data / "ann2.txt"
    ext_ann1.write_text("126 s1\n", encoding="utf-8")
    ext_ann2.write_text("126 s2\n", encoding="utf-8")
    unreg_ann = unreg / "unreg.txt"
    unreg_ann.write_text("126 s3\n", encoding="utf-8")
    ext_escape = ext_data / "escape.txt"
    ext_escape.symlink_to(unreg_ann)

    # Registered external root passes both annotation_file and annotation_by_group validation.
    ext_params = _defaults({
        "perform_isoquant": True,
        "annotation_file": str(ext_ann1),
        "annotation_by_group": [f"rep={ext_ann1}", f"rep2={ext_ann2}"],
        "_workspace_root": str(ws),
    })
    checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz), ext_params)
    out = ws / "out"
    out.mkdir()
    sbx_ext = {
        p.resolve()
        for p in wrapper_exec.wrapper_sandbox_inputs(TOOL_SPECS["ionquant"], (psm, mz), ext_params, out)
    }
    assert ext_ann1.resolve() in sbx_ext and ext_ann2.resolve() in sbx_ext

    # Unregistered outside absolute path and symlink escaping registered root remain refused.
    for bad in (unreg_ann, ext_escape):
        with pytest.raises(InputError, match="outside the workspace"):
            checks.validate_inputs(
                TOOL_SPECS["ionquant"],
                (psm, mz),
                _defaults({
                    "perform_isoquant": True,
                    "annotation_file": str(bad),
                    "_workspace_root": str(ws),
                }),
            )

    # Absolute missing path without _workspace_root reports missing (not "no workspace root").
    gone = tmp_path / "ann" / "gone.txt"
    with pytest.raises(InputError, match="ionquant annotation_file does not exist"):
        checks.validate_inputs(
            TOOL_SPECS["ionquant"],
            (psm, mz),
            _defaults({"perform_isoquant": True, "annotation_file": str(gone)}),
        )

    # Relative path without _workspace_root still fails closed with "no workspace root".
    with pytest.raises(InputError, match="no workspace root"):
        checks.validate_inputs(
            TOOL_SPECS["ionquant"],
            (psm, mz),
            _defaults({"perform_isoquant": True, "annotation_file": "ann/gone.txt"}),
        )


def test_assigned_modifications_non_float_tokens_do_not_crash(tmp_path: Path) -> None:
    """Non-numeric tokens like '(-)' inside Assigned Modifications must not raise ValueError."""
    psm_text = (
        "Spectrum\tPeptide\tAssigned Modifications\n"
        "r1.1.1.2\tPEPTIDEK\t3M(-), 5K(.), 1A(1.2.3), 2C(57.0215), N-term(-17.0265)\n"
    )
    psm, mz = _seed(tmp_path, "rep", psm_text)
    out = tmp_path / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults(), (psm, mz), out)
    assert res.kind == "list"
    assert (out / "modmasses_ionquant.txt").read_text(encoding="utf-8") == "-17.0265\n57.0215\n"


def test_supersede_marker_rejects_traversal_abs_rel_and_missing_sha256_json(tmp_path: Path) -> None:
    """Marker rel must reject '..'/absolute paths, and JSON markers without sha256 must not bypass verification."""
    ws = tmp_path / "ws"
    runs = ws / layout.PRODUCT_RUNS_DIR
    outside_rep = ws / "outside" / "psm.tsv"
    outside_rep.parent.mkdir(parents=True)
    outside_rep.write_text("Spectrum\tPeptide\nr1.1.1.2\tOUTSIDEK\n", encoding="utf-8")
    in_runs_rep, mz = _seed(runs / "t1", "rep")
    ptm1, _ = _seed(runs / "t1", "ptm1", "Spectrum\tPeptide\nr1.2.2.2\tANN1\n")
    ptm2, _ = _seed(runs / "t1", "ptm2", "Spectrum\tPeptide\nr1.3.3.2\tANN2\n")
    ptm3, _ = _seed(runs / "t1", "ptm3", "Spectrum\tPeptide\nr1.4.4.2\tANN3\n")

    # 1. rel traversal escaping .msryzen/runs to ws/outside/psm.tsv must be rejected.
    (ptm1.parent / "ptmshepherd_source.txt").write_text(
        json.dumps({
            "rel": "../../outside/psm.tsv",
            "abs": None,
            "sha256": hashlib.sha256(outside_rep.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )
    # 2. absolute rel must be rejected.
    (ptm2.parent / "ptmshepherd_source.txt").write_text(
        json.dumps({
            "rel": os.path.realpath(in_runs_rep),
            "abs": None,
            "sha256": hashlib.sha256(in_runs_rep.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )
    # 3. JSON marker with malformed or empty sha256 must not skip verification to drop in_runs_rep.
    (ptm3.parent / "ptmshepherd_source.txt").write_text(
        json.dumps({"rel": "t1/rep/psm.tsv", "abs": os.path.realpath(in_runs_rep), "sha256": ""}),
        encoding="utf-8",
    )

    out = runs / "t1" / "out"
    out.mkdir(parents=True)
    res = wrapper_exec.dry_run(
        TOOL_SPECS["ionquant"],
        _defaults({"_workspace_root": str(ws)}),
        (outside_rep, in_runs_rep, ptm1, ptm2, ptm3, mz),
        out,
    )
    # None of the 3 invalid markers may drop outside_rep or in_runs_rep -> all 5 PSMs kept.
    assert res.inner_argv.count("--psm") == 5


def test_meta_yml_psms_group_does_not_duplicate_names() -> None:
    """groups[psms] inherits psms slot binding, so duplicating names: [psm.tsv] is unnecessary."""
    pack = TOOL_SPECS["ionquant"].pack
    assert pack is not None
    groups = pack.meta["input_rules"]["groups"]
    psms_group = next(g for g in groups if g.get("group") == "psms")
    assert "names" not in psms_group
