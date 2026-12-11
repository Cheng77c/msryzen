"""Shared helpers, synthetic executors, and real micro-TD fixtures for Search Harness E2E tests."""
from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from topdown_agent.api import deps as _deps
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.search_harness import (
    HarnessReport,
    ToolServiceStepExecutor,
)
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import run_harness_cli
from topdown_agent.service import toolsandbox_host
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService

REPO_ROOT = Path(__file__).resolve().parents[2]
MICRO_TD_DIR = REPO_ROOT / "tests" / "data" / "micro" / "td"
REAL_TOPPIC_BIN = Path("/opt/toppic-suite/bin/toppic")
REAL_TOPPIC_LIB = Path("/opt/toppic-suite/lib/toppic")

TOPPIC_PROTEOFORM_HEADER = "\t".join(
    [
        "Data file name",
        "Prsm ID",
        "Spectrum ID",
        "Scan(s)",
        "Protein accession",
        "First residue",
        "Last residue",
        "Previous amino acid",
        "Next amino acid",
        "Proteoform",
        "Protein N-terminal form",
        "# Variable PTMs",
        "# Unexpected modifications",
        "MIScore",
        "# Matched fragments",
        "E-value",
        "Proteoform-level Q-value",
    ]
)


def render_toppic_proteoform_tsv(rows: Sequence[Sequence[str]], *, miscore_enabled: bool = True) -> str:
    """Render a realistic TopPIC 1.8.1 proteoform TSV with preamble and '# Matched fragments'."""
    preamble = [
        "********************** Parameters **********************",
        "Search type:\tTARGET+DECOY",
        "Spectrum-level cutoff type:\tFDR",
        "Spectrum-level cutoff value:\t0.01",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        f"Localization with MIScore:\t{'True' if miscore_enabled else 'False'}",
        "MIScore threshold:\t0.15",
        "********************** Results **********************",
        TOPPIC_PROTEOFORM_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(row) for row in rows)]) + "\n"


def write_synthetic_msalign(path: Path, n_spectra: int = 12) -> Path:
    """Write minimal valid msalign blocks splittable by SpectrumSplitProvider."""
    blocks = [
        (
            f"BEGIN IONS\nID={idx}\nSPECTRUM_ID={idx}\nSCANS={idx}\n"
            f"PRECURSOR_MASS={9500.0 + idx * 10.0:.2f}\nPRECURSOR_CHARGE=10\n"
            f"100.0\t10.0\t1\nEND IONS\n"
        )
        for idx in range(1, n_spectra + 1)
    ]
    path.write_text("".join(blocks), encoding="utf-8")
    return path


def write_synthetic_fasta(path: Path, *, n_bg: int = 8) -> Path:
    """Write a deterministic 10-protein FASTA (TP53, HBA, plus background proteins)."""
    records = [
        ">sp|P04637|TP53_HUMAN Cellular tumor antigen p53",
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
        ">sp|P69905|HBA_HUMAN Hemoglobin subunit alpha",
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG",
    ]
    for idx in range(n_bg):
        records.append(f">sp|P9000{idx}|BG{idx}_HUMAN Background protein {idx}")
        records.append("MKKLLVVGGCCPPWWQQRRHHNNKKLLVVGGCCPPWWQQRRHHNN")
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    return path


def write_synthetic_vcf(path: Path, *, extra_variants: Sequence[str] = ()) -> Path:
    """Write a local VCFv4.2 file with a valid missense substitution on HBA (A6S)."""
    lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
        "chr16\t176680\t.\tG\tT\t.\tPASS\tANN=T|missense_variant|MODERATE|HBA1|P69905|tx|1|c.16G>T|p.Ala6Ser",
        *extra_variants,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _row(
    prsm_id: int,
    scan: int,
    acc: str,
    bounds: tuple[int, int, str, str],
    proteoform: str,
    *,
    nterm: str = "NONE",
    n_var: int = 0,
    n_unexp: int = 0,
    miscore: str = "-",
    frags: int = 12,
    evalue: str = "1e-10",
    qvalue: str = "0.001",
) -> list[str]:
    first, last, prev_aa, next_aa = bounds
    return [
        "sample_ms2.msalign",
        str(prsm_id),
        str(scan),
        str(scan),
        acc,
        str(first),
        str(last),
        prev_aa,
        next_aa,
        proteoform,
        nterm,
        str(n_var),
        str(n_unexp),
        miscore,
        str(frags),
        evalue,
        qvalue,
    ]


def _truncation_baseline_rows() -> list[list[str]]:
    return [
        _row(1, 101, "sp|P04637|TP53_HUMAN", (1, 60, "-", "-"), "-.MEEPQSDPSVEPPL.-", nterm="NONE"),
        _row(2, 102, "sp|P04637|TP53_HUMAN", (2, 60, "M", "-"), "M.EEPQSDPSVEPPL.-", nterm="NME"),
        _row(3, 103, "sp|P69905|HBA_HUMAN", (21, 60, "A", "-"), "A.SGLVFGAAK.-", nterm="NONE"),
        _row(4, 104, "sp|P69905|HBA_HUMAN", (1, 45, "-", "R"), "-.MVLSPADKTNVK.R", nterm="M_ACETYLATION"),
        _row(5, 105, "sp|P69905|HBA_HUMAN", (24, 45, "A", "R"), "A.SLVFGAAK.R", nterm="NONE"),
        _row(6, 106, "sp|P90000|BG0_HUMAN", (21, 45, "A", "-"), "A.SGLVFGAAK.-", nterm="NME_ACETYLATION"),
        _row(7, 107, "DECOY_sp|P04637|TP53_HUMAN", (15, 50, "A", "R"), "A.SLVFGAAK.R", qvalue="0.0"),
        _row(8, 108, "sp|P90007|BG7_HUMAN", (20, 45, "A", "R"), "A.SLVFGAAK.R", evalue="1.0", qvalue="0.50"),
    ]


def _truncation_expanded_rows() -> list[list[str]]:
    rows = _truncation_baseline_rows()
    for idx in range(10):
        rows.append(
            _row(
                20 + idx,
                200 + idx,
                f"sp|P9000{idx % 8}|BG{idx % 8}_HUMAN",
                (21 + (idx % 4), 45, "A", "-"),
                "A.SGLVFGAAK.-",
                nterm="NONE",
                evalue="1e-9",
            )
        )
    return rows


def _sav_rows(*, is_variant_fasta: bool) -> list[list[str]]:
    if not is_variant_fasta:
        return [
            _row(
                1, 201, "sp|P04637|TP53_HUMAN", (1, 60, "-", "-"),
                "-.MEEPQS(D)[+14.0157]PSVEPPL.-", n_unexp=1, frags=7, evalue="1e-6", qvalue="0.002",
            ),
            _row(
                2, 202, "sp|P04637|TP53_HUMAN", (1, 60, "-", "-"),
                "-.MEEPQS(D)[+14.0156]PSVEPPL.-", n_unexp=1, frags=7, evalue="1e-6", qvalue="0.002",
            ),
            _row(
                3, 203, "sp|P69905|HBA_HUMAN", (1, 60, "-", "-"),
                "-.MVLSP(A)[+15.9949]DKTNVK.-", n_unexp=1, frags=6, evalue="1e-6", qvalue="0.002",
            ),
        ]
    # Variant hits replace WT on scans 201 and 203 so SavDisambiguationParser uses baseline_tsv_same_scan.
    return [
        _row(
            11, 201, "sp|P04637|TP53_HUMAN|VAR_D7E", (1, 60, "-", "-"),
            "-.MEEPQSEPSVEPPL.-", frags=18, evalue="1e-12", qvalue="0.0002",
        ),
        _row(
            12, 203, "sp|P69905|HBA_HUMAN|VAR_A6S", (1, 60, "-", "-"),
            "-.MVLSPSDKTNVK.-", frags=16, evalue="1e-11", qvalue="0.0003",
        ),
    ]


def _deep_rows(*, tuned: bool, has_mod_table: bool, is_variant_fasta: bool) -> list[list[str]]:
    rows: list[list[str]] = [
        _row(
            1, 101, "sp|P04637|TP53_HUMAN", (1, 60, "-", "-"),
            "-.MEEPQS(D)[+14.0157]PSVEPPL.-", n_unexp=1, frags=7, evalue="1e-6", qvalue="0.002",
        ),
        _row(
            2, 102, "sp|P04637|TP53_HUMAN", (1, 60, "-", "-"),
            "-.MEEPQS(D)[+14.0156]PSVEPPL.-", n_unexp=1, frags=7, evalue="1e-6", qvalue="0.002",
        ),
        _row(3, 103, "sp|P69905|HBA_HUMAN", (2, 60, "M", "-"), "M.VLSPADKTNVK.-", nterm="NME", frags=14),
        _row(4, 104, "sp|P69905|HBA_HUMAN", (21, 60, "A", "-"), "A.SGLVFGAAK.-", nterm="NONE", frags=12),
        _row(5, 105, "sp|P69905|HBA_HUMAN", (1, 45, "-", "R"), "-.MVLSPADKTNVK.R", nterm="M_ACETYLATION", frags=11),
        _row(
            6, 106, "sp|P69905|HBA_HUMAN", (1, 60, "-", "-"),
            "-.MVLSP(A)[+15.9949]DKTNVK.-", n_unexp=1, frags=6, evalue="1e-6", qvalue="0.002",
        ),
    ]
    if tuned:
        for idx in range(10):
            rows.append(
                _row(
                    20 + idx, 110 + idx, f"sp|P9000{idx % 8}|BG{idx % 8}_HUMAN",
                    (1, 45, "-", "-"), "-.MKKLLVVGG.-", frags=13, evalue="1e-9",
                )
            )
    if has_mod_table:
        for idx in range(10):
            rows.append(
                _row(
                    40 + idx, 130 + idx, f"sp|P9000{idx % 8}|BG{idx % 8}_HUMAN",
                    (1, 45, "-", "-"), "-.MKK[Methyl]LLVVGG.-", n_var=1, miscore="[K3:0.92]",
                    frags=15, evalue="1e-11",
                )
            )
    if is_variant_fasta:
        # Remove scans 101 and 106 WT rows so SavDisambiguationParser matches baseline_tsv_same_scan.
        rows = [r for r in rows if r[3] not in ("101", "106")]
        rows.extend(
            [
                _row(
                    81, 101, "sp|P04637|TP53_HUMAN|VAR_D7E", (1, 60, "-", "-"),
                    "-.MEEPQSEPSVEPPL.-", frags=19, evalue="1e-13", qvalue="0.0001",
                ),
                _row(
                    82, 106, "sp|P69905|HBA_HUMAN|VAR_A6S", (1, 60, "-", "-"),
                    "-.MVLSPSDKTNVK.-", frags=17, evalue="1e-12", qvalue="0.0002",
                ),
            ]
        )
    return rows


class ScenarioDiskStepExecutor:
    """Disk-writing StepExecutor producing TopPIC proteoform TSVs without precomputed metrics."""

    def __init__(self, mode: str) -> None:
        self._mode = mode
        self.calls: list[dict[str, Any]] = []

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        fasta_path = next((p for p in request.inputs if p.lower().endswith((".fasta", ".fa"))), "")
        is_var_fasta = "sav_variants" in Path(fasta_path).name
        mod_file = str(request.params.get("variable_ptm_file_name") or request.params.get("mod_file_name") or "")
        has_mod_table = bool(mod_file)
        tuned = str(request.params.get("activation") or "FILE") != "FILE"
        trunc_tuned = bool(request.params.get("proteoform_type") or request.params.get("n_terminal_form"))

        self.calls.append(
            {
                "split": request.split,
                "fasta_name": Path(fasta_path).name if fasta_path else "",
                "is_var_fasta": is_var_fasta,
                "mod_file": mod_file,
                "params": dict(request.params),
            }
        )

        if self._mode == "truncation":
            rows = _truncation_expanded_rows() if trunc_tuned else _truncation_baseline_rows()
        elif self._mode == "sav":
            rows = _sav_rows(is_variant_fasta=is_var_fasta)
        elif self._mode == "deep":
            rows = _deep_rows(tuned=tuned, has_mod_table=has_mod_table, is_variant_fasta=is_var_fasta)
        else:
            raise ValueError(f"unknown executor mode: {self._mode!r}")

        out_name = f"sample_{request.split}_toppic_proteoform_single.tsv"

        def _write() -> None:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            (request.work_dir / out_name).write_text(render_toppic_proteoform_tsv(rows), encoding="utf-8")

        await asyncio.to_thread(_write)
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            elapsed_s=0.02,
        )


class PhasePauseStoreProxy:
    """Delegating store proxy that calls SweepManager.pause() right as *pause_after_phase* finishes."""

    def __init__(self, inner: ExperimentalistStore, sweep_manager: Any, *, pause_after_phase: str) -> None:
        self._inner = inner
        self._sm = sweep_manager
        self._target_phase = pause_after_phase
        self.paused_triggered = False

    async def finish_cycle(self, run_id: str, cycle_id: int, **kwargs: Any) -> Any:
        res = await self._inner.finish_cycle(run_id, cycle_id, **kwargs)
        stage_outputs = kwargs.get("stage_outputs") or {}
        if not self.paused_triggered and self._target_phase in stage_outputs:
            await self._sm.pause(run_id)
            self.paused_triggered = True
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@contextlib.contextmanager
def e2e_api_client(tmp_path: Path, monkeypatch: Any) -> Iterator[TestClient]:
    """Create an isolated FastAPI TestClient backed by real SQLite and clean teardown."""
    from tests.api.conftest import _close_stores, _FakeService
    from topdown_agent.api.app import app
    from topdown_agent.api.deps import (
        clear_job_manager,
        get_artifact_store,
        get_job_store,
        get_thread_store,
        get_user_ops_log,
        set_job_manager,
    )
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    _deps.clear_sweep_manager()
    for getter in (get_job_store, get_artifact_store, get_thread_store, get_user_ops_log):
        getter.cache_clear()

    jm = JobManager(
        service=_FakeService(),
        workspace_root=tmp_path,
        store=get_job_store(),
        lineage_store=LineageStore(),
    )
    set_job_manager(jm)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        _deps.clear_sweep_manager()
        clear_job_manager()
        get_user_ops_log.cache_clear()
        asyncio.run(_close_stores())


def seed_e2e_thread(client: TestClient, thread_id: str, ws: Path) -> None:
    """Seed a conversation thread bound to *ws* on the TestClient portal loop."""
    from tests.helpers.state import seed_thread
    from topdown_agent.api.deps import get_thread_store

    client.get("/autosearch")
    assert client.portal is not None
    client.portal.call(seed_thread, get_thread_store(), thread_id, ws)


def build_v2_run_config(ws: Path, payload: Mapping[str, Any]) -> RunConfig:
    """Parse a Search Harness v2 RunConfig strictly confined to *ws*."""
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        return RunConfig.from_dict(dict(payload))


def run_cli_via_portal(
    client: TestClient,
    cfg: RunConfig,
    out_dir: Path,
    ws: Path,
    *,
    max_cycles: int,
    step_executor: Any,
    pause_after_phase: str | None = None,
) -> HarnessReport:
    """Execute run_harness_cli on the TestClient's event loop against its real ExperimentalistStore."""

    async def _run() -> HarnessReport:
        sm = await _deps.get_sweep_manager()
        assert isinstance(sm._store, ExperimentalistStore)
        store: Any = (
            PhasePauseStoreProxy(sm._store, sm, pause_after_phase=pause_after_phase)
            if pause_after_phase is not None
            else sm._store
        )
        return await run_harness_cli(
            cfg, store, out_dir, anchor=ws, max_cycles=max_cycles, step_executor=step_executor,
        )

    assert client.portal is not None
    return client.portal.call(_run)


def resume_paused_run_in_store(client: TestClient, run_id: str) -> None:
    """Transition a PAUSED sweep run back to RUNNING in SQLite before cross-instance resume."""

    async def _resume_state() -> None:
        sm = await _deps.get_sweep_manager()
        await sm._store.update_run_state(run_id, "RUNNING", expected_state=("PAUSED",))

    assert client.portal is not None
    client.portal.call(_resume_state)


def _parse_fasta_records(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = raw.strip(), []
        elif raw.strip():
            chunks.append(raw.strip())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def _extract_msalign_blocks(path: Path, max_blocks: int) -> tuple[str, list[str]]:
    text = path.read_text(encoding="utf-8")
    first_idx = text.find("BEGIN IONS")
    if first_idx < 0:
        return text, []
    preamble = text[:first_idx]
    blocks: list[str] = []
    for chunk in text[first_idx:].split("BEGIN IONS")[1:]:
        end_idx = chunk.find("END IONS")
        if end_idx < 0:
            continue
        blocks.append("BEGIN IONS" + chunk[: end_idx + len("END IONS")] + "\n")
        if len(blocks) >= max_blocks:
            break
    return preamble, blocks


def build_real_micro_td_slice(ws: Path, *, micro_dir: Path = MICRO_TD_DIR) -> tuple[Path, Path, Path]:
    """Build deterministic real 20-protein + 60-spectrum slice from micro TD data plus local VCF."""
    all_recs = _parse_fasta_records(micro_dir / "uniprot-st-300.fasta")
    yohj = next(r for r in all_recs if "GN=yohJ" in r[0])
    ygdq = next(r for r in all_recs if "GN=ygdQ" in r[0])
    bg = sorted((r for r in all_recs if r not in (yohj, ygdq)), key=lambda item: (len(item[1]), item[0]))[:18]
    slice_recs = [yohj, ygdq, *bg]
    assert len(slice_recs) == 20

    fasta_path = ws / "micro_st_20.fasta"
    fasta_path.write_text("\n".join(f"{hdr}\n{seq}" for hdr, seq in slice_recs) + "\n", encoding="utf-8")

    preamble, blocks = _extract_msalign_blocks(micro_dir / "st_1_ms2.msalign", max_blocks=60)
    assert len(blocks) == 60
    assert any("\nSPECTRUM_ID=365\n" in blk for blk in blocks)
    assert any("\nSPECTRUM_ID=457\n" in blk for blk in blocks)
    msalign_path = ws / "micro_st_60_ms2.msalign"
    msalign_path.write_text(preamble + "\n".join(blocks), encoding="utf-8")

    # Verify exact 1-based reference residues on real yohJ (P60636) and ygdQ (Q7CPV6) sequences.
    assert yohj[1][86] == "D", f"expected D at yohJ pos 87, got {yohj[1][86]!r}"
    assert ygdq[1][88] == "D", f"expected D at ygdQ pos 89, got {ygdq[1][88]!r}"
    vcf_path = ws / "micro_st_variants.vcf"
    vcf_path.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
                "chr1\t1001\t.\tC\tG\t.\tPASS\tANN=G|missense_variant|MODERATE|yohJ|P60636|tx|1|c.261C>G|p.Asp87Glu",
                "chr1\t2002\t.\tC\tG\t.\tPASS\tANN=G|missense_variant|MODERATE|ygdQ|Q7CPV6|tx|1|c.267C>G|p.Asp89Glu",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return msalign_path, fasta_path, vcf_path


def _real_toppic_env(lib_dir: Path = REAL_TOPPIC_LIB) -> dict[str, str]:
    env: dict[str, str] = {}
    if lib_dir.is_dir():
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else str(lib_dir)
    return env


def real_toppic_unavailable_reason(
    binary: Path = REAL_TOPPIC_BIN,
    lib_dir: Path = REAL_TOPPIC_LIB,
) -> str | None:
    """Return a skip reason if the real TopPIC binary is absent or cannot execute."""
    if not binary.is_file():
        return f"real TopPIC 1.8.1 binary absent: {binary}"
    if not os.access(binary, os.X_OK):
        return f"real TopPIC 1.8.1 binary not executable: {binary}"
    probe_env = {**os.environ, **_real_toppic_env(lib_dir)}
    try:
        proc = subprocess.run(
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            env=probe_env,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"real TopPIC 1.8.1 binary probe failed ({binary}): {exc}"
    output = f"{proc.stdout}\n{proc.stderr}"
    if "Usage: toppic" in output and "Version:" in output:
        return None
    detail = next((ln.strip() for ln in output.splitlines() if ln.strip()), "no output")
    return f"real TopPIC 1.8.1 binary not runnable ({binary}, rc={proc.returncode}): {detail}"


def build_real_toppic_executor(ws: Path) -> ToolServiceStepExecutor:
    """Create a real ToolServiceStepExecutor wired to /opt/toppic-suite/bin/toppic (1.8.1)."""
    svc = ToolService(
        ToolServiceConfig(
            binaries={"toppic": ToolBinaryConfig(binary=str(REAL_TOPPIC_BIN))},
            env=_real_toppic_env(),
            default_threads=min(8, os.cpu_count() or 4),
        )
    )
    return ToolServiceStepExecutor(tool_service=svc, workspace=ws, anchor=ws)
