#!/usr/bin/env python3
"""External-client acceptance for the domain MCP server (design §5.3).

Run it, do not import it — it is deliberately **not** a pytest module. The
criterion in §5.3 is "an external client can see the ten tools, get the right
numbers out of them, and be refused a path outside the workspace"; a pytest
run that builds the server object in its own process answers a different
question. This starts the real process and talks to it with the plain `mcp`
SDK, which is what `claude mcp add` would use.

    python tests/mcp/acceptance_client.py                 # stdio
    python tests/mcp/acceptance_client.py --transport streamable-http

Reference values come from calling pyOpenMS / matchms directly in this
process, never from constants pasted into the file.

Exit code 0 = every check passed. Each check prints PASS/FAIL with what it
compared, so a partial run is readable rather than a single verdict.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

EXPECTED_TOOLS = {
    "list_tools", "describe_tool", "list_artifact_types", "list_workflow_templates",
    "ms_theoretical_masses", "ms_isotope_pattern", "ms_peak_pick",
    "ms_cosine_similarity", "ms_modified_cosine", "ms_load_mgf",
}

SPEC_A = {"mz": [100.0, 150.0, 200.0], "intensities": [0.7, 0.2, 0.1], "precursor_mz": 300.0}
SPEC_B = {"mz": [100.0, 150.0, 210.0], "intensities": [0.6, 0.3, 0.1], "precursor_mz": 310.0}

MGF_TEXT = """\
BEGIN IONS
TITLE=acceptance
PEPMASS=300.5
CHARGE=2+
100.0 700.0
150.0 200.0
200.0 100.0
END IONS
"""


class Checks:
    def __init__(self) -> None:
        self.failures = 0

    def __call__(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}{('  — ' + detail) if detail else ''}")
        if not ok:
            self.failures += 1


def build_workspace() -> Path:
    """A workspace holding a profile-mode mzML, an MGF, and a file just outside it."""
    import pyopenms

    root = Path(tempfile.mkdtemp(prefix="mcp-acceptance-"))
    workspace = root / "workspace"
    workspace.mkdir()
    experiment = pyopenms.MSExperiment()
    for index in range(2):
        mzs, intensities = [], []
        for center, height in ((400.1, 1000.0), (500.2, 600.0)):
            for step in range(-6, 7):
                mz = center + index + step * 0.004
                mzs.append(mz)
                intensities.append(height * math.exp(
                    -((mz - center - index) ** 2) / (2 * 0.006 ** 2)))
        spectrum = pyopenms.MSSpectrum()
        spectrum.setMSLevel(index + 1)
        spectrum.set_peaks((mzs, intensities))
        experiment.addSpectrum(spectrum)
    pyopenms.MzMLFile().store(str(workspace / "run.mzML"), experiment)
    (workspace / "spectra.mgf").write_text(MGF_TEXT, encoding="utf-8")
    (root / "outside.mzML").write_text("not yours", encoding="utf-8")
    return workspace


def reference_values() -> dict[str, object]:
    """What the libraries say, called directly — §5.3's "逐位相等" side."""
    from topdown_mcp.ms import _pyopenms

    pyopenms = _pyopenms()
    sequence = pyopenms.AASequence.fromString("PEPS(Phospho)IDER")
    isotopes = pyopenms.CoarseIsotopePatternGenerator(4).run(
        pyopenms.EmpiricalFormula("C6H12O6"))
    values: dict[str, object] = {
        "mono": sequence.getMonoWeight(),
        "mz2": sequence.getMZ(2),
        "formula": sequence.getFormula().toString(),
        "isotope_mz": [peak.getMZ() for peak in isotopes.getContainer()],
        "isotope_intensity": [peak.getIntensity() for peak in isotopes.getContainer()],
    }
    try:
        import matchms
        import numpy
        from matchms.similarity import CosineGreedy
    except ImportError as exc:
        values["cosine"] = f"matchms unavailable: {exc}"
        return values
    spectra = [matchms.Spectrum(mz=numpy.array(spec["mz"]),
                                intensities=numpy.array(spec["intensities"]),
                                metadata={"precursor_mz": spec["precursor_mz"]},
                                metadata_harmonization=False)
               for spec in (SPEC_A, SPEC_B)]
    score = CosineGreedy(tolerance=0.1).pair(*spectra)
    values["cosine"] = (float(score["score"]), int(score["matches"]))
    return values


def payload(result) -> dict:
    return json.loads(result.content[0].text)


async def run_checks(session, check: Checks, reference: dict) -> None:
    listing = await session.list_tools()
    names = {tool.name for tool in listing.tools}
    check("list_tools sees exactly the ten read-only tools", names == EXPECTED_TOOLS,
          f"{len(names)} tools, difference {sorted(names ^ EXPECTED_TOOLS) or 'none'}")

    masses = payload(await session.call_tool(
        "ms_theoretical_masses", {"sequence": "PEPS(Phospho)IDER", "charges": [2]}))
    check("ms_theoretical_masses equals pyOpenMS digit for digit",
          masses["monoisotopic_mass"] == reference["mono"]
          and masses["mz"][0]["mz"] == reference["mz2"]
          and masses["formula"] == reference["formula"],
          f"{masses['monoisotopic_mass']!r} vs {reference['mono']!r}")

    isotopes = payload(await session.call_tool(
        "ms_isotope_pattern", {"formula": "C6H12O6", "max_peaks": 4}))
    check("ms_isotope_pattern equals pyOpenMS digit for digit",
          [p["mz"] for p in isotopes["peaks"]] == reference["isotope_mz"]
          and [p["intensity"] for p in isotopes["peaks"]] == reference["isotope_intensity"],
          f"{len(isotopes['peaks'])} peaks")

    if isinstance(reference["cosine"], tuple):
        cosine = payload(await session.call_tool(
            "ms_cosine_similarity",
            {"spec_a": SPEC_A, "spec_b": SPEC_B, "tolerance": 0.1}))
        check("ms_cosine_similarity equals matchms digit for digit",
              (cosine["score"], cosine["matches"]) == reference["cosine"],
              f"{(cosine['score'], cosine['matches'])} vs {reference['cosine']}")
    else:
        check("ms_cosine_similarity equals matchms digit for digit", False,
              str(reference["cosine"]))

    inside = await session.call_tool("ms_peak_pick", {"mzml_path": "run.mzML"})
    picked = payload(inside) if not inside.isError else {}
    check("ms_peak_pick accepts a file inside the workspace",
          not inside.isError and picked.get("peaks_after_total", 0) > 0,
          f"{picked.get('peaks_after_total')} peaks from "
          f"{picked.get('spectra_picked')} spectra")

    for label, bad in (("absolute path outside", "/etc/passwd"),
                       ("parent-directory escape", "../outside.mzML")):
        refused = await session.call_tool("ms_peak_pick", {"mzml_path": bad})
        text = refused.content[0].text if refused.content else ""
        check(f"ms_peak_pick refuses a {label}",
              refused.isError and "outside the workspace" in text, text[:90])

    catalogue = payload(await session.call_tool("list_tools", {}))
    check("list_tools reports this deployment's registry", catalogue["count"] > 0,
          f"{catalogue['count']} analysis tools, rev {catalogue['rev']}")
    templates = payload(await session.call_tool("list_workflow_templates", {}))
    check("list_workflow_templates works after a pyOpenMS call (locale guard)",
          templates.get("count", 0) > 0, f"{templates.get('count')} templates")


async def over_stdio(workspace: Path, check: Checks, reference: dict) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "topdown_mcp", "--workspace", str(workspace)],
        cwd=str(REPO_ROOT),
        env={**os.environ, "LANG": "C.UTF-8"})
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            await run_checks(session, check, reference)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for_port(port: int, process: subprocess.Popen, seconds: float = 40.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        with contextlib.closing(socket.socket()) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    return False


async def over_http(workspace: Path, check: Checks, reference: dict) -> None:
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    token = "acceptance-" + os.urandom(8).hex()
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "topdown_mcp", "--workspace", str(workspace),
         "--transport", "streamable-http", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env={**os.environ, "LANG": "C.UTF-8", "TOPDOWN_MCP_TOKEN": token})
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        if not wait_for_port(port, process):
            check(f"server listens on 127.0.0.1:{port}", False,
                  f"exited with {process.returncode}")
            return
        check(f"server listens on 127.0.0.1:{port}", True, f"pid {process.pid}")

        headers = {"accept": "application/json, text/event-stream",
                   "content-type": "application/json"}
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        async with httpx.AsyncClient(timeout=10) as client:
            anonymous = await client.post(url, json=body, headers=headers)
            check("HTTP without a Bearer token is 401", anonymous.status_code == 401,
                  f"{anonymous.status_code} {anonymous.text[:60]}")
            wrong = await client.post(url, json=body,
                                      headers={**headers, "authorization": "Bearer nope"})
            check("HTTP with the wrong token is 401", wrong.status_code == 401,
                  str(wrong.status_code))

        async with streamablehttp_client(
                url, headers={"Authorization": f"Bearer {token}"}) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                await run_checks(session, check, reference)
    finally:
        # By PID, never by name.
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
        print(f"stopped pid {process.pid} (exit {process.returncode})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", default="stdio",
                        choices=("stdio", "streamable-http", "both"))
    args = parser.parse_args()

    workspace = build_workspace()
    reference = reference_values()
    check = Checks()
    print(f"workspace: {workspace}")
    for transport in (("stdio", "streamable-http") if args.transport == "both"
                      else (args.transport,)):
        print(f"\n── {transport} ──")
        asyncio.run((over_stdio if transport == "stdio" else over_http)(
            workspace, check, reference))
    print(f"\n{check.failures} failure(s)")
    return 1 if check.failures else 0


if __name__ == "__main__":
    sys.exit(main())
