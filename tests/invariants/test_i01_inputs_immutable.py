"""I1  输入与上游产物不可变:工具只读输入,副产物只落在本节点目录。

两层断言,都走真实的 ``_prepare_inputs`` 与 ``run_tool_process``(只把可执行文件换成桩):

1. **每个注册工具**(枚举自 ``TOOL_SPECS``,新工具自动纳入):桩只在节点目录里干活;
   跑完后输入树(上游节点目录)的 列表/大小/哈希 逐字节不变,没有多出文件。这一层抓的是
   产品自己的副作用——暂存撞名、builder 往上游目录建链/补列、软链硬链共享原文件。
2. **已知会写输入的工具**(``WRITERS``):桩按真实工具的写法去写——写在输入旁边、覆盖输入、
   先解析软链再写——断言产品的暂存让上游依然不变,且产物落在本节点目录。

覆盖面:``TOOL_SPECS`` 里每个工具必须在 ``BENIGN`` 或 ``WRITERS`` 里有显式声明;
新工具没声明 = 红,提示去补桩。(声明是人的判断:这个工具会不会写输入,只能读它的文档。)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from tests.invariants.conftest import (
    TOOL_SPECS,
    default_input_names,
    materialise,
    run_stubbed,
    snapshot,
    snapshot_diff,
    stubbed_spec,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="stub tools are /bin/sh and python on POSIX")


@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "_i01_ws"
    ws.mkdir(exist_ok=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))

# --------------------------------------------------------------------------- writers
# Real tools that write beside / over their inputs (P0-2, P0-2b, P0-2c). Each plan
# function reads the argv the REAL builder produced and returns what the real tool
# would write. Paths are taken from argv, i.e. wherever the product pointed the tool.

_HOSTILE = r"""
import json, os, sys
plan = json.loads(sys.argv[1])
mode = plan["mode"]
for d in plan.get("mkdir", []):
    os.makedirs(d, exist_ok=True)
for path in plan.get("sidecar", []):
    if mode == "canonical":
        # A tool that resolves a link before choosing where its side files go: a symlinked
        # sibling whose stem starts the side file's name moves the side file to the link target's dir.
        d, b = os.path.split(path)
        for sib in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            sp = os.path.join(d, sib)
            if os.path.islink(sp) and b.startswith(sib.split(".")[0]):
                path = os.path.join(os.path.dirname(os.path.realpath(sp)), b)
                break
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("sidecar\n")
for path in plan.get("overwrite", []):
    if mode == "canonical":
        path = os.path.realpath(path)
    body = open(path).read() + "ANNOTATED\n"
    if mode == "inplace":
        with open(path, "w") as f:
            f.write(body)
    else:  # rename: the real PTMShepherd / TMT-I way, tmp beside + atomic replace
        tmp = path + ".anno.tmp"
        with open(tmp, "w") as f:
            f.write(body)
        os.replace(tmp, path)
open("stub_ran.txt", "w").write("ran\n")
"""
def _hostile_modes(tool: str) -> tuple[str, ...]:
    if TOOL_SPECS[tool].copy_reason == "resolves_links":
        return ("rename", "canonical", "inplace")
    return ("rename", "inplace")


def _tokens(argv, *suffixes):
    return [a for a in argv if a.lower().endswith(suffixes)]


def _plan_tmtintegrator(argv, params, inputs, out):
    psm = _tokens(argv, "psm.tsv")
    return {"overwrite": psm, "sidecar": [p + ".bak" for p in psm]}


def _plan_ptmprophet(argv, params, inputs, out):
    pep = _tokens(argv, ".pep.xml")
    if not pep:
        from topdown_agent.service.executors.script import dry_run
        res = dry_run(TOOL_SPECS["ptmprophet"], params, inputs, out)
        pep = _tokens(res.inner_argv, ".pep.xml")
    return {"overwrite": pep[:1], "sidecar": [p + ".tmp" for p in pep[:1]]
            + [p.replace(".pep.xml", ".mod.pep.xml") for p in pep[:1]]}


def _plan_diann(argv, params, inputs, out):
    temp = argv[argv.index("--temp") + 1] if "--temp" in argv else None
    files = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--f"]
    # DIA-NN keeps its per-run cache (.quant) in --temp, or beside the input without it.
    return {"sidecar": [f"{temp}/{f.rsplit('/', 1)[-1]}.quant" for f in files] if temp
            else [f + ".quant" for f in files]}


def _plan_diaumpire(argv, params, inputs, out):
    mz = _tokens(argv, ".mzml", ".mzxml") or [
        str(p) for p in inputs if str(p).lower().endswith((".mzml", ".mzxml"))
    ]
    side = []
    for m in mz:
        stem = m.rsplit(".", 1)[0]
        side += [f"{stem}_Q{q}.{e}" for q in (1, 2, 3) for e in ("mgf", "mzML")]
        side += [stem + ".DIAWindowsFS", stem + "_params.ser"]
    return {"sidecar": side, "mkdir": [m.rsplit(".", 1)[0] + "_Peak" for m in mz]}


def _plan_ptmshepherd(argv, params, inputs, out):
    cfg = out / "ptmshepherd_config.txt"
    if not cfg.exists():
        from topdown_agent.service.executors.script import dry_run
        dry_run(TOOL_SPECS["ptmshepherd"], params, inputs, out)
    ds = [ln for ln in cfg.read_text().splitlines() if ln.startswith("dataset")][0].split()
    psm = ds[3]  # `dataset = <id> <psm> <mzml dir>`
    return {"overwrite": [psm], "sidecar": [psm + ".anno.tmp"]}


def _plan_msfragger_closed(argv, params, inputs, out):
    # MSFragger indexes the database beside it and writes pepXML/pin beside each mzML.
    cfg = out / "fragger.params"
    inner_argv = argv
    if not cfg.exists():
        from topdown_agent.service.executors.script import dry_run
        res = dry_run(TOOL_SPECS["msfragger-closed"], params, inputs, out)
        inner_argv = list(res.inner_argv)
    db = [ln.split("=", 1)[1].strip() for ln in cfg.read_text().splitlines() if ln.startswith("database_name")][0]
    side = [db + ".1.pepindex", db + ".2.pepindex"]
    for m in _tokens(inner_argv, ".mzml", ".mzxml"):
        stem = m.rsplit(".", 1)[0]
        side += [stem + ".pepXML", stem + ".pin"]
    return {"sidecar": side}


WRITERS = {
    "tmtintegrator": _plan_tmtintegrator,     # psm.tsv rewritten in place (P0-2)
    "ptmprophet": _plan_ptmprophet,           # output + temp beside the pepXML (P0-2)
    "diann": _plan_diann,                     # .quant cache beside the input without --temp (P0-2)
    "diaumpire": _plan_diaumpire,             # _Q1-3 mgf/mzML + .ser/_Peak beside the mzML (P0-2b)
    "ptmshepherd": _plan_ptmshepherd,         # annotated psm.tsv written back (P0-2c, 590eb125)
    "msfragger-closed": _plan_msfragger_closed,  # .pepindex beside the FASTA, pepXML beside mzML (P0-2c)
}

# Everything else: declared harmless-by-construction, i.e. the tool is given outputs in
# its own directory by the builder (or only reads). Adding a tool to this set is a claim
# that its real behaviour was checked; a census (see p0-2c) is the evidence.
BENIGN = frozenset({
    "msconvert", "topfd", "toppic", "flashdeconv", "pbfgen", "promex", "mspathfindert",
    "crystalc", "msbooster", "percolator", "percolator-to-pepxml", "philosopher-database",
    "peptideprophet", "iprophet", "proteinprophet", "philosopher-report", "freequant",
    "labelquant", "abacus", "ionquant", "diatracer", "opair", "easypqp", "maxquant",
    "decoy-database", "sage",
})

# Extra input shapes that reach other staging branches (several upstreams, config files).
VARIANTS = [
    ("philosopher-report", ["a/interact-a.pep.xml", "b/interact-b.pep.xml", "db.fasta"], {}),
    ("ionquant", ["e1/psm.tsv", "e2/psm.tsv", "sample.mzML"], {}),
    ("opair", ["psm.tsv", "sample.mzML"], {"glyco_db": "HexNAc(1),HexNAc(1)Hex(1)"}),
    ("msbooster", ["sample.pin", "sample.mzML", "fragger.params"], {}),
    ("tmtintegrator", ["n1/report/psm.tsv", "n2/report/psm.tsv"], {}),
]

ALL_CASES = [(t, None, {}, t) for t in sorted(TOOL_SPECS)] + \
            [(t, n, e, f"{t}-variant{i}") for i, (t, n, e) in enumerate(VARIANTS)]


# --------------------------------------------------------------------------- coverage

def test_every_registered_tool_is_declared():
    """A tool that shows up in the registry must be classified; classifying means a stub exists."""
    declared = set(WRITERS) | set(BENIGN)
    missing = sorted(set(TOOL_SPECS) - declared)
    stale = sorted(declared - set(TOOL_SPECS))
    assert not missing, (
        f"registry tools with no I1 declaration: {missing}. Decide whether the real tool "
        "writes beside/over its inputs; if yes add a plan to WRITERS in "
        "tests/invariants/test_i01_inputs_immutable.py, if not add it to BENIGN.")
    assert not stale, f"declared but no longer registered: {stale}"
    assert not set(WRITERS) & set(BENIGN)


# --------------------------------------------------------------------------- layer 1

async def _run(tool, names, extra, tmp_path, stub=None):
    inputs, params = materialise(tmp_path, tool, names, extra)
    spec, probe = stubbed_spec(TOOL_SPECS[tool], stub)
    before = snapshot(tmp_path / "in")
    out = tmp_path / "node"
    result = await run_stubbed(spec, inputs, params, out)
    return result, probe, before, snapshot(tmp_path / "in"), out


@pytest.mark.parametrize("tool,names,extra,case", ALL_CASES, ids=[c[3] for c in ALL_CASES])
async def test_run_leaves_inputs_and_upstream_byte_identical(tmp_path, tool, names, extra, case):
    result, probe, before, after, out = await _run(tool, names, extra, tmp_path)
    # The case means something only if the real builder ran to the end and the stub really
    # ran in the node directory; otherwise "nothing changed" proves nothing.
    assert probe.reached, f"{tool}: real build_command did not return an argv: {probe.error}"
    assert (out / "stub_ran.txt").is_file(), f"{tool}: stub did not run in the node dir ({result.status})"
    diff = snapshot_diff(before, after)
    assert not any(diff.values()), f"{tool}: input tree changed: {diff}"


# --------------------------------------------------------------------------- layer 2

def _hostile_stub(tool, mode, plans):
    plan_fn = WRITERS[tool]

    def stub(argv, params, inputs, out):
        plan = plan_fn(argv, params, inputs, out)
        plans.append(plan)
        return [sys.executable, "-c", _HOSTILE, json.dumps({**plan, "mode": mode})]
    return stub


HOSTILE_CASES = [(t, m) for t in sorted(WRITERS) for m in _hostile_modes(t)]


@pytest.mark.parametrize("tool,mode", HOSTILE_CASES, ids=[f"{t}-{m}" for t, m in HOSTILE_CASES])
async def test_a_tool_that_writes_beside_and_over_its_inputs_cannot_change_upstream(tmp_path, tool, mode):
    plans: list[dict] = []
    result, probe, before, after, out = await _run(tool, None, {}, tmp_path, _hostile_stub(tool, mode, plans))
    # A plan with no targets would make "nothing changed" vacuous.
    assert plans and (plans[0].get("sidecar") or plans[0].get("overwrite")), f"{tool}: empty write plan from argv {probe.argv}"
    assert probe.reached, f"{tool}: real build_command did not return an argv: {probe.error}"
    assert (out / "stub_ran.txt").is_file(), f"{tool}: hostile stub did not run ({result.status}: {result.error_message})"
    diff = snapshot_diff(before, after)
    assert not any(diff.values()), f"{tool} ({mode}): the stub's writes reached the input tree: {diff}"


# --------------------------------------------------------------------------- staging name clash

STAGE_ALL = sorted(t for t, s in TOOL_SPECS.items() if s.copy_reason == "writes_beside_inputs")


@pytest.mark.parametrize("tool", STAGE_ALL)
async def test_two_different_files_with_one_name_are_refused_not_overwritten(tmp_path, tool):
    """Tools that write beside their inputs (enumerated from writes_beside_inputs): a second,
    different file with the same name must be refused, never replace the first (P0-2). Without the
    check the second copy lands on the first one's staged path, i.e. through a link into upstream."""
    names = default_input_names(tool)
    inputs, params = materialise(tmp_path, tool, names)
    twin = tmp_path / "in" / "twin" / inputs[0].name
    twin.parent.mkdir(parents=True)
    if inputs[0].is_dir():
        shutil.copytree(inputs[0], twin)
        (twin / "diff.txt").write_text("<!-- a different sample -->\n")
    else:
        twin.write_text(inputs[0].read_text() + "<!-- a different sample -->\n")
    spec, probe = stubbed_spec(TOOL_SPECS[tool])
    before = snapshot(tmp_path / "in")
    result = await run_stubbed(spec, (*inputs, twin), params, tmp_path / "node")
    diff = snapshot_diff(before, snapshot(tmp_path / "in"))
    assert not any(diff.values()), f"{tool}: input tree changed: {diff}"
    assert result.status == "failed" and result.error_code == "INPUT_NAME_CLASH", (result.status, result.error_code)
    assert not probe.reached, "the builder must not run after a refused staging"
