"""Smoke-run example input diff reporting (`example_new_files`) and DIA-NN `--temp` placement."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.helpers.user_pack import write_user_pack
from topdown_agent.service import packs
from topdown_agent.service.models import InputError
from topdown_agent.service.pack_check import smoke_run
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

_SCRIPT = """\
import os, sys
from pathlib import Path
mode, inp, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
_ = inp.read_text()
if mode == "beside":
    (Path(os.path.realpath(inp)).parent / (inp.name + ".idx")).write_text("index")
(out / "hits.tsv").write_text("scan\\tpeptide\\n1\\tPEPTIDE\\n")
"""


def _pack(root: Path, name: str = "probe-demo", *, extra: dict | None = None,
          example: bool = True) -> tuple[Path, Path]:
    overrides = {
        "label": "Probe Demo",
        "summary": "does to its input what the test asks",
        "family": ["convert"],
        "binary": "python3",
        "supported_input_extensions": [".tsv"],
        "inputs": [{"role": "tables", "type": "tsv", "extensions": [".tsv"]}],
        "outputs": [{"pattern": "hits.tsv", "type": "file", "required": True}],
        "params": [{"name": "mode", "type": "str", "default": "clean",
                    "core": True, "description": "clean / beside"}],
        "run": {
            "kind": "steps",
            "steps": {
                "inputs": {"tables": {"suffixes": [".tsv"]}},
                "steps": [{"args": ["binary", "script:scripts/t.py", "param:mode",
                                    "input:tables", "output_dir"]}],
            },
        },
        **(extra or {}),
    }
    suite_dir = write_user_pack(
        root,
        name,
        "0.1",
        tools={name: overrides},
        tool_files={name: {"scripts/t.py": _SCRIPT}},
        example={"inputs": ["input.tsv"]} if example else None,
        example_files={"input.tsv": "scan\tmz\n1\t500.1\n2\t600.2\n"} if example else None,
    )
    return suite_dir, suite_dir / "tools" / name


@pytest.fixture
def ws(tmp_path, monkeypatch):
    root = tmp_path / "studio"
    root.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(root))
    return root


@pytest.fixture
def bundled_demo(tmp_path, ws, monkeypatch):
    """The demo as a bundled toolpack (reviewed origin), run outside bwrap."""
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    suite_dir, tool_dir = _pack(tmp_path / "packs")
    spec = packs.load_suite(suite_dir, origin="builtin", strict=False)["probe-demo"]
    monkeypatch.setitem(TOOL_SPECS, spec.name, spec)
    return spec, tool_dir


def _example(d: Path, mode: str) -> Path:
    (d / "example" / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["input.tsv"], "params": {"mode": mode}}))
    return d / "example"


# ---- 1. smoke example snapshot diff (example_new_files) ------------------------------------

async def test_a_tool_that_resolves_links_and_writes_beside_reports_example_new_files(tmp_path, bundled_demo):
    spec, d = bundled_demo
    r = await smoke_run(spec, _example(d, "beside"), service=ToolService(), work_root=tmp_path)
    assert "staging_probe" not in r.facts
    assert r.facts["example_new_files"] == ["input.tsv.idx"]
    assert not (d / "example" / "input.tsv.idx").exists()


async def test_a_clean_tool_reports_empty_example_new_files(tmp_path, bundled_demo):
    spec, d = bundled_demo
    r = await smoke_run(spec, _example(d, "clean"), service=ToolService(), work_root=tmp_path)
    assert r.ok is True, r.reasons
    assert "staging_probe" not in r.facts
    assert r.facts["example_new_files"] == []


async def test_no_example_means_no_example_new_files(tmp_path, bundled_demo):
    spec, d = bundled_demo
    (d / "example" / "example.yaml").unlink()
    r = await smoke_run(spec, d / "example", service=ToolService(), work_root=tmp_path)
    assert r.ok is None and "example_new_files" not in r.facts and "staging_probe" not in r.facts


# ---- 4. DIA-NN --temp ----------------------------------------------------------------------

def _diann_argv(tmp_path: Path, **params) -> list[str]:
    spec = TOOL_SPECS["diann"]
    mz = tmp_path / "data" / "a.mzML"
    mz.parent.mkdir(parents=True, exist_ok=True)
    mz.write_text("x")
    lib = tmp_path / "data" / "lib.tsv"
    lib.write_text("x")
    out = tmp_path / "node"
    out.mkdir(exist_ok=True)
    return spec.build_command({"library_path": str(lib), **params}, (mz,), out)


def test_diann_temp_defaults_to_the_node_directory(tmp_path):
    argv = _diann_argv(tmp_path)
    assert argv[argv.index("--temp") + 1] == str(tmp_path / "node" / "diann_temp")


@pytest.mark.parametrize("where", ["data", "../data", "/tmp/elsewhere"])
def test_diann_temp_outside_the_node_directory_is_refused(tmp_path, where):
    value = str(tmp_path / where) if where == "data" else where
    with pytest.raises(InputError):
        _diann_argv(tmp_path, temp_dir=value)


def test_diann_temp_inside_the_node_directory_is_kept(tmp_path):
    argv = _diann_argv(tmp_path, temp_dir="scratch")
    assert argv[argv.index("--temp") + 1] == str(tmp_path / "node" / "scratch")


@pytest.mark.parametrize("extra", ["--temp /tmp/x", "--temp=/tmp/x"])
def test_diann_extra_cmdline_cannot_move_temp(tmp_path, extra):
    with pytest.raises(InputError):
        _diann_argv(tmp_path, extra_cmdline=extra)


# ---- review round 1 (REVIEW-A/B) ------------------------------------------------------------

def test_diann_temp_cannot_escape_through_a_link_in_the_node_directory(tmp_path):
    """B P1-1: node/sample.d is a link to the user's run; sample.d/q must not be created there."""
    raw = tmp_path / "raw" / "sample.d"
    raw.mkdir(parents=True)
    out = tmp_path / "node"
    out.mkdir()
    (out / "sample.d").symlink_to(raw, target_is_directory=True)
    lib = tmp_path / "lib.tsv"
    lib.write_text("x")
    for temp in ("sample.d/q", "sample.d"):
        with pytest.raises(InputError):
            TOOL_SPECS["diann"].build_command(
                {"library_path": str(lib), "temp_dir": temp}, (out / "sample.d",), out)
    assert not (raw / "q").exists()


@pytest.mark.parametrize("extra", ['"--temp /elsewhere"', "' --temp /elsewhere'", '"--temp\t/x"', "--temp"])
def test_diann_extra_cmdline_cannot_move_temp_as_one_quoted_item(tmp_path, extra):
    """B P1-2: shlex keeps a quoted "--temp X" as one item, and DIA-NN 1.8.1.8 reads it."""
    with pytest.raises(InputError):
        _diann_argv(tmp_path, extra_cmdline=extra)


@pytest.mark.parametrize("extra", ["--cfg /x/run.cfg", '"--cfg /x/run.cfg"', "--cfg=/x/run.cfg", "--cfg"])
def test_diann_extra_cmdline_refuses_a_cfg_file(tmp_path, extra):
    """A (decided): a cfg file can carry its own --temp, so --cfg is refused, saying why."""
    with pytest.raises(InputError, match="cfg"):
        _diann_argv(tmp_path, extra_cmdline=extra)
