"""A runtime and the program it is handed must fit together, and describe says which they are.

Measured in a real integration round (three engines, one conversation): a pack
named `default_binary: java` and handed it a `.py` script (`Could not find or
load main class ...run_msgfplus.py`); another named `default_binary: wine` and
handed it a `.py` (`ShellExecuteEx failed: File not found`); a third ran a
Linux program that happened to be called `.exe` through wine, which starts it
detached and exits at once (exit 3), so the sandbox ended and took the program
with it. Every one of them loaded and registered without a word. A pack written
at runtime is now refused at load time with the correct shape spelled out.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.service import packs, tool_catalog, toolpacks

_PE = b"MZ\x90\x00" + b"\x00" * 60
_ELF = b"\x7fELF\x02\x01\x01" + b"\x00" * 57


def _pack(tmp_path: Path, binary: str, args: list[str] | None = None, *,
          files: dict[str, bytes] | None = None, extra: dict | None = None,
          name: str = "shape-pack") -> Path:
    manifest = {
        "schema_version": 1, "name": name, "version": "1.0", "label": "Shape",
        "summary": "s", "family": ["convert"], "default_binary": binary,
        "supported_input_extensions": [".mzml"], "expected_output_patterns": ["*.out"],
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                    "description": "t"}],
        **(extra or {}),
    }
    if args is not None:
        manifest["adapter"] = {"kind": "steps", "inputs": {"spectra": {"suffixes": [".mzml"]}},
                               "steps": [{"args": args}]}
    else:
        manifest.setdefault("command", {
            "param_style": "openms",
            "inputs": [{"role": "spectra", "flag": "-in", "extensions": [".mzml"]}],
            "output": {"flag": "-out", "name": "{stem}.out"}})
    suite_dir = write_pack_from_legacy(
        tmp_path / "toolpacks", manifest, suite=name, tool_files=files, fill_empty_params=False,
    )
    tool_dir = suite_dir / "tools" / name
    for rel in (files or ()):
        (tool_dir / rel).chmod(0o755)
    return suite_dir


def _load(suite_dir: Path, origin: str = "workspace"):
    specs = packs.load_suite(suite_dir, origin=origin, strict=False)
    return next(iter(specs.values()))


# ---- refused: the three shapes measured, and their launcher-route twins ------------------

def test_java_handed_a_python_script_is_refused_with_the_jar_form(tmp_path: Path) -> None:
    d = _pack(tmp_path, "java", ["binary", "script:scripts/run.py", "input:spectra"],
              files={"scripts/run.py": b"print(1)\n"})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    msg = str(exc.value)
    assert "java" in msg and "run.py" in msg
    assert "const:-jar" in msg and "python3" in msg      # the two correct shapes


def test_wine_handed_a_python_script_is_refused_with_the_exe_form(tmp_path: Path) -> None:
    d = _pack(tmp_path, "wine", ["binary", "script:scripts/run.py", "input:spectra"],
              files={"scripts/run.py": b"print(1)\n"})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    msg = str(exc.value)
    assert "wine" in msg and ".exe" in msg and "python3" in msg


def test_python_handed_a_jar_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "python3", ["binary", "const:/opt/x/tool.jar", "input:spectra"])
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert "tool.jar" in str(exc.value) and "const:-jar" in str(exc.value)


def test_a_jar_handed_to_java_without_dash_jar_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "java", ["binary", "const:/opt/x/tool.jar", "input:spectra"])
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert "const:-jar" in str(exc.value)


def test_wine_handed_a_linux_program_named_exe_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "wine", ["binary", "const:PLACEHOLDER", "input:spectra"],
              files={"bin/engine.exe": _ELF})
    tdir = d / "tools" / "shape-pack"
    exe = tdir / "bin" / "engine.exe"
    m = yaml.safe_load((tdir / "meta.yml").read_text())
    m["run"]["steps"]["steps"][0]["args"][1] = f"const:{exe}"
    (tdir / "meta.yml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    msg = str(exc.value)
    assert "Linux program" in msg and "default_binary" in msg


def test_launcher_wine_on_a_script_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "scripts/run.py", None, files={"scripts/run.py": b"print(1)\n"},
              extra={"launcher": "wine"})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert ".exe" in str(exc.value)


def test_launcher_wine_on_a_linux_exe_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "bin/engine.exe", None, files={"bin/engine.exe": _ELF},
              extra={"launcher": "wine"})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert "Linux program" in str(exc.value)


def test_a_windows_program_named_directly_without_wine_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "bin/engine.exe", None, files={"bin/engine.exe": _PE})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert "launcher: wine" in str(exc.value)


def test_an_unknown_runtime_value_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "python3", ["binary", "script:scripts/run.py"],
              files={"scripts/run.py": b"print(1)\n"}, extra={"runtime": "mono"})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert "runtime" in str(exc.value) and "wine" in str(exc.value)


# ---- accepted -----------------------------------------------------------------------------

@pytest.mark.parametrize("binary,args,files,extra", [
    ("java", ["binary", "const:-Xmx2g", "const:-jar", "const:/opt/x/tool.jar", "input:spectra"],
     {}, {}),
    ("java", ["binary", "const:-cp", "const:/opt/x/tool.jar", "const:org.x.Main"], {}, {}),
    ("python3", ["binary", "script:scripts/run.py", "input:spectra"],
     {"scripts/run.py": b"print(1)\n"}, {}),
    ("python3", ["binary", "const:-u", "script:scripts/run.py"],
     {"scripts/run.py": b"print(1)\n"}, {"runtime": "wine"}),
    ("wine", ["binary", "const:EXE", "input:spectra"], {"bin/engine.exe": _PE}, {}),
    ("/bin/true", ["binary", "input:spectra"], {}, {}),
])
def test_correct_shapes_load(tmp_path: Path, binary, args, files, extra) -> None:
    d = _pack(tmp_path, binary, args, files=files, extra=extra)
    if "const:EXE" in args:
        tdir = d / "tools" / "shape-pack"
        m = yaml.safe_load((tdir / "meta.yml").read_text())
        m["run"]["steps"]["steps"][0]["args"][1] = f"const:{tdir / 'bin' / 'engine.exe'}"
        (tdir / "meta.yml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")
    _load(d)


def test_launcher_wine_on_a_windows_program_loads(tmp_path: Path) -> None:
    d = _pack(tmp_path, "bin/engine.exe", None, files={"bin/engine.exe": _PE},
              extra={"launcher": "wine"})
    spec = _load(d)
    assert spec.launcher == "wine"


def test_a_linux_program_named_exe_runs_directly(tmp_path: Path) -> None:
    d = _pack(tmp_path, "bin/engine.exe", None, files={"bin/engine.exe": _ELF})
    _load(d)


def test_reviewed_packs_are_not_checked_at_import(tmp_path: Path) -> None:
    """The bundled packs are reviewed and loaded while specs.py imports: a refusal
    there would take the whole product down, so the check is for packs written at runtime."""
    d = _pack(tmp_path, "java", ["binary", "const:/opt/x/tool.jar"])
    _load(d, origin="builtin")


# ---- describe -----------------------------------------------------------------------------

def test_describe_states_the_runtime_and_the_call_shape(tmp_path: Path) -> None:
    d = _pack(tmp_path, "python3", ["binary", "script:scripts/run.py", "input:spectra"],
              files={"scripts/run.py": b"print(1)\n"}, extra={"runtime": "wine"})
    spec = _load(d)
    info = tool_catalog.runtime_of(spec)
    assert info["program"] == "python"
    assert info["declared"] == "wine"
    assert info["invocation"].startswith("python3 script:scripts/run.py")

    jar = _load(_pack(tmp_path, "java", ["binary", "const:-jar", "const:/opt/x/t.jar"],
                      name="jar-pack"))
    assert tool_catalog.runtime_of(jar) == {
        "program": "java", "declared": None, "invocation": "java -jar /opt/x/t.jar"}

    exe = _load(_pack(tmp_path, "bin/engine.exe", None, files={"bin/engine.exe": _PE},
                      extra={"launcher": "wine"}, name="exe-pack"))
    info = tool_catalog.runtime_of(exe)
    assert info["program"] == "wine" and info["invocation"].startswith("wine ")
    assert info["invocation"].endswith("engine.exe")


def test_detail_carries_the_runtime(tmp_path: Path) -> None:
    spec = _load(_pack(tmp_path, "/bin/true", ["binary", "input:spectra"]))
    out = tool_catalog.detail(spec, lambda s: (s.default_binary, s.launcher))
    assert out["runtime"] == {"program": "native", "declared": None,
                              "invocation": "/bin/true input:spectra"}


def test_a_file_in_a_hidden_location_is_not_looked_at(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """The refusal would tell the pack's author what kind of file sits where the sandbox
    keeps things hidden; such a target is left to the sandbox, which refuses to bind it."""
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "engine.exe").write_bytes(_ELF)
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(hidden)]))
    d = _pack(tmp_path, "wine", ["binary", f"const:{hidden / 'engine.exe'}", "input:spectra"])
    _load(d)
