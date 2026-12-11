"""Shared fixtures, helpers, and importlib collection for tests/packs/."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from _pytest.pathlib import ImportMode, import_path

from tests.runtime.conftest import installed_programs  # noqa: F401  reason: pytest fixture re-exported for tests/packs
from tests.service.conftest import (  # noqa: F401  reason: pytest fixtures re-exported for tests/packs
    repo_tool_service,
    roomy_host_memory,
)
from topdown_agent.runtime import identity as ident
from topdown_agent.runtime.models import InputSpec, InputType

REPO_ROOT = Path(__file__).resolve().parents[2]


class _PackModule(pytest.Module):
    def _getobj(self):
        mod = import_path(
            self.path,
            mode=ImportMode.importlib,
            root=self.config.rootpath,
            consider_namespace_packages=False,
        )
        self.config.pluginmanager.consider_module(mod)
        return mod


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> pytest.Module:
    return _PackModule.from_parent(parent, path=module_path)


def spec_defaults(spec, overrides: dict | None = None) -> dict:
    base = {name: p.default for name, p in spec.param_defs.items() if p.default is not None}
    if overrides:
        base.update(overrides)
    return base


def pepxml_ranks(tmp_path: Path, run: str, n: int) -> list[Path]:
    out = []
    for i in range(1, n + 1):
        p = tmp_path / f"interact-{run}_rank{i}.pep.xml"
        p.write_text("<msms_pipeline_analysis/>")
        out.append(p)
    return out


def identity_doc(spec, tmp_path: Path) -> dict:
    f = tmp_path / "a.mzML"
    f.write_text("<mzML/>")
    ins = [InputSpec(path=str(f), input_type=InputType.PRIMARY, name="a.mzML")]
    return ident.build_identity(spec, {}, ins, ident.Runtime("/bin/true", None, spec.version))


@pytest.fixture
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]  reason: matches subprocess.run signature
        if cmd and Path(str(cmd[0])).name == "bwrap":
            return real_run(cmd, **kwargs)
        calls.append(tuple(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls
