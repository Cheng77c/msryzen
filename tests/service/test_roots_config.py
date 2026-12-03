"""L2b-M6 tests: [roots] path externalization, Linux Wine path guard, preflight & startup-warnings."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.config import preflight
from topdown_agent.config import settings as settings_mod
from topdown_agent.service import submit_guard, tool_status, tool_supply
from topdown_agent.service.models import ToolBinaryConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import schema as tooldef_schema


def _make_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_toml(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_settings_tool_service_config_order_and_dynamic_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings reads TOOL_SERVICE_CONFIG on every call and preserves env -> cwd -> ~/.config."""
    cwd_dir = tmp_path / "cwd"
    home_dir = tmp_path / "home"
    env_toml = tmp_path / "env_tools.toml"
    cwd_toml = cwd_dir / "tool_service.toml"
    home_toml = home_dir / ".config" / "tool_service" / "config.toml"
    for p in (env_toml, cwd_toml, home_toml):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("[roots]\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(env_toml))

    assert settings_mod.tool_service_config_paths() == [env_toml, cwd_toml, home_toml]
    assert settings_mod.tool_service_config_path() == env_toml
    assert settings_mod.tool_service_config_source() == (env_toml, "env")

    # Changing TOOL_SERVICE_CONFIG at runtime must take effect immediately (no stale cache).
    other_toml = tmp_path / "other.toml"
    other_toml.write_text("[roots]\n", encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(other_toml))
    assert settings_mod.tool_service_config_path() == other_toml
    assert settings_mod.tool_service_config_source() == (other_toml, "env")

    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    assert settings_mod.tool_service_config_paths() == [cwd_toml, home_toml]
    assert settings_mod.tool_service_config_path() == cwd_toml
    assert settings_mod.tool_service_config_source() == (cwd_toml, "default")

    cwd_toml.unlink()
    assert settings_mod.tool_service_config_path() == home_toml


def test_roots_parsed_from_toml_into_service_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fp = tmp_path / "fp"
    _make_exe(fp / "philosopher" / "philosopher")
    cfg_file = _write_toml(tmp_path / "tool_service.toml", f'[roots]\nfragpipe = "{fp}"\n')
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_file))

    svc = ToolService.auto()
    assert svc._config.roots.get("fragpipe") == str(fp)
    resolved = svc.locate(TOOL_SPECS["abacus"])
    assert resolved[0] == str(fp / "philosopher" / "philosopher")


def test_resolve_priority_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Priority: [tools.X].binary > binary.under via [roots] > [supply] bundled > PATH."""
    bindir = tmp_path / "pathbin"
    rootdir = tmp_path / "rootdir"
    bundle_dir = tmp_path / "bundled"
    explicit = _make_exe(tmp_path / "explicit" / "prog")
    under_bin = _make_exe(rootdir / "sub" / "prog")
    bundled_bin = _make_exe(bundle_dir / "prog")
    path_bin = _make_exe(bindir / "prog")

    monkeypatch.setenv("PATH", str(bindir))
    spec = SimpleNamespace(
        name="demo",
        default_binary="prog",
        binary_program="prog",
        binary_under=("myroot", "sub/prog"),
        launcher=None,
        supported_versions=(),
        runtime="",
        runtime_version=(),
        requires_license=False,
        requires_resources=(),
    )

    # 1. [tools.X].binary wins over everything else.
    r1 = tool_supply.resolve(
        spec,
        ToolBinaryConfig(binary=str(explicit), launcher=""),
        roots={"myroot": str(rootdir)},
        root=bundle_dir,
        bundled_tools=frozenset({"demo"}),
    )
    assert r1.binary == str(explicit) and r1.state == "bundled"

    # 2. binary.under via [roots] wins over bundled and PATH.
    r2 = tool_supply.resolve(
        spec,
        None,
        roots={"myroot": str(rootdir)},
        root=bundle_dir,
        bundled_tools=frozenset({"demo"}),
    )
    assert r2.binary == str(under_bin) and r2.state == "configured"

    # 3. [supply] bundled wins over PATH when root not configured.
    spec_bundled = SimpleNamespace(**{**spec.__dict__, "default_binary": str(bundled_bin), "binary_under": None})
    r3 = tool_supply.resolve(
        spec_bundled,
        None,
        roots={},
        root=bundle_dir,
        bundled_tools=frozenset({"demo"}),
    )
    assert r3.binary == str(bundled_bin) and r3.state == "bundled"

    # 4. PATH fallback via binary.program.
    spec_path = SimpleNamespace(**{**spec.__dict__, "binary_under": None, "default_binary": "prog"})
    r4 = tool_supply.resolve(spec_path, None, roots={}, root=tmp_path, bundled_tools=frozenset())
    assert r4.binary == str(path_bin) and r4.state == "installed"


def test_missing_root_marks_dependent_tools_unavailable_no_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attack P1: unset root makes dependent tools unavailable with explicit reason; others stay up."""
    ip_root = tmp_path / "ip"
    _make_exe(ip_root / "ProMex.exe")
    cfg = _write_toml(
        tmp_path / "tool_service.toml",
        f'[roots]\ninformed_proteomics = "{ip_root}"\n[tools.promex]\nlauncher = "wine"\n',
    )
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    svc = ToolService.auto()
    abacus_st = tool_status.status(TOOL_SPECS["abacus"], svc)
    p2p_st = tool_status.status(TOOL_SPECS["percolator-to-pepxml"], svc)
    promex_st = tool_status.status(TOOL_SPECS["promex"], svc)

    assert abacus_st.available is False
    assert "root fragpipe not configured" in (abacus_st.reason or "")
    assert p2p_st.available is False
    assert "root fragpipe not configured" in (p2p_st.reason or "")
    assert promex_st.available is True


def test_missing_root_resource_param_defaults_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resource param defaults render as the unconfigured placeholder when [roots] lacks their entry."""
    cfg = _write_toml(tmp_path / "tool_service.toml", "[roots]\n")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    svc = ToolService.auto()
    for tool_name, param_name in (
        ("crystalc", "grppr_jar_path"),
        ("ionquant", "binary_path"),
        ("percolator-to-pepxml", "jar_path"),
        ("opair", "dotnet_bin"),
    ):
        info = svc.introspect(tool_name)
        prop = info.param_schema["properties"][param_name]
        assert prop["default"] == "未配置", f"{tool_name}.{param_name}: {prop}"


def _write_pack_yaml(pack_dir: Path, name: str, program: str | Path, *, run_block: bool = True) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    run_text = (
        "\nparams:\n  - {name: flag_a, type: bool, default: false, core: true}\n"
        "run:\n  kind: argv\n  argv:\n    param_style: openms\n"
        "    inputs:\n      - {role: spectra, flag: -in, extensions: [.mzML], required: true}\n"
        "    output: {flag: -out, name: out.tsv}\n"
        if run_block else "\nparams: []\n"
    )
    (pack_dir / "tool.yaml").write_text(
        f"schema_version: 2\nname: {name}\nversion: \"1.0\"\nlabel: {name}\nsummary: Test tool\n"
        f"family: [top-down]\nbinary:\n  program: {program}\nsupported_input_extensions: [.mzML]\n"
        f"inputs:\n  - {{role: spectra, extensions: [.mzML], type: mzml}}\n"
        f"outputs:\n  - {{pattern: \"*.tsv\", type: tsv, required: true}}" + run_text,
        encoding="utf-8",
    )


def test_builtin_rejects_absolute_program_but_user_pack_allows(tmp_path: Path) -> None:
    """D-300 Decision 2: binary.program absolute path is rejected for builtin, allowed for user/workspace."""
    from topdown_agent.service import tooldefs, toolpacks

    builtin_dir = tmp_path / "builtin" / "fake_tool"
    _write_pack_yaml(builtin_dir, "fake_tool", "/opt/fake/tool", run_block=False)
    problems = tooldef_schema.problems_for_origin(
        {
            "schema_version": 2, "name": "fake_tool", "version": "1.0",
            "label": "Fake", "summary": "Fake", "family": ["top-down"],
            "binary": {"program": "/opt/fake/tool"},
            "supported_input_extensions": [".mzML"],
            "inputs": [{"role": "spectra", "extensions": [".mzML"], "type": "mzml"}],
            "outputs": [{"pattern": "*.tsv", "type": "tsv", "required": True}],
            "params": [],
        },
        origin="builtin",
    )
    assert any("absolute" in p.lower() for p in problems), problems

    with pytest.raises(toolpacks.ToolpackError, match="absolute"):
        tooldefs.load(builtin_dir, origin="builtin", strict=True)
    assert not hasattr(tooldefs, "TooldefError")
    assert not hasattr(tooldefs, "load_dir")

    # User and workspace packs must still allow an absolute binary path (D-300 Decision 2).
    packs_root = tmp_path / "packs"
    prog = _make_exe(tmp_path / "usrbin" / "my-user-tool")
    _write_pack_yaml(packs_root / "my-user-tool", "my-user-tool", prog)
    loaded_user = toolpacks.load_user_pack(packs_root, "my-user-tool")
    assert loaded_user is not None and loaded_user.default_binary == str(prog)

    ws_root = tmp_path / "ws"
    _write_pack_yaml(ws_root / ".msryzen" / "toolpacks" / "my-ws-tool", "my-ws-tool", prog)
    loaded_ws = toolpacks.load_workspace_pack(ws_root, "my-ws-tool")
    assert loaded_ws is not None and loaded_ws.default_binary == str(prog)


def test_toppic_hook_records_auto_no_topfd_for_params_used(tmp_path: Path) -> None:
    """Per D-300 check: FLASHDeconv msalign sniffing appends -x and sets no_topfd_feature for TOOL_ADJUSTED."""
    msalign = tmp_path / "flash_ms2.msalign"
    msalign.write_text(
        "# FLASHDeconv\nBEGIN IONS\nFEATURE_ID=1\nEND IONS\n",
        encoding="utf-8",
    )
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMPEPTIDE\n", encoding="utf-8")
    caller_params: dict = {}
    argv = TOOL_SPECS["toppic"].build_command(caller_params, (fasta, msalign), tmp_path / "out")
    assert "-x" in argv
    assert caller_params == {"no_topfd_feature": True}


def test_wine_path_guard_matches_golden_item7() -> None:
    """Golden item 7 parity: short/medium pass (0 issues), long fails (1 PATH_TOO_LONG on output_dir)."""
    parent = "/ws/jobs/" + "t" * 36 + "/td"
    results = {}
    for label, n in (("short-name", 24), ("medium-name", 120), ("long-name", 230)):
        name = ("a" * (n - len(".mzML"))) + ".mzML"
        issues = submit_guard.check_wine_paths([
            submit_guard.WineStepPaths(
                step_id="s1",
                spec=TOOL_SPECS["msconvert"],
                input_paths=(f"{parent}/{name}",),
                step_dir=f"{parent}/step_s1",
            ),
        ])
        results[label] = issues

    assert results["short-name"] == []
    assert results["medium-name"] == []
    assert len(results["long-name"]) == 1
    issue = results["long-name"][0]
    assert issue.code == "PATH_TOO_LONG"
    assert issue.field == "output_dir"
    assert issue.path == ""
    assert "msconvert" in issue.message
    assert "Wine" in issue.message
    assert "缩短工作区路径或输入文件名" in issue.message
    assert "250" in issue.message


@pytest.mark.parametrize("tool_name", ["topfd", "toppic", "msfragger-closed", "philosopher-report"])
def test_non_wine_tool_never_refused_for_length(tool_name: str) -> None:
    """Linux native / Java tools are not subject to the 250/259 Wine path cap."""
    deep = "/ws/" + "d" * 320
    issues = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(
            step_id="s1",
            spec=TOOL_SPECS[tool_name],
            input_paths=(f"{deep}/{'x' * 80}.mzML",),
            step_dir=f"{deep}/step_s1",
        ),
    ])
    assert issues == []


@pytest.mark.parametrize(
    ("tool_name", "expected_limit"),
    [
        ("msconvert", 250),
        ("pbfgen", 259),
        ("promex", 259),
        ("mspathfindert", 259),
    ],
)
def test_all_four_wine_tools_declared_and_guarded(tool_name: str, expected_limit: int) -> None:
    """D-300 Decision 5: all four Wine tools declare launcher=wine and enforce Z: path limits."""
    spec = TOOL_SPECS[tool_name]
    assert spec.launcher == "wine"
    assert submit_guard.wine_path_limit(spec) == expected_limit

    # 1. Over-long input path: len("Z:" + input_path) == expected_limit + 1 (short filename)
    exact_input = "/w/" + "a" * (expected_limit - 9) + "/r.x"  # "Z:" (2) + len == expected_limit
    assert len("Z:" + exact_input) == expected_limit
    ok_issues = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(step_id="s1", spec=spec, input_paths=(exact_input,), step_dir="/w/o"),
    ])
    assert ok_issues == []

    over_input = "/w/" + "a" * (expected_limit - 8) + "/r.x"
    bad_input_issues = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(step_id="s1", spec=spec, input_paths=(over_input,), step_dir="/w/o"),
    ])
    assert [i.code for i in bad_input_issues] == ["PATH_TOO_LONG"]
    assert tool_name in bad_input_issues[0].message
    assert "Wine" in bad_input_issues[0].message
    assert "缩短工作区路径或输入文件名" in bad_input_issues[0].message

    # 2. Over-long predicted output: len("Z:" + step_dir + "/" + stem + longest_suffix) > expected_limit
    longest_suffix = submit_guard.longest_declared_output_suffix(spec)
    assert longest_suffix
    short_in = "/w/in.mzML"
    prefix = "/w/"
    needed_dir_len = (expected_limit + 1) - len("Z:") - 1 - len("in") - len(longest_suffix)
    long_step_dir = prefix + "s" * (needed_dir_len - len(prefix))
    bad_out_issues = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(step_id="s1", spec=spec, input_paths=(short_in,), step_dir=long_step_dir),
    ])
    assert [i.code for i in bad_out_issues] == ["PATH_TOO_LONG"]


def test_wine_path_guard_linux_legacy_cases() -> None:
    """Rewritten from test_win_path_budget.py: Linux Wine guards long msconvert, skips non-Wine."""
    pxd_raw = (
        "/mnt/d/Topdown_Work/20230516_QEP2_FHL_SA_HeLa_OT_TD_"
        "90min_ETD_CID_HCD_1ug_01.raw"
    )
    ok = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(
            step_id="convert",
            spec=TOOL_SPECS["msconvert"],
            input_paths=(pxd_raw,),
            step_dir="/ws/jobs/t1/bu/run1/step_convert",
        ),
    ])
    assert ok == []

    long_raw = "/ws/jobs/t1/bu/" + "z" * 240 + ".raw"
    bad = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(
            step_id="convert",
            spec=TOOL_SPECS["msconvert"],
            input_paths=(long_raw,),
            step_dir="/ws/jobs/t1/bu/run1/convert",
        ),
    ])
    assert [i.code for i in bad] == ["PATH_TOO_LONG"]

    # Non-wine tool with >300 char path is not rejected on Linux.
    native_ok = submit_guard.check_wine_paths([
        submit_guard.WineStepPaths(
            step_id="search",
            spec=TOOL_SPECS["msfragger-closed"],
            input_paths=("/ws/" + "y" * 300 + ".mzML",),
            step_dir="/ws/" + "y" * 300 + "/search",
        ),
    ])
    assert native_ok == []


def test_preflight_reports_tool_service_config_roots_and_availability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight snapshot: env.TOOL_SERVICE_CONFIG, tools.root.*, tools.available, tools.unavailable.*."""
    fp = tmp_path / "fp"
    _make_exe(fp / "philosopher" / "philosopher")
    cfg = _write_toml(tmp_path / "tool_service.toml", f'[roots]\nfragpipe = "{fp}"\n')

    monkeypatch.setenv("LLM_API_KEY", "sk-test-preflight")
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "0")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    settings_mod.get_settings.cache_clear()

    report = preflight.build_report(probe=False)
    by_domain = {item.domain: item for item in report.items}

    assert "env.TOOL_SERVICE_CONFIG" in by_domain
    assert "sha12=" in by_domain["env.TOOL_SERVICE_CONFIG"].message
    assert "sha256=" not in by_domain["env.TOOL_SERVICE_CONFIG"].message
    assert by_domain["env.TOOL_SERVICE_CONFIG"].fields.get("sha12")
    assert "source=env" in by_domain["env.TOOL_SERVICE_CONFIG"].message
    assert by_domain["tools.root.fragpipe"].message.startswith(str(fp))
    assert "<unset>" in by_domain["tools.root.maxquant"].message
    assert "/" in by_domain["tools.available"].message
    assert "tools.unavailable.maxquant" in by_domain
    assert "root maxquant not configured" in by_domain["tools.unavailable.maxquant"].message
    assert all(
        item.level is preflight.Level.INFO
        for item in report.items
        if item.domain == "env.TOOL_SERVICE_CONFIG" or item.domain.startswith("tools.")
    )


def test_startup_warnings_exposes_tools_unavailable_preserving_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /system/startup-warnings keeps warnings unchanged and exposes tools_unavailable from roots.py."""
    from topdown_agent.api import system
    from topdown_agent.service import roots

    cfg = _write_toml(tmp_path / "tool_service.toml", "[roots]\n")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    summary = roots.summarize_environment()
    payload = asyncio.run(system.get_startup_warnings())

    assert isinstance(payload["warnings"], list)
    assert "tools_unavailable" in payload
    assert payload["tools_unavailable"] == summary["unavailable"]
    assert any(entry["tool"] == "maxquant" for entry in payload["tools_unavailable"])


def test_no_arg_tool_service_uses_empty_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: ToolService() without arguments uses empty config (no roots, no disk read)."""
    fp = tmp_path / "fp"
    _make_exe(fp / "philosopher" / "philosopher")
    cfg = _write_toml(tmp_path / "tool_service.toml", f'[roots]\nfragpipe = "{fp}"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))

    svc = ToolService()
    assert svc.config.roots == {}
    assert not hasattr(svc, "_has_config")
    assert not hasattr(svc, "_explicit_binaries")
    assert not hasattr(svc, "_effective_roots")
    sup = svc.supply(TOOL_SPECS["abacus"])
    assert sup.state == "missing"
    assert "root fragpipe not configured" in (sup.reason or "")
    assert svc.introspect("crystalc").param_schema["properties"]["grppr_jar_path"]["default"] == "未配置"


def test_explicit_binary_flag_stored_on_tool_binary_config(tmp_path: Path) -> None:
    """P1-1: explicit_binary lives on ToolBinaryConfig rather than a separate ToolService side-set."""
    from topdown_agent.service.models import ToolServiceConfig

    ip = tmp_path / "ip"
    _make_exe(ip / "ProMex.exe")
    override_bin = _make_exe(tmp_path / "custom" / "pbfgen")
    cfg = _write_toml(
        tmp_path / "tool_service.toml",
        f'[roots]\ninformed_proteomics = "{ip}"\n'
        '[tools.promex]\nlauncher = "wine"\n'
        f'[tools.pbfgen]\nbinary = "{override_bin}"\nlauncher = "wine"\n',
    )
    svc = ToolService.from_config_file(cfg)
    assert svc.config.binaries["promex"].explicit_binary is False
    assert svc.config.binaries["pbfgen"].explicit_binary is True
    assert svc.locate(TOOL_SPECS["promex"]) == (str(ip / "ProMex.exe"), "wine")
    assert svc.locate(TOOL_SPECS["pbfgen"]) == (str(override_bin), "wine")

    direct = ToolService(ToolServiceConfig(
        roots={"informed_proteomics": str(ip)},
        binaries={"promex": ToolBinaryConfig(
            binary="/nonexistent/promex", launcher="wine", explicit_binary=False,
        )},
    ))
    assert direct.locate(TOOL_SPECS["promex"]) == (str(ip / "ProMex.exe"), "wine")


def test_startup_warnings_poll_does_not_reset_process_config_or_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: polling /system/startup-warnings after TOML edits never resets limits or service state."""
    from topdown_agent.api import deps, system
    from topdown_agent.service import limits

    fp = tmp_path / "fp"
    _make_exe(fp / "philosopher" / "philosopher")
    cfg = _write_toml(tmp_path / "tool_service.toml", f'[roots]\nfragpipe = "{fp}"\n')
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    try:
        prev_jm = deps.get_job_manager()
    except RuntimeError:
        prev_jm = None
    limits.reset_resolution()
    try:
        svc = ToolService.auto()
        start_cfg = limits.discover_config_path()
        start_roots = dict(svc.config.roots)
        deps.set_job_manager(SimpleNamespace(_service=svc))

        cfg.write_text("[roots\nbroken", encoding="utf-8")
        payload = asyncio.run(system.get_startup_warnings())

        assert limits.discover_config_path() == start_cfg
        assert svc.config.roots == start_roots
        assert payload["warnings"] == []
        assert not any(e["tool"] == "abacus" for e in payload["tools_unavailable"])

        # Even without a registered JobManager, polling must not reset _RESOLVED.
        deps.clear_job_manager()
        asyncio.run(system.get_startup_warnings())
        assert limits.discover_config_path() == start_cfg
    finally:
        if prev_jm is None:
            deps.clear_job_manager()
        else:
            deps.set_job_manager(prev_jm)
        limits.reset_resolution()


def test_builtin_specs_keep_bare_program_and_golden_check_ignores_mamba_path(
    tmp_path: Path, repo_tool_service: ToolService,
) -> None:
    """P1-3: specs never bake shutil.which at load time; golden check stays 0 diffs without /opt/mamba/bin."""
    import os
    import subprocess
    import sys

    for name, expected in (
        ("easypqp", "easypqp"),
        ("percolator-to-pepxml", "java"),
        ("decoy-database", "DecoyDatabase"),
        ("flashdeconv", "FLASHDeconv"),
        ("topfd", "topfd"),
        ("toppic", "toppic"),
    ):
        assert TOOL_SPECS[name].default_binary == expected

    assert repo_tool_service.locate(TOOL_SPECS["percolator-to-pepxml"]) == ("java", None)

    golden = Path("/share/jubao/refactor-prep/snapshots/l2b-argv")
    if golden.is_dir():
        repo_root = Path(__file__).resolve().parents[2]
        golden_dir = repo_root / "scripts" / "golden"
        if str(golden_dir) not in sys.path:
            sys.path.insert(0, str(golden_dir))
        import capture_tooldefs as ct

        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p != "/opt/mamba/bin")
        specs_out = tmp_path / "specs.json"
        easy_out = tmp_path / "easypqp.json"
        script = str(golden_dir / "capture_tooldefs.py")
        for cmd in (
            [sys.executable, script, "_specs", "--repo", str(repo_root), "--file", str(specs_out)],
            [sys.executable, script, "_tool", "easypqp", "--repo", str(repo_root), "--file", str(easy_out)],
        ):
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, proc.stdout + proc.stderr
        assert ct._compare_tooldef_file("specs.json", {"specs.json": golden / "specs.json"},
                                        {"specs.json": specs_out}, 0) == 0
        assert ct._compare_tooldef_file("tools/easypqp.json",
                                        {"tools/easypqp.json": golden / "tools" / "easypqp.json"},
                                        {"tools/easypqp.json": easy_out}, 0) == 0


def test_tool_supply_resolve_signature_and_docstring() -> None:
    """P2: tool_supply.resolve keeps an explicit typed signature and documents roots + PATH precedence."""
    import inspect

    sig = inspect.signature(tool_supply.resolve)
    assert [p.kind for p in sig.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD] == []
    assert list(sig.parameters) == ["spec", "cfg", "root", "bundled_tools", "runtimes", "roots"]
    doc = tool_supply.__doc__ or ""
    assert "roots" in doc and "PATH" in doc


def test_opair_unavailable_without_dotnet_root_and_clean_argv(
    tmp_path: Path, repo_tool_service: ToolService,
) -> None:
    """P2: opair requires dotnet root and refuses unconfigured placeholders."""
    fp = tmp_path / "fp"
    _make_exe(fp / "opair" / "CMD.dll")
    cfg = _write_toml(tmp_path / "fp-only.toml", f'[roots]\nfragpipe = "{fp}"\n')
    fp_only_svc = ToolService.from_config_file(cfg)

    st = tool_status.status(TOOL_SPECS["opair"], fp_only_svc)
    assert st.available is False
    assert "root dotnet not configured" in (st.reason or "")

    psm = tmp_path / "psm.tsv"
    psm.write_text("PSMId\tPeptide\tScore\n")
    mz = tmp_path / "sample.mzML"
    mz.write_text("<mzML/>")
    bad_val = asyncio.run(fp_only_svc.validate("opair", [str(psm), str(mz)], {}))
    assert not bad_val.valid
    assert any(e.code == "TOOL_UNAVAILABLE" for e in bad_val.errors)
    assert "未配置" not in " ".join(bad_val.command_preview)

    if TOOL_SPECS["opair"].requires_resources and Path("/opt/dotnet/dotnet").exists():
        ok_val = asyncio.run(repo_tool_service.validate("opair", [str(psm), str(mz)], {}))
        assert "未配置" not in " ".join(ok_val.command_preview)


def test_submit_guard_reuses_adapter_parent_and_scopes_fasta_to_fasta_wine_tools(
    tmp_path: Path,
) -> None:
    """P2: run_parent_for reuses adapter helpers, fasta applies only to fasta-accepting Wine tools."""
    import inspect

    from topdown_agent.runtime import plan_run
    from topdown_agent.workspace import layout

    for tid in ("", "...", "  ..a/b c.. ", "thread-1"):
        for panel in (None, "bottom-up", "top-down"):
            want = str(tmp_path / layout.PRODUCT_RUNS_DIR)
            assert submit_guard.run_parent_for(tmp_path, tid, panel) == want
    src_parent = inspect.getsource(submit_guard.run_parent_for)
    assert "PRODUCT_RUNS_DIR" in src_parent and '"jobs"' not in src_parent

    long_fasta = "/ws/" + "f" * 260 + ".fasta"
    msconvert_step = submit_guard.WineStepPaths("s1", TOOL_SPECS["msconvert"], ("/w/a.raw",), "/w/s1")
    assert submit_guard.check_wine_paths([msconvert_step], extra_paths=(long_fasta,)) == []

    mspath_step = submit_guard.WineStepPaths("s2", TOOL_SPECS["mspathfindert"], ("/w/a.pbf",), "/w/s2")
    issues = submit_guard.check_wine_paths([mspath_step], extra_paths=(long_fasta,))
    assert [i.code for i in issues] == ["PATH_TOO_LONG"]

    plan_src = inspect.getsource(plan_run.plan_run)
    assert "A._all_specs(view)" in plan_src
    assert '{**getattr(view, "tools", {})' not in plan_src



