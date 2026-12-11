"""Unit tests for platform analysis tool candidate argv expansion."""
from __future__ import annotations

import pytest

from topdown_agent.agent import bash_platform_tools as bpt


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        (r"/opt/fp/MSFragger\ 4.4.jar", "MSFragger 4.4.jar"),
        (r"/opt/fp\ dir/MSFragger\ 4.4.jar", "MSFragger 4.4.jar"),
        (r"/opt/fp/M\S\Fragger-4.4.jar", "MSFragger-4.4.jar"),
        (r"/opt/fp\/MSFragger-4.4.jar", "MSFragger-4.4.jar"),
        (r"/opt/fp/MSFragger\\4.4.jar", r"MSFragger\4.4.jar"),
        (r"/work/msfragger\ data/helper.jar", "helper.jar"),
    ],
)
def test_path_leaf_unescapes_linux_shell_escapes(token: str, expected: str) -> None:
    assert bpt._path_leaf(token) == expected


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("/opt/fp/MSFragger 4.4.jar", "MSFragger 4.4.jar"),
        ("/work/msfragger data/helper.jar", "helper.jar"),
        (r'/opt/fp/MSFragger \"4.4\".jar', 'MSFragger "4.4".jar'),
    ],
)
def test_path_leaf_preserves_quoted_linux_paths_with_spaces(token: str, expected: str) -> None:
    assert bpt._path_leaf(token) == expected


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        (r"C:\opt\fp\MSFragger-4.4.jar", "MSFragger-4.4.jar"),
        (r"C:\opt\fp\MSFragger 4.4.jar", "MSFragger 4.4.jar"),
        (r"C:/opt/fp\MSFragger-4.4.jar", "MSFragger-4.4.jar"),
        (r"\\fileserver\tools\fp\MSFragger-4.4.jar", "MSFragger-4.4.jar"),
        (r"C:\work\msfragger_data\helper.jar", "helper.jar"),
        (r"\\fileserver\msfragger_data\helper.jar", "helper.jar"),
    ],
)
def test_path_leaf_splits_windows_drive_and_unc_paths(token: str, expected: str) -> None:
    assert bpt._path_leaf(token) == expected


def test_candidate_argvs_expands_java_and_launchers_with_escaped_and_windows_paths() -> None:
    assert bpt.candidate_argvs(
        ["java", "-jar", r"/opt/fp/MSFragger\ 4.4.jar", "params.txt"],
        "java",
    ) == [["java", "-jar", "MSFragger 4.4.jar", "params.txt"]]
    assert ["java", "-cp", "MSBooster 1.4.14.jar", "Main"] in bpt.candidate_argvs(
        ["java", "-cp", r"/opt/fp/MSBooster\ 1.4.14.jar:/opt/fp/batmass-io.jar", "Main"],
        "java",
    )
    assert bpt.candidate_argvs(
        ["wine", r"\\fileserver\tools\msconvert.exe", "a.raw"],
        "wine",
    ) == [["wine", "msconvert.exe", "a.raw"]]
    assert bpt.candidate_argvs(
        ["dotnet", r"/opt/maxquant/MaxQuantCmd\ 2.8.dll", "mqpar.xml"],
        "dotnet",
    ) == [["dotnet", "MaxQuantCmd 2.8.dll", "mqpar.xml"]]


def test_drive_path_with_escaped_space_also_yields_the_windows_separator_leaf() -> None:
    assert bpt.candidate_argvs(["wine", r"C:\tools\ MSFragger.exe", "a"], "wine") == [
        ["wine", "tools MSFragger.exe", "a"],
        ["wine", " MSFragger.exe", "a"],
        ["wine", "MSFragger.exe", "a"],
    ]
    assert ["java", "-jar", "MSFragger.jar", "p"] in bpt.candidate_argvs(
        ["java", "-jar", r"D:\fp\ MSFragger.jar", "p"], "java")


def test_steps_join_pathsep_root_ref_and_fallback_enter_bash_deny_sets() -> None:
    from types import SimpleNamespace

    meta = {
        "run": {
            "kind": "steps",
            "steps": {
                "steps": [
                    {
                        "args": [
                            "launcher:default",
                            {
                                "flag": "-cp",
                                "join_pathsep": [
                                    "binary",
                                    {"root_ref": {"root": "r", "path": "ext/batmass-io-1.36.0.jar"}},
                                    {
                                        "param": "aux_jar",
                                        "fallback_root_ref": {"root": "r", "path": "ext/aux-helper-2.1.jar"},
                                    },
                                ],
                            },
                            "const:org.example.Runner",
                        ],
                    },
                    {"args": [{"root_ref": {"root": "r", "path": "bin/secondary-cli"}}, "const:--run"]},
                ],
            },
        },
    }
    spec = SimpleNamespace(
        name="synth-j2-deny",
        default_binary="java",
        binary_program="java",
        binary_under=None,
        label="SynthJ2",
        shares_program_with="",
        launcher=None,
        java_launched=False,
        invocation=(),
        origin="user",
        pack=SimpleNamespace(meta=meta, suite={"runtime": ["java >= 17"]}),
    )
    rules = {r["id"]: r for r in bpt.build_platform_tool_rules({"synth-j2-deny": spec}, justification="deny")}
    jar_pats = rules["platform-analysis-tool-jar"]["pattern"][2]
    direct_pats = rules["platform-analysis-tool"]["pattern"][0]
    assert "*batmass-io*" in jar_pats
    assert "*aux-helper*" in jar_pats
    assert "secondary-cli" in direct_pats
    assert "batmass-io" in direct_pats
    assert "aux-helper" in direct_pats


def test_launcher_default_suite_runtime_enters_wrapped_bash_deny_set() -> None:
    from types import SimpleNamespace

    meta = {
        "run": {
            "kind": "steps",
            "steps": {
                "steps": [
                    {"args": ["launcher:default", "binary"]},
                    {"args": ["launcher:default", {"root_ref": {"root": "r", "path": "bin/subrunner"}}]},
                ],
            },
        },
    }
    spec = SimpleNamespace(
        name="synth-j1-wrap",
        default_binary="/opt/tools/myrunner",
        binary_program="myrunner",
        binary_under=None,
        label="SynthJ1Wrap",
        shares_program_with="",
        launcher=None,
        java_launched=False,
        invocation=(),
        origin="user",
        pack=SimpleNamespace(meta=meta, suite={"runtime": ["wine"]}),
    )
    rules = {r["id"]: r for r in bpt.build_platform_tool_rules({"synth-j1-wrap": spec}, justification="deny")}
    wrapped_pats = rules["platform-analysis-tool-wrapped"]["pattern"][1]
    assert "*myrunner*" in wrapped_pats
    assert "*subrunner*" in wrapped_pats
