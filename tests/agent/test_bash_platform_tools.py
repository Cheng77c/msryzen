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
