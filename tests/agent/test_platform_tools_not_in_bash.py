"""Platform step tools are refused in bash and terminal, and pointed at run_workflow."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.agent.permissions import decide
from topdown_agent.agent.tools import terminal


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    return tmp_path


@pytest.mark.parametrize("command", [
    "cd analysis/td && topfd -a HCD -c 30 msms.mzML > topfd.log 2>&1",
    "/opt/toppic-suite/bin/toppic -d db.fasta a.msalign",
    "topmg db.fasta a.msalign",
    "topdiff -i a.xml -o out.tsv",
    "topindex db.fasta",
    "topconvert a.mzML",
    "FLASHDeconv -in a.mzML -out b.tsv",
    "flashdeconv -in a.mzML -out b.tsv",
    "sage config.json",
    "DecoyDatabase -in db.fasta -out decoy.fasta",
    "diann-1.8.1.8 --f a.mzML",
    "easypqp library --in a.tsv",
    "percolator a.pin",
    "philosopher workspace --init",
    "PTMProphetParser interact.pep.xml",
    "/opt/ProteoWizard_Win/msconvert a.raw",
    "env X=1 topfd -s 1 a.mzML",
    "env X=1 /opt/toppic-suite/bin/toppic db.fasta a.msalign",
    "timeout 60 sage config.json",
    "wine /opt/ProteoWizard_Win/msconvert.exe a.raw",
    "wine /opt/InformedProteomics/PbfGen.exe -s a.raw",
    "wine /opt/InformedProteomics/ProMex.exe -i a.pbf",
    "wine /opt/InformedProteomics/MSPathFinderT.exe -s a.pbf -d db.fasta",
    "dotnet /opt/maxquant/MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll mqpar.xml",
    "dotnet /opt/fragpipe-tools/opair/CMD.dll -r filelist_opair.txt",
    "java -jar /opt/fragpipe/tools/MSFragger-4.4.jar fragger.params a.mzML",
    "java -Xmx4g -jar MSFragger.jar fragger.params a.mzML",
    "env X=1 java -Xmx4g -jar /opt/fragpipe/tools/MSFragger-4.4.jar fragger.params a.mzML",
    "java -Xmx16G -Djava.awt.headless=true -jar /opt/fp/diaTracer-2.2.1.jar --dFilePath a.d",
    "java -Xmx16G -jar /opt/fp/TMT-Integrator-6.2.1.jar tmt.yml psm.tsv",
    "java -Xmx8G -cp /opt/fp/IonQuant-1.11.20.jar:/opt/fp/jfreechart.jar ionquant.IonQuant",
    "java -Xmx16G -cp /opt/fp/DIA_Umpire_SE-2.3.4.jar:/opt/fp/batmass-io.jar dia_umpire_se.DIA_Umpire_SE",
    "java -Dlibs.thermo.dir=/opt/t -Xmx8G -cp /opt/fp/original-crystalc-1.5.10.jar crystalc.Run",
    "java -Xmx16G -cp /opt/fp/MSBooster-1.4.14.jar:/opt/fp/batmass-io.jar mainsteps.MainClass",
    "java -Xmx8G -cp /opt/fp/ptmshepherd-3.0.11.jar edu.umich.andykong.ptmshepherd.PTMShepherd",
    "java -cp /opt/fp/fragpipe.jar org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML",
    "java -Xmx16G -cp /opt/fp/fragpipe-24.0.jar org.nesvilab.fragpipe.util.PairScans a.mzML",
    "toppic -h",
    "topfd --version",
    "sage --help",
    "java --add-opens java.base/java.lang=ALL-UNNAMED -jar /opt/fragpipe/tools/MSFragger-4.4.jar params.txt",
    "java --add-exports java.desktop/sun.awt=ALL-UNNAMED --module-path /opt/mods -jar MSFragger-4.4.jar params.txt",
    (
        "java --add-opens java.base/java.lang=ALL-UNNAMED -cp /opt/fp/fragpipe.jar "
        "org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML"
    ),
    "java --class-path=/opt/fp/MSBooster-1.4.14.jar mainsteps.MainClass",
    "java -Xmx16G -cp /work/lib/other.jar:/opt/fp/MSBooster-1.4.14.jar mainsteps.MainClass",
    r'java -cp "C:\opt\fp\MSBooster-1.4.14.jar;C:\opt\fp\batmass-io.jar" mainsteps.MainClass',
    "CLASSPATH=/opt/fp/IonQuant-1.11.20.jar java ionquant.IonQuant",
    "env CLASSPATH=/opt/fp/IonQuant-1.11.20.jar java ionquant.IonQuant",
    (
        "CLASSPATH=/opt/fp/fragpipe-24.0.jar java --add-opens java.base/java.lang=ALL-UNNAMED "
        "org.nesvilab.fragpipe.util.PairScans a.mzML"
    ),
    "dotnet exec /opt/maxquant/MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll mqpar.xml",
    "dotnet --fx-version 8.0 exec --roll-forward Major /opt/fragpipe-tools/opair/CMD.dll -r filelist_opair.txt",
    "mono --gc=sgen /opt/InformedProteomics/ProMex.exe -i a.pbf",
    "mono --debug --config /etc/mono.cfg /opt/InformedProteomics/PbfGen.exe -s a.raw",
    "wine64 -- /opt/ProteoWizard_Win/msconvert.exe a.raw",
    r"java -jar /opt/fp/MSFragger\ 4.4.jar params.txt",
    r"java -cp /opt/fp/MSBooster\ 1.4.14.jar:/opt/fp/batmass-io.jar mainsteps.MainClass",
    r"java -jar /opt/fp/M\S\Fragger-4.4.jar params.txt",
    r"dotnet /opt/maxquant/MaxQuantCmd\ 2.8.dll mqpar.xml",
    'java -jar "/opt/fp/MSFragger 4.4.jar" params.txt',
    "java -jar '/opt/fp/MSFragger 4.4.jar' params.txt",
    'dotnet "/opt/maxquant/MaxQuant v2.8/MaxQuantCmd.dll" mqpar.xml',
    r'java -jar "C:\opt\fp\MSFragger-4.4.jar" params.txt',
    r"java -jar C:\opt\fp\MSFragger-4.4.jar params.txt",
    r"java -jar \\fileserver\tools\fp\MSFragger-4.4.jar params.txt",
    r'wine "C:\ProteoWizard\msconvert.exe" a.raw',
    r"wine \\fileserver\tools\msconvert.exe a.raw",
])
@pytest.mark.parametrize("mode", ["auto", "interactive"])
def test_a_platform_step_tool_in_bash_is_refused_with_the_workflow_route(ws: Path, command: str, mode: str) -> None:
    d = decide("bash", {"commands": command}, {"approval_mode": mode}, workspace_root=str(ws))
    assert d.behavior == "deny", (command, mode, d)
    reason = getattr(d, "message", None) or getattr(d, "reason", "")
    assert "run_workflow" in reason and "find_tools" in reason, reason


@pytest.mark.parametrize("command", [
    "topfd -s 1 a.mzML",
    "java -Xmx4g -jar MSFragger.jar fragger.params a.mzML",
])
def test_a_platform_step_tool_is_also_refused_on_desktop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    d = decide("bash", {"commands": command}, {"approval_mode": "auto"}, workspace_root=str(tmp_path))
    assert d.behavior == "deny", (command, d)
    assert "run_workflow" in d.reason and "find_tools" in d.reason


@pytest.mark.parametrize("command", [
    "topfd -s 1 a.mzML",
    "env X=1 toppic db.fasta a.msalign",
    "java -Xmx4g -jar MSFragger.jar fragger.params a.mzML",
])
def test_a_platform_step_tool_in_terminal_open_is_refused(
    ws: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    d = decide(
        "terminal",
        {"action": "open", "command": command},
        {"approval_mode": "auto"},
        workspace_root=str(ws),
    )
    assert d.behavior == "deny", (command, d)
    assert "run_workflow" in d.reason and "find_tools" in d.reason

    async def _resolve(_adapter, _config):
        return SimpleNamespace(root=ws)

    monkeypatch.setattr(terminal, "_resolve_workspace", _resolve)
    tool = terminal.build_terminal_tools(SimpleNamespace(_workspace_root=str(ws)))[0]
    from topdown_agent.agent import goal

    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    out = asyncio.run(tool.coroutine(action="open", command=command, config={"configurable": {"thread_id": "t1"}}))
    body = json.loads(out)
    assert body["error_code"] == "PERMISSION_DENIED"
    assert "run_workflow" in body["message"] and "find_tools" in body["message"]


@pytest.mark.parametrize("command", [
    "which topfd",
    "comet -Pcomet.params data/a.mzML",
    "python3 script.py",
    "python sage_check.py",
    "ls topfd_out",
    "java -jar tools/msgfplus/MSGFPlus.jar -h",
    "java -Xmx4g -jar mytool.jar --note MSFragger",
    "java -version",
    "dotnet --info",
    "wine notepad.exe",
])
def test_non_builtin_tools_scripts_and_which_are_not_refused(ws: Path, command: str) -> None:
    d = decide("bash", {"commands": command}, {"approval_mode": "auto"}, workspace_root=str(ws))
    assert d.behavior != "deny", (command, d)
    if command.startswith(("which ", "comet ", "python", "ls ", "java -jar tools/msgfplus")):
        assert d.behavior == "allow", (command, d)


@pytest.mark.parametrize("command", [
    "java -cp /work/ionquant_analysis/helper.jar MyMain",
    "java -cp /work/ionquant_analysis/helper.jar:/work/msfragger_data/lib.jar MyMain",
    "java -cp /work/ionquant_analysis/classes MyMain",
    "java -jar /work/msfragger_data/helper.jar",
    "java --add-opens java.base/java.lang=ALL-UNNAMED -jar /work/msfragger_data/mytool.jar",
    "java -jar /work/a/mytool.jar ionquant.IonQuant",
    "CLASSPATH=/work/ionquant_analysis/helper.jar java MyMain",
    "dotnet /work/opair_analysis/helper.dll",
    "dotnet exec /work/maxquant_notes/helper.dll",
    "mono --gc=sgen /work/promex_test/helper.exe",
    "wine /work/msconvert_logs/viewer.exe",
    r"java -jar /work/msfragger\ data/helper.jar",
    'java -jar "/work/msfragger data/helper.jar"',
    r'java -jar "C:\work\msfragger_data\helper.jar"',
    r"java -jar \\fileserver\msfragger_data\helper.jar",
])
def test_directory_names_and_non_builtin_launcher_targets_are_not_refused(ws: Path, command: str) -> None:
    d = decide("bash", {"commands": command}, {"approval_mode": "auto"}, workspace_root=str(ws))
    assert d.behavior == "allow", (command, d)


def test_the_cpu_limit_note_sends_platform_tools_to_run_workflow() -> None:
    from topdown_agent.agent.tools.bash_ops import _cpu_limit_note

    note = _cpu_limit_note(600)
    assert "run_workflow" in note
    assert "in the same foreground command with `&` and `wait`" in note


def test_isoform_skill_requires_family_members_with_same_criteria() -> None:
    skill_path = (
        Path(__file__).resolve().parents[2]
        / "topdown_agent"
        / "skills"
        / "topdown-intact-mass-isoforms"
        / "SKILL.md"
    )
    text = skill_path.read_text(encoding="utf-8")
    assert "同家族成员" in text
    assert "同源基因" in text and "剪接体" in text
    assert "同判据定量" in text or "同一判据" in text
    assert "未检出" in text or "检不出" in text
