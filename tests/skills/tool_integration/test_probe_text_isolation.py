"""D-1055/D-1057: a drafted or finished manifest must not carry the probe's raw text (help.txt, tool.ini).

The window rule is the evaluation checker's (40 characters, at least 24 letters or digits inside; program names, option
names and INI item names removed from both sides). The receipts of register_toolpack and find_tools echo the manifest's
summary and parameter descriptions, so any overlap here reaches the parent thread.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

FIX = Path(__file__).resolve().parent / "fixtures"
INI = FIX / "DecoyDemo.ini"
HELP = FIX / "DecoyDemo.help.txt"
SCRIPTS = Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/scripts"
ENV = {"PATH": "/usr/bin:/bin", "PYTHONPATH": ""}
TILE, MIN_ALNUM = 40, 24


def _norm(text: str) -> str:
    text = re.sub(r"\\[nrt]", " ", text or "")
    return re.sub(r"\s+", " ", text.replace('\\"', '"')).strip()


def _fold(text: str, drop: set[str]) -> str:
    text = _norm(text)
    for d in sorted({x for x in drop if x}, key=len, reverse=True):
        text = re.sub(re.escape(d), " ", text, flags=re.I)
    text = re.sub(r"(?<![\w.])--?[A-Za-z][A-Za-z0-9_:.-]*", " ", text)
    text = re.sub(r'\bname="[^"]*"', " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _windows(text: str) -> set[str]:
    return {text[i:i + TILE] for i in range(max(0, len(text) - TILE + 1))
            if sum(ch.isalnum() for ch in text[i:i + TILE]) >= MIN_ALNUM}


_DROP = {"DecoyDemo", "decoy-demo", "/usr/bin/DecoyDemo"}


def _probe_tiles() -> set[str]:
    return _windows(_fold(INI.read_text() + "\n" + HELP.read_text(), _DROP))


def _run(script: str, ws: Path, *args: str) -> tuple[int, dict]:
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, env=ENV)
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else {}


def _echoed_texts(doc: dict) -> list[str]:
    return [str(doc.get("summary") or "")] + [str(p.get("description") or "") for p in doc.get("params") or ()]


def _probe_dir(ws: Path, name: str = "decoy-demo") -> Path:
    d = ws / ".msryzen" / "integrations" / name
    d.mkdir(parents=True)
    (d / "tool.ini").write_text(INI.read_text())
    (d / "help.txt").write_text(HELP.read_text())
    return d


def _pack(ws: Path, summary: str, desc: str, name: str = "decoy-demo", *, program: str = "/bin/true",
          label: str = "DecoyDemo") -> Path:
    pack = ws / ".msryzen" / "toolpacks" / name
    pack.mkdir(parents=True)
    doc = {
        "schema_version": 2, "name": name, "version": "1.0", "label": label, "summary": summary,
        "family": ["bottom-up"], "binary": {"program": program}, "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "in", "extensions": [".fasta"], "type": "file", "required": True}],
        "outputs": [{"pattern": "*.fasta", "type": "file"}],
        "params": [{"name": "decoy_string", "type": "str", "default": "DECOY_", "core": True, "description": desc}],
        "run": {"kind": "argv", "argv": {"param_style": "openms",
                                         "inputs": [{"role": "in", "extensions": [".fasta"], "required": True}],
                                         "output": {"flag": "-out", "name": "{stem}.fasta"}}},
    }
    (pack / "tool.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return pack


COPIED_SUMMARY = "Creates combined target+decoy sequence database from forward sequence database."
COPIED_DESC = "String combined with the accession to mark a decoy protein."
OWN_SUMMARY = "Appends reversed or shuffled decoy entries to a protein FASTA so FDR can be estimated downstream."
OWN_DESC = "Prefix put on each decoy accession; keep the default unless a search engine needs another marker."


def test_the_draft_carries_no_probe_text_in_summary_or_descriptions(tmp_path: Path) -> None:
    rc, env = _run("scaffold_manifest.py", tmp_path, "--openms-ini", str(INI), "--binary", "/usr/bin/DecoyDemo")
    assert rc == 0 and env["ok"], env
    doc = yaml.safe_load((tmp_path / ".msryzen/toolpacks/decoy-demo/tool.yaml").read_text())
    tiles = _probe_tiles()
    assert tiles, "the probe fixtures must produce tiles"
    hits = [t for t in _echoed_texts(doc) if _windows(_fold(t, _DROP)) & tiles]
    assert hits == []
    assert "TODO(subagent)" in doc["summary"]
    assert all("TODO(subagent)" in p["description"] for p in doc["params"])
    text = (tmp_path / ".msryzen/toolpacks/decoy-demo/tool.yaml").read_text()
    assert "Every field below is derived" not in text


def test_lint_rejects_probe_text_kept_in_the_manifest(tmp_path: Path) -> None:
    _probe_dir(tmp_path)
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 1 and not env["ok"] and env["error_code"] == "PROBE_TEXT_COPIED", env
    assert env["field"] == "summary"
    pack2 = tmp_path / ".msryzen/toolpacks/other"
    (tmp_path / ".msryzen/integrations/other").mkdir()
    (tmp_path / ".msryzen/integrations/other/help.txt").write_text(HELP.read_text())
    pack2.mkdir()
    doc = yaml.safe_load((pack / "tool.yaml").read_text())
    doc.update(name="other", summary=OWN_SUMMARY)
    doc["params"][0]["description"] = "Input FASTA file(s), each containing a database."
    (pack2 / "tool.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    rc2, env2 = _run("lint_pack.py", tmp_path, str(pack2))
    assert rc2 == 1 and env2["error_code"] == "PROBE_TEXT_COPIED" and env2["field"] == "params.decoy_string.description"


def test_lint_passes_a_rewritten_manifest(tmp_path: Path) -> None:
    _probe_dir(tmp_path)
    pack = _pack(tmp_path, OWN_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 0 and env["ok"], env
    assert env["data"]["probe_text_check"].startswith("checked")


def test_lint_rejects_an_unreplaced_placeholder(tmp_path: Path) -> None:
    _probe_dir(tmp_path)
    pack = _pack(tmp_path, "TODO(subagent): say in your own words what this tool does", OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 1 and env["error_code"] == "DRAFT_PLACEHOLDER_LEFT" and env["field"] == "summary", env
    pack2 = _pack(tmp_path, OWN_SUMMARY, "TODO(subagent): describe -decoy_string", name="decoy-two")
    rc2, env2 = _run("lint_pack.py", tmp_path, str(pack2))
    assert rc2 == 1 and env2["error_code"] == "DRAFT_PLACEHOLDER_LEFT"
    assert env2["field"] == "params.decoy_string.description"


def test_lint_warns_when_no_probe_files_exist(tmp_path: Path) -> None:
    pack = _pack(tmp_path, COPIED_SUMMARY, COPIED_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 0 and env["ok"], env
    assert env["data"]["probe_text_check"].startswith("skipped")
    assert "help.txt" in env["data"]["probe_text_check"]
    assert [w["code"] for w in env["data"]["warnings"]] == ["PROBE_FILES_NOT_FOUND"]
    assert "--probe-dir" in env["next"]


def test_lint_finds_a_probe_dir_named_after_the_program_not_the_pack(tmp_path: Path) -> None:
    _probe_dir(tmp_path, "DecoyDemo")
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC, program="/usr/bin/DecoyDemo")
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 1 and env["error_code"] == "PROBE_TEXT_COPIED" and env["field"] == "summary", env
    clean = _pack(tmp_path, OWN_SUMMARY, OWN_DESC, "decoy-clean", program="/usr/bin/DecoyDemo")
    rc2, env2 = _run("lint_pack.py", tmp_path, str(clean))
    assert rc2 == 0 and env2["data"]["probe_text_check"].startswith("checked")
    assert "PROBE_FILES_NOT_FOUND" not in [w["code"] for w in env2["data"]["warnings"]]


def test_lint_finds_a_probe_dir_through_probe_json_program(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, "run-1")
    (d / "probe.json").write_text(json.dumps({"program": "/opt/x/DecoyDemo"}))
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC, program="/usr/bin/DecoyDemo")
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 1 and env["error_code"] == "PROBE_TEXT_COPIED", env


def test_lint_probe_dir_option_overrides_the_search(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "help.txt").write_text(HELP.read_text())
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack), "--probe-dir", str(elsewhere))
    assert rc == 1 and env["error_code"] == "PROBE_TEXT_COPIED", env


def test_a_label_that_is_the_help_first_sentence_is_compared(tmp_path: Path) -> None:
    _probe_dir(tmp_path)
    first_sentence = HELP.read_text().splitlines()[0].split("-- ", 1)[1]
    pack = _pack(tmp_path, OWN_SUMMARY, OWN_DESC, label=first_sentence)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 1 and env["error_code"] == "PROBE_TEXT_COPIED" and env["field"] == "label", env


def test_the_error_names_the_total_and_the_first_fields(tmp_path: Path) -> None:
    _probe_dir(tmp_path)
    pack = _pack(tmp_path, COPIED_SUMMARY, "Input FASTA file(s), each containing a database.")
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    assert rc == 1 and env["error_code"] == "PROBE_TEXT_COPIED", env
    assert "2 error(s)" in env["next_step"]
    assert "summary" in env["next_step"] and "params.decoy_string.description" in env["next_step"]
    assert [e["field"] for e in env["data"]["errors"]] == ["summary", "params.decoy_string.description"]


def _outside_probe(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "help.txt").write_text(HELP.read_text())
    (outside / "tool.ini").write_text(INI.read_text())
    return outside


def _assert_probe_not_read(env: dict, rc: int) -> None:
    assert rc == 0 and env["ok"], env
    assert env["data"]["probe_text_check"].startswith("skipped")
    assert [w["code"] for w in env["data"]["warnings"]] == ["PROBE_FILES_NOT_FOUND"]


def test_a_symlinked_probe_directory_is_not_read(tmp_path: Path) -> None:
    outside = _outside_probe(tmp_path)
    integrations = tmp_path / ".msryzen" / "integrations"
    integrations.mkdir(parents=True)
    (integrations / "decoy-demo").symlink_to(outside, target_is_directory=True)
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    _assert_probe_not_read(env, rc)


def test_a_symlinked_probe_directory_found_by_program_name_is_not_read(tmp_path: Path) -> None:
    outside = _outside_probe(tmp_path)
    integrations = tmp_path / ".msryzen" / "integrations"
    integrations.mkdir(parents=True)
    (integrations / "DecoyDemo").symlink_to(outside, target_is_directory=True)
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC, program="/usr/bin/DecoyDemo")
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    _assert_probe_not_read(env, rc)


def test_symlinked_probe_files_are_not_read(tmp_path: Path) -> None:
    outside = _outside_probe(tmp_path)
    d = tmp_path / ".msryzen" / "integrations" / "decoy-demo"
    d.mkdir(parents=True)
    (d / "help.txt").symlink_to(outside / "help.txt")
    (d / "tool.ini").symlink_to(outside / "tool.ini")
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    _assert_probe_not_read(env, rc)


def test_a_symlinked_probe_json_does_not_select_a_directory(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, "run-1")
    target = tmp_path / "outside.json"
    target.write_text(json.dumps({"program": "/opt/x/DecoyDemo"}))
    (d / "probe.json").symlink_to(target)
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC, program="/usr/bin/DecoyDemo")
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    _assert_probe_not_read(env, rc)


def test_a_symlinked_integrations_root_is_not_read(tmp_path: Path) -> None:
    real = tmp_path / "elsewhere" / "integrations"
    (real / "decoy-demo").mkdir(parents=True)
    (real / "decoy-demo" / "help.txt").write_text(HELP.read_text())
    (tmp_path / ".msryzen").mkdir()
    (tmp_path / ".msryzen" / "integrations").symlink_to(real, target_is_directory=True)
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack))
    _assert_probe_not_read(env, rc)


def test_a_probe_dir_option_below_a_symlinked_parent_is_not_read(tmp_path: Path) -> None:
    real_parent = tmp_path / "real-parent"
    (real_parent / "probe").mkdir(parents=True)
    (real_parent / "probe" / "help.txt").write_text(HELP.read_text())
    (tmp_path / "link-parent").symlink_to(real_parent, target_is_directory=True)
    pack = _pack(tmp_path, COPIED_SUMMARY, OWN_DESC)
    rc, env = _run("lint_pack.py", tmp_path, str(pack), "--probe-dir", str(tmp_path / "link-parent" / "probe"))
    _assert_probe_not_read(env, rc)
