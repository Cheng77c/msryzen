"""Registration checks a declaration against the carrier that will run it.

"It passed installation validation" has to mean "this tool can run". Two packs
once passed it and neither could: one declared a config key its own template
spells differently (the renderer says so, but only on the first real run —
which happens at the customer), the other declared JVM options without saying
how a param becomes argv, and was then told by its author that the platform
could not express the form it needed. Both are name contracts, and both are
answerable the moment the pack is registered.
"""
from __future__ import annotations


from pathlib import Path

import pytest
import yaml

from tests import _trust_doubles
from tests._links import symlink_or_skip
from topdown_agent.service import declarative, registry, user_packs
from tests.service._toolyaml import write_tool_yaml

PACK = {
    "schema_version": 1,
    "name": "carrier-demo",
    "version": "0.1",
    "label": "Carrier Demo",
    "summary": "a declarative pack for the registration gate",
    "family": ["utility"],
    "default_binary": _trust_doubles.STAND_IN,
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "gnu",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)


def _pack(tmp_path: Path, command: dict, *, params: list | None = None,
          files: dict[str, str] | None = None) -> Path:
    d = tmp_path / "picked" / "carrier-demo"
    d.mkdir(parents=True)
    data = {**PACK, "command": command}
    if params is not None:
        data["params"] = params
    write_tool_yaml(d, yaml.safe_dump(data, sort_keys=False))
    for rel, text in (files or {}).items():
        (d / rel).write_text(text)
    return d


def _errors(d: Path) -> list[str]:
    found = user_packs.inspect(str(d), registry.default_locator)
    return list(found.report["errors"])


# ── D90: a flag whose value has to be joined on ─────────────────────────────


HEAP = [{"name": "heap", "type": "str", "default": "8G", "primary": True,
         "description": "maximum heap size"}]


def test_a_jvm_style_flag_is_refused_whatever_the_param_style_says(tmp_path: Path) -> None:
    """Measured against `-Xmx` + `8G`: openms and gnu give `['-Xmx', '8G']`,
    equals gives `['-Xmx=8G']`, and the JVM rejects both — so declaring a style
    silences nothing and the refusal cannot depend on one (D91). Refusing only
    the silent case would teach the author to write `equals` and stay broken."""
    declared = _pack(tmp_path / "declared",
                     {**PACK["command"], "param_style": "equals",
                      "param_flags": {"heap": "-Xmx"}}, params=HEAP)
    silent_command = PACK["command"].copy()
    silent_command.pop("param_style")
    silent = _pack(tmp_path / "silent",
                   {**silent_command, "param_flags": {"heap": "-Xmx"}}, params=HEAP)

    for d in (declared, silent):
        [problem] = [e for e in _errors(d) if "-Xmx" in e]
        assert "steps" in problem, "the answer is the other carrier, not another style"
        for spelling in ("openms", "gnu", "equals"):
            assert spelling in problem


def test_a_bare_system_property_flag_is_refused_for_the_same_reason(tmp_path: Path) -> None:
    """A bare `-D` takes its key joined straight on; equals would write
    `-D=sun.jnu.encoding=UTF-8`."""
    d = _pack(tmp_path, {**PACK["command"], "param_flags": {"prop": "-D"}},
              params=[{"name": "prop", "type": "str", "default": "k=v", "primary": True,
                       "description": "a system property"}])
    [problem] = [e for e in _errors(d) if e.startswith("参数 -D ")]
    assert "steps" in problem


def test_a_flag_that_a_style_can_write_is_not_refused(tmp_path: Path) -> None:
    """The guard against over-refusing: `-Dsun.jnu.encoding` under the equals
    style renders `-Dsun.jnu.encoding=UTF-8`, which is what the JVM wants, and
    `-XX:+UseG1GC` is a bool — a bare switch every style writes correctly.
    Refusing these would block packs that run."""
    prop = _pack(tmp_path / "prop",
                 {**PACK["command"], "param_style": "equals",
                  "param_flags": {"prop": "-Dsun.jnu.encoding"}},
                 params=[{"name": "prop", "type": "str", "default": "UTF-8", "primary": True,
                          "description": "a system property"}])
    switch = _pack(tmp_path / "switch",
                   {**PACK["command"], "param_flags": {"g1": "-XX:+UseG1GC"}},
                   params=[{"name": "g1", "type": "bool", "default": False, "primary": True,
                            "description": "use the G1 collector"}])

    assert _errors(prop) == []
    assert _errors(switch) == []


def test_ordinary_flags_without_a_param_style_are_left_alone(tmp_path: Path) -> None:
    """Omitting param_style is normal and means gnu; only a flag that cannot be
    written that way is a problem."""
    command = PACK["command"].copy()
    command.pop("param_style")
    d = _pack(tmp_path, {**command, "param_flags": {"threads": "--threads"}})
    assert _errors(d) == []


def test_the_equals_style_writes_the_value_onto_the_flag(tmp_path: Path) -> None:
    """The form once reported as inexpressible. It is in PARAM_STYLES and in
    the card; what the pack that "could not use it" never did was declare it."""
    from topdown_agent.service.executors import argv

    cmd = {**PACK["command"], "param_style": "equals",
           "param_flags": {"config": "--config"}}
    build = argv.callbacks(tmp_path / "manifest.yaml", "carrier-demo", cmd)["build_command"]
    out = build({"binary_path": "/bin/true", "config": "/w/run.ini"},
                (Path("/w/db.fasta"),), tmp_path)
    assert "--config=/w/run.ini" in out


# ── D83: a config key the template does not carry ───────────────────────────

TEMPLATE = "# generated by the tool\nmax_miscleavages = 2\nthreads = 1\n"
CONFIG = {"filename": "run.conf", "format": "keyvalue", "template": "template.conf"}


def test_a_config_key_the_template_lacks_is_refused_at_registration(tmp_path: Path) -> None:
    """`missed` against `mis`: one letter, and the pack installed cleanly."""
    d = _pack(tmp_path, {**PACK["command"],
                         "config": {**CONFIG, "fields": [
                             {"key": "max_missed_cleavages", "from": "param:threads"}]}},
              files={"template.conf": TEMPLATE})

    [problem] = [e for e in _errors(d) if "max_missed_cleavages" in e]
    assert "模板" in problem


def test_that_is_the_same_judgement_the_renderer_makes_on_the_first_run(tmp_path: Path) -> None:
    """The check is not a new rule — it is the renderer's rule, asked earlier."""
    d = _pack(tmp_path, {**PACK["command"],
                         "config": {**CONFIG, "fields": [
                             {"key": "max_missed_cleavages", "from": "param:threads"}]}},
              files={"template.conf": TEMPLATE})
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(declarative.DeclarationError, match="max_missed_cleavages"):
        declarative.render_config(
            {**CONFIG, "fields": [{"key": "max_missed_cleavages", "from": "param:threads"}]},
            {}, {"threads": 2}, out, d)


def test_keys_the_template_carries_pass(tmp_path: Path) -> None:
    d = _pack(tmp_path, {**PACK["command"],
                         "config": {**CONFIG, "fields": [
                             {"key": "max_miscleavages", "from": "param:threads"}]}},
              files={"template.conf": TEMPLATE})
    assert _errors(d) == []


# ── D87: where a build tree belongs ─────────────────────────────────────────
#
# A tool that ships only source (Kojak) violates both packaging rules the
# moment its dependencies are built inside the pack: `.so` version links are
# what a C build leaves behind, and third-party sources carry their own .py.
# Neither rule was wrong; neither said where the build tree should go, so the
# pack looked impossible to make.


def test_the_symlink_rule_says_where_dependencies_belong(tmp_path: Path) -> None:
    d = _pack(tmp_path, PACK["command"])
    (d / "deps").mkdir()
    symlink_or_skip(d / "deps" / "libmstoolkit.so.2", "libmstoolkit.so.2.1")

    [problem] = [e for e in _errors(d) if "符号链接" in e]
    assert "analysis/build-" in problem and "只放最终可执行文件" in problem


def test_the_python_rule_says_where_dependencies_belong(tmp_path: Path) -> None:
    d = _pack(tmp_path, PACK["command"])
    (d / "deps" / "expat-2.2.9" / "tests").mkdir(parents=True)
    (d / "deps" / "expat-2.2.9" / "tests" / "udiffer.py").write_text("# upstream\n")

    [problem] = [e for e in _errors(d) if "scripts/" in e]
    assert "analysis/build-" in problem and "构建依赖" in problem


def test_both_rules_still_refuse(tmp_path: Path) -> None:
    """The guidance is added to the refusal, not instead of it: a link still
    brings something into the pack that nobody reviewed."""
    d = _pack(tmp_path, PACK["command"])
    symlink_or_skip(d / "outside", "/etc/hostname")
    (d / "helper.py").write_text("# not under scripts/\n")

    found = user_packs.inspect(str(d), registry.default_locator)
    assert found.report["ok"] is False
    assert len(found.report["errors"]) == 2 and len(found.errors_en) == 2


def test_a_template_that_is_not_in_the_pack_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, {**PACK["command"],
                         "config": {**CONFIG, "fields": [
                             {"key": "threads", "from": "param:threads"}]}})
    assert [e for e in _errors(d) if "template.conf" in e]
