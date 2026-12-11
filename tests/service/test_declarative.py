"""A toolpack a customer brings must contain no executable file.

`hooks.py` is run by the registry at import time and again in the service
process on every draft preview, so a customer-supplied one is arbitrary code
executing before any gate exists to look at it. That is a property of the
delivery format, not of anyone's intent — which is why the declarative path
exists and why these tests are mostly about the ways a declaration could smuggle
behaviour back in.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.tool_dirs import tool_dir
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.service import checks, declarative, packs
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

PACK = tool_dir("decoy-database")

BASE = {
    "schema_version": 1,
    "name": "demo-decl",
    "version": "1.0",
    "default_binary": "/bin/true",
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


def _write(tmp_path: Path, data: dict, *, hooks: str | None = None) -> Path:
    tool_files = {"hooks.py": hooks} if hooks is not None else None
    return write_pack_from_legacy(tmp_path / "packs", data, tool_files=tool_files, fill_empty_params=False)


def _load(suite_dir: Path, *, origin: str = "user", strict: bool = False):
    specs = packs.load_suite(suite_dir, origin=origin, strict=strict)
    spec = next(iter(specs.values()))
    return spec.name, spec, tuple(n for n, p in spec.param_defs.items() if p.primary)


class TestTheRealPackShipsNoCode:
    def test_decoy_database_contains_no_python(self):
        assert PACK.is_dir()
        assert not list(PACK.rglob("*.py")), (
            "a customer-facing toolpack must ship no executable file")

    def test_its_callbacks_come_from_platform_code(self):
        spec = TOOL_SPECS["decoy-database"]
        assert spec.build_command.__module__.startswith("topdown_agent.service.executors.")


class TestLoading:
    def test_a_declaration_registers_without_hooks(self, tmp_path):
        name, spec, core = _load(_write(tmp_path, BASE))
        assert name == "demo-decl" and callable(spec.build_command)
        assert core == ("threads",)

    def test_declaring_both_hooks_and_command_is_refused(self, tmp_path):
        """Otherwise import order would decide which one actually runs."""
        d = _write(tmp_path, BASE, hooks="def build_command(*a): pass\n")
        with pytest.raises(ToolpackError, match="must not contain hooks.py"):
            _load(d)

    def test_declaring_neither_is_refused(self, tmp_path):
        data = {**BASE}
        data.pop("command")
        with pytest.raises(ToolpackError, match="hooks"):
            _load(_write(tmp_path, data))

    def test_an_unknown_check_id_fails_at_load(self, tmp_path):
        """A typo must not silently become 'no contract'."""
        data = {**BASE, "command": {**BASE["command"],
                                    "contract": {"checks": [{"id": "fasta.no_such_check"}]}}}
        with pytest.raises(ToolpackError, match="unknown contract check"):
            _load(_write(tmp_path, data))

    def test_an_unknown_param_style_fails_at_load(self, tmp_path):
        data = {**BASE, "command": {**BASE["command"], "param_style": "shell"}}
        with pytest.raises(ToolpackError, match="param_style"):
            _load(_write(tmp_path, data))

    def test_an_unsafe_flag_is_refused(self, tmp_path):
        data = {**BASE, "command": {**BASE["command"],
                "inputs": [{"role": "db", "flag": "-in; rm -rf /", "extensions": [".fasta"]}]}}
        with pytest.raises(ToolpackError, match="unsafe"):
            _load(_write(tmp_path, data))


class TestArgvIsAssembled:
    def _spec(self, tmp_path, data=None):
        _, spec, _ = _load(_write(tmp_path, data or BASE))
        return spec

    def test_a_false_bool_emits_nothing(self, tmp_path):
        """`-flag false` is a usage error for this family — exit 6 on OpenMS."""
        data = {**BASE, "params": BASE["params"] + [
            {"name": "only_decoy", "type": "bool", "default": False, "description": "x"}]}
        spec = self._spec(tmp_path, data)
        argv = spec.build_command({"binary_path": "/bin/true", "only_decoy": False},
                                  (Path("/tmp/x.fasta"),), Path("/tmp/o"))
        assert "-only_decoy" not in argv
        argv = spec.build_command({"binary_path": "/bin/true", "only_decoy": True},
                                  (Path("/tmp/x.fasta"),), Path("/tmp/o"))
        assert argv.count("-only_decoy") == 1
        assert "true" not in argv                      # switch, not a value

    def test_the_declaration_cannot_inject_a_shell(self, tmp_path):
        """argv is a list of typed pieces; nothing is ever a shell string."""
        spec = self._spec(tmp_path)
        argv = spec.build_command({"binary_path": "/bin/true"},
                                  (Path("/tmp/x.fasta"),), Path("/tmp/o"))
        assert all(isinstance(a, str) for a in argv)
        assert not any(c in " ".join(argv) for c in (";", "|", "&&", "`", "$("))

    def test_a_missing_required_slot_is_reported_by_role(self, tmp_path):
        spec = self._spec(tmp_path)
        with pytest.raises(Exception, match="database"):
            checks.validate_inputs(spec, (Path("/tmp/x.mzML"),), {})


class TestContract:

    @pytest.mark.parametrize("cid", sorted(declarative.CHECKS))
    def test_every_registered_check_is_callable(self, cid):
        assert callable(declarative.CHECKS[cid])


class TestSearchEngineContract:
    """The checks that separate "the run finished" from "the search worked".

    Every one of these was added because the weaker version passed something it
    should not have, on real data:

      table.has_data_rows          — Sage wrote a header and no rows when the
                                     spectra did not match the database, and
                                     `file.non_empty` accepted it.
      psm.identifications_at_fdr   — Sage then wrote 575 PSMs (313 target vs 262
                                     decoy, a ratio of 1.19 where pure noise is
                                     1.0) with ZERO targets under q=0.01, and
                                     every other check accepted it.
    """
    HEADER = "peptide\tproteins\tscannr\tlabel\tspectrum_q\tpeptide_q"

    def _tsv(self, tmp_path, *rows):
        f = tmp_path / "r.tsv"
        f.write_text("\n".join([self.HEADER, *rows]) + "\n")
        return f

    def test_header_only_is_rejected(self, tmp_path):
        f = self._tsv(tmp_path)
        msg = declarative.CHECKS["table.has_data_rows"](f, {"min": 1}, {})
        assert msg and "0 data row" in msg

    def test_a_missing_column_is_named(self, tmp_path):
        f = self._tsv(tmp_path, "PEPTIDE\tP1\t1\t1\t0.001\t0.001")
        msg = declarative.CHECKS["table.has_columns"](f, {"columns": ["hyperscore"]}, {})
        assert msg and "hyperscore" in msg

    def test_decoy_only_and_target_only_are_both_rejected(self, tmp_path):
        args = {"label_column": "label", "decoy_values": [-1]}
        chk = declarative.CHECKS["psm.target_decoy_both_present"]
        only_t = self._tsv(tmp_path, "PEP\tP\t1\t1\t0.001\t0.001")
        assert "no decoy hit" in (chk(only_t, args, {}) or "")
        d = tmp_path / "d"; d.mkdir()
        only_d = d / "r.tsv"
        only_d.write_text(self.HEADER + "\nPEP\tP\t1\t-1\t0.5\t0.5\n")
        assert "decoy hits only" in (chk(only_d, args, {}) or "")

    def test_a_q_value_outside_its_range_is_rejected(self, tmp_path):
        f = self._tsv(tmp_path, "PEP\tP\t1\t1\t1.4\t0.001")
        msg = declarative.CHECKS["table.values_in_range"](
            f, {"column": "spectrum_q", "min": 0.0, "max": 1.0}, {})
        assert msg and "outside" in msg

    def test_zero_identifications_at_fdr_is_rejected(self, tmp_path):
        """The one that every earlier check passes."""
        f = self._tsv(tmp_path,
                      "PEP1\tP\t1\t1\t0.9\t0.9",     # target, but far above 1%
                      "PEP2\tP\t2\t-1\t0.95\t0.95")  # decoy
        args = {"q_column": "spectrum_q", "threshold": 0.01,
                "label_column": "label", "decoy_values": [-1], "min": 1}
        # everything else is happy with this table
        assert declarative.CHECKS["table.has_data_rows"](f, {"min": 1}, {}) is None
        assert declarative.CHECKS["psm.target_decoy_both_present"](
            f, {"label_column": "label", "decoy_values": [-1]}, {}) is None
        assert declarative.CHECKS["table.values_in_range"](
            f, {"column": "spectrum_q", "min": 0.0, "max": 1.0}, {}) is None
        # and this one is not
        msg = declarative.CHECKS["psm.identifications_at_fdr"](f, args, {})
        assert msg and "0 target identification" in msg

    def test_decoys_are_not_counted_as_identifications(self, tmp_path):
        """A decoy under the threshold must not rescue the run."""
        f = self._tsv(tmp_path,
                      "PEP1\tP\t1\t-1\t0.001\t0.001",   # decoy passes q
                      "PEP2\tP\t2\t1\t0.9\t0.9")        # target does not
        msg = declarative.CHECKS["psm.identifications_at_fdr"](
            f, {"q_column": "spectrum_q", "threshold": 0.01,
                "label_column": "label", "decoy_values": [-1], "min": 1}, {})
        assert msg and "0 target identification" in msg

    def test_a_working_search_passes(self, tmp_path):
        f = self._tsv(tmp_path,
                      "PEP1\tP\t1\t1\t0.001\t0.001",
                      "PEP2\tP\t2\t-1\t0.8\t0.8")
        for cid, args in [
            ("table.has_data_rows", {"min": 1}),
            ("psm.target_decoy_both_present", {"label_column": "label", "decoy_values": [-1]}),
            ("table.values_in_range", {"column": "spectrum_q", "min": 0.0, "max": 1.0}),
            ("psm.identifications_at_fdr", {"q_column": "spectrum_q", "threshold": 0.01,
                                            "label_column": "label", "decoy_values": [-1]}),
        ]:
            assert declarative.CHECKS[cid](f, args, {}) is None, cid


class TestShapesComerExposed:
    """Four things a declaration could not say until Comet needed them.

    Comet was picked because it had never been integrated. Every gap below is
    one its real command line and real output forced, and each was found by the
    tool refusing to run or by a successful run looking like a failed one —
    not by reading its manual.
    """

    def _spec(self, tmp_path, data):
        _, spec, _ = _load(_write(tmp_path, data))
        return spec

    def test_a_flag_can_be_attached_to_its_value(self, tmp_path):
        """`comet -Pparams.txt`. Passed as two items, Comet treats the params
        file as a spectrum file and searches it."""
        data = {**BASE, "command": {**BASE["command"],
                "inputs": [{"role": "database", "flag": "-D", "attached": True,
                            "extensions": [".fasta"]}]}}
        argv = self._spec(tmp_path, data).build_command(
            {"binary_path": "/bin/true"}, (Path("/tmp/db.fasta"),), Path("/tmp/o"))
        assert f"-D{Path('/tmp/db.fasta')}" in argv
        assert "-D" not in argv

    def test_an_attached_slot_refuses_to_carry_several_paths(self, tmp_path):
        data = {**BASE, "command": {**BASE["command"],
                "inputs": [{"role": "database", "flag": "-D", "attached": True,
                            "multiple": True, "extensions": [".fasta"]}]}}
        spec = self._spec(tmp_path, data)
        with pytest.raises(Exception, match="attached"):
            spec.build_command({"binary_path": "/bin/true"},
                               (Path("/tmp/a.fasta"), Path("/tmp/b.fasta")), Path("/tmp/o"))

    def test_the_output_stem_can_come_from_a_named_slot(self, tmp_path):
        """Comet names its output after the SPECTRA file, but a search engine
        declares the database first because that is the order its config wants.
        Taking the first slot looked for `db.txt` while the run wrote
        `run.txt` — a missing output for a run that succeeded."""
        data = {**BASE,
                "supported_input_extensions": [".fasta", ".mzml"],
                "expected_output_patterns": ["*.txt"],
                "command": {"param_style": "gnu",
                            "inputs": [
                                {"role": "database", "extensions": [".fasta"], "config_only": True},
                                {"role": "spectra", "extensions": [".mzml"], "after_config": True},
                            ],
                            "config": {"format": "keyvalue", "filename": "p.txt",
                                       "fields": [{"key": "db", "from": "input:database"}]},
                            "output": {"flag": "-N", "attached": True,
                                       "stem_from": "spectra", "name": "{stem}.txt"}}}
        out = Path(tmp_path / "o")
        out.mkdir()
        argv = self._spec(tmp_path, data).build_command(
            {"binary_path": "/bin/true"},
            (Path("/tmp/db.fasta"), Path("/tmp/run.mzml")), out)
        assert f"-N{out / 'run.txt'}" in argv

    def test_the_tool_can_be_the_one_that_appends_the_suffix(self, tmp_path):
        """`-N<base>` takes a base name and Comet writes `<base>.txt`. The argv
        drops the suffix; the artifact we then look for keeps it."""
        data = {**BASE,
                "supported_input_extensions": [".mzml"],
                "expected_output_patterns": ["*.txt"],
                "command": {"param_style": "gnu",
                            "inputs": [{"role": "spectra", "extensions": [".mzml"]}],
                            "output": {"flag": "-N", "attached": True,
                                       "tool_appends_suffix": True, "name": "{stem}.txt"}}}
        out = Path(tmp_path / "o2")
        out.mkdir()
        argv = self._spec(tmp_path, data).build_command(
            {"binary_path": "/bin/true"}, (Path("/tmp/run.mzml"),), out)
        assert f"-N{out / 'run'}" in argv
        assert f"{out / 'run.txt'}" not in " ".join(argv)

    def test_a_two_part_extension_says_what_the_tool_appends(self, tmp_path):
        """`true` drops one suffix, which is wrong for `.pep.xml`.

        Measured with the real binary: `{stem}.pep.xml` + `true` handed Comet
        `-N<dir>/smoke.pep`, Comet appended its own `.pep.xml`, and the run
        exited 0 having written `smoke.pep.pep.xml` — while the artifact the
        declaration promised was nowhere. Naming the suffix fixes the base.
        """
        data = {**BASE,
                "supported_input_extensions": [".mzml"],
                "expected_output_patterns": ["*.pep.xml"],
                "command": {"param_style": "gnu",
                            "inputs": [{"role": "spectra", "extensions": [".mzml"]}],
                            "output": {"flag": "-N", "attached": True,
                                       "tool_appends_suffix": ".pep.xml",
                                       "name": "{stem}.pep.xml"}}}
        out = Path(tmp_path / "o3")
        out.mkdir()
        argv = self._spec(tmp_path, data).build_command(
            {"binary_path": "/bin/true"}, (Path("/tmp/smoke.mzml"),), out)
        assert f"-N{out / 'smoke'}" in argv
        assert f"-N{out / 'smoke.pep'}" not in argv

    def test_a_suffix_that_is_not_the_end_of_the_name_is_refused(self, tmp_path):
        """Otherwise the base is silently truncated by the wrong amount."""
        data = {**BASE,
                "supported_input_extensions": [".mzml"],
                "expected_output_patterns": ["*.pep.xml"],
                "command": {"param_style": "gnu",
                            "inputs": [{"role": "spectra", "extensions": [".mzml"]}],
                            "output": {"flag": "-N", "attached": True,
                                       "tool_appends_suffix": ".tsv",
                                       "name": "{stem}.pep.xml"}}}
        with pytest.raises(Exception, match="tool_appends_suffix"):
            self._spec(tmp_path, data).build_command(
                {"binary_path": "/bin/true"}, (Path("/tmp/smoke.mzml"),), tmp_path)


    def test_the_refusal_says_what_the_name_should_be(self, tmp_path):
        """pruk2026 PXD060431: the agent wrote name '{stem}.pep' for Comet's
        -N and kept getting 'is not the end of output.name'; the message now
        names the form to write."""
        data = {**BASE,
                "supported_input_extensions": [".mzml"],
                "expected_output_patterns": ["*.pep.xml"],
                "command": {"param_style": "gnu",
                            "inputs": [{"role": "spectra", "extensions": [".mzml"]}],
                            "output": {"flag": "-N", "attached": True,
                                       "tool_appends_suffix": ".pep.xml",
                                       "name": "{stem}.pep"}}}
        with pytest.raises(Exception, match=r"\{stem\}\.pep\.xml"):
            self._spec(tmp_path, data).build_command(
                {"binary_path": "/bin/true"}, (Path("/tmp/smoke.mzml"),), tmp_path)

class TestConfigTemplate:
    """Some tools validate their config for COMPLETENESS.

    Comet answers a partial params file with "Error - outdated params file",
    and it means missing entries, not a wrong version string. Writing only the
    declared fields produces a file it will not run at all.
    """

    TEMPLATE = ("# comet_version 2026.02\n"
                "database_name = /some/path/db.fasta\n"
                "decoy_search = 0                       # 0=no\n"
                "num_threads = 0\n"
                "[COMET_ENZYME_INFO]\n"
                "1.  Trypsin                1      KR          P\n")

    def _render(self, tmp_path, fields, template=TEMPLATE):
        pack = tmp_path / "pack"
        pack.mkdir(exist_ok=True)
        (pack / "t.params").write_text(template)
        out = tmp_path / "run"
        out.mkdir(exist_ok=True)
        cfg = {"format": "keyvalue", "filename": "comet.params",
               "template": "t.params", "fields": fields}
        return declarative.render_config(cfg, {}, {"n": 8}, out, pack)

    def test_it_overrides_in_place_and_keeps_everything_else(self, tmp_path):
        p = self._render(tmp_path, [{"key": "num_threads", "from": "param:n"}])
        text = p.read_text()
        assert "num_threads = 8" in text
        # the parts that make the file acceptable to the tool survive
        assert "# comet_version 2026.02" in text
        assert "[COMET_ENZYME_INFO]" in text
        assert "1.  Trypsin" in text
        # and an untouched entry keeps its own comment
        assert "decoy_search = 0                       # 0=no" in text

    def test_a_key_the_template_lacks_is_an_error_not_an_append(self, tmp_path):
        """Appending it would put the setting somewhere the tool does not read
        while the run reports success — and a key that vanished between
        versions is exactly how that happens."""
        with pytest.raises(declarative.DeclarationError, match="no line for"):
            self._render(tmp_path, [{"key": "not_in_template", "from": "const:1"}])

    def test_the_template_must_live_inside_the_pack(self, tmp_path):
        pack = tmp_path / "pack2"
        pack.mkdir()
        (tmp_path / "outside.params").write_text("a = 1\n")
        out = tmp_path / "run2"
        out.mkdir()
        cfg = {"format": "keyvalue", "filename": "x", "template": "../outside.params",
               "fields": []}
        with pytest.raises(declarative.DeclarationError, match="inside the toolpack"):
            declarative.render_config(cfg, {}, {}, out, pack)


class TestTablePreamble:
    """Comet writes its version, run name and database path on line 1 and the
    column names on line 2. Read without skipping, every column lookup fails
    with "no such column" — which reads as a format change, not an off-by-one.
    """

    TABLE = ("CometVersion 2026.02\tfull\t2026/09/09\t/db.fasta\n"
             "scan\tcharge\te-value\tplain_peptide\tprotein\n"
             "1\t2\t0.001\tPEPTIDE\tECA1\n"
             "2\t2\t0.5\tPEPTIDR\tDECOY_ECA2\n")

    @pytest.fixture
    def tsv(self, tmp_path):
        f = tmp_path / "c.txt"
        f.write_text(self.TABLE)
        return f

    def test_without_skipping_the_columns_are_not_found(self, tsv):
        msg = declarative.CHECKS["table.has_columns"](tsv, {"columns": ["scan"]}, {})
        assert msg and "scan" in msg

    def test_with_skip_lines_the_real_header_is_read(self, tsv):
        assert declarative.CHECKS["table.has_columns"](
            tsv, {"skip_lines": 1, "columns": ["scan", "e-value", "protein"]}, {}) is None
        assert declarative.CHECKS["table.has_data_rows"](
            tsv, {"skip_lines": 1, "min": 2}, {}) is None

    def test_decoys_marked_by_an_accession_prefix_are_seen(self, tsv):
        """Comet has no label column; it prefixes the accession."""
        assert declarative.CHECKS["psm.target_decoy_both_present"](
            tsv, {"skip_lines": 1, "protein_column": "protein",
                  "tag": "DECOY_", "position": "prefix"}, {}) is None


class TestEmptyFlagIsExplained:
    def test_an_empty_flag_says_to_omit_the_field(self, tmp_path):
        data = {**BASE, "command": {**BASE["command"],
                "inputs": [{"role": "db", "flag": "", "extensions": [".fasta"]}]}}
        with pytest.raises(ToolpackError, match="omits the `flag` field"):
            _load(_write(tmp_path, data))

    def test_omitting_the_flag_is_accepted(self, tmp_path):
        data = {**BASE, "command": {**BASE["command"],
                "inputs": [{"role": "db", "extensions": [".fasta"]}]}}
        _load(_write(tmp_path, data))
