"""The check program's third step: run a pack once on its own example.

Design §5.4 step 3 and §10.4: a pack that ships `example/example.yaml` is run
for real when it is checked, and one that does not is skipped rather than
failed. A failure has to come back as a reason a user can read, not as an
exception, because the check program reports it next to the tool.
"""
from __future__ import annotations

import fnmatch
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from topdown_agent.service import toolsandbox, user_packs
from topdown_agent.service.models import ToolResult
from topdown_agent.service.pack_check import SMOKE_SKIPPED, SmokeResult, smoke_run
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import BUILTIN_DIR as TOOLPACKS_DIR
from topdown_agent.service.toolpacks import load_workspace_pack
from tests.service._toolyaml import write_tool_yaml

DECOY = TOOL_SPECS["decoy-database"]
DECOY_EXAMPLE = TOOLPACKS_DIR / "decoy-database" / "example"

needs_decoy_database = pytest.mark.skipif(
    not Path("/usr/bin/DecoyDatabase").exists() or not toolsandbox.available(),
    reason="DecoyDatabase or bwrap is not installed on this host")


def _example(tmp_path: Path, example, files: dict[str, str] | None = None) -> Path:
    d = tmp_path / "example"
    d.mkdir()
    shutil.copy(DECOY_EXAMPLE / "input.fasta", d / "input.fasta")
    for name, text in (files or {}).items():
        (d / name).write_text(text)
    (d / "example.yaml").write_text(yaml.safe_dump(example))
    return d


@needs_decoy_database
async def test_the_decoy_database_example_passes(tmp_path):
    r = await smoke_run(DECOY, DECOY_EXAMPLE, service=ToolService(), work_root=tmp_path)
    assert r.ok, r.reasons
    assert r.output_files
    assert all(fnmatch.fnmatch(Path(f).name, "*_target_decoy.fasta") for f in r.output_files)


@pytest.mark.skipif(not Path("/opt/sage/sage").exists() or not toolsandbox.available(),
                    reason="Sage or bwrap is not installed on this host")
async def test_the_sage_example_passes(tmp_path, repo_tool_service):
    """223 spectra from PXD000001: enough for the pack's own contract (targets
    at 1% FDR and at least one decoy) and quick enough to run on every check."""
    r = await smoke_run(TOOL_SPECS["sage"], TOOLPACKS_DIR / "sage" / "example",
                        service=repo_tool_service, work_root=tmp_path)
    assert r.ok, r.reasons
    # C11: the products are what the manifest's `outputs` claim — results.json
    # is declared there too, where the old callback only returned the table.
    assert [Path(f).name for f in r.output_files] == ["results.json", "results.sage.tsv"]


async def test_no_example_yaml_is_skipped_not_failed(tmp_path):
    """And not passed either — `ok` is None, the third state.

    This assertion used to read `SmokeResult(True, ...)`: the run never
    happened and the result said it passed. D109 corrected that one layer
    downstream, in `user_packs.register`, which has reported `ok: None` for
    the skipped case ever since — while this function went on producing True,
    so the two layers disagreed about the same run. Anything else calling
    `smoke_run` directly got the wrong answer, and the only way to tell the
    states apart was to look for SMOKE_SKIPPED inside `reasons`, which is
    exactly the string-matching D109 set out to remove.
    """
    d = tmp_path / "example"
    d.mkdir()
    (d / "input.fasta").write_text(">a\nMKV\n")
    r = await smoke_run(DECOY, d, service=ToolService(), work_root=tmp_path)
    assert r == SmokeResult(None, (SMOKE_SKIPPED,), ())


async def test_skipped_is_tellable_from_passed_without_reading_the_reason(tmp_path):
    """The verdict alone has to carry it, because callers branch on the verdict.

    `not ok` is the shape that bites: None is falsy, so a caller written for two
    states refuses to register a pack for a run it never made. `register` had to
    be changed to `ok is False` for that reason. This guards the property that
    makes such a change possible at all — that the three states are distinct
    values, not one value plus a sentence to grep.
    """
    d = tmp_path / "example"
    d.mkdir()
    (d / "input.fasta").write_text(">a\nMKV\n")
    skipped = await smoke_run(DECOY, d, service=ToolService(), work_root=tmp_path)
    passed = await smoke_run(DECOY, DECOY_EXAMPLE, service=ToolService(), work_root=tmp_path)

    assert skipped.ok is None and passed.ok is True
    assert skipped.ok != passed.ok            # the whole point: not the same verdict
    assert not any(SMOKE_SKIPPED in r for r in passed.reasons)


async def test_a_bad_parameter_fails_with_a_reason(tmp_path):
    d = _example(tmp_path, {"inputs": ["input.fasta"],
                            "params": {"decoy_string_position": "middle"}})
    r = await smoke_run(DECOY, d, service=ToolService(), work_root=tmp_path)
    assert r.ok is False
    assert r.reasons and all(r.reasons)
    assert "decoy_string_position" in r.reasons[0]


@needs_decoy_database
async def test_a_run_that_fails_reports_its_error_code(tmp_path):
    """The run itself fails here, not the submission: the reason carries the
    runner's error code so the user can tell the two apart."""
    d = _example(tmp_path, {"inputs": ["header_only.fasta"]},
                 files={"header_only.fasta": ">only_a_header\n"})
    r = await smoke_run(DECOY, d, service=ToolService(), work_root=tmp_path)
    assert r.ok is False
    assert re.search(r"[A-Z][A-Z_]{4,}", r.reasons[0]), r.reasons


@pytest.mark.parametrize("example", [
    ["input.fasta"],                            # not a mapping
    {"inputs": ["../outside.fasta"]},           # leaves example/
])
async def test_a_malformed_example_fails_with_a_reason(tmp_path, example):
    (tmp_path / "outside.fasta").write_text(">a\nMKV\n")
    d = _example(tmp_path, example)
    r = await smoke_run(DECOY, d, service=ToolService(), work_root=tmp_path)
    assert r.ok is False and r.reasons and all(r.reasons)


# ── what the run actually touched (D79) ─────────────────────────────────────
#
# The case these come from: Kojak read no spectrum at all, wrote its results
# table holding only the header row, and passed — the run exited 0 and every
# required product existed, which was the whole of the rule. The pack below is
# that shape, reduced to a script that writes exactly what each test asks for.

needs_bwrap = pytest.mark.skipif(
    not toolsandbox.available(), reason="bubblewrap is not installed on this host")

HEADER_ONLY = "scan\tpeptide\tscore\n"
_EMIT = ("import sys\n"
         "from pathlib import Path\n"
         "out = Path(sys.argv[2])\n"
         "out.mkdir(parents=True, exist_ok=True)\n")


def _pack(ws: Path, *, writes: str, product: str = "hits.tsv", says: str = "",
          required: bool = True, binary: bool = False) -> Path:
    """A workspace pack whose script writes `writes` into `product` and, given
    `says`, prints that line the way a tool reports what it read."""
    d = ws / ".msryzen" / "toolpacks" / "hdr-demo"
    (d / "scripts").mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump({
        "schema_version": 1, "name": "hdr-demo", "version": "0.1",
        "label": "Header Demo", "summary": "writes what the test asks for",
        "family": ["utility"], "default_binary": "python3",
        "supported_input_extensions": [".tsv"],
        "expected_output_patterns": [product],
        "outputs": [{"pattern": product, "type": "file", "required": required}],
        "params": [{"name": "min_score", "type": "float", "default": 0.5,
                    "primary": True, "description": "minimum score"}],
        "adapter": {
            "kind": "steps",
            "inputs": {"tables": {"suffixes": [".tsv"]}},
            "steps": [{"args": ["binary", "script:scripts/emit.py",
                                "input:tables", "output_dir", "const:--min", "param:min_score"]}],
        },
    }, sort_keys=False))
    (d / "scripts" / "emit.py").write_text(
        _EMIT
        + (f"print({says!r})\n" if says else "")
        + (f"(out / {product!r}).write_bytes(b'scan\\tpeptide\\n\\x00\\x01')\n" if binary
           else f"(out / {product!r}).write_text({writes!r})\n"))
    (d / "example").mkdir()
    (d / "example" / "input.tsv").write_text("scan\tmz\n1\t500.1\n2\t600.2\n")
    (d / "example" / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["input.tsv"], "params": {}}))
    return d


async def _smoke(tmp_path: Path, monkeypatch, **kw) -> SmokeResult:
    """Register-time smoke of that pack: the path user_packs.register runs."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    pack = _pack(ws, **kw)
    spec = load_workspace_pack(ws, "hdr-demo")
    return await user_packs.smoke(spec, str(pack), ToolService())


@needs_bwrap
async def test_every_product_reports_its_rows_and_bytes(tmp_path, monkeypatch):
    r = await _smoke(tmp_path, monkeypatch, writes=HEADER_ONLY)
    assert r.facts["products"] == [{
        "file": "hits.tsv", "required": True,
        "bytes": len(HEADER_ONLY.encode()), "data_rows": 0,
    }]


@needs_bwrap
async def test_the_header_row_is_not_counted_as_data(tmp_path, monkeypatch):
    r = await _smoke(tmp_path, monkeypatch,
                     writes=HEADER_ONLY + "# a comment\n\n1\tPEPTIDE\t9\n")
    assert [p["data_rows"] for p in r.facts["products"]] == [1]


@needs_bwrap
async def test_a_product_that_is_no_text_table_is_reported_by_size_alone(tmp_path, monkeypatch):
    """Unparseable must not read as failed: an mzIdentML product has no rows to
    count, and saying so is the whole answer."""
    r = await _smoke(tmp_path, monkeypatch, writes="<MzIdentML/>\n", product="hits.mzid")
    [fact] = r.facts["products"]
    assert fact["data_rows"] is None and fact["not_counted"]
    assert fact["bytes"] == len("<MzIdentML/>\n")


@needs_bwrap
async def test_what_the_tool_says_it_processed_is_reported(tmp_path, monkeypatch):
    """Kojak's own line in shape: a full table, and nothing read to build it."""
    r = await _smoke(
        tmp_path, monkeypatch, writes=HEADER_ONLY + "1\tPEPTIDE\t9\n",
        says="0 spectra with sufficient data points (25 peaks) will be analyzed")
    assert r.facts["processed"] == [{"unit": "spectra", "count": 0}]


# ── and what that means for the verdict ─────────────────────────────────────


@needs_bwrap
async def test_a_required_product_holding_only_a_header_does_not_pass(tmp_path, monkeypatch):
    """The D79 case itself: exit 0, the required product written, nothing in it."""
    r = await _smoke(tmp_path, monkeypatch, writes=HEADER_ONLY)
    assert r.ok is False
    assert "hits.tsv" in r.reasons[0]


@needs_bwrap
async def test_a_required_product_with_data_passes(tmp_path, monkeypatch):
    r = await _smoke(tmp_path, monkeypatch, writes=HEADER_ONLY + "1\tPEPTIDE\t9\n")
    assert r.ok is True and r.reasons == ()


@needs_bwrap
async def test_only_a_required_product_decides(tmp_path, monkeypatch):
    """An optional product is optional: emptiness there says nothing about
    whether the run tested anything."""
    r = await _smoke(tmp_path, monkeypatch, writes=HEADER_ONLY, required=False)
    assert r.ok is True
    assert r.facts["products"][0]["data_rows"] == 0


@needs_bwrap
async def test_a_binary_product_skips_the_rule_and_says_why(tmp_path, monkeypatch):
    """Unparseable is not failed. The reason for skipping is in the facts, so
    "this was not checked" never hides behind a pass."""
    r = await _smoke(tmp_path, monkeypatch, writes="", binary=True)
    [fact] = r.facts["products"]
    assert r.ok is True
    assert fact["data_rows"] is None and fact["not_counted"] == "binary"


@needs_bwrap
async def test_countable_products_outrank_what_the_log_says(tmp_path, monkeypatch):
    """The products are evidence, a log line is a sentence. This reads logs
    without knowing any tool, so it cannot tell `0 scans skipped` from a real
    count — and must not let either overrule a table full of results."""
    r = await _smoke(
        tmp_path, monkeypatch, writes=HEADER_ONLY + "1\tPEPTIDE\t9\n",
        says="0 spectra with sufficient data points (25 peaks) will be analyzed")
    assert r.ok is True
    assert r.facts["processed"] == [{"unit": "spectra", "count": 0}]


@needs_bwrap
async def test_a_reported_count_of_zero_decides_when_nothing_can_be_counted(
        tmp_path, monkeypatch):
    """Kojak's shape: the required product is not a table this can read, so the
    tool's own count is the only evidence there is."""
    r = await _smoke(tmp_path, monkeypatch, writes="<MzIdentML/>\n", product="hits.mzid",
                     says="0 spectra with sufficient data points will be analyzed")
    assert r.ok is False
    assert "spectra" in r.reasons[0]


@needs_bwrap
async def test_the_original_case_is_still_caught_after_txt_left_the_table_list(
        tmp_path, monkeypatch):
    """Kojak's own shape, once `.txt` stopped being read as a table: the required
    product is a `.txt` nobody can count, so the only evidence left is the tool's
    line saying it analysed no spectrum — and it still does not pass."""
    r = await _smoke(
        tmp_path, monkeypatch, writes=HEADER_ONLY, product="hits.txt",
        says="0 spectra with sufficient data points (25 peaks) will be analyzed")
    assert r.ok is False
    assert "spectra" in r.reasons[0]
    assert r.facts["products"][0]["data_rows"] is None


@needs_bwrap
async def test_a_single_line_txt_product_is_not_read_as_an_empty_table(tmp_path, monkeypatch):
    """`.txt` promises nothing about being a table. Counting it would read the
    one line as a header and fail the run for its file extension."""
    r = await _smoke(tmp_path, monkeypatch, writes="done: 42 features\n", product="hits.txt")
    [fact] = r.facts["products"]
    assert r.ok is True
    assert fact["data_rows"] is None and "not a text table" in fact["not_counted"]


@needs_bwrap
async def test_a_run_that_reports_reading_its_input_passes(tmp_path, monkeypatch):
    r = await _smoke(tmp_path, monkeypatch, writes=HEADER_ONLY + "1\tPEPTIDE\t9\n",
                     says="2 spectra will be analyzed")
    assert r.ok is True
    assert r.facts["processed"] == [{"unit": "spectra", "count": 2}]


# ── how the register layer reads a verdict (not how smoke_run forms one) ─────


async def test_register_reads_a_skipped_verdict_as_registered_not_refused(
        tmp_path, monkeypatch):
    """Two regressions that nothing else catches — measured, not assumed.

    `register` only reaches `smoke()` when `inspect` saw `example/example.yaml`,
    and a pack that has one normally yields True or False. The `None` verdict
    arrives here only when the example goes missing between those two steps, a
    race no other test stages. Manufacturing it is what revealed that both
    guards for this branch were missing: reverting `ok is False` to `not ok`,
    and pinning `ran` to True, each left all 65 tests green.

    `not ok` is the expensive one. None is falsy, so the loose test refuses to
    register a pack on the strength of a run it never made — the pack is
    rejected for a failure that did not happen.
    """
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    pack = _pack(ws, writes="scan\tpeptide\n1\tPEPTIDE\n")

    # Takes the snapshot callback and never calls it: no run happened, so there
    # is no copy whose bytes a verdict could be about. That is the shape the
    # real `smoke` has on this branch too.
    async def _never_ran(spec, path, service, on_snapshot=None):
        return SmokeResult(None, (SMOKE_SKIPPED,))

    monkeypatch.setattr(user_packs, "smoke", _never_ran)

    from topdown_agent.service import registry
    reg = await user_packs.register(str(pack), registry.default_locator,
                                    run_example=True, service=ToolService())

    assert reg.outcome == "registered"      # `not ok` here would say smoke_failed
    assert reg.smoke["ran"] is False        # a hardcoded True would claim it ran
    assert reg.smoke["ok"] is None          # and the verdict stays "no verdict"


class _StubSmokeService:
    """Minimal service stub that writes one non-empty TSV product without running external tools."""

    def __init__(
        self,
        *,
        status: str = "completed",
        error_code: str | None = None,
        error_message: str | None = None,
        log_tail_template: str | None = None,
    ) -> None:
        self._status = status
        self._error_code = error_code
        self._error_message = error_message
        self._log_tail_template = log_tail_template
        self.last_params: dict | None = None

    async def submit(self, tool_name, input_specs, output_dir, params, **_kw):
        self.last_params = dict(params)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "hits.tsv"
        out_file.write_text("scan\tpeptide\n1\tPEPTIDE\n", encoding="utf-8")
        log_tail = (
            self._log_tail_template.format(**params)
            if self._log_tail_template is not None
            else None
        )
        res = ToolResult(
            tool=tool_name,
            run_id="stub-run-1",
            output_dir=str(out_dir),
            status=self._status,
            exit_code=0 if self._status == "completed" else 1,
            duration_seconds=0.01,
            output_files=(str(out_file),) if self._status == "completed" else (),
            error_code=self._error_code,
            error_message=self._error_message,
            log_tail=log_tail,
            params_used=dict(params),
            started_at="t0",
            finished_at="t1",
        )

        async def _wait():
            return res

        return SimpleNamespace(wait=_wait)


def _stub_spec(name: str = "demo") -> SimpleNamespace:
    return SimpleNamespace(name=name, outputs=(), expected_output_patterns=("*.tsv",))


def _tsv_example_dir(tmp_path: Path, example_doc: dict, extra_files: dict[str, str] | None = None) -> Path:
    d = tmp_path / "example"
    d.mkdir()
    (d / "in.tsv").write_text("scan\tmz\n1\t500.1\n", encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        target = d / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (d / "example.yaml").write_text(yaml.safe_dump(example_doc, sort_keys=False), encoding="utf-8")
    return d


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@pytest.mark.parametrize(
    ("bad_input", "expected_resolved"),
    [
        ("example/in.tsv", "example/example/in.tsv"),
        ("data/in.tsv", "example/data/in.tsv"),
    ],
)
async def test_smoke_run_missing_input_reports_example_path_base_before_submit(
    tmp_path: Path, bad_input: str, expected_resolved: str
) -> None:
    d = _tsv_example_dir(tmp_path, {"inputs": [bad_input], "params": {}})
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is False
    assert r.reasons and not _CJK_RE.search(r.reasons[0]), r.reasons
    assert "relative to" in r.reasons[0].lower() and "example/" in r.reasons[0]
    assert "copy" in r.reasons[0].lower()
    assert expected_resolved in r.reasons[0]


async def test_smoke_run_outside_input_explains_base_and_copy_fix(tmp_path: Path) -> None:
    d = _tsv_example_dir(tmp_path, {"inputs": ["../../../../data/X.mzML"], "params": {}})
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is False
    assert r.reasons and not _CJK_RE.search(r.reasons[0]), r.reasons
    assert "../../../../data/X.mzML" in r.reasons[0]
    assert "example/" in r.reasons[0]
    assert "copy" in r.reasons[0].lower()
    assert "X.mzML" in r.reasons[0]
    assert str(tmp_path) not in r.reasons[0]


async def test_smoke_run_invalid_yaml_returns_english_example_structure(tmp_path: Path) -> None:
    d = tmp_path / "example"
    d.mkdir()
    (d / "example.yaml").write_text("inputs: [unclosed\n", encoding="utf-8")
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is False
    assert r.reasons and not _CJK_RE.search(r.reasons[0]), r.reasons
    assert "inputs: [in.tsv]" in r.reasons[0] and "params: {...}" in r.reasons[0]


async def test_smoke_run_missing_fasta_with_real_service_fails_before_probe_path(tmp_path: Path) -> None:
    d = _example(tmp_path, {"inputs": ["example/input.fasta"], "params": {}})
    r = await smoke_run(DECOY, d, service=ToolService(), work_root=tmp_path)
    assert r.ok is False
    assert r.reasons and not _CJK_RE.search(r.reasons[0]), r.reasons
    assert "relative to" in r.reasons[0].lower()
    assert "example/example/input.fasta" in r.reasons[0]


async def test_smoke_run_valid_example_input_keeps_passing_behavior(tmp_path: Path) -> None:
    d = _tsv_example_dir(tmp_path, {"inputs": ["in.tsv"], "params": {}})
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is True
    assert r.reasons == ()


def _has_inputs_slot_hint(reasons: tuple[str, ...], *, fragment: str) -> bool:
    return any(
        not _CJK_RE.search(msg)
        and "declare it as an input" in msg.lower()
        and "config_only" in msg
        and "from: input:" in msg
        and "sandbox" in msg.lower()
        and fragment in msg
        for msg in reasons
    )


@pytest.mark.parametrize(
    ("param_val", "expected_fragment"),
    [
        ("data/missing.fasta", "missing.fasta"),
        ("missing.fasta", "missing.fasta"),
        ("example/db.fasta", "db.fasta"),
        ("../outside.fasta", "outside.fasta"),
        ("db.fasta", "db.fasta"),
    ],
)
async def test_smoke_run_params_file_path_warns_to_use_inputs_slot_without_changing_verdict(
    tmp_path: Path, param_val: str, expected_fragment: str
) -> None:
    (tmp_path / "outside.fasta").write_text(">p\nMKT\n", encoding="utf-8")
    d = _tsv_example_dir(
        tmp_path,
        {"inputs": ["in.tsv"], "params": {"database": param_val}},
        extra_files={"db.fasta": ">p\nMKT\n"},
    )
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is True
    assert _has_inputs_slot_hint(r.reasons, fragment=expected_fragment), r.reasons


async def test_smoke_run_params_missing_abs_path_appends_hint_on_failure(tmp_path: Path) -> None:
    d_fail = _tsv_example_dir(
        tmp_path,
        {"inputs": ["in.tsv"], "params": {"database": "/some/path/db.fasta"}},
    )
    r_fail = await smoke_run(
        _stub_spec(),
        d_fail,
        service=_StubSmokeService(status="failed", error_code="NON_ZERO_EXIT", error_message="cannot read db"),
        work_root=tmp_path,
    )
    assert r_fail.ok is False
    assert "cannot read db" in r_fail.reasons[0]
    assert _has_inputs_slot_hint(r_fail.reasons, fragment="db.fasta"), r_fail.reasons


@pytest.mark.parametrize(
    ("param_file", "tail_tmpl"),
    [
        ("x.fasta", 'Error (3) - cannot read FASTA file "{database_name}".'),
        ("refdb", 'Error (3) - cannot read FASTA file "{database_name}".'),
        ("refdb", 'Error: No such file or directory: "{database_name}".'),
    ],
)
async def test_smoke_run_unreadable_rewritten_probe_param_attaches_inputs_slot_hint(
    tmp_path: Path, param_file: str, tail_tmpl: str
) -> None:
    d = _tsv_example_dir(
        tmp_path,
        {"inputs": ["in.tsv"], "params": {"database_name": param_file}},
        extra_files={param_file: ">p\nMKT\n"},
    )
    svc = _StubSmokeService(
        status="failed",
        error_code="NON_ZERO_EXIT",
        error_message="tool failed with exit code 1",
        log_tail_template=tail_tmpl,
    )
    r = await smoke_run(_stub_spec(), d, service=svc, work_root=tmp_path)
    assert r.ok is False
    assert svc.last_params is not None
    assert Path(svc.last_params["database_name"]).name == param_file
    assert svc.last_params["database_name"] != param_file
    hints = [m for m in r.reasons if "declare it as an input" in m.lower()]
    assert len(hints) == 1, r.reasons
    assert _has_inputs_slot_hint(r.reasons, fragment=param_file), r.reasons
    assert "database_name" in hints[0]


async def test_smoke_run_extensionless_probe_param_with_unrelated_failure_emits_no_hint(tmp_path: Path) -> None:
    d = _tsv_example_dir(
        tmp_path,
        {"inputs": ["in.tsv"], "params": {"database_name": "refdb"}},
        extra_files={"refdb": ">p\nMKT\n"},
    )
    svc = _StubSmokeService(
        status="failed",
        error_code="NON_ZERO_EXIT",
        error_message="invalid enzyme number 99",
        log_tail_template="fatal: invalid enzyme number 99",
    )
    r = await smoke_run(_stub_spec(), d, service=svc, work_root=tmp_path)
    assert r.ok is False
    assert not any("declare it as an input" in m.lower() for m in r.reasons), r.reasons


async def test_smoke_run_params_plain_scalars_emit_no_hint(tmp_path: Path) -> None:
    d = _tsv_example_dir(
        tmp_path,
        {
            "inputs": ["in.tsv"],
            "params": {"mode": "FDR", "threads": 4, "decoy": True},
        },
    )
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is True
    assert r.reasons == ()


# ── L2b-F30 follow-ups ─────────────────────────────────────────────────────


@pytest.mark.parametrize("val", ["1/2", "target/decoy", "http://host/db", "./"])
async def test_smoke_run_non_path_slash_values_emit_no_hint(tmp_path: Path, val: str) -> None:
    d = _tsv_example_dir(tmp_path, {"inputs": ["in.tsv"], "params": {"mode": val}})
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert r.ok is True
    assert r.reasons == (), r.reasons


async def test_smoke_run_slash_value_naming_an_example_file_still_hints(tmp_path: Path) -> None:
    d = _tsv_example_dir(
        tmp_path, {"inputs": ["in.tsv"], "params": {"database": "dbs/ref"}},
        extra_files={"dbs/ref": ">p\nMKT\n"},
    )
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert _has_inputs_slot_hint(r.reasons, fragment="ref"), r.reasons


async def test_smoke_run_missing_absolute_param_inside_example_is_not_called_outside(tmp_path: Path) -> None:
    d = _tsv_example_dir(tmp_path, {"inputs": ["in.tsv"], "params": {}})
    missing = (d.resolve() / "missing.fasta").as_posix()
    (d / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["in.tsv"], "params": {"database": missing}}), encoding="utf-8")
    r = await smoke_run(_stub_spec(), d, service=_StubSmokeService(), work_root=tmp_path)
    assert _has_inputs_slot_hint(r.reasons, fragment="missing.fasta"), r.reasons
    assert not any("outside example/" in m for m in r.reasons), r.reasons


@pytest.mark.parametrize(
    "tail",
    ["can't read FASTA file \"{database_name}\"", "can't open \"{database_name}\"",
     "Couldn't open {database_name}", "can not read {database_name}"],
)
async def test_smoke_run_unreadable_regex_covers_contractions(tmp_path: Path, tail: str) -> None:
    d = _tsv_example_dir(
        tmp_path, {"inputs": ["in.tsv"], "params": {"database_name": "refdb"}},
        extra_files={"refdb": ">p\nMKT\n"},
    )
    svc = _StubSmokeService(
        status="failed", error_code="NON_ZERO_EXIT", error_message="tool failed", log_tail_template=tail)
    r = await smoke_run(_stub_spec(), d, service=svc, work_root=tmp_path)
    assert any("declare it as an input" in m.lower() for m in r.reasons), r.reasons


async def test_smoke_run_failure_reasons_are_english(tmp_path: Path) -> None:
    d = _tsv_example_dir(tmp_path, {"inputs": ["in.tsv"], "params": {}})
    svc = _StubSmokeService(status="failed", error_code="NON_ZERO_EXIT", error_message=None, log_tail_template="boom")
    r = await smoke_run(_stub_spec(), d, service=svc, work_root=tmp_path)
    assert r.ok is False and r.reasons
    assert not any(_CJK_RE.search(m) for m in r.reasons), r.reasons
    assert "NON_ZERO_EXIT" in r.reasons[0]


async def test_smoke_run_submit_validation_error_reason_is_english(tmp_path: Path) -> None:
    from topdown_agent.service.models import ValidationError

    class _Bad:
        async def submit(self, *a, **k):
            raise ValidationError("bad input")

    d = _tsv_example_dir(tmp_path, {"inputs": ["in.tsv"], "params": {}})
    r = await smoke_run(_stub_spec(), d, service=_Bad(), work_root=tmp_path)
    assert r.ok is False and not _CJK_RE.search(r.reasons[0]), r.reasons


def test_nothing_was_tested_reasons_are_english() -> None:
    from topdown_agent.service.pack_check import _nothing_was_tested

    header = _nothing_was_tested({"products": [{"file": "hits.tsv", "required": True, "data_rows": 0}]})
    zero = _nothing_was_tested({"processed": [{"unit": "scans", "count": 0}]})
    assert header and zero
    assert "hits.tsv" in header[0] and "scans" in zero[0]
    assert not any(_CJK_RE.search(m) for m in (*header, *zero))
