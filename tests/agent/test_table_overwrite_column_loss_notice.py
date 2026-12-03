"""Regression tests for deterministic non-blocking column-loss notices on delimited table overwrites."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import ToolMessage

from topdown_agent.agent import tool_result_storage
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tool_result import Outcome, outcome
from topdown_agent.agent.tools import bash_ops
from topdown_agent.agent.tools.bash_ops import build_bash_tools, run_sandboxed
from topdown_agent.agent.tools.file_ops import build_file_tools

_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "data" / "table_overwrite_g6ro"


@pytest.fixture
def desktop_exec(monkeypatch):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setattr(
        bash_ops,
        "check_sandbox",
        lambda: (_ for _ in ()).throw(AssertionError("desktop profile must not invoke bwrap")),
    )


async def _file_tools(workspace: Path, file_workspace) -> dict:
    adapter = AgentAdapter(Mock(), Mock(), workspace)
    config = await file_workspace(adapter)
    return {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}


def _bash_tool(workspace: Path):
    tools = {t.name: t for t in build_bash_tools(AgentAdapter(Mock(), Mock(), workspace))}
    return tools["bash"]


async def test_bash_script_overwrite_drops_columns_like_g6ro_audit(tmp_path: Path, desktop_exec) -> None:
    """Reproduce the runCases7 g6_ro failure mode: overwriting a 19-col audit TSV with 14 cols."""
    results_dir = tmp_path / "results"
    analysis_dir = tmp_path / "analysis"
    results_dir.mkdir()
    analysis_dir.mkdir()

    audit_tsv = results_dir / "input-audit.tsv"
    shutil.copyfile(_FIXTURE_DIR / "initial_audit.tsv", audit_tsv)
    shutil.copyfile(_FIXTURE_DIR / "overwrite_audit.py", analysis_dir / "overwrite_audit.py")

    out = await run_sandboxed("python3 analysis/overwrite_audit.py", workspace=str(tmp_path), timeout_s=30)

    assert out.rstrip().rsplit("\n", 1)[-1] == "[Command succeeded with exit code 0]"
    assert tool_result_storage.final_receipt(out) == "[Command succeeded with exit code 0]"
    assert "results/input-audit.tsv" in out
    expected_lost = (
        "stream_status",
        "declared_spectrum_count",
        "ms_level_counts",
        "precursor_count",
        "distinct_precursor_targets",
        "error",
    )
    for col in expected_lost:
        assert col in out
    # Retained/reordered and newly added columns must NOT appear as lost columns.
    assert "distinct_ms2_isolation_centers" not in out
    assert "spectra_total" not in out
    assert "提示：" in out
    assert "you" not in out.lower() and "你" not in out
    # Non-blocking: new file contents actually landed on disk.
    assert "distinct_ms2_isolation_centers" in audit_tsv.read_text(encoding="utf-8").splitlines()[0]

    # Same contract through the full LLM-facing `bash` tool wrapper (with fresh initial table).
    shutil.copyfile(_FIXTURE_DIR / "initial_audit.tsv", audit_tsv)
    bash_tool = _bash_tool(tmp_path)
    tool_out = await bash_tool.ainvoke({"commands": "python3 analysis/overwrite_audit.py"})
    assert tool_result_storage.final_receipt(tool_out) == "[Command succeeded with exit code 0]"
    assert "results/input-audit.tsv" in tool_out
    assert "stream_status" in tool_out


async def test_bash_tool_atomic_replace_and_same_size_rewrite_detects_dropped_columns(
    tmp_path: Path, desktop_exec
) -> None:
    tbl = tmp_path / "summary.csv"
    tbl.write_text("gene,log2fc,fdr,notes\nG1,1.5,0.01,ok\n", encoding="utf-8")

    # Atomic temp-file write + os.replace dropping `log2fc` and `fdr`.
    cmd_replace = (
        "python3 -c \"import os; open('summary.csv.tmp','w').write('gene,notes,extra\\nG1,ok,1\\n'); "
        "os.replace('summary.csv.tmp', 'summary.csv')\""
    )
    out1 = await run_sandboxed(cmd_replace, workspace=str(tmp_path), timeout_s=30)
    assert tool_result_storage.final_receipt(out1) == "[Command succeeded with exit code 0]"
    assert "summary.csv" in out1 and "log2fc" in out1 and "fdr" in out1
    assert "extra" not in out1

    # Exact same-byte-length in-place rewrite swapping column names (loses `extra`, `notes`).
    before = "alpha\tbravo\tcharl\n1\t2\t3\n"
    after = "alpha\tdelta\techoo\n1\t2\t3\n"
    assert len(before) == len(after)
    same_tbl = tmp_path / "same_len.tsv"
    same_tbl.write_text(before, encoding="utf-8")
    out2 = await run_sandboxed(
        f"python3 -c \"open('same_len.tsv', 'w').write({after!r})\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert tool_result_storage.final_receipt(out2) == "[Command succeeded with exit code 0]"
    assert "same_len.tsv" in out2 and "bravo" in out2 and "charl" in out2


async def test_bounded_header_only_io_on_large_five_mib_tables(tmp_path: Path, desktop_exec, file_workspace) -> None:
    """Large (> 5 MiB) delimited tables must only read a small bounded header prefix."""
    from topdown_agent.runtime import table_overwrite_notice

    big = tmp_path / "huge_audit.tsv"
    body_row = "row_val\t" + ("x" * 200) + "\t1\t2\n"
    chunk = body_row * 26000  # ~5.6 MiB
    big.write_text("id\tpayload\tkind\tdropped_col\n" + chunk, encoding="utf-8")
    assert big.stat().st_size > 5 * 1024 * 1024

    read_sizes: list[int] = []
    real_read_header = table_overwrite_notice.read_table_header_from_path

    def _spy_read_header(path: Path, **kwargs):
        # Verify the path helper never reads more than _MAX_HEADER_BYTES using os.read spy
        orig_os_read = os.read
        seen: list[int] = []

        def _counting_os_read(fd: int, n: int) -> bytes:
            data = orig_os_read(fd, n)
            seen.append(n)
            return data

        table_overwrite_notice_os = table_overwrite_notice.os
        orig = table_overwrite_notice_os.read
        table_overwrite_notice_os.read = _counting_os_read
        try:
            res = real_read_header(path, **kwargs)
        finally:
            table_overwrite_notice_os.read = orig
        assert seen and max(seen) <= table_overwrite_notice._MAX_HEADER_BYTES
        read_sizes.extend(seen)
        return res

    table_overwrite_notice.read_table_header_from_path = _spy_read_header
    try:
        t0 = time.perf_counter()
        ft = await _file_tools(tmp_path, file_workspace)
        res = await ft["write_file"].ainvoke(
            {"file_path": "huge_audit.tsv", "text": "id\tpayload\tkind\n1\tok\ta\n", "append": False}
        )
        elapsed_write = time.perf_counter() - t0
    finally:
        table_overwrite_notice.read_table_header_from_path = real_read_header
    assert read_sizes and max(read_sizes) == table_overwrite_notice._MAX_HEADER_BYTES
    assert "dropped_col" in res
    assert elapsed_write < 1.5

    # Now 5+ MiB via run_sandboxed overwrite (keep large size before command too).
    big.write_text("id\tpayload\tlost_via_bash\n" + chunk, encoding="utf-8")
    t1 = time.perf_counter()
    out = await run_sandboxed(
        "python3 -c \"open('huge_audit.tsv', 'w').write('id\\tpayload\\n1\\tok\\n')\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    elapsed_bash = time.perf_counter() - t1
    assert tool_result_storage.final_receipt(out) == "[Command succeeded with exit code 0]"
    assert "huge_audit.tsv" in out and "lost_via_bash" in out
    assert elapsed_bash < 2.0


async def test_caps_on_dropped_columns_and_reported_tables(tmp_path: Path, desktop_exec, file_workspace) -> None:
    many_cols = [f"very_long_column_{i}_" + ("z" * 80) for i in range(12)]
    ft = await _file_tools(tmp_path, file_workspace)
    p = tmp_path / "wide12.tsv"
    p.write_text("\t".join(many_cols) + "\n" + "\t".join(["1"] * 12) + "\n", encoding="utf-8")
    res = await ft["write_file"].ainvoke(
        {"file_path": "wide12.tsv", "text": "only_new\n1\n", "append": False}
    )
    assert "(+6 more)" in res
    assert "..." in res  # long column name truncated
    assert len(res) < 1200

    # Overwrite 7 tables in one bash command -> capped file count cleanly.
    for i in range(7):
        (tmp_path / f"t_{i}.tsv").write_text("a\tlost_col\n1\t2\n", encoding="utf-8")
    out = await run_sandboxed(
        "python3 -c \"[open(f't_{i}.tsv','w').write('a\\n1\\n') for i in range(7)]\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert tool_result_storage.final_receipt(out) == "[Command succeeded with exit code 0]"
    assert "+2 more" in out


async def test_unaffected_paths_match_baseline_literally_and_zero_repo_false_positives(
    tmp_path: Path, desktop_exec, file_workspace
) -> None:
    """Unaffected operations must return the exact baseline strings without any note."""
    ft = await _file_tools(tmp_path, file_workspace)

    # 1) Initial creation (write_file + bash)
    res_new = await ft["write_file"].ainvoke(
        {"file_path": "brand_new.tsv", "text": "a\tb\tc\n1\t2\t3\n", "append": False}
    )
    assert res_new == "File written successfully to brand_new.tsv."

    out_new = await run_sandboxed(
        "python3 -c \"open('created_bash.csv','w').write('x,y\\n1,2\\n')\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert out_new == "[Command succeeded with exit code 0]"

    # 2) Append mode (write_file append=True + bash >> and open('a'))
    res_app = await ft["write_file"].ainvoke(
        {"file_path": "brand_new.tsv", "text": "4\t5\t6\n", "append": True}
    )
    assert res_app == "File written successfully to brand_new.tsv."
    out_app = await run_sandboxed("echo '7\t8\t9' >> brand_new.tsv", workspace=str(tmp_path), timeout_s=30)
    assert out_app == "[Command succeeded with exit code 0]"

    # 3) Column additions, reordering, identical schema body replacement, trailing empty delimiter
    (tmp_path / "reord.tsv").write_text("c1\tc2\t\n1\t2\t\n", encoding="utf-8")
    res_add = await ft["write_file"].ainvoke(
        {"file_path": "reord.tsv", "text": "c2\tc1\tc3\n2\t1\t3\n", "append": False}
    )
    assert res_add == "File written successfully to reord.tsv."

    out_reord = await run_sandboxed(
        "python3 -c \"open('reord.tsv','w').write('c3\\tc1\\tc2\\tc4\\n3\\t1\\t2\\t4\\n')\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert out_reord == "[Command succeeded with exit code 0]"

    # 4) Intentional clear to "" and 1-column file overwrite
    (tmp_path / "onecol.tsv").write_text("single_header\nval1\n", encoding="utf-8")
    assert await ft["write_file"].ainvoke(
        {"file_path": "onecol.tsv", "text": "other_single\nval2\n", "append": False}
    ) == "File written successfully to onecol.tsv."
    await ft["read_file"].ainvoke({"file_path": "reord.tsv"})
    assert await ft["write_file"].ainvoke(
        {"file_path": "reord.tsv", "text": "", "append": False}
    ) == "File written successfully to reord.tsv."
    # 5) Non-table files (.txt, .md, .json) must never trigger table notices
    txt = tmp_path / "notes.txt"
    txt.write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
    assert await ft["write_file"].ainvoke(
        {"file_path": "notes.txt", "text": "a\n1\n", "append": False}
    ) == "File written successfully to notes.txt."
    md = tmp_path / "doc.md"
    md.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    out_md = await run_sandboxed("echo 'x' > doc.md", workspace=str(tmp_path), timeout_s=30)
    assert out_md == "[Command succeeded with exit code 0]"

    # 6) Failed bash command & read-only commands & deleted table -> zero table notice
    (tmp_path / "tokeep.tsv").write_text("k1\tk2\n1\t2\n", encoding="utf-8")
    out_ro = await run_sandboxed("head -n 1 tokeep.tsv", workspace=str(tmp_path), timeout_s=30)
    assert out_ro == "k1\tk2\n\n[Command succeeded with exit code 0]"
    out_fail = await run_sandboxed(
        "python3 -c \"open('tokeep.tsv','w').write('k1\\n1\\n'); import sys; sys.exit(2)\"",
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert out_fail == "[Command failed with exit code 2]"
    out_rm = await run_sandboxed("rm tokeep.tsv", workspace=str(tmp_path), timeout_s=30)
    assert out_rm == "[Command succeeded with exit code 0]"

    # 7) All existing repository .tsv/.tab/.csv assets (including TopPIC starred-parameter TSVs)
    repo_root = Path(__file__).resolve().parents[2]
    skip_dirs = {".git", "node_modules", ".venv", "venv", ".agy-staff", "__pycache__", ".pytest_cache"}
    toppic_fixture = repo_root / "tests" / "data" / "p4b1" / "real_evalue_a_toppic_proteoform.tsv"
    if toppic_fixture.is_file():
        dst = tmp_path / "toppic.tsv"
        shutil.copyfile(toppic_fixture, dst)
        # Adding one extra summary column keeping TopPIC's 39-col header must emit zero loss note.
        lines = toppic_fixture.read_text(encoding="utf-8").splitlines()
        # Locate header row ("Data file name...") and keep preamble + add column
        hdr_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Data file name\t"))
        new_hdr = lines[hdr_idx] + "\tExtra_Note"
        new_body = [ln + "\tok" for ln in lines[hdr_idx + 1 :]]
        res_toppic = await ft["write_file"].ainvoke(
            {"file_path": "toppic.tsv", "text": "\n".join(lines[:hdr_idx] + [new_hdr] + new_body) + "\n"}
        )
        assert res_toppic == "File written successfully to toppic.tsv."

    from topdown_agent.runtime.table_overwrite_notice import parse_table_header, _TABLE_SUFFIXES

    checked_tables = 0
    for asset in sorted(repo_root.rglob("*")):
        if any(part in skip_dirs for part in asset.parts) or not asset.is_file():
            continue
        delim = _TABLE_SUFFIXES.get(asset.suffix.lower())
        if not delim:
            continue
        checked_tables += 1
        head = asset.read_bytes()[:32768]
        cols = parse_table_header(head, delim, min_cols=2)
        if cols:
            same = parse_table_header((delim.join(cols) + "\n").encode("utf-8"), delim, min_cols=1) or []
            assert [c for c in cols if c not in set(same)] == [], asset
            plus = parse_table_header((delim.join(cols + ["extra_col"]) + "\n").encode("utf-8"), delim, min_cols=1) or []
            assert [c for c in cols if c not in set(plus)] == [], asset
    assert checked_tables >= 10


async def test_windows_paths_crlf_and_symlink_boundary_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_workspace
) -> None:
    """Mocked Windows backslash commands + write_file and out-of-workspace symlink isolation."""
    # Outside secret file with sensitive data must never be inspected even via symlink inside ws.
    outside_dir = tmp_path / "outside"
    ws = tmp_path / "ws"
    outside_dir.mkdir()
    ws.mkdir()
    outside_tsv = outside_dir / "secret.tsv"
    outside_tsv.write_text("secret_a\tsecret_b\n1\t2\n", encoding="utf-8")
    link_tsv = ws / "leak.tsv"
    os.symlink(outside_tsv, link_tsv)

    # Even if outside file changes during command, symlink pointing outside workspace is ignored.
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    out_sym = await run_sandboxed(
        "echo ok",
        workspace=str(ws),
        timeout_s=30,
    )
    assert out_sym == "ok\n\n[Command succeeded with exit code 0]"

    # Windows backslash command token extraction + CRLF write_file
    from topdown_agent.runtime import table_overwrite_notice

    res_dir = ws / "results"
    res_dir.mkdir()
    win_tbl = res_dir / "win_audit.tsv"
    win_tbl.write_text("col_keep\tcol_win_lost\r\n1\t2\r\n", encoding="utf-8")

    # Verify backslash-separated command/script table tokens resolve cleanly under ws.
    extracted = table_overwrite_notice._extract_explicit_tables(
        r"python results\win_audit_update.py --out results\win_audit.tsv", ws
    )
    assert win_tbl.resolve() in extracted

    ft = await _file_tools(ws, file_workspace)
    res_ft = await ft["write_file"].ainvoke(
        {"file_path": "results/win_audit.tsv", "text": "col_keep\r\n1\r\n", "append": False}
    )
    assert "col_win_lost" in res_ft
    assert res_ft.splitlines()[0] == "File written successfully to results/win_audit.tsv."


async def test_delimiter_change_zero_false_positives_and_accurate_partial_loss(
    tmp_path: Path, desktop_exec, file_workspace
) -> None:
    """[P1-1] Delimiter changes (.csv<->tab/;/|/space, .tsv<->,) emit zero FP and accurate loss."""
    ft = await _file_tools(tmp_path, file_workspace)

    # 1) write_file / edit_file / copy_file / move_file on .csv preserving all columns in \t, ;, |
    p_w = tmp_path / "p1_1_w.csv"
    p_w.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke({"file_path": "p1_1_w.csv", "text": "a\tb\tc\n1\t2\t3\n", "append": False})
    ) == "File written successfully to p1_1_w.csv."

    p_semi = tmp_path / "p1_1_semi.csv"
    p_semi.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke({"file_path": "p1_1_semi.csv", "text": "a;b;c\n1;2;3\n", "append": False})
    ) == "File written successfully to p1_1_semi.csv."

    p_pipe = tmp_path / "p1_1_pipe.csv"
    p_pipe.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke({"file_path": "p1_1_pipe.csv", "text": "a|b|c\n1|2|3\n", "append": False})
    ) == "File written successfully to p1_1_pipe.csv."

    p_e = tmp_path / "p1_1_e.csv"
    p_e.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert (
        await ft["edit_file"].ainvoke({"file_path": "p1_1_e.csv", "old_string": "a,b,c", "new_string": "a\tb\tc"})
    ) == "Edited p1_1_e.csv."

    src_tab = tmp_path / "src_tab.tsv"
    src_tab.write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
    p_c = tmp_path / "p1_1_c.csv"
    p_c.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert (
        await ft["copy_file"].ainvoke({"source_path": "src_tab.tsv", "destination_path": "p1_1_c.csv"})
    ) == "Copied src_tab.tsv → p1_1_c.csv."

    src_mv = tmp_path / "src_mv.tsv"
    src_mv.write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
    p_m = tmp_path / "p1_1_m.csv"
    p_m.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert (
        await ft["move_file"].ainvoke({"source_path": "src_mv.tsv", "destination_path": "p1_1_m.csv"})
    ) == "Moved src_mv.tsv → p1_1_m.csv."

    # 2) Space-delimited uncertain format must also emit zero false-positive notice
    p_ws = tmp_path / "p1_1_ws.tsv"
    p_ws.write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke({"file_path": "p1_1_ws.tsv", "text": "a b c\n1 2 3\n", "append": False})
    ) == "File written successfully to p1_1_ws.tsv."

    # 3) bash rewrite (.tsv -> comma and .csv -> semicolon) with all columns intact
    p_b = tmp_path / "p1_1_b.tsv"
    p_b.write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
    res_b = await run_sandboxed(
        'python3 -c "from pathlib import Path; Path(\'p1_1_b.tsv\').write_text(\'a,b,c\\n1,2,3\\n\')"',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert res_b == "[Command succeeded with exit code 0]"

    # 4) Delimiter change WITH real dropped column reports ONLY dropped column(s)
    p_drop = tmp_path / "p1_1_drop.csv"
    p_drop.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    res_drop = await ft["write_file"].ainvoke(
        {"file_path": "p1_1_drop.csv", "text": "a\tb\n1\t2\n", "append": False}
    )
    en_drop = res_drop.split("缺失", 1)[0]
    assert "missing 1 column(s): c)" in en_drop

    # 5) Symmetric: .csv pre-existing as ';' overwritten by '\t' dropping 'c' reports only 'c'
    p_sym = tmp_path / "p1_1_sym.csv"
    p_sym.write_text("a;b;c\n1;2;3\n", encoding="utf-8")
    res_sym = await run_sandboxed(
        'python3 -c "from pathlib import Path; Path(\'p1_1_sym.csv\').write_text(\'a\\tb\\n1\\t2\\n\')"',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert "missing 1 column(s): c" in res_sym

    # 6) TSV whose single surviving column contains a comma ("a, b\tc" -> "a, b") reports ONLY 'c'
    p_punct = tmp_path / "p1_1_punct.tsv"
    p_punct.write_text("a, b\tc\n1\t2\n", encoding="utf-8")
    res_punct = await ft["write_file"].ainvoke(
        {"file_path": "p1_1_punct.tsv", "text": "a, b\n1\n", "append": False}
    )
    en_punct = res_punct.split("缺失", 1)[0]
    assert "missing 1 column(s): c" in en_punct


async def test_single_hash_comment_preamble_with_delimiter_no_fp_or_fn(
    tmp_path: Path, desktop_exec, file_workspace
) -> None:
    """[P1-2] Single-# metadata lines containing delimiter must be skipped without FP or FN."""
    ft = await _file_tools(tmp_path, file_workspace)

    # 1) FP repro: removing/editing '# generated on Nov 14, 2026' above real header emits zero notice
    p_fp = tmp_path / "p1_2_fp.csv"
    p_fp.write_text("# generated on Nov 14, 2026\ncol1,col2\n1,2\n", encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke({"file_path": "p1_2_fp.csv", "text": "col1,col2\n1,2\n", "append": False})
    ) == "File written successfully to p1_2_fp.csv."

    # 2) FN repro: keeping '# generated on Nov 14, 2026' while dropping col3 detects missing col3
    p_fn = tmp_path / "p1_2_fn.csv"
    p_fn.write_text("# generated on Nov 14, 2026\ncol1,col2,col3\n1,2,3\n", encoding="utf-8")
    res_fn = await ft["write_file"].ainvoke(
        {
            "file_path": "p1_2_fn.csv",
            "text": "# generated on Nov 14, 2026\ncol1,col2\n1,2\n",
            "append": False,
        }
    )
    assert "missing 1 column(s): col3)" in res_fn

    # 3) TSV metadata comment containing tab ('# note:\tmeta') before real header via bash
    p_tsv = tmp_path / "p1_2_tab.tsv"
    p_tsv.write_text("# note:\tmeta\ncol1\tcol2\tcol3\n1\t2\t3\n", encoding="utf-8")
    res_tsv_keep = await run_sandboxed(
        'python3 -c "from pathlib import Path; Path(\'p1_2_tab.tsv\').write_text(\'col1\\tcol2\\tcol3\\n1\\t2\\t3\\n\')"',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert res_tsv_keep == "[Command succeeded with exit code 0]"

    p_tsv.write_text("# note:\tmeta\ncol1\tcol2\tcol3\n1\t2\t3\n", encoding="utf-8")
    res_tsv_drop = await run_sandboxed(
        'python3 -c "from pathlib import Path; Path(\'p1_2_tab.tsv\').write_text(\'# note:\\tmeta\\ncol1\\tcol2\\n1\\t2\\n\')"',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert "missing 1 column(s): col3)" in res_tsv_drop

    # 4) Multi-line '#' comment preamble with equal column count as real header
    p_multi = tmp_path / "p1_2_multi.csv"
    p_multi.write_text("# comment a, 1\n# comment b, 2\ncol1,col2\n1,2\n", encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke({"file_path": "p1_2_multi.csv", "text": "col1,col2\n1,2\n", "append": False})
    ) == "File written successfully to p1_2_multi.csv."

    # 5) Genuine VCF-style '#CHROM\tPOS\tID' header (no space after '#') still detects dropped 'ID'
    p_vcf = tmp_path / "p1_2_vcf.tsv"
    p_vcf.write_text("#CHROM\tPOS\tID\nchr1\t100\trs1\n", encoding="utf-8")
    res_vcf = await ft["write_file"].ainvoke(
        {"file_path": "p1_2_vcf.tsv", "text": "#CHROM\tPOS\nchr1\t100\n", "append": False}
    )
    assert "missing 1 column(s): ID)" in res_vcf


async def test_copy_file_into_existing_directory_detects_dropped_columns(
    tmp_path: Path, file_workspace,
) -> None:
    """[P2-1] copy_file targeting an existing dir checks target_dst (dst / src.name)."""
    ft = await _file_tools(tmp_path, file_workspace)
    sub = tmp_path / "sub"
    sub.mkdir()

    # Overwriting existing sub/wide.tsv by passing directory "sub" must detect lost c3, c4.
    (sub / "wide.tsv").write_text("c1\tc2\tc3\tc4\n1\t2\t3\t4\n", encoding="utf-8")
    (tmp_path / "wide.tsv").write_text("c1\tc2\n1\t2\n", encoding="utf-8")
    res_over = await ft["copy_file"].ainvoke(
        {"source_path": "wide.tsv", "destination_path": "sub"}
    )
    assert res_over.splitlines()[0] == "Copied wide.tsv → sub."
    assert "sub/wide.tsv" in res_over
    assert "missing 2 column(s): c3, c4)" in res_over
    assert outcome(ToolMessage(content=res_over, name="copy_file", tool_call_id="c2")) is Outcome.OK

    # Fresh copy into an existing directory (sub/fresh.tsv does not exist yet) emits no notice.
    (tmp_path / "fresh.tsv").write_text("c1\tc2\n1\t2\n", encoding="utf-8")
    res_new = await ft["copy_file"].ainvoke(
        {"source_path": "fresh.tsv", "destination_path": "sub"}
    )
    assert res_new == "Copied fresh.tsv → sub."


async def test_multiline_quoted_first_column_csv_header_no_fp_and_accurate_loss(
    tmp_path: Path, desktop_exec, file_workspace
) -> None:
    """[P2-2] Quoted multi-line col-1 headers with newline before first comma parse without FP."""
    ft = await _file_tools(tmp_path, file_workspace)

    # 1) Equivalent rewrite flattening internal header newline ("Col\nA" -> "Col A"): zero FP
    p_ml = tmp_path / "p2_2_ml.csv"
    p_ml.write_text('"Col\nA",ColB,ColC\n1,2,3\n', encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke(
            {"file_path": "p2_2_ml.csv", "text": '"Col A",ColB,ColC\n1,2,3\n', "append": False}
        )
    ) == "File written successfully to p2_2_ml.csv."

    # 2) Same multi-line col-1 header rewritten identically or edited in body only: zero FP
    p_ml.write_text('"Col\nA",ColB,ColC\n1,2,3\n', encoding="utf-8")
    await ft["read_file"].ainvoke({"file_path": "p2_2_ml.csv"})
    assert (
        await ft["edit_file"].ainvoke(
            {"file_path": "p2_2_ml.csv", "old_string": "1,2,3", "new_string": "10,20,30"}
        )
    ) == "Edited p2_2_ml.csv."

    # 3) Dropping ColC while flattening col-1 reports ONLY ColC (never 'A"')
    res_drop = await ft["write_file"].ainvoke(
        {"file_path": "p2_2_ml.csv", "text": '"Col A",ColB\n10,20\n', "append": False}
    )
    assert 'A"' not in res_drop
    assert "missing 1 column(s): ColC)" in res_drop

    # 4) Escaped embedded quotes inside multi-line col-1 via bash script rewrite: zero FP
    p_esc = tmp_path / "p2_2_esc.csv"
    p_esc.write_text('"Col ""X""\nA",ColB,ColC\n1,2,3\n', encoding="utf-8")
    res_esc = await run_sandboxed(
        'python3 -c \'from pathlib import Path; Path("p2_2_esc.csv").write_text("\\"Col \\"\\"X\\"\\" A\\",ColB,ColC\\n1,2,3\\n")\'',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert res_esc == "[Command succeeded with exit code 0]"

    # 5) Broken unclosed quote (>8 lines) must fail safely with no false notice
    p_unclosed = tmp_path / "p2_2_broken.csv"
    p_unclosed.write_text('"unclosed\nline2\nline3\nline4\nline5\nline6\nline7\nline8\nline9\n', encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke(
            {"file_path": "p2_2_broken.csv", "text": "a,b\n1,2\n", "append": False}
        )
    ) == "File written successfully to p2_2_broken.csv."


async def test_pending_boundaries_restricted_read_non_utf8_binary_and_json_pseudo_csv(
    tmp_path: Path, desktop_exec, file_workspace
) -> None:
    """Boundary alignment (#2/#3/#5): prefer no notice on JSON/binary & respect restricted_read."""
    ft = await _file_tools(tmp_path, file_workspace)

    # (#2) Single-line JSON object/array saved as .csv is never treated as a table header
    p_json = tmp_path / "payload.csv"
    p_json.write_text('{"a": 1, "b": 2}\n', encoding="utf-8")
    assert (
        await ft["write_file"].ainvoke(
            {"file_path": "payload.csv", "text": '{"x": 1, "y": 2}\n', "append": False}
        )
    ) == "File written successfully to payload.csv."

    # (#3) Non-UTF-8 binary stream without NUL bytes (b"\x80\x81,col2\n1,2\n") emits zero notice
    p_bin = tmp_path / "raw_stream.csv"
    p_bin.write_bytes(b"\x80\x81,col2\n1,2\n")
    res_bin = await run_sandboxed(
        'python3 -c "from pathlib import Path; Path(\'raw_stream.csv\').write_bytes(b\'\\x82\\x83,col3\\n3,4\\n\')"',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert res_bin == "[Command succeeded with exit code 0]"

    # (#5) Explicit nested .td_memory table in bash command is excluded via sensitive_paths.restricted_read
    mem_dir = tmp_path / "subproj" / ".td_memory"
    mem_dir.mkdir(parents=True)
    mem_tsv = mem_dir / "mem.tsv"
    mem_tsv.write_text("k1\tk2\nv1\tv2\n", encoding="utf-8")
    res_mem = await run_sandboxed(
        'python3 -c "from pathlib import Path; p = Path(\'subproj/.td_memory/mem.tsv\'); p.write_text(\'k1\\nv1\\n\')"',
        workspace=str(tmp_path),
        timeout_s=30,
    )
    assert res_mem == "[Command succeeded with exit code 0]"
