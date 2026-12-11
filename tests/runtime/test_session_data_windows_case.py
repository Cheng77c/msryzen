"""Tests verifying Windows case preservation for upload cleanup/shared listings."""
from __future__ import annotations

from topdown_agent.runtime import session_data as sd


def test_upload_display_entry_preserves_windows_casing_and_strips_prefix() -> None:
    """_upload_display_entry strips device prefixes without folding filename casing."""
    got = sd._upload_display_entry(
        r"C:\Users\Lab\Uploads",
        r"\\?\c:/Users/Lab/Uploads/BatchA/Sample_01.raw/subdir/file.tdf",
        windows=True,
    )
    assert got == r"C:\Users\Lab\Uploads\BatchA\Sample_01.raw"
    assert sd._upload_display_entry(r"C:\Users\Lab\Uploads", r"C:\Users\Lab\Uploads\.chunks\p", windows=True) is None
    assert sd._upload_display_entry(r"C:\Users\Lab\Uploads", r"D:\Other\BatchA\Sample.raw", windows=True) is None


def test_resolve_upload_entries_merges_mixed_case_and_keeps_original_case(monkeypatch) -> None:
    """Mixed-case references collapse to one canonical entry while keeping original-case display."""
    monkeypatch.setattr(sd, "_is_windows", lambda: True)
    ws = r"C:\Workspaces\ProjA"
    ref_mixed = r"C:\Workspaces\ProjA\uploads\Batch1\Shared.mzML"
    ref_lower = r"c:/workspaces/proja/uploads/batch1/shared.mzml"
    raw_refs = [("sess-a", ref_mixed), ("sess-b", ref_lower)]
    ref_owners = sd._normalise_refs(raw_refs)

    entries, raw_display = sd._resolve_upload_entries(ref_owners, raw_refs, [ws], r"C:\Global\uploads")
    assert len(entries) == 1
    [(canon, shown, root, kind)] = entries.values()
    assert canon == r"c:\workspaces\proja\uploads\batch1\shared.mzml"
    assert shown == r"C:\Workspaces\ProjA\uploads\Batch1\Shared.mzML"
    assert root == r"C:\Workspaces\ProjA\uploads"
    assert kind == "workspace_uploads"

    # Non-upload references (e.g. run outputs used for cross-session blocker paths) also preserve case.
    run_mixed = r"C:\Workspaces\ProjA\.msryzen\runs\20261003T0000-a1\Result.tsv"
    run_lower = r"c:/workspaces/proja/.msryzen/runs/20261003t0000-a1/result.tsv"
    run_owners = sd._normalise_refs([("sess-a", run_mixed), ("sess-b", run_lower)])
    run_entries, run_display = sd._resolve_upload_entries(
        run_owners, [("sess-a", run_mixed), ("sess-b", run_lower)], [ws], r"C:\Global\uploads",
    )
    assert list(run_entries.values()) == [None]
    assert run_display[r"c:\workspaces\proja\.msryzen\runs\20261003t0000-a1\result.tsv"] == run_mixed
