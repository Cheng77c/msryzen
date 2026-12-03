"""Conversion handoffs and producer-documented column equivalence."""
import csv
import sqlite3

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion


@pytest.mark.parametrize("stage", ["before_part_open", "before_publication"])
def test_state_replaced_during_conversion_preserves_other_files(tmp_path, monkeypatch, stage):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = source_table(workspace)
    output = workspace / "converted.tsv"
    state = None
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    name = "transitions.part" if stage == "before_part_open" else "publication.json"
    original = elsewhere / name
    original.write_text("existing unrelated content")
    replaced = False

    def replace():
        nonlocal replaced, state
        assert not replaced
        state = conversion.state_dir(output)
        state.rename(workspace / "saved-state")
        state.symlink_to(elsewhere, target_is_directory=True)
        replaced = True

    if stage == "before_part_open":
        real = conversion._space
        count = 0

        def space(*args, **kwargs):
            nonlocal count
            result = real(*args, **kwargs)
            count += 1
            if count == 2:
                replace()
            return result

        monkeypatch.setattr(conversion, "_space", space)
    else:
        real = conversion._verify_data

        def verify(*args, **kwargs):
            result = real(*args, **kwargs)
            replace()
            return result

        monkeypatch.setattr(conversion, "_verify_data", verify)
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError):
        pass
    assert replaced
    assert original.exists() and original.read_text() == "existing unrelated content"


@pytest.mark.parametrize("stage", ["before_part_open", "before_publication"])
def test_state_replacement_preserves_exclusive_publication_fallback(tmp_path, monkeypatch, stage):
    import ctypes
    import errno
    from types import SimpleNamespace

    original = ctypes.CDLL

    def unavailable(*args):
        ctypes.set_errno(errno.EOPNOTSUPP)
        return -1

    def library(name, *args, **kwargs):
        return SimpleNamespace(renameat2=unavailable) if name is None else original(name, *args, **kwargs)

    monkeypatch.setattr(ctypes, "CDLL", library)
    with monkeypatch.context() as handoff:
        test_state_replaced_during_conversion_preserves_other_files(tmp_path, handoff, stage)
    source, output = tmp_path / "workspace" / "transitions.data", tmp_path / "workspace" / "converted.tsv"
    assert conversion.verify_conversion(source, output)["verified"]


@pytest.mark.parametrize("stage", ["owner", "lock", "database", "batch"])
@pytest.mark.parametrize("replacement", ["link", "directory"])
def test_all_state_writes_keep_the_checked_directory(tmp_path, monkeypatch, stage, replacement):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    state = None
    saved = tmp_path / "saved-state"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    names = ("owner.json", "lock", "ledger.sqlite3", "ledger.sqlite3-journal",
             "ledger.sqlite3-wal", "ledger.sqlite3-shm", "transitions.part",
             "progress.json", "progress.tmp", "publication.json", "receipt.pending")
    for name in names:
        (elsewhere / name).write_bytes(b"existing unrelated content")
    (elsewhere / "ledger.sqlite3").unlink()
    with sqlite3.connect(elsewhere / "ledger.sqlite3") as db:
        db.execute("CREATE TABLE unrelated (value TEXT)")
        db.execute("INSERT INTO unrelated VALUES ('existing unrelated content')")
    before = {p.name: p.read_bytes() for p in elsewhere.iterdir()}
    replaced = False

    def replace():
        nonlocal replaced, state
        if replaced:
            return
        state = conversion.state_dir(output)
        state.rename(saved)
        if replacement == "link":
            state.symlink_to(elsewhere, target_is_directory=True)
        else:
            elsewhere.rename(state)
        replaced = True

    def wrap(name, predicate):
        real = getattr(conversion, name)

        def call(*args, **kwargs):
            if predicate(*args, **kwargs):
                replace()
            return real(*args, **kwargs)

        monkeypatch.setattr(conversion, name, call)

    if stage == "owner":
        wrap("_durable_json", lambda path, value: path.name == "owner.json")
    elif stage == "lock":
        real = conversion.checked_state

        def checked(*args, **kwargs):
            result = real(*args, **kwargs)
            replace()
            return result

        monkeypatch.setattr(conversion, "checked_state", checked)
    elif stage == "database":
        wrap("_connect", lambda path: path.name == "ledger.sqlite3")
    monkeypatch.setattr(conversion, "_BATCH_ROWS", 1)
    try:
        conversion.convert_library(source, output, on_progress=lambda _: replace() if stage == "batch" else None)
    except (OSError, ValueError, sqlite3.Error):
        pass
    assert replaced
    other = elsewhere if replacement == "link" else state
    assert {p.name: p.read_bytes() for p in other.iterdir()} == before


@pytest.mark.parametrize("spelling", ["IsDecoy", "isDecoy"])
def test_documented_decoy_alias_keeps_decoy_semantics(tmp_path, spelling):
    source = source_table(tmp_path, names={"Decoy": spelling})
    output = tmp_path / "converted.tsv"
    result = conversion.convert_library(source, output)
    with output.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert result["column_mapping"][spelling] == "Decoy" and result["decoy_rows"] == 1
    assert [row["Decoy"] for row in rows] == ["0", "1"]


@pytest.mark.parametrize("spelling", ["IsDecoy", "isDecoy"])
def test_documented_decoy_alias_conflict_is_rejected(tmp_path, spelling):
    source = source_table(tmp_path, changes={spelling: [1, 0]})
    with pytest.raises(ValueError, match="Duplicate or ambiguous"):
        conversion.convert_library(source, tmp_path / "converted.tsv")


@pytest.mark.parametrize("name", ["owner.json", "publication.json", "receipt.pending"])
def test_json_file_replaced_after_check_is_not_truncated(tmp_path, monkeypatch, name):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    original = tmp_path / "unrelated.txt"
    original.write_bytes(b"existing unrelated content")
    real = conversion._plain_file
    replaced = False

    def checked(path):
        nonlocal replaced
        real(path)
        if path.name == name and not replaced:
            actual = conversion.state_dir(output) / name
            actual.unlink(missing_ok=True)
            actual.symlink_to(original)
            replaced = True

    monkeypatch.setattr(conversion, "_plain_file", checked)
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError):
        pass
    assert replaced
    assert original.read_bytes() == b"existing unrelated content"


def test_part_link_added_after_space_check_is_not_truncated(tmp_path, monkeypatch):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    original = tmp_path / "unrelated.txt"
    original.write_bytes(b"existing unrelated content")
    real, calls = conversion._space, 0

    def space(*args, **kwargs):
        nonlocal calls
        result = real(*args, **kwargs)
        calls += 1
        if calls == 2:
            (conversion.state_dir(output) / "transitions.part").symlink_to(original)
        return result

    monkeypatch.setattr(conversion, "_space", space)
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError):
        pass
    assert calls >= 2
    assert original.read_bytes() == b"existing unrelated content"



def test_writer_declines_platform_without_directory_io_before_state_creation(tmp_path, monkeypatch):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    monkeypatch.setattr(conversion.os, "supports_dir_fd", set())
    with pytest.raises(ValueError, match="descriptor-relative.*Windows"):
        conversion.convert_library(source, output)
    assert not list(tmp_path.glob("converted.tsv.conversion*")) and not output.exists()


# Producer contracts and the reason for each spelling are recorded individually
# in docs/design/transition-conversion.md. Exercise real tables and output data.
@pytest.mark.parametrize("canonical,alias,values", [
    ("ModifiedPeptide", alias, ["AC(UniMod:4)DEK", "PEPTIDEK"])
    for alias in ("Modified.Sequence", "ModifiedPeptideSequence", "ModifiedSequence",
                  "FullUniModPeptideName", "FullPeptideName")
] + [
    ("PrecursorCharge", alias, [2, 3]) for alias in ("Precursor.Charge", "Charge")
] + [("PrecursorMz", "Precursor.Mz", [412.25, 500.125])] + [
    ("Tr_recalibrated", alias, [12.5, 28.0])
    for alias in ("RT", "RetentionTime", "NormalizedRetentionTime", "iRT", "RetentionTimeCalculatorScore")
] + [
    ("ProductMz", alias, [201.125, 301.25]) for alias in ("Product.Mz", "Fragment.Mz", "FragmentMz")
] + [
    ("LibraryIntensity", alias, [0.25, 1.0])
    for alias in ("Relative.Intensity", "RelativeFragmentIntensity", "RelativeIntensity")
] + [("Decoy", "IsDecoy", [False, True])] + [
    ("FragmentCharge", alias, [1, 2]) for alias in ("Fragment.Charge", "ProductCharge")
] + [
    ("FragmentSeriesNumber", alias, [3, 7]) for alias in ("Fragment.Series.Number", "FragmentNumber")
] + [
    ("FragmentType", "Fragment.Type", ["b", "y"]),
    ("FragmentLossType", "Fragment.Loss.Type", ["noloss", "noloss"]),
    ("IonMobility", "Ion.Mobility", [0.8, 1.2]),
    ("IonMobility", "PrecursorIonMobility", [0.8, 1.2]),
])
@pytest.mark.parametrize("conflict", [False, True])
def test_documented_alias_values_and_conflicts(tmp_path, canonical, alias, values, conflict):
    changes = {alias: values}
    if conflict:
        changes[canonical] = ["different first value", "different second value"]
    source = source_table(tmp_path, names={} if conflict else {canonical: alias}, changes=changes)
    output = tmp_path / "converted.tsv"
    if conflict:
        with pytest.raises(ValueError, match="Duplicate or ambiguous"):
            conversion.convert_library(source, output)
    else:
        conversion.convert_library(source, output)
        with output.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        expected = [str(int(v)) if isinstance(v, bool) else str(v) for v in values]
        assert [row[canonical] for row in rows] == expected
        assert alias not in rows[0]
