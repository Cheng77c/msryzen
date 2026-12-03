"""The digest is what makes the evidence be *about* something.

A verdict keyed by pack name alone lets a different pack inherit an old pass —
same name, other bytes, "verified". Every test here is one way the pack can
differ while the name does not, and each was named as an acceptance negative
before the digest was written, not after it passed.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from tests._links import symlink_or_skip

from topdown_agent.service import pack_verification as pv
from topdown_agent.service import registry, tool_catalog, tool_settings, user_packs
from topdown_agent.service.pack_check import SmokeResult
from tests.service._toolyaml import write_tool_yaml


def _pack(root: Path) -> Path:
    """A pack shaped like the real ones: a manifest, a bundled program, a
    script, and the example the verdict would have been earned on."""
    d = root / "demo"
    (d / "bin").mkdir(parents=True)
    (d / "scripts").mkdir()
    (d / "example").mkdir()
    write_tool_yaml(d, "name: demo\nversion: '1'\n")
    (d / "bin" / "run").write_text("#!/bin/sh\nexec true\n")
    os.chmod(d / "bin" / "run", 0o755)
    (d / "scripts" / "helper.py").write_text("print('hi')\n")
    (d / "example" / "example.yaml").write_text("inputs: [in.txt]\n")
    (d / "example" / "in.txt").write_text("data\n")
    return d


# ── what must not change the digest ─────────────────────────────────────────


def test_a_copy_elsewhere_is_the_same_pack(tmp_path):
    """The install location is recorded separately, as its own field. If the
    path or the timestamps entered the digest, installing a pack would make its
    own test evidence stop matching it."""
    src = _pack(tmp_path / "a")
    dst = tmp_path / "b" / "demo"
    dst.parent.mkdir()
    shutil.copytree(src, dst, symlinks=True)

    assert pv.digest_tree(src) == pv.digest_tree(dst)


# ── what must change it ─────────────────────────────────────────────────────


@pytest.mark.parametrize("change", ["binary", "script", "example", "manifest"])
def test_changing_any_part_of_the_pack_changes_the_digest(tmp_path, change):
    """Not just the declared files. The manifest names the binary and the
    outputs, but the behaviour also depends on `scripts/`, and the verdict was
    earned on `example/`. Filtering by the manifest would let the part that
    actually ran change without changing the digest."""
    d = _pack(tmp_path)
    before = pv.digest_tree(d)

    {"binary": d / "bin" / "run",
     "script": d / "scripts" / "helper.py",
     "example": d / "example" / "in.txt",
     "manifest": d / "manifest.yaml"}[change].write_text("different\n")

    assert pv.digest_tree(d) != before


def test_renaming_a_file_changes_the_digest(tmp_path):
    """The bytes are all still there; the pack is not the same. Hashing file
    contents without their paths would call these two packs identical."""
    d = _pack(tmp_path)
    before = pv.digest_tree(d)
    (d / "scripts" / "helper.py").rename(d / "scripts" / "other.py")

    assert pv.digest_tree(d) != before


def test_removing_the_executable_bit_changes_the_digest(tmp_path):
    """The reason the mode is in the digest at all: `toolpacks.py` decides
    whether a bundled program is usable with `os.access(src, os.X_OK)`, so
    `chmod -x` changes what the pack does while changing no byte of it."""
    d = _pack(tmp_path)
    before = pv.digest_tree(d)
    os.chmod(d / "bin" / "run", 0o644)

    assert pv.digest_tree(d) != before


# ── when there is no digest to take ─────────────────────────────────────────


def test_a_symlink_makes_the_tree_undigestible(tmp_path):
    """`inspect` refuses a pack containing links, but this must not lean on
    that: both `copytree` calls pass `symlinks=True`, and the pack root is
    `resolve()`d, so a link can be present in a tree handed to this function.
    A link points at bytes outside what was hashed, so there is no digest —
    and no digest must read as "no evidence", never as a digest of the rest.
    """
    outside = tmp_path / "outside.txt"
    outside.write_text("not part of the pack\n")
    d = _pack(tmp_path)
    symlink_or_skip(d / "bin" / "linked", outside)

    assert pv.digest_tree(d) is None


def test_a_missing_tree_has_no_digest(tmp_path):
    """The first version of `digest_tree` failed this one, and failed it in the
    way that mattered: `os.walk` defaults to `onerror=None`, so a missing root
    yielded nothing, the loop never ran, and an empty entry list hashed into a
    perfectly ordinary-looking digest. A digest of nothing reads downstream as
    evidence about a pack nobody could open.

    Named for what the fixture actually stages. It was called "unreadable"
    first, which is a different thing and is staged by the test below: this
    path never reaches `os.walk` at all, because `os.lstat(root)` rejects it
    one line earlier."""
    d = _pack(tmp_path)
    assert pv.digest_tree(d / "does-not-exist") is None


def test_a_symlinked_root_has_no_digest(tmp_path):
    """`inspect` resolves the pack root before walking it (`user_packs.py:122`),
    so it rejects links *inside* a pack but not a link *as* the pack. This
    function is handed a path by callers that did not necessarily do either
    check, and it hashes what it walks — so a root it would have to follow is
    a root it has not verified."""
    d = _pack(tmp_path)
    link = tmp_path / "as-a-link"
    symlink_or_skip(link, d, target_is_directory=True)

    assert pv.digest_tree(d) is not None      # the real thing still works
    assert pv.digest_tree(link) is None


def test_a_subdirectory_that_cannot_be_read_has_no_digest(tmp_path, monkeypatch):
    """The other half of the defect this function exists for — and the half
    that had no test until a mutation run said so.

    The original bug was `os.walk`'s default `onerror=None`: it swallows the
    failure and yields nothing, so a tree nobody could read hashed cleanly.
    Two guards close it — `os.lstat(root)` for a root that is not there, and
    `onerror=_raise` for a failure part-way through the walk. Only the first
    was covered: the test above hands in a path that does not exist, and
    `os.lstat` rejects it before `os.walk` is ever called. Deleting
    `onerror=_raise` left all 28 tests green (rule ㊴ — the guard was not in
    the wrong layer, it was simply never reached by any fixture).

    Permission bits cannot stage this: the suite runs as root, which bypasses
    them. Refusing `os.scandir` for one subdirectory does, and it exercises the
    real wiring rather than replacing it — `os.walk` calls `onerror` with
    exactly that error, and `_raise` re-raises it into the `except OSError`.
    The refusal is scoped to a subdirectory on purpose: a root that cannot be
    scanned would not tell this guard apart from the `lstat` one.
    """
    d = _pack(tmp_path)
    assert pv.digest_tree(d) is not None      # readable now, so the only
    real_scandir = os.scandir                 # difference below is the failure
    refused: list[str] = []

    def _refuse_scripts(path, *args, **kwargs):
        if os.fspath(path).endswith("scripts"):
            refused.append(os.fspath(path))
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", _refuse_scripts)

    assert pv.digest_tree(d) is None
    # Recorded rather than assumed, because `is None` on its own does not say
    # which guard produced it: returning None for anything unreadable is this
    # function's contract, so a missing root, a symlink, or a fifo satisfies
    # that assertion too — as would a walk that never reached `scripts` at all.
    # This pins that it did reach it, which is what makes the test about the
    # `onerror` wiring rather than about the `except OSError` underneath it.
    # The exception type cannot be asserted from out here: `digest_tree`
    # swallows it by design, and that is the behaviour being relied on.
    assert refused == [str(d / "scripts")]


# ── the record, and what it is about ────────────────────────────────────────


# ── which branch each consumer is allowed to take ───────────────────────────


async def test_detail_pays_for_a_verdict_and_a_list_does_not(tmp_path, monkeypatch):
    """The split cx's ruling turns on, asserted from the consumers' side.

    `describe_view` runs once per tool in the view, and the authoritative
    answer re-reads every byte of a pack — measured at roughly 300 MB/s, so one
    38 MB pack is 120 ms and a registry of them is seconds before anything
    appears. So the list takes the cheap branch. `detail` is one tool, and it
    is where someone is deciding about that tool, so it pays.

    Both halves matter. If the list ever reported a stored verdict it would be
    claiming a pack is verified while never having looked at its current bytes;
    if detail stopped paying, nothing in the product would ever compare a
    record against reality.
    """
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    src = _installable(tmp_path / "src")

    async def _fake_smoke(spec, path, service, on_snapshot=None):
        if on_snapshot is not None:
            on_snapshot(Path(path))
        return SmokeResult(True, ())

    monkeypatch.setattr(user_packs, "smoke", _fake_smoke)
    await user_packs.register(str(src), registry.default_locator,
                              run_example=True, service=object())

    view = registry.view(None)
    spec = view.tools["regdemo"]

    rows = tool_catalog.describe_view(view, registry.default_locator)
    listed = next(r for r in rows if r["name"] == "regdemo")
    assert listed["verification"]["kind"] == "unassessed"
    assert "state" not in listed["verification"]

    full = tool_catalog.detail(spec, registry.default_locator)
    assert full["verification"]["kind"] == "assessed"
    assert full["verification"]["state"] == "passed"


def test_an_in_tree_tool_has_nothing_to_fingerprint(tmp_path, monkeypatch):
    """Only a registered pack has a directory whose bytes a verdict is about.
    A tool that ships with the product cannot have been swapped under its name,
    so `detail` takes the cheap branch rather than inventing a verdict."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    view = registry.view(None)
    spec = next(s for n, s in view.tools.items()
                if getattr(s, "origin", None) != "user")

    full = tool_catalog.detail(spec, registry.default_locator)

    assert full["verification"]["kind"] == "unassessed"


# ── what registration records, and what removal forgets ─────────────────────


def _installable(root: Path) -> Path:
    """A pack that `inspect` accepts — the stub above does not load.

    Deliberately a real manifest rather than an import from test_pack_smoke:
    that module's fixture exists to exercise the smoke runner and carries the
    bits that needs (a script that writes a product, a `says` line); borrowing
    it would couple two suites that fail for different reasons.
    """
    d = root / "regdemo"
    (d / "scripts").mkdir(parents=True)
    (d / "example").mkdir()
    write_tool_yaml(d, yaml.safe_dump({
        "schema_version": 1, "name": "regdemo", "version": "0.1",
        "label": "Reg Demo", "summary": "a pack that loads",
        "family": ["utility"], "default_binary": "python3",
        "supported_input_extensions": [".tsv"],
        "expected_output_patterns": ["out.tsv"],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [{"name": "threshold", "type": "float", "default": 0.5,
                    "primary": True, "description": "a knob"}],
        "adapter": {
            "kind": "steps",
            "inputs": {"tables": {"suffixes": [".tsv"]}},
            "steps": [{"args": ["binary", "script:scripts/run.py",
                                "input:tables", "output_dir", "const:--threshold", "param:threshold"]}],
        },
    }, sort_keys=False))
    (d / "scripts" / "run.py").write_text("pass\n")
    (d / "example" / "in.tsv").write_text("a\tb\n")
    (d / "example" / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["in.tsv"], "params": {}}))
    return d


async def test_a_pack_whose_example_never_ran_gets_no_record(tmp_path, monkeypatch):
    """Separating data for the gate that decides whether to record at all.

    `register` writes a record only `if smoke_report["ran"]`. Deleting that
    gate reddens nothing, and what hides it is the guard added one commit
    earlier: with no run there is no fingerprint, so the record would carry
    `digest: null`, and `state_of` reads a null digest as `skipped` — the same
    answer it gives when there is no record at all. Two mechanisms, one
    observable result (rule ㊴), and this time the mechanism doing the hiding
    is a guard I had just added: closing one hole opened a new coincidence.

    `presence_of` is where they part company. "No record" and "a record about a
    run that never happened" are different facts, and the catalogue's cheap
    branch reports exactly this one — a list would say evidence exists for a
    pack that executed nothing, which is the collapse this whole file exists
    to prevent, arriving by another door.

    `service` is a bare object on purpose: with no example, `smoke` is never
    called, and passing a real ToolService would suggest it took part.
    """
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    pack = _installable(tmp_path)
    (pack / "example" / "example.yaml").unlink()      # nothing left to run

    reg = await user_packs.register(str(pack), registry.default_locator,
                                    run_example=True, service=object())

    assert reg.outcome == "registered"
    assert reg.smoke["ran"] is False
    assert pv.presence_of("regdemo") == "absent"


async def test_registering_records_the_copy_that_ran_not_the_source(tmp_path, monkeypatch):
    """The reason `smoke` takes a callback at all.

    `smoke` copies the source into a throwaway workspace, runs the example
    there, and deletes the copy; `install` then copies the *source* again.
    Nothing holds those two copies together, so a record fingerprinted after
    the fact would describe bytes that were never executed — "tested A,
    installed B". Fingerprinting inside the callback, while the tested copy
    still exists, is what makes the record about the run.

    Here the two deliberately differ. The honest outcome is not a stored
    `passed` for the installed tree: it is a record that accurately describes
    what ran, which then fails to match what is installed — so there is no
    verdict about the installed pack, which is the truth.
    """
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    src = _installable(tmp_path / "src")

    ran_on = tmp_path / "tested"
    shutil.copytree(src, ran_on)
    (ran_on / "scripts" / "run.py").write_text("# what actually ran\n")
    tested_digest = pv.digest_tree(ran_on)
    source_digest = pv.digest_tree(src)
    assert tested_digest != source_digest          # the fixture is set up right

    async def _fake_smoke(spec, path, service, on_snapshot=None):
        if on_snapshot is not None:
            on_snapshot(ran_on)
        return SmokeResult(True, ())

    monkeypatch.setattr(user_packs, "smoke", _fake_smoke)

    reg = await user_packs.register(str(src), registry.default_locator,
                                    run_example=True, service=object())
    assert reg.outcome == "registered"

    [record] = pv.read_all().values()
    assert record["digest"] == tested_digest
    assert record["digest"] != source_digest

    installed = tool_settings.user_packs_dir() / "regdemo"
    assert pv.state_of("regdemo", installed) == "skipped"


async def test_removing_a_pack_forgets_what_a_run_proved(tmp_path, monkeypatch):
    """Registration refuses a name that is already installed, so removal is the
    only way to reuse one — and therefore the only way a later pack could
    inherit an earlier pack's verdict. Closing it costs one write here; the
    alternative is re-hashing every pack on every read."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    src = _installable(tmp_path / "src")

    async def _fake_smoke(spec, path, service, on_snapshot=None):
        if on_snapshot is not None:
            on_snapshot(Path(path))
        return SmokeResult(True, ())

    monkeypatch.setattr(user_packs, "smoke", _fake_smoke)
    await user_packs.register(str(src), registry.default_locator,
                              run_example=True, service=object())
    assert pv.presence_of("regdemo") == "present"

    await asyncio.to_thread(user_packs.remove, "regdemo")

    assert pv.presence_of("regdemo") == "absent"


def test_a_matching_record_reports_its_verdict(tmp_path):
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path=str(d), root=reg)

    assert pv.state_of("demo", d, root=reg) == "passed"


def test_a_pack_that_changed_since_has_no_evidence(tmp_path):
    """The case the digest exists for. `passed` keyed by name alone would let
    a replaced pack inherit the old pass — the name is the same, and nothing
    else about it is."""
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path=str(d), root=reg)
    (d / "bin" / "run").write_text("#!/bin/sh\nexec something-else\n")

    assert pv.state_of("demo", d, root=reg) == "skipped"


def test_evidence_taken_elsewhere_does_not_travel(tmp_path):
    """Verification is machine- and location-relative (D117: a pack whose
    interpreter existed on the host and not inside the sandbox). A record whose
    install path is not this one is evidence about another installation."""
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path="/somewhere/else/demo", root=reg)

    assert pv.state_of("demo", d, root=reg) == "skipped"


def test_no_record_at_all_is_skipped_not_passed(tmp_path):
    reg = tmp_path / "registry"
    assert pv.state_of("never-registered", tmp_path / "demo", root=reg) == "skipped"


def test_a_record_with_no_digest_is_skipped_not_passed(tmp_path):
    """A record can be written with no digest at all, and this is the one case
    where that is indistinguishable from a match.

    `register` writes the record whenever the example ran, and the digest it
    writes is whatever `digest_tree` returned for the copy — which is None for a
    tree with a symlink, an unreadable entry, or a fifo in it (the three tests
    above). So `digest=None` is a shape that reaches the file, not a
    hypothetical.

    Reading it back, `stored != digest_tree(install_dir)` does the work in every
    case *but* this one: when the installed tree cannot be hashed either, that
    comparison is `None != None` — false — and the stored verdict is returned
    for a pack neither side ever managed to read. `not stored` is what stops it,
    and only a tree that is undigestible at both ends tells the two apart.
    """
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    symlink_or_skip(d / "bin" / "linked", tmp_path / "outside.txt")
    assert pv.digest_tree(d) is None          # undigestible now, as it was then

    pv.record("demo", state="passed", digest=None, install_path=str(d), root=reg)

    assert pv.state_of("demo", d, root=reg) == "skipped"


def test_a_record_written_under_another_protocol_is_unreadable(tmp_path, monkeypatch):
    """Not a mismatch — unreadable. A digest from another protocol cannot be
    compared with one computed now, so it reads as "no matching evidence"
    rather than as "the pack changed"."""
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path=str(d), root=reg)
    monkeypatch.setattr(pv, "DIGEST_VERSION", pv.DIGEST_VERSION + 1)

    assert pv.state_of("demo", d, root=reg) == "skipped"


def _write_record(reg: Path, **fields) -> None:
    """One record, written past `record()`.

    `record()` always stamps the current protocol version and whatever digest
    it is handed, which makes it unable to produce the two shapes below — and
    those two shapes are the only ones that tell certain guards apart from the
    guards that shadow them.
    """
    reg.mkdir(parents=True, exist_ok=True)
    (reg / pv.VERIFICATION_FILE).write_text(
        json.dumps({"schema_version": pv.SCHEMA_VERSION, "packs": {"demo": fields}}),
        encoding="utf-8")


def test_a_foreign_protocol_is_caught_even_when_the_bytes_still_match(tmp_path):
    """Separating data for a guard the digest comparison hides.

    `DIGEST_VERSION` goes *into* the hashed payload, so bumping it changes what
    `digest_tree` returns — which means the comparison one line later already
    rejects a record written under another protocol, and the version check
    reddens nothing when removed. Measured: the whole file stayed green without
    it. The test above does not discriminate either, for the same reason: it
    bumps the version after recording, so both guards fire at once.

    A record whose digest matches what `digest_tree` computes *now* while its
    recorded version does not is the only shape that separates them, and it is
    a shape `record()` cannot write.
    """
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    _write_record(reg, state="passed",
                  digest=pv.digest_tree(d),                 # matches the bytes
                  digest_version=pv.DIGEST_VERSION - 1,     # not this protocol
                  install_path=str(d), reasons=[])

    assert pv.state_of("demo", d, root=reg) == "skipped"


def test_a_state_the_protocol_does_not_define_is_not_passed_through(tmp_path):
    """The last guard in `state_of`, which nothing reached.

    Every other check in that function had already returned by the time a
    record with a matching digest, a current version and the right install path
    arrived — so the whitelist on the way out was never the thing deciding, and
    removing it left the file green. Only a record that satisfies all three
    earlier guards while carrying a state the protocol does not define gets
    there, which again `record()` cannot write: its parameter is typed to the
    three it knows.
    """
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    _write_record(reg, state="definitely-verified",
                  digest=pv.digest_tree(d), digest_version=pv.DIGEST_VERSION,
                  install_path=str(d), reasons=[])

    assert pv.state_of("demo", d, root=reg) == "skipped"


def test_writing_one_pack_leaves_the_others_alone(tmp_path):
    """Read-modify-write under a lock, landing through os.replace — the same
    discipline as tool_settings.set_enabled. Rewriting the document whole is
    how `tool-settings.json` drops any key it does not know about, which is
    one of the reasons this is a separate file."""
    reg = tmp_path / "registry"
    first = _pack(tmp_path / "one")
    second = _pack(tmp_path / "two")
    pv.record("one", state="passed", digest=pv.digest_tree(first),
              install_path=str(first), root=reg)
    pv.record("two", state="failed", digest=pv.digest_tree(second),
              install_path=str(second), reasons=("it exploded",), root=reg)

    assert pv.state_of("one", first, root=reg) == "passed"
    assert pv.state_of("two", second, root=reg) == "failed"
    assert set(pv.read_all(reg)) == {"one", "two"}


def test_a_missing_or_corrupt_file_reads_as_no_evidence(tmp_path):
    reg = tmp_path / "registry"
    assert pv.read_all(reg) == {}
    reg.mkdir(parents=True)
    pv.verification_path(reg).write_text("{not json")
    assert pv.read_all(reg) == {}


def test_changing_the_root_directory_mode_changes_the_digest(tmp_path):
    """The root is the one directory inside no other, so `os.walk` never yields
    it. Version 1 recorded the mode of every subdirectory and every file and
    left out the pack root itself, which meant `chmod` on the root changed
    nothing — the exact blind spot the modes are in the digest to close."""
    d = _pack(tmp_path)
    before = pv.digest_tree(d)
    os.chmod(d, 0o700)

    assert pv.digest_tree(d) != before


# ── "I looked and there is none" vs "I could not look" ──────────────────────


def test_presence_tells_a_missing_record_from_an_unreadable_one(tmp_path):
    """`read_all` collapses no-file, unreadable and malformed into `{}`, which
    is right for `state_of` — all three mean "no evidence I can use" — and
    wrong for a caller that has to say *why* nothing is shown. Rendering "never
    recorded" and "the record file is broken" the same way tells the user
    something the product does not know."""
    reg = tmp_path / "registry"
    d = _pack(tmp_path)

    assert pv.presence_of("demo", root=reg) == "absent"      # nothing written yet

    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path=str(d), root=reg)
    assert pv.presence_of("demo", root=reg) == "present"
    assert pv.presence_of("other", root=reg) == "absent"     # looked, not there

    pv.verification_path(reg).write_text("{not json")
    assert pv.presence_of("demo", root=reg) == "unknown"     # could not look


def test_the_cheap_answer_cannot_claim_a_verdict(tmp_path):
    """What a list of tools can afford, and what it therefore may not say.

    `/api/tools` describes every tool it can see and `find_tools` describes
    every surviving candidate, so anything paid here is paid per tool — and
    hashing is proportional to bytes (~300 MB/s measured; one 38 MB pack is
    120 ms). So the cheap shape exists. The point of this test is that being
    cheap is not allowed to become being optimistic: a stored `passed`
    describes bytes this function never read.
    """
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path=str(d), root=reg)

    cheap = pv.unassessed("demo", root=reg)

    assert cheap["kind"] == "unassessed"
    assert cheap["record_presence"] == "present"
    assert "state" not in cheap          # the whole point: no verdict here


def test_the_two_shapes_are_a_closed_union(tmp_path):
    """Not a state plus a flag. Two adjacent fields — `smoke_state` and
    `smoke_state_recorded`, say — read as near-duplicates, and the next person
    merges them; then "we did not look" renders as "we looked and it was
    fine". Keeping the verdict structurally unreachable from the cheap branch
    is what stops that."""
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    pv.record("demo", state="passed", digest=pv.digest_tree(d),
              install_path=str(d), root=reg)

    cheap = pv.unassessed("demo", root=reg)
    full = pv.assess("demo", d, root=reg)

    assert set(cheap) == {"kind", "record_presence"}
    assert set(full) == {"kind", "state", "basis"}
    assert full["state"] == "passed"


def test_the_authoritative_answer_notices_the_pack_changed(tmp_path):
    """And says what it compared, not just that it is unhappy — `skipped` with
    the two digests beside it is a repairable answer; `skipped` alone is not."""
    reg = tmp_path / "registry"
    d = _pack(tmp_path)
    recorded = pv.digest_tree(d)
    pv.record("demo", state="passed", digest=recorded, install_path=str(d), root=reg)
    (d / "bin" / "run").write_text("#!/bin/sh\nexec something-else\n")

    full = pv.assess("demo", d, root=reg)

    assert full["state"] == "skipped"
    assert full["basis"]["recorded_digest"] == recorded
    assert full["basis"]["digest"] != recorded


def test_presence_of_a_foreign_schema_is_unknown_not_absent(tmp_path):
    """A document this version cannot read is not a document saying "no
    records" — the packs it names may well be recorded."""
    reg = tmp_path / "registry"
    reg.mkdir(parents=True)
    pv.verification_path(reg).write_text(
        '{"schema_version": 999, "packs": {"demo": {}}}')

    assert pv.presence_of("demo", root=reg) == "unknown"
