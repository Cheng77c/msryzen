"""WINFIX-G5: an owned staging directory that holds a hard link of a source is removed.

winpc (fe3cc3ad, data on C: like the work root): ptmprophet's ASCII work directory held
the spectra file as an NTFS hard link of the upstream convert output (three names), and
``remove_staged`` refused the whole directory ("contains source alias"), so the node failed
after its products were already back. A hard link entry inside an owned copy loses only that
directory entry (DEC-137 §3, DEC-140); the source keeps its own name and bytes. Linux hard
links on one filesystem stand in for NTFS here.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from topdown_agent.service import staging


def _owned_dir(root: Path, name: str = "job-1"):
    d = root / name
    d.mkdir(parents=True)
    return d, staging.manifest_of(root, d)


def test_owned_directory_with_source_hardlink_is_removed_source_intact(tmp_path):
    src = tmp_path / "upstream" / "x.mzML"
    src.parent.mkdir()
    src.write_text("<mzML/>")
    work = tmp_path / "work"
    job, ledger = _owned_dir(work)
    os.link(src, job / "x.mzML")
    (job / "sub").mkdir()
    (job / "sub" / "own.txt").write_text("scratch")
    assert os.stat(src).st_nlink == 2
    ino = os.stat(src).st_ino

    assert staging.remove_staged(job, output_root=work, sources=[src], manifest=ledger) is True
    assert not os.path.lexists(job)
    assert src.read_text() == "<mzML/>" and os.stat(src).st_ino == ino
    assert os.stat(src).st_nlink == 1


def test_three_names_like_winpc_only_the_staged_one_goes(tmp_path):
    """Upstream convert output, the node's own workspace link (builder), the staged one."""
    src = tmp_path / "convert" / "s.mzML"
    src.parent.mkdir()
    src.write_text("<mzML/>")
    node = tmp_path / "localize"
    node.mkdir()
    os.link(src, node / "s.mzML")
    work = tmp_path / "work"
    job, ledger = _owned_dir(work)
    os.link(src, job / "s.mzML")
    assert os.stat(src).st_nlink == 3

    staging.remove_staged(job, output_root=work, sources=[src], manifest=ledger)
    assert not os.path.lexists(job)
    assert os.stat(src).st_nlink == 2
    assert os.path.samefile(node / "s.mzML", src) and src.read_text() == "<mzML/>"


def test_source_entry_inside_the_directory_is_still_refused(tmp_path):
    """The alias rule only covers other names: the source's own entry is never deleted."""
    work = tmp_path / "work"
    job, ledger = _owned_dir(work)
    src = job / "x.mzML"
    src.write_text("<mzML/>")
    os.link(src, job / "y.mzML")
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(job, output_root=work, sources=[src], manifest=ledger)
    assert src.read_text() == "<mzML/>" and (job / "y.mzML").exists()


def test_symlinked_source_resolving_into_the_directory_is_still_refused(tmp_path):
    """DEC-151 A1: a source that is a link to a file inside the directory is that file."""
    work = tmp_path / "work"
    job, ledger = _owned_dir(work)
    real = job / "x.mzML"
    real.write_text("<mzML/>")
    src = tmp_path / "link.mzML"
    src.symlink_to(real)
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(job, output_root=work, sources=[src], manifest=ledger)
    assert real.read_text() == "<mzML/>"


def test_alias_that_changed_identity_before_unlink_is_refused(tmp_path, monkeypatch):
    """Checked again right before the unlink: an entry swapped since the inspection stays."""
    src = tmp_path / "upstream" / "x.mzML"
    src.parent.mkdir()
    src.write_text("<mzML/>")
    work = tmp_path / "work"
    job, ledger = _owned_dir(work)
    alias = job / "x.mzML"
    os.link(src, alias)
    real_protect = staging._protect

    def protect_then_swap(*a, **k):
        result = real_protect(*a, **k)
        alias.unlink()
        alias.write_text("someone else's file")
        return result

    monkeypatch.setattr(staging, "_protect", protect_then_swap)
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(job, output_root=work, sources=[src], manifest=ledger)
    assert alias.read_text() == "someone else's file"
    assert src.read_text() == "<mzML/>"


# ---- review (REVIEW-A/B): a directory alias realpath cannot merge is not a hard link ----------

_BIND_CHILD = r'''
import os, subprocess, sys
from pathlib import Path
from topdown_agent.service import staging
work, case = Path(sys.argv[1]), sys.argv[2]
job = work / "job-1"; job.mkdir(parents=True)
ledger = staging.manifest_of(work, job)
if case == "source_through_alias":        # REVIEW-A: the source's path reaches into the job dir by a bind alias
    (job / "x.mzML").write_text("<mzML/>")
    alias = work.parent / "alias"; alias.mkdir()
    subprocess.run(["mount", "--bind", str(job), str(alias)], check=True)
    src = alias / "x.mzML"; real = job / "x.mzML"
else:                                     # REVIEW-B: a bind mount inside the job dir shows the source's directory
    up = work.parent / "up"; up.mkdir(); src = up / "x.mzML"; src.write_text("<mzML/>")
    if case == "bind_inside_job_source_linked_elsewhere":   # nlink 2: only is_source_itself tells them apart
        os.link(src, work.parent / "elsewhere.mzML")
    (job / "mnt").mkdir()
    subprocess.run(["mount", "--bind", str(up), str(job / "mnt")], check=True)
    real = src
try:
    staging.remove_staged(job, output_root=work, sources=[src], manifest=ledger)
    print("REMOVED")
except staging.RemovalRefused as exc:
    print("REFUSED", exc)
print("SOURCE", real.exists() and real.read_text() == "<mzML/>")
print("NLINK", os.stat(real).st_nlink if real.exists() else 0)
'''


@pytest.mark.skipif(shutil.which("unshare") is None, reason="needs unshare for a private bind mount")
@pytest.mark.parametrize("case", ["source_through_alias", "bind_inside_job", "bind_inside_job_source_linked_elsewhere"])
def test_bind_alias_of_the_source_is_refused_and_the_source_stays(tmp_path, case):
    import subprocess
    script = tmp_path / "child.py"
    script.write_text(_BIND_CHILD)
    env = {**os.environ, "PYTHONPATH": str(Path(staging.__file__).resolve().parents[2])}
    done = subprocess.run(["unshare", "-rm", sys.executable, str(script), str(tmp_path / "work"), case],
                          capture_output=True, text=True, timeout=120, env=env)
    if done.returncode and "mount" in done.stderr and "REFUSED" not in done.stdout:
        pytest.skip(f"bind mount not available here: {done.stderr[-200:]}")
    assert "SOURCE True" in done.stdout, done.stdout + done.stderr
    assert "REFUSED" in done.stdout, done.stdout + done.stderr
    if case == "bind_inside_job_source_linked_elsewhere":
        assert "NLINK 2" in done.stdout, done.stdout + done.stderr
