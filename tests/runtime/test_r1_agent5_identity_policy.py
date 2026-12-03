"""R1-AGENT5 fix round 1: what the platform adds to msconvert's call is part of its identity.

54b5c732 made msconvert pass ``--outfile <input name>`` for one mzML. That is in no
parameter, so a result from before the change (named after the file's internal
source name) kept the same identity and a thread reused it, with the name clash
the change was meant to end. The identity now carries the policy that was in force.
"""
from __future__ import annotations

from dataclasses import replace

from topdown_agent.runtime import identity as ident
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.specs import TOOL_SPECS


def _doc(spec, tmp_path):
    f = tmp_path / "a.mzML"
    f.write_text("<mzML/>")
    ins = [InputSpec(path=str(f), input_type=InputType.PRIMARY, name="a.mzML")]
    return ident.build_identity(spec, {}, ins, ident.Runtime("/bin/true", None, spec.version))


def test_msconvert_identity_names_the_output_naming_policy(tmp_path):
    spec = TOOL_SPECS["msconvert"]
    assert spec.identity_policy
    doc = _doc(spec, tmp_path)
    assert doc["policy"] == spec.identity_policy and doc["key"]


def test_a_result_made_before_the_policy_is_not_reused(tmp_path):
    spec = TOOL_SPECS["msconvert"]
    before = _doc(replace(spec, identity_policy=""), tmp_path)        # what 54b5c732 and earlier stored
    now = _doc(spec, tmp_path)
    assert "policy" not in before
    assert before["key"] != now["key"] and before["run_key"] != now["run_key"]
    assert not ident.same_identity(before, now)


def test_a_tool_without_a_policy_keeps_its_identity(tmp_path):
    spec = TOOL_SPECS["topfd"]
    assert spec.identity_policy == ""
    assert "policy" not in _doc(spec, tmp_path)


def test_labelquant_result_made_before_the_corrected_copy_is_not_reused(tmp_path):
    """Before, a renumbered mzML gave all-zero channels with exit 0; that result must not match now."""
    spec = TOOL_SPECS["labelquant"]
    assert spec.identity_policy == "index-corrected-copy:1"
    before = _doc(replace(spec, identity_policy=""), tmp_path)
    now = _doc(spec, tmp_path)
    assert "policy" not in before and now["policy"] == spec.identity_policy
    assert not ident.same_identity(before, now) and before["run_key"] != now["run_key"]


def _msconvert_zlib_off_doc(spec, tmp_path):
    f = tmp_path / "a.mzML"
    f.write_text("<mzML/>")
    ins = [InputSpec(path=str(f), input_type=InputType.PRIMARY, name="a.mzML")]
    return ident.build_identity(spec, {"zlib": False}, ins, ident.Runtime("/bin/true", None, spec.version))


def test_msconvert_zlib_off_run_from_before_the_flag_was_sent_is_not_reused(tmp_path):
    """Before, zlib=false sent no flag and the product was zlib anyway; argv is not part of
    the identity, so only the policy version tells that run apart from a correct one."""
    spec = TOOL_SPECS["msconvert"]
    assert spec.identity_policy == "outfile-input-name:2"
    old = _msconvert_zlib_off_doc(replace(spec, identity_policy="outfile-input-name:1"), tmp_path)
    now = _msconvert_zlib_off_doc(spec, tmp_path)
    assert old["key"] != now["key"] and old["run_key"] != now["run_key"]
    assert not ident.same_identity(old, now)
