"""Directory names under a run, kept short for Windows (DEC-042 a, a2).

A Windows path may be 259 characters (some converters cap at 250) and the product's own
segments counted against it: runs live directly under `.msryzen/runs/<run_id>/`
(what follows is named here).

  run directory    <yymmdd>-<HHMMSS>-<6 hex>            e.g. 261003-062231-a1b2c3
  group directory  <8 hex>  (one-shot), else <template id>__<8 hex>
  step directory   <step>  or  <step>__<shard>          shard: see `shard_dirname`

Only directory names are shortened. File names, shard keys and the way a
product is matched to its shard are untouched.
"""
from __future__ import annotations

import hashlib
from datetime import datetime

#: Length of the run directory segment: `261003-062231-` plus the 6-hex id.
RUN_OID_LEN = 6
RUN_SEG_LEN = len("261003-062231-") + RUN_OID_LEN
#: Length of a one-shot run's group directory.
GROUP_SEG_LEN = 8

_SHARD_PREFIX_LEN = 12
_SHARD_HASH_LEN = 8
#: A key up to this long keeps its own name; longer ones become
#: `<12 chars>-<8 hex>` (21). The cut is below 21 so a verbatim key can never
#: spell the shortened form of another.
_SHARD_VERBATIM_MAX = 20


def run_dirname(label: str, oid: str, now: datetime | None = None) -> str:
    """`<yymmdd>-<HHMMSS>[-<label>]-<oid>`; `oid` makes it unique within a second."""
    ts = (now or datetime.now()).strftime("%y%m%d-%H%M%S")
    return f"{ts}-{label}-{oid}" if label else f"{ts}-{oid}"


def group_dirname(template_id: str, job_group_id: str) -> str:
    """The directory of one workflow run inside its run directory."""
    short = job_group_id[:GROUP_SEG_LEN]
    # A one-shot DAG is `oneshot-<hash>`: the hash says nothing the run
    # directory above and the group id do not.
    return short if template_id.startswith("oneshot-") else f"{template_id}__{short}"


def shard_dirname(key: str) -> str:
    """The directory part naming one shard: the same key always gives the same
    name (reuse and recovery rely on it), and different keys give different
    names up to a 32-bit hash collision."""
    if len(key) <= _SHARD_VERBATIM_MAX:
        return key
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:_SHARD_HASH_LEN]
    # A name may not end in a dot or space on Windows.
    prefix = key[:_SHARD_PREFIX_LEN].rstrip(". ") or "k"
    return f"{prefix}-{digest}"


def step_dirname(step_id: str, shard: str | None) -> str:
    return step_id if shard is None else f"{step_id}__{shard_dirname(shard)}"
