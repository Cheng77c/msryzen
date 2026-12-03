"""Shard, run, and group directory naming tests migrated from test_win_path_budget."""
from __future__ import annotations

import random
import string

from topdown_agent.runtime.run_naming import (
    GROUP_SEG_LEN,
    RUN_SEG_LEN,
    group_dirname,
    run_dirname,
    shard_dirname,
    step_dirname,
)

KEY = "20190329_QX7_JaBa_SA_LC01_col2-50cm_main1_phospho1-1_D8_2-4FX2D2S1PH1fM1_sample16"


def test_shard_dirname_is_stable_short_and_keeps_short_keys():
    assert shard_dirname("run_Q1") == "run_Q1"
    long = shard_dirname(KEY)
    assert long == shard_dirname(KEY)               # same key, same directory
    assert long.startswith(KEY[:12] + "-") and len(long) == 21
    assert step_dirname("convert", None) == "convert"
    assert step_dirname("convert", KEY) == f"convert__{long}"


def test_different_keys_never_share_a_directory():
    rnd = random.Random(7)
    alphabet = string.ascii_letters + string.digits + "_-"
    # Same long prefix: only the hash tells them apart.
    keys = {KEY[:40] + "".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 50)))
            for _ in range(5000)}
    keys |= {"".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 60)))
             for _ in range(5000)}
    names = {shard_dirname(k) for k in keys}
    assert len(names) == len(keys)


def test_a_name_never_ends_in_a_dot_or_space():
    assert not shard_dirname("ab." + "x" * 5 + " " * 7 + "tail" * 5).endswith((".", " "))
    assert not shard_dirname("a" * 11 + "." + "b" * 30).split("-")[0].endswith(".")


def test_run_and_group_names_are_unique_within_a_second():
    from datetime import datetime
    now = datetime(2026, 10, 3, 6, 22, 31)
    a, b = run_dirname("", "a1b2c3", now), run_dirname("", "a1b2c4", now)
    assert a == "261003-062231-a1b2c3" and a != b and len(a) == RUN_SEG_LEN
    assert group_dirname("oneshot-1a2b3c4d", "0123456789ab") == "01234567"
    assert len(group_dirname("oneshot-1a2b3c4d", "0123456789ab")) == GROUP_SEG_LEN
    assert group_dirname("fp-lfq-mbr", "0123456789ab") == "fp-lfq-mbr__01234567"
