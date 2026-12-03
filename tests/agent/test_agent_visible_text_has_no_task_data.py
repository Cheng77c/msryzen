"""Anti-teaching-to-the-test for every agent-visible text beyond the prompt (R1-AGENT7 review).

Skill cards and tool descriptions must not carry task material: the data file names, sample names
and rubric wording of any task file under scripts/e2e/agent_driver/tasks/. The vocabulary is read
from those files, so a new task widens the check by itself. Product-generic names that are the
product's own format (samples.tsv, ...) are allowed."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "scripts/e2e/agent_driver/tasks"
GENERIC = {"samples.tsv", "sample.mzML", "psm.tsv", "annotation.txt", "proteins.fasta"}
_PUNCT = r"[\s，。,；;、：:（）()「」\"“”\-_.·/*`'!?！？\[\]{}|<>=#]+"
NGRAM = 6
#: Rubric 6-grams that are ordinary product language and appear in cards that predate this guard.
#: Each is a generic reporting phrase, not task data; an entry needs the reason written here.
RUBRIC_OK = {
    "结果如实报告": "tool-integration 卡「如实报告」的常规说法",
    "把极少的结果": "result-analysis 卡关于少量结果的常规说法",
}


def _task_lists():
    for f in sorted(TASKS.glob("*.y*ml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        for t in (d.get("tasks") if isinstance(d, dict) else d) or ():
            if isinstance(t, dict):
                yield t


def vocabulary() -> tuple[set[str], set[str]]:
    names: set[str] = set()
    rubric: set[str] = set()
    for t in _task_lists():
        for x in t.get("data") or ():
            dest = x.get("dest") if isinstance(x, dict) else None
            if dest:
                names.update((Path(dest).name, Path(dest).stem))
        for turn in t.get("turns") or ():
            e = turn.get("expect") or {}
            for s in e.get("samples") or ():
                names.update((str(s.get("key")), str(s.get("file"))))
            for k, v in ((e.get("manifest") or {}).get("files") or {}).items():
                names.update((str(k), str(v)))
        for r in t.get("rubric") or ():
            for sg in re.split(_PUNCT, str(r).lower()):
                rubric.update(sg[i:i + NGRAM] for i in range(len(sg) - NGRAM + 1)
                              if re.search(r"[\u4e00-\u9fff]", sg[i:i + NGRAM]) and not sg[i:i + NGRAM].isascii())
    names = {n for n in names if n != "None" and len(n) >= 2 and re.search(r"[0-9._]", n)} - GENERIC
    return names, rubric


def visible_texts() -> dict[str, str]:
    paths = list((ROOT / "topdown_agent/skills").glob("*/SKILL.md")) + list(
        (ROOT / "topdown_agent/agent/tools").glob("*.py")) + [
        ROOT / "topdown_agent/agent/goal.py", ROOT / "topdown_agent/agent/run_wake.py"]
    return {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in paths}


def name_pattern(name: str) -> "re.Pattern[str]":
    """A data name in any spelling: case, the separators . _ - space (or none) between the parts the
    name itself separates, and leading zeros on a number all fold away (HeLa.rep1 = hela_rep1 =
    HeLa rep01). No separator is invented inside a part, so "A1" does not match "-s 1" or "A 1%"."""
    pieces = []
    for part in (x for x in re.split(r"[._\- ]+", name) if x):
        pieces.append("".join(("0*" + t) if t.isdigit() else re.escape(t) for t in re.findall(r"\d+|\D+", part)))
    return re.compile(r"(?<![A-Za-z0-9])" + r"[._\- ]*".join(pieces) + r"(?![A-Za-z0-9])", re.I)


def hits(texts: dict[str, str]) -> list[str]:
    names, rubric = vocabulary()
    pats = {v: name_pattern(v) for v in names}
    out = []
    for p, tx in texts.items():
        out += [f"{p}: {v}" for v, pat in pats.items() if pat.search(tx)]
        flat = re.sub(_PUNCT, "", tx.lower())
        out += [f"{p}: rubric {sg!r}" for sg in rubric if sg in flat and sg not in RUBRIC_OK]
    return sorted(out)


def test_vocabulary_is_read_from_every_task_file() -> None:
    names, rubric = vocabulary()
    for known in ("HeLa.rep1", "Ctrl_1", "A10", "sampleA.mzML", "st_1"):
        assert known in names, known
    assert rubric


def test_skill_cards_and_tool_texts_carry_no_task_data() -> None:
    assert hits(visible_texts()) == []


def _rubric_items() -> list[str]:
    return [str(r) for t in _task_lists() for r in t.get("rubric") or ()]


def _plant(card_extra: str) -> list[str]:
    texts = visible_texts()
    card = "topdown_agent/skills/sample-manifest/SKILL.md"
    return [h for h in hits({**texts, card: texts[card] + f"\n{card_extra}\n"}) if card in h]


def test_the_check_does_catch_planted_task_data() -> None:
    """规矩⑰：把任务里的数据名或评分原话放回卡里，必须报出来；换分隔符、大小写、补零、改一字也一样。"""
    longest = max((r for r in _rubric_items() if re.search(r"[\u4e00-\u9fff]", r)), key=len)
    mid = len(longest) // 2
    one_char_off = longest[:mid] + ("某" if longest[mid] != "某" else "该") + longest[mid + 1:]
    for planted in ("如 HeLa.rep1", "Ctrl_1", "A1/A10", "HeLa_rep1", "hela.rep1", "HeLa rep1", "HeLa-rep01",
                    "Ctrl-1", "ctrl 1", "ST_1", longest, one_char_off):
        assert _plant(planted), planted


def test_ordinary_product_language_is_not_flagged() -> None:
    """误报压到 0：卡里常见的 -s 1、1% FDR、samples 等不是任务数据。"""
    for ok in ("TopPIC -s 1 与 -s 2", "A 1% peptide FDR", "按样本逐个说明文件名与字节数", "sample_key、condition"):
        assert _plant(ok) == [], ok


def test_the_check_covers_the_audit_prompt_and_run_notice() -> None:
    """规矩⑰：审计/目标提示（goal.py）与运行通知（run_wake.py）里放进题面数据名，必须报出来。"""
    texts = visible_texts()
    for f in ("topdown_agent/agent/goal.py", "topdown_agent/agent/run_wake.py"):
        assert f in texts, f
        assert [h for h in hits({**texts, f: texts[f] + "\nHeLa.rep1\n"}) if h.startswith(f)], f
