"""Anti-teaching-to-the-test check for the prompt text added by AG-1.

The prompt may state general behaviour (cite your numbers, match the stated
scope, look for a template first). It must not carry task material: tool names,
species, data set names, file names or thresholds from the frozen task list or
from the data set registry. The vocabulary is generated from those two files,
so a new task or data set widens the check without anyone remembering to.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

from topdown_agent.agent import goal, run_wake, wake
from topdown_agent.agent.prompts import _TOOL_OVERVIEW, SYSTEM_PROMPT
from topdown_agent.runtime import skills

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "scripts/e2e/agent_driver/tasks/baseline_frozen.yaml"
DATASETS = ROOT / "scripts/e2e/datasets.yml"

_GENERIC_FILENAMES = frozenset({"sample", "samples", "proteins", "protein", "annotation", "annotations"})
_SPECIES_TERMS = (
    "Erwinia",
    "Arabidopsis",
    "subtilis",
    "bsubtilis",
    "human",
    "mouse",
    "HeLa",
    "HEK293T",
    "Jurkat",
    "Calu-3",
    "MCF7",
    "U2OS",
    "DG75",
    "A375",
    "A549",
    "AC16",
    "SARS-CoV-2",
    "大肠杆菌",
    "拟南芥",
    "枯草芽孢杆菌",
    "小鼠",
    "人源",
)


def system_prompt_body(prompt: str = SYSTEM_PROMPT) -> str:
    """Return SYSTEM_PROMPT excluding the dynamically generated tool overview."""
    return prompt.replace(_TOOL_OVERVIEW, "")


def _add_path_terms(vocab: set[str], path_str: str) -> None:
    path = Path(path_str)
    vocab.add(path.name)
    if path.stem.lower() not in _GENERIC_FILENAMES:
        vocab.add(path.stem)


def system_prompt_vocabulary() -> set[str]:
    """Dataset IDs, PXD/MSV codes, sample filenames and species names (L5 D-575)."""
    vocab: set[str] = set(_SPECIES_TERMS)
    frozen = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))["tasks"]
    for t in frozen:
        for d in t.get("data") or ():
            _add_path_terms(vocab, d["dest"])
    for ds in yaml.safe_load(DATASETS.read_text(encoding="utf-8"))["datasets"]:
        vocab.add(ds["id"])
        for field in (ds.get("label", ""), ds.get("id", "")):
            vocab.update(re.findall(r"(?:PXD|MSV)\d+", field, re.IGNORECASE))
        for key in ("raw_files", "fasta", "decoy_fasta"):
            raw = ds.get(key)
            paths = [raw] if isinstance(raw, str) else (raw or ())
            for p in paths:
                _add_path_terms(vocab, p)
    return {v for v in (x.strip() for x in vocab) if len(v) >= 4 or any(ord(c) > 127 for c in v)}


def task_vocabulary() -> set[str]:
    vocab: set[str] = set()
    frozen = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))["tasks"]
    for t in frozen:
        vocab.update(t.get("expect", {}).get("required_tools") or ())
        vocab.update(t.get("allow_tool_names") or ())
        for d in t.get("data") or ():
            stem = Path(d["dest"]).stem
            vocab.add(stem)
            vocab.add(Path(d["dest"]).name)
        vocab.update(re.findall(r"\d+(?:\.\d+)?\s*(?:%|ppm)", t.get("ask", "")))
    for ds in yaml.safe_load(DATASETS.read_text(encoding="utf-8"))["datasets"]:
        vocab.add(ds["id"])
        vocab.update(re.findall(r"PXD\d+", ds.get("label", "")))
        vocab.update(re.findall(r"[A-Z][A-Za-z0-9]{3,}", ds.get("label", "")))
        for key in ("raw_files", "fasta"):
            for p in ([ds[key]] if isinstance(ds.get(key), str) else ds.get(key) or ()):
                vocab.add(Path(p).stem)
    return {v for v in (x.strip() for x in vocab) if len(v) >= 4 or "%" in v or "ppm" in v}


def violations(text: str, vocab: set[str], *, whole_word: bool = False) -> list[str]:
    """Task terms found in ``text``. ``whole_word`` ignores a term inside a longer
    identifier or word and allows the quoted table column ``Mapped Proteins``."""
    if whole_word:
        text = text.replace("`Mapped Proteins`", " ")
    low = text.lower()
    if not whole_word:
        return sorted(v for v in vocab if v.lower() in low)
    edge = r"[A-Za-z0-9_-]"
    return sorted(
        v for v in vocab
        if re.search(rf"(?<!{edge}){re.escape(v.lower())}(?!{edge})", low)
    )


def test_vocabulary_is_generated_from_the_frozen_list_and_the_registry() -> None:
    vocab = task_vocabulary()
    for known in ("msfragger-closed", "diann", "Erwinia", "pxd000001-erwinia", "1%", "10 ppm"):
        assert known in vocab, known


def test_system_prompt_carries_no_task_terms() -> None:
    assert _TOOL_OVERVIEW in SYSTEM_PROMPT
    body = system_prompt_body()
    assert violations(body, system_prompt_vocabulary(), whole_word=True) == []
    for guard in _PATTERN_GUARDS:
        assert not guard.search(body), guard.pattern


def test_the_check_does_catch_a_task_term() -> None:
    vocab = system_prompt_vocabulary()
    body = system_prompt_body()
    for planted in ("pxd000001-erwinia", "PXD000001", "pxd000001.mzML", "Erwinia", "人源"):
        poisoned = body + f"\n{planted}"
        assert planted.lower() in [v.lower() for v in violations(poisoned, vocab, whole_word=True)], planted
    for pattern, sample in zip(_PATTERN_GUARDS, ("kingdom p50", "典型分布", "sources: corpus"), strict=True):
        assert pattern.search(body + f"\n{sample}")
    # _TOOL_OVERVIEW is intentionally excluded from body scans.
    assert system_prompt_body(_TOOL_OVERVIEW + "\nbody") == "\nbody"


def test_system_prompt_does_not_echo_a_frozen_rubric_phrase() -> None:
    """Guard against echoing frozen rubric terms in SYSTEM_PROMPT."""
    assert "概率阈值" not in system_prompt_body()


def test_system_prompt_vocabulary_matches_lowercase_accession_in_id(
    tmp_path: Path, monkeypatch,
) -> None:
    fake_datasets = tmp_path / "datasets.yml"
    fake_datasets.write_text(
        "datasets:\n  - id: msv000099999-demo\n    label: Demo dataset\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "DATASETS", fake_datasets)
    assert "msv000099999" in {v.lower() for v in system_prompt_vocabulary()}


# Platform cards are scanned once they follow the card rules (``metadata.card-type`` set),
# with their references (L5 section 5.3).
_PATTERN_GUARDS = (
    re.compile(r"kingdom\s+p50", re.IGNORECASE),
    re.compile(r"典型分布"),
    re.compile(r"sources:.*corpus", re.IGNORECASE),
)


def platform_card_texts(base_dir: Path | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    root = base_dir if base_dir is not None else skills._DEFAULT_DIR
    for m in skills.discover(base_dir=root).values():
        if m.metadata.get("pack") != "platform" or "card-type" not in m.metadata:
            continue
        parts = [(m.dir / "SKILL.md").read_text(encoding="utf-8")]
        subagent_md = m.dir / "SUBAGENT.md"
        if subagent_md.is_file():
            parts.append(subagent_md.read_text(encoding="utf-8"))
        parts += [p.read_text(encoding="utf-8") for p in sorted(m.dir.glob("references/**/*.md"))]
        out[m.name] = "\n".join(parts)
    return out


def test_the_rewritten_platform_cards_are_scanned() -> None:
    scanned = platform_card_texts()
    assert {"workflow-authoring", "deliverables", "result-analysis", "tool-integration"} <= set(scanned)
    subagent_text = (skills._DEFAULT_DIR / "tool-integration" / "SUBAGENT.md").read_text(encoding="utf-8")
    assert subagent_text in scanned["tool-integration"]


def test_platform_card_scan_catches_task_term_in_subagent_md(tmp_path: Path) -> None:
    card_dir = tmp_path / "tool-integration"
    card_dir.mkdir()
    (card_dir / "SKILL.md").write_text(
        "---\n"
        "name: tool-integration\n"
        "description: Neutral integration skill.\n"
        "metadata:\n"
        "  pack: platform\n"
        "  card-type: procedure\n"
        "---\n\n"
        "## 何时使用\n\n- 通用步骤。\n",
        encoding="utf-8",
    )
    (card_dir / "SUBAGENT.md").write_text("## 何时使用\n\n- 使用 msfragger-closed 处理。\n", encoding="utf-8")
    scanned = platform_card_texts(base_dir=tmp_path)
    assert violations(scanned["tool-integration"], task_vocabulary(), whole_word=True) == ["msfragger-closed"]


def test_platform_cards_carry_no_task_terms() -> None:
    vocab = task_vocabulary()
    hits = {
        name: violations(text, vocab, whole_word=True)
        for name, text in platform_card_texts().items()
    }
    assert {n: h for n, h in hits.items() if h} == {}


def test_platform_cards_carry_no_corpus_statistics() -> None:
    hits = {
        name: [p.pattern for p in _PATTERN_GUARDS if p.search(text)]
        for name, text in platform_card_texts().items()
    }
    assert {n: h for n, h in hits.items() if h} == {}


def test_the_whole_word_check_still_catches_a_planted_term() -> None:
    vocab = task_vocabulary()
    for planted in ("msfragger-closed", "Erwinia", "human_lfq", "1%", "toppic"):
        text = f"读完预检再跑 {planted}，然后看 propose_samples、sample-manifest 与 usage。"
        found = [v.lower() for v in violations(text, vocab, whole_word=True)]
        assert planted.lower() in found, planted
        assert "sample" not in found and "sage" not in found


def test_platform_card_scan_exempts_only_the_quoted_column_name() -> None:
    vocab = task_vocabulary()
    column = "读取 `Mapped Proteins` 列。"
    assert violations(column, vocab, whole_word=True) == []
    assert "proteins" in violations(column + " Proteins", vocab, whole_word=True)
    assert "Erwinia" in violations(column + " `Erwinia`", vocab, whole_word=True)


def wake_template_texts() -> dict[str, str]:
    """Return all wake notice, payload, objective-block, and goal-block templates for leakage scanning."""
    sample_facts = {
        "event": "final",
        "request_id": "req-1",
        "job_id": "job-1",
        "job_kind": "workflow",
        "name": "deconv",
        "status": "COMPLETED",
        "output_path": ".msryzen/runs/job-1",
        "acceptance": ["Check output"],
        "user_message_index": 1,
    }
    return {
        "wake_continue_zh": wake.render_wake_message(
            wake.WakePlan(deliver="run", mode="continue", objective=True),
            sample_facts,
            lang="zh",
            objective="Analyze dataset",
        )["content"],
        "wake_continue_en": wake.render_wake_message(
            wake.WakePlan(deliver="run", mode="continue", objective=True),
            sample_facts,
            lang="en",
            objective="Analyze dataset",
        )["content"],
        "wake_report_zh": wake.render_wake_message(
            wake.WakePlan(deliver="run", mode="report", objective=False),
            sample_facts,
            lang="zh",
            objective="Analyze dataset",
        )["content"],
        "wake_report_en": wake.render_wake_message(
            wake.WakePlan(deliver="run", mode="report", objective=False),
            sample_facts,
            lang="en",
            objective="Analyze dataset",
        )["content"],
        "wake_objective_trunc_zh": wake.objective_block("X" * 3000, lang="zh", user_message_index=1),
        "wake_objective_trunc_en": wake.objective_block("X" * 3000, lang="en", user_message_index=1),
        "wake_conversion_historical": wake._render_payload({
            "task_id": "c1",
            "submitted_at": "t1",
            "completed_at": "t2",
            "result": {"status": "failed"},
            "newer_result": {"status": "converted"},
        }),
        "wake_samples_confirmed": wake._render_payload({
            "event": "samples_confirmed",
            "manifest_id": "sm-1",
            "version": 1,
            "n_samples": 2,
            "status": "CONFIRMED",
        }),
        "wake_progress": run_wake.midrun_text({"steps_finished": 1, "steps_total": 2, "elapsed_minutes": 5}),
        "wake_notice_ordinary": run_wake.notice_text("{}"),
        "goal_prompt_block": goal.prompt_block({"objective": "Analyze dataset", "budget": {}}),
        "goal_continuation_prompt": goal.continuation_prompt({"objective": "Analyze dataset", "budget": {}}),
        "goal_wrapup_completed": goal.wrapup_prompt({
            "objective": "Analyze dataset", "status": "completed", "budget": {},
        }),
        "goal_wrapup_waiting": goal.wrapup_prompt({
            "objective": "Analyze dataset", "status": "waiting_user", "wait_kind": "no_progress", "budget": {},
        }),
    }


def test_wake_and_objective_templates_carry_no_task_terms() -> None:
    vocab = system_prompt_vocabulary()
    hits = {
        name: violations(text, vocab, whole_word=True)
        for name, text in wake_template_texts().items()
    }
    assert {name: hit for name, hit in hits.items() if hit} == {}


def test_wake_and_objective_templates_carry_no_corpus_statistics() -> None:
    hits = {
        name: [p.pattern for p in _PATTERN_GUARDS if p.search(text)]
        for name, text in wake_template_texts().items()
    }
    assert {name: hit for name, hit in hits.items() if hit} == {}


def test_wake_template_scan_catches_planted_term_and_pattern() -> None:
    vocab = system_prompt_vocabulary()
    base = wake_template_texts()["wake_continue_zh"]
    for planted in ("pxd000001-erwinia", "PXD000001", "pxd000001.mzML", "Erwinia", "人源"):
        found = [v.lower() for v in violations(f"{base}\n{planted}", vocab, whole_word=True)]
        assert planted.lower() in found, planted
    for pattern, sample in zip(_PATTERN_GUARDS, ("kingdom p50", "典型分布", "sources: corpus"), strict=True):
        assert pattern.search(f"{base}\n{sample}")
