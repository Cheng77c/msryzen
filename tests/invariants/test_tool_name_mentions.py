"""Platform files mention no registered tool beyond the shrinking baseline (tool-pack P2, CLAUDE D6)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _checker():
    path = REPO / "ci" / "check_tool_name_mentions.py"
    spec = importlib.util.spec_from_file_location("check_tool_name_mentions", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CHECK = _checker()
BASELINE = json.loads((REPO / CHECK.BASELINE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def found() -> dict[str, int]:
    return CHECK.count(REPO)


def test_no_file_mentions_tools_more_than_its_baseline(found):
    assert CHECK.over_baseline(found, BASELINE) == []


def test_the_baseline_is_tight(found):
    """A file that lost mentions has its entry lowered (``--shrink``), so they cannot creep back."""
    loose = {rel: (n, found.get(rel, 0)) for rel, n in BASELINE.items() if n > found.get(rel, 0)}
    assert loose == {}


def test_the_baseline_is_empty():
    assert BASELINE == {}


def _fake_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    packs = tmp_path / "packs"
    (packs / "toppic-suite" / "1.0" / "tools" / "toppic").mkdir(parents=True)
    (packs / "toppic-suite" / "1.0" / "tools" / "toppic" / "meta.yml").write_text(
        "id: toppic\nbinary:\n  program: toppic\n",
    )
    (packs / "diann" / "1.0" / "tools" / "diann").mkdir(parents=True)
    (packs / "diann" / "1.0" / "tools" / "diann" / "meta.yml").write_text(
        "id: diann\nrecipe:\n  recipe_aliases: [dia-nn]\n",
    )
    (packs / "ionquant" / "1.0" / "tools" / "ionquant").mkdir(parents=True)
    (packs / "ionquant" / "1.0" / "tools" / "ionquant" / "meta.yml").write_text(
        "id: ionquant\nviewer:\n  recipe_aliases: [fragpipe]\n",
    )
    (tmp_path / ".gitignore").write_text("node_modules/\nout/\n")
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    return tmp_path


def test_a_new_mention_in_any_platform_format_is_found(tmp_path):
    """T-5: the check turns red on prose, JSON, TypeScript and shell, not only Python branches."""
    repo = _fake_repo(tmp_path, {
        "topdown_agent/agent/prompts.py": 'PROMPT = "Run TopPIC on the spectra."\n',
        "topdown_agent/schemas/edges.json": '{"from": "toppic"}\n',
        "agent-chat-ui/src/labels.ts": 'export const L = "DIA-NN";\n',
        "deploy/linux/fetch.sh": "fetch diann\n",
        "desktop/src/main/paths.js": "const P = 'a\\ntoppic';\n",       # after an escape
        "packs/_formats/types.yaml": "Use TopPIC.\n",                  # shared formats pack
        "topdown_agent/agent/test_helpers.py": "NAME = 'toppic'\n",     # not a test tree
        "topdown_agent/skills/x/build/card.md": "Use TopPIC.\n",        # not build output
        "deploy/windows/Bundle.PS1": "Copy-Item diann\n",
    })
    found = CHECK.count(repo)
    assert found == {
        "agent-chat-ui/src/labels.ts": 1,
        "deploy/linux/fetch.sh": 1,
        "deploy/windows/Bundle.PS1": 1,
        "desktop/src/main/paths.js": 1,
        "packs/_formats/types.yaml": 1,
        "topdown_agent/agent/prompts.py": 1,
        "topdown_agent/agent/test_helpers.py": 1,
        "topdown_agent/schemas/edges.json": 1,
        "topdown_agent/skills/x/build/card.md": 1,
    }
    assert len(CHECK.over_baseline(found, {})) == 9


@pytest.mark.parametrize("rel, text", [
    ("packs/toppic-suite/1.0/meta.yml", "toppic\n"),                  # suite packs own tool names
    ("agent-chat-ui/node_modules/x/index.ts", "toppic\n"),            # untracked dependencies
    ("desktop/out/main.js", "toppic\n"),                              # untracked build output
    ("topdown_agent/tests/x.py", "toppic\n"),
    ("agent-chat-ui/src/__tests__/a.ts", "toppic\n"),                 # tests
    ("agent-chat-ui/src/a.test.ts", "toppic\n"),
    ("topdown_agent/agent/notes.py", "toppicx toppic_dir mytoppic\n"),  # part of a longer word
])
def test_what_is_outside_the_check_is_not_counted(tmp_path, rel, text):
    assert CHECK.count(_fake_repo(tmp_path, {rel: text})) == {}


def test_shrink_lowers_and_drops_entries_but_never_raises_or_adds():
    baseline = {"a.py": 5, "b.py": 2, "c.py": 3}
    found = {"a.py": 3, "b.py": 4, "d.py": 1}
    assert CHECK.shrink(found, baseline) == {"a.py": 3, "b.py": 2}


def test_skills_exempt_explicit_tool_id_refs_but_still_count_bare_mentions(tmp_path):
    """05-tool-packs §10: topdown_agent/skills/ allows tool:<id>, never bare names or aliases."""
    repo = _fake_repo(tmp_path, {
        "topdown_agent/skills/routing/SKILL.md": (
            "Use `tool:toppic` and tool:diann (tool:toppic's output).\n"
        ),
        "topdown_agent/skills/mixed/SKILL.md": (
            "Good: tool:toppic. Bare: TopPIC and DIA-NN.\n"
        ),
        "topdown_agent/skills/invalid_refs/SKILL.md": (
            "Wrong case tool:TopPIC, alias tool:dia-nn, prefix mytool:toppic, suffix tool:toppic-extra.\n"
        ),
        "topdown_agent/agent/prompts.py": 'PROMPT = "Use tool:toppic here."\n',
    })
    found = CHECK.count(repo)
    assert found == {
        "topdown_agent/skills/mixed/SKILL.md": 2,
        "topdown_agent/skills/invalid_refs/SKILL.md": 4,
        "topdown_agent/agent/prompts.py": 1,
    }


def test_exact_fixture_whitelist_exempts_listed_paths_and_rejects_siblings(tmp_path):
    """§12 #58: only exact whitelisted fixture paths are exempt; sibling files still fail."""
    repo = _fake_repo(tmp_path, {
        "deploy/windows/vm/rounds/baselines/l1.json": '{"toppic": "PASS"}\n',
        "deploy/windows/vm/rounds/baselines/unlisted.json": '{"toppic": "PASS"}\n',
        "topdown_agent/schemas/contracts/fixtures/api-tools/list.json": '{"tool": "toppic"}\n',
        "topdown_agent/schemas/contracts/fixtures/api-tools/extra.json": '{"tool": "toppic"}\n',
    })
    assert CHECK.count(repo) == {
        "deploy/windows/vm/rounds/baselines/unlisted.json": 1,
        "topdown_agent/schemas/contracts/fixtures/api-tools/extra.json": 1,
    }


def test_fragpipe_exempt_only_as_external_format_or_suite_identifier(tmp_path):
    """§12 #59: fragpipe is exempt as external format/suite id, never for setup/paths/bare/other tools."""
    repo = _fake_repo(tmp_path, {
        "topdown_agent/api/ok_format.py": (
            'FORMATS = ("samples.tsv", "fragpipe")\n'
            'if format == "fragpipe": name = "fragpipe-files.fp-manifest"\n'
            '# FragPipe manifest and FragPipe workflow and Migrated from FragPipe\n'
        ),
        "agent-chat-ui/src/ok_ui.ts": (
            'export type ExportFormat = "samples.tsv" | "fragpipe";\n'
            'const k = "samples.export.fragpipe";\n'
            'const m = "The steps do not connect in a FragPipe pipeline.";\n'
        ),
        "topdown_agent/api/bad_setup.py": (
            'SCENARIO = "bottomup-fragpipe"\n'
            'MODULE = "fragpipe-open"\n'
            'DIR = "/opt/fragpipe"\n'
            'if tool == "fragpipe": pass\n'
        ),
        "topdown_agent/api/bad_other_tool.py": (
            'if format == "toppic": pass\n'
            '# TopPIC manifest and TopPIC workflow\n'
        ),
    })
    assert CHECK.count(repo) == {
        "topdown_agent/api/bad_setup.py": 4,
        "topdown_agent/api/bad_other_tool.py": 3,
    }


def test_skills_exempt_citations_frontmatter_meta_and_user_keywords_only(tmp_path):
    """§12 #59: skills exempt URLs, paper citations, frontmatter name/tool/primary-tool, and user keywords."""
    repo = _fake_repo(tmp_path, {
        "topdown_agent/skills/good/SKILL.md": (
            "---\n"
            "name: toppic\n"
            "description: Analyze with tool:toppic.\n"
            "metadata:\n"
            "  tool: \"toppic\"\n"
            "  primary-tool: \"diann\"\n"
            "---\n"
            "Docs: https://github.com/vdemichev/DiaNN/blob/1.8.1/README.md\n"
            "| 关键词（中/英） | 锁定管线 |\n"
            "| --- | --- |\n"
            "| TopPIC / DIA-NN | tool:toppic 管线 |\n"
            "- 反问一次：「可走 TopPIC（默认）或 tool:diann。」\n"
            "## References\n"
            "- Demichev V, Messner CB. 2020. DIA-NN: neural networks for proteomics. *Nat Methods*.\n"
        ),
        "topdown_agent/skills/good/references/citations.md": (
            "# Citations\n"
            "- Demichev V, Messner CB. 2020. DIA-NN: neural networks for proteomics. *Nat Methods*.\n"
        ),
        "topdown_agent/skills/bad_cli/SKILL.md": (
            "---\n"
            "name: demo\n"
            "description: Run TopPIC directly.\n"
            "---\n"
            "```bash\n"
            "diann --fasta-search\n"
            "```\n"
            "| 关键词（中/英） | 锁定管线 |\n"
            "| --- | --- |\n"
            "| TopPIC | TopPIC 管线 |\n"
            "- Not a citation: DIA-NN is fast.\n"
        ),
    })
    assert CHECK.count(repo) == {
        "topdown_agent/skills/bad_cli/SKILL.md": 4,
    }


def test_counterexamples_for_citation_tuple_and_tool_format_are_not_exempted(tmp_path):
    """Counterexample audit: citations only in citations.md/References; no tuple or tool_format bypass."""
    repo = _fake_repo(tmp_path, {
        "topdown_agent/skills/leak_cite/SKILL.md": (
            "## Workflow\n"
            "- Step A. Run toppic and diann --fasta-search on 2024 datasets.\n"
        ),
        "topdown_agent/api/leak_tuple.py": "TOOLS = (topdown, FragPipe)\n",
        "topdown_agent/api/leak_fmt.py": 'if tool_format == "fragpipe":\n    pass\n',
        "topdown_agent/skills/ok_paren/SKILL.md": "| Experimental DDA (tool:easypqp, FragPipe) |\n",
    })
    assert CHECK.count(repo) == {
        "topdown_agent/skills/leak_cite/SKILL.md": 2,
        "topdown_agent/api/leak_tuple.py": 1,
        "topdown_agent/api/leak_fmt.py": 1,
    }
