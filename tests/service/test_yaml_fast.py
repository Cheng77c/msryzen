"""yaml_fast.safe_load 与 yaml.safe_load 对仓内全部 YAML 解析结果一致（它只是换了更快的解析器）。"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from topdown_agent import yaml_fast

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted(
    p
    for pattern in ("topdown_agent/**/*.yaml", "toolpacks/**/*.yaml", "templates/**/*.yaml")
    for p in ROOT.glob(pattern)
)


def test_found_the_repo_yaml_files():
    assert len(FILES) > 20


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_same_result_as_safe_load(path):
    text = path.read_text(encoding="utf-8")
    assert yaml_fast.safe_load(text) == yaml.safe_load(text)


def test_uses_the_c_parser_when_libyaml_is_there():
    if not getattr(yaml, "__with_libyaml__", False):
        pytest.skip("no libyaml")
    assert yaml_fast._LOADER is yaml.CSafeLoader


def test_scalars_and_errors_behave_like_safe_load():
    text = "a: 1\nb: 1.5\nc: yes\nd: 2024-01-02\ne: [x, 'y']\nf: ~\n"
    assert yaml_fast.safe_load(text) == yaml.safe_load(text)
    with pytest.raises(yaml.YAMLError):
        yaml_fast.safe_load("a: [unclosed")
    with pytest.raises(yaml.YAMLError):  # 不构造任意对象
        yaml_fast.safe_load("!!python/object/apply:os.system ['echo hi']")
