"""File name normalization preserves existing names and rejects unsafe new ones."""
import pytest


@pytest.mark.parametrize(
    ("raw", "expected", "changed"),
    [("plain.txt", "plain.txt", False), ("dir/file.txt", "file.txt", True),
     ("e\u0301.txt", "é.txt", True), ("a\x00\x1f\x7fb.txt", "a___b.txt", True),
     ("file.  ", "file", True), ("中" * 85, "中" * 85, False)],
)
def test_normalize_name_table(raw, expected, changed):
    from topdown_agent.workspace.names import normalize_name

    result = normalize_name(raw)
    assert (result.name, result.changed) == (expected, changed)


@pytest.mark.parametrize(("raw", "code"), [("中" * 86, "NAME_TOO_LONG"), (". ", "NAME_EMPTY")])
def test_normalize_name_rejects_overlong_or_empty(raw, code):
    from topdown_agent.workspace.names import NameValidationError, normalize_name

    with pytest.raises(NameValidationError) as caught:
        normalize_name(raw)
    assert caught.value.code == code


def test_normalize_name_rejects_unpaired_surrogate():
    from topdown_agent.workspace.names import NameValidationError, normalize_name

    with pytest.raises(NameValidationError) as caught:
        normalize_name("new\udc80.txt")
    assert caught.value.code == "INVALID_NAME"


def test_name_key_uses_unicode_nfc_and_casefold():
    from topdown_agent.workspace.names import name_key

    assert name_key("É.TXT") == name_key("e\u0301.txt")
