"""Tests for corpus cleaning safeguards."""

from src.preprocess import clean_text, expand_input_paths


def test_clean_text_discards_wikitext_unknown_placeholder_lines():
    text = "Keep this sentence.\n<unk> contaminated source sentence.\nKeep this too."

    assert clean_text(text) == "Keep this sentence.\nKeep this too."


def test_clean_text_keeps_the_real_word_unknown():
    assert clean_text("The outcome is unknown.") == "The outcome is unknown."


def test_expand_input_paths_expands_wildcards(tmp_path):
    (tmp_path / "first.txt").write_text("First", encoding="utf-8")
    (tmp_path / "second.txt").write_text("Second", encoding="utf-8")

    paths = expand_input_paths([str(tmp_path / "*.txt")])

    assert paths == [tmp_path / "first.txt", tmp_path / "second.txt"]
