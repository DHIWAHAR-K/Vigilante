"""Deterministic sentence and window alignment tests (Phase 06 milestone 1)."""

from __future__ import annotations

from app.conversation.alignment import (
    Window,
    split_sentences,
    windows_for_sentences,
)


def texts(sentences: list) -> list[str]:
    return [sentence.text for sentence in sentences]


def test_plain_sentences_split_on_terminal_punctuation() -> None:
    text = "The mill opened in 1902. It closed in 1911. Nobody reopened it."
    assert texts(split_sentences(text)) == [
        "The mill opened in 1902.",
        "It closed in 1911.",
        "Nobody reopened it.",
    ]


def test_abbreviations_and_initials_do_not_split() -> None:
    text = "Dr. E.g. Hale ran the station from 1901 until 1904, i.e. three years."
    assert texts(split_sentences(text)) == [text.strip()]


def test_abbreviations_do_not_leak_into_following_sentence() -> None:
    text = "The team was led by Prof. Ito. The station closed in 1904."
    assert texts(split_sentences(text)) == [
        "The team was led by Prof. Ito.",
        "The station closed in 1904.",
    ]


def test_decimals_are_not_boundaries() -> None:
    text = "The gauge is 3.5 metres wide. It was measured twice."
    assert texts(split_sentences(text)) == [
        "The gauge is 3.5 metres wide.",
        "It was measured twice.",
    ]


def test_ellipsis_runs_do_not_split() -> None:
    text = "The log trails off... then resumes. The end is plain."
    assert texts(split_sentences(text)) == [
        "The log trails off... then resumes.",
        "The end is plain.",
    ]


def test_paragraph_breaks_split_without_punctuation() -> None:
    text = "First paragraph has no stop\n\nSecond paragraph follows"
    assert texts(split_sentences(text)) == [
        "First paragraph has no stop",
        "Second paragraph follows",
    ]


def test_closing_quotes_stay_inside_the_sentence() -> None:
    text = 'He wrote "the mill closed." Then he left. She stayed.'
    assert texts(split_sentences(text)) == [
        'He wrote "the mill closed."',
        "Then he left.",
        "She stayed.",
    ]


def test_text_without_punctuation_is_one_sentence() -> None:
    assert texts(split_sentences("no terminal punctuation at all")) == [
        "no terminal punctuation at all"
    ]


def test_non_bmp_offsets_are_code_points() -> None:
    # The leading emoji is one code point in Python but two UTF-16 units.
    text = "\U0001f30d The reef spans 4 km. Surveys began in 1998."
    sentences = split_sentences(text)
    assert texts(sentences) == [
        "\U0001f30d The reef spans 4 km.",
        "Surveys began in 1998.",
    ]
    assert text[sentences[0].start : sentences[0].end].startswith("\U0001f30d")


def test_sentence_offsets_slice_the_original_text() -> None:
    text = "  Alpha ends here. Beta ends here.  "
    sentences = split_sentences(text)
    for sentence in sentences:
        assert text[sentence.start : sentence.end].strip() == sentence.text


def test_windows_are_bounded_and_adjacent() -> None:
    text = "One. Two. Three. Four. Five."
    sentences = split_sentences(text)
    windows = windows_for_sentences("p", 100, sentences, text, max_sentences=3)
    # sizes 1..3 over five sentences: 5 + 4 + 3 = 12 windows.
    assert len(windows) == 12
    assert windows[0].source_start == 100
    assert windows[0].text == "One."
    three = [w for w in windows if w.sentence_last - w.sentence_first == 2]
    assert three[0].text == "One. Two. Three."
    assert three[0].source_end == 100 + len("One. Two. Three.")


def test_windows_skip_oversized_runs_but_keep_single_sentences() -> None:
    long_sentence = "Word " * 90
    short = "End."
    text = long_sentence + " " + short
    sentences = split_sentences(text)
    windows = windows_for_sentences("p", 0, sentences, text, max_sentences=2, max_code_points=50)
    assert all(
        w.text == "End." or len(w.text) <= 50 or w.sentence_first == w.sentence_last
        for w in windows
    )
    # The overlong single sentence survives so the verifier withholds it.
    assert any(len(w.text) > 50 and w.sentence_first == w.sentence_last for w in windows)
    assert not any(w.sentence_last > w.sentence_first and len(w.text) > 50 for w in windows)


def test_repeated_window_text_keeps_earliest_occurrence() -> None:
    text = "The bell rang twice. The bell rang twice. Later it stopped."
    sentences = split_sentences(text)
    windows = windows_for_sentences("p", 0, sentences, text, max_sentences=1)
    doubles = [w for w in windows if w.text == "The bell rang twice."]
    assert len(doubles) == 1
    assert doubles[0].sentence_first == 0


def test_window_digests_match_their_text() -> None:
    from app.retrieval.corpus import sha256_text

    text = "Alpha. Beta."
    windows = windows_for_sentences("p", 7, split_sentences(text), text, max_sentences=2)
    for window in windows:
        assert window.text_sha256 == sha256_text(window.text)


def test_window_records_keep_offsets_as_separate_fields() -> None:
    text = "Alpha. Beta."
    window = windows_for_sentences("snap:src:0:11", 5, split_sentences(text), text)[0]
    record: dict[str, object] = window.to_record()
    assert record["passage_id"] == "snap:src:0:11"
    assert record["window_start"] == 5
    assert record["window_end"] == 5 + len("Alpha.")


def test_qualifying_context_is_preserved_inside_windows() -> None:
    # A negation or qualifier in the next sentence must stay reachable to the
    # aggregation policy, never dropped by alignment itself.
    text = "The bridge is open to cyclists. It is not open to pedestrians."
    sentences = split_sentences(text)
    windows = windows_for_sentences("p", 0, sentences, text, max_sentences=2)
    assert any("not open to pedestrians" in w.text for w in windows)
    assert Window in windows[0].__class__.__mro__
