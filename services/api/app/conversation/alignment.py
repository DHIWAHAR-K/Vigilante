"""Deterministic sentence boundaries and bounded adjacent-sentence windows.

The Phase 05 diagnostic showed the verifier approves verbatim sentences inside
short premises but loses them inside long passages: 103/103 sentences alone,
20/103 with the full passage. This module never retunes the verifier. It splits
one canonical passage into deterministic sentences and rebuilds bounded
adjacent-sentence windows over them.

Identity rules:

- The passage ID, its digest and its original source offsets stay canonical
  and unchanged. Window offsets are separate fields mapped onto the original
  source text through the passage start, never a new passage identity.
- Sentences are zero-based half-open code point ranges inside the passage
  text; windows are contiguous sentence runs mapped to absolute source offsets.
- Splitting is deterministic: terminal punctuation followed by whitespace or
  the end of text, with decimals, abbreviations, single initials, ellipses and
  paragraph breaks handled by fixed rules. There is no model in the loop.
- Identical window text within one passage keeps only the earliest window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.conversation import ALIGNMENT_VERSION
from app.retrieval.corpus import sha256_text
from app.retrieval.ranking import RetrievalIndex

DEFAULT_MAX_WINDOW_SENTENCES = 3
DEFAULT_MAX_WINDOW_CODE_POINTS = 240

# Tokens that never end a sentence when directly followed by a period and
# whitespace. Compared case-insensitively, without the period.
ABBREVIATIONS = frozenset(
    {
        "approx",
        "capt",
        "cf",
        "col",
        "dr",
        "e.g",
        "etc",
        "fig",
        "gen",
        "i.e",
        "jr",
        "lt",
        "mr",
        "mrs",
        "ms",
        "no",
        "nos",
        "prof",
        "sr",
        "st",
        "v",
        "vs",
    }
)

# Characters allowed between terminal punctuation and the whitespace that
# completes a boundary (closing quotes and brackets).
_CLOSERS = "\"'\u201d\u2019\u2019)]}\u00bb"

_WORD_BEFORE_PERIOD = re.compile(r"(\w+)[.\u2026]*$", re.UNICODE)
_PARAGRAPH_SPLIT = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True)
class Sentence:
    """One zero-based half-open code point range inside the passage text."""

    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Window:
    """One bounded adjacent-sentence window mapped onto the source text."""

    passage_id: str
    source_start: int
    source_end: int
    sentence_first: int
    sentence_last: int
    text: str
    text_sha256: str

    def to_record(self) -> dict[str, Any]:
        """Serialize with window offsets as separate fields."""
        return {
            "passage_id": self.passage_id,
            "window_start": self.source_start,
            "window_end": self.source_end,
            "sentence_first": self.sentence_first,
            "sentence_last": self.sentence_last,
            "text": self.text,
            "text_sha256": self.text_sha256,
        }


def _ends_sentence(text: str, index: int) -> int | None:
    """Return the sentence end offset if ``text[index]`` closes a sentence.

    The returned offset is exclusive and includes any closing quotes that
    directly follow the terminal punctuation.
    """
    character = text[index]
    if character not in ".!?":
        return None
    if index + 1 < len(text) and text[index + 1] == ".":
        # Ellipsis runs and ".." never close a sentence on their own.
        return None
    cursor = index + 1
    while cursor < len(text) and text[cursor] in _CLOSERS:
        cursor += 1
    if cursor < len(text) and not text[cursor].isspace():
        return None
    # A boundary also requires the next sentence to start like one: the next
    # non-whitespace character must not be a lowercase letter, so "off... then
    # resumes" and other lowercase continuations never split.
    after = cursor
    while after < len(text) and text[after].isspace():
        after += 1
    if after < len(text) and text[after].isalpha() and text[after].islower():
        return None
    if character != ".":
        return cursor
    # Period-specific suppressions.
    before = _WORD_BEFORE_PERIOD.search(text[:index])
    if before is not None:
        token = before.group(1)
        if token.casefold() in ABBREVIATIONS:
            return None
        if len(token) == 1 and token.isalpha():
            # Single initials such as "J." do not end a sentence.
            return None
    return cursor


def split_sentences(text: str) -> list[Sentence]:
    """Split one passage into deterministic sentence ranges.

    Paragraph breaks (a blank line) always end a sentence. Text without any
    terminal punctuation becomes a single sentence per paragraph.
    """
    sentences: list[Sentence] = []
    # Each paragraph is the text between blank-line boundaries; a paragraph
    # break always ends a sentence.
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for match in _PARAGRAPH_SPLIT.finditer(text):
        ranges.append((cursor, match.start()))
        cursor = match.end()
    ranges.append((cursor, len(text)))

    def push(start: int, end: int) -> None:
        stripped = text[start:end].lstrip()
        if not stripped:
            return
        offset = start + (end - start - len(stripped))
        sentences.append(
            Sentence(index=len(sentences), start=offset, end=end, text=stripped.rstrip())
        )

    for paragraph_start, paragraph_end in ranges:
        if paragraph_end <= paragraph_start:
            continue
        sentence_start = paragraph_start
        index = paragraph_start
        while index < paragraph_end:
            end = _ends_sentence(text, index)
            if end is not None and end <= paragraph_end:
                push(sentence_start, end)
                sentence_start = end
            index += 1
        push(sentence_start, paragraph_end)
    return sentences


def windows_for_sentences(
    passage_id: str,
    passage_start: int,
    sentences: list[Sentence],
    passage_text: str,
    *,
    max_sentences: int = DEFAULT_MAX_WINDOW_SENTENCES,
    max_code_points: int = DEFAULT_MAX_WINDOW_CODE_POINTS,
) -> list[Window]:
    """Build bounded adjacent-sentence windows over one passage's sentences.

    Every contiguous run of one to ``max_sentences`` sentences is a window,
    except that a run whose text exceeds ``max_code_points`` is skipped and
    single sentences are always kept, even overlong ones, so the verifier can
    withhold them explicitly. Identical window text within the passage keeps
    only the earliest window.
    """
    if max_sentences < 1:
        raise ValueError("max_sentences must be at least 1")
    windows: list[Window] = []
    seen_texts: set[str] = set()
    for size in range(1, max_sentences + 1):
        for first in range(len(sentences) - size + 1):
            last = first + size - 1
            head = sentences[first]
            tail = sentences[last]
            text = passage_text[head.start : tail.end].strip()
            if not text:
                continue
            if size > 1 and len(text) > max_code_points:
                continue
            if text in seen_texts:
                continue
            seen_texts.add(text)
            windows.append(
                Window(
                    passage_id=passage_id,
                    source_start=passage_start + head.start,
                    source_end=passage_start + tail.end,
                    sentence_first=head.index,
                    sentence_last=tail.index,
                    text=text,
                    text_sha256=sha256_text(text),
                )
            )
    windows.sort(key=lambda window: (window.sentence_first, window.sentence_last))
    return windows


def align_passage(
    index: RetrievalIndex,
    passage_id: str,
    *,
    max_sentences: int = DEFAULT_MAX_WINDOW_SENTENCES,
    max_code_points: int = DEFAULT_MAX_WINDOW_CODE_POINTS,
) -> list[Window]:
    """Align one canonical passage from the active index.

    The passage is reopened through the index so the digest is verified before
    any window is built; a corrupt passage never yields windows.
    """
    from app.retrieval.answer import show

    record = show(index, passage_id)
    passage = index.passages[passage_id]
    sentences = split_sentences(record["text"])
    return windows_for_sentences(
        passage_id,
        int(passage["start"]),
        sentences,
        record["text"],
        max_sentences=max_sentences,
        max_code_points=max_code_points,
    )


__all__ = [
    "ABBREVIATIONS",
    "ALIGNMENT_VERSION",
    "Sentence",
    "Window",
    "align_passage",
    "split_sentences",
    "windows_for_sentences",
]
