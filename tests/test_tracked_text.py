import re

import pytest

from pocket_tts_timestamped.models.text_chunking import prepare_tracked_text_prompt, track_chunks
from pocket_tts_timestamped.models.tracked_text import TrackedText


def _pairs(tracked: TrackedText) -> list[tuple[str, int | None]]:
    return list(zip(tracked.text, tracked.origins))


def test_source_and_inserted_text() -> None:
    assert _pairs(TrackedText.source("ab")) == [("a", 0), ("b", 1)]
    assert _pairs(TrackedText.inserted("..", 4)) == [(".", 4), (".", 4)]
    with pytest.raises(ValueError, match="one origin per character"):
        TrackedText("ab", (0,))


@pytest.mark.parametrize(
    ("text", "old", "new"),
    [("a  b   c", "  ", " "), ("a;b;", ";", ","), ("ab", "b", "xyz"), ("aaa", "aa", "b")],
)
def test_replace_matches_str_replace(text: str, old: str, new: str) -> None:
    tracked = TrackedText.source(text).replace(old, new)
    assert tracked.text == text.replace(old, new)


def test_replacement_characters_come_from_the_replaced_ones() -> None:
    assert _pairs(TrackedText.source("a  b").replace("  ", " ")) == [("a", 0), (" ", 1), ("b", 3)]
    assert _pairs(TrackedText.source("ab").replace("b", "xy")) == [("a", 0), ("x", 1), ("y", 1)]


def test_translate_deletes_and_expands() -> None:
    table = str.maketrans({'"': "", "’": "'", "x": "ks"})
    tracked = TrackedText.source('"x’"').translate(table)
    assert tracked.text == '"x’"'.translate(table)
    assert _pairs(tracked) == [("k", 1), ("s", 1), ("'", 2)]


@pytest.mark.parametrize("text", ["  a \t b\n\nc  ", "", "   ", "a\u2003b"])
def test_collapse_whitespace_matches_split_join(text: str) -> None:
    tracked = TrackedText.source(text).collapse_whitespace()
    assert tracked.text == " ".join(text.split())
    assert all(
        origin is not None and text[origin] == c or c == " " for c, origin in _pairs(tracked)
    )


def test_sub_with_group_keeps_the_group() -> None:
    pattern = re.compile(r"([.!?])\s*[,;:]")
    tracked = TrackedText.source("Hi?, she said!; ok").sub_with_group(pattern, 1)
    assert tracked.text == pattern.sub(r"\1", "Hi?, she said!; ok")
    assert _pairs(tracked)[:4] == [("H", 0), ("i", 1), ("?", 2), (" ", 4)]


def test_upper_at_can_expand_a_character() -> None:
    assert _pairs(TrackedText.source("ßa").upper_at(0)) == [("S", 0), ("S", 0), ("a", 1)]


def test_strip_keeps_origins() -> None:
    assert _pairs(TrackedText.source(" (a) ").strip(" ()")) == [("a", 2)]


def test_prepared_text_tells_input_from_added_characters() -> None:
    prepared, _ = prepare_tracked_text_prompt(TrackedText.source("hi there"), True, False)
    assert prepared.text == " " * 8 + "Hi there."
    assert prepared.origins == (None,) * 8 + tuple(range(8)) + (None,)


def test_a_period_replacing_input_punctuation_comes_from_it() -> None:
    prepared, _ = prepare_tracked_text_prompt(TrackedText.source("well, so,"), False, False)
    assert prepared.text == "Well, so."
    assert prepared.origins[-1] == 8


def test_chunks_are_tracked_despite_whitespace_changes() -> None:
    source = "one.   two,\tthree."
    tracked = track_chunks(source, ["One.", "two, three."], False, False)
    assert [chunk.text for chunk in tracked] == ["One.", "two, three."]
    assert [source[o] if o is not None else None for o in tracked[1].origins] == list(
        "two,\tthree."
    )


def test_a_chunk_that_does_not_match_loses_only_the_differing_characters() -> None:
    tracked = track_chunks("one. two. three.", ["One.", "TWO.", "three."], False, False)
    assert tracked[0].origins == (0, 1, 2, 3)
    assert tracked[1].origins == (None, None, None, 8)
    assert tracked[2].origins == tuple(range(10, 16))


@pytest.mark.parametrize(
    ("text", "replace_characters"),
    [
        ("we left at 5 p.m.,", None),
        ("“really?”,", None),
        ("“We left at 5 p.m., sir.”, he said.", {c: "" for c in '"“”'}),
        ("Acme Inc.; Foo Inc.: both.", {"’": "'"}),
        ("It is done. — He left.", {"—": ","}),
    ],
)
def test_text_after_a_sentence_mark_keeps_its_origins(
    text: str, replace_characters: dict[str, str] | None
) -> None:
    """The comma after "p.m." is kept, or dropped with nothing added in its place."""
    prepared, _ = prepare_tracked_text_prompt(
        TrackedText.source(text), False, False, replace_characters=replace_characters
    )
    for c, origin in _pairs(prepared):
        assert origin is not None, f"{c!r} has no origin in {text!r}"
        assert c.upper() == text[origin].upper() or c == " "
