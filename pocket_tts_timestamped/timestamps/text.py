"""The timestamp layout of each prompt: its timed units, and how its tokens map onto them.

The prompts the model reads are prepared from the input as `TrackedText`, which knows the input
character each prompt character comes from. A word's unit is the prompt characters that come
from that input word; punctuation runs are units of their own, synthetic when preparation added
them. Each token is mapped onto the units its characters overlap.
"""

from __future__ import annotations

import logging
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import torch

from pocket_tts_timestamped.models.tracked_text import TrackedText


@dataclass(frozen=True, slots=True)
class _SourceWord:
    text: str
    word_index: int
    begin: int
    end: int


@dataclass(frozen=True, slots=True)
class _TextUnit:
    text: str
    chunk_begin: int
    chunk_end: int
    word: _SourceWord | None
    synthetic: bool = False

    @property
    def is_word(self) -> bool:
        return self.word is not None


@dataclass(frozen=True, slots=True)
class TimestampTextChunk:
    text: str
    units: tuple[_TextUnit, ...]
    token_to_unit: torch.Tensor
    prepared_tokens: torch.Tensor | None = None

    @property
    def words(self) -> tuple[_SourceWord, ...]:
        return tuple(unit.word for unit in self.units if unit.word is not None)


@dataclass(frozen=True, slots=True)
class _Span:
    begin: int
    end: int


@dataclass(frozen=True, slots=True)
class _PieceLayout:
    spans: tuple[_Span, ...]
    coordinate_system: Literal["byte", "codepoint"]
    token_ids: tuple[int, ...]


_WORD_CONTINUATIONS = frozenset("-‐‑'’")

logger = logging.getLogger(__name__)


def _is_word_character(character: str) -> bool:
    return character.isalnum()


def _is_combining_mark(character: str) -> bool:
    return unicodedata.category(character).startswith("M")


def _lexical_word_spans(text: str) -> list[_Span]:
    """Return the words of `text`: letters and digits, with their combining marks, joined by
    inner hyphens and apostrophes ("blue-green", "isn't")."""

    spans: list[_Span] = []
    index = 0
    while index < len(text):
        if not _is_word_character(text[index]):
            index += 1
            continue

        begin = index
        while True:
            while index < len(text) and (
                _is_word_character(text[index]) or _is_combining_mark(text[index])
            ):
                index += 1
            if (
                index + 1 < len(text)
                and text[index] in _WORD_CONTINUATIONS
                and _is_word_character(text[index + 1])
            ):
                index += 1
                continue
            break
        # A compatibility character such as the halfwidth sound mark "ﾞ" counts as a letter but
        # is only a combining mark once normalized: it is not pronounced as a word.
        if any(_is_word_character(c) for c in unicodedata.normalize("NFKC", text[begin:index])):
            spans.append(_Span(begin, index))
    return spans


def _byte_piece_value(piece: str) -> int | None:
    if len(piece) != 6 or not piece.startswith("<0x") or not piece.endswith(">"):
        return None
    try:
        return int(piece[3:5], 16)
    except ValueError:
        return None


def _utf8_sequence_length(first_byte: int) -> int:
    if first_byte < 0x80:
        return 1
    if 0xC2 <= first_byte <= 0xDF:
        return 2
    if 0xE0 <= first_byte <= 0xEF:
        return 3
    if 0xF0 <= first_byte <= 0xF4:
        return 4
    return 1


def _expand_byte_fallback_spans(
    spans: tuple[_Span, ...], pieces: tuple[str, ...]
) -> tuple[_Span, ...]:
    """Give every byte piece for one Unicode scalar the scalar's complete span."""

    expanded = list(spans)
    index = 0
    while index < len(pieces):
        first_byte = _byte_piece_value(pieces[index])
        if first_byte is None:
            index += 1
            continue

        sequence_length = _utf8_sequence_length(first_byte)
        byte_values = [
            _byte_piece_value(piece) for piece in pieces[index : index + sequence_length]
        ]
        continuation_bytes = byte_values[1:]
        valid_sequence = (
            len(byte_values) == sequence_length
            and all(value is not None for value in byte_values)
            and all(value is not None and 0x80 <= value <= 0xBF for value in continuation_bytes)
        )
        end = index + sequence_length if valid_sequence else index + 1

        begin_offset = min(span.begin for span in spans[index:end])
        end_offset = max(span.end for span in spans[index:end])
        if end_offset > begin_offset:
            expanded[index:end] = [_Span(begin_offset, end_offset)] * (end - index)
        index = end
    return tuple(expanded)


class _ImmutablePiece(Protocol):
    begin: int
    end: int
    id: int
    piece: str


class _ImmutableProto(Protocol):
    pieces: Iterable[_ImmutablePiece]


class _SentencePieceProcessor(Protocol):
    def encode(self, text: str, *args: object, **kwargs: object) -> object: ...

    def id_to_piece(self, token_id: object) -> str: ...


class _SentencePieceLayoutReader:
    """Token ids and the span of text each token covers, from either tokenizer backend."""

    def __init__(self, processor: object):
        # SentencePieceTokenizer (a `.model` config) wraps its processor in `sp`.
        processor = getattr(processor, "sp", processor)
        self._processor = cast(_SentencePieceProcessor, processor)
        self._json_tokenizer = getattr(processor, "tokenizer", None)
        self._reader: Callable[[str], _PieceLayout] | None = None

    def read(self, text: str) -> _PieceLayout:
        if self._reader is not None:
            return self._reader(text)

        if self._json_tokenizer is not None:
            self._reader = self._from_json_tokenizer
            return self._reader(text)

        try:
            encoded = self._processor.encode(text, return_type="offset_mapping", return_bytes=True)
        except TypeError:
            self._reader = self._from_immutable_proto
            return self._reader(text)

        self._reader = self._from_offset_mapping
        return self._parse_offset_mapping(encoded)

    def _from_offset_mapping(self, text: str) -> _PieceLayout:
        encoded = self._processor.encode(text, return_type="offset_mapping", return_bytes=True)
        return self._parse_offset_mapping(encoded)

    def _from_json_tokenizer(self, text: str) -> _PieceLayout:
        json_tokenizer = self._json_tokenizer
        if json_tokenizer is None:
            raise RuntimeError("JSON tokenizer is unavailable")
        encoded = json_tokenizer.encode(text)
        spans = tuple(_Span(int(begin), int(end)) for begin, end in encoded.offsets)
        pieces = tuple(str(piece) for piece in encoded.tokens)
        token_ids = tuple(int(token_id) for token_id in encoded.ids)
        if len(spans) != len(token_ids) or len(pieces) != len(token_ids):
            raise ValueError("JSON tokenizer ids, pieces, and offsets have different lengths")
        return _PieceLayout(_expand_byte_fallback_spans(spans, pieces), "codepoint", token_ids)

    def _parse_offset_mapping(self, encoded: object) -> _PieceLayout:
        if not isinstance(encoded, dict):
            raise TypeError("SentencePiece offset_mapping must return a dictionary")
        offsets = encoded.get("offsets")
        token_ids = encoded.get("ids")
        if not isinstance(offsets, list) or not isinstance(token_ids, list):
            raise TypeError("SentencePiece offset_mapping must contain list ids and offsets")
        if len(offsets) != len(token_ids):
            raise ValueError("SentencePiece offset_mapping ids and offsets have different lengths")
        try:
            spans = tuple(_Span(int(begin), int(end)) for begin, end in offsets)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "SentencePiece offset_mapping offsets must be begin/end pairs"
            ) from error

        pieces = encoded.get("pieces")
        if not isinstance(pieces, list):
            pieces = [self._processor.id_to_piece(token_id) for token_id in token_ids]
        if len(pieces) != len(spans):
            raise ValueError(
                "SentencePiece offset_mapping pieces and offsets have different lengths"
            )
        piece_texts = tuple(
            piece.decode("utf-8") if isinstance(piece, bytes) else str(piece) for piece in pieces
        )
        return _PieceLayout(
            _expand_byte_fallback_spans(spans, piece_texts),
            "byte",
            tuple(int(token_id) for token_id in token_ids),
        )

    def _from_immutable_proto(self, text: str) -> _PieceLayout:
        proto = cast(_ImmutableProto, self._processor.encode(text, out_type="immutable_proto"))
        spans = tuple(_Span(int(piece.begin), int(piece.end)) for piece in proto.pieces)
        pieces = tuple(str(piece.piece) for piece in proto.pieces)
        token_ids = tuple(int(piece.id) for piece in proto.pieces)
        return _PieceLayout(_expand_byte_fallback_spans(spans, pieces), "codepoint", token_ids)


def _unit_spans(
    text: str, units: tuple[_TextUnit, ...], coordinate_system: Literal["byte", "codepoint"]
) -> list[_Span]:
    if coordinate_system == "codepoint":
        return [_Span(unit.chunk_begin, unit.chunk_end) for unit in units]

    byte_boundaries = [0]
    for character in text:
        byte_boundaries.append(byte_boundaries[-1] + len(character.encode("utf-8")))
    return [
        _Span(byte_boundaries[unit.chunk_begin], byte_boundaries[unit.chunk_end]) for unit in units
    ]


def _token_to_unit_mapping(
    text: str, units: tuple[_TextUnit, ...], piece_layout: _PieceLayout
) -> torch.Tensor:
    """Each row spreads one token over the units its text overlaps, in proportion."""

    unit_spans = _unit_spans(text, units, piece_layout.coordinate_system)
    shape = (len(piece_layout.spans), len(unit_spans))
    if not piece_layout.spans or not unit_spans:
        return torch.zeros(shape, dtype=torch.float32)

    piece_begins = torch.tensor([span.begin for span in piece_layout.spans])[:, None]
    piece_ends = torch.tensor([span.end for span in piece_layout.spans])[:, None]
    unit_begins = torch.tensor([span.begin for span in unit_spans])[None, :]
    unit_ends = torch.tensor([span.end for span in unit_spans])[None, :]
    overlaps = (
        torch.minimum(piece_ends, unit_ends) - torch.maximum(piece_begins, unit_begins)
    ).clamp_min(0)
    overlaps = overlaps.to(torch.float32)
    totals = overlaps.sum(dim=1, keepdim=True)
    return torch.where(totals > 0, overlaps / totals.clamp_min(1), overlaps)


def _chunk_words(source_text: str, prompts: Sequence[TrackedText]) -> list[list[_SourceWord]]:
    """The words each prompt times, numbered in order.

    A word whose characters went to two prompts is timed as one word in each, its text split
    where the second prompt starts. A word no prompt contains, like one `replace_characters`
    deletes, is left out with a warning; its index is skipped, so later indices do not shift.
    """

    lexical = _lexical_word_spans(source_text)
    word_at = [-1] * len(source_text)
    for word, span in enumerate(lexical):
        word_at[span.begin : span.end] = [word] * (span.end - span.begin)
    # For each word, the first input character each prompt holds of it.
    starts: list[dict[int, int]] = [{} for _ in lexical]
    for prompt_index, prompt in enumerate(prompts):
        for origin in prompt.origins:
            if origin is None or word_at[origin] < 0:
                continue
            word_starts = starts[word_at[origin]]
            word_starts[prompt_index] = min(word_starts.get(prompt_index, origin), origin)

    words: list[list[_SourceWord]] = [[] for _ in prompts]
    word_index = 0
    omitted = 0
    for span, word_starts in zip(lexical, starts):
        if not word_starts:
            omitted += 1
            word_index += 1
            continue
        parts = sorted(word_starts.items())
        begins = [span.begin] + [begin for _, begin in parts[1:]]
        if any(later <= earlier for earlier, later in zip(begins, begins[1:])):
            parts, begins = parts[:1], [span.begin]
        ends = begins[1:] + [span.end]
        for (prompt_index, _), begin, end in zip(parts, begins, ends):
            words[prompt_index].append(_SourceWord(source_text[begin:end], word_index, begin, end))
            word_index += 1
    if omitted:
        logger.warning(
            "Timestamp text mapping omitted %d source word(s); audio generation continues", omitted
        )
    return words


def _units(
    prompt: TrackedText, words: Sequence[_SourceWord], context_end: int = 0
) -> tuple[_TextUnit, ...]:
    """The timed units of `prompt`, whose characters before `context_end` are only context."""

    units: list[_TextUnit] = []
    covered = [False] * len(prompt)
    if context_end > 0:
        units.append(_TextUnit(prompt.text[:context_end], 0, context_end, None, synthetic=True))
        covered[:context_end] = [True] * context_end

    # The prompt span of each word: from its first character to its last one.
    word_begins = [word.begin for word in words]
    spans: dict[int, list[int]] = {}
    for index in range(context_end, len(prompt)):
        origin = prompt.origins[index]
        if origin is None:
            continue
        position = bisect_right(word_begins, origin) - 1
        if position >= 0 and origin < words[position].end:
            spans.setdefault(position, [index, index])[1] = index
    for position, (first, last) in spans.items():
        units.append(_TextUnit(words[position].text, first, last + 1, words[position]))
        covered[first : last + 1] = [True] * (last + 1 - first)

    index = context_end
    while index < len(prompt):
        if covered[index] or not unicodedata.category(prompt.text[index]).startswith("P"):
            index += 1
            continue
        end = index + 1
        while (
            end < len(prompt)
            and not covered[end]
            and unicodedata.category(prompt.text[end]).startswith("P")
        ):
            end += 1
        # Punctuation that preparation added, like a final period, is not in the input.
        synthetic = all(origin is None for origin in prompt.origins[index:end])
        units.append(_TextUnit(prompt.text[index:end], index, end, None, synthetic))
        index = end

    units.sort(key=lambda unit: (unit.chunk_begin, unit.chunk_end))
    return tuple(units)


def _timestamp_text_chunk(
    prompt: TrackedText, units: tuple[_TextUnit, ...], reader: _SentencePieceLayoutReader
) -> TimestampTextChunk:
    piece_layout = reader.read(prompt.text)
    return TimestampTextChunk(
        text=prompt.text,
        units=units,
        token_to_unit=_token_to_unit_mapping(prompt.text, units, piece_layout),
        prepared_tokens=torch.tensor(piece_layout.token_ids, dtype=torch.long)[None, :],
    )


def build_timestamp_text_chunks(
    source_text: str, prompts: Sequence[TrackedText], tokenizer: object
) -> Iterator[TimestampTextChunk]:
    """The layout of each prompt prepared from `source_text`; each is tokenized when reached."""

    reader = _SentencePieceLayoutReader(tokenizer)
    for prompt, words in zip(prompts, _chunk_words(source_text, prompts)):
        yield _timestamp_text_chunk(prompt, _units(prompt, words), reader)


def continuation_timestamp_text_chunk(
    chunk: TimestampTextChunk, prompt: TrackedText, continuation: TrackedText, tokenizer: object
) -> TimestampTextChunk:
    """Move a chunk's words onto a prompt that starts with the previous chunk's text.

    With teacher_force_previous_chunk the model reads both chunks but only speaks the new one
    (`prompt`), so the previous chunk's text becomes a single context unit that is never timed.
    """

    chunk_origins = [origin for origin in prompt.origins if origin is not None]
    chunk_start = next(
        (
            index
            for index, origin in enumerate(continuation.origins)
            if chunk_origins and origin is not None and origin >= min(chunk_origins)
        ),
        None,
    )
    units: tuple[_TextUnit, ...] = ()
    if chunk_start is not None:
        context_end = len(continuation.text[:chunk_start].rstrip())
        units = _units(continuation, chunk.words, context_end)
    elif chunk.words:
        logger.warning(
            "Timestamp text mapping omitted %d source word(s); audio generation continues",
            len(chunk.words),
        )
    return _timestamp_text_chunk(continuation, units, _SentencePieceLayoutReader(tokenizer))
