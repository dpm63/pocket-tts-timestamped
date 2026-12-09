# ruff: noqa: ANN001, ANN002, ANN003, ANN201, ANN202, ANN204
import glob
import re
import unicodedata
from unittest.mock import patch

import pytest
import torch

from pocket_tts_timestamped.models.text_chunking import (
    prepare_text_prompt,
    prepare_tracked_text_prompt,
    split_into_best_sentences,
    track_chunks,
)
from pocket_tts_timestamped.models.tracked_text import TrackedText
from pocket_tts_timestamped.modules.text_conditioner import LUTConditioner, build_tokenizer
from pocket_tts_timestamped.timestamps import build_timestamp_text_chunks
from pocket_tts_timestamped.timestamps.text import _chunk_words
from pocket_tts_timestamped.utils.config import CONFIGS_DIR, load_config

BYTE_PIECE = re.compile(r"<0x[0-9A-F]{2}>")


@pytest.fixture(scope="module")
def conditioner():
    lookup_table = load_config(CONFIGS_DIR / "english.yaml").flow_lm.lookup_table
    return LUTConditioner(lookup_table.n_bins, lookup_table.tokenizer_path, dim=1, output_dim=1)


def _prompts(
    tokenizer, source_text, *, max_tokens=100, remove_semicolons=False, replace_characters=None
):
    """The chunk prompts of `source_text`, as TTSModel prepares them."""
    options = (remove_semicolons, True, True, replace_characters)

    def prepare(text):
        return prepare_tracked_text_prompt(text, False, *options)[0]

    chunks = split_into_best_sentences(tokenizer, source_text, max_tokens, False, *options)
    tracked = track_chunks(source_text, chunks, False, *options)
    prompts = [prepare(chunk) for chunk in tracked]
    # The timestamp path reads the same prompts as ordinary generation.
    assert [prompt.text for prompt in prompts] == [
        prepare_text_prompt(chunk, False, *options)[0] for chunk in chunks
    ]
    return prompts


def _timestamp_chunks(conditioner, source_text, **kwargs):
    prompts = _prompts(conditioner.tokenizer, source_text, **kwargs)
    return list(build_timestamp_text_chunks(source_text, prompts, conditioner.tokenizer))


def _assert_mapping_contract(conditioner, source_text, expected_words, **kwargs):
    chunks = _timestamp_chunks(conditioner, source_text, **kwargs)
    words = [word for chunk in chunks for word in chunk.words]

    assert [word.text for word in words] == list(expected_words)
    assert [word.word_index for word in words] == list(range(len(expected_words)))

    for word in words:
        assert source_text[word.begin : word.end] == word.text

    for chunk in chunks:
        prepared = conditioner.prepare(chunk.text)
        expected_ids = conditioner.tokenizer.encode(chunk.text)
        assert prepared[0].tolist() == expected_ids
        assert chunk.prepared_tokens is not None
        assert chunk.prepared_tokens[0].tolist() == expected_ids
        assert chunk.token_to_unit.shape == (len(expected_ids), len(chunk.units))
        assert torch.isfinite(chunk.token_to_unit).all()
        assert (chunk.token_to_unit >= 0).all()

        row_sums = chunk.token_to_unit.sum(dim=1)
        assert torch.all(
            torch.isclose(row_sums, torch.zeros_like(row_sums))
            | torch.isclose(row_sums, torch.ones_like(row_sums))
        )

        previous_end = 0
        for unit in chunk.units:
            assert 0 <= unit.chunk_begin < unit.chunk_end <= len(chunk.text)
            assert unit.chunk_begin >= previous_end
            previous_end = unit.chunk_end

        for unit_index, _unit in enumerate(chunk.units):
            assert chunk.token_to_unit[:, unit_index].sum() > 0

    return chunks


@pytest.mark.parametrize(
    ("source_text", "expected_words", "remove_semicolons"),
    [
        ("  hello\n\r  world  ", ("hello", "world"), False),
        ("first; second", ("first", "second"), True),
        ("Café naïve.", ("Café", "naïve"), False),
        (unicodedata.normalize("NFD", "Café naïve."), ("Cafe\u0301", "nai\u0308ve"), False),
        ("A ﬁne result.", ("A", "ﬁne", "result"), False),
        ("Ｆｕｌｌ ① test.", ("Ｆｕｌｌ", "①", "test"), False),
        ("Roman Ⅷ test.", ("Roman", "Ⅷ", "test"), False),
        ("5㈠ test.", ("5㈠", "test"), False),
        ("It is 20℃.", ("It", "is", "20"), False),
        ("Room №5.", ("Room", "5"), False),
        ("Meet at ㏂ 10.", ("Meet", "at", "10"), False),
        ("ıstanbul is here.", ("ıstanbul", "is", "here"), False),
        ("ßtraße ǆungla σς.", ("ßtraße", "ǆungla", "σς"), False),
        ("a\u0327\u0301 la carte.", ("a\u0327\u0301", "la", "carte"), False),
        ("l’esprit isn't blue‑green.", ("l’esprit", "isn't", "blue‑green"), False),
        ("Price_1 is 3.14—okay...", ("Price", "1", "is", "3", "14", "okay"), False),
        ("Pay €5 😀 now。", ("Pay", "5", "now"), False),
        ("zero\u200bwidth text.", ("zero", "width", "text"), False),
        ("😀 €", (), False),
    ],
    ids=[
        "preparation-whitespace",
        "semicolon-replacement",
        "nfc",
        "nfd",
        "ligature",
        "full-width-and-circled",
        "roman-numeral",
        "parenthesized-ideograph",
        "degree-celsius",
        "numero-sign",
        "am-symbol",
        "initial-dotless-i",
        "case-expansions",
        "multiple-combining-marks",
        "apostrophes-and-hyphens",
        "word-boundaries",
        "symbols",
        "zero-width-boundary",
        "no-lexical-words",
    ],
)
def test_curated_text_mapping_contract(conditioner, source_text, expected_words, remove_semicolons):
    _assert_mapping_contract(
        conditioner, source_text, expected_words, remove_semicolons=remove_semicolons
    )


@pytest.mark.parametrize("source_text", ["A中B", "A𐐀B", "a\u0301\u0300"])
def test_every_byte_fallback_piece_inside_a_word_is_mapped(conditioner, source_text):
    chunks = _assert_mapping_contract(
        conditioner, source_text, tuple(word for word in source_text.split() if word)
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    pieces = conditioner.tokenizer.tokenizer.encode(chunk.text).tokens
    byte_piece_indices = [
        index for index, piece in enumerate(pieces) if BYTE_PIECE.fullmatch(piece)
    ]

    assert byte_piece_indices
    word_unit = next(index for index, unit in enumerate(chunk.units) if unit.is_word)
    assert torch.equal(
        chunk.token_to_unit[byte_piece_indices, word_unit], torch.ones(len(byte_piece_indices))
    )


def test_compatibility_characters_stay_as_typed_in_their_word_unit(conditioner):
    chunk = _assert_mapping_contract(conditioner, "5㈠ test.", ("5㈠", "test"))[0]
    first_word_unit = next(unit for unit in chunk.units if unit.is_word)

    assert chunk.text[first_word_unit.chunk_begin : first_word_unit.chunk_end] == "5㈠"
    assert [unit.text for unit in chunk.units if not unit.is_word] == ["."]


@pytest.mark.parametrize(
    ("source_text", "expected_punctuation", "expected_synthetic"),
    [("hello world", ".", True), ("hello world!", "!", False), ("hello world,", ".", False)],
)
def test_only_preparation_added_terminal_punctuation_is_synthetic(
    conditioner, source_text, expected_punctuation, expected_synthetic
):
    chunk = _timestamp_chunks(conditioner, source_text)[0]
    punctuation = [unit for unit in chunk.units if not unit.is_word]

    assert [(unit.text, unit.synthetic) for unit in punctuation] == [
        (expected_punctuation, expected_synthetic)
    ]


def test_a_word_split_between_prompts_is_timed_in_each():
    source_text = "AB CD."
    prompts = [TrackedText("A.", (0, None)), TrackedText("B CD.", (1, 2, 3, 4, 5))]

    words = _chunk_words(source_text, prompts)

    assert [[(word.text, word.word_index) for word in chunk] for chunk in words] == [
        [("A", 0)],
        [("B", 1), ("CD", 2)],
    ]


def test_compatibility_character_that_normalizes_to_only_a_mark_is_not_a_word(conditioner):
    _assert_mapping_contract(conditioner, "X ﾞ Y.", ("X", "Y"), max_tokens=8)


def test_chunking_does_not_change_public_word_sequence(conditioner):
    source_text = "Room №5. Meet at ㏂ 10. Café naïve; blue-green world!"
    expected = ("Room", "5", "Meet", "at", "10", "Café", "naïve", "blue-green", "world")

    results = []
    for max_tokens in (8, 20, 100):
        chunks = _assert_mapping_contract(conditioner, source_text, expected, max_tokens=max_tokens)
        results.append([(word.word_index, word.text) for chunk in chunks for word in chunk.words])

    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("source_text", ["", " ", "\n\r"])
def test_empty_text_has_the_same_rejection_as_ordinary_preprocessing(conditioner, source_text):
    with pytest.raises(ValueError, match="empty"):
        _timestamp_chunks(conditioner, source_text)


def test_a_word_preparation_deletes_keeps_its_index(conditioner):
    with patch("pocket_tts_timestamped.timestamps.text.logger.warning") as warning:
        chunks = _timestamp_chunks(conditioner, "one x end.", replace_characters={"x": ""})

    assert [(word.text, word.word_index) for word in chunks[0].words] == [("one", 0), ("end", 2)]
    warning.assert_called_once_with(
        "Timestamp text mapping omitted %d source word(s); audio generation continues", 1
    )


def test_a_character_the_tokenizer_decodes_differently_costs_only_its_own_word(conditioner):
    # The tokenizer decodes a literal "▁" as a space, so that chunk differs from the input.
    _assert_mapping_contract(
        conditioner, "One ▁ two. Three four.", ("One", "two", "Three", "four"), max_tokens=6
    )


def test_unmatched_chunks_lose_their_words_but_keep_their_prompt(conditioner):
    source_text = "one two. three four."
    tracked = track_chunks(source_text, ["One two.", "Different words."], False, False)

    assert [origin for origin in tracked[1].origins if origin is not None] == [19]
    with patch("pocket_tts_timestamped.timestamps.text.logger.warning") as warning:
        chunks = list(build_timestamp_text_chunks(source_text, tracked, conditioner.tokenizer))

    assert [chunk.text for chunk in chunks] == ["One two.", "Different words."]
    assert [[word.text for word in chunk.words] for chunk in chunks] == [["one", "two"], []]
    warning.assert_called_once_with(
        "Timestamp text mapping omitted %d source word(s); audio generation continues", 2
    )


def test_timestamp_chunk_mapping_tokenizes_later_chunks_lazily(conditioner):
    class CountingProcessor:
        def __init__(self, processor):
            self.processor = processor
            self.tokenizer = self
            self.encoded_texts = []

        def encode(self, text, *args, **kwargs):
            self.encoded_texts.append(text)
            return self.processor.tokenizer.encode(text, *args, **kwargs)

    processor = CountingProcessor(conditioner.tokenizer)
    source_text = "one two"
    prompts = track_chunks(source_text, ["One", "two."], False, False)
    iterator = build_timestamp_text_chunks(source_text, prompts, processor)
    assert processor.encoded_texts == []

    first = next(iterator)
    assert first.text == "One"
    assert set(processor.encoded_texts) == {"One"}

    second = next(iterator)
    assert second.text == "two."
    assert "two." in processor.encoded_texts


def _distinct_tokenizers():
    tokenizers = {}
    for path in sorted(glob.glob(str(CONFIGS_DIR / "*.yaml"))):
        lookup_table = load_config(path).flow_lm.lookup_table
        key = (lookup_table.tokenizer_path, lookup_table.tokenizer)
        tokenizers.setdefault(key, lookup_table)
    return list(tokenizers.values())


@pytest.mark.parametrize(
    "lookup_table", _distinct_tokenizers(), ids=lambda table: table.tokenizer_path
)
def test_every_config_tokenizer_decodes_chunks_that_track_back_to_the_input(lookup_table):
    # Timestamps rely on the chunker's decoded chunks being the prepared text's characters.
    tokenizer = build_tokenizer(
        lookup_table.n_bins, lookup_table.tokenizer_path, lookup_table.tokenizer
    )
    source_text = (
        "«Ça va?», dit-il. He said “Stop.” Then left; A ﬁne result, 20℃ and №5! "
        "Café naïve — ßtraße 中文 😀 text… Decimals 3.14, 1,000 and 822,95 €, done. "
        "Mr. Smith met Dr. Jones at www.kyutai.org (quietly.) The end"
    )
    for max_tokens in (8, 20, 100):
        for prompt in _prompts(tokenizer, source_text, max_tokens=max_tokens):
            assert all(
                origin is not None
                for character, origin in zip(prompt.text, prompt.origins)
                if character.isalnum()
            )
