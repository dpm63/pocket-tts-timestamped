"""Checks that Rust prepares and lays out timestamped prompts exactly as Python does.

For each config and text, Python's pipeline (chunking, tracked preparation, timestamp layout)
gives the prompts, their tokens, their words and their token-to-unit mapping; the
`layout_reference` example computes the same in Rust and compares. Run it from the repository
root in the project's environment: `uv run python rust/check-layout-parity.py`.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pocket_tts_timestamped.models.text_chunking import (
    prepare_tracked_text_prompt,
    split_into_best_sentences,
    track_chunks,
)
from pocket_tts_timestamped.modules.text_conditioner import build_tokenizer
from pocket_tts_timestamped.timestamps import build_timestamp_text_chunks
from pocket_tts_timestamped.utils.config import CONFIGS_DIR, load_config

ROOT = Path(__file__).resolve().parent

# A SentencePiece model, tokenizer.json models, and configs with replace_characters.
CONFIGS = ["english", "english_18m_2026-10", "spanish", "french", "dutch"]
TEXTS = [
    "Hello world.",
    "hello world",
    "  hello\n\r  world  ",
    "first; second, third: fourth — fifth – sixth",
    "Café naïve. A ﬁne result, 20℃ and №5!",
    "Ｆｕｌｌ ① test. Roman Ⅷ and 5㈠ here.",
    "ıstanbul is here. ßtraße ǆungla σς.",
    "á̧ la carte, zero​width text.",
    "l’esprit isn't blue‑green; ‘quoted’ words.",
    "Price_1 is 3.14—okay... Pay €5 😀 now。",
    "«Ça va?», dit-il. « Oui ! »",
    'He said "Stop." Then left. “Vieni stasera?”, chiese.',
    '"Hi?", she said. (quietly.) The end',
    "Mr. Smith met Dr. Jones at www.kyutai.org on 4 p.m. sharp.",
    "Decimals 3.14, 1,000 and 822,95 €, done. A fee of $822.95, paid.",
    "X ﾞ Y. A中B and A𐐀B.",
    "One ▁ two. Three four.",
    "El café está aquí, la casa está allí. ¿Qué tal? ¡Muy bien!",
    "Het is „mooi” weer vandaag, zei hij. Ja!",
    "First sentence here. Second one; with a clause, and more: and more. " * 4,
    "😀 €",
]
MAX_TOKENS = [8, 50]


def byte_offset(text: str, index: int) -> int:
    return len(text[:index].encode("utf-8"))


def cases() -> list[dict[str, Any]]:
    result = []
    for name in CONFIGS:
        config = load_config(CONFIGS_DIR / f"{name}.yaml")
        table = config.flow_lm.lookup_table
        tokenizer = build_tokenizer(table.n_bins, table.tokenizer_path, table.tokenizer)
        pad = config.pad_with_spaces_for_short_inputs
        options = (
            config.remove_semicolons,
            config.append_terminal_punctuation,
            config.capitalize_first_letter,
            config.replace_characters or {},
        )
        for text in TEXTS:
            for max_tokens in MAX_TOKENS:
                chunks = split_into_best_sentences(tokenizer, text, max_tokens, pad, *options)
                tracked = track_chunks(text, chunks, pad, *options)
                prompts = [prepare_tracked_text_prompt(c, pad, *options)[0] for c in tracked]
                expected = []
                for prompt, chunk in zip(
                    prompts, build_timestamp_text_chunks(text, prompts, tokenizer)
                ):
                    assert chunk.prepared_tokens is not None
                    words = [
                        [w.word_index, byte_offset(text, w.begin), byte_offset(text, w.end)]
                        for w in chunk.words
                    ]
                    timed = bool(words)
                    expected.append(
                        {
                            "text": prompt.text,
                            "tokens": chunk.prepared_tokens[0].tolist(),
                            "words": words,
                            "units": [
                                [-1 if u.word is None else u.word.word_index, u.synthetic]
                                for u in chunk.units
                            ]
                            if timed
                            else None,
                            "tokenToUnit": chunk.token_to_unit.tolist() if timed else None,
                        }
                    )
                result.append(
                    {"config": name, "text": text, "maxTokens": max_tokens, "prompts": expected}
                )
    return result


def main() -> None:
    fixtures = cases()
    with tempfile.TemporaryDirectory(prefix="pocket-layout-parity-") as folder:
        fixture = Path(folder) / "layouts.json"
        fixture.write_text(json.dumps(fixtures), encoding="utf-8")
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
        subprocess.run(
            [
                cargo,
                "run",
                "--release",
                "--manifest-path",
                str(ROOT / "Cargo.toml"),
                "--example",
                "layout_reference",
                "--",
                str(fixture),
            ],
            check=True,
            timeout=1200,
            env=os.environ,
        )
    print(f"Python/Rust layout parity: {len(fixtures)} cases", file=sys.stderr)


if __name__ == "__main__":
    main()
