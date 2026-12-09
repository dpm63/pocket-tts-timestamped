# pocket-tts-timestamped, the Rust library and standalone binary

A port of the `pocket-tts-timestamped` CLI (`generate`, `serve`, `export-voice`) that runs
without Python, and a library with streaming word timestamps, built on the
[xn-ptts](https://github.com/gradium-ai/xn-ptts) implementation of the model, through
[a fork](https://github.com/gabrieldemarmiesse/xn-ptts/tree/pocket-tts-small-models) that adds what
pocket-tts models need. The crate's version is the Python package's.

Each [release](https://github.com/dpm63/pocket-tts-timestamped/releases) has prebuilt
`pocket-tts-timestamped` binaries for Linux and macOS (x86 and ARM) and Windows (x86). To build
it yourself instead:

```bash
# From rust/: prepare the pinned, patched model dependency first.
python3 prepare.py
cargo build --release
./target/release/pocket-tts-timestamped generate --text "Hello world."
```

Building needs CMake and a C++ compiler, for the SentencePiece tokenizer that most community
models use. x86 builds target x86-64-v3 (AVX2), see `.cargo/config.toml`. For a CPU without AVX2,
build with `RUSTFLAGS="-C target-cpu=x86-64-v2"`, as the `-v2` archives of the releases are:
`--quantize` is slower there (xn picks its int8 kernels at compile time), the default f32 mode is
not.

## Differences with the Python CLI

- Runs on the CPU only (`--device cpu`), and `--quantize` uses xn's int8 weights.
- `generate --timestamps-path words.json` also writes when each word starts and ends (see
  below), which the Python CLI does not.
- `serve --reload` is accepted and ignored. The server answers `/`, `/health` and `/tts` as the
  Python one does, without FastAPI's `/docs`.
- The noise is drawn from a different generator, so the audio differs sample by sample from the
  Python package's, as two runs with different seeds would. The seed is fixed, so a command
  always gives the same audio; `POCKET_TTS_SEED` sets another one.
- The tensor operations use 4 threads by default; set `RAYON_NUM_THREADS` to change it.

## Word timestamps

The library reports when each word starts and ends, alongside the audio, as the Python package
does. They need a config with `timestamp_heads`, as all the bundled ones have. The configs are
embedded from `pocket_tts_timestamped/config`, the same files the Python package reads.

From the command line, `generate --timestamps-path words.json` writes them as a JSON array, in
seconds, next to the audio (`-` writes to stdout):

```json
[
  { "word": "Hello", "word_index": 0, "start_time": 0.16, "end_time": 0.48 },
  { "word": "world", "word_index": 1, "start_time": 0.48, "end_time": 0.8 }
]
```

`serve` does not report them yet. In the library:

```rust,ignore
use pocket_tts_timestamped::timestamps::TimestampEvent;

let max_tokens = pocket_tts_timestamped::defaults::MAX_TOKEN_PER_CHUNK;

model.generate_audio_with_timestamps_stream(
    &voice, "Hello world.", max_tokens, None, &stop,
    &mut |event| {
        match event {
            TimestampEvent::Audio { pcm, start_time, end_time } => { /* play pcm */ }
            TimestampEvent::WordStart { word, start_time, .. } => { /* highlight word */ }
            TimestampEvent::WordEnd { word, start_time, end_time, .. } => {}
        }
        Ok(())
    },
)?;

// Or all at once: the audio and each word's `start_time` and `end_time`.
let result = model.generate_audio_with_timestamps(&voice, "Hello world.", max_tokens, None)?;
```

The audio is the same as `generate_audio_stream`'s. Times are in seconds from the start of the
audio. A word's `range` is its byte range in the input text and `word_index` its position among
the input's words: a word that text preparation removes (through the config's
`replace_characters`) leaves a gap. A word's start comes before the audio in which it starts.
Word boundaries are estimates on the generated audio's timeline, not proof that every word was
pronounced, and do not account for playback latency. [`examples/timestamps.rs`](examples/timestamps.rs)
is a complete program.

The text goes through the same preparation and chunking as ordinary generation, which keep track
of where each character of the prompts comes from in the input (`tracked.rs`), and
`timestamps::text` lays out each prompt for the alignment: its words, its punctuation, and which
tokens overlap them. That is a port of the Python package's
`pocket_tts_timestamped/timestamps/text.py`, and the alignment of `.../timestamps/alignment.py`.
Only the selected FlowLM heads are captured, and only their text keys are read; without timing,
nothing is read back.

With timing, PCM comes **one frame at a time** (1,920 samples at 24 kHz/12.5 Hz), so that a
consumer holding one pending word marker never sees two at once; the samples are the same.
Callback errors stop generation and join the decoder; callbacks must not reenter the model. A
loaded model supports one synthesis operation at a time. `set_seed` reseeds the noise generator.

Running out of budget before EOS is a warning, as in the CLI, and an error only when
`POCKET_TTS_ERROR_WITHOUT_EOS=1`. Callers that must reject a possibly incomplete result can call
`model.set_require_eos(true)` after loading; this applies to ordinary and timestamped generation.

### Preparing the text yourself

`TtsModel::generate_tokens_timestamped` times one request whose tokens and `timestamps::Layout`
the caller prepares, for callers with their own text preparation. The layout holds the units
(words with caller-chosen `start` and `length` coordinates, word indices and punctuation with
synthetic flags) and, for each token, the fraction of it that falls on each unit;
`Layout::validate` rejects inconsistent ones. `WordEvent`s carry the word's coordinates and a
`sample_offset` that restarts at zero for each request. `generate_prepared_tokens` is the same
without timing.

### Build and checks

Prerequisites: Python 3, Git, Rust 1.96, CMake and a C++ compiler, and
[uv](https://docs.astral.sh/uv/) for the layout comparison. PyTorch is needed only for the
comparisons with the Python package.

Run from the repository root:

```sh
python3 rust/prepare.py
cargo test --locked --release --manifest-path rust/Cargo.toml --lib
cargo build --locked --release --manifest-path rust/Cargo.toml --all-targets
python3 rust/test_prepare.py
# Run in a Python environment containing PyTorch:
python3 rust/check-parity.py
uv run python rust/check-layout-parity.py
```

`prepare.py` materializes the pinned xn-ptts base `7efa2697` under the ignored
`rust/.deps/`, applies the versioned selected-head patch and verifies the base,
patch digest, patched file hashes and tracked/untracked changes. It refuses a
modified cache; use a fresh destination to investigate a mismatch. Git commands
use LF checkouts regardless of Windows/global autocrlf settings, without changing
the user’s Git configuration.

`check-parity.py` runs the Python aligner and silence detection on generated fixtures and checks
that Rust gives the same word events and voiced/silent decisions. `check-layout-parity.py` runs
the Python text preparation and layout on texts and configs chosen to cover both tokenizer kinds
and tricky Unicode, and checks that Rust gives the same prompts, tokens, words and token mappings.
`.github/workflows/rust-timestamps.yml` runs all of the above on pull requests that touch `rust/`
or the Python files it embeds or mirrors, and checks that the crate's version is the Python
package's.

### Calibrations for other weights

Callers that load other weights than those pinned in these configs, with a config
of their own, can find the heads to put in its `timestamp_heads` with
`timestamps::calibrated_heads`. It reads `calibrations.json`, where the weights'
SHA-256, language and model dimensions must all match. Unknown weights get no
heads, so no timestamps, rather than the heads of another checkpoint of the same
language. The September and
October Italian checkpoints use different heads, as in the Python reference
history.
