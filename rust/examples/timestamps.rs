//! Speaks a text and prints when each word starts and ends, then checks that the audio is the
//! one ordinary generation gives with the same seed, up to float rounding:
//! `cargo run --release --example timestamps -- "Hello world, this is a test."`
use anyhow::{Result, ensure};
use pocket_tts_timestamped::config::Config;
use pocket_tts_timestamped::defaults;
use pocket_tts_timestamped::model::{LoadOptions, TtsModel};
use pocket_tts_timestamped::timestamps::TimestampEvent;
use std::sync::atomic::AtomicBool;

type F32 = xn::Unquantized<f32, xn::CpuDevice>;

fn main() -> Result<()> {
    let text = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello world, this is a test. How are you today?".into());
    let (config, origin) = Config::load(Some("english"), None)?;
    let model: TtsModel<F32> = TtsModel::load(config, origin, &LoadOptions::default())?;
    let voice = model.get_state_for_audio_prompt(
        &defaults::get_default_voice_for_language(None, false),
        false,
    )?;
    let max_tokens = defaults::MAX_TOKEN_PER_CHUNK;

    // Streaming: word starts arrive before the audio they start in.
    model.set_seed(7);
    let mut streamed = Vec::new();
    model.generate_audio_with_timestamps_stream(
        &voice,
        &text,
        max_tokens,
        None,
        &AtomicBool::new(false),
        &mut |event| {
            match event {
                TimestampEvent::Audio { pcm, .. } => streamed.extend_from_slice(pcm),
                TimestampEvent::WordStart {
                    word, start_time, ..
                } => println!("{start_time:6.2}s  start {word}"),
                TimestampEvent::WordEnd { word, end_time, .. } => {
                    println!("{end_time:6.2}s  end   {word}")
                }
            }
            Ok(())
        },
    )?;

    // The same, all at once.
    model.set_seed(7);
    let result = model.generate_audio_with_timestamps(&voice, &text, max_tokens, None)?;
    let duration = result.pcm.len() as f64 / model.sample_rate() as f64;
    let mut previous_end = 0.0;
    for word in &result.words {
        ensure!(
            text[word.range.clone()] == word.word,
            "{word:?} is not its input text"
        );
        ensure!(
            previous_end <= word.start_time
                && word.start_time <= word.end_time
                && word.end_time <= duration,
            "{word:?} is out of order"
        );
        previous_end = word.end_time;
    }
    ensure!(
        same_audio(&result.pcm, &streamed),
        "streaming and all-at-once audio differ"
    );

    model.set_seed(7);
    let mut ordinary = Vec::new();
    model.generate_audio_stream(
        &voice,
        &text,
        max_tokens,
        None,
        &AtomicBool::new(false),
        &mut |pcm| {
            ordinary.extend_from_slice(pcm);
            Ok(())
        },
    )?;
    ensure!(
        same_audio(&ordinary, &result.pcm),
        "timestamped audio differs from ordinary audio"
    );
    println!(
        "{} words timed over {:.2}s of audio, which is ordinary generation's",
        result.words.len(),
        result.pcm.len() as f64 / model.sample_rate() as f64
    );
    Ok(())
}

/// Equal up to float rounding: the decoder batches a varying number of frames, depending on how
/// fast generation runs, so two runs with the same seed differ by about 1e-6.
fn same_audio(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
}
