//! Lays out the texts of fixtures produced by `check-layout-parity.py` in Rust, and checks that
//! the prompts, tokens, words and token-to-unit mappings are Python's.
use anyhow::{Context, Result, ensure};
use pocket_tts_timestamped::config::Config;
use pocket_tts_timestamped::text::TextOptions;
use pocket_tts_timestamped::timestamps::text::prepare_timestamped_prompts;
use pocket_tts_timestamped::tokenizer::Tokenizer;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Prompt {
    text: String,
    tokens: Vec<u32>,
    /// Word index, and its byte range in the input.
    words: Vec<(usize, usize, usize)>,
    /// Each unit's word index (-1 for punctuation) and whether it is synthetic.
    units: Option<Vec<(i32, bool)>>,
    token_to_unit: Option<Vec<Vec<f32>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Case {
    config: String,
    text: String,
    max_tokens: usize,
    prompts: Vec<Prompt>,
}

fn main() -> Result<()> {
    let file = std::env::args().nth(1).context("fixture path required")?;
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(file)?)?;
    let mut loaded: HashMap<String, (Tokenizer, TextOptions)> = HashMap::new();
    for case in &cases {
        if !loaded.contains_key(&case.config) {
            let (config, _) = Config::load(Some(&case.config), None)?;
            let table = &config.flow_lm.lookup_table;
            let tokenizer = Tokenizer::load(table.n_bins, &table.tokenizer_path, &table.tokenizer)?;
            loaded.insert(
                case.config.clone(),
                (tokenizer, TextOptions::from_config(&config)),
            );
        }
        let (tokenizer, options) = &loaded[&case.config];
        let name = format!(
            "{} {:?} max_tokens={}",
            case.config, case.text, case.max_tokens
        );
        let prompts = prepare_timestamped_prompts(tokenizer, &case.text, case.max_tokens, options)
            .with_context(|| name.clone())?;
        ensure!(
            prompts.len() == case.prompts.len(),
            "{name}: prompt count differs"
        );
        for (actual, expected) in prompts.iter().zip(&case.prompts) {
            ensure!(
                actual.prompt.text() == expected.text,
                "{name}: prompt {:?} != {:?}",
                actual.prompt.text(),
                expected.text
            );
            ensure!(actual.tokens == expected.tokens, "{name}: tokens differ");
            let words: Vec<(usize, usize, usize)> = actual
                .words
                .iter()
                .map(|w| (w.index, w.range.start, w.range.end))
                .collect();
            ensure!(
                words == expected.words,
                "{name}: words {words:?} != {:?}",
                expected.words
            );
            match (&actual.layout, &expected.units, &expected.token_to_unit) {
                (None, None, None) => {}
                (Some(layout), Some(units), Some(mapping)) => {
                    let actual_units: Vec<(i32, bool)> = layout
                        .units
                        .iter()
                        .map(|u| (u.word_index, u.synthetic))
                        .collect();
                    ensure!(
                        &actual_units == units,
                        "{name}: units {actual_units:?} != {units:?}"
                    );
                    ensure!(
                        layout.token_to_unit.len() == mapping.len()
                            && layout.token_to_unit.iter().zip(mapping).all(|(a, e)| {
                                a.len() == e.len()
                                    && a.iter().zip(e).all(|(a, e)| (a - e).abs() < 1e-6)
                            }),
                        "{name}: token mapping {:?} != {mapping:?}",
                        layout.token_to_unit
                    );
                    layout.validate(actual.tokens.len())?;
                }
                _ => anyhow::bail!("{name}: one side times the prompt and the other does not"),
            }
        }
    }
    println!("Python/Rust layout parity: {} cases", cases.len());
    Ok(())
}
