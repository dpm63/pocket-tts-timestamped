//! Port of `pocket_tts_timestamped/timestamps/text.py`: the prompts of a text, each with its
//! timed units and how its tokens map onto them.
//!
//! The prompts are prepared from the input as `TrackedText`, which knows the input character each
//! prompt character comes from. A word's unit is the prompt characters that come from that input
//! word; punctuation runs are units of their own, synthetic when preparation added them. Each
//! token is mapped onto the units its characters overlap.

use super::{Layout, Unit};
use crate::text::{
    TextOptions, prepare_tracked_text_prompt, split_into_best_sentences, track_chunks,
};
use crate::tokenizer::{SpanUnit, Tokenizer};
use crate::tracked::TrackedText;
use anyhow::Result;
use std::ops::Range;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

/// A word of the input, or the part of it one prompt speaks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    /// The word's position among the input's words, counting the ones no prompt speaks.
    pub index: usize,
    /// Its byte range in the input.
    pub range: Range<usize>,
}

/// One prompt for the model: a chunk of the input, prepared, with what timing it needs.
#[derive(Debug, Clone)]
pub struct TimestampedPrompt {
    pub prompt: TrackedText,
    pub frames_after_eos_guess: usize,
    pub tokens: Vec<u32>,
    /// The words this prompt speaks, in order.
    pub words: Vec<Word>,
    /// Its units and token mapping; `None` when it has no word to time. A word unit's `start` and
    /// `length` are the word's byte range in the input; other units have empty spans.
    pub layout: Option<Layout>,
}

/// Splits `text` into the prompts ordinary generation reads, and lays out each one for timing.
pub fn prepare_timestamped_prompts(
    tokenizer: &Tokenizer,
    text: &str,
    max_tokens: usize,
    options: &TextOptions,
) -> Result<Vec<TimestampedPrompt>> {
    let chunks = split_into_best_sentences(tokenizer, text, max_tokens, options)?;
    let mut prompts = Vec::with_capacity(chunks.len());
    let mut guesses = Vec::with_capacity(chunks.len());
    for chunk in track_chunks(text, &chunks, options)? {
        let (prompt, guess) = prepare_tracked_text_prompt(&chunk, options)?;
        prompts.push(prompt);
        guesses.push(guess);
    }
    let words = chunk_words(text, &prompts);
    prompts
        .into_iter()
        .zip(guesses)
        .zip(words)
        .map(|((prompt, frames_after_eos_guess), words)| {
            let units = units(&prompt, &words);
            let pieces = tokenizer.encode_with_spans(&prompt.text())?;
            let layout = units.iter().any(|u| u.word.is_some()).then(|| {
                let token_to_unit = token_to_unit(&prompt, &units, &pieces.spans, pieces.unit);
                Layout {
                    units: units
                        .iter()
                        .map(|u| match u.word {
                            Some(w) => Unit {
                                start: words[w].range.start,
                                length: words[w].range.len(),
                                word_index: words[w].index as i32,
                                synthetic: false,
                            },
                            None => Unit {
                                start: 0,
                                length: 0,
                                word_index: -1,
                                synthetic: u.synthetic,
                            },
                        })
                        .collect(),
                    token_to_unit,
                }
            });
            Ok(TimestampedPrompt {
                prompt,
                frames_after_eos_guess,
                tokens: pieces.ids,
                words,
                layout,
            })
        })
        .collect()
}

/// Python's `str.isalnum`.
fn is_word_character(c: char) -> bool {
    use GeneralCategory::*;
    matches!(
        get_general_category(c),
        UppercaseLetter
            | LowercaseLetter
            | TitlecaseLetter
            | ModifierLetter
            | OtherLetter
            | DecimalNumber
            | LetterNumber
            | OtherNumber
    )
}

fn is_combining_mark(c: char) -> bool {
    use GeneralCategory::*;
    matches!(
        get_general_category(c),
        NonspacingMark | SpacingMark | EnclosingMark
    )
}

fn is_punctuation(c: char) -> bool {
    use GeneralCategory::*;
    matches!(
        get_general_category(c),
        ConnectorPunctuation
            | DashPunctuation
            | OpenPunctuation
            | ClosePunctuation
            | InitialPunctuation
            | FinalPunctuation
            | OtherPunctuation
    )
}

const WORD_CONTINUATIONS: &str = "-\u{2010}\u{2011}'\u{2019}";

/// The words of `text`, as byte ranges: letters and digits, with their combining marks, joined by
/// inner hyphens and apostrophes ("blue-green", "isn't").
pub fn lexical_word_spans(text: &str) -> Vec<Range<usize>> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let byte_at = |i: usize| chars.get(i).map_or(text.len(), |(b, _)| *b);
    let mut spans = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if !is_word_character(chars[index].1) {
            index += 1;
            continue;
        }
        let begin = index;
        loop {
            while index < chars.len()
                && (is_word_character(chars[index].1) || is_combining_mark(chars[index].1))
            {
                index += 1;
            }
            if index + 1 < chars.len()
                && WORD_CONTINUATIONS.contains(chars[index].1)
                && is_word_character(chars[index + 1].1)
            {
                index += 1;
                continue;
            }
            break;
        }
        let span = byte_at(begin)..byte_at(index);
        // A compatibility character such as the halfwidth sound mark "ﾞ" counts as a letter but
        // is only a combining mark once normalized: it is not pronounced as a word.
        if text[span.clone()].nfkc().any(is_word_character) {
            spans.push(span);
        }
    }
    spans
}

/// The words each prompt speaks.
///
/// A word whose characters went to two prompts is timed as one word in each, its text split where
/// the second prompt starts. A word no prompt contains, like one `replace_characters` deletes, is
/// left out with a warning; its index is skipped, so later indices do not shift.
pub fn chunk_words(source: &str, prompts: &[TrackedText]) -> Vec<Vec<Word>> {
    let lexical = lexical_word_spans(source);
    let mut word_at = vec![usize::MAX; source.len()];
    for (word, span) in lexical.iter().enumerate() {
        word_at[span.clone()].fill(word);
    }
    // For each word, the first input byte each prompt holds of it.
    let mut starts: Vec<Vec<(usize, usize)>> = vec![Vec::new(); lexical.len()];
    for (prompt_index, prompt) in prompts.iter().enumerate() {
        for &origin in prompt.origins().iter().flatten() {
            let word = word_at[origin];
            if word == usize::MAX {
                continue;
            }
            match starts[word].iter_mut().find(|(p, _)| *p == prompt_index) {
                Some((_, start)) => *start = (*start).min(origin),
                None => starts[word].push((prompt_index, origin)),
            }
        }
    }

    let mut words: Vec<Vec<Word>> = vec![Vec::new(); prompts.len()];
    let mut word_index = 0;
    let mut omitted = 0;
    for (span, mut parts) in lexical.into_iter().zip(starts) {
        if parts.is_empty() {
            omitted += 1;
            word_index += 1;
            continue;
        }
        parts.sort();
        let mut begins: Vec<usize> = std::iter::once(span.start)
            .chain(parts[1..].iter().map(|(_, begin)| *begin))
            .collect();
        if begins.windows(2).any(|w| w[1] <= w[0]) {
            parts.truncate(1);
            begins.truncate(1);
        }
        let ends = begins[1..].iter().copied().chain(std::iter::once(span.end));
        for ((prompt_index, _), (begin, end)) in parts.iter().zip(begins.iter().copied().zip(ends))
        {
            words[*prompt_index].push(Word {
                index: word_index,
                range: begin..end,
            });
            word_index += 1;
        }
    }
    if omitted > 0 {
        log::warn!(
            "Timestamp text mapping omitted {omitted} source word(s); audio generation continues"
        );
    }
    words
}

/// A timed unit of a prompt: a word's characters, or a run of punctuation.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptUnit {
    /// Its character range in the prompt.
    span: Range<usize>,
    /// Its index in the prompt's words, for a word.
    word: Option<usize>,
    synthetic: bool,
}

fn units(prompt: &TrackedText, words: &[Word]) -> Vec<PromptUnit> {
    let mut units = Vec::new();
    let mut covered = vec![false; prompt.len()];
    // The prompt span of each word: from its first character to its last one.
    let mut spans: Vec<Option<(usize, usize)>> = vec![None; words.len()];
    for (index, origin) in prompt.origins().iter().enumerate() {
        let Some(origin) = *origin else { continue };
        let position = words.partition_point(|w| w.range.start <= origin);
        if position > 0 && origin < words[position - 1].range.end {
            let span = spans[position - 1].get_or_insert((index, index));
            span.1 = index;
        }
    }
    for (word, span) in spans.into_iter().enumerate() {
        if let Some((first, last)) = span {
            units.push(PromptUnit {
                span: first..last + 1,
                word: Some(word),
                synthetic: false,
            });
            covered[first..=last].fill(true);
        }
    }

    let chars = prompt.chars();
    let mut index = 0;
    while index < chars.len() {
        if covered[index] || !is_punctuation(chars[index]) {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < chars.len() && !covered[end] && is_punctuation(chars[end]) {
            end += 1;
        }
        // Punctuation that preparation added, like a final period, is not in the input.
        let synthetic = prompt.origins()[index..end].iter().all(Option::is_none);
        units.push(PromptUnit {
            span: index..end,
            word: None,
            synthetic,
        });
        index = end;
    }
    units.sort_by_key(|u| (u.span.start, u.span.end));
    units
}

/// Each row spreads one token over the units its text overlaps, in proportion.
fn token_to_unit(
    prompt: &TrackedText,
    units: &[PromptUnit],
    piece_spans: &[(usize, usize)],
    unit: SpanUnit,
) -> Vec<Vec<f32>> {
    let boundaries: Vec<usize> = match unit {
        SpanUnit::Chars => (0..=prompt.len()).collect(),
        SpanUnit::Bytes => std::iter::once(0)
            .chain(prompt.chars().iter().scan(0, |end, c| {
                *end += c.len_utf8();
                Some(*end)
            }))
            .collect(),
    };
    piece_spans
        .iter()
        .map(|&(begin, end)| {
            let overlaps: Vec<f32> = units
                .iter()
                .map(|u| {
                    let (unit_begin, unit_end) = (boundaries[u.span.start], boundaries[u.span.end]);
                    end.min(unit_end).saturating_sub(begin.max(unit_begin)) as f32
                })
                .collect();
            let total: f32 = overlaps.iter().sum();
            if total > 0. {
                overlaps.iter().map(|o| o / total).collect()
            } else {
                overlaps
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(text: &str, spans: &[Range<usize>]) -> Vec<String> {
        spans.iter().map(|s| text[s.clone()].to_string()).collect()
    }

    #[test]
    fn words_keep_their_marks_and_inner_joiners() {
        let text = "l’esprit isn't blue‑green, a\u{327}\u{301} 3.14 Price_1 X ﾞ Y 😀";
        assert_eq!(
            texts(text, &lexical_word_spans(text)),
            [
                "l’esprit",
                "isn't",
                "blue‑green",
                "a\u{327}\u{301}",
                "3",
                "14",
                "Price",
                "1",
                "X",
                "Y"
            ]
        );
    }

    #[test]
    fn a_word_split_between_prompts_is_timed_in_each_and_deleted_words_keep_their_index() {
        let prompts = [
            TrackedText::from_parts(vec!['A', '.'], vec![Some(0), None]),
            TrackedText::from_parts(
                vec!['B', ' ', 'C', 'D', '.'],
                vec![Some(1), Some(2), Some(5), Some(6), Some(7)],
            ),
        ];
        let words = chunk_words("AB x CD.", &prompts);
        assert_eq!(
            words,
            [
                vec![Word {
                    index: 0,
                    range: 0..1
                }],
                vec![
                    Word {
                        index: 1,
                        range: 1..2
                    },
                    Word {
                        index: 3,
                        range: 5..7
                    }
                ]
            ]
        );
    }

    #[test]
    fn only_added_punctuation_is_synthetic_and_tokens_spread_over_overlapped_units() {
        let source = "hi, yo";
        let prompt = TrackedText::source(source)
            .upper_at(0)
            .concat(&TrackedText::inserted(".", None));
        let words = chunk_words(source, std::slice::from_ref(&prompt)).remove(0);
        let units = units(&prompt, &words);
        assert_eq!(
            units,
            [
                PromptUnit {
                    span: 0..2,
                    word: Some(0),
                    synthetic: false
                },
                PromptUnit {
                    span: 2..3,
                    word: None,
                    synthetic: false
                },
                PromptUnit {
                    span: 4..6,
                    word: Some(1),
                    synthetic: false
                },
                PromptUnit {
                    span: 6..7,
                    word: None,
                    synthetic: true
                },
            ]
        );
        // One token over "Hi," and one over " yo.".
        let mapping = token_to_unit(&prompt, &units, &[(0, 3), (3, 7)], SpanUnit::Chars);
        assert_eq!(mapping[0], [2. / 3., 1. / 3., 0., 0.]);
        assert_eq!(mapping[1], [0., 0., 2. / 3., 1. / 3.]);
    }
}
