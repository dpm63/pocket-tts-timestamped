//! Text that remembers where each of its characters came from in the user's input.
//!
//! Text preparation edits the input (trimming, character replacements, capitalization, added
//! punctuation, padding) before the model reads it. Word timestamps need to know which input word
//! each prepared character belongs to, so preparation runs on `TrackedText`, whose operations
//! mirror the `str` ones it uses and carry each character's origin along.

use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackedText {
    chars: Vec<char>,
    /// For each character, the byte offset in the input of the character it came from, or None
    /// when preparation inserted it.
    origins: Vec<Option<usize>>,
}

impl TrackedText {
    /// The input itself: every character is its own origin.
    pub fn source(text: &str) -> Self {
        let (origins, chars) = text.char_indices().map(|(i, c)| (Some(i), c)).unzip();
        Self { chars, origins }
    }

    /// Text added by preparation, attributed to `origin` when it replaces input text.
    pub fn inserted(text: &str, origin: Option<usize>) -> Self {
        let chars: Vec<char> = text.chars().collect();
        let origins = vec![origin; chars.len()];
        Self { chars, origins }
    }

    pub fn from_parts(chars: Vec<char>, origins: Vec<Option<usize>>) -> Self {
        assert_eq!(chars.len(), origins.len(), "one origin per character");
        Self { chars, origins }
    }

    pub fn text(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    pub fn origins(&self) -> &[Option<usize>] {
        &self.origins
    }

    /// The number of characters.
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// The characters in `range`, a range of character indices.
    pub fn slice(&self, range: Range<usize>) -> Self {
        Self {
            chars: self.chars[range.clone()].to_vec(),
            origins: self.origins[range].to_vec(),
        }
    }

    pub fn push(&mut self, other: &Self) {
        self.chars.extend_from_slice(&other.chars);
        self.origins.extend_from_slice(&other.origins);
    }

    pub fn concat(mut self, other: &Self) -> Self {
        self.push(other);
        self
    }

    /// `str::trim`.
    pub fn trim(&self) -> Self {
        self.trim_start_matches(char::is_whitespace)
            .trim_end_matches(char::is_whitespace)
    }

    /// `str::trim_start_matches` with a predicate.
    pub fn trim_start_matches(&self, mut pattern: impl FnMut(char) -> bool) -> Self {
        let start = self
            .chars
            .iter()
            .position(|&c| !pattern(c))
            .unwrap_or(self.len());
        self.slice(start..self.len())
    }

    /// `str::trim_end_matches` with a predicate.
    pub fn trim_end_matches(&self, mut pattern: impl FnMut(char) -> bool) -> Self {
        let end = self
            .chars
            .iter()
            .rposition(|&c| !pattern(c))
            .map_or(0, |i| i + 1);
        self.slice(0..end)
    }

    /// `str::replace`; the i-th new character comes from the i-th old one, or the last.
    pub fn replace(&self, old: &str, new: &str) -> Self {
        let old: Vec<char> = old.chars().collect();
        assert!(
            !old.is_empty(),
            "TrackedText::replace needs a non-empty pattern"
        );
        let new: Vec<char> = new.chars().collect();
        let mut out = Self::default();
        let mut i = 0;
        while i < self.len() {
            if self.chars[i..].starts_with(&old) {
                let old_origins = &self.origins[i..i + old.len()];
                out.chars.extend_from_slice(&new);
                out.origins
                    .extend((0..new.len()).map(|j| old_origins[j.min(old.len() - 1)]));
                i += old.len();
            } else {
                out.chars.push(self.chars[i]);
                out.origins.push(self.origins[i]);
                i += 1;
            }
        }
        out
    }

    /// `str::replace` with a set of characters: each is replaced by `new` and keeps its origin.
    pub fn replace_chars(&self, from: &[char], new: char) -> Self {
        Self {
            chars: self
                .chars
                .iter()
                .map(|c| if from.contains(c) { new } else { *c })
                .collect(),
            origins: self.origins.clone(),
        }
    }

    /// Replaces characters by the table's strings, which come from the character they replace.
    pub fn translate(&self, table: &BTreeMap<char, String>) -> Self {
        let mut out = Self::default();
        for (&c, &origin) in self.chars.iter().zip(&self.origins) {
            match table.get(&c) {
                Some(replacement) => out.push(&Self::inserted(replacement, origin)),
                None => {
                    out.chars.push(c);
                    out.origins.push(origin);
                }
            }
        }
        out
    }

    /// `text.split_whitespace().collect::<Vec<_>>().join(" ")`: each separator comes from the
    /// gap's first character.
    pub fn collapse_whitespace(&self) -> Self {
        let mut out = Self::default();
        let mut gap_origin = None;
        let mut in_gap = false;
        for (&c, &origin) in self.chars.iter().zip(&self.origins) {
            if c.is_whitespace() {
                if !in_gap {
                    gap_origin = origin;
                    in_gap = true;
                }
                continue;
            }
            if in_gap && !out.is_empty() {
                out.chars.push(' ');
                out.origins.push(gap_origin);
            }
            in_gap = false;
            out.chars.push(c);
            out.origins.push(origin);
        }
        out
    }

    /// Uppercases one character, which may become several ("ß" -> "SS").
    pub fn upper_at(&self, index: usize) -> Self {
        let upper: String = self.chars[index].to_uppercase().collect();
        self.slice(0..index)
            .concat(&Self::inserted(&upper, self.origins[index]))
            .concat(&self.slice(index + 1..self.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(text: &TrackedText) -> Vec<(char, Option<usize>)> {
        text.chars()
            .iter()
            .copied()
            .zip(text.origins().iter().copied())
            .collect()
    }

    #[test]
    fn origins_are_byte_offsets_in_the_input() {
        assert_eq!(
            pairs(&TrackedText::source("aé b")),
            vec![
                ('a', Some(0)),
                ('é', Some(1)),
                (' ', Some(3)),
                ('b', Some(4))
            ]
        );
    }

    #[test]
    fn operations_match_the_str_ones() {
        let cases = ["  a  b   c ", "a;b;", "aaa", "", " \t\n "];
        for text in cases {
            let tracked = TrackedText::source(text);
            assert_eq!(tracked.trim().text(), text.trim());
            assert_eq!(tracked.replace("  ", " ").text(), text.replace("  ", " "));
            assert_eq!(tracked.replace("aa", "b").text(), text.replace("aa", "b"));
            assert_eq!(
                tracked.collapse_whitespace().text(),
                text.split_whitespace().collect::<Vec<_>>().join(" ")
            );
        }
    }

    #[test]
    fn replacements_come_from_what_they_replace() {
        assert_eq!(
            pairs(&TrackedText::source("a  b").replace("  ", " ")),
            vec![('a', Some(0)), (' ', Some(1)), ('b', Some(3))]
        );
        let table = BTreeMap::from([('"', String::new()), ('x', "ks".to_string())]);
        assert_eq!(
            pairs(&TrackedText::source("\"x").translate(&table)),
            vec![('k', Some(1)), ('s', Some(1))]
        );
        assert_eq!(
            pairs(&TrackedText::source("ßa").upper_at(0)),
            vec![('S', Some(0)), ('S', Some(0)), ('a', Some(2))]
        );
    }
}
