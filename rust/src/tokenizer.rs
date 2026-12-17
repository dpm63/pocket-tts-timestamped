//! Port of `pocket_tts/modules/text_conditioner.py`: a SentencePiece `.model` or a Hugging Face
//! `tokenizer.json`, picked from the config's `tokenizer` field or the file's suffix.

use anyhow::{Context, Result, bail};
use std::sync::Arc;

pub enum Tokenizer {
    SentencePiece(sentencepiece::SentencePieceProcessor),
    Json(Box<tokenizers::Tokenizer>),
}

impl Tokenizer {
    pub fn load(n_bins: usize, tokenizer_path: &str, kind: &str) -> Result<Self> {
        let is_json = kind == "tokenizers"
            || kind == "json"
            || tokenizer_path.split('@').next().unwrap().ends_with(".json");
        let local_path = crate::download::download_if_necessary(tokenizer_path)?;
        if is_json {
            log::info!("Loading tokenizers json from {tokenizer_path}");
            let tokenizer = tokenizers::Tokenizer::from_file(&local_path)
                .map_err(|e| anyhow::anyhow!("{e}"))
                .with_context(|| format!("cannot load {}", local_path.display()))?;
            let vocab_size = tokenizer.get_vocab_size(true);
            if vocab_size != n_bins {
                bail!("tokenizer has vocab size={vocab_size} but nbins={n_bins} was specified")
            }
            Ok(Self::Json(Box::new(tokenizer)))
        } else {
            log::info!("Loading sentencepiece tokenizer from {tokenizer_path}");
            let sp = sentencepiece::SentencePieceProcessor::open(&local_path)
                .with_context(|| format!("cannot load {}", local_path.display()))?;
            if sp.len() != n_bins {
                bail!(
                    "sentencepiece tokenizer has vocab size={} but nbins={n_bins} was specified",
                    sp.len()
                )
            }
            Ok(Self::SentencePiece(sp))
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::SentencePiece(sp) => Ok(sp.encode(text)?.into_iter().map(|p| p.id).collect()),
            // `add_special_tokens` as in Python's `Tokenizer.encode` default.
            Self::Json(tok) => Ok(tok
                .encode(text, true)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .get_ids()
                .to_vec()),
        }
    }

    /// The tokens of `text` and the span of `text` each covers, as Python's
    /// `_SentencePieceLayoutReader` reads them: in bytes from SentencePiece, in characters from a
    /// `tokenizer.json`. Byte-fallback pieces of one character each get the whole character.
    pub fn encode_with_spans(&self, text: &str) -> Result<PieceSpans> {
        let (ids, spans, pieces, unit) = match self {
            Self::SentencePiece(sp) => {
                let pieces = sp.encode(text)?;
                let spans = pieces
                    .iter()
                    .map(|p| (p.span.0 as usize, p.span.1 as usize))
                    .collect();
                let ids = pieces.iter().map(|p| p.id).collect();
                let pieces = pieces.into_iter().map(|p| p.piece).collect();
                (ids, spans, pieces, SpanUnit::Bytes)
            }
            Self::Json(tok) => {
                let encoding = tok.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
                // Byte offsets, like Rust's, become the character offsets Python's are.
                let mut char_index = vec![0; text.len() + 1];
                let mut chars = 0;
                for (byte, c) in text.char_indices() {
                    char_index[byte..byte + c.len_utf8()].fill(chars);
                    chars += 1;
                }
                char_index[text.len()] = chars;
                let spans = encoding
                    .get_offsets()
                    .iter()
                    .map(|&(begin, end)| (char_index[begin], char_index[end]))
                    .collect();
                (
                    encoding.get_ids().to_vec(),
                    spans,
                    encoding.get_tokens().to_vec(),
                    SpanUnit::Chars,
                )
            }
        };
        Ok(PieceSpans {
            ids,
            spans: expand_byte_fallback_spans(spans, &pieces),
            unit,
        })
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        match self {
            Self::SentencePiece(sp) => Ok(sp.decode_piece_ids(ids)?),
            Self::Json(tok) => tok.decode(ids, true).map_err(|e| anyhow::anyhow!("{e}")),
        }
    }
}

/// Whether `PieceSpans::spans` count bytes or characters of the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanUnit {
    Bytes,
    Chars,
}

/// The tokens of a text, and the `[begin, end)` span of the text each token covers.
#[derive(Debug, Clone)]
pub struct PieceSpans {
    pub ids: Vec<u32>,
    pub spans: Vec<(usize, usize)>,
    pub unit: SpanUnit,
}

/// The byte of a byte-fallback piece such as `<0xE4>`.
fn byte_piece_value(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn utf8_sequence_length(first_byte: u8) -> usize {
    match first_byte {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 1,
    }
}

/// Gives every byte piece of one character the character's complete span, as Python's
/// `_expand_byte_fallback_spans`.
fn expand_byte_fallback_spans(
    mut spans: Vec<(usize, usize)>,
    pieces: &[String],
) -> Vec<(usize, usize)> {
    let mut index = 0;
    while index < pieces.len() {
        let Some(first_byte) = byte_piece_value(&pieces[index]) else {
            index += 1;
            continue;
        };
        let length = utf8_sequence_length(first_byte);
        let bytes: Vec<Option<u8>> = pieces[index..pieces.len().min(index + length)]
            .iter()
            .map(|p| byte_piece_value(p))
            .collect();
        let valid = bytes.len() == length
            && bytes.iter().all(Option::is_some)
            && bytes[1..]
                .iter()
                .all(|b| b.is_some_and(|b| (0x80..=0xBF).contains(&b)));
        let end = if valid { index + length } else { index + 1 };
        let begin_offset = spans[index..end].iter().map(|s| s.0).min().unwrap();
        let end_offset = spans[index..end].iter().map(|s| s.1).max().unwrap();
        if end_offset > begin_offset {
            spans[index..end].fill((begin_offset, end_offset));
        }
        index = end;
    }
    spans
}

/// The tokenizer as xn-ptts's flow LM holds it, shared with the text chunking.
pub struct SharedTokenizer(pub Arc<Tokenizer>);

impl ptts::Tokenizer for SharedTokenizer {
    fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
        self.0
            .encode(text)
            .map_err(|e| xn::Error::msg(format!("{e:#}")))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        self.0
            .decode(tokens)
            .map_err(|e| xn::Error::msg(format!("{e:#}")))
    }
}
