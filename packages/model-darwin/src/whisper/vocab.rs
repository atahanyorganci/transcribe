//! Byte-level BPE vocabulary in tiktoken format (`<base64 token bytes> <rank>` per line).
//!
//! Only decoding is needed: prompts consist of special tokens. Ranks are token ids; ids at or
//! above the vocabulary size (EOT, language, task and timestamp tokens) carry no text.

use base64::{Engine, engine::general_purpose::STANDARD};

#[derive(Clone, Debug)]
pub struct Vocab {
    tokens: Vec<Vec<u8>>,
}

#[derive(Debug, thiserror::Error)]
#[error("line {line}: {reason}")]
pub struct VocabError {
    line: usize,
    reason: String,
}

impl Vocab {
    pub fn parse(text: &str) -> Result<Self, VocabError> {
        let mut tokens: Vec<Vec<u8>> = Vec::new();
        for (index, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let error = |reason: String| VocabError {
                line: index + 1,
                reason,
            };
            let (encoded, rank) = line
                .split_once(' ')
                .ok_or_else(|| error("expected `<base64> <rank>`".into()))?;
            let rank: usize = rank
                .trim()
                .parse()
                .map_err(|e| error(format!("rank: {e}")))?;
            // Whisper's multilingual vocabulary has `= 50256`: padding only, an empty token
            // to Python's lenient decoder (tiktoken loads it the same way).
            let bytes = if encoded.trim_end_matches('=').is_empty() {
                Vec::new()
            } else {
                STANDARD
                    .decode(encoded)
                    .map_err(|e| error(format!("base64: {e}")))?
            };
            if tokens.len() <= rank {
                tokens.resize(rank + 1, Vec::new());
            }
            tokens[rank] = bytes;
        }
        Ok(Self { tokens })
    }

    /// Number of text tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Text of `ids`; special tokens are skipped and invalid UTF-8 is replaced.
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .filter_map(|&id| self.tokens.get(id as usize))
            .flatten()
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_bytes_and_skips_special_tokens() {
        // "Hello" = 0, " wor" = 1, "ld" = 2, a lone UTF-8 continuation byte = 3
        let vocab = Vocab::parse("SGVsbG8= 0\nIHdvcg== 1\nbGQ= 2\ngA== 3\n= 4\n").unwrap();
        assert_eq!(vocab.len(), 5);
        assert_eq!(vocab.decode(&[4]), "");
        assert_eq!(vocab.decode(&[0, 1, 2, 50_000]), "Hello world");
        assert_eq!(vocab.decode(&[3]), "\u{fffd}");
        assert!(Vocab::parse("not-a-line").is_err());
    }
}
