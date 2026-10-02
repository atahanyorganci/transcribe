//! SentencePiece vocabulary (`vocab.sentencepiece`: one piece per line, in id order),
//! decode side only. Decodes as `SentencePieceProcessor::decode_ids`: pieces joined with `▁`
//! as spaces, the leading space of a first normal piece dropped, `<unk>` as ` ⁇ `. Runs of
//! byte-fallback pieces (`<0xE3>`) decode as UTF-8 (invalid bytes replaced), and special
//! tokens ([`Vocab::with_special`]) are skipped. Shared by every SentencePiece model.

use std::collections::HashSet;

const SPACE: char = '\u{2581}';
const UNK: &str = "<unk>";
const UNK_TEXT: &str = " \u{2047} ";

#[derive(Clone, Debug)]
pub struct Vocab {
    pieces: Vec<String>,
    special: HashSet<u32>,
}

/// The byte of a byte-fallback piece (`<0x41>`).
fn byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok())?
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct VocabError(String);

impl Vocab {
    pub fn parse(text: &str) -> Result<Self, VocabError> {
        let pieces: Vec<String> = text.lines().map(str::to_owned).collect();
        if pieces.is_empty() {
            return Err(VocabError("empty vocabulary".into()));
        }
        Ok(Self {
            pieces,
            special: HashSet::new(),
        })
    }

    /// The vocabulary with `ids` as special tokens, which decoding skips.
    pub fn with_special(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.special = ids.into_iter().collect();
        self
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Text of `ids`; ids past the vocabulary (blank) and special tokens are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut first = true;
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(piece) = self.pieces.get(id as usize) else {
                continue;
            };
            if self.special.contains(&id) {
                continue;
            }
            if let Some(byte) = byte_piece(piece) {
                bytes.push(byte);
                continue;
            }
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
                first = false;
            }
            if piece == UNK {
                out.push_str(UNK_TEXT);
            } else {
                let text = piece.replace(SPACE, " ");
                out.push_str(if first {
                    text.strip_prefix(' ').unwrap_or(&text)
                } else {
                    &text
                });
            }
            first = false;
        }
        out.push_str(&String::from_utf8_lossy(&bytes));
        out
    }

    /// Whether `id` begins a word (its piece starts with `▁`).
    pub fn starts_word(&self, id: u32) -> bool {
        self.pieces
            .get(id as usize)
            .is_some_and(|piece| piece.starts_with(SPACE))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_like_sentencepiece() {
        let vocab = Vocab::parse("<unk>\n\u{2581}the\nre\n\u{2581}.\n,\n").unwrap();
        assert_eq!(vocab.len(), 5);
        assert_eq!(vocab.decode(&[1, 2]), "there");
        assert_eq!(vocab.decode(&[1, 1, 4]), "the the,");
        assert_eq!(vocab.decode(&[3]), ".");
        assert_eq!(vocab.decode(&[0, 2]), " \u{2047} re");
        assert_eq!(vocab.decode(&[1, 0, 2]), "the \u{2047} re");
        assert_eq!(vocab.decode(&[1, 99]), "the");
        assert!(vocab.starts_word(1) && !vocab.starts_word(2) && !vocab.starts_word(99));
        assert!(Vocab::parse("").is_err());
    }

    #[test]
    fn decodes_byte_fallback_and_skips_special_tokens() {
        let pieces = "<unk>\n<|en|>\n\u{2581}\n<0xD0>\n<0x9F>\n<0xE3>\nx\n";
        let vocab = Vocab::parse(pieces).unwrap().with_special([0, 1]);
        // "П" is D0 9F; the prompt's special token and <unk> are skipped, and a first `▁`
        // loses its space.
        assert_eq!(vocab.decode(&[1, 2, 3, 4, 6]), "Пx");
        assert_eq!(vocab.decode(&[6, 2, 3, 4]), "x П");
        assert_eq!(vocab.decode(&[0, 6]), "x");
        // A truncated sequence is replaced.
        assert_eq!(vocab.decode(&[6, 5]), "x\u{FFFD}");
    }
}
