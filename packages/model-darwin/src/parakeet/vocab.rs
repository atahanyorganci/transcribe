//! SentencePiece vocabulary (`vocab.sentencepiece`: one piece per line, in id order),
//! decode side only. Decodes as `SentencePieceProcessor::decode_ids`: pieces joined with `▁`
//! as spaces, the leading space of a first normal piece dropped, `<unk>` as ` ⁇ `.

const SPACE: char = '\u{2581}';
const UNK: &str = "<unk>";
const UNK_TEXT: &str = " \u{2047} ";

#[derive(Clone, Debug)]
pub struct Vocab {
    pieces: Vec<String>,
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
        Ok(Self { pieces })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Text of `ids`; ids past the vocabulary (blank) are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut first = true;
        for &id in ids {
            let Some(piece) = self.pieces.get(id as usize) else {
                continue;
            };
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
}
