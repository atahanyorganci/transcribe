//! Transcript segments shared by the transducers ([`crate::Parakeet`],
//! [`crate::Nemotron`]).

use std::time::Duration;

use transcribe_core::Segment;

use crate::parakeet::Vocab;

/// Characters ending a sentence: a segment ends at a word ending with one of them.
const SENTENCE_END: [char; 3] = ['.', '!', '?'];

/// One segment per sentence: a sentence ends at a token whose text ends with `.`, `!` or
/// `?` and that ends a word (the next token starts one, or there is none), and at the last
/// token. A segment starts at its first token's start and ends at its last token's end
/// (`times`, seconds); its text is its tokens decoded and trimmed. Empty segments are
/// dropped.
pub(crate) fn sentences(vocab: &Vocab, ids: &[u32], times: &[(f64, f64)]) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut first = 0;
    for k in 0..ids.len() {
        let text = vocab.decode(&[ids[k]]);
        let ends_word = ids.get(k + 1).is_none_or(|&next| vocab.starts_word(next));
        let sentence = text.ends_with(SENTENCE_END) && ends_word;
        if sentence || k + 1 == ids.len() {
            let tokens = ids[first..=k].to_vec();
            let text = vocab.decode(&tokens).trim().to_owned();
            if !text.is_empty() {
                segments.push(Segment {
                    start: Duration::from_secs_f64(times[first].0),
                    end: Duration::from_secs_f64(times[k].1),
                    text,
                    tokens,
                });
            }
            first = k + 1;
        }
    }
    segments
}

/// One segment of `ids` from 0 to `end`, if its text isn't empty.
pub(crate) fn whole(vocab: &Vocab, ids: Vec<u32>, end: Duration) -> Vec<Segment> {
    let text = vocab.decode(&ids).trim().to_owned();
    if text.is_empty() {
        return Vec::new();
    }
    vec![Segment {
        start: Duration::ZERO,
        end,
        text,
        tokens: ids,
    }]
}
