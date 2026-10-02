//! Transcript segments shared by the transducers ([`crate::Parakeet`],
//! [`crate::Nemotron`]), offline and streamed.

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
    split(vocab, ids, times, &[], None, true).segments
}

/// Segments of a token stream whose end is decided, from [`split`].
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Split {
    pub segments: Vec<Segment>,
    /// Tokens the segments consumed; the ones after them are still open.
    pub consumed: usize,
    /// A segment ended at an end-of-utterance token.
    pub end_of_utterance: bool,
}

/// Segments of `ids` (with `times`, seconds) whose end is decided: at an utterance end (one
/// of `boundaries`, which isn't text), or at a token whose text ends with `.`, `!` or `?`
/// and that ends a word (the next token starts one or is an utterance end, or the audio
/// `ended`). Once the audio `ended`, the rest is a segment too. A segment is timed and
/// decoded from its text tokens; empty segments are dropped. `end_of_utterance` is whether
/// one ended at `eou`.
pub(crate) fn split(
    vocab: &Vocab,
    ids: &[u32],
    times: &[(f64, f64)],
    boundaries: &[u32],
    eou: Option<u32>,
    ended: bool,
) -> Split {
    let mut out = Split::default();
    let mut first = 0;
    let close = |out: &mut Split, first: usize, end: usize| {
        let span: Vec<usize> = (first..end)
            .filter(|&k| !boundaries.contains(&ids[k]))
            .collect();
        let tokens: Vec<u32> = span.iter().map(|&k| ids[k]).collect();
        let text = vocab.decode(&tokens).trim().to_owned();
        if let (false, Some(&a), Some(&b)) = (text.is_empty(), span.first(), span.last()) {
            out.segments.push(Segment {
                start: Duration::from_secs_f64(times[a].0),
                end: Duration::from_secs_f64(times[b].1),
                text,
                tokens,
            });
        }
    };
    for (k, &id) in ids.iter().enumerate() {
        if boundaries.contains(&id) {
            close(&mut out, first, k + 1);
            first = k + 1;
            out.end_of_utterance |= Some(id) == eou;
            continue;
        }
        if !vocab.decode(&[id]).ends_with(SENTENCE_END) {
            continue;
        }
        let decided = match ids.get(k + 1) {
            None => ended,
            Some(&next) => boundaries.contains(&next) || vocab.starts_word(next),
        };
        if decided {
            close(&mut out, first, k + 1);
            first = k + 1;
        }
    }
    if ended && first < ids.len() {
        close(&mut out, first, ids.len());
        first = ids.len();
    }
    out.consumed = first;
    out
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
