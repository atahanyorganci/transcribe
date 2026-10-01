//! Long-form decoding rules of `whisper.transcribe`: splitting a timestamped window into
//! segments and choosing where the next window starts. Mirrors `split_window` in
//! `transcribe_model_mlx.decode.whisper` (same arithmetic, so times match exactly).

/// Mel frames per second (16 kHz audio, hop 160).
pub const FRAMES_PER_SECOND: usize = 100;
/// Mel frames per timestamp step (the encoder halves the frame rate).
pub const INPUT_STRIDE: usize = 2;
/// Seconds per timestamp step.
pub const TIME_PRECISION: f64 = 0.02;
/// A window is skipped as silence when `<|nospeech|>` is likelier than this…
pub const NO_SPEECH_THRESHOLD: f32 = 0.6;
/// … and the average log-probability of its tokens is at most this.
pub const LOGPROB_THRESHOLD: f32 = -1.0;

/// A segment of a window: start and end in seconds, and its tokens (timestamps included).
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub start: f64,
    pub end: f64,
    pub tokens: Vec<u32>,
}

/// Splits the sampled `tokens` of a window starting at mel frame `seek` and spanning
/// `segment_frames` into segments, and returns how many frames to advance.
///
/// Segments end where two timestamps follow each other. If the window ends with a single
/// timestamp every segment is complete and the whole window is consumed; otherwise the next
/// window starts at the end of the last complete segment, so speech cut off at the window's
/// end is decoded again. A window without timestamp pairs is one segment, ending at its last
/// timestamp if it has one.
pub fn split_window(
    tokens: &[u32],
    timestamp_begin: u32,
    seek: usize,
    segment_frames: usize,
) -> (Vec<Piece>, usize) {
    let time_offset = seek as f64 / FRAMES_PER_SECOND as f64;
    let seconds = |token: u32| time_offset + f64::from(token - timestamp_begin) * TIME_PRECISION;
    let is_timestamp = |token: &u32| *token >= timestamp_begin;
    let n = tokens.len();
    let single_ending = n >= 2 && !is_timestamp(&tokens[n - 2]) && is_timestamp(&tokens[n - 1]);
    let mut slices: Vec<usize> = (0..n.saturating_sub(1))
        .filter(|&i| is_timestamp(&tokens[i]) && is_timestamp(&tokens[i + 1]))
        .map(|i| i + 1)
        .collect();
    let (pieces, advance) = if slices.is_empty() {
        let mut duration = segment_frames as f64 / FRAMES_PER_SECOND as f64;
        if let Some(&last) = tokens.iter().rev().find(|t| is_timestamp(t))
            && last != timestamp_begin
        {
            duration = f64::from(last - timestamp_begin) * TIME_PRECISION;
        }
        let piece = Piece {
            start: time_offset,
            end: time_offset + duration,
            tokens: tokens.to_vec(),
        };
        (vec![piece], segment_frames)
    } else {
        if single_ending {
            slices.push(n);
        }
        let mut pieces = Vec::with_capacity(slices.len());
        let mut last = 0;
        for &current in &slices {
            let sliced = &tokens[last..current];
            pieces.push(Piece {
                start: seconds(sliced[0]),
                end: seconds(sliced[sliced.len() - 1]),
                tokens: sliced.to_vec(),
            });
            last = current;
        }
        let advance = if single_ending {
            segment_frames
        } else {
            (tokens[last - 1] - timestamp_begin) as usize * INPUT_STRIDE
        };
        (pieces, advance)
    };
    // Never stall (not reachable under the timestamp rules, but cheap to rule out).
    (pieces, if advance > 0 { advance } else { segment_frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TB: u32 = 1000;

    fn ts(seconds: f64) -> u32 {
        TB + (seconds / TIME_PRECISION).round() as u32
    }

    #[test]
    fn complete_window_is_consumed() {
        // <0.00> a b <1.00><1.00> c <2.50>   (ends with a single timestamp)
        let tokens = [ts(0.0), 1, 2, ts(1.0), ts(1.0), 3, ts(2.5)];
        let (pieces, advance) = split_window(&tokens, TB, 300, 3000);
        assert_eq!(advance, 3000);
        assert_eq!(pieces.len(), 2);
        assert_eq!((pieces[0].start, pieces[0].end), (3.0, 4.0));
        assert_eq!(pieces[0].tokens, [ts(0.0), 1, 2, ts(1.0)]);
        assert_eq!((pieces[1].start, pieces[1].end), (4.0, 5.5));
        assert_eq!(pieces[1].tokens, [ts(1.0), 3, ts(2.5)]);
    }

    #[test]
    fn cut_off_speech_is_decoded_again() {
        // <0.00> a <1.20><1.20> b c   (the last segment has no end timestamp)
        let tokens = [ts(0.0), 1, ts(1.2), ts(1.2), 2, 3];
        let (pieces, advance) = split_window(&tokens, TB, 0, 3000);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].tokens, [ts(0.0), 1, ts(1.2)]);
        // Resume at the end of the last complete segment: 1.2 s = 60 steps = 120 frames.
        assert_eq!(advance, 120);
    }

    #[test]
    fn window_without_pairs_is_one_segment() {
        let (pieces, advance) = split_window(&[ts(0.0), 1, 2, ts(4.0)], TB, 0, 2500);
        assert_eq!((pieces.len(), advance), (1, 2500));
        assert_eq!((pieces[0].start, pieces[0].end), (0.0, 4.0));

        let (pieces, advance) = split_window(&[1, 2], TB, 100, 2500);
        assert_eq!((pieces[0].start, pieces[0].end, advance), (1.0, 26.0, 2500));

        let (pieces, advance) = split_window(&[], TB, 0, 3000);
        assert_eq!(
            (pieces.len(), pieces[0].tokens.len(), advance),
            (1, 0, 3000)
        );
    }
}
