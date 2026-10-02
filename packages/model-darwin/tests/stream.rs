//! Streams through `AnyModel`, for the smallest tested package of each architecture: native
//! (Nemotron's) and by re-transcription (the others). Each streams JFK in 100 ms pushes:
//! committed segments are never revised (the final transcript starts with them), come in
//! order, and the text is the speech. Exact stream updates are checked per architecture
//! (`nemotron.rs`) and for the adapter in `transcribe-core`.

#![cfg(target_os = "macos")]

mod common;

use std::time::Duration;

use common::{SAMPLE_RATE, read_wav, root};
use transcribe_core::{Audio, StreamOptions, StreamingTranscriber, TranscriptionStream};
use transcribe_model_darwin::{AnyModel, LoadOptions};

fn words(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn streams_commit_once_and_finish_with_the_speech() {
    let samples = read_wav(&root().join("testdata/jfk.wav"));
    for (architecture, native) in [
        ("whisper", false),
        ("parakeet-tdt", false),
        ("nemotron-rnnt", true),
    ] {
        let Some(model) = common::smallest_model(architecture) else {
            continue;
        };
        let mut model = AnyModel::load(
            &model,
            LoadOptions {
                warmup: false,
                ..LoadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(model.streams_natively(), native);
        let options = StreamOptions {
            latency: Some(Duration::from_secs(1)),
            ..StreamOptions::default()
        };
        let mut stream = model.stream(&options).unwrap();
        let mut committed = Vec::new();
        for piece in samples.chunks(SAMPLE_RATE as usize / 10) {
            let update = stream.push(Audio::new(piece, SAMPLE_RATE)).unwrap();
            for segment in update.committed {
                let previous = committed
                    .last()
                    .map_or(Duration::ZERO, |s: &transcribe_core::Segment| s.start);
                assert!(segment.start >= previous, "{architecture}: {segment:?}");
                committed.push(segment);
            }
        }
        let transcript = stream.finish().unwrap();
        assert_eq!(
            transcript.segments[..committed.len()],
            committed[..],
            "{architecture}"
        );
        assert!(
            words(&transcript.text).contains("ask not what your country can do for you"),
            "{architecture}: {}",
            transcript.text
        );
    }
}
