//! `Transcriber::prepare` (decision `REC-0027`) wakes a model without changing what it
//! transcribes: it writes the Whisper and Cohere decoders' states and runs the transducers'
//! encoders, which the next transcription must not see.

#![cfg(target_os = "macos")]

mod common;

use std::time::Duration;

use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, LoadOptions};

#[test]
fn prepare_changes_no_transcript() {
    let audio = common::read_wav(&common::root().join("testdata/jfk.wav"));
    let options = TranscribeOptions {
        language: Some("en".into()),
        ..TranscribeOptions::default()
    };
    for architecture in ["whisper", "parakeet-tdt", "nemotron-rnnt", "cohere-asr"] {
        let Some(dir) = common::smallest_model(architecture) else {
            continue;
        };
        let mut model = AnyModel::load(&dir, LoadOptions::default()).unwrap();
        let audio = Audio::new(&audio, common::SAMPLE_RATE);
        let before = model.transcribe(audio, &options).unwrap();
        for seconds in [2.0, 11.0, 45.0] {
            model.prepare(Duration::from_secs_f64(seconds)).unwrap();
            let after = model.transcribe(audio, &options).unwrap();
            assert_eq!(
                after,
                before,
                "{}: after prepare({seconds} s)",
                dir.display()
            );
        }
    }
}
