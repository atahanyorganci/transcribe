//! End-to-end tests against packages exported by `transcribe-export cohere` into the
//! repository's `models/` (`packages/models`).
//!
//! Every case of every tested package's `reference.json` must be reproduced: the Python
//! decoder's transcripts with the same Core ML models, which the exporter verified against
//! transformers. Cohere packages are large (1.5 GB), so they are not in the default test set:
//! `TRANSCRIBE_TEST_MODELS=cohere-*` selects them (see `common`).

#![cfg(target_os = "macos")]

mod common;

use common::{SAMPLE_RATE, json, read_wav, root, tokens};
use transcribe_core::{Audio, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{Cohere, CohereError, CohereOptions, Package};

const ARCHITECTURE: &str = "cohere-asr";

fn load(model: &std::path::Path) -> Cohere {
    Cohere::load(
        model,
        CohereOptions {
            warmup: false,
            ..CohereOptions::default()
        },
    )
    .unwrap()
}

/// Every reference case: requested and reported language, text, and each segment's times,
/// text and tokens.
#[test]
fn reproduces_reference_transcripts() {
    for model in common::models(ARCHITECTURE) {
        let reference = json(&model.join("reference.json"));
        let mut cohere = load(&model);
        for case in reference["cases"].as_array().unwrap() {
            assert_eq!(case["device"], "coreml");
            let audio = root().join(case["audio"].as_str().unwrap());
            if !audio.exists() {
                eprintln!("skipping {}: missing", audio.display());
                continue;
            }
            let samples = read_wav(&audio);
            let language = case["requested_language"].as_str().map(str::to_owned);
            let options = TranscribeOptions {
                language: language.clone(),
                ..TranscribeOptions::default()
            };
            let transcript = cohere
                .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
                .unwrap();
            let name = format!(
                "{}, {} (language: {language:?})",
                model.display(),
                audio.display()
            );
            assert_eq!(
                transcript.language.as_deref(),
                case["language"].as_str(),
                "{name}"
            );
            let expected = case["segments"].as_array().unwrap();
            for (index, (segment, want)) in transcript.segments.iter().zip(expected).enumerate() {
                assert_eq!(segment.tokens, tokens(want), "{name}: segment {index}");
                assert_eq!(
                    segment.text,
                    want["text"].as_str().unwrap(),
                    "{name}: segment {index}"
                );
                for (time, key) in [(segment.start, "start"), (segment.end, "end")] {
                    let want = want[key].as_f64().unwrap();
                    assert!(
                        (time.as_secs_f64() - want).abs() < 1e-6,
                        "{name}: segment {index} {key} {time:?}, expected {want}"
                    );
                }
            }
            assert_eq!(transcript.segments.len(), expected.len(), "{name}");
            assert_eq!(transcript.text, case["text"].as_str().unwrap(), "{name}");
        }
    }
}

#[test]
fn exported_packages_verify() {
    for model in common::models(ARCHITECTURE) {
        Package::open(&model).unwrap().verify().unwrap();
    }
}

#[test]
fn rejects_unsupported_requests() {
    let Some(model) = common::smallest_model(ARCHITECTURE) else {
        return;
    };
    let mut cohere = load(&model);
    let samples = vec![0f32; SAMPLE_RATE as usize];
    let audio = Audio::new(&samples, SAMPLE_RATE);
    let translate = TranscribeOptions {
        task: Task::Translate,
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        cohere.transcribe(audio, &translate),
        Err(CohereError::TranslateUnsupported)
    ));
    let klingon = TranscribeOptions {
        language: Some("tlh".into()),
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        cohere.transcribe(audio, &klingon),
        Err(CohereError::UnsupportedLanguage(code)) if code == "tlh"
    ));
}
