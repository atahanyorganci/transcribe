//! End-to-end tests against packages exported by `transcribe-export nemotron` into the
//! repository's `models/` (`packages/models`).
//!
//! Every case of every tested package's `reference.json` must be reproduced: the Python
//! decoder's transcripts with the same Core ML models, which the exporter verified against
//! NVIDIA NeMo. Tests are skipped when no package is exported; `TRANSCRIBE_TEST_MODELS`
//! selects packages (see `common`).

#![cfg(target_os = "macos")]

mod common;

use common::{SAMPLE_RATE, json, read_wav, root, tokens};
use transcribe_core::{Audio, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{Nemotron, NemotronError, NemotronOptions, Package};

const ARCHITECTURE: &str = "nemotron-rnnt";

fn load(model: &std::path::Path) -> Nemotron {
    Nemotron::load(
        model,
        NemotronOptions {
            warmup: false,
            ..NemotronOptions::default()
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
        let mut nemotron = load(&model);
        for case in reference["cases"].as_array().unwrap() {
            assert_eq!(case["device"], "coreml");
            let audio = root().join(case["audio"].as_str().unwrap());
            if !audio.exists() {
                eprintln!("skipping {}: missing", audio.display());
                continue;
            }
            let samples = read_wav(&audio);
            let timestamps = case["timestamps"].as_bool().unwrap();
            let language = case["requested_language"].as_str().map(str::to_owned);
            let options = TranscribeOptions {
                timestamps,
                language: language.clone(),
                ..TranscribeOptions::default()
            };
            let transcript = nemotron
                .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
                .unwrap();
            let name = format!(
                "{}, {} (timestamps: {timestamps}, language: {language:?})",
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
        let package = Package::open(&model).unwrap();
        package.verify().unwrap();
        // The OpenMDW-1.1 license ships with the weights.
        let notices = &package.manifest().notices;
        assert_eq!(notices.len(), 1);
        let text = std::fs::read_to_string(package.path(&notices[0])).unwrap();
        assert!(text.starts_with("OpenMDW License Agreement, version 1.1"));
    }
}

#[test]
fn rejects_unsupported_requests() {
    let Some(model) = common::smallest_model(ARCHITECTURE) else {
        return;
    };
    let mut nemotron = load(&model);
    let samples = vec![0f32; SAMPLE_RATE as usize];
    let audio = Audio::new(&samples, SAMPLE_RATE);
    let translate = TranscribeOptions {
        task: Task::Translate,
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        nemotron.transcribe(audio, &translate),
        Err(NemotronError::TranslateUnsupported)
    ));
    let klingon = TranscribeOptions {
        language: Some("tlh".into()),
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        nemotron.transcribe(audio, &klingon),
        Err(NemotronError::UnsupportedLanguage(code)) if code == "tlh"
    ));
    // Locales of the prompt dictionary are accepted and reported as their language code.
    let locale = TranscribeOptions {
        language: Some("de-DE".into()),
        ..TranscribeOptions::default()
    };
    let transcript = nemotron.transcribe(audio, &locale).unwrap();
    assert_eq!(transcript.language.as_deref(), Some("de"));
    // Less than a feature frame: nothing to decode.
    let short = vec![0f32; 100];
    let transcript = nemotron
        .transcribe(
            Audio::new(&short, SAMPLE_RATE),
            &TranscribeOptions::default(),
        )
        .unwrap();
    assert!(transcript.segments.is_empty() && transcript.text.is_empty());
}
