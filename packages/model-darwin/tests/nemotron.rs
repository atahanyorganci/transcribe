//! End-to-end tests against packages exported by `transcribe-export nemotron` into the
//! repository's `models/` (`packages/models`): Nemotron 3.5 ASR and Parakeet realtime EOU.
//!
//! Every case of every tested package's `reference.json` must be reproduced: the Python
//! decoder's transcripts and stream updates with the same Core ML models, which the exporter
//! verified against NVIDIA NeMo. Tests are skipped when no package is exported;
//! `TRANSCRIBE_TEST_MODELS` selects packages (see `common`).

#![cfg(target_os = "macos")]

mod common;

use std::time::Duration;

use common::{SAMPLE_RATE, assert_segments, json, read_wav, root};
use transcribe_core::{
    Audio, StreamOptions, StreamingTranscriber, Task, TranscribeOptions, Transcriber,
    TranscriptionStream,
};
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
            assert_segments(&name, &transcript.segments, &case["segments"]);
            assert_eq!(transcript.text, case["text"].as_str().unwrap(), "{name}");
        }
    }
}

/// Every reference stream: the same pushes commit the same segments at the same pushes,
/// with the same utterance ends and language, and finish with the same transcript.
#[test]
fn reproduces_reference_streams() {
    for model in common::models(ARCHITECTURE) {
        let reference = json(&model.join("reference.json"));
        let mut nemotron = load(&model);
        let frame = nemotron.config().frame_samples() as u64;
        for case in reference["streams"].as_array().unwrap() {
            let audio = root().join(case["audio"].as_str().unwrap());
            if !audio.exists() {
                eprintln!("skipping {}: missing", audio.display());
                continue;
            }
            let samples = read_wav(&audio);
            let right = case["right_context"].as_u64().unwrap();
            let push = case["push"].as_u64().unwrap() as usize;
            let language = case["requested_language"].as_str().map(str::to_owned);
            let name = format!(
                "{}, {} (stream: right context {right}, pushes of {push}, language: {language:?})",
                model.display(),
                audio.display()
            );
            let options = StreamOptions {
                transcribe: TranscribeOptions {
                    language,
                    ..TranscribeOptions::default()
                },
                latency: Some(Duration::from_micros(
                    (right + 1) * frame * 1_000_000 / u64::from(SAMPLE_RATE),
                )),
            };
            let mut stream = nemotron.stream(&options).unwrap();
            let mut expected = case["updates"].as_array().unwrap().iter();
            for (index, piece) in samples.chunks(push).enumerate() {
                let update = stream.push(Audio::new(piece, SAMPLE_RATE)).unwrap();
                if update.committed.is_empty() && !update.end_of_utterance {
                    continue;
                }
                let name = format!("{name}: push {index}");
                let want = expected
                    .next()
                    .unwrap_or_else(|| panic!("{name}: unexpected"));
                assert_eq!(want["push"].as_u64(), Some(index as u64), "{name}");
                assert_segments(&name, &update.committed, &want["committed"]);
                assert_eq!(
                    update.end_of_utterance,
                    want["end_of_utterance"].as_bool().unwrap(),
                    "{name}"
                );
                assert_eq!(
                    update.language.as_deref(),
                    want["language"].as_str(),
                    "{name}"
                );
            }
            assert!(expected.next().is_none(), "{name}: missing updates");
            let transcript = stream.finish().unwrap();
            assert_eq!(
                transcript.language.as_deref(),
                case["language"].as_str(),
                "{name}"
            );
            assert_segments(&name, &transcript.segments, &case["segments"]);
            assert_eq!(transcript.text, case["text"].as_str().unwrap(), "{name}");
            assert_eq!(
                nemotron.stats().windows as u64,
                case["windows"].as_u64().unwrap()
            );
        }
    }
}

/// A stream's tentative segments are the open tokens after the committed ones: committed
/// and tentative text together grow with the audio and end as the transcript.
#[test]
fn tentative_segments_complete_the_committed_ones() {
    let Some(model) = common::smallest_model(ARCHITECTURE) else {
        return;
    };
    let mut nemotron = load(&model);
    let samples = read_wav(&root().join("testdata/jfk.wav"));
    let mut stream = nemotron.stream(&StreamOptions::default()).unwrap();
    let mut committed: Vec<String> = Vec::new();
    let mut seen_tentative = false;
    for piece in samples.chunks(SAMPLE_RATE as usize / 10) {
        let update = stream.push(Audio::new(piece, SAMPLE_RATE)).unwrap();
        committed.extend(update.committed.into_iter().map(|s| s.text));
        seen_tentative |= !update.tentative.is_empty();
    }
    let transcript = stream.finish().unwrap();
    assert!(seen_tentative);
    let texts: Vec<&str> = transcript
        .segments
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(texts[..committed.len()], committed);
}

#[test]
fn exported_packages_verify() {
    for model in common::models(ARCHITECTURE) {
        let package = Package::open(&model).unwrap();
        package.verify().unwrap();
        // The license (and NVIDIA's attribution notice) ships with the weights.
        let manifest = package.manifest();
        let text = |name: &str| {
            let notice = manifest.notices.iter().find(|n| n.path == name).unwrap();
            std::fs::read_to_string(package.path(notice)).unwrap()
        };
        match manifest.license.as_str() {
            "LicenseRef-OpenMDW-1.1" => {
                assert!(text("LICENSE").starts_with("OpenMDW License Agreement, version 1.1"));
            }
            "LicenseRef-NVIDIA-Open-Model-License" => {
                assert!(text("LICENSE").starts_with("NVIDIA Open Model License Agreement"));
                // The license (3.1) asks for this line within a "Notice" file.
                assert!(text("NOTICE").lines().any(|line| line
                    == "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"));
            }
            other => panic!("{}: license {other}", model.display()),
        }
    }
}

#[test]
fn rejects_unsupported_requests() {
    for model in common::models(ARCHITECTURE) {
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
        let stream = nemotron.stream(&StreamOptions {
            transcribe: translate,
            latency: None,
        });
        assert!(matches!(stream, Err(NemotronError::TranslateUnsupported)));
        let klingon = TranscribeOptions {
            language: Some("tlh".into()),
            ..TranscribeOptions::default()
        };
        assert!(matches!(
            nemotron.transcribe(audio, &klingon),
            Err(NemotronError::UnsupportedLanguage(code)) if code == "tlh"
        ));
        // Locales are accepted and reported as their language code; a model without a
        // prompt (Parakeet realtime EOU, English) reports its language.
        let prompted = !nemotron.config().prompts.is_empty();
        let locale = TranscribeOptions {
            language: Some(if prompted { "de-DE" } else { "en-US" }.into()),
            ..TranscribeOptions::default()
        };
        let transcript = nemotron.transcribe(audio, &locale).unwrap();
        assert_eq!(
            transcript.language.as_deref(),
            Some(if prompted { "de" } else { "en" })
        );
        let detected = nemotron
            .transcribe(audio, &TranscribeOptions::default())
            .unwrap();
        assert_eq!(detected.language.as_deref(), (!prompted).then_some("en"));
        // Less than a feature frame: nothing to decode.
        let short = vec![0f32; 100];
        let transcript = nemotron
            .transcribe(
                Audio::new(&short, SAMPLE_RATE),
                &TranscribeOptions::default(),
            )
            .unwrap();
        assert!(transcript.segments.is_empty() && transcript.text.is_empty());
        let mut stream = nemotron.stream(&StreamOptions::default()).unwrap();
        let wrong = stream.push(Audio::new(&short, 8_000));
        assert!(matches!(wrong, Err(NemotronError::Audio(_))));
        assert!(stream.finish().unwrap().segments.is_empty());
    }
}
