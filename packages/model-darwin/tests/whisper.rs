//! End-to-end tests against packages exported by `transcribe-export whisper` into the
//! repository's `models/` (`packages/models`).
//!
//! Every tested package's `reference.json` is checked in each encoder mode it has: the Rust
//! decoder must reproduce the Python decoder's transcripts token for token. Tests are
//! skipped when no package is exported; `TRANSCRIBE_TEST_MODELS` selects packages (see
//! `common`).

#![cfg(target_os = "macos")]

mod common;

use common::{SAMPLE_RATE, glob, json, read_wav, root, tokens};
use transcribe_core::{Audio, AudioError, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{Package, PackageError, Whisper, WhisperError, WhisperOptions};

const ARCHITECTURE: &str = "whisper";

fn models() -> Vec<std::path::PathBuf> {
    common::models(ARCHITECTURE)
}

fn smallest_model() -> Option<std::path::PathBuf> {
    common::smallest_model(ARCHITECTURE)
}

#[test]
fn glob_patterns() {
    assert!(glob("whisper-tiny*", "whisper-tiny.en"));
    assert!(glob("*", "anything"));
    assert!(glob("whisper-*-int8", "whisper-large-v3-int8"));
    assert!(!glob("whisper-*-int8", "whisper-large-v3"));
    assert!(glob("whisper-base", "whisper-base"));
    assert!(!glob("whisper-base", "whisper-base.en"));
}

fn options() -> WhisperOptions {
    WhisperOptions {
        warmup: false,
        ..WhisperOptions::default()
    }
}

/// Every case of every tested package's `reference.json` (the Python decoder's transcripts
/// with the same Core ML models): language, text, and each segment's times, text and
/// tokens.
#[test]
fn reproduces_reference_transcripts() {
    for model in models() {
        let reference = json(&model.join("reference.json"));
        for short_windows in [false, true] {
            // References come from the package's Core ML models on its compute units.
            let cases: Vec<&serde_json::Value> = reference["cases"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| {
                    assert_eq!(c["device"], "coreml");
                    c["short_windows"].as_bool().unwrap_or(false) == short_windows
                })
                .collect();
            if cases.is_empty() {
                continue; // no short-window cases: the package has 30 s windows only
            }
            let mut whisper = Whisper::load(
                &model,
                WhisperOptions {
                    short_windows,
                    ..options()
                },
            )
            .unwrap();
            for case in cases {
                let audio = root().join(case["audio"].as_str().unwrap());
                if !audio.exists() {
                    eprintln!("skipping {}: missing", audio.display());
                    continue;
                }
                let mut samples = read_wav(&audio);
                // A case of the clip's first `seconds` (a window at the shortest length).
                if let Some(seconds) = case["seconds"].as_f64() {
                    samples.truncate((seconds * f64::from(SAMPLE_RATE)) as usize);
                }
                let timestamps = case["timestamps"].as_bool().unwrap();
                let options = TranscribeOptions {
                    timestamps,
                    ..TranscribeOptions::default()
                };
                let transcript = whisper
                    .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
                    .unwrap();
                let name = format!(
                    "{}, {} ({:?} s, timestamps: {timestamps}, short windows: {short_windows})",
                    model.display(),
                    audio.display(),
                    case["seconds"].as_f64(),
                );
                assert_eq!(
                    transcript.language.as_deref(),
                    case["language"].as_str(),
                    "{name}"
                );
                let expected = case["segments"].as_array().unwrap();
                for (index, (segment, want)) in transcript.segments.iter().zip(expected).enumerate()
                {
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
}

#[test]
fn exported_packages_verify() {
    for model in models() {
        let package = Package::open(&model).unwrap();
        assert_eq!(package.manifest().architecture, "whisper");
        package.verify().unwrap();
    }
}

/// Fixed 30 s windows without timestamps.
#[test]
fn long_audio_is_split_into_windows() {
    let Some(model) = smallest_model() else {
        return;
    };
    let clip = read_wav(&root().join("testdata/jfk.wav"));
    // ~44 s: two 30 s windows.
    let samples: Vec<f32> = clip
        .iter()
        .chain(&clip)
        .chain(&clip)
        .chain(&clip)
        .copied()
        .collect();
    let mut whisper = Whisper::load(&model, options()).unwrap();
    let fixed = TranscribeOptions {
        timestamps: false,
        ..TranscribeOptions::default()
    };
    let transcript = whisper
        .transcribe(Audio::new(&samples, SAMPLE_RATE), &fixed)
        .unwrap();
    assert_eq!(transcript.segments.len(), 2);
    assert_eq!(transcript.segments[1].start.as_secs(), 30);
    assert!(transcript.segments.iter().all(|s| !s.text.is_empty()));
    assert!(
        transcript.text.matches("fellow Americans").count() >= 2,
        "{}",
        transcript.text
    );

    let empty = whisper
        .transcribe(Audio::new(&[], SAMPLE_RATE), &TranscribeOptions::default())
        .unwrap();
    assert!(empty.segments.is_empty() && empty.text.is_empty());
}

/// Timestamped segments of ~44 s of speech: ordered, non-overlapping, inside the audio,
/// covering every repetition of the clip.
#[test]
fn timestamped_segments_are_ordered() {
    let Some(model) = smallest_model() else {
        return;
    };
    let clip = read_wav(&root().join("testdata/jfk.wav"));
    let samples: Vec<f32> = std::iter::repeat_n(&clip, 4).flatten().copied().collect();
    let duration = samples.len() as f64 / f64::from(SAMPLE_RATE);
    let mut whisper = Whisper::load(&model, options()).unwrap();
    let transcript = whisper
        .transcribe(
            Audio::new(&samples, SAMPLE_RATE),
            &TranscribeOptions::default(),
        )
        .unwrap();
    assert!(transcript.segments.len() >= 4, "{:#?}", transcript.segments);
    let mut previous_end = 0.0;
    for segment in &transcript.segments {
        let (start, end) = (segment.start.as_secs_f64(), segment.end.as_secs_f64());
        assert!(
            previous_end <= start + 1e-9 && start < end && end <= duration + 1e-9,
            "{segment:?}"
        );
        assert!(!segment.text.is_empty());
        previous_end = end;
    }
    assert!(
        transcript.text.matches("fellow Americans").count() >= 3,
        "{}",
        transcript.text
    );
    assert!(whisper.stats().windows >= 2);
}

#[test]
fn rejects_invalid_requests() {
    let Some(model) = smallest_model() else {
        return;
    };
    let mut whisper = Whisper::load(&model, options()).unwrap();
    let samples = vec![0.0; 16_000];

    let err = whisper
        .transcribe(Audio::new(&samples, 44_100), &TranscribeOptions::default())
        .unwrap_err();
    assert!(matches!(
        err,
        WhisperError::Audio(AudioError::SampleRate {
            expected: 16_000,
            actual: 44_100
        })
    ));

    let options = TranscribeOptions {
        language: Some("xx".into()),
        ..TranscribeOptions::default()
    };
    let err = whisper
        .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
        .unwrap_err();
    assert!(matches!(err, WhisperError::UnsupportedLanguage(code) if code == "xx"));

    if !whisper.config().multilingual {
        let options = TranscribeOptions {
            task: Task::Translate,
            ..TranscribeOptions::default()
        };
        let err = whisper
            .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
            .unwrap_err();
        assert!(matches!(err, WhisperError::TranslateUnsupported));
    }

    assert!(matches!(
        Whisper::load(
            root().join("models/does-not-exist"),
            WhisperOptions::default()
        ),
        Err(WhisperError::Package(PackageError::Io { .. }))
    ));
}
