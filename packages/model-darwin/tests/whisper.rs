//! End-to-end tests against packages exported by `transcribe-export whisper` into the
//! repository's `models/` (`packages/model-mlx`).
//!
//! Every `models/*/reference.json` is checked on every device the package has graphs for:
//! the Rust decoder must reproduce the greedy transcript (token for token) that the exporter
//! verified against `whisper.decode`. Tests are skipped when no model has been exported.

#![cfg(target_os = "macos")]

mod common;

use common::{SAMPLE_RATE, glob, json, read_wav, root, tokens};
use transcribe_core::{Audio, AudioError, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{
    Device, Package, PackageError, Whisper, WhisperError, WhisperOptions, package::Runtime,
};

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
    assert!(glob("whisper-*-q8", "whisper-large-v3-q8"));
    assert!(!glob("whisper-*-q8", "whisper-large-v3"));
    assert!(glob("whisper-base", "whisper-base"));
    assert!(!glob("whisper-base", "whisper-base.en"));
}

fn options(device: Device) -> WhisperOptions {
    WhisperOptions {
        device,
        compile: true,
        warmup: false,
        ..WhisperOptions::default()
    }
}

/// Every case of every tested package's `reference.json` (the Python decoder's transcripts
/// of the same graphs, per device: compiled on the GPU, uncompiled on the CPU, as here):
/// language, text, and each segment's times, text and tokens.
#[test]
fn reproduces_reference_transcripts() {
    for model in models() {
        let reference = json(&model.join("reference.json"));
        let package = Package::open(&model).unwrap();
        // Core ML packages run on the compute units they record (one "device").
        let coreml = package.runtime() == Runtime::CoreMl;
        let devices = if coreml {
            vec![Device::Gpu]
        } else {
            package.devices()
        };
        assert!(
            !devices.is_empty(),
            "{}: no graphs for this MLX",
            model.display()
        );
        for (device, short_windows) in devices.iter().flat_map(|&d| [(d, false), (d, true)]) {
            let mut whisper = Whisper::load(
                &model,
                WhisperOptions {
                    short_windows,
                    ..options(device)
                },
            )
            .unwrap();
            let device_name = if coreml {
                "coreml".to_owned()
            } else {
                format!("{device:?}").to_lowercase()
            };
            let cases = reference["cases"].as_array().unwrap();
            let cases = cases.iter().filter(|c| {
                c["device"] == device_name.as_str()
                    && c["short_windows"].as_bool().unwrap_or(false) == short_windows
            });
            for case in cases {
                let audio = root().join(case["audio"].as_str().unwrap());
                if !audio.exists() {
                    eprintln!("skipping {}: missing", audio.display());
                    continue;
                }
                let samples = read_wav(&audio);
                let timestamps = case["timestamps"].as_bool().unwrap();
                let options = TranscribeOptions {
                    timestamps,
                    ..TranscribeOptions::default()
                };
                let transcript = whisper
                    .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
                    .unwrap();
                let name = format!(
                    "{} on {device:?}, {} (timestamps: {timestamps}, short windows: {short_windows})",
                    model.display(),
                    audio.display()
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
        if package.runtime() == Runtime::CoreMl {
            package.verify_coreml().unwrap();
        }
        for device in package.devices() {
            package.verify(device).unwrap();
        }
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
    let mut whisper = Whisper::load(&model, options(Device::Gpu)).unwrap();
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
    let mut whisper = Whisper::load(&model, options(Device::Gpu)).unwrap();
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
    let mut whisper = Whisper::load(&model, options(Device::Gpu)).unwrap();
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
