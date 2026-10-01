//! End-to-end tests against packages exported by `transcribe-export whisper` into the
//! repository's `models/` (`packages/model-mlx`).
//!
//! Every `models/*/reference.json` is checked on every device the package has graphs for:
//! the Rust decoder must reproduce the greedy transcript (token for token) that the exporter
//! verified against `whisper.decode`. Tests are skipped when no model has been exported.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use serde_json::Value;
use transcribe_core::{Audio, AudioError, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{
    Device, Package, PackageError, Whisper, WhisperError, WhisperOptions,
};

const SAMPLE_RATE: u32 = 16_000;

/// The repository root, which holds `models/` and `testdata/` (shared with the exporter).
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Packages to test: comma-separated names or `*` globs (default `whisper-tiny*`, since
/// large models take seconds and gigabytes to load). `TRANSCRIBE_TEST_MODELS='*'` tests all.
const TEST_MODELS: &str = "TRANSCRIBE_TEST_MODELS";

/// `*` matches any run of characters.
fn glob(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((prefix, rest)) => {
            name.starts_with(prefix)
                && (0..=name.len() - prefix.len())
                    .any(|skip| glob(rest, &name[prefix.len() + skip..]))
        }
    }
}

/// Exported models with a reference transcript, selected by `TRANSCRIBE_TEST_MODELS`.
fn models() -> Vec<PathBuf> {
    let patterns = std::env::var(TEST_MODELS).unwrap_or_else(|_| "whisper-tiny*".to_owned());
    let (mut models, skipped): (Vec<PathBuf>, Vec<PathBuf>) =
        std::fs::read_dir(root().join("models"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.join("reference.json").exists())
            .partition(|path| {
                let name = path.file_name().unwrap().to_string_lossy();
                patterns.split(',').any(|p| glob(p.trim(), &name))
            });
    models.sort();
    if !skipped.is_empty() {
        let mut names: Vec<_> = skipped
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        eprintln!("not tested (set {TEST_MODELS}): {}", names.join(", "));
    }
    if models.is_empty() {
        eprintln!(
            "skipping: no exported models match {patterns:?} (run `uv run transcribe-export whisper tiny.en tiny`)"
        );
    }
    models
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

fn read_wav(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap();
    assert_eq!(reader.spec().sample_rate, SAMPLE_RATE);
    reader
        .samples::<i16>()
        .map(|s| f32::from(s.unwrap()) / 32768.0)
        .collect()
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn options(device: Device) -> WhisperOptions {
    WhisperOptions {
        device,
        compile: true,
        warmup: false,
    }
}

#[test]
fn reproduces_reference_transcripts() {
    for model in models() {
        let reference = json(&model.join("reference.json"));
        let samples = read_wav(&root().join(reference["audio"].as_str().unwrap()));
        let devices = Package::open(&model).unwrap().devices();
        assert!(
            !devices.is_empty(),
            "{}: no graphs for this MLX",
            model.display()
        );
        for device in devices {
            let mut whisper = Whisper::load(&model, options(device)).unwrap();
            let transcript = whisper
                .transcribe(
                    Audio::new(&samples, SAMPLE_RATE),
                    &TranscribeOptions::default(),
                )
                .unwrap();
            let name = format!("{} on {device:?}", model.display());
            assert_eq!(
                transcript.text,
                reference["text"].as_str().unwrap(),
                "{name}"
            );
            assert_eq!(
                transcript.language.as_deref(),
                reference["language"].as_str(),
                "{name}"
            );
            assert_eq!(transcript.segments.len(), 1, "{name}");
            let tokens: Vec<u32> = reference["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(transcript.segments[0].tokens, tokens, "{name}");
        }
    }
}

#[test]
fn exported_packages_verify() {
    for model in models() {
        let package = Package::open(&model).unwrap();
        assert_eq!(package.manifest().architecture, "whisper");
        for device in package.devices() {
            package.verify(device).unwrap();
        }
    }
}

#[test]
fn long_audio_is_split_into_windows() {
    let Some(model) = models().into_iter().next() else {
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
    let transcript = whisper
        .transcribe(
            Audio::new(&samples, SAMPLE_RATE),
            &TranscribeOptions::default(),
        )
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

#[test]
fn rejects_invalid_requests() {
    let Some(model) = models().into_iter().next() else {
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
