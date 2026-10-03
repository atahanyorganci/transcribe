//! Helpers shared by the model tests: the exported packages to test and their test audio.

#![allow(dead_code)] // each test crate uses a subset

use std::path::{Path, PathBuf};

use serde_json::Value;
use transcribe_model_darwin::Package;

pub const SAMPLE_RATE: u32 = 16_000;

/// Packages to test: comma-separated names or `*` globs. The default tests the small
/// packages of each architecture, since large models take seconds and gigabytes to load;
/// `TRANSCRIBE_TEST_MODELS='*'` tests all.
pub const TEST_MODELS: &str = "TRANSCRIBE_TEST_MODELS";
pub const DEFAULT_TEST_MODELS: &str =
    "whisper-tiny.en,parakeet-tdt-0.6b-v3,nemotron-3.5-asr-0.6b,parakeet-realtime-eou-120m";

/// The repository root, which holds `models/` and `testdata/` (shared with the exporter).
pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// `*` matches any run of characters.
pub fn glob(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((prefix, rest)) => {
            name.starts_with(prefix)
                && (0..=name.len() - prefix.len())
                    .any(|skip| glob(rest, &name[prefix.len() + skip..]))
        }
    }
}

/// Exported packages of `architecture` with a reference transcript, selected by
/// `TRANSCRIBE_TEST_MODELS`.
pub fn models(architecture: &str) -> Vec<PathBuf> {
    let patterns = std::env::var(TEST_MODELS).unwrap_or_else(|_| DEFAULT_TEST_MODELS.to_owned());
    let (mut models, skipped): (Vec<PathBuf>, Vec<PathBuf>) =
        std::fs::read_dir(root().join("models"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.join("reference.json").exists())
            .filter(|path| {
                Package::open(path).is_ok_and(|p| p.manifest().architecture == architecture)
            })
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
            "skipping: no exported {architecture} packages match {patterns:?} (see `uv run transcribe-export --help`)"
        );
    }
    models
}

/// Serializes a test binary's tests that load models. A loaded package holds its weights in
/// Neural Engine memory once per input length (Parakeet TDT v3: 1.9 GB), and five loads at
/// once ran out of it on a 16 GB Mac, which Core ML reports as "`MLModelConfiguration`'s
/// `.functionName` property must be `nil` unless the model type is ML Program".
pub fn model_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Bytes of every file of a package.
pub fn size(package: &Package) -> u64 {
    package.files().iter().map(|f| f.bytes).sum()
}

/// The tested package of `architecture` with the smallest weights, for tests that need any
/// model: tests run concurrently, and several large models at once would not fit in memory.
pub fn smallest_model(architecture: &str) -> Option<PathBuf> {
    models(architecture)
        .into_iter()
        .min_by_key(|model| size(&Package::open(model).unwrap()))
}

pub fn read_wav(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap();
    assert_eq!(reader.spec().sample_rate, SAMPLE_RATE);
    reader
        .samples::<i16>()
        .map(|s| f32::from(s.unwrap()) / 32768.0)
        .collect()
}

pub fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Asserts that `segments` equal the reference's (`expected`): tokens, text, and times.
pub fn assert_segments(name: &str, segments: &[transcribe_core::Segment], expected: &Value) {
    let expected = expected.as_array().unwrap();
    for (index, (segment, want)) in segments.iter().zip(expected).enumerate() {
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
    assert_eq!(segments.len(), expected.len(), "{name}");
}

/// Token ids of a reference segment.
pub fn tokens(segment: &Value) -> Vec<u32> {
    segment["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}
