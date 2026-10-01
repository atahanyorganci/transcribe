//! End-to-end tests against packages exported by `transcribe-export parakeet` into the
//! repository's `models/` (`packages/model-mlx`).
//!
//! Every case of every tested package's `reference.json` must be reproduced: the Python
//! decoder's transcripts of the same graphs, which the exporter verified against NVIDIA
//! NeMo. Tests are skipped when no package is exported; `TRANSCRIBE_TEST_MODELS` selects
//! packages (see `common`).

#![cfg(target_os = "macos")]

mod common;

use common::{SAMPLE_RATE, json, read_wav, root, tokens};
use transcribe_core::{Audio, AudioError, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{
    Device, Package, PackageError, Parakeet, ParakeetError, ParakeetOptions,
    package::Runtime,
    parakeet::{Token, chunks},
};

const ARCHITECTURE: &str = "parakeet-tdt";

fn options(chunk_samples: Option<usize>) -> ParakeetOptions {
    ParakeetOptions {
        warmup: false,
        chunk_samples,
        ..ParakeetOptions::default()
    }
}

/// Every reference case: language, text, and each segment's times, text and tokens.
#[test]
fn reproduces_reference_transcripts() {
    for model in common::models(ARCHITECTURE) {
        let reference = json(&model.join("reference.json"));
        let runtime = Package::open(&model).unwrap().runtime();
        let mut loaded: Option<(Option<usize>, Parakeet)> = None;
        for case in reference["cases"].as_array().unwrap() {
            // MLX references come from the GPU graphs, Core ML ones from the package's models.
            let device = match runtime {
                Runtime::Mlx => "gpu",
                Runtime::CoreMl => "coreml",
            };
            assert_eq!(case["device"], device);
            let audio = root().join(case["audio"].as_str().unwrap());
            if !audio.exists() {
                eprintln!("skipping {}: missing", audio.display());
                continue;
            }
            let chunk = case["chunk_samples"].as_u64().map(|n| n as usize);
            if loaded.as_ref().is_none_or(|(c, _)| *c != chunk) {
                loaded = Some((chunk, Parakeet::load(&model, options(chunk)).unwrap()));
            }
            let parakeet = &mut loaded.as_mut().unwrap().1;
            let samples = read_wav(&audio);
            let timestamps = case["timestamps"].as_bool().unwrap();
            let options = TranscribeOptions {
                timestamps,
                ..TranscribeOptions::default()
            };
            let transcript = parakeet
                .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
                .unwrap();
            let name = format!(
                "{}, {} (timestamps: {timestamps}, chunk: {chunk:?})",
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
        if package.runtime() == Runtime::CoreMl {
            assert!(package.devices().is_empty());
            package.verify_coreml().unwrap();
            continue;
        }
        assert_eq!(
            package.devices(),
            [Device::Gpu],
            "{}: GPU graphs only",
            model.display()
        );
        package.verify(Device::Gpu).unwrap();
    }
}

#[test]
fn words_and_token_times() {
    let Some(model) = common::smallest_model(ARCHITECTURE) else {
        return;
    };
    let mut parakeet = Parakeet::load(&model, options(None)).unwrap();
    let samples = read_wav(&root().join("testdata/jfk.wav"));
    let tokens: Vec<Token> = parakeet.tokens(&samples).unwrap();
    assert!(!tokens.is_empty());
    let stats = parakeet.stats();
    assert_eq!((stats.windows, stats.tokens), (1, tokens.len()));
    let words = parakeet.words(&tokens);
    assert_eq!(words.iter().map(|w| w.len()).sum::<usize>(), tokens.len());
    assert!(
        words
            .iter()
            .skip(1)
            .all(|w| parakeet.vocab().starts_word(w[0].id))
    );
    let times = parakeet.token_times(&tokens);
    let duration = samples.len() as f64 / f64::from(SAMPLE_RATE);
    for window in times.windows(2) {
        assert!(window[0].0 <= window[1].0, "{times:?}");
    }
    assert!(
        times
            .iter()
            .all(|&(start, end)| start <= end && end <= duration + 0.08)
    );
}

#[test]
fn chunked_long_audio_keeps_every_word_once() {
    let Some(model) = common::smallest_model(ARCHITECTURE) else {
        return;
    };
    let audio = root().join("testdata/librispeech-long.wav");
    if !audio.exists() {
        return;
    }
    let samples = read_wav(&audio);
    let whole = Parakeet::load(&model, options(None))
        .unwrap()
        .transcribe(
            Audio::new(&samples, SAMPLE_RATE),
            &TranscribeOptions::default(),
        )
        .unwrap();
    let chunk = 30 * SAMPLE_RATE as usize;
    let mut chunked = Parakeet::load(&model, options(Some(chunk))).unwrap();
    let transcript = chunked
        .transcribe(
            Audio::new(&samples, SAMPLE_RATE),
            &TranscribeOptions::default(),
        )
        .unwrap();
    assert_eq!(
        chunked.stats().windows,
        chunks(&samples, chunk, chunked.config().chunk_overlap).len()
    );
    let (a, b): (Vec<&str>, Vec<&str>) = (
        whole.text.split(' ').collect(),
        transcript.text.split(' ').collect(),
    );
    // Chunk boundaries may change punctuation or case, not drop or repeat words.
    assert!(
        (a.len() as i64 - b.len() as i64).abs() <= 1,
        "{}\n{}",
        whole.text,
        transcript.text
    );
    let mut previous = 0.0;
    for segment in &transcript.segments {
        assert!(
            previous <= segment.start.as_secs_f64() + 1e-9 && segment.start <= segment.end,
            "{segment:?}"
        );
        previous = segment.end.as_secs_f64();
    }
}

#[test]
fn rejects_invalid_requests() {
    let Some(model) = common::smallest_model(ARCHITECTURE) else {
        return;
    };
    let mut parakeet = Parakeet::load(&model, options(None)).unwrap();
    let samples = vec![0.0; 16_000];
    let err = parakeet
        .transcribe(Audio::new(&samples, 44_100), &TranscribeOptions::default())
        .unwrap_err();
    assert!(matches!(
        err,
        ParakeetError::Audio(AudioError::SampleRate {
            expected: 16_000,
            actual: 44_100
        })
    ));
    let options = TranscribeOptions {
        language: Some("xx".into()),
        ..TranscribeOptions::default()
    };
    let err = parakeet
        .transcribe(Audio::new(&samples, SAMPLE_RATE), &options)
        .unwrap_err();
    assert!(matches!(err, ParakeetError::UnsupportedLanguage(code) if code == "xx"));
    let options = TranscribeOptions {
        task: Task::Translate,
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        parakeet.transcribe(Audio::new(&samples, SAMPLE_RATE), &options),
        Err(ParakeetError::TranslateUnsupported)
    ));
    // Too short to normalize, and silence: empty transcripts.
    for n in [0, 100, 16_000] {
        let transcript = parakeet
            .transcribe(
                Audio::new(&vec![0.0; n], SAMPLE_RATE),
                &TranscribeOptions::default(),
            )
            .unwrap();
        assert!(transcript.text.is_empty(), "{n}: {transcript:?}");
    }
    assert!(matches!(
        Parakeet::load(
            root().join("models/does-not-exist"),
            ParakeetOptions::default()
        ),
        Err(ParakeetError::Package(PackageError::Io { .. }))
    ));
    let whisper = common::smallest_model("whisper");
    if let Some(whisper) = whisper {
        assert!(matches!(
            Parakeet::load(whisper, ParakeetOptions::default()),
            Err(ParakeetError::Unsupported(_))
        ));
    }
}
