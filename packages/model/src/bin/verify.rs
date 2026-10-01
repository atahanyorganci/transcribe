//! Checks a Burn backend against the PyTorch reference fixtures.
//!
//! `cargo run --release -p model --features metal --bin verify -- --backend metal`

use std::{path::PathBuf, process::ExitCode, time::Instant};

use anyhow::Context;
use burn::tensor::backend::Backend;
use clap::Parser;
use model::{
    backend::{self, BackendInfo, BackendKind, Task},
    fixtures::Fixture,
    stats::ErrorStats,
    whisper::{Weights, Whisper, argmax},
};
use serde::Serialize;

#[derive(Parser, Debug)]
struct Args {
    /// Backend(s) to verify; defaults to every backend compiled in.
    #[arg(long, value_delimiter = ',')]
    backend: Vec<BackendKind>,
    /// Fixture stem (without extension).
    #[arg(long, default_value_os_t = model::fixtures::default_path())]
    fixture: PathBuf,
    /// Max tolerated absolute error of the encoder outputs.
    #[arg(long, default_value_t = 1e-2)]
    encoder_tol: f32,
    /// Max tolerated absolute error of the decoder logits.
    #[arg(long, default_value_t = 5e-2)]
    logits_tol: f32,
}

#[derive(Debug, Serialize)]
struct Report {
    backend: BackendInfo,
    load_ms: f64,
    encoder: ErrorStats,
    logits: ErrorStats,
    /// Teacher-forced steps whose argmax differs from the reference.
    argmax_mismatches: usize,
    /// Free-running greedy transcript equals the reference tokens.
    transcript_matches: bool,
    passed: bool,
}

struct Verify<'a> {
    fixture: &'a Fixture,
    args: &'a Args,
}

impl Task for Verify<'_> {
    type Output = Report;

    fn run<B: Backend>(self, device: B::Device, info: BackendInfo) -> anyhow::Result<Report> {
        let Self { fixture, args } = self;
        let start = Instant::now();
        let whisper = Whisper::<B>::load(&Weights::default(), fixture.meta.dims, &device);
        let load_ms = start.elapsed().as_secs_f64() * 1e3;

        let cross = whisper.encode(whisper.tensor(&fixture.mel));
        let k = cross.k.to_data().convert::<f32>().into_vec::<f32>()?;
        let v = cross.v.to_data().convert::<f32>().into_vec::<f32>()?;
        let encoder = ErrorStats::compare(&k, &fixture.cross_k.data)
            .merge(ErrorStats::compare(&v, &fixture.cross_v.data));

        // Teacher-forced: feed the reference tokens and compare every step's logits.
        let vocab = fixture.meta.dims.n_vocab;
        let mut cache = whisper.empty_cache(1);
        let mut logits_err = ErrorStats::default();
        let mut argmax_mismatches = 0;
        for (offset, &token) in fixture.tokens.iter().enumerate() {
            let (logits, next) = whisper.step(whisper.tokens(&[token]), offset, cache, &cross);
            cache = next;
            let expected = &fixture.step_logits.data[offset * vocab..(offset + 1) * vocab];
            let actual = logits
                .clone()
                .into_data()
                .convert::<f32>()
                .into_vec::<f32>()?;
            logits_err = logits_err.merge(ErrorStats::compare(&actual, expected));
            if offset + 1 < fixture.tokens.len() && offset + 1 >= fixture.meta.special.prompt.len()
            {
                argmax_mismatches += usize::from(argmax(logits) != fixture.tokens[offset + 1]);
            }
        }

        // Free-running greedy decoding must reproduce the reference transcript.
        let generated = whisper.transcribe(&cross, &fixture.meta.special, 128);
        let transcript_matches = generated == fixture.generated;

        let passed = encoder.max_abs <= args.encoder_tol
            && logits_err.max_abs <= args.logits_tol
            && argmax_mismatches == 0
            && transcript_matches;
        Ok(Report {
            backend: info,
            load_ms,
            encoder,
            logits: logits_err,
            argmax_mismatches,
            transcript_matches,
            passed,
        })
    }
}

fn main() -> anyhow::Result<ExitCode> {
    let mut args = Args::parse();
    if args.backend.is_empty() {
        args.backend = backend::available();
    }
    let fixture = Fixture::load(&args.fixture)
        .with_context(|| format!("loading fixture {}", args.fixture.display()))?;
    println!(
        "fixture {} ({} steps): {:?}",
        args.fixture.display(),
        fixture.meta.n_steps,
        fixture.meta.text
    );

    let mut all_passed = true;
    for &kind in &args.backend {
        let report = backend::run(
            kind,
            Verify {
                fixture: &fixture,
                args: &args,
            },
        )?;
        let status = if report.passed { "PASS" } else { "FAIL" };
        println!(
            "{status} {:<8} {:<40} load {:>7.1} ms | encoder max|Δ| {:.2e} (rel {:.1e}) | logits max|Δ| {:.2e} \
             (rel {:.1e}) | argmax mismatches {} | transcript {}",
            kind.to_string(),
            format!("{} {:?}", report.backend.name, report.backend.features),
            report.load_ms,
            report.encoder.max_abs,
            report.encoder.max_rel,
            report.logits.max_abs,
            report.logits.max_rel,
            report.argmax_mismatches,
            if report.transcript_matches {
                "ok"
            } else {
                "MISMATCH"
            },
        );
        println!("{}", serde_json::to_string(&report)?);
        all_passed &= report.passed;
    }
    Ok(if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
