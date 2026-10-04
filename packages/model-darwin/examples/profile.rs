//! Per-step profile of packages: where a transcription's time goes, step by step
//! (`transcribe_model_darwin::profile` spans), as a Markdown table per package.
//!
//! ```sh
//! cargo run --release -p transcribe-model-darwin --example profile -- \
//!     [--idle SECONDS] [--runs N] [--no-boost] [--audio a.wav,dir,…] models/parakeet-tdt-0.6b-v3 ...
//! ```
//!
//! Each clip (default: `testdata/dictation`) is transcribed once to warm up, then `--runs`
//! times (default 3), each after `--idle` seconds (default 0); the fastest run's spans count.
//! Per span: milliseconds per clip, calls per clip, microseconds per call, and the share of
//! the transcription; `(other)` is the time outside every span (decoding logic, segments).

use std::{
    collections::BTreeMap,
    error::Error,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, LoadOptions, profile};

fn read_wav(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    Ok(reader
        .samples::<i16>()
        .map(|s| s.map(|s| f32::from(s) / 32768.0))
        .collect::<Result<_, _>>()?)
}

fn clips(paths: &[PathBuf]) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    let mut out = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(path)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "wav"))
                .collect();
            files.sort();
            for file in files {
                out.push(read_wav(&file)?);
            }
        } else {
            out.push(read_wav(path)?);
        }
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: profile [--idle SECONDS] [--runs N] [--no-boost] [--audio a.wav,dir,…] <package>...";
    let (mut idle, mut runs, mut boost) = (Duration::ZERO, 3, true);
    let mut audio = vec![PathBuf::from("testdata/dictation")];
    let mut packages = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--idle" => idle = Duration::from_secs_f64(args.next().ok_or(usage)?.parse()?),
            "--runs" => runs = args.next().ok_or(usage)?.parse()?,
            "--no-boost" => boost = false,
            "--audio" => {
                audio = args
                    .next()
                    .ok_or(usage)?
                    .split(',')
                    .map(PathBuf::from)
                    .collect()
            }
            _ if arg.starts_with("--") => return Err(usage.into()),
            _ => packages.push(PathBuf::from(arg)),
        }
    }
    if packages.is_empty() || runs == 0 {
        return Err(usage.into());
    }
    let clips = clips(&audio)?;
    let seconds: f64 = clips.iter().map(|c| c.len() as f64 / 16_000.0).sum();
    let options = TranscribeOptions {
        language: Some("en".into()),
        ..TranscribeOptions::default()
    };
    for dir in &packages {
        let mut model = AnyModel::load(
            dir,
            LoadOptions {
                boost,
                ..LoadOptions::default()
            },
        )?;
        let mut totals: BTreeMap<&'static str, profile::Span> = BTreeMap::new();
        let mut total = Duration::ZERO;
        for clip in &clips {
            let audio = Audio::new(clip, 16_000);
            model.transcribe(audio, &options)?;
            let mut best: Option<(Duration, BTreeMap<&'static str, profile::Span>)> = None;
            for _ in 0..runs {
                std::thread::sleep(idle);
                profile::start();
                let start = Instant::now();
                model.transcribe(audio, &options)?;
                let elapsed = start.elapsed();
                let spans = profile::finish();
                if best.as_ref().is_none_or(|(b, _)| elapsed < *b) {
                    best = Some((elapsed, spans));
                }
            }
            let (elapsed, spans) = best.expect("at least one run");
            total += elapsed;
            for (name, span) in spans {
                let entry = totals.entry(name).or_default();
                entry.total += span.total;
                entry.count += span.count;
            }
        }
        let n = clips.len() as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!(
            "\n{} ({} clips, {seconds:.0} s, {} s idle, boost {}): {:.1} ms per clip\n",
            dir.display(),
            clips.len(),
            idle.as_secs_f64(),
            if boost { "on" } else { "off" },
            ms(total) / n
        );
        println!("| step | ms per clip | calls per clip | µs per call | share |");
        println!("|---|---|---|---|---|");
        let mut inside = Duration::ZERO;
        for (name, span) in &totals {
            inside += span.total;
            println!(
                "| {name} | {:.2} | {:.1} | {:.1} | {:.1} % |",
                ms(span.total) / n,
                span.count as f64 / n,
                span.total.as_secs_f64() * 1e6 / span.count.max(1) as f64,
                100.0 * span.total.as_secs_f64() / total.as_secs_f64()
            );
        }
        let other = total.saturating_sub(inside);
        println!(
            "| (other) | {:.2} | | | {:.1} % |",
            ms(other) / n,
            100.0 * other.as_secs_f64() / total.as_secs_f64()
        );
    }
    Ok(())
}
