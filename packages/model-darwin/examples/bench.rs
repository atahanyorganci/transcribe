//! Benchmarks packages of any architecture (Whisper, Parakeet) and prints a Markdown table.
//!
//! ```sh
//! cargo run --release -p transcribe-model-darwin --example bench -- \
//!     [--units ane|gpu|cpu|all] [--runs N] [--audio a.wav,b.wav] models/whisper-tiny.en-coreml ...
//! ```
//!
//! Per package, on its own compute units or `--units` for every model:
//! - size: every file of the package;
//! - load time (first load in the process; the first load of a Neural Engine model in an
//!   executable also compiles it, lesson `REC-L-0004`);
//! - process memory (physical footprint): after loading, and the process's peak so far
//!   (bench one package per process to compare peaks). Neural Engine memory isn't charged
//!   to the process;
//! - encoder ms per window, decoder ms per generated token;
//! - real-time factor (processing time ÷ audio duration, lower is faster) per clip.
//!
//! Each clip is transcribed once to warm up, then `--runs` times (default 2); the fastest
//! run counts. `--loop SECONDS` instead transcribes the first clip with the first package
//! repeatedly for that long after a warm-up and prints the count (sustained load, e.g. for
//! power measurements with `powermetrics`, `transcribe-power`); it prints
//! `{"ready": true}` when the warm-up is done. The first line names the machine class
//! (chip, GPU cores, memory, macOS): timings are only comparable on the same class, and
//! only with an otherwise idle machine (lesson `REC-L-0003`). Defaults to
//! `testdata/jfk.wav` and `testdata/librispeech-long.wav` (written by
//! `transcribe-eval --set librispeech-long`).

use std::{
    error::Error,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, ComputeUnits, LoadOptions, Package, Stats};

/// Physical footprint of this process and its lifetime peak (bytes), from
/// `proc_pid_rusage(RUSAGE_INFO_V4)`.
fn footprint() -> (u64, u64) {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    // `rusage_info_v4` as u64 words: a 16-byte UUID, then `ri_phys_footprint` is word 9 and
    // `ri_lifetime_max_phys_footprint` word 30.
    let mut info = [0u64; 64];
    // SAFETY: the buffer is larger than `rusage_info_v4`.
    let status = unsafe { proc_pid_rusage(std::process::id() as i32, 4, info.as_mut_ptr().cast()) };
    if status == 0 {
        (info[9], info[30])
    } else {
        (0, 0)
    }
}

fn read_wav(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 || spec.bits_per_sample != 16 {
        return Err(format!("{}: expected 16 kHz mono 16-bit PCM", path.display()).into());
    }
    Ok(reader
        .samples::<i16>()
        .map(|s| s.map(|s| f32::from(s) / 32768.0))
        .collect::<Result<_, _>>()?)
}

/// Output of a command, trimmed; empty if it fails.
fn command(program: &str, args: &[&str]) -> String {
    std::process::Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .unwrap_or_default()
}

/// e.g. `Apple M4, 10-core GPU, 16 GiB, macOS 27.0.1`.
fn machine_class() -> String {
    let chip = command("sysctl", &["-n", "machdep.cpu.brand_string"]);
    let memory = command("sysctl", &["-n", "hw.memsize"])
        .parse::<u64>()
        .map_or_else(
            |_| "? GiB".to_owned(),
            |bytes| format!("{} GiB", bytes >> 30),
        );
    let gpu_cores = command("ioreg", &["-rc", "AGXAccelerator", "-d1"])
        .lines()
        .find_map(|line| line.split_once("\"gpu-core-count\" = "))
        .map_or_else(|| "?".to_owned(), |(_, n)| n.trim().to_owned());
    let macos = command("sw_vers", &["-productVersion"]);
    format!("{chip}, {gpu_cores}-core GPU, {memory}, macOS {macos}")
}

fn load_options(units: Option<ComputeUnits>) -> LoadOptions {
    LoadOptions {
        compute_units: units,
        ..LoadOptions::default()
    }
}

/// Transcribes `clip` repeatedly for `seconds` after one warm-up and prints a JSON line.
fn sustained(
    dir: &Path,
    units: Option<ComputeUnits>,
    clip: &Clip,
    seconds: f64,
) -> Result<(), Box<dyn Error>> {
    let mut model = AnyModel::load(dir, load_options(units))?;
    let audio = Audio::new(&clip.samples, 16_000);
    let options = TranscribeOptions {
        language: Some("en".to_owned()),
        ..TranscribeOptions::default()
    };
    model.transcribe(audio, &options)?;
    // Loaded and warmed up: a power meter can start sampling.
    println!(r#"{{"ready": true}}"#);
    use std::io::Write as _;
    std::io::stdout().flush()?;
    let start = Instant::now();
    let mut count = 0;
    while start.elapsed().as_secs_f64() < seconds {
        model.transcribe(audio, &options)?;
        count += 1;
    }
    println!(
        r#"{{"loop_transcriptions": {count}, "loop_seconds": {}, "audio_seconds": {}}}"#,
        start.elapsed().as_secs_f64(),
        audio.duration().as_secs_f64()
    );
    Ok(())
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

struct Clip {
    name: String,
    samples: Vec<f32>,
}

fn bench(
    dir: &Path,
    units: Option<ComputeUnits>,
    clips: &[Clip],
    runs: usize,
) -> Result<String, Box<dyn Error>> {
    let package = Package::open(dir)?;
    let label = units.map_or("package", ComputeUnits::name);
    let size: u64 = package.files().iter().map(|f| f.bytes).sum();
    let start = Instant::now();
    let mut model = AnyModel::load(dir, load_options(units))?;
    let load = start.elapsed();
    let (footprint_loaded, _) = footprint();
    let options = TranscribeOptions {
        language: Some("en".to_owned()),
        ..TranscribeOptions::default()
    };

    let mut rtfs = Vec::new();
    let mut totals = Stats::default();
    for clip in clips {
        let audio = Audio::new(&clip.samples, 16_000);
        model.transcribe(audio, &options)?;
        let mut best: Option<(Duration, Stats)> = None;
        for _ in 0..runs {
            let start = Instant::now();
            model.transcribe(audio, &options)?;
            let elapsed = start.elapsed();
            if best.is_none_or(|(b, _)| elapsed < b) {
                best = Some((elapsed, model.stats()));
            }
        }
        let (elapsed, stats) = best.expect("at least one run");
        rtfs.push(format!(
            "{:.4}",
            elapsed.as_secs_f64() / audio.duration().as_secs_f64()
        ));
        totals.windows += stats.windows;
        totals.encode += stats.encode;
        totals.decode += stats.decode;
        totals.tokens += stats.tokens;
        eprintln!(
            "  {} ({label}) {}: {:.0} ms ({} windows, {} tokens)",
            package.manifest().name,
            clip.name,
            ms(elapsed),
            stats.windows,
            stats.tokens
        );
    }
    let (_, footprint_peak) = footprint();
    drop(model);
    Ok(format!(
        "| {} | {label} | {:.0} | {:.2} | {:.0} | {:.0} | {:.1} | {:.2} | {} |",
        package.manifest().name,
        mib(size),
        load.as_secs_f64(),
        mib(footprint_loaded),
        mib(footprint_peak),
        ms(totals.encode) / totals.windows.max(1) as f64,
        ms(totals.decode) / totals.tokens.max(1) as f64,
        rtfs.join(" | "),
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: bench [--units ane|gpu|cpu|all] [--runs N | --loop SECONDS] [--audio a.wav,b.wav] <package>...";
    let mut units = None;
    let mut runs = 2;
    let mut loop_seconds: Option<f64> = None;
    let mut audio = vec![
        PathBuf::from("testdata/jfk.wav"),
        PathBuf::from("testdata/librispeech-long.wav"),
    ];
    let mut packages = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--units" => {
                units = Some(
                    args.next()
                        .as_deref()
                        .and_then(ComputeUnits::parse)
                        .ok_or(usage)?,
                )
            }
            "--runs" => runs = args.next().ok_or(usage)?.parse()?,
            "--loop" => loop_seconds = Some(args.next().ok_or(usage)?.parse()?),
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
    let clips = audio
        .iter()
        .map(|path| {
            Ok(Clip {
                name: path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                samples: read_wav(path)?,
            })
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    if let Some(seconds) = loop_seconds {
        return sustained(&packages[0], units, &clips[0], seconds);
    }

    let clip_columns: Vec<String> = clips
        .iter()
        .map(|c| {
            format!(
                "RTF {} ({:.0} s)",
                c.name,
                c.samples.len() as f64 / 16_000.0
            )
        })
        .collect();
    let mut rows = vec![
        format!(
            "| package | compute units | size MiB | load s | footprint MiB | peak footprint MiB | encoder ms/window | decoder ms/token | {} |",
            clip_columns.join(" | ")
        ),
        format!(
            "|---|---|---|---|---|---|---|---|{}",
            "---|".repeat(clips.len())
        ),
    ];
    for dir in &packages {
        rows.push(bench(dir, units, &clips, runs)?);
    }
    println!("Machine: {}\n", machine_class());
    println!("{}", rows.join("\n"));
    Ok(())
}
