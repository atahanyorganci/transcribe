//! Benchmarks packages of any architecture and prints Markdown tables.
//!
//! ```sh
//! cargo run --release -p transcribe-model-darwin --example bench -- \
//!     [--units ane|gpu|cpu|all] [--runs N] [--idle SECONDS] [--audio a.wav,dir,…] \
//!     models/whisper-tiny.en ...
//! ```
//!
//! `--audio` takes WAV files (16 kHz mono 16-bit) and directories of them; a directory is
//! one clip set (e.g. `testdata/dictation`, written by `transcribe-eval --set dictation`).
//! Defaults to `testdata/jfk.wav` and `testdata/dictation`. Each clip is transcribed once to
//! warm up, then `--runs` times (default 2); the fastest run counts (lesson `REC-L-0003`).
//! `--idle SECONDS` sleeps that long before every timed run: back to back, the CPU and the
//! Neural Engine run at their highest clocks, but a dictation app transcribes after the
//! model sat idle while the user spoke, when they have clocked down (lesson `REC-L-0005`).
//! `--prepare SECONDS` (with `--idle`) calls `Transcriber::prepare` with the clip's duration
//! that long before each timed run, as an app does when recording starts (decision
//! `REC-0027`). `--cold` times each clip's first transcription instead (no warm-up, one run),
//! the clips in order as a dictation app gets them: a clip at an input length the model
//! doesn't have loaded pays for loading it. `--loaded-lengths N` keeps N input lengths
//! loaded (default 1, decision `DARWIN-0005`).
//!
//! Per package, on its own compute units or `--units` for every model (`--no-boost` turns
//! off the busy CPU core while transcribing, decision `DARWIN-0003`), two tables:
//!
//! - **Resources and stages:** size (every file of the package); load time (first load in
//!   the process; the first load of a Neural Engine model in an executable also compiles
//!   it, lesson `REC-L-0004`); the slowest warm-up transcription (each clip's first: it
//!   pays for loading an input length the model hadn't loaded, decision `DARWIN-0004`);
//!   process memory after loading and the process's peak, both
//!   for the physical footprint and for the Neural Engine memory the process owns, which
//!   the footprint doesn't include (`rusage_info_v6`; bench one package per process to
//!   compare peaks); and, over every clip's fastest run, front-end and encoder ms per
//!   window, decoder ms per call, decoder calls per token, and the host's decoding work per
//!   call (decoding time outside decoder calls).
//! - **Latency:** per clip or clip set, the time to transcribe (ms; for a set the total, the
//!   median and the 90th percentile of its clips) and the real-time factor (time ÷ audio
//!   duration, lower is faster).
//!
//! `--loop SECONDS` instead transcribes the first clip (or the first set's clips in turn)
//! with the first package repeatedly for that long after a warm-up and prints the count
//! (sustained load, e.g. for power measurements with `powermetrics`, `transcribe-power`);
//! it prints `{"ready": true}` when the warm-up is done. The first line names the machine class (chip, GPU cores, memory,
//! macOS): timings are only comparable on the same class, and only with an otherwise idle
//! machine (lesson `REC-L-0003`).

use std::{
    error::Error,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, ComputeUnits, LoadOptions, Package, Stats};

/// Memory of this process (bytes), from `proc_pid_rusage(RUSAGE_INFO_V6)`.
#[derive(Clone, Copy, Debug, Default)]
struct Memory {
    footprint: u64,
    peak_footprint: u64,
    /// Neural Engine memory owned by the process; not part of the footprint.
    neural: u64,
    peak_neural: u64,
}

fn memory() -> Memory {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    // `rusage_info_v6` as u64 words: a 16-byte UUID, then `ri_phys_footprint` is word 9,
    // `ri_lifetime_max_phys_footprint` word 30, `ri_neural_footprint` word 46 and
    // `ri_lifetime_max_neural_footprint` word 47.
    let mut info = [0u64; 64];
    // SAFETY: the buffer is larger than `rusage_info_v6`.
    let status = unsafe { proc_pid_rusage(std::process::id() as i32, 6, info.as_mut_ptr().cast()) };
    if status != 0 {
        return Memory::default();
    }
    Memory {
        footprint: info[9],
        peak_footprint: info[30],
        neural: info[46],
        peak_neural: info[47],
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

/// What every package loads with: `--units` and `--no-boost`.
#[derive(Clone, Copy)]
struct Setup {
    units: Option<ComputeUnits>,
    boost: bool,
    loaded_lengths: usize,
}

impl Setup {
    fn load_options(self) -> LoadOptions {
        LoadOptions {
            compute_units: self.units,
            boost: self.boost,
            loaded_lengths: self.loaded_lengths,
            ..LoadOptions::default()
        }
    }

    fn label(self) -> String {
        let mut label = self.units.map_or("package", ComputeUnits::name).to_owned();
        if !self.boost {
            label += ", no boost";
        }
        if self.loaded_lengths != 1 {
            label += &format!(", {} lengths", self.loaded_lengths);
        }
        label
    }
}

fn english() -> TranscribeOptions {
    TranscribeOptions {
        language: Some("en".to_owned()),
        ..TranscribeOptions::default()
    }
}

/// Transcribes the clips of `set` in turn, repeatedly, for `seconds` after warming up on
/// each, and prints a JSON line: the transcriptions, the loop's time and the clips' mean
/// duration.
fn sustained(dir: &Path, setup: Setup, set: &ClipSet, seconds: f64) -> Result<(), Box<dyn Error>> {
    let mut model = AnyModel::load(dir, setup.load_options())?;
    let options = english();
    for clip in &set.clips {
        model.transcribe(Audio::new(&clip.samples, 16_000), &options)?;
    }
    // Loaded and warmed up: a power meter can start sampling.
    println!(r#"{{"ready": true}}"#);
    use std::io::Write as _;
    std::io::stdout().flush()?;
    let start = Instant::now();
    let mut count = 0;
    while start.elapsed().as_secs_f64() < seconds {
        let clip = &set.clips[count % set.clips.len()];
        model.transcribe(Audio::new(&clip.samples, 16_000), &options)?;
        count += 1;
    }
    println!(
        r#"{{"loop_transcriptions": {count}, "loop_seconds": {}, "audio_seconds": {}}}"#,
        start.elapsed().as_secs_f64(),
        set.seconds() / set.clips.len() as f64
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
    samples: Vec<f32>,
}

impl Clip {
    fn seconds(&self) -> f64 {
        self.samples.len() as f64 / 16_000.0
    }
}

/// One `--audio` item: a clip, or a directory's clips.
struct ClipSet {
    name: String,
    clips: Vec<Clip>,
}

impl ClipSet {
    fn read(path: &Path) -> Result<Self, Box<dyn Error>> {
        let name = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let files = if path.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(path)?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "wav"))
                .collect();
            files.sort();
            if files.is_empty() {
                return Err(format!("{}: no .wav files", path.display()).into());
            }
            files
        } else {
            vec![path.to_owned()]
        };
        let clips = files
            .iter()
            .map(|file| {
                Ok(Clip {
                    samples: read_wav(file)?,
                })
            })
            .collect::<Result<_, Box<dyn Error>>>()?;
        Ok(Self { name, clips })
    }

    fn seconds(&self) -> f64 {
        self.clips.iter().map(Clip::seconds).sum()
    }

    /// Column header: the name and duration, and the clip count of a set.
    fn header(&self) -> String {
        match self.clips.len() {
            1 => format!("{} ({:.0} s)", self.name, self.seconds()),
            n => format!("{} ({n} clips, {:.0} s)", self.name, self.seconds()),
        }
    }
}

/// Value at quantile `q` of `values` (nearest rank).
fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

/// Rows of the two tables for one package.
struct Rows {
    resources: String,
    latency: String,
}

fn bench(
    dir: &Path,
    setup: Setup,
    sets: &[ClipSet],
    runs: usize,
    idle: Duration,
    prepare: Option<Duration>,
    cold: bool,
) -> Result<Rows, Box<dyn Error>> {
    let package = Package::open(dir)?;
    let name = &package.manifest().name;
    let label = setup.label();
    let size: u64 = package.files().iter().map(|f| f.bytes).sum();
    let start = Instant::now();
    let mut model = AnyModel::load(dir, setup.load_options())?;
    let load = start.elapsed();
    let loaded = memory();
    let options = english();

    let mut latency = Vec::new();
    let mut totals = Stats::default();
    let mut first_run = Duration::ZERO;
    for set in sets {
        let mut times = Vec::new();
        for clip in &set.clips {
            let audio = Audio::new(&clip.samples, 16_000);
            if !cold {
                let start = Instant::now();
                model.transcribe(audio, &options)?;
                first_run = first_run.max(start.elapsed());
            }
            let mut best: Option<(Duration, Stats)> = None;
            for _ in 0..if cold { 1 } else { runs } {
                match prepare {
                    Some(before) => {
                        std::thread::sleep(idle.saturating_sub(before));
                        model.prepare(audio.duration())?;
                        std::thread::sleep(before.min(idle));
                    }
                    None => std::thread::sleep(idle),
                }
                let start = Instant::now();
                model.transcribe(audio, &options)?;
                let elapsed = start.elapsed();
                if cold {
                    first_run = first_run.max(elapsed);
                }
                if best.is_none_or(|(b, _)| elapsed < b) {
                    best = Some((elapsed, model.stats()));
                }
            }
            let (elapsed, stats) = best.expect("at least one run");
            totals.add(&stats);
            times.push(ms(elapsed));
        }
        let total: f64 = times.iter().sum();
        let rtf = total / 1e3 / set.seconds();
        latency.push(if times.len() == 1 {
            format!("{total:.0} ms, RTF {rtf:.4}")
        } else {
            format!(
                "{total:.0} ms (median {:.0}, p90 {:.0}), RTF {rtf:.4}",
                quantile(&times, 0.5),
                quantile(&times, 0.9)
            )
        });
        eprintln!(
            "  {name} ({label}) {}: {}",
            set.header(),
            latency.last().unwrap()
        );
    }
    let peak = memory();
    drop(model);
    let per = |d: Duration, n: usize| ms(d) / n.max(1) as f64;
    let resources = format!(
        "| {name} | {label} | {:.0} | {:.2} | {:.0} | {:.0} / {:.0} | {:.0} / {:.0} | {:.2} | {:.2} | {:.3} | {:.2} | {:.3} |",
        mib(size),
        load.as_secs_f64(),
        ms(first_run),
        mib(loaded.footprint),
        mib(peak.peak_footprint),
        mib(loaded.neural),
        mib(peak.peak_neural),
        per(totals.frontend, totals.windows),
        per(totals.encode, totals.windows),
        per(totals.decoder, totals.decoder_calls),
        totals.decoder_calls as f64 / totals.tokens.max(1) as f64,
        per(
            totals.decode.saturating_sub(totals.decoder),
            totals.decoder_calls
        ),
    );
    Ok(Rows {
        resources,
        latency: format!("| {name} | {label} | {} |", latency.join(" | ")),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: bench [--units ane|gpu|cpu|all] [--no-boost] [--loaded-lengths N] [--runs N | --cold | --loop SECONDS] [--idle SECONDS [--prepare SECONDS]] [--audio a.wav,dir,…] <package>...";
    let mut units = None;
    let mut boost = true;
    let mut cold = false;
    let mut loaded_lengths = 1;
    let mut runs = 2;
    let mut idle = Duration::ZERO;
    let mut prepare = None;
    let mut loop_seconds: Option<f64> = None;
    let mut audio = vec![
        PathBuf::from("testdata/jfk.wav"),
        PathBuf::from("testdata/dictation"),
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
            "--no-boost" => boost = false,
            "--cold" => cold = true,
            "--loaded-lengths" => loaded_lengths = args.next().ok_or(usage)?.parse()?,
            "--runs" => runs = args.next().ok_or(usage)?.parse()?,
            "--loop" => loop_seconds = Some(args.next().ok_or(usage)?.parse()?),
            "--idle" => idle = Duration::from_secs_f64(args.next().ok_or(usage)?.parse()?),
            "--prepare" => {
                prepare = Some(Duration::from_secs_f64(args.next().ok_or(usage)?.parse()?))
            }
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
    let sets = audio
        .iter()
        .map(|path| ClipSet::read(path))
        .collect::<Result<Vec<_>, _>>()?;
    let setup = Setup {
        units,
        boost,
        loaded_lengths,
    };
    if let Some(seconds) = loop_seconds {
        return sustained(&packages[0], setup, &sets[0], seconds);
    }

    let mut resources = vec![
        "| package | compute units | size MiB | load s | first run ms (max) | footprint MiB (loaded / peak) | Neural Engine MiB (loaded / peak) | front end ms/window | encoder ms/window | decoder ms/call | decoder calls/token | host ms/call |".to_owned(),
        "|---|---|---|---|---|---|---|---|---|---|---|---|".to_owned(),
    ];
    let headers: Vec<String> = sets.iter().map(ClipSet::header).collect();
    let mut latency = vec![
        format!("| package | compute units | {} |", headers.join(" | ")),
        format!("|---|---|{}", "---|".repeat(sets.len())),
    ];
    for dir in &packages {
        let rows = bench(dir, setup, &sets, runs, idle, prepare, cold)?;
        resources.push(rows.resources);
        latency.push(rows.latency);
    }
    println!("Machine: {}", machine_class());
    println!(
        "Fastest of {runs} runs per clip, {} s idle before each{}\n",
        idle.as_secs_f64(),
        prepare.map_or(String::new(), |p| format!(
            ", prepared {} s before",
            p.as_secs_f64()
        ))
    );
    println!("{}\n", resources.join("\n"));
    println!("{}", latency.join("\n"));
    Ok(())
}
