//! Streams a 16 kHz WAV file through any package as if it were live, printing what each push
//! commits, and reports how far the text lags the audio.
//!
//! ```sh
//! cargo run --release -p transcribe-model-darwin --example stream -- \
//!     models/nemotron-3.5-asr-0.6b testdata/jfk.wav --latency 320
//! ```
//!
//! Options: `--latency <ms>` (the stream's latency target; default: the model's),
//! `--push <ms>` (audio per push, default 100), `--realtime` (push at the audio's pace;
//! default: as fast as possible, which reports the same audio-time delays), `--language
//! <code>`, `--units cpu|gpu|ane|all`.
//!
//! Text delay is, at each push that adds text, the audio pushed minus the end of the last
//! (committed or tentative) segment: how far the shown text lags the audio. Commit delay is
//! the audio pushed when a segment commits minus the segment's end: the model's lookahead
//! and its rule for deciding a segment's end. Both are in audio time. Push time is the
//! compute of one push; it must stay under the push's duration to keep up.

use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

use transcribe_core::{
    Audio, StreamOptions, StreamingTranscriber, TranscribeOptions, Transcriber, TranscriptionStream,
};
use transcribe_model_darwin::{AnyModel, ComputeUnits, LoadOptions};

fn read_wav(path: &PathBuf) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return Err("expected 16 kHz mono (ffmpeg -i input -ar 16000 -ac 1 output.wav)".into());
    }
    Ok(match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: stream <model-dir> <audio.wav> [--latency <ms>] [--push <ms>] [--realtime] [--language <code>] [--units cpu|gpu|ane|all]";
    let model = PathBuf::from(args.next().ok_or(usage)?);
    let audio_path = PathBuf::from(args.next().ok_or(usage)?);
    let mut options = StreamOptions {
        transcribe: TranscribeOptions::default(),
        latency: None,
    };
    let mut load_options = LoadOptions::default();
    let mut push_ms = 100u64;
    let mut realtime = false;
    while let Some(arg) = args.next() {
        let mut number =
            || -> Result<u64, Box<dyn Error>> { Ok(args.next().ok_or(usage)?.parse::<u64>()?) };
        match arg.as_str() {
            "--latency" => options.latency = Some(Duration::from_millis(number()?)),
            "--push" => push_ms = number()?.max(1),
            "--realtime" => realtime = true,
            "--language" => options.transcribe.language = Some(args.next().ok_or(usage)?),
            "--units" => {
                load_options.compute_units = Some(
                    args.next()
                        .as_deref()
                        .and_then(ComputeUnits::parse)
                        .ok_or(usage)?,
                )
            }
            _ => return Err(usage.into()),
        }
    }

    let samples = read_wav(&audio_path)?;
    let t = Instant::now();
    let mut model = AnyModel::load(&model, load_options)?;
    let native = model.streams_natively();
    eprintln!(
        "loaded {} in {:.2} s ({})",
        model.info().name,
        t.elapsed().as_secs_f64(),
        if native {
            "native stream"
        } else {
            "re-transcription"
        }
    );

    let t = Instant::now();
    let mut stream = model.stream(&options)?;
    let start = t.elapsed();
    let push = (16 * push_ms) as usize;
    let (mut pushed, mut times, mut delays) = (0usize, Vec::new(), Vec::new());
    let (mut text_delays, mut shown_end) = (Vec::new(), Duration::ZERO);
    let began = Instant::now();
    for piece in samples.chunks(push) {
        if realtime {
            let due = Duration::from_secs_f64((pushed + piece.len()) as f64 / 16_000.0);
            std::thread::sleep(due.saturating_sub(began.elapsed()));
        }
        let t = Instant::now();
        let update = stream.push(Audio::new(piece, 16_000))?;
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        pushed += piece.len();
        let now = pushed as f64 / 16_000.0;
        for segment in &update.committed {
            let delay = now - segment.end.as_secs_f64();
            delays.push(delay);
            println!(
                "{now:>7.2} s  [{:>6.2} – {:>6.2}] {}  (+{delay:.2} s)",
                segment.start.as_secs_f64(),
                segment.end.as_secs_f64(),
                segment.text
            );
        }
        if update.end_of_utterance {
            println!("{now:>7.2} s  <end of utterance>");
        }
        let last = update.tentative.last().or(update.committed.last());
        if let Some(end) = last.map(|s| s.end).filter(|&end| end > shown_end) {
            text_delays.push(now - end.as_secs_f64());
            shown_end = end;
        }
    }
    let t = Instant::now();
    let transcript = stream.finish()?;
    let finish = t.elapsed();

    let audio = samples.len() as f64 / 16_000.0;
    let compute: f64 = times.iter().sum::<f64>() / 1000.0 + finish.as_secs_f64();
    times.sort_by(f64::total_cmp);
    eprintln!("\n{}\n", transcript.text);
    eprintln!(
        "{:.2} s of audio in {} pushes of {push_ms} ms; stream start {:.1} ms, finish {:.1} ms",
        audio,
        times.len(),
        start.as_secs_f64() * 1000.0,
        finish.as_secs_f64() * 1000.0
    );
    if !times.is_empty() {
        eprintln!(
            "push time: median {:.1} ms, p95 {:.1} ms, max {:.1} ms; RTF {:.4}",
            percentile(&times, 0.5),
            percentile(&times, 0.95),
            times[times.len() - 1],
            compute / audio
        );
    }
    if !text_delays.is_empty() {
        text_delays.sort_by(f64::total_cmp);
        eprintln!(
            "text delay: median {:.2} s, p95 {:.2} s over {} pushes that added text",
            percentile(&text_delays, 0.5),
            percentile(&text_delays, 0.95),
            text_delays.len()
        );
    }
    if !delays.is_empty() {
        delays.sort_by(f64::total_cmp);
        eprintln!(
            "commit delay: {} segments committed while streaming, median {:.2} s, max {:.2} s",
            delays.len(),
            percentile(&delays, 0.5),
            delays[delays.len() - 1]
        );
    }
    let stats = model.stats();
    eprintln!(
        "last pass: {} windows, encode {:.1} ms, decode {:.1} ms, {} tokens",
        stats.windows,
        stats.encode.as_secs_f64() * 1000.0,
        stats.decode.as_secs_f64() * 1000.0,
        stats.tokens
    );
    Ok(())
}
