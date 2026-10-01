//! Transcribes a 16 kHz WAV file with any package (Whisper or Parakeet).
//!
//! ```sh
//! cargo run --release -p transcribe-model-darwin --example transcribe -- \
//!     models/whisper-tiny.en testdata/jfk.wav
//! ```
//!
//! Options: `--language <code>`, `--translate`, `--no-timestamps` (fixed 30 s windows),
//! `--cpu`, `--no-compile`.
//! Convert other audio with `ffmpeg -i input -ar 16000 -ac 1 output.wav`.

use std::{error::Error, path::PathBuf, time::Instant};

use transcribe_core::{Audio, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, Device, LoadOptions};

fn read_wav(path: &PathBuf) -> Result<(Vec<f32>, u32), Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    let channels = usize::from(spec.channels);
    let mono = interleaved
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    Ok((mono, spec.sample_rate))
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, before any other thread exists.
    unsafe {
        transcribe_mlx::runtime::limit_command_buffers(
            transcribe_mlx::runtime::RECOMMENDED_MAX_MB_PER_BUFFER,
        )?
    };
    let mut args = std::env::args().skip(1);
    let usage = "usage: transcribe <model-dir> <audio.wav> [--language <code>] [--translate] [--no-timestamps] [--cpu] [--no-compile]";
    let model = PathBuf::from(args.next().ok_or(usage)?);
    let audio_path = PathBuf::from(args.next().ok_or(usage)?);
    let mut options = TranscribeOptions::default();
    let mut load_options = LoadOptions::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--language" => options.language = Some(args.next().ok_or(usage)?),
            "--translate" => options.task = Task::Translate,
            "--no-timestamps" => options.timestamps = false,
            "--cpu" => load_options.device = Device::Cpu,
            "--no-compile" => load_options.compile = false,
            _ => return Err(usage.into()),
        }
    }

    let (samples, sample_rate) = read_wav(&audio_path)?;
    let t = Instant::now();
    let mut model = AnyModel::load(&model, load_options)?;
    let load = t.elapsed();

    let audio = Audio::new(&samples, sample_rate);
    let t = Instant::now();
    let transcript = model.transcribe(audio, &options)?;
    let elapsed = t.elapsed();

    for segment in &transcript.segments {
        println!(
            "[{:>7.2}s – {:>7.2}s] {}",
            segment.start.as_secs_f64(),
            segment.end.as_secs_f64(),
            segment.text
        );
    }
    eprintln!(
        "{} on {:?} | language {} | load {:.0} ms | transcribe {:.0} ms for {:.1} s of audio ({:.0}× real time)",
        model.info().name,
        load_options.device,
        transcript.language.as_deref().unwrap_or("?"),
        load.as_secs_f64() * 1e3,
        elapsed.as_secs_f64() * 1e3,
        audio.duration().as_secs_f64(),
        audio.duration().as_secs_f64() / elapsed.as_secs_f64(),
    );
    Ok(())
}
