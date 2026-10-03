//! Audio input: WAV at 16 kHz (CLI-0001, option A in v1): integer or float samples, any
//! number of channels, averaged to mono.

use std::path::Path;

use crate::error::{Error, Result};

pub const SAMPLE_RATE: u32 = 16_000;

fn convert(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map_or("audio".into(), |s| s.to_string_lossy());
    format!(
        "convert it: ffmpeg -i {} -ar 16000 -ac 1 {stem}-16k.wav",
        path.display()
    )
}

pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).map_err(|e| match e {
        hound::Error::IoError(io) => Error::from(io).context(path.display()),
        other => Error::new(format!(
            "{}: not a WAV file transcribe reads ({other})",
            path.display()
        ))
        .help(convert(path)),
    })?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        return Err(Error::new(format!(
            "{}: {} Hz; transcribe reads WAV at 16 kHz",
            path.display(),
            spec.sample_rate
        ))
        .help(convert(path)));
    }
    let invalid = |e: hound::Error| Error::new(format!("{}: {e}", path.display()));
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(invalid)?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()
                .map_err(invalid)?
        }
    };
    let channels = usize::from(spec.channels.max(1));
    let mono: Vec<f32> = interleaved
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    if mono.is_empty() {
        return Err(Error::new(format!("{}: no audio", path.display())));
    }
    Ok(mono)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, rate: u32, channels: u16, bits: u16, float: bool, frames: &[f32]) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: bits,
            sample_format: if float {
                hound::SampleFormat::Float
            } else {
                hound::SampleFormat::Int
            },
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for &x in frames {
            for _ in 0..channels {
                if float {
                    writer.write_sample(x).unwrap();
                } else {
                    writer
                        .write_sample((x * ((1 << (bits - 1)) - 1) as f32) as i32)
                        .unwrap();
                }
            }
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn reads_integer_and_float_wav_at_16_khz_as_mono() {
        let dir = tempfile::tempdir().unwrap();
        for (bits, float) in [(16, false), (24, false), (32, true)] {
            let path = dir.path().join(format!("{bits}.wav"));
            write(&path, SAMPLE_RATE, 2, bits, float, &[0.0, 0.5, -0.5]);
            let samples = read_wav(&path).unwrap();
            assert_eq!(samples.len(), 3, "{bits}-bit");
            assert!(
                (samples[1] - 0.5).abs() < 1e-3 && (samples[2] + 0.5).abs() < 1e-3,
                "{samples:?}"
            );
        }
    }

    #[test]
    fn other_rates_formats_and_empty_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let rate = dir.path().join("44k.wav");
        write(&rate, 44_100, 1, 16, false, &[0.0; 10]);
        let e = read_wav(&rate).unwrap_err();
        assert!(
            e.message.contains("44100 Hz") && e.help.unwrap().contains("ffmpeg -i"),
            "{}",
            e.message
        );
        let mp3 = dir.path().join("a.mp3");
        std::fs::write(&mp3, b"ID3not a wav").unwrap();
        assert!(
            read_wav(&mp3)
                .unwrap_err()
                .message
                .contains("not a WAV file")
        );
        let empty = dir.path().join("empty.wav");
        write(&empty, SAMPLE_RATE, 1, 16, false, &[]);
        assert!(read_wav(&empty).unwrap_err().message.ends_with("no audio"));
        assert!(read_wav(&dir.path().join("missing.wav")).is_err());
    }
}
