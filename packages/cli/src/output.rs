//! Output formats: text, SubRip (`srt`), WebVTT (`vtt`) and JSON.

use std::{path::Path, time::Duration};

use serde::Serialize;
use transcribe_core::Transcript;

use crate::cli::Format;

/// What JSON output reports besides the transcript.
pub struct Meta<'a> {
    pub input: &'a Path,
    pub model: &'a str,
    pub duration: Duration,
}

pub fn render(format: Format, transcript: &Transcript, meta: &Meta<'_>) -> String {
    match format {
        Format::Text => format!("{}\n", transcript.text.trim()),
        Format::Srt => cues(transcript, ',', |i| format!("{}\n", i + 1)),
        Format::Vtt => format!("WEBVTT\n\n{}", cues(transcript, '.', |_| String::new())),
        Format::Json => {
            let value = Json {
                input: meta.input.display().to_string(),
                model: meta.model,
                language: transcript.language.as_deref(),
                duration: seconds(meta.duration),
                text: transcript.text.trim(),
                segments: transcript
                    .segments
                    .iter()
                    .map(|s| JsonSegment {
                        start: seconds(s.start),
                        end: seconds(s.end),
                        text: s.text.trim(),
                    })
                    .collect(),
            };
            format!(
                "{}\n",
                serde_json::to_string_pretty(&value).expect("JSON values serialize")
            )
        }
    }
}

/// JSON output, in this field order.
#[derive(Serialize)]
struct Json<'a> {
    input: String,
    model: &'a str,
    language: Option<&'a str>,
    duration: f64,
    text: &'a str,
    segments: Vec<JsonSegment<'a>>,
}

#[derive(Serialize)]
struct JsonSegment<'a> {
    start: f64,
    end: f64,
    text: &'a str,
}

/// Cues of the non-empty segments: an optional header, the times, the text and a blank line.
fn cues(transcript: &Transcript, separator: char, header: impl Fn(usize) -> String) -> String {
    transcript
        .segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .enumerate()
        .map(|(i, s)| {
            format!(
                "{}{} --> {}\n{}\n\n",
                header(i),
                timestamp(s.start, separator),
                timestamp(s.end, separator),
                s.text.trim()
            )
        })
        .collect()
}

/// `HH:MM:SS<separator>mmm`.
fn timestamp(time: Duration, separator: char) -> String {
    let ms = time.as_millis();
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// Seconds, rounded to milliseconds.
fn seconds(time: Duration) -> f64 {
    (time.as_secs_f64() * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use transcribe_core::Segment;

    use super::*;

    fn transcript() -> Transcript {
        let segment = |start: u64, end: u64, text: &str| Segment {
            start: Duration::from_millis(start),
            end: Duration::from_millis(end),
            text: text.to_owned(),
            tokens: vec![],
        };
        Transcript::from_segments(
            vec![
                segment(0, 7740, " And so my fellow Americans"),
                segment(7740, 7740, " "),
                segment(3_725_500, 3_726_001, "ask not"),
            ],
            Some("en".to_owned()),
        )
    }

    fn meta() -> Meta<'static> {
        Meta {
            input: Path::new("jfk.wav"),
            model: "whisper-tiny.en",
            duration: Duration::from_millis(11_000),
        }
    }

    #[test]
    fn subtitles_number_the_cues_and_format_times() {
        assert_eq!(timestamp(Duration::ZERO, ','), "00:00:00,000");
        assert_eq!(
            render(Format::Srt, &transcript(), &meta()),
            "1\n00:00:00,000 --> 00:00:07,740\nAnd so my fellow Americans\n\n\
             2\n01:02:05,500 --> 01:02:06,001\nask not\n\n"
        );
        assert_eq!(
            render(Format::Vtt, &transcript(), &meta()),
            "WEBVTT\n\n00:00:00.000 --> 00:00:07.740\nAnd so my fellow Americans\n\n\
             01:02:05.500 --> 01:02:06.001\nask not\n\n"
        );
        assert_eq!(
            render(Format::Text, &transcript(), &meta()),
            "And so my fellow Americans ask not\n"
        );
    }

    #[test]
    fn json_has_the_transcript_and_where_it_comes_from() {
        let text = render(Format::Json, &transcript(), &meta());
        assert!(
            text.starts_with("{\n  \"input\": \"jfk.wav\",\n  \"model\""),
            "{text}"
        );
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["model"], "whisper-tiny.en");
        assert_eq!(value["language"], "en");
        assert_eq!(value["duration"], 11.0);
        assert_eq!(value["segments"][0]["end"], 7.74);
        assert_eq!(value["segments"][2]["text"], "ask not");
    }
}
