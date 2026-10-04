//! NVIDIA's cache-aware streaming RNN-T models on Core ML, offline and streamed, from
//! packages exported by `transcribe-export nemotron` (`packages/models`): Nemotron 3.5 ASR
//! (40 locales, 28 languages ready for transcription, punctuated) and Parakeet realtime EOU
//! (English, lowercase, end-of-utterance detection).
//!
//! The package's architecture is `nemotron-rnnt`, its vocabulary `sentencepiece`, and its
//! Core ML models a front end and a cache-aware encoder (one function per window,
//! `window_<N>_chunk_<C>`) and a decoder that runs one greedy RNN-T step per call. The
//! encoder carries its attention and convolution caches from window to window, so audio of
//! any length decodes like NeMo's whole-utterance (offline) transcription with the same
//! attention context, in fixed-size windows ([`Config::windows`]). A stream
//! ([`StreamingTranscriber`]) encodes windows of one attention chunk as their audio arrives,
//! with one of the attention contexts the model was trained with ([`Config::streams`]).
//!
//! Nemotron takes a language prompt, or `auto` to detect the language; it emits a language
//! tag after each sentence, which sets [`Transcript::language`] and is dropped from the
//! text. Parakeet realtime EOU emits `<EOU>` at the end of each utterance (`<EOB>` after a
//! backchannel): it ends a segment (and sets [`StreamUpdate::end_of_utterance`]), is
//! dropped from the text, and restarts the decoder and the encoder's caches at the next
//! chunk, as NeMo's streaming does (the model is trained on single utterances).
//!
//! Decoding is specified in `packages/model-darwin/docs/spec/nemotron-decoding.md`;
//! `transcribe_models.nemotron.Nemotron` (Python) implements the same rules, and the tests
//! reproduce its transcripts and stream updates token for token.

mod config;
mod model;

use std::{collections::HashMap, path::Path, sync::Mutex, time::Duration};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Segment, StreamOptions, StreamUpdate, StreamingTranscriber, Task,
    TranscribeOptions, Transcriber, Transcript, TranscriptionStream,
};

use self::model::{Model, Session};
pub use self::{
    config::{Config, Dims, Planner, Window, subsampled},
    model::{COREML_VERSION, COREML_VERSIONS},
};
use crate::{
    ComputeUnits, Stats,
    package::{Package, PackageError},
    parakeet::{Vocab, VocabError},
    transducer::{self, Split},
};

/// `architecture` of Nemotron packages.
pub const ARCHITECTURE: &str = "nemotron-rnnt";

#[derive(Debug, thiserror::Error)]
pub enum NemotronError {
    #[error(transparent)]
    CoreMl(#[from] transcribe_coreml::Error),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Package(#[from] PackageError),
    #[error(transparent)]
    Decoder(#[from] crate::NativeDecoderError),
    #[error("parsing the vocabulary: {0}")]
    Vocab(#[from] VocabError),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("language `{0}` is not supported by this model")]
    UnsupportedLanguage(String),
    #[error("Nemotron transcribes only; translation is not supported")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemotronOptions {
    /// Run every model once when it loads (every offline window size while loading, a
    /// stream's window when a stream first uses it), so the first transcription doesn't pay
    /// for setting them up on their devices.
    pub warmup: bool,
    /// Run every model on these compute units instead of the ones the package records.
    pub compute_units: Option<ComputeUnits>,
    /// Keep one CPU core busy while transcribing, so the CPU's clocks are up when its share
    /// of the work runs (front end, decoding or sampling between Neural Engine calls): after
    /// the machine idled, transcriptions are up to 1.3× faster, for the energy of the busy
    /// core (decision `DARWIN-0003`, lesson `REC-L-0005`).
    pub boost: bool,
}

impl Default for NemotronOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            compute_units: None,
            boost: true,
        }
    }
}

/// A decoded token: id and encoder frame (80 ms each, from the start of the audio).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub frame: u32,
}

/// A loaded Nemotron model; a `Send + Sync` handle to its Core ML models.
pub struct Nemotron {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    /// Token id -> language code of the language tags.
    tags: HashMap<u32, String>,
    /// Utterance ends (`<EOU>`, `<EOB>`).
    boundaries: Vec<u32>,
    /// `Model` is `Send`, not `Sync`: the mutex is only ever taken through `&mut`.
    model: Mutex<Model>,
    stats: Stats,
}

impl std::fmt::Debug for Nemotron {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Nemotron")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Nemotron {
    /// Loads the package in `dir` (e.g. `models/nemotron-3.5-asr-0.6b`).
    pub fn load(dir: impl AsRef<Path>, options: NemotronOptions) -> Result<Self, NemotronError> {
        Self::from_package(Package::open(dir)?, options)
    }

    pub fn from_package(package: Package, options: NemotronOptions) -> Result<Self, NemotronError> {
        let manifest = package.manifest();
        if manifest.architecture != ARCHITECTURE {
            return Err(NemotronError::Unsupported(format!(
                "architecture `{}` (expected `{ARCHITECTURE}`)",
                manifest.architecture
            )));
        }
        let config: Config = package.config()?;
        let vocab = Vocab::parse(&String::from_utf8_lossy(
            &package.vocabulary("sentencepiece")?,
        ))?;
        let tags = config
            .language_tags
            .iter()
            .map(|(id, code)| {
                id.parse::<u32>()
                    .map(|id| (id, code.clone()))
                    .map_err(|_| NemotronError::Unsupported(format!("language tag id `{id}`")))
            })
            .collect::<Result<_, _>>()?;
        let info = ModelInfo {
            name: manifest.name.clone(),
            sample_rate: config.sample_rate,
            languages: config.languages.clone(),
            translate: false,
        };
        let model = Model::load(&package, config.clone(), &options)?;
        Ok(Self {
            boundaries: config.boundaries(),
            config,
            info,
            vocab,
            tags,
            model: Mutex::new(model),
            stats: Stats::default(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Timings of the last transcription.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Every token of `samples` in `language` (a code or locale of the prompt dictionary;
    /// `None` detects it), language tags and utterance ends included.
    pub fn tokens(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<Vec<Token>, NemotronError> {
        let model = self
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = model.prompt(language)?;
        let mut session = model.session(Planner::offline(&self.config), prompt)?;
        let mut tokens = Vec::new();
        model.run(&mut session, samples, 0, true, &mut tokens)?;
        self.stats = session_stats(&session, tokens.len());
        Ok(tokens
            .into_iter()
            .map(|(id, frame)| Token { id, frame })
            .collect())
    }

    /// `tokens` without language tags; utterance ends stay as segment boundaries.
    fn text_tokens(&self, tokens: &[Token]) -> Vec<Token> {
        tokens
            .iter()
            .copied()
            .filter(|t| !self.tags.contains_key(&t.id))
            .collect()
    }

    /// Segments of `tokens` (text tokens and utterance ends) whose end is decided
    /// ([`transducer::split`]).
    fn segments(&self, tokens: &[Token], ended: bool) -> Split {
        let ids: Vec<u32> = tokens.iter().map(|t| t.id).collect();
        transducer::split(
            &self.vocab,
            &ids,
            &self.token_times(tokens),
            &self.boundaries,
            self.config.eou,
            ended,
        )
    }

    /// The transcript's language: the requested one's code, the detected one, or the
    /// model's only language.
    fn language(&self, requested: Option<&str>, tokens: &[Token]) -> Option<String> {
        requested
            .map(|code| code.split('-').next().unwrap_or(code).to_owned())
            .or_else(|| self.detected(tokens))
            .or_else(|| match self.config.languages.as_slice() {
                [only] => Some(only.clone()),
                _ => None,
            })
    }

    /// The language of the most frequent tag among `tokens` (the first on ties), if any.
    pub fn detected(&self, tokens: &[Token]) -> Option<String> {
        let mut counts: Vec<(&String, usize)> = Vec::new(); // in order of first appearance
        for code in tokens.iter().filter_map(|t| self.tags.get(&t.id)) {
            match counts.iter_mut().find(|(seen, _)| *seen == code) {
                Some(entry) => entry.1 += 1,
                None => counts.push((code, 1)),
            }
        }
        counts
            .into_iter()
            .fold(
                None,
                |best: Option<(&String, usize)>, (code, n)| match best {
                    Some((_, most)) if most >= n => best,
                    _ => Some((code, n)),
                },
            )
            .map(|(code, _)| code.clone())
    }

    /// Start and end (s) of each token: its frame, one frame long (NeMo's RNN-T
    /// timestamps).
    pub fn token_times(&self, tokens: &[Token]) -> Vec<(f64, f64)> {
        let frame = self.config.frame_samples() as f64 / f64::from(self.config.sample_rate);
        tokens
            .iter()
            .map(|t| {
                let start = f64::from(t.frame) * frame;
                (start, start + frame)
            })
            .collect()
    }
}

impl Transcriber for Nemotron {
    type Error = NemotronError;

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// See the module documentation. `language` is a code of [`ModelInfo::languages`] or a
    /// locale of the prompt dictionary (`de-DE`); `None` detects it. With `timestamps`, one
    /// segment per sentence or utterance; without, one segment for the whole audio.
    /// `max_tokens_per_segment` doesn't apply.
    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, NemotronError> {
        audio.require_sample_rate(self.config.sample_rate)?;
        if options.task == Task::Translate {
            return Err(NemotronError::TranslateUnsupported);
        }
        let requested = options.language.as_deref();
        let samples = audio.samples();
        let all = self.tokens(samples, requested)?;
        let tokens = self.text_tokens(&all);
        let segments = if options.timestamps {
            self.segments(&tokens, true).segments
        } else {
            let ids = tokens
                .iter()
                .map(|t| t.id)
                .filter(|id| !self.boundaries.contains(id))
                .collect();
            let duration = samples.len() as f64 / f64::from(self.config.sample_rate);
            transducer::whole(&self.vocab, ids, Duration::from_secs_f64(duration))
        };
        Ok(Transcript::from_segments(
            segments,
            self.language(requested, &all),
        ))
    }

    /// Transcribes `duration` of silence: the window functions an offline transcription of
    /// that length runs (Neural Engine functions slow down within seconds of idling, each on
    /// its own; decision `REC-0027`). [`Nemotron::stats`] still describes the last
    /// transcription.
    fn prepare(&mut self, duration: Duration) -> Result<(), NemotronError> {
        let samples = (duration.as_secs_f64() * f64::from(self.config.sample_rate)) as usize;
        let stats = self.stats;
        self.tokens(&vec![0.0; samples.max(1)], None)?;
        self.stats = stats;
        Ok(())
    }
}

impl StreamingTranscriber for Nemotron {
    type Stream<'a> = NemotronStream<'a>;

    /// A stream with the attention context whose chunk is closest to
    /// [`StreamOptions::latency`] ([`Config::stream_context`]; the model's default without
    /// one). Its windows' function loads on first use.
    fn stream(&mut self, options: &StreamOptions) -> Result<NemotronStream<'_>, NemotronError> {
        if options.transcribe.task == Task::Translate {
            return Err(NemotronError::TranslateUnsupported);
        }
        let requested = options.transcribe.language.clone();
        let chunk = self.config.stream_context(options.latency) + 1;
        let model = self
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = model.prompt(requested.as_deref())?;
        model.function(chunk, chunk)?;
        let session = model.session(Planner::stream(chunk), prompt)?;
        Ok(NemotronStream {
            nemotron: self,
            session,
            requested,
            buffer: Vec::new(),
            offset: 0,
            tags: Vec::new(),
            open: Vec::new(),
            committed: Vec::new(),
            tokens: 0,
        })
    }
}

/// A stream of a [`Nemotron`] model: windows of one attention chunk, encoded as their audio
/// arrives and decoded at once. RNN-T tokens are never revised, so a segment is committed
/// once its end is decided (an utterance end, or a sentence end followed by a new word); the
/// tokens after it are the tentative segment.
pub struct NemotronStream<'a> {
    nemotron: &'a mut Nemotron,
    session: Session,
    requested: Option<String>,
    /// Audio from global sample `offset` on (what the next windows read).
    buffer: Vec<f32>,
    offset: usize,
    /// Language tags so far.
    tags: Vec<Token>,
    /// Text tokens and utterance ends after the committed segments.
    open: Vec<Token>,
    committed: Vec<Segment>,
    tokens: usize,
}

impl std::fmt::Debug for NemotronStream<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NemotronStream")
            .field("model", &self.nemotron.info.name)
            .field("offset", &self.offset)
            .field("committed", &self.committed.len())
            .finish_non_exhaustive()
    }
}

impl NemotronStream<'_> {
    /// Encodes and decodes the windows whose audio has arrived (`ended`: all of them), and
    /// drops the audio no window reads any more.
    fn encode(&mut self, ended: bool) -> Result<(), NemotronError> {
        let nemotron = &mut *self.nemotron;
        let model = nemotron
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut new = Vec::new();
        model.run(
            &mut self.session,
            &self.buffer,
            self.offset,
            ended,
            &mut new,
        )?;
        let next = self.session.next_sample(&nemotron.config).max(0) as usize;
        let cut = next.saturating_sub(self.offset).min(self.buffer.len());
        self.buffer.drain(..cut);
        self.offset += cut;
        self.tokens += new.len();
        for (id, frame) in new {
            let token = Token { id, frame };
            if nemotron.tags.contains_key(&id) {
                self.tags.push(token);
            } else {
                self.open.push(token);
            }
        }
        Ok(())
    }

    /// Commits the open tokens' decided segments.
    fn update(&mut self, ended: bool) -> StreamUpdate {
        let split = self.nemotron.segments(&self.open, ended);
        self.open.drain(..split.consumed);
        self.committed.extend(split.segments.iter().cloned());
        let tentative = if self.open.is_empty() {
            Vec::new()
        } else {
            self.nemotron.segments(&self.open, true).segments
        };
        StreamUpdate {
            committed: split.segments,
            tentative,
            end_of_utterance: split.end_of_utterance,
            language: self
                .nemotron
                .language(self.requested.as_deref(), &self.tags),
        }
    }
}

impl TranscriptionStream for NemotronStream<'_> {
    type Error = NemotronError;

    fn push(&mut self, audio: Audio<'_>) -> Result<StreamUpdate, NemotronError> {
        audio.require_sample_rate(self.nemotron.config.sample_rate)?;
        self.buffer.extend_from_slice(audio.samples());
        self.encode(false)?;
        Ok(self.update(false))
    }

    fn finish(mut self) -> Result<Transcript, NemotronError> {
        self.encode(true)?;
        self.update(true);
        self.nemotron.stats = session_stats(&self.session, self.tokens);
        let language = self
            .nemotron
            .language(self.requested.as_deref(), &self.tags);
        Ok(Transcript::from_segments(self.committed, language))
    }
}

fn session_stats(session: &Session, tokens: usize) -> Stats {
    Stats {
        tokens,
        ..session.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        serde_json::from_value(serde_json::json!({
            "sample_rate": 16000, "hop_length": 160, "n_fft": 512, "subsampling": 8,
            "coreml_version": 2,
            "dims": {"n_mels": 128, "d_model": 1024, "n_layers": 24, "n_heads": 8, "ff_dim": 4096,
                "conv_kernel": 9, "subsampling_channels": 256, "pred_hidden": 640, "pred_layers": 2,
                "joint_hidden": 640, "vocab_size": 13087, "num_prompts": 128, "prompt_hidden": 2048},
            "blank": 13087, "max_symbols": 10, "decoder_frames": 8, "attention_context": [56, 13], "mel_cache": 9,
            "lead": 16, "drop": 2, "windows": [98, 196, 392], "streams": [0, 3, 6, 13], "stream_default": 3,
            "prompts": {"en": 0, "auto": 101}, "language_tags": {"4": "en"}, "eou": null, "eob": null,
            "languages": ["en"], "punctuation": ["."]
        }))
        .unwrap()
    }

    #[test]
    fn windows_add_up_to_nemos_encoded_length() {
        // The Python decoder's tests check the same lengths.
        let c = config();
        for samples in [
            160, 320, 1279, 1280, 16_000, 112_000, 176_000, 125_600, 501_760, 501_920, 991_234,
        ] {
            let plan = c.windows(samples);
            assert_eq!(
                plan.iter().map(|w| w.valid).sum::<usize>(),
                subsampled(samples / 160),
                "{samples}"
            );
            assert_eq!((plan[0].start, plan[0].lead, plan[0].frame), (-16, 16, 0));
            let mut position = 8 * plan[0].size as isize - 7;
            let mut frame = plan[0].valid;
            for w in &plan[1..] {
                assert_eq!(
                    (w.lead, w.start, w.frame, w.chunk),
                    (0, position - 9, frame, 14)
                );
                assert_eq!(w.cached, 56);
                position += 8 * w.size as isize;
                frame += w.valid;
            }
            assert!(plan[..plan.len() - 1].iter().all(|w| w.valid == w.size));
        }
        assert!(c.windows(159).is_empty());
        // 62 s: two windows of 392 frames, as in the Python twin's reference.
        let plan = c.windows(989_120);
        assert_eq!(plan.iter().map(|w| w.size).collect::<Vec<_>>(), [392, 392]);
    }

    #[test]
    fn stream_windows_add_up_to_nemos_encoded_length() {
        let c = config();
        let mut seed = 7u64;
        let mut random = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for chunk in [1, 2, 4, 7, 14] {
            for _ in 0..50 {
                let samples = random(200_000);
                let mut planner = Planner::stream(chunk);
                let (mut plan, mut received) = (Vec::new(), 0);
                while received < samples {
                    received = samples.min(received + 1 + random(5000));
                    while let Some(w) = planner.next(&c, received, false) {
                        // Encoded once the last STFT window of its slice has arrived, whole.
                        assert!(w.sample_end(&c) <= received as isize && w.valid == w.size);
                        assert!(planner.next_sample(&c) >= w.sample_start(&c));
                        plan.push(w);
                    }
                }
                plan.extend(std::iter::from_fn(|| planner.next(&c, samples, true)));
                let mel = samples / 160;
                let total = if mel > 0 { subsampled(mel) } else { 0 };
                assert_eq!(plan.iter().map(|w| w.valid).sum::<usize>(), total);
                let mut frame = 0;
                for w in &plan {
                    assert!(w.valid > 0 && w.frame == frame && w.start % 8 == 0);
                    assert_eq!(
                        (w.lead, w.cached),
                        ((-w.start).max(0) as usize, frame.min(56))
                    );
                    frame += w.valid;
                }
            }
        }
    }

    #[test]
    fn restarts_resume_at_a_frame_with_empty_caches() {
        let c = config();
        let samples = 1_000_000; // 782 encoder frames
        let mut planner = Planner::offline(&c);
        let first = planner.next(&c, samples, true).unwrap();
        assert_eq!((first.size, first.frame), (392, 0));
        // An utterance end in the window's third chunk: the next window starts after it.
        planner.restart(&c, 42);
        let next = planner.next(&c, samples, true).unwrap();
        assert_eq!((next.frame, next.cached, next.start), (42, 0, 8 * 42 - 16));
        let after = planner.next(&c, samples, true).unwrap();
        assert_eq!((after.frame, after.cached), (42 + next.valid, 56));
        // Without the restart the windows are the offline plan's.
        assert_eq!(c.windows(samples)[1].frame, 392);
    }

    #[test]
    fn stream_context_is_the_closest_chunk() {
        let c = config();
        assert_eq!(c.stream_context(None), 3);
        let contexts: Vec<usize> = [0, 80, 200, 330, 500, 900, 5000]
            .into_iter()
            .map(|ms| c.stream_context(Some(Duration::from_millis(ms))))
            .collect();
        // 200 ms is as close to 80 as to 320 ms: the shorter.
        assert_eq!(contexts, [0, 0, 0, 3, 6, 13, 13]);
    }

    #[test]
    fn window_audio_slices() {
        let c = config();
        let w = c.windows(16_000)[0];
        let audio: Vec<f32> = (1..=16_000).map(|x| x as f32).collect();
        let sliced = w.audio(&audio, 0, &c);
        assert_eq!(sliced.len(), c.audio_samples(w.size));
        let first = (-w.sample_start(&c)) as usize;
        assert_eq!(first, 160 * 16 + 257);
        assert!(sliced[..first].iter().all(|&x| x == 0.0));
        assert_eq!((sliced[first], sliced[first + 15_999]), (1.0, 16_000.0));
        assert!(sliced[first + 16_000..].iter().all(|&x| x == 0.0));
        assert_eq!(w.end(16_000, &c), (first + 16_000) as isize);
        // A buffer that starts later (a stream's) slices the same samples.
        assert_eq!(
            w.audio(&audio[100..], 100, &c)[first + 100..],
            sliced[first + 100..]
        );
    }

    #[test]
    fn utterance_ends_close_segments_and_are_not_text() {
        let vocab = Vocab::parse("<unk>\n▁a\nb\n.\n<EOU>\n<EOB>\n").unwrap();
        let times: Vec<(f64, f64)> = (0..8)
            .map(|k| (k as f64 * 0.08, (k + 1) as f64 * 0.08))
            .collect();
        // "a b <EOU> a . <EOB> b .": an utterance, a backchannel, an open sentence.
        let ids = [1, 2, 4, 1, 3, 5, 2, 3];
        let split = transducer::split(&vocab, &ids, &times, &[4, 5], Some(4), false);
        let segments: Vec<(&str, &[u32])> = split
            .segments
            .iter()
            .map(|s| (s.text.as_str(), s.tokens.as_slice()))
            .collect();
        assert_eq!(segments, [("ab", &[1, 2][..]), ("a.", &[1, 3][..])]);
        assert_eq!(split.segments[1].start, Duration::from_secs_f64(0.24));
        assert_eq!((split.consumed, split.end_of_utterance), (6, true));
        // The last sentence end is undecided until the next token or the end of the audio.
        let open = transducer::split(&vocab, &ids[6..], &times[6..], &[4, 5], Some(4), false);
        assert_eq!(open, Split::default());
        let ended = transducer::split(&vocab, &ids[6..], &times[6..], &[4, 5], Some(4), true);
        assert_eq!((ended.segments[0].text.as_str(), ended.consumed), ("b.", 2));
    }
}
