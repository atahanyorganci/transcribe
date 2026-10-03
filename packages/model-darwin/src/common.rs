//! Types shared by the models of this crate.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Where the time of the last [`transcribe_core::Transcriber::transcribe`] call went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Encoder calls: Whisper's windows, Parakeet's chunks.
    pub windows: usize,
    /// Front-end time (audio to features), all windows.
    pub frontend: Duration,
    /// Encoder time (features to encoder output, handed to the decoder), all windows.
    pub encode: Duration,
    /// Decoding time (language detection, prompts, token steps), all windows.
    pub decode: Duration,
    /// Decoder predictions (prompt steps and language detection included).
    pub decoder_calls: usize,
    /// Time spent in decoder predictions, part of `decode`; the rest of `decode` is the
    /// host's work between them.
    pub decoder: Duration,
    /// Generated tokens (without prompts and end-of-text).
    pub tokens: usize,
}

impl Stats {
    /// Adds `other`'s counts and times.
    pub fn add(&mut self, other: &Stats) {
        self.windows += other.windows;
        self.frontend += other.frontend;
        self.encode += other.encode;
        self.decode += other.decode;
        self.decoder_calls += other.decoder_calls;
        self.decoder += other.decoder;
        self.tokens += other.tokens;
    }

    /// Runs one decoder prediction `f`, counting it and its time.
    pub(crate) fn decoder_call<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.decoder += start.elapsed();
        self.decoder_calls += 1;
        out
    }
}

/// How long before the transcribing thread's own work the CPU must be busy for its clocks
/// to be up: 20 ms of load didn't raise them, 100 ms did (lesson `REC-L-0005`).
pub(crate) const BOOST_LEAD: Duration = Duration::from_millis(80);

/// Keeps one CPU core busy from [`Boost::start`] (after its delay) until it's dropped. The
/// CPU clocks down within a tenth of a second of idling and takes tens of milliseconds of
/// load to clock up again (lesson `REC-L-0005`); while the transcribing thread waits for
/// the Neural Engine it is idle, so its own work between calls would run at low clocks. The
/// busy core keeps them up (decision `DARWIN-0003`).
pub(crate) struct Boost {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Boost {
    /// Starts the busy core after `delay` if `enabled`; a disabled boost does nothing. Pass
    /// [`encoder_delay`] of the coming encoder call, so the core isn't busy for the whole
    /// of a long one.
    pub(crate) fn start(enabled: bool, delay: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = enabled
            .then(|| {
                std::thread::Builder::new()
                    .name("transcribe-boost".into())
                    .spawn(move || {
                        let start = Instant::now();
                        while let Some(left) = delay.checked_sub(start.elapsed()) {
                            if flag.load(Ordering::Relaxed) || left.is_zero() {
                                break;
                            }
                            std::thread::park_timeout(left);
                        }
                        let mut x = 0u64;
                        while !flag.load(Ordering::Relaxed) {
                            // Arithmetic, not a spin-loop hint: the core must look busy.
                            for _ in 0..64 {
                                x = std::hint::black_box(
                                    x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1),
                                );
                            }
                        }
                    })
                    .ok()
            })
            .flatten();
        Self { stop, thread }
    }
}

impl Drop for Boost {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

/// The fastest time of each encoder (bucket, window size) so far, for delaying a [`Boost`]
/// until [`BOOST_LEAD`] before an encoder call is likely to end.
#[derive(Debug, Default)]
pub(crate) struct EncoderTimes(std::collections::HashMap<usize, Duration>);

impl EncoderTimes {
    pub(crate) fn record(&mut self, key: usize, time: Duration) {
        let entry = self.0.entry(key).or_insert(time);
        *entry = (*entry).min(time);
    }

    pub(crate) fn forget(&mut self, key: usize) {
        self.0.remove(&key);
    }

    /// When to start a boost before an encoder call of `key`: its fastest time less
    /// [`BOOST_LEAD`]; at once if it hasn't run.
    pub(crate) fn delay(&self, key: usize) -> Duration {
        self.0
            .get(&key)
            .map_or(Duration::ZERO, |time| time.saturating_sub(BOOST_LEAD))
    }
}
