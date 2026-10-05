//! Types shared by the models of this crate.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use crate::package::Package;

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

/// Decoder steps longer than this leave the CPU too little to do between Neural Engine
/// calls for a [`Boost`] to pay off: Whisper large-v3's 15.7 ms steps gained 0.4 % from it
/// for 46 % more energy per clip, large-v3-turbo's 2.8 ms steps 4.6 % (decision
/// `DARWIN-0003`).
pub(crate) const BOOST_STEP_LIMIT: Duration = Duration::from_millis(8);

/// The fastest mean decoder step per window so far (models whose decoder runs on the
/// Neural Engine), to skip a [`Boost`] when steps are long.
#[derive(Debug, Default)]
pub(crate) struct StepTimes(Option<Duration>);

impl StepTimes {
    /// Records a window's or chunk's decoder calls.
    pub(crate) fn record(&mut self, stats: &Stats) {
        if stats.decoder_calls == 0 {
            return;
        }
        let step = stats.decoder / stats.decoder_calls as u32;
        self.0 = Some(self.0.map_or(step, |fastest| fastest.min(step)));
    }

    /// Whether a boost pays off: steps not yet timed, or at most [`BOOST_STEP_LIMIT`].
    pub(crate) fn boost(&self) -> bool {
        self.0.is_none_or(|step| step <= BOOST_STEP_LIMIT)
    }
}

/// Bytes of Neural Engine programs Core ML's compile cache keeps per executable: a
/// program lost its entries once ~3 GB of other models had been compiled (lesson
/// `REC-L-0004`).
pub(crate) const COMPILE_CACHE_BUDGET: u64 = 3 << 30;

/// Whether a model keeps one input length loaded and loads the others when needed
/// (decision `DARWIN-0004`): only if all the package's Neural Engine functions fit Core
/// ML's compile cache together (each model's files times its functions), so a length
/// dropped after the warm-up loads again from the cache (0.2–0.3 s) instead of compiling
/// again (Cohere Transcribe, 4.5 GiB: 46 s).
pub(crate) fn lengths_on_demand(package: &Package) -> bool {
    let bytes: u64 = package
        .manifest()
        .models
        .values()
        .filter(|m| m.compute_units == "ane")
        .map(|m| m.files.iter().map(|f| f.bytes).sum::<u64>() * m.functions.len().max(1) as u64)
        .sum();
    bytes <= COMPILE_CACHE_BUDGET
}

/// Which input lengths a model keeps loaded (decision `DARWIN-0005`): at most `limit`, the
/// most recently used. Every loaded length holds its own Neural Engine copy of the weights
/// and its own output buffers, so a model that used all its lengths within seconds held
/// them all (Parakeet v3 1.9 GiB, Whisper large-v3 3 GiB).
#[derive(Debug)]
pub(crate) struct Residency {
    limit: usize,
    /// Loaded lengths (indices), the most recently used last.
    recent: Vec<usize>,
}

impl Residency {
    /// At most `limit` lengths (at least one).
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            recent: Vec::new(),
        }
    }

    /// Every length stays loaded once loaded.
    pub(crate) fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    /// Records that length `k` is about to be used and returns the lengths to unload first,
    /// the least recently used beyond the limit (never `k`).
    pub(crate) fn touch(&mut self, k: usize) -> Vec<usize> {
        self.recent.retain(|&j| j != k);
        let excess = (self.recent.len() + 1).saturating_sub(self.limit);
        let evict: Vec<usize> = self.recent.drain(..excess).collect();
        self.recent.push(k);
        evict
    }
}

/// The models of one input length, loaded when first needed (decision `DARWIN-0004`): on
/// the Neural Engine every function of a multifunction model holds its own copy of the
/// weights, so loading every length at once multiplies a model's memory.
pub(crate) struct OnDemand<T>(Option<T>);

impl<T> Default for OnDemand<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> OnDemand<T> {
    /// The models, loaded with `load` if they aren't.
    pub(crate) fn load<E>(&mut self, load: impl FnOnce() -> Result<T, E>) -> Result<&mut T, E> {
        if self.0.is_none() {
            self.0 = Some(load()?);
        }
        Ok(self.0.as_mut().expect("loaded above"))
    }

    /// The models if they are loaded.
    pub(crate) fn loaded(&self) -> Option<&T> {
        self.0.as_ref()
    }

    /// Drops the models (Core ML frees their memory).
    pub(crate) fn unload(&mut self) {
        self.0 = None;
    }
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    /// vDSP: the largest of `n` values (stride `stride`) and its index (in elements × stride).
    fn vDSP_maxvi(a: *const f32, stride: isize, max: *mut f32, index: *mut usize, n: usize);
}

/// Index of the first highest of `values` (0 if empty), vectorized (vDSP). NaNs aren't
/// expected (logits).
pub(crate) fn argmax(values: &[f32]) -> usize {
    if values.is_empty() {
        return 0;
    }
    let (mut max, mut index) = (0f32, 0usize);
    // SAFETY: `values` holds `values.len()` elements with stride 1.
    unsafe { vDSP_maxvi(values.as_ptr(), 1, &mut max, &mut index, values.len()) };
    index
}

#[cfg(test)]
mod tests {
    #[test]
    fn residency_keeps_the_most_recent_lengths() {
        let mut one = super::Residency::new(1);
        assert_eq!(one.touch(3), Vec::<usize>::new());
        assert_eq!(one.touch(3), Vec::<usize>::new());
        assert_eq!(one.touch(0), vec![3]);
        let mut two = super::Residency::new(2);
        assert!(two.touch(0).is_empty() && two.touch(1).is_empty());
        assert_eq!(two.touch(0), Vec::<usize>::new());
        assert_eq!(two.touch(2), vec![1]);
        let mut all = super::Residency::unlimited();
        assert!((0..4).all(|k| all.touch(k).is_empty()));
    }

    use super::*;

    #[test]
    fn argmax_takes_the_first_of_equal_maxima() {
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[1.0]), 0);
        assert_eq!(argmax(&[1.0, 3.0, 2.0, 3.0]), 1);
        assert_eq!(argmax(&[-5.0, -1.0, -1.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        // Long inputs (vectorized blocks): ties in different lanes and blocks.
        let mut v = vec![0f32; 8199];
        v[4097] = 7.0;
        v[17] = 7.0;
        v[8000] = 7.0;
        assert_eq!(argmax(&v), 17);
        for k in [0, 1, 3, 4, 5, 15, 16, 31, 8198] {
            let mut v = vec![-1f32; 8199];
            v[k] = 2.0;
            v[8198] = 2.0;
            assert_eq!(argmax(&v), k, "{k}");
        }
    }
}
