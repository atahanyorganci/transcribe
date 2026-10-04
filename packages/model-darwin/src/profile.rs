//! Per-step timings of the models' pipelines: input preparation, each Core ML prediction,
//! output extraction, state hand-overs and the host's decoding work, as named spans summed
//! on the calling thread while profiling is on ([`start`], [`finish`]). Off, a span costs a
//! thread-local check.
//!
//! Span names are `<stage>.<step>`, e.g. `encoder.predict`, `decoder.output`; nested spans
//! are counted in their parents too.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    time::{Duration, Instant},
};

thread_local! {
    static SPANS: RefCell<Option<BTreeMap<&'static str, Span>>> = const { RefCell::new(None) };
}

/// The total time and count of one span name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub total: Duration,
    pub count: u64,
}

/// Starts recording spans on this thread (clearing earlier ones).
pub fn start() {
    SPANS.with(|spans| *spans.borrow_mut() = Some(BTreeMap::new()));
}

/// Stops recording on this thread and returns the spans by name.
pub fn finish() -> BTreeMap<&'static str, Span> {
    SPANS.with(|spans| spans.borrow_mut().take().unwrap_or_default())
}

/// Runs `f`, adding its time to span `name` if this thread is recording.
pub(crate) fn span<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    let recording = SPANS.with(|spans| spans.borrow().is_some());
    if !recording {
        return f();
    }
    let start = Instant::now();
    let out = f();
    let elapsed = start.elapsed();
    SPANS.with(|spans| {
        if let Some(spans) = spans.borrow_mut().as_mut() {
            let span = spans.entry(name).or_default();
            span.total += elapsed;
            span.count += 1;
        }
    });
    out
}

/// A span from [`guard`] to the guard's drop.
pub(crate) struct Guard {
    name: &'static str,
    start: Option<Instant>,
}

/// Starts span `name`, which ends when the guard drops.
pub(crate) fn guard(name: &'static str) -> Guard {
    let recording = SPANS.with(|spans| spans.borrow().is_some());
    Guard {
        name,
        start: recording.then(Instant::now),
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        let elapsed = start.elapsed();
        SPANS.with(|spans| {
            if let Some(spans) = spans.borrow_mut().as_mut() {
                let span = spans.entry(self.name).or_default();
                span.total += elapsed;
                span.count += 1;
            }
        });
    }
}
