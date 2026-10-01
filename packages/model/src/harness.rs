//! Benchmark protocol shared by every [`Engine`] (mirrors `python/bench_common.py`).
//!
//! 1. *cold*: engine construction (`load_ms`), first encoder call, first decoder step;
//! 2. correctness gate: encoder max|Δ| vs the fixture and the exact greedy transcript;
//! 3. workloads `encoder`, `decoder_step`, `decode` (argmax fed back without host reads,
//!    one sync at the end) and `transcribe` (encoder + host-driven greedy loop until EOT).
//!
//! Every timed iteration ends with [`Engine::sync`].

use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    engine::{self, Engine, EngineInfo},
    fixtures::Fixture,
    stats::{ErrorStats, Timing},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Workload {
    Encoder,
    DecoderStep,
    Decode,
    Transcribe,
}

impl Workload {
    pub const ALL: [Self; 4] = [
        Self::Encoder,
        Self::DecoderStep,
        Self::Decode,
        Self::Transcribe,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::DecoderStep => "decoder_step",
            Self::Decode => "decode",
            Self::Transcribe => "transcribe",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub workloads: Vec<Workload>,
    pub warmup: usize,
    pub iters: usize,
    pub max_seconds: f64,
    pub decode_tokens: usize,
    /// Label of the build configuration.
    pub variant: String,
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

/// Runs `f` `warmup` times, then times it until `iters` samples or `max_seconds` elapse
/// (at least 3 samples).
fn measure(options: &Options, mut f: impl FnMut() -> anyhow::Result<()>) -> anyhow::Result<Timing> {
    for _ in 0..options.warmup {
        f()?;
    }
    let budget = Duration::from_secs_f64(options.max_seconds);
    let start = Instant::now();
    let mut samples = Vec::with_capacity(options.iters);
    while samples.len() < options.iters && (samples.len() < 3 || start.elapsed() < budget) {
        let t = Instant::now();
        f()?;
        samples.push(ms(t.elapsed()));
    }
    Ok(Timing::from_ms(samples))
}

fn merge(target: &mut Value, extra: Value) {
    if let (Value::Object(target), Value::Object(extra)) = (target, extra) {
        target.extend(extra);
    }
}

/// Benchmarks the engine built by `load`; returns JSON records (one per workload + `cold`).
pub fn bench<E: Engine>(
    load: impl FnOnce() -> anyhow::Result<E>,
    fixture: &Fixture,
    options: &Options,
) -> anyhow::Result<Vec<Value>> {
    let special = &fixture.meta.special;
    let mel = fixture.mel.data.as_slice();

    let t = Instant::now();
    let mut e = load()?;
    e.sync()?;
    let load_ms = ms(t.elapsed());
    let info: EngineInfo = e.info();

    let t = Instant::now();
    let cross = e.encode(mel)?;
    e.sync()?;
    let first_encoder_ms = ms(t.elapsed());
    let t = Instant::now();
    let token = e.token(u32::try_from(special.prompt[0])?)?;
    let cache = e.empty_cache()?;
    let first = e.step(&token, 0, cache, &cross)?;
    e.sync()?;
    let first_step_ms = ms(t.elapsed());
    drop(first);

    // Correctness gate: results only count if this run reproduces the reference.
    let (k, v) = e.cross_to_host(&cross)?;
    let encoder_err = ErrorStats::compare(&k, &fixture.cross_k.data)
        .merge(ErrorStats::compare(&v, &fixture.cross_v.data));
    let generated = engine::transcribe(&mut e, &cross, special, 128)?;
    let transcript_matches = generated == fixture.generated;
    // Half precision cannot match f32 references to 1e-2; it must still transcribe exactly.
    let tolerance = if info.dtype == "f16" { 0.5 } else { 1e-2 };
    let valid = encoder_err.max_abs <= tolerance && transcript_matches;

    let mut base = serde_json::to_value(&info)?;
    merge(
        &mut base,
        json!({
            "variant": options.variant,
            "batch": 1,
            "valid": valid,
            "encoder_max_abs": encoder_err.max_abs,
            "transcript_matches": transcript_matches,
        }),
    );
    let record = |workload: &str, extra: Value| {
        let mut value = base.clone();
        value["workload"] = json!(workload);
        merge(&mut value, extra);
        value
    };
    let mut records = vec![record(
        "cold",
        json!({ "cold": { "load_ms": load_ms, "first_encoder_ms": first_encoder_ms, "first_step_ms": first_step_ms } }),
    )];
    if !valid {
        eprintln!(
            "{}: INVALID (encoder max|Δ| {:.2e}, transcript {})",
            info.config,
            encoder_err.max_abs,
            if transcript_matches { "ok" } else { "MISMATCH" }
        );
    }

    for &workload in &options.workloads {
        let (timing, tokens) = match workload {
            Workload::Encoder => (
                measure(options, || {
                    let out = e.encode(mel)?;
                    e.sync()?;
                    drop(out);
                    Ok(())
                })?,
                None,
            ),
            Workload::DecoderStep => {
                // Chain the cache like a real decoding loop; the graph is static, so the
                // position does not change the amount of work.
                let (_, cache) = engine::prefill(&mut e, &special.prompt, &cross)?;
                let mut cache = Some(cache);
                let token = e.token(u32::try_from(special.prompt[0])?)?;
                let mut offset = special.prompt.len();
                (
                    measure(options, || {
                        let (logits, next) =
                            e.step(&token, offset, cache.take().unwrap(), &cross)?;
                        e.sync()?;
                        drop(logits);
                        cache = Some(next);
                        offset = special.prompt.len() + (offset + 1) % 256;
                        Ok(())
                    })?,
                    Some(1),
                )
            }
            Workload::Decode => (
                measure(options, || {
                    let tokens = engine::decode_fixed(
                        &mut e,
                        &cross,
                        &special.prompt,
                        options.decode_tokens,
                    )?;
                    e.sync()?;
                    drop(tokens);
                    Ok(())
                })?,
                Some(options.decode_tokens),
            ),
            Workload::Transcribe => (
                measure(options, || {
                    let cross = e.encode(mel)?;
                    let tokens = engine::transcribe(&mut e, &cross, special, 128)?;
                    // Invalid engines are still timed (and flagged); valid ones must stay valid.
                    anyhow::ensure!(
                        !valid || tokens == fixture.generated,
                        "transcript changed between runs"
                    );
                    Ok(())
                })?,
                Some(fixture.generated.len()),
            ),
        };
        eprintln!(
            "{:<34} {:<13} median {:>9.3} ms  p10 {:>9.3}  p90 {:>9.3}  (n={}){}",
            info.config,
            workload.name(),
            timing.median,
            timing.p10,
            timing.p90,
            timing.n,
            if valid { "" } else { "  INVALID" },
        );
        records.push(record(
            workload.name(),
            json!({ "timing_ms": timing, "tokens": tokens, "warmup": options.warmup }),
        ));
    }
    Ok(records)
}
