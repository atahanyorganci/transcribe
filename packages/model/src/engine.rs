//! The runtime-independent interface to a Whisper model.
//!
//! Whisper is exported as two graphs with static shapes (see `python/whisper_static.py`):
//! an encoder (mel → per-layer cross-attention K/V) and a single decoder step with a
//! preallocated self-attention cache. An [`Engine`] runs those two graphs on some runtime
//! (Burn, ONNX Runtime, libtorch, MLX, Core ML, ...) and exposes the few primitives needed
//! to drive them. Everything above that — prompting, greedy decoding, benchmarking — is
//! written once, generically, in this module and [`crate::harness`].
//!
//! Associated types let each runtime keep data wherever it wants (host memory, Metal
//! buffers, lazy graphs) and only cross to the host where the algorithm needs it.

use serde::Serialize;

use crate::fixtures::{Dims, Special};

/// Describes a configured engine for reports.
#[derive(Clone, Debug, Serialize)]
pub struct EngineInfo {
    /// Export route / runtime family, e.g. `ort`, `libtorch`, `mlx`, `burn`.
    pub framework: String,
    /// Unique configuration label, e.g. `ort-coreml-all`.
    pub config: String,
    /// Where the work runs: `cpu`, `gpu` or `ane` (Core ML with the Neural Engine allowed).
    pub device: String,
    /// Runtime/backend description (library versions, providers, ...).
    pub backend: String,
    /// Compute precision of the weights/arithmetic: `f32` or `f16`.
    pub dtype: String,
    /// Artifact(s) the engine loaded.
    pub artifact: String,
}

pub trait Engine {
    /// Encoder output: cross-attention keys and values for every decoder layer.
    type Cross;
    /// Decoder state: the self-attention KV cache.
    type Cache;
    /// `[1, 1, n_vocab]` logits of one decoder step.
    type Logits;
    /// A `[1, 1]` token id in the runtime's input format (may stay on the device).
    type Token;

    fn info(&self) -> EngineInfo;

    /// Runs the encoder on a `[1, n_mels, 3000]` log-mel spectrogram (row-major).
    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross>;

    /// A zeroed self-attention cache.
    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache>;

    /// Uploads a token id.
    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token>;

    /// One decoder step for `token` at position `offset`.
    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)>;

    /// Greedy next token, kept in the runtime (no host synchronization if it can avoid it).
    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token>;

    /// Reads a token back to the host (synchronizes with the device).
    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32>;

    /// Hint that `token` is complete and may be scheduled now (e.g. MLX `async_eval`).
    fn submit(&mut self, _token: &Self::Token) -> anyhow::Result<()> {
        Ok(())
    }

    /// Blocks until all submitted work has finished.
    fn sync(&mut self) -> anyhow::Result<()>;

    /// Copies the encoder output to the host as `(k, v)`, for verification.
    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)>;
}

/// Feeds `prompt` into an empty cache; returns the logits of the last prompt token.
pub fn prefill<E: Engine>(
    engine: &mut E,
    prompt: &[i64],
    cross: &E::Cross,
) -> anyhow::Result<(E::Logits, E::Cache)> {
    let mut cache = engine.empty_cache()?;
    let mut logits = None;
    for (offset, &id) in prompt.iter().enumerate() {
        let token = engine.token(u32::try_from(id)?)?;
        let (l, c) = engine.step(&token, offset, cache, cross)?;
        logits = Some(l);
        cache = c;
    }
    Ok((
        logits.ok_or_else(|| anyhow::anyhow!("empty prompt"))?,
        cache,
    ))
}

/// Greedy decoding until EOT, reading every token back to the host.
pub fn transcribe<E: Engine>(
    engine: &mut E,
    cross: &E::Cross,
    special: &Special,
    max_tokens: usize,
) -> anyhow::Result<Vec<i64>> {
    let (mut logits, mut cache) = prefill(engine, &special.prompt, cross)?;
    let mut generated = Vec::new();
    let mut offset = special.prompt.len();
    while generated.len() < max_tokens {
        let token = engine.argmax(&logits)?;
        let id = engine.read_token(&token)?;
        if i64::from(id) == special.eot {
            break;
        }
        generated.push(i64::from(id));
        (logits, cache) = engine.step(&token, offset, cache, cross)?;
        offset += 1;
    }
    Ok(generated)
}

/// Decodes exactly `n_tokens` greedy tokens, feeding the argmax back without reading it on
/// the host. Returns the (possibly still pending) tokens; call [`Engine::sync`] to wait.
pub fn decode_fixed<E: Engine>(
    engine: &mut E,
    cross: &E::Cross,
    prompt: &[i64],
    n_tokens: usize,
) -> anyhow::Result<Vec<E::Token>> {
    let (logits, mut cache) = prefill(engine, prompt, cross)?;
    let mut tokens = vec![engine.argmax(&logits)?];
    for i in 1..n_tokens {
        let (logits, c) = engine.step(&tokens[i - 1], prompt.len() + i - 1, cache, cross)?;
        cache = c;
        let token = engine.argmax(&logits)?;
        engine.submit(&token)?;
        tokens.push(token);
    }
    Ok(tokens)
}

/// Index of the largest value (first on ties, like `torch.argmax`); for host-side engines.
pub fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// Shapes shared by all engines.
pub fn mel_shape(dims: &Dims) -> [usize; 3] {
    [1, dims.n_mels, 3000]
}

pub fn cache_shape(dims: &Dims) -> [usize; 4] {
    [dims.n_text_layer, 1, dims.n_text_ctx, dims.n_text_state]
}

pub fn cross_shape(dims: &Dims) -> [usize; 4] {
    [dims.n_text_layer, 1, dims.n_audio_ctx, dims.n_text_state]
}
