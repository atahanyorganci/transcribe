//! Reference inputs/outputs written by `python/make_fixtures.py`.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

/// Default fixture stem for the model this crate was built for.
pub fn default_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("artifacts/fixtures")
        .join(env!("WHISPER_MODEL"))
        .join("jfk")
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Dims {
    pub n_mels: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_vocab: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Special {
    pub sot: i64,
    pub eot: i64,
    pub no_timestamps: i64,
    pub prompt: Vec<i64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Meta {
    pub model: String,
    pub clip: String,
    pub dims: Dims,
    pub special: Special,
    pub text: String,
    pub n_steps: usize,
}

/// A dense f32 array in row-major order.
#[derive(Clone, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Fixture {
    pub meta: Meta,
    /// `[1, n_mels, 3000]`
    pub mel: Array,
    /// `[n_text_layer, 1, n_audio_ctx, n_text_state]`
    pub cross_k: Array,
    pub cross_v: Array,
    /// `[n_steps, n_vocab]` logits for each decoder step (prompt + generated).
    pub step_logits: Array,
    /// Tokens fed at each step (prompt + generated).
    pub tokens: Vec<i64>,
    /// Greedy tokens, excluding prompt and EOT.
    pub generated: Vec<i64>,
}

impl Fixture {
    /// Loads `<stem>.json` and `<stem>.safetensors`.
    pub fn load(stem: &Path) -> anyhow::Result<Self> {
        let json = stem.with_extension("json");
        let meta: Meta = serde_json::from_slice(
            &std::fs::read(&json).with_context(|| format!("reading {}", json.display()))?,
        )?;
        let st = stem.with_extension("safetensors");
        let bytes = std::fs::read(&st).with_context(|| {
            format!(
                "reading {}; run `uv run make_fixtures.py` in packages/model/python",
                st.display()
            )
        })?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        Ok(Self {
            meta,
            mel: f32_array(&tensors, "mel")?,
            cross_k: f32_array(&tensors, "cross_k")?,
            cross_v: f32_array(&tensors, "cross_v")?,
            step_logits: f32_array(&tensors, "step_logits")?,
            tokens: i64_vec(&tensors, "tokens")?,
            generated: i64_vec(&tensors, "generated")?,
        })
    }
}

fn f32_array(tensors: &SafeTensors<'_>, name: &str) -> anyhow::Result<Array> {
    let view = tensors.tensor(name)?;
    if view.dtype() != Dtype::F32 {
        bail!("{name}: expected f32, found {:?}", view.dtype());
    }
    let data = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    Ok(Array {
        shape: view.shape().to_vec(),
        data,
    })
}

fn i64_vec(tensors: &SafeTensors<'_>, name: &str) -> anyhow::Result<Vec<i64>> {
    let view = tensors.tensor(name)?;
    if view.dtype() != Dtype::I64 {
        bail!("{name}: expected i64, found {:?}", view.dtype());
    }
    Ok(view
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| i64::from_le_bytes(b))
        .collect())
}
