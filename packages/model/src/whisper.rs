//! Whisper inference on top of the generated encoder / decoder-step graphs.

use std::path::{Path, PathBuf};

use burn::{
    prelude::*,
    tensor::{DType, TensorData},
};

use crate::{
    fixtures::{Array, Dims, Special},
    generated::{decoder_step, encoder},
};

/// Integer type of the graph's index inputs (`tokens`, `offset`).
pub const INDEX_DTYPE: DType = DType::I32;

/// Paths to the Burnpack weights produced by `burn-onnx` at build time.
#[derive(Clone, Debug)]
pub struct Weights {
    pub encoder: PathBuf,
    pub decoder_step: PathBuf,
}

impl Default for Weights {
    fn default() -> Self {
        let dir = Path::new(env!("OUT_DIR")).join("model");
        Self {
            encoder: dir.join("encoder.bpk"),
            decoder_step: dir.join("decoder_step.bpk"),
        }
    }
}

/// Per-layer cross-attention keys and values, `[n_text_layer, B, n_audio_ctx, D]`.
#[derive(Clone, Debug)]
pub struct CrossKv<B: Backend> {
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
}

/// Preallocated self-attention cache, `[n_text_layer, B, n_text_ctx, D]`.
#[derive(Clone, Debug)]
pub struct SelfKv<B: Backend> {
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
}

#[derive(Debug)]
pub struct Whisper<B: Backend> {
    pub encoder: encoder::Model<B>,
    pub decoder: decoder_step::Model<B>,
    pub dims: Dims,
    pub device: B::Device,
}

impl<B: Backend> Whisper<B> {
    pub fn load(weights: &Weights, dims: Dims, device: &B::Device) -> Self {
        Self {
            encoder: encoder::Model::from_file(&weights.encoder, device),
            decoder: decoder_step::Model::from_file(&weights.decoder_step, device),
            dims,
            device: device.clone(),
        }
    }

    pub fn tensor<const D: usize>(&self, array: &Array) -> Tensor<B, D> {
        let data = TensorData::new(array.data.clone(), array.shape.clone());
        Tensor::from_data(data, (&self.device, DType::F32))
    }

    /// `[B, 1]` tokens; the graphs use int32 indices (see `python/whisper_static.py`).
    pub fn tokens(&self, tokens: &[i64]) -> Tensor<B, 2, Int> {
        let shape = [tokens.len(), 1];
        let tokens: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).expect("token id"))
            .collect();
        let data = TensorData::new(tokens, shape);
        Tensor::from_data(data, (&self.device, INDEX_DTYPE))
    }

    fn offset(&self, offset: usize) -> Tensor<B, 1, Int> {
        let offset = i32::try_from(offset).expect("offset");
        Tensor::from_data(TensorData::from([offset]), (&self.device, INDEX_DTYPE))
    }

    pub fn encode(&self, mel: Tensor<B, 3>) -> CrossKv<B> {
        let (k, v) = self.encoder.forward(mel);
        CrossKv { k, v }
    }

    pub fn empty_cache(&self, batch: usize) -> SelfKv<B> {
        let d = &self.dims;
        let shape = [d.n_text_layer, batch, d.n_text_ctx, d.n_text_state];
        SelfKv {
            k: Tensor::zeros(shape, (&self.device, DType::F32)),
            v: Tensor::zeros(shape, (&self.device, DType::F32)),
        }
    }

    /// Runs one decoder step for `tokens` at position `offset`; returns `[B, 1, n_vocab]` logits.
    pub fn step(
        &self,
        tokens: Tensor<B, 2, Int>,
        offset: usize,
        cache: SelfKv<B>,
        cross: &CrossKv<B>,
    ) -> (Tensor<B, 3>, SelfKv<B>) {
        assert!(offset < self.dims.n_text_ctx, "decoder context exhausted");
        let (logits, k, v) = self.decoder.forward(
            tokens,
            self.offset(offset),
            cache.k,
            cache.v,
            cross.k.clone(),
            cross.v.clone(),
        );
        (logits, SelfKv { k, v })
    }

    /// Feeds `prompt` and returns the logits of its last token and the filled cache.
    pub fn prefill(&self, prompt: &[i64], cross: &CrossKv<B>) -> (Tensor<B, 3>, SelfKv<B>) {
        let mut cache = self.empty_cache(1);
        let mut logits = None;
        for (offset, &token) in prompt.iter().enumerate() {
            let (l, c) = self.step(self.tokens(&[token]), offset, cache, cross);
            logits = Some(l);
            cache = c;
        }
        (logits.expect("non-empty prompt"), cache)
    }

    /// Greedy transcription of one segment: host loop that stops at EOT (one sync per token).
    pub fn transcribe(&self, cross: &CrossKv<B>, special: &Special, max_tokens: usize) -> Vec<i64> {
        let (mut logits, mut cache) = self.prefill(&special.prompt, cross);
        let mut generated = Vec::new();
        let mut offset = special.prompt.len();
        while generated.len() < max_tokens {
            let next = argmax(logits);
            if next == special.eot {
                break;
            }
            generated.push(next);
            (logits, cache) = self.step(self.tokens(&[next]), offset, cache, cross);
            offset += 1;
        }
        generated
    }

    /// Decodes exactly `n_tokens` greedy tokens without host round-trips: the argmax is fed
    /// back on the device. Returns the `[n_tokens]` token tensor (still lazy/on device).
    pub fn decode_fixed(
        &self,
        cross: &CrossKv<B>,
        prompt: &[i64],
        n_tokens: usize,
    ) -> Tensor<B, 1, Int> {
        let pick = |logits: Tensor<B, 3>| logits.argmax(2).reshape([1, 1]).cast(INDEX_DTYPE);
        let (logits, mut cache) = self.prefill(prompt, cross);
        let mut next = pick(logits);
        let mut out = Vec::with_capacity(n_tokens);
        out.push(next.clone().reshape([1]));
        for i in 1..n_tokens {
            let (logits, c) = self.step(next, prompt.len() + i - 1, cache, cross);
            cache = c;
            next = pick(logits);
            out.push(next.clone().reshape([1]));
        }
        Tensor::cat(out, 0)
    }
}

/// Argmax over the vocabulary of `[1, 1, n_vocab]` logits (synchronizes with the device).
pub fn argmax<B: Backend>(logits: Tensor<B, 3>) -> i64 {
    logits
        .argmax(2)
        .into_data()
        .convert::<i64>()
        .into_vec::<i64>()
        .expect("int data")[0]
}
