//! Burn engine: the graphs are ONNX imported at build time by `burn-onnx` (see `build.rs`).

use burn::{
    prelude::*,
    tensor::{DType, TensorData},
};

use crate::{
    backend::{BackendInfo, BackendKind},
    engine::{Engine, EngineInfo, mel_shape},
    fixtures::Dims,
    whisper::{CrossKv, INDEX_DTYPE, SelfKv, Weights, Whisper},
};

pub struct BurnEngine<B: Backend> {
    whisper: Whisper<B>,
    info: BackendInfo,
    variant: String,
}

impl<B: Backend> BurnEngine<B> {
    pub fn new(dims: Dims, device: &B::Device, info: BackendInfo, variant: String) -> Self {
        Self {
            whisper: Whisper::load(&Weights::default(), dims, device),
            info,
            variant,
        }
    }
}

impl<B: Backend> Engine for BurnEngine<B> {
    type Cross = CrossKv<B>;
    type Cache = SelfKv<B>;
    type Logits = Tensor<B, 3>;
    type Token = Tensor<B, 2, Int>;

    fn info(&self) -> EngineInfo {
        let config = std::iter::once(self.info.kind.to_string())
            .chain(self.info.features.iter().map(|f| (*f).to_owned()))
            .collect::<Vec<_>>()
            .join("+");
        EngineInfo {
            framework: "burn".into(),
            config: format!("burn-{config}"),
            device: match self.info.kind {
                BackendKind::Metal | BackendKind::Wgpu => "gpu",
                _ => "cpu",
            }
            .into(),
            backend: self.info.name.clone(),
            dtype: "f32".into(),
            artifact: format!("burn-onnx codegen ({})", self.variant),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let w = &self.whisper;
        let data = TensorData::new(mel.to_vec(), mel_shape(&w.dims));
        Ok(w.encode(Tensor::from_data(data, (&w.device, DType::F32))))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        Ok(self.whisper.empty_cache(1))
    }

    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token> {
        Ok(self.whisper.tokens(&[i64::from(id)]))
    }

    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)> {
        Ok(self.whisper.step(token.clone(), offset, cache, cross))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        Ok(logits.clone().argmax(2).reshape([1, 1]).cast(INDEX_DTYPE))
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        let id = token.to_data().convert::<i64>().into_vec::<i64>()?[0];
        Ok(u32::try_from(id)?)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        B::sync(&self.whisper.device).map_err(|e| anyhow::anyhow!("{e:?}"))
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok((
            cross.k.to_data().convert::<f32>().into_vec::<f32>()?,
            cross.v.to_data().convert::<f32>().into_vec::<f32>()?,
        ))
    }
}
