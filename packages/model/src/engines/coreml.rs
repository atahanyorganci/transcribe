//! Core ML engine: ML Programs converted with coremltools (`python/export_coreml.py`) and
//! run through the `objc2-core-ml` bindings.
//!
//! Loads the compiled `.mlmodelc` bundles with a chosen `MLComputeUnits`. `fp16` models are
//! eligible for the Neural Engine; `fp32` ones run on the CPU/GPU. Output multi-arrays (KV
//! cache, cross K/V) are passed back as inputs without copies on our side.

use std::{
    cell::Cell,
    ffi::c_void,
    path::{Path, PathBuf},
    ptr::NonNull,
};

use anyhow::{Context, anyhow, bail};
use block2::StackBlock;
use objc2::{
    AnyThread,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSString, NSURL};

use crate::{
    engine::{Engine, EngineInfo, argmax, cache_shape, mel_shape},
    fixtures::Dims,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Units {
    All,
    Gpu,
    Ane,
    Cpu,
}

impl Units {
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        Ok(match name {
            "all" => Self::All,
            "gpu" => Self::Gpu,
            "ane" => Self::Ane,
            "cpu" => Self::Cpu,
            other => bail!("unknown Core ML compute units `{other}` (all, gpu, ane, cpu)"),
        })
    }

    fn compute_units(self) -> MLComputeUnits {
        match self {
            Self::All => MLComputeUnits::All,
            Self::Gpu => MLComputeUnits::CPUAndGPU,
            Self::Ane => MLComputeUnits::CPUAndNeuralEngine,
            Self::Cpu => MLComputeUnits::CPUOnly,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Gpu => "gpu",
            Self::Ane => "ane",
            Self::Cpu => "cpu",
        }
    }
}

type Array = Retained<MLMultiArray>;

fn ns_error(error: Retained<NSError>) -> anyhow::Error {
    anyhow!("Core ML: {}", error.localizedDescription())
}

fn load(path: &Path, units: Units) -> anyhow::Result<Retained<MLModel>> {
    let url =
        NSURL::from_directory_path(path).with_context(|| format!("url for {}", path.display()))?;
    // SAFETY: plain Objective-C calls on valid objects.
    unsafe {
        let config = MLModelConfiguration::new();
        config.setComputeUnits(units.compute_units());
        MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
            .map_err(ns_error)
            .with_context(|| format!("loading {}", path.display()))
    }
}

/// Runs `f` on the array's buffer through `getBytesWithHandler` (keeps IOSurface-backed
/// GPU/ANE outputs coherent, unlike the deprecated `dataPointer`).
fn with_bytes<R>(array: &MLMultiArray, f: impl FnOnce(*const c_void, usize) -> R) -> R {
    let f = Cell::new(Some(f));
    let result = Cell::new(None);
    let block = StackBlock::new(|ptr: NonNull<c_void>, size: NSInteger| {
        if let Some(f) = f.take() {
            result.set(Some(f(ptr.as_ptr(), size as usize)));
        }
    });
    // SAFETY: the handler is called synchronously with a valid buffer.
    unsafe { array.getBytesWithHandler(&block) };
    result
        .into_inner()
        .expect("getBytesWithHandler did not call the handler")
}

/// A new C-contiguous multi-array filled from `data` (zeros if `None`).
fn multi_array<T: Copy>(
    shape: &[usize],
    dtype: MLMultiArrayDataType,
    data: Option<&[T]>,
) -> anyhow::Result<Array> {
    let dims: Vec<Retained<NSNumber>> = shape
        .iter()
        .map(|&d| NSNumber::numberWithInteger(d as isize))
        .collect();
    let dims = NSArray::from_retained_slice(&dims);
    let len = shape.iter().product::<usize>();
    // SAFETY: freshly allocated array of `prod(shape)` elements of `dtype`.
    let array =
        unsafe { MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &dims, dtype) }
            .map_err(ns_error)?;
    let written = Cell::new(false);
    let block = StackBlock::new(
        |ptr: NonNull<c_void>, size: NSInteger, _strides: NonNull<NSArray<NSNumber>>| {
            if size as usize == len * size_of::<T>() {
                let ptr = ptr.as_ptr().cast::<T>();
                // SAFETY: the buffer holds exactly `len` contiguous elements (checked via `size`).
                unsafe {
                    match data {
                        Some(data) => std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, len),
                        None => std::ptr::write_bytes(ptr, 0, len),
                    }
                }
                written.set(true);
            }
        },
    );
    // SAFETY: the handler is called synchronously with the array's mutable buffer.
    unsafe { array.getMutableBytesWithHandler(&block) };
    anyhow::ensure!(written.get(), "multi-array buffer is not contiguous");
    Ok(array)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let value = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            return f32::from_bits(sign)
                + (frac as f32) * 2f32.powi(-24) * if sign != 0 { -1.0 } else { 1.0 };
        }
        (0x1f, _) => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(value)
}

/// Copies a (possibly strided, f32 or f16) multi-array into a contiguous `Vec<f32>`.
fn to_vec(array: &MLMultiArray) -> anyhow::Result<Vec<f32>> {
    let ints = |values: Retained<NSArray<NSNumber>>| -> Vec<usize> {
        values.iter().map(|n| n.integerValue() as usize).collect()
    };
    // SAFETY: plain property reads.
    let (shape, strides, dtype) =
        unsafe { (ints(array.shape()), ints(array.strides()), array.dataType()) };
    // SAFETY: reads within the bounds described by the array's own shape and strides.
    with_bytes(array, |base, _| unsafe {
        let mut out = Vec::with_capacity(shape.iter().product());
        let mut index = vec![0usize; shape.len()];
        loop {
            let offset: usize = index.iter().zip(&strides).map(|(i, s)| i * s).sum();
            out.push(if dtype == MLMultiArrayDataType::Float32 {
                *base.cast::<f32>().add(offset)
            } else if dtype == MLMultiArrayDataType::Float16 {
                f16_to_f32(*base.cast::<u16>().add(offset))
            } else {
                bail!("unsupported multi-array data type {dtype:?}");
            });
            // Advance the multi-index (row-major).
            let mut dim = shape.len();
            loop {
                if dim == 0 {
                    return Ok(out);
                }
                dim -= 1;
                index[dim] += 1;
                if index[dim] < shape[dim] {
                    break;
                }
                index[dim] = 0;
            }
        }
    })
}

fn predict(
    model: &MLModel,
    inputs: &[(&str, &MLMultiArray)],
    outputs: &[&str],
) -> anyhow::Result<Vec<Array>> {
    autoreleasepool(|_| {
        let keys: Vec<Retained<NSString>> = inputs
            .iter()
            .map(|(name, _)| NSString::from_str(name))
            .collect();
        // SAFETY: valid objects; the provider only reads the dictionary.
        unsafe {
            let values: Vec<Retained<MLFeatureValue>> = inputs
                .iter()
                .map(|(_, array)| MLFeatureValue::featureValueWithMultiArray(array))
                .collect();
            let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
            let value_refs: Vec<&AnyObject> = values.iter().map(|v| v.as_ref()).collect();
            let dict = NSDictionary::<NSString, AnyObject>::from_slices(&key_refs, &value_refs);
            let provider = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
            .map_err(ns_error)?;
            let result = model
                .predictionFromFeatures_error(ProtocolObject::from_ref(&*provider))
                .map_err(ns_error)?;
            outputs
                .iter()
                .map(|name| {
                    result
                        .featureValueForName(&NSString::from_str(name))
                        .and_then(|value| value.multiArrayValue())
                        .with_context(|| format!("missing output `{name}`"))
                })
                .collect()
        }
    })
}

pub struct CoreMlEngine {
    encoder: Retained<MLModel>,
    decoder: Retained<MLModel>,
    units: Units,
    dims: Dims,
    dir: PathBuf,
}

impl CoreMlEngine {
    /// `dir` holds `encoder.mlmodelc` and `decoder_step.mlmodelc` (named `fp32` or `fp16`).
    pub fn new(dir: &Path, units: Units, dims: Dims) -> anyhow::Result<Self> {
        Ok(Self {
            encoder: load(&dir.join("encoder.mlmodelc"), units)?,
            decoder: load(&dir.join("decoder_step.mlmodelc"), units)?,
            units,
            dims,
            dir: dir.to_owned(),
        })
    }

    fn precision(&self) -> &str {
        if self.dir.ends_with("fp16") {
            "f16"
        } else {
            "f32"
        }
    }
}

impl Engine for CoreMlEngine {
    type Cross = (Array, Array);
    type Cache = (Array, Array);
    type Logits = Array;
    type Token = u32;

    fn info(&self) -> EngineInfo {
        let dtype = self.precision();
        EngineInfo {
            framework: "coreml".into(),
            config: format!("coreml-{}-{}", self.units.label(), dtype.replace('f', "fp")),
            device: match self.units {
                Units::Cpu => "cpu",
                Units::Gpu => "gpu",
                Units::All | Units::Ane => "ane",
            }
            .into(),
            backend: format!("Core ML ({:?}, ML Program)", self.units),
            dtype: dtype.into(),
            artifact: self.dir.display().to_string(),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let mel = multi_array(
            &mel_shape(&self.dims),
            MLMultiArrayDataType::Float32,
            Some(mel),
        )?;
        let mut out = predict(&self.encoder, &[("mel", &mel)], &["cross_k", "cross_v"])?;
        let v = out.pop().unwrap();
        Ok((out.pop().unwrap(), v))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        let shape = cache_shape(&self.dims);
        Ok((
            multi_array::<f32>(&shape, MLMultiArrayDataType::Float32, None)?,
            multi_array::<f32>(&shape, MLMultiArrayDataType::Float32, None)?,
        ))
    }

    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token> {
        Ok(id)
    }

    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)> {
        let tokens = multi_array(
            &[1, 1],
            MLMultiArrayDataType::Int32,
            Some(&[i32::try_from(*token)?]),
        )?;
        let offset = multi_array(
            &[1],
            MLMultiArrayDataType::Int32,
            Some(&[i32::try_from(offset)?]),
        )?;
        let mut out = predict(
            &self.decoder,
            &[
                ("tokens", &tokens),
                ("offset", &offset),
                ("self_k", &cache.0),
                ("self_v", &cache.1),
                ("cross_k", &cross.0),
                ("cross_v", &cross.1),
            ],
            &["logits", "new_self_k", "new_self_v"],
        )?;
        let v = out.pop().unwrap();
        let k = out.pop().unwrap();
        Ok((out.pop().unwrap(), (k, v)))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        Ok(u32::try_from(argmax(&to_vec(logits)?))?)
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        Ok(*token)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        Ok(()) // Core ML predictions are synchronous.
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok((to_vec(&cross.0)?, to_vec(&cross.1)?))
    }
}
