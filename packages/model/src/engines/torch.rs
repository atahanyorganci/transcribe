//! libtorch engine: AOTInductor packages (`.pt2`) and TorchScript modules (`.pt`).
//!
//! Uses the libtorch shipped in the Python venv's `torch` wheel through a small C++ shim
//! (`cpp/torch_shim.cpp`, compiled by `build.rs`). The `tch` crate only loads TorchScript
//! and pins libtorch 2.13, so it is not used here.

use std::{
    ffi::{CStr, CString, c_char, c_int},
    path::{Path, PathBuf},
    ptr::NonNull,
};

use anyhow::{Context, anyhow};

use crate::{
    engine::{Engine, EngineInfo, cache_shape, cross_shape, mel_shape},
    fixtures::Dims,
};

#[repr(C)]
struct RawModel {
    _private: [u8; 0],
}
#[repr(C)]
struct RawTensor {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn ts_last_error() -> *const c_char;
    fn ts_load(path: *const c_char, kind: c_int, device: *const c_char) -> *mut RawModel;
    fn ts_model_free(model: *mut RawModel);
    fn ts_run(
        model: *mut RawModel,
        inputs: *const *mut RawTensor,
        n_in: usize,
        outputs: *mut *mut RawTensor,
        n_out: usize,
    ) -> c_int;
    fn ts_from_f32(
        data: *const f32,
        shape: *const i64,
        ndim: usize,
        device: *const c_char,
    ) -> *mut RawTensor;
    fn ts_from_i32(
        data: *const i32,
        shape: *const i64,
        ndim: usize,
        device: *const c_char,
    ) -> *mut RawTensor;
    fn ts_zeros_f32(shape: *const i64, ndim: usize, device: *const c_char) -> *mut RawTensor;
    fn ts_argmax_i32(logits: *const RawTensor) -> *mut RawTensor;
    fn ts_to_host_f32(tensor: *const RawTensor, out: *mut f32, len: usize) -> c_int;
    fn ts_item_i32(tensor: *const RawTensor, out: *mut i32) -> c_int;
    fn ts_sync(device: *const c_char) -> c_int;
    fn ts_tensor_free(tensor: *mut RawTensor);
}

fn last_error() -> anyhow::Error {
    // SAFETY: `ts_last_error` returns a valid NUL-terminated thread-local string.
    anyhow!(
        "libtorch: {}",
        unsafe { CStr::from_ptr(ts_last_error()) }.to_string_lossy()
    )
}

fn check(code: c_int) -> anyhow::Result<()> {
    if code == 0 { Ok(()) } else { Err(last_error()) }
}

/// Owned libtorch tensor handle.
pub struct TorchTensor(NonNull<RawTensor>);

impl TorchTensor {
    fn new(ptr: *mut RawTensor) -> anyhow::Result<Self> {
        NonNull::new(ptr).map(Self).ok_or_else(last_error)
    }
}

impl Drop for TorchTensor {
    fn drop(&mut self) {
        // SAFETY: the handle was created by the shim and is dropped exactly once.
        unsafe { ts_tensor_free(self.0.as_ptr()) }
    }
}

struct TorchModel(NonNull<RawModel>);

impl TorchModel {
    fn load(path: &Path, kind: Kind, device: &CStr) -> anyhow::Result<Self> {
        let c_path = CString::new(path.to_str().context("utf-8 path")?)?;
        // SAFETY: valid C strings; the shim returns null on failure.
        let raw = unsafe { ts_load(c_path.as_ptr(), kind as c_int, device.as_ptr()) };
        NonNull::new(raw)
            .map(Self)
            .ok_or_else(|| last_error().context(format!("loading {}", path.display())))
    }

    fn run<const N: usize>(&self, inputs: &[&TorchTensor]) -> anyhow::Result<[TorchTensor; N]> {
        let inputs: Vec<*mut RawTensor> = inputs.iter().map(|t| t.0.as_ptr()).collect();
        let mut outputs = [std::ptr::null_mut(); N];
        // SAFETY: input handles are live for the call; the shim fills `N` new handles on success.
        check(unsafe {
            ts_run(
                self.0.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                N,
            )
        })?;
        Ok(outputs.map(|ptr| TorchTensor(NonNull::new(ptr).expect("shim returned null output"))))
    }
}

impl Drop for TorchModel {
    fn drop(&mut self) {
        // SAFETY: created by `ts_load`, dropped once.
        unsafe { ts_model_free(self.0.as_ptr()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Kind {
    Aoti = 0,
    TorchScript = 1,
}

pub struct TorchEngine {
    encoder: TorchModel,
    decoder: TorchModel,
    kind: Kind,
    device: CString,
    dims: Dims,
    dir: PathBuf,
}

impl TorchEngine {
    /// `dir` holds `encoder` and `decoder_step` artifacts (`.pt2` or `.pt`); `device` is
    /// `cpu` or `mps` and must match the device the artifacts were exported for.
    pub fn new(dir: &Path, kind: Kind, device: &str, dims: Dims) -> anyhow::Result<Self> {
        let ext = if kind == Kind::Aoti { "pt2" } else { "pt" };
        let device = CString::new(device)?;
        Ok(Self {
            encoder: TorchModel::load(&dir.join(format!("encoder.{ext}")), kind, &device)?,
            decoder: TorchModel::load(&dir.join(format!("decoder_step.{ext}")), kind, &device)?,
            kind,
            device,
            dims,
            dir: dir.to_owned(),
        })
    }

    fn f32(&self, data: &[f32], shape: &[usize]) -> anyhow::Result<TorchTensor> {
        let shape: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        // SAFETY: `data` matches `shape`; the shim copies it.
        TorchTensor::new(unsafe {
            ts_from_f32(
                data.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                self.device.as_ptr(),
            )
        })
    }

    fn i32(&self, data: &[i32], shape: &[i64]) -> anyhow::Result<TorchTensor> {
        // SAFETY: `data` matches `shape`; the shim copies it.
        TorchTensor::new(unsafe {
            ts_from_i32(
                data.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                self.device.as_ptr(),
            )
        })
    }

    fn host(&self, tensor: &TorchTensor, len: usize) -> anyhow::Result<Vec<f32>> {
        let mut out = vec![0f32; len];
        // SAFETY: `out` has room for `len` floats.
        check(unsafe { ts_to_host_f32(tensor.0.as_ptr(), out.as_mut_ptr(), len) })?;
        Ok(out)
    }
}

impl Engine for TorchEngine {
    type Cross = (TorchTensor, TorchTensor);
    type Cache = (TorchTensor, TorchTensor);
    type Logits = TorchTensor;
    type Token = TorchTensor;

    fn info(&self) -> EngineInfo {
        let (route, framework) = match self.kind {
            Kind::Aoti => ("aoti", "libtorch-aoti"),
            Kind::TorchScript => ("torchscript", "libtorch-torchscript"),
        };
        let device = self.device.to_string_lossy();
        EngineInfo {
            framework: framework.into(),
            config: format!("{route}-{device}"),
            device: if device == "mps" { "gpu" } else { "cpu" }.into(),
            backend: format!("libtorch 2.14 ({device})"),
            dtype: "f32".into(),
            artifact: self.dir.display().to_string(),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let mel = self.f32(mel, &mel_shape(&self.dims))?;
        let [k, v] = self.encoder.run(&[&mel])?;
        Ok((k, v))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        let shape: Vec<i64> = cache_shape(&self.dims).iter().map(|&d| d as i64).collect();
        let zeros = || {
            // SAFETY: valid shape pointer.
            TorchTensor::new(unsafe {
                ts_zeros_f32(shape.as_ptr(), shape.len(), self.device.as_ptr())
            })
        };
        Ok((zeros()?, zeros()?))
    }

    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token> {
        self.i32(&[i32::try_from(id)?], &[1, 1])
    }

    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)> {
        let offset = self.i32(&[i32::try_from(offset)?], &[1])?;
        let [logits, k, v] = self
            .decoder
            .run(&[token, &offset, &cache.0, &cache.1, &cross.0, &cross.1])?;
        Ok((logits, (k, v)))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        // SAFETY: live handle.
        TorchTensor::new(unsafe { ts_argmax_i32(logits.0.as_ptr()) })
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        let mut id = 0;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ts_item_i32(token.0.as_ptr(), &mut id) })?;
        Ok(u32::try_from(id)?)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        // SAFETY: valid C string.
        check(unsafe { ts_sync(self.device.as_ptr()) })
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let len = cross_shape(&self.dims).iter().product();
        Ok((self.host(&cross.0, len)?, self.host(&cross.1, len)?))
    }
}
