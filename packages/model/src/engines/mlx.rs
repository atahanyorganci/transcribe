//! MLX engine: `.mlxfn` functions exported from Python (`mx.export_function`) and run
//! through mlx-c (vendored in `third_party/mlx-c`, linked to the wheel's `libmlx.dylib`).
//!
//! MLX is lazy: `encode`/`step` only build graphs; arrays produced since the last
//! [`Engine::sync`] are tracked and evaluated there. `submit` schedules a token with
//! `mlx_async_eval`, MLX's idiomatic way to pipeline generation. With `compiled`, each
//! imported function is wrapped in a closure and passed through `mlx_compile`.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::{Path, PathBuf},
    sync::Mutex,
};

use anyhow::{Context, anyhow, bail};

use crate::{
    engine::{Engine, EngineInfo, cache_shape, mel_shape},
    fixtures::Dims,
};

#[allow(non_camel_case_types)]
mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    macro_rules! handle {
        ($($name:ident),*) => {$(
            #[repr(C)]
            #[derive(Clone, Copy)]
            pub struct $name {
                pub ctx: *mut c_void,
            }
        )*};
    }
    handle!(
        mlx_array,
        mlx_vector_array,
        mlx_stream,
        mlx_device,
        mlx_imported_function,
        mlx_closure
    );

    pub const MLX_INT32: c_int = 7;
    pub const MLX_FLOAT32: c_int = 10;
    pub const MLX_CPU: c_int = 0;
    pub const MLX_GPU: c_int = 1;

    pub type ClosureFn =
        unsafe extern "C" fn(*mut mlx_vector_array, mlx_vector_array, *mut c_void) -> c_int;

    unsafe extern "C" {
        pub fn mlx_set_error_handler(
            handler: Option<unsafe extern "C" fn(*const c_char, *mut c_void)>,
            data: *mut c_void,
            dtor: Option<unsafe extern "C" fn(*mut c_void)>,
        );
        pub fn mlx_array_new() -> mlx_array;
        pub fn mlx_array_new_data(
            data: *const c_void,
            shape: *const c_int,
            dim: c_int,
            dtype: c_int,
        ) -> mlx_array;
        pub fn mlx_array_set(arr: *mut mlx_array, src: mlx_array) -> c_int;
        pub fn mlx_array_free(arr: mlx_array) -> c_int;
        pub fn mlx_array_size(arr: mlx_array) -> usize;
        pub fn mlx_array_eval(arr: mlx_array) -> c_int;
        pub fn mlx_array_item_int32(res: *mut i32, arr: mlx_array) -> c_int;
        pub fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
        pub fn mlx_vector_array_new() -> mlx_vector_array;
        pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
        pub fn mlx_vector_array_append_value(vec: mlx_vector_array, val: mlx_array) -> c_int;
        pub fn mlx_vector_array_size(vec: mlx_vector_array) -> usize;
        pub fn mlx_vector_array_get(
            res: *mut mlx_array,
            vec: mlx_vector_array,
            idx: usize,
        ) -> c_int;
        pub fn mlx_eval(outputs: mlx_vector_array) -> c_int;
        pub fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;
        pub fn mlx_argmax_axis(
            res: *mut mlx_array,
            a: mlx_array,
            axis: c_int,
            keepdims: bool,
            s: mlx_stream,
        ) -> c_int;
        pub fn mlx_astype(res: *mut mlx_array, a: mlx_array, dtype: c_int, s: mlx_stream) -> c_int;
        pub fn mlx_zeros(
            res: *mut mlx_array,
            shape: *const c_int,
            shape_num: usize,
            dtype: c_int,
            s: mlx_stream,
        ) -> c_int;
        pub fn mlx_device_new_type(kind: c_int, index: c_int) -> mlx_device;
        pub fn mlx_device_free(dev: mlx_device) -> c_int;
        pub fn mlx_set_default_device(dev: mlx_device) -> c_int;
        pub fn mlx_default_gpu_stream_new() -> mlx_stream;
        pub fn mlx_default_cpu_stream_new() -> mlx_stream;
        pub fn mlx_stream_free(stream: mlx_stream) -> c_int;
        pub fn mlx_imported_function_new(file: *const c_char) -> mlx_imported_function;
        pub fn mlx_imported_function_free(f: mlx_imported_function) -> c_int;
        pub fn mlx_imported_function_apply(
            res: *mut mlx_vector_array,
            f: mlx_imported_function,
            args: mlx_vector_array,
        ) -> c_int;
        pub fn mlx_closure_new_func_payload(
            fun: ClosureFn,
            payload: *mut c_void,
            dtor: Option<unsafe extern "C" fn(*mut c_void)>,
        ) -> mlx_closure;
        pub fn mlx_closure_new() -> mlx_closure;
        pub fn mlx_closure_free(cls: mlx_closure) -> c_int;
        pub fn mlx_closure_apply(
            res: *mut mlx_vector_array,
            cls: mlx_closure,
            input: mlx_vector_array,
        ) -> c_int;
        pub fn mlx_compile(res: *mut mlx_closure, fun: mlx_closure, shapeless: bool) -> c_int;
    }
}

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

unsafe extern "C" fn record_error(msg: *const c_char, _: *mut c_void) {
    // SAFETY: mlx-c passes a valid NUL-terminated message.
    let msg = unsafe { CStr::from_ptr(msg) }
        .to_string_lossy()
        .into_owned();
    *LAST_ERROR.lock().unwrap() = msg;
}

fn check(code: c_int, what: &str) -> anyhow::Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(anyhow!("mlx {what}: {}", LAST_ERROR.lock().unwrap()))
    }
}

/// Owned MLX array handle (reference counted inside MLX).
pub struct Array(ffi::mlx_array);

impl Array {
    fn empty() -> Self {
        // SAFETY: creates an empty handle, freed on drop.
        Self(unsafe { ffi::mlx_array_new() })
    }

    fn from_data<T>(data: &[T], shape: &[usize], dtype: c_int) -> Self {
        let shape: Vec<c_int> = shape.iter().map(|&d| d as c_int).collect();
        // SAFETY: `data` holds `prod(shape)` elements of `dtype`; mlx copies it.
        Self(unsafe {
            ffi::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                dtype,
            )
        })
    }

    fn share(&self) -> Self {
        let mut out = Self::empty();
        // SAFETY: both handles are valid; this adds a reference to the same array.
        unsafe { ffi::mlx_array_set(&mut out.0, self.0) };
        out
    }

    fn to_vec_f32(&self) -> anyhow::Result<Vec<f32>> {
        // SAFETY: valid handle; data is read only after a successful eval.
        unsafe {
            check(ffi::mlx_array_eval(self.0), "eval")?;
            let len = ffi::mlx_array_size(self.0);
            let data = ffi::mlx_array_data_float32(self.0);
            anyhow::ensure!(!data.is_null(), "array is not float32");
            Ok(std::slice::from_raw_parts(data, len).to_vec())
        }
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed once.
        unsafe { ffi::mlx_array_free(self.0) };
    }
}

struct VecArray(ffi::mlx_vector_array);

impl VecArray {
    fn of(arrays: &[&Array]) -> Self {
        // SAFETY: new vector; appending copies the handles.
        unsafe {
            let vec = ffi::mlx_vector_array_new();
            for a in arrays {
                ffi::mlx_vector_array_append_value(vec, a.0);
            }
            Self(vec)
        }
    }

    fn take(self) -> anyhow::Result<Vec<Array>> {
        // SAFETY: indices are in range; each `get` fills a fresh handle.
        unsafe {
            (0..ffi::mlx_vector_array_size(self.0))
                .map(|i| {
                    let mut out = Array::empty();
                    check(
                        ffi::mlx_vector_array_get(&mut out.0, self.0, i),
                        "vector get",
                    )?;
                    Ok(out)
                })
                .collect()
        }
    }
}

impl Drop for VecArray {
    fn drop(&mut self) {
        // SAFETY: owned vector, freed once.
        unsafe { ffi::mlx_vector_array_free(self.0) };
    }
}

unsafe extern "C" fn call_imported(
    res: *mut ffi::mlx_vector_array,
    input: ffi::mlx_vector_array,
    payload: *mut c_void,
) -> c_int {
    // SAFETY: `payload` points at the imported function owned by `Function`, which outlives
    // every closure built from it.
    unsafe {
        ffi::mlx_imported_function_apply(res, *payload.cast::<ffi::mlx_imported_function>(), input)
    }
}

/// An imported `.mlxfn`, optionally compiled.
struct Function {
    imported: Box<ffi::mlx_imported_function>,
    compiled: Option<ffi::mlx_closure>,
}

impl Function {
    fn load(path: &Path, compile: bool) -> anyhow::Result<Self> {
        let c_path = CString::new(path.to_str().context("utf-8 path")?)?;
        // SAFETY: valid C string; errors are reported through the handler.
        let imported = Box::new(unsafe { ffi::mlx_imported_function_new(c_path.as_ptr()) });
        if imported.ctx.is_null() {
            bail!(
                "mlx import {}: {}",
                path.display(),
                LAST_ERROR.lock().unwrap()
            );
        }
        let mut function = Self {
            imported,
            compiled: None,
        };
        if compile {
            // SAFETY: the closure borrows `function.imported`, which is boxed (stable address)
            // and freed only after the closures in `Drop`.
            unsafe {
                let payload = (&raw mut *function.imported).cast::<c_void>();
                let closure = ffi::mlx_closure_new_func_payload(call_imported, payload, None);
                let mut compiled = ffi::mlx_closure_new();
                let code = ffi::mlx_compile(&mut compiled, closure, false);
                ffi::mlx_closure_free(closure);
                check(code, "compile")?;
                function.compiled = Some(compiled);
            }
        }
        Ok(function)
    }

    fn call(&self, args: &[&Array]) -> anyhow::Result<Vec<Array>> {
        let args = VecArray::of(args);
        // SAFETY: valid handles; `out` is a fresh vector filled by mlx.
        unsafe {
            let mut out = VecArray(ffi::mlx_vector_array_new());
            let code = match self.compiled {
                Some(closure) => ffi::mlx_closure_apply(&mut out.0, closure, args.0),
                None => ffi::mlx_imported_function_apply(&mut out.0, *self.imported, args.0),
            };
            check(code, "apply")?;
            out.take()
        }
    }
}

impl Drop for Function {
    fn drop(&mut self) {
        // SAFETY: owned handles, freed once, closure before the function it calls.
        unsafe {
            if let Some(closure) = self.compiled.take() {
                ffi::mlx_closure_free(closure);
            }
            ffi::mlx_imported_function_free(*self.imported);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Gpu,
    Cpu,
}

pub struct MlxEngine {
    encoder: Function,
    decoder: Function,
    stream: ffi::mlx_stream,
    device: Device,
    compiled: bool,
    dims: Dims,
    dir: PathBuf,
    /// Arrays produced since the last sync.
    pending: Vec<Array>,
}

impl MlxEngine {
    /// `dir` holds `encoder.mlxfn` and `decoder_step.mlxfn` exported for `device`.
    pub fn new(dir: &Path, device: Device, compiled: bool, dims: Dims) -> anyhow::Result<Self> {
        // SAFETY: installs a handler that records errors instead of exiting the process;
        // selects the default device and stream for imported graphs and helper ops.
        let stream = unsafe {
            ffi::mlx_set_error_handler(Some(record_error), std::ptr::null_mut(), None);
            let kind = if device == Device::Gpu {
                ffi::MLX_GPU
            } else {
                ffi::MLX_CPU
            };
            let dev = ffi::mlx_device_new_type(kind, 0);
            check(ffi::mlx_set_default_device(dev), "set device")?;
            ffi::mlx_device_free(dev);
            if device == Device::Gpu {
                ffi::mlx_default_gpu_stream_new()
            } else {
                ffi::mlx_default_cpu_stream_new()
            }
        };
        Ok(Self {
            encoder: Function::load(&dir.join("encoder.mlxfn"), compiled)?,
            decoder: Function::load(&dir.join("decoder_step.mlxfn"), compiled)?,
            stream,
            device,
            compiled,
            dims,
            dir: dir.to_owned(),
            pending: Vec::new(),
        })
    }

    fn track(&mut self, arrays: &[&Array]) {
        self.pending.extend(arrays.iter().map(|a| a.share()));
    }

    fn two(mut out: Vec<Array>) -> anyhow::Result<(Array, Array)> {
        anyhow::ensure!(out.len() == 2, "expected 2 outputs, got {}", out.len());
        let v = out.pop().unwrap();
        Ok((out.pop().unwrap(), v))
    }
}

impl Drop for MlxEngine {
    fn drop(&mut self) {
        // SAFETY: owned stream handle.
        unsafe { ffi::mlx_stream_free(self.stream) };
    }
}

impl Engine for MlxEngine {
    type Cross = (Array, Array);
    type Cache = (Array, Array);
    type Logits = Array;
    type Token = Array;

    fn info(&self) -> EngineInfo {
        let device = if self.device == Device::Gpu {
            "gpu"
        } else {
            "cpu"
        };
        let mode = if self.compiled { "-compiled" } else { "" };
        EngineInfo {
            framework: "mlx".into(),
            config: format!("mlx-{device}{mode}"),
            device: device.into(),
            backend: "mlx 0.32.3 (wheel libmlx) via mlx-c".into(),
            dtype: "f32".into(),
            artifact: self.dir.display().to_string(),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let mel = Array::from_data(mel, &mel_shape(&self.dims), ffi::MLX_FLOAT32);
        let (k, v) = Self::two(self.encoder.call(&[&mel])?)?;
        self.track(&[&k, &v]);
        Ok((k, v))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        let shape: Vec<c_int> = cache_shape(&self.dims)
            .iter()
            .map(|&d| d as c_int)
            .collect();
        let zeros = || -> anyhow::Result<Array> {
            let mut out = Array::empty();
            // SAFETY: valid shape and stream.
            check(
                unsafe {
                    ffi::mlx_zeros(
                        &mut out.0,
                        shape.as_ptr(),
                        shape.len(),
                        ffi::MLX_FLOAT32,
                        self.stream,
                    )
                },
                "zeros",
            )?;
            Ok(out)
        };
        Ok((zeros()?, zeros()?))
    }

    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token> {
        Ok(Array::from_data(
            &[i32::try_from(id)?],
            &[1, 1],
            ffi::MLX_INT32,
        ))
    }

    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)> {
        let offset = Array::from_data(&[i32::try_from(offset)?], &[1], ffi::MLX_INT32);
        let mut out = self
            .decoder
            .call(&[token, &offset, &cache.0, &cache.1, &cross.0, &cross.1])?;
        anyhow::ensure!(out.len() == 3, "expected 3 outputs, got {}", out.len());
        let v = out.pop().unwrap();
        let k = out.pop().unwrap();
        let logits = out.pop().unwrap();
        self.track(&[&logits, &k, &v]);
        Ok((logits, (k, v)))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        let mut index = Array::empty();
        let mut token = Array::empty();
        // SAFETY: valid handles and stream.
        unsafe {
            check(
                ffi::mlx_argmax_axis(&mut index.0, logits.0, -1, false, self.stream),
                "argmax",
            )?;
            check(
                ffi::mlx_astype(&mut token.0, index.0, ffi::MLX_INT32, self.stream),
                "astype",
            )?;
        }
        self.track(&[&token]);
        Ok(token)
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        let mut id = 0;
        // SAFETY: valid handle; `item` evaluates the array.
        check(
            unsafe { ffi::mlx_array_item_int32(&mut id, token.0) },
            "item",
        )?;
        Ok(u32::try_from(id)?)
    }

    fn submit(&mut self, token: &Self::Token) -> anyhow::Result<()> {
        let vec = VecArray::of(&[token]);
        // SAFETY: valid vector.
        check(unsafe { ffi::mlx_async_eval(vec.0) }, "async_eval")
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        let pending = std::mem::take(&mut self.pending);
        let vec = VecArray::of(&pending.iter().collect::<Vec<_>>());
        // SAFETY: valid vector.
        check(unsafe { ffi::mlx_eval(vec.0) }, "eval")
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok((cross.0.to_vec_f32()?, cross.1.to_vec_f32()?))
    }
}
