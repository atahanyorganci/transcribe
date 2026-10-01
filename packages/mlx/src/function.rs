use std::{
    ffi::{CString, c_int, c_void},
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
};

use crate::{
    Array,
    array::{VectorArray, read_vector},
    error::{self, Error, Result, check},
    sys,
};

type Callback = Box<dyn Fn(&[Array]) -> Result<Vec<Array>>>;

/// Calls the boxed Rust closure behind an `mlx_closure`. Errors and panics are reported to
/// MLX as a non-zero status, never unwound across the C boundary.
unsafe extern "C" fn trampoline(
    res: *mut sys::mlx_vector_array,
    input: sys::mlx_vector_array,
    payload: *mut c_void,
) -> c_int {
    // SAFETY: `payload` is the `Callback` boxed in `Function::new`, alive while the closure is.
    let callback = unsafe { &*payload.cast::<Callback>() };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `input` is a valid vector owned by mlx-c for the duration of the call.
        let inputs = unsafe { read_vector(input) }?;
        callback(&inputs)
    }));
    match outcome {
        Ok(Ok(outputs)) => {
            let raw: Vec<sys::mlx_array> = outputs.iter().map(|a| a.raw).collect();
            // SAFETY: `res` points at an empty (null) vector owned by mlx-c; `set_data`
            // allocates it and adds references to every output.
            if unsafe { sys::mlx_vector_array_set_data(res, raw.as_ptr(), raw.len()) } == 0 {
                0
            } else {
                error::set_closure_error(error::take().to_string());
                1
            }
        }
        Ok(Err(e)) => {
            error::set_closure_error(e.to_string());
            1
        }
        Err(_) => {
            error::set_closure_error("Rust closure panicked".to_owned());
            1
        }
    }
}

unsafe extern "C" fn drop_callback(payload: *mut c_void) {
    // SAFETY: called once by mlx-c when the last closure referencing the payload is gone.
    drop(unsafe { Box::from_raw(payload.cast::<Callback>()) });
}

fn c_path(path: &Path) -> Result<CString> {
    path.to_str()
        .and_then(|s| CString::new(s).ok())
        .ok_or_else(|| Error::InvalidPath(path.to_owned()))
}

/// A function of arrays (`mlx_closure`): a Rust closure, a compiled function, or an
/// [`ImportedFunction`] wrapped with [`ImportedFunction::into_function`].
pub struct Function {
    raw: sys::mlx_closure,
}

impl Function {
    /// Wraps a Rust closure. It is called while tracing (compile/export) and on every
    /// call of an uncompiled function.
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    {
        error::init();
        let payload: Box<Callback> = Box::new(Box::new(f));
        // SAFETY: ownership of the payload moves to mlx-c, which frees it with `drop_callback`.
        let raw = unsafe {
            sys::mlx_closure_new_func_payload(
                trampoline,
                Box::into_raw(payload).cast(),
                Some(drop_callback),
            )
        };
        Self { raw }
    }

    pub fn call(&self, args: &[&Array]) -> Result<Vec<Array>> {
        error::init();
        let input = VectorArray::from_arrays(args);
        let mut output = VectorArray::new();
        // SAFETY: valid closure and vectors; `output` is filled by mlx.
        check(unsafe { sys::mlx_closure_apply(&mut output.0, self.raw, input.0) })?;
        output.to_arrays()
    }

    /// Traces the function into an optimized graph (fused kernels) on its first call.
    /// With `shapeless`, the trace is reused for inputs of any shape.
    pub fn compile(&self, shapeless: bool) -> Result<Self> {
        error::init();
        // SAFETY: an empty closure handle filled by mlx; owned (and freed) by `compiled`
        // whether or not compilation succeeded.
        let mut raw = unsafe { sys::mlx_closure_new() };
        let code = unsafe { sys::mlx_compile(&mut raw, self.raw, shapeless) };
        let compiled = Self { raw };
        check(code)?;
        Ok(compiled)
    }

    /// Traces the function with example `args` and writes it (graph and captured arrays)
    /// to an `.mlxfn` file, loadable with [`ImportedFunction::load`] or `mx.import_function`.
    pub fn export(&self, path: impl AsRef<Path>, args: &[&Array], shapeless: bool) -> Result<()> {
        error::init();
        let path = c_path(path.as_ref())?;
        let args = VectorArray::from_arrays(args);
        // SAFETY: valid path, closure and vector.
        check(unsafe { sys::mlx_export_function(path.as_ptr(), self.raw, args.0, shapeless) })
    }
}

impl Drop for Function {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed once.
        unsafe { sys::mlx_closure_free(self.raw) };
    }
}

impl fmt::Debug for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Function")
    }
}

/// A function loaded from an `.mlxfn` file (`mx.export_function` in Python or
/// [`Function::export`]). Arrays captured at export time (e.g. weights) are part of it.
pub struct ImportedFunction {
    raw: sys::mlx_imported_function,
}

impl ImportedFunction {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        error::init();
        let c_path = c_path(path.as_ref())?;
        // SAFETY: valid C string; a null handle signals failure.
        let raw = unsafe { sys::mlx_imported_function_new(c_path.as_ptr()) };
        if raw.ctx.is_null() {
            return Err(error::take());
        }
        Ok(Self { raw })
    }

    pub fn call(&self, args: &[&Array]) -> Result<Vec<Array>> {
        error::init();
        let input = VectorArray::from_arrays(args);
        let mut output = VectorArray::new();
        // SAFETY: valid handles; `output` is filled by mlx.
        check(unsafe { sys::mlx_imported_function_apply(&mut output.0, self.raw, input.0) })?;
        output.to_arrays()
    }

    /// Wraps the imported function in a [`Function`], e.g. to [`Function::compile`] it.
    pub fn into_function(self) -> Function {
        Function::new(move |args| self.call(&args.iter().collect::<Vec<_>>()))
    }
}

impl Drop for ImportedFunction {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed once.
        unsafe { sys::mlx_imported_function_free(self.raw) };
    }
}

impl fmt::Debug for ImportedFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ImportedFunction")
    }
}
