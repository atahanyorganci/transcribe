use std::{
    collections::BTreeMap,
    ffi::{CString, c_int, c_void},
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
};

use crate::{
    Array,
    array::{VectorArray, read_vector},
    error::{self, Error, Result, check},
    map::{ArrayMap, read_array_map},
    sys,
};

type Callback = Box<dyn Fn(&[Array]) -> Result<Vec<Array>>>;
type KwargsCallback = Box<dyn Fn(&[Array], &BTreeMap<String, Array>) -> Result<Vec<Array>>>;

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
    // SAFETY: `res` is mlx-c's output vector for this call.
    unsafe { report(res, outcome) }
}

/// [`trampoline`] for an `mlx_closure_kwargs` (see [`export_function_kwargs`]).
unsafe extern "C" fn trampoline_kwargs(
    res: *mut sys::mlx_vector_array,
    input: sys::mlx_vector_array,
    kwargs: sys::mlx_map_string_to_array,
    payload: *mut c_void,
) -> c_int {
    // SAFETY: `payload` is the `KwargsCallback` boxed in `export_function_kwargs`.
    let callback = unsafe { &*payload.cast::<KwargsCallback>() };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `input` and `kwargs` are valid and owned by mlx-c for the call.
        let inputs = unsafe { read_vector(input) }?;
        let kwargs = unsafe { read_array_map(kwargs) }?;
        callback(&inputs, &kwargs)
    }));
    // SAFETY: `res` is mlx-c's output vector for this call.
    unsafe { report(res, outcome) }
}

unsafe extern "C" fn drop_kwargs_callback(payload: *mut c_void) {
    // SAFETY: called once by mlx-c when the last closure referencing the payload is gone.
    drop(unsafe { Box::from_raw(payload.cast::<KwargsCallback>()) });
}

/// Writes a closure's outcome to MLX: outputs into `res` and status `0`, or the error (kept
/// for [`error::take`]) and status `1`.
///
/// # Safety
/// `res` must point at the output vector mlx-c passed to the closure.
unsafe fn report(
    res: *mut sys::mlx_vector_array,
    outcome: std::thread::Result<Result<Vec<Array>>>,
) -> c_int {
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

pub(crate) fn c_path(path: &Path) -> Result<CString> {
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

/// Traces `f` with example positional `args` and keyword `kwargs` and writes it to an
/// `.mlxfn` file. The imported function must be called with the same keyword names
/// ([`ImportedFunction::call_kwargs`], [`ImportedFunction::bind`]), like a function exported
/// from Python with `mx.export_function(path, f, args, kwargs)`.
pub fn export_function_kwargs<F>(
    path: impl AsRef<Path>,
    f: F,
    args: &[&Array],
    kwargs: &BTreeMap<String, Array>,
    shapeless: bool,
) -> Result<()>
where
    F: Fn(&[Array], &BTreeMap<String, Array>) -> Result<Vec<Array>> + 'static,
{
    error::init();
    let path = c_path(path.as_ref())?;
    let payload: Box<KwargsCallback> = Box::new(Box::new(f));
    // SAFETY: ownership of the payload moves to mlx-c, which frees it with
    // `drop_kwargs_callback`; the closure handle is freed below.
    let closure = unsafe {
        sys::mlx_closure_kwargs_new_func_payload(
            trampoline_kwargs,
            Box::into_raw(payload).cast(),
            Some(drop_kwargs_callback),
        )
    };
    let args = VectorArray::from_arrays(args);
    let code = ArrayMap::from_arrays(kwargs).map(|kwargs| {
        // SAFETY: valid path, closure, vector and map.
        unsafe {
            sys::mlx_export_function_kwargs(path.as_ptr(), closure, args.0, kwargs.0, shapeless)
        }
    });
    // SAFETY: owned handle, freed once.
    unsafe { sys::mlx_closure_kwargs_free(closure) };
    check(code?)
}

/// A function loaded from an `.mlxfn` file (`mx.export_function` in Python,
/// [`Function::export`] or [`export_function_kwargs`]).
///
/// Arrays the function captured when it was exported are stored in the file and part of the
/// function. Arrays passed as arguments are not: a graph exported with its weights as keyword
/// arguments is called with them ([`ImportedFunction::call_kwargs`]) or bound to them once
/// ([`ImportedFunction::bind`]).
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

    /// Calls the function with positional `args` and keyword arguments `kwargs`. Names,
    /// shapes and dtypes must match an exported signature.
    pub fn call_kwargs(
        &self,
        args: &[&Array],
        kwargs: &BTreeMap<String, Array>,
    ) -> Result<Vec<Array>> {
        self.apply_kwargs(args, &ArrayMap::from_arrays(kwargs)?)
    }

    fn apply_kwargs(&self, args: &[&Array], kwargs: &ArrayMap) -> Result<Vec<Array>> {
        error::init();
        let input = VectorArray::from_arrays(args);
        let mut output = VectorArray::new();
        // SAFETY: valid handles; `output` is filled by mlx.
        check(unsafe {
            sys::mlx_imported_function_apply_kwargs(&mut output.0, self.raw, input.0, kwargs.0)
        })?;
        output.to_arrays()
    }

    /// Wraps the imported function in a [`Function`], e.g. to [`Function::compile`] it.
    pub fn into_function(self) -> Function {
        Function::new(move |args| self.call(&args.iter().collect::<Vec<_>>()))
    }

    /// A [`Function`] of the positional arguments that passes `kwargs` (e.g. weights) as
    /// keyword arguments on every call.
    ///
    /// Evaluate `kwargs` first when the function will be compiled: compilation treats them
    /// as constants, and the graph producing an unevaluated array (e.g. reading it from a
    /// file) would become part of the compiled function.
    pub fn bind(self, kwargs: &BTreeMap<String, Array>) -> Result<Function> {
        let kwargs = ArrayMap::from_arrays(kwargs)?;
        Ok(Function::new(move |args| {
            self.apply_kwargs(&args.iter().collect::<Vec<_>>(), &kwargs)
        }))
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
