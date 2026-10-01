//! Safe Rust bindings to [MLX](https://github.com/ml-explore/mlx) through its C API, mlx-c.
//!
//! mlx-c (vendored in `vendor/mlx-c`) is compiled against a prebuilt MLX (`$MLX_DIR`, the
//! `mlx-metal` wheel provided by the Nix dev shell) and linked to its `libmlx.dylib`; MLX
//! loads its Metal kernels from the `mlx.metallib` next to that library.
//!
//! The API covers what running exported models needs:
//!
//! - [`Array`]: lazy, reference-counted tensors, host data in and out;
//! - [`ops`]: a few operations, each run on an explicit [`Stream`] of a [`Device`];
//! - [`eval`] / [`async_eval`]: computation of lazy graphs;
//! - [`ImportedFunction`]: graphs exported from Python with `mx.export_function`, called
//!   with positional and keyword arguments (e.g. weights, [`ImportedFunction::bind`]), and
//!   [`Function`]: closures that can be compiled or exported;
//! - [`load_safetensors`] / [`save_safetensors`]: named arrays (weights) on disk;
//! - [`runtime`]: the dedicated MLX thread ([`runtime::run`], [`runtime::Confined`]);
//! - [`memory`]: allocator statistics (active, peak, cache).
//!
//! Every fallible call returns [`Result`]; MLX's default behavior of printing the error and
//! calling `exit(-1)` is replaced by a handler that records it.
//!
//! MLX binds streams to threads and exported graphs refer to stream indices, so arrays and
//! functions are not `Send`: do MLX work on the MLX thread ([`runtime::run`]) and keep
//! long-lived state there with [`runtime::Confined`], whose handles are `Send + Sync`.
//!
//! The crate is empty on targets other than macOS.

#![cfg(target_os = "macos")]

mod array;
mod device;
mod error;
mod function;
mod io;
mod map;
pub mod memory;
pub mod ops;
pub mod runtime;
mod sys;
mod transforms;

use std::ffi::CStr;

pub use array::{Array, Dtype, Element};
pub use device::{Device, Stream};
pub use error::{Error, Result};
pub use function::{Function, ImportedFunction, export_function_kwargs};
pub use io::{Safetensors, load_safetensors, save_safetensors};
pub use transforms::{async_eval, eval};

/// Version of the linked MLX library, e.g. `0.32.3`.
pub fn version() -> Result<String> {
    error::init();
    // SAFETY: the string handle is filled by mlx, read, then freed.
    unsafe {
        let mut s = sys::mlx_string_new();
        let code = sys::mlx_version(&mut s);
        let version = (code == 0).then(|| {
            CStr::from_ptr(sys::mlx_string_data(s))
                .to_string_lossy()
                .into_owned()
        });
        sys::mlx_string_free(s);
        error::check(code)?;
        Ok(version.unwrap_or_default())
    }
}

/// Whether a Metal GPU is available.
pub fn metal_is_available() -> Result<bool> {
    error::init();
    let mut available = false;
    // SAFETY: valid out pointer.
    error::check(unsafe { sys::mlx_metal_is_available(&mut available) })?;
    Ok(available)
}
