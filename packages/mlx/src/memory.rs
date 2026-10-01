//! Memory statistics of MLX's allocator (bytes). On Apple silicon these are Metal buffers in
//! unified memory: arrays (weights, activations, caches) plus MLX's buffer cache.

use crate::{
    error::{self, Result, check},
    sys,
};

fn read(f: unsafe extern "C" fn(*mut usize) -> std::ffi::c_int) -> Result<usize> {
    error::init();
    let mut bytes = 0;
    // SAFETY: valid out pointer.
    check(unsafe { f(&mut bytes) })?;
    Ok(bytes)
}

/// Memory held by live arrays.
pub fn active() -> Result<usize> {
    read(sys::mlx_get_active_memory)
}

/// Highest [`active`] memory since start or [`reset_peak`].
pub fn peak() -> Result<usize> {
    read(sys::mlx_get_peak_memory)
}

/// Freed buffers MLX keeps for reuse.
pub fn cache() -> Result<usize> {
    read(sys::mlx_get_cache_memory)
}

pub fn reset_peak() -> Result<()> {
    error::init();
    // SAFETY: no arguments.
    check(unsafe { sys::mlx_reset_peak_memory() })
}

/// Releases the buffer cache.
pub fn clear_cache() -> Result<()> {
    error::init();
    // SAFETY: no arguments.
    check(unsafe { sys::mlx_clear_cache() })
}

/// Caps the buffer cache at `bytes` (process-wide) and returns the previous cap. MLX keeps
/// freed buffers for reuse, by default up to its memory limit; 0 disables reuse (every
/// allocation goes to Metal, which slows down graphs with many small temporaries).
pub fn set_cache_limit(bytes: usize) -> Result<usize> {
    error::init();
    let mut previous = 0;
    // SAFETY: valid out pointer.
    check(unsafe { sys::mlx_set_cache_limit(&mut previous, bytes) })?;
    Ok(previous)
}
