use std::{
    cell::RefCell,
    ffi::{CStr, c_char, c_int, c_void},
    path::PathBuf,
    sync::Once,
};

use crate::{Dtype, sys};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An error reported by MLX (C++ exception message).
    #[error("mlx: {0}")]
    Mlx(String),
    #[error("expected {expected:?} data, array holds {actual:?}")]
    DtypeMismatch { expected: Dtype, actual: Dtype },
    #[error("{len} elements do not match shape {shape:?}")]
    ShapeMismatch { len: usize, shape: Vec<i32> },
    #[error("invalid path {0}: must be valid UTF-8 without NUL bytes")]
    InvalidPath(PathBuf),
    #[error("invalid name {0:?}: must not contain NUL bytes")]
    InvalidName(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

thread_local! {
    /// Message of the last MLX error raised on this thread.
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    /// Error returned by a Rust closure called from MLX; MLX replaces it with a generic
    /// message when it rethrows, so it is kept here and reported instead.
    static CLOSURE_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

unsafe extern "C" fn record_error(msg: *const c_char, _data: *mut c_void) {
    let msg = if msg.is_null() {
        "unknown error".to_owned()
    } else {
        // SAFETY: mlx-c passes a NUL-terminated message valid for the call.
        unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    };
    LAST_ERROR.with(|e| *e.borrow_mut() = Some(msg));
}

/// Installs the error handler once. mlx-c's default handler prints the error and calls
/// `exit(-1)`; ours records it so every call can return a [`Result`].
pub(crate) fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        // SAFETY: the handler is a plain function without payload.
        unsafe { sys::mlx_set_error_handler(Some(record_error), std::ptr::null_mut(), None) };
    });
}

pub(crate) fn set_closure_error(message: String) {
    CLOSURE_ERROR.with(|e| *e.borrow_mut() = Some(message));
}

/// The error for a failed call on this thread.
pub(crate) fn take() -> Error {
    let mlx = LAST_ERROR.with(|e| e.borrow_mut().take());
    let closure = CLOSURE_ERROR.with(|e| e.borrow_mut().take());
    Error::Mlx(match (closure, mlx) {
        (Some(closure), _) => closure,
        (None, Some(mlx)) => mlx,
        (None, None) => "operation failed without an error message".to_owned(),
    })
}

/// Converts an mlx-c status code into a [`Result`].
pub(crate) fn check(code: c_int) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(take()) }
}
