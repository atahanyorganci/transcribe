//! Array operations. Each builds a graph node on `stream`; nothing is computed until the
//! result is evaluated.

use std::ffi::c_int;

use crate::{Array, Dtype, Stream, error::Result, sys};

/// Element-wise `a + b` (with broadcasting).
pub fn add(a: &Array, b: &Array, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe { sys::mlx_add(res, a.raw, b.raw, stream.raw) })
}

/// Element-wise `a * b` (with broadcasting).
pub fn multiply(a: &Array, b: &Array, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe { sys::mlx_multiply(res, a.raw, b.raw, stream.raw) })
}

/// Matrix product (batched over leading dimensions).
pub fn matmul(a: &Array, b: &Array, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe { sys::mlx_matmul(res, a.raw, b.raw, stream.raw) })
}

/// Indices (`u32`) of the maxima along `axis` (negative counts from the end).
pub fn argmax(a: &Array, axis: i32, keepdims: bool, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe {
        sys::mlx_argmax_axis(res, a.raw, axis as c_int, keepdims, stream.raw)
    })
}

/// Converts the elements to `dtype`.
pub fn astype(a: &Array, dtype: Dtype, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe { sys::mlx_astype(res, a.raw, dtype.raw(), stream.raw) })
}

/// Same elements, new shape (`-1` infers one dimension).
pub fn reshape(a: &Array, shape: &[i32], stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles, shape pointer and stream.
    Array::try_from_op(|res| unsafe {
        sys::mlx_reshape(res, a.raw, shape.as_ptr(), shape.len(), stream.raw)
    })
}

/// A row-major copy of `a` (no copy if it already is).
pub fn contiguous(a: &Array, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe { sys::mlx_contiguous(res, a.raw, false, stream.raw) })
}

/// Softmax along `axis` (negative counts from the end), as `mx.softmax(a, axis)`.
pub fn softmax(a: &Array, axis: i32, stream: &Stream) -> Result<Array> {
    // SAFETY: valid handles and stream.
    Array::try_from_op(|res| unsafe {
        sys::mlx_softmax_axis(res, a.raw, axis as c_int, false, stream.raw)
    })
}

/// `a[start[0]..stop[0], start[1]..stop[1], …]` (one bound per dimension, step 1); a view
/// where possible.
pub fn slice(a: &Array, start: &[i32], stop: &[i32], stream: &Stream) -> Result<Array> {
    let strides = vec![1; start.len()];
    // SAFETY: valid handles, stream and bound arrays.
    Array::try_from_op(|res| unsafe {
        sys::mlx_slice(
            res,
            a.raw,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            stream.raw,
        )
    })
}
