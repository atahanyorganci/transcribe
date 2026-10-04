use std::{cell::RefCell, ffi::c_void, ptr::NonNull};

use block2::StackBlock;
use objc2::{AnyThread, rc::Retained};
use objc2_core_ml::{MLMultiArray, MLMultiArrayDataType};
use objc2_foundation::{NSArray, NSInteger, NSNumber};

use crate::{Error, Result, error::check};

/// Element type of a [`MultiArray`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Float16,
    Float32,
    Float64,
    Int32,
}

impl DataType {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::Float16 => 2,
            Self::Float32 | Self::Int32 => 4,
            Self::Float64 => 8,
        }
    }

    pub(crate) fn to_ml(self) -> MLMultiArrayDataType {
        match self {
            Self::Float16 => MLMultiArrayDataType::Float16,
            Self::Float32 => MLMultiArrayDataType::Float32,
            Self::Float64 => MLMultiArrayDataType::Float64,
            Self::Int32 => MLMultiArrayDataType::Int32,
        }
    }

    pub(crate) fn from_ml(value: MLMultiArrayDataType) -> Result<Self> {
        Ok(match value {
            MLMultiArrayDataType::Float16 => Self::Float16,
            MLMultiArrayDataType::Float32 => Self::Float32,
            MLMultiArrayDataType::Float64 => Self::Float64,
            MLMultiArrayDataType::Int32 => Self::Int32,
            other => return Err(Error::UnsupportedDataType(other.0)),
        })
    }
}

#[repr(C)]
struct VImageBuffer {
    data: *mut c_void,
    height: usize,
    width: usize,
    row_bytes: usize,
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vImageConvert_Planar16FtoPlanarF(
        source: *const VImageBuffer,
        destination: *const VImageBuffer,
        flags: u32,
    ) -> isize;
}

/// Converts half-precision floats to `f32` with Accelerate's vectorized conversion (exact,
/// as [`F16::to_f32`]).
pub fn f16_to_f32(source: &[F16], destination: &mut [f32]) {
    assert_eq!(source.len(), destination.len(), "lengths differ");
    for (from, to) in source.chunks(1 << 20).zip(destination.chunks_mut(1 << 20)) {
        let (source, destination) = (
            VImageBuffer {
                data: from.as_ptr().cast_mut().cast(),
                height: 1,
                width: from.len(),
                row_bytes: size_of_val(from),
            },
            VImageBuffer {
                data: to.as_mut_ptr().cast(),
                height: 1,
                width: to.len(),
                row_bytes: size_of_val(to),
            },
        );
        // SAFETY: both buffers are one row of `len` valid elements; vImage reads the
        // source and writes the destination only.
        let status = unsafe { vImageConvert_Planar16FtoPlanarF(&source, &destination, 0) };
        assert_eq!(status, 0, "vImageConvert_Planar16FtoPlanarF failed");
    }
}

/// An IEEE 754 half-precision float, stored as its bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    /// Rounds to nearest, ties to even; overflow gives infinity.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32;
        let mantissa = bits & 0x7f_ffff;
        if exponent == 0xff {
            // Infinity or NaN (keep NaN quiet).
            let nan = if mantissa != 0 { 0x200 } else { 0 };
            return Self(sign | 0x7c00 | nan);
        }
        let unbiased = exponent - 127;
        if unbiased > 15 {
            return Self(sign | 0x7c00);
        }
        if unbiased >= -14 {
            // Normal: 10 mantissa bits, round to nearest even on the 13 dropped bits.
            let half = ((unbiased + 15) as u32) << 10 | (mantissa >> 13);
            let rest = mantissa & 0x1fff;
            let round = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
            return Self(sign | (half + u32::from(round)) as u16);
        }
        if unbiased < -25 {
            return Self(sign);
        }
        // Subnormal: value = m × 2^-24 with the implicit bit restored.
        let full = mantissa | 0x80_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half = full >> shift;
        let rest = full & ((1 << shift) - 1);
        let midpoint = 1 << (shift - 1);
        let round = rest > midpoint || (rest == midpoint && half & 1 == 1);
        Self(sign | (half + u32::from(round)) as u16)
    }

    pub fn to_f32(self) -> f32 {
        let bits = u32::from(self.0);
        let sign = (bits & 0x8000) << 16;
        let exponent = (bits >> 10) & 0x1f;
        let mantissa = bits & 0x3ff;
        let value = match exponent {
            0 if mantissa == 0 => sign,
            0 => {
                // Subnormal: normalize.
                let shift = mantissa.leading_zeros() - 21;
                let mantissa = (mantissa << shift) & 0x3ff;
                sign | ((113 - shift) << 23) | (mantissa << 13)
            }
            0x1f => sign | 0x7f80_0000 | (mantissa << 13),
            _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
        };
        f32::from_bits(value)
    }
}

impl From<f32> for F16 {
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl From<F16> for f32 {
    fn from(value: F16) -> Self {
        value.to_f32()
    }
}

/// Host types that are [`MultiArray`] elements.
///
/// # Safety
///
/// `Self` must have the size and bit layout of [`Element::DATA_TYPE`].
pub unsafe trait Element: Copy + 'static {
    const DATA_TYPE: DataType;

    /// The value whose bits are all zero.
    fn zeroed() -> Self {
        // SAFETY: every `Element` is a number whose all-zero bits are zero.
        unsafe { std::mem::zeroed() }
    }
}

// SAFETY: matching size and layout.
unsafe impl Element for F16 {
    const DATA_TYPE: DataType = DataType::Float16;
}
// SAFETY: matching size and layout.
unsafe impl Element for f32 {
    const DATA_TYPE: DataType = DataType::Float32;
}
// SAFETY: matching size and layout.
unsafe impl Element for f64 {
    const DATA_TYPE: DataType = DataType::Float64;
}
// SAFETY: matching size and layout.
unsafe impl Element for i32 {
    const DATA_TYPE: DataType = DataType::Int32;
}

/// An `MLMultiArray`: a model input, output or state buffer.
#[derive(Clone)]
pub struct MultiArray {
    inner: Retained<MLMultiArray>,
}

// SAFETY: `MLMultiArray` is a reference-counted Objective-C object without thread affinity;
// `MultiArray` is not `Sync`, so its buffer is never accessed from two threads at once.
unsafe impl Send for MultiArray {}

impl std::fmt::Debug for MultiArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiArray")
            .field("shape", &self.shape())
            .field("strides", &self.strides())
            .field("data_type", &self.data_type())
            .finish()
    }
}

fn numbers(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let numbers: Vec<Retained<NSNumber>> = values
        .iter()
        .map(|&v| NSNumber::numberWithInteger(v as isize))
        .collect();
    NSArray::from_retained_slice(&numbers)
}

fn integers(values: &NSArray<NSNumber>) -> Vec<usize> {
    values.iter().map(|n| n.integerValue() as usize).collect()
}

/// Calls `f(index, offset)` for every element in row-major order, `offset` being its
/// position in a buffer with `strides` (elements); contiguous rows are visited as runs:
/// `f(first_index, first_offset, run_length)` with the last axis contiguous.
fn for_each_row(shape: &[usize], strides: &[usize], mut f: impl FnMut(usize, usize, usize)) {
    let len: usize = shape.iter().product();
    if len == 0 {
        return;
    }
    let Some((&inner, outer)) = shape.split_last() else {
        f(0, 0, 1); // a scalar
        return;
    };
    let inner_stride = strides[shape.len() - 1];
    let mut position = vec![0usize; outer.len()];
    let mut index = 0;
    loop {
        let offset: usize = position.iter().zip(strides).map(|(i, s)| i * s).sum();
        if inner_stride == 1 {
            f(index, offset, inner);
        } else {
            for k in 0..inner {
                f(index + k, offset + k * inner_stride, 1);
            }
        }
        index += inner;
        let mut axis = outer.len();
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            position[axis] += 1;
            if position[axis] < outer[axis] {
                break;
            }
            position[axis] = 0;
        }
    }
}

/// Like [`for_each_row`] for two buffers with the same shape and their own strides:
/// `f(offset_a, offset_b, run)` for runs that are contiguous in both.
fn for_each_row_pair(
    shape: &[usize],
    a: &[usize],
    b: &[usize],
    mut f: impl FnMut(usize, usize, usize),
) {
    if shape.contains(&0) {
        return;
    }
    let Some((&inner, outer)) = shape.split_last() else {
        f(0, 0, 1);
        return;
    };
    let last = shape.len() - 1;
    let contiguous = a[last] == 1 && b[last] == 1;
    let mut position = vec![0usize; outer.len()];
    loop {
        let offset =
            |strides: &[usize]| -> usize { position.iter().zip(strides).map(|(i, s)| i * s).sum() };
        let (oa, ob) = (offset(a), offset(b));
        if contiguous {
            f(oa, ob, inner);
        } else {
            for k in 0..inner {
                f(oa + k * a[last], ob + k * b[last], 1);
            }
        }
        let mut axis = outer.len();
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            position[axis] += 1;
            if position[axis] < outer[axis] {
                break;
            }
            position[axis] = 0;
        }
    }
}

/// Row-major strides (elements) of `shape`.
fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    strides
}

impl MultiArray {
    pub(crate) fn from_raw(inner: Retained<MLMultiArray>) -> Self {
        Self { inner }
    }

    pub(crate) fn as_raw(&self) -> &MLMultiArray {
        &self.inner
    }

    /// A zero-filled, C-contiguous array.
    pub fn zeros(shape: &[usize], data_type: DataType) -> Result<Self> {
        // SAFETY: a freshly allocated array of `prod(shape)` elements of `data_type`.
        let inner = check(
            unsafe {
                MLMultiArray::initWithShape_dataType_error(
                    MLMultiArray::alloc(),
                    &numbers(shape),
                    data_type.to_ml(),
                )
            },
            || format!("creating a {data_type:?} multi-array of shape {shape:?}"),
        )?;
        let array = Self { inner };
        array.with_bytes_mut(|bytes, _| bytes.fill(0));
        Ok(array)
    }

    /// A C-contiguous array holding `data` (row-major) in `shape`.
    pub fn from_slice<T: Element>(data: &[T], shape: &[usize]) -> Result<Self> {
        let len: usize = shape.iter().product();
        if len != data.len() {
            return Err(Error::ShapeMismatch {
                len: data.len(),
                shape: shape.to_vec(),
            });
        }
        let array = Self::zeros(shape, T::DATA_TYPE)?;
        array.write(data)?;
        Ok(array)
    }

    pub fn shape(&self) -> Vec<usize> {
        // SAFETY: property read.
        integers(&*unsafe { self.inner.shape() })
    }

    /// Strides in elements.
    pub fn strides(&self) -> Vec<usize> {
        // SAFETY: property read.
        integers(&*unsafe { self.inner.strides() })
    }

    pub fn data_type(&self) -> Result<DataType> {
        // SAFETY: property read.
        DataType::from_ml(unsafe { self.inner.dataType() })
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Runs `f` on the whole backing buffer (bytes) and the strides (elements) to use with it.
    fn with_bytes_mut<R>(&self, f: impl FnOnce(&mut [u8], &[usize]) -> R) -> R {
        let f = RefCell::new(Some(f));
        let result = RefCell::new(None);
        let block = StackBlock::new(
            |ptr: NonNull<c_void>, size: NSInteger, strides: NonNull<NSArray<NSNumber>>| {
                if let Some(f) = f.borrow_mut().take() {
                    // SAFETY: Core ML passes the buffer of `size` bytes and its strides,
                    // valid for the duration of the handler.
                    let (bytes, strides) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(
                                ptr.as_ptr().cast::<u8>(),
                                size as usize,
                            ),
                            integers(strides.as_ref()),
                        )
                    };
                    *result.borrow_mut() = Some(f(bytes, &strides));
                }
            },
        );
        // SAFETY: the handler is called synchronously, once.
        unsafe { self.inner.getMutableBytesWithHandler(&block) };
        result
            .into_inner()
            .expect("getMutableBytesWithHandler did not call its handler")
    }

    /// Runs `f` on the whole backing buffer (bytes), read-only.
    fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        let f = RefCell::new(Some(f));
        let result = RefCell::new(None);
        let block = StackBlock::new(|ptr: NonNull<c_void>, size: NSInteger| {
            if let Some(f) = f.borrow_mut().take() {
                // SAFETY: Core ML passes the buffer of `size` bytes, valid for the handler.
                let bytes =
                    unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), size as usize) };
                *result.borrow_mut() = Some(f(bytes));
            }
        });
        // SAFETY: the handler is called synchronously, once.
        unsafe { self.inner.getBytesWithHandler(&block) };
        result
            .into_inner()
            .expect("getBytesWithHandler did not call its handler")
    }

    fn check_type<T: Element>(&self) -> Result<()> {
        let actual = self.data_type()?;
        if actual != T::DATA_TYPE {
            return Err(Error::DataTypeMismatch {
                expected: T::DATA_TYPE,
                actual,
            });
        }
        Ok(())
    }

    /// Overwrites the elements with `data` (row-major), whatever the strides.
    pub fn write<T: Element>(&self, data: &[T]) -> Result<()> {
        self.check_type::<T>()?;
        let shape = self.shape();
        if shape.iter().product::<usize>() != data.len() {
            return Err(Error::ShapeMismatch {
                len: data.len(),
                shape,
            });
        }
        self.with_bytes_mut(|bytes, strides| {
            let base = bytes.as_mut_ptr().cast::<T>();
            let capacity = bytes.len() / size_of::<T>();
            for_each_row(&shape, strides, |index, offset, run| {
                assert!(offset + run <= capacity, "multi-array stride out of bounds");
                // SAFETY: in bounds (checked); `T` has the array's element layout.
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr().add(index), base.add(offset), run)
                };
            });
        });
        Ok(())
    }

    /// Overwrites the first `data.len()` elements (row-major) with `data` and the rest with
    /// zeros, in one pass: an input padded in place, without a padded copy of `data`. `T`
    /// must be the data type; `data` at most as long as the array.
    pub fn write_padded<T: Element>(&self, data: &[T]) -> Result<()> {
        self.check_type::<T>()?;
        let shape = self.shape();
        let len: usize = shape.iter().product();
        if data.len() > len {
            return Err(Error::ShapeMismatch {
                len: data.len(),
                shape,
            });
        }
        if self.strides() != contiguous_strides(&shape) {
            let mut padded = vec![T::zeroed(); len];
            padded[..data.len()].copy_from_slice(data);
            return self.write(&padded);
        }
        self.with_bytes_mut(|bytes, _| {
            let head = size_of_val(data);
            // SAFETY: `T` has the array's element layout; `data` is plain old data.
            let source = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), head) };
            bytes[..head].copy_from_slice(source);
            bytes[head..len * size_of::<T>()].fill(0);
        });
        Ok(())
    }

    /// The elements in row-major order; `T` must be the array's data type.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        self.check_type::<T>()?;
        let shape = self.shape();
        let strides = self.strides();
        let len: usize = shape.iter().product();
        Ok(self.with_bytes(|bytes| {
            let base = bytes.as_ptr().cast::<T>();
            let capacity = bytes.len() / size_of::<T>();
            let mut out = Vec::<T>::with_capacity(len);
            for_each_row(&shape, &strides, |index, offset, run| {
                assert!(offset + run <= capacity, "multi-array stride out of bounds");
                // SAFETY: in bounds (checked); `out` has room for `len` elements and every
                // index below `len` is written exactly once before `set_len`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        base.add(offset),
                        out.as_mut_ptr().add(index),
                        run,
                    )
                };
            });
            // SAFETY: all `len` elements were written above.
            unsafe { out.set_len(len) };
            out
        }))
    }

    /// The elements in row-major order as `f32`, converted from any data type.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.read_f32_into(&mut out)?;
        Ok(out)
    }

    /// [`MultiArray::to_f32`] into `out` (cleared first), which keeps its allocation from
    /// call to call. Contiguous float16 arrays convert with Accelerate.
    pub fn read_f32_into(&self, out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        let data_type = self.data_type()?;
        if data_type == DataType::Float16 {
            let shape = self.shape();
            let len: usize = shape.iter().product();
            if self.strides() == contiguous_strides(&shape) {
                out.resize(len, 0.0);
                self.with_bytes(|bytes| {
                    // SAFETY: a contiguous float16 buffer of at least `len` elements; `F16`
                    // is `repr(transparent)` over `u16`, and Core ML aligns its buffers.
                    let source =
                        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<F16>(), len) };
                    f16_to_f32(source, out);
                });
                return Ok(());
            }
        }
        out.extend(match data_type {
            DataType::Float32 => self.to_vec::<f32>()?,
            DataType::Float16 => self.to_vec::<F16>()?.into_iter().map(F16::to_f32).collect(),
            DataType::Float64 => self
                .to_vec::<f64>()?
                .into_iter()
                .map(|v| v as f32)
                .collect(),
            DataType::Int32 => self
                .to_vec::<i32>()?
                .into_iter()
                .map(|v| v as f32)
                .collect(),
        });
        Ok(())
    }

    /// Copies the elements into the leading region of `destination`
    /// (`destination[..n0, ..n1, …]` for this array's shape `[n0, n1, …]`), which must have
    /// the same rank and data type and be at least as large on every axis. The rest of
    /// `destination` is left as it is.
    pub fn copy_into_region(&self, destination: &MultiArray) -> Result<()> {
        let data_type = self.data_type()?;
        let other = destination.data_type()?;
        if data_type != other {
            return Err(Error::DataTypeMismatch {
                expected: other,
                actual: data_type,
            });
        }
        let shape = self.shape();
        let bounds = destination.shape();
        if shape.len() != bounds.len() || shape.iter().zip(&bounds).any(|(a, b)| a > b) {
            return Err(Error::ShapeMismatch {
                len: shape.iter().product(),
                shape: bounds,
            });
        }
        let source_strides = self.strides();
        let size = data_type.size();
        self.with_bytes(|source| {
            destination.with_bytes_mut(|target, target_strides| {
                for_each_row_pair(&shape, &source_strides, target_strides, |from, to, run| {
                    let (from, to, bytes) = (from * size, to * size, run * size);
                    target[to..to + bytes].copy_from_slice(&source[from..from + bytes]);
                });
            })
        });
        Ok(())
    }

    /// Copies the elements into `destination`, converting the data type and strides
    /// (`transferToMultiArray`). The shapes must be equal.
    pub fn copy_to(&self, destination: &MultiArray) -> Result<()> {
        let (shape, other) = (self.shape(), destination.shape());
        if shape != other {
            return Err(Error::ShapeMismatch {
                len: shape.iter().product(),
                shape: other,
            });
        }
        // SAFETY: two valid arrays of the same shape.
        unsafe { self.inner.transferToMultiArray(&destination.inner) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips_and_rounds_to_nearest_even() {
        for bits in 0..=u16::MAX {
            let half = F16(bits);
            let value = half.to_f32();
            if value.is_nan() {
                assert!(F16::from_f32(value).to_f32().is_nan());
            } else {
                assert_eq!(F16::from_f32(value), half, "bits {bits:#06x} ({value})");
            }
        }
        assert_eq!(F16::from_f32(1.0).0, 0x3c00);
        assert_eq!(F16::from_f32(65504.0).0, 0x7bff);
        assert_eq!(F16::from_f32(65520.0).0, 0x7c00); // rounds up to infinity
        assert_eq!(F16::from_f32(1.0 + 2f32.powi(-11)).0, 0x3c00); // tie, to even
        assert_eq!(F16::from_f32(1.0 + 3.0 * 2f32.powi(-11)).0, 0x3c02); // tie, to even
        assert_eq!(F16::from_f32(2f32.powi(-24)).0, 0x0001); // smallest subnormal
        assert_eq!(F16::from_f32(2f32.powi(-26)).0, 0x0000);
        assert_eq!(F16::from_f32(-0.0).0, 0x8000);
    }

    #[test]
    fn accelerate_converts_f16_exactly() {
        let all: Vec<F16> = (0..=u16::MAX).map(F16).collect();
        let mut fast = vec![0f32; all.len()];
        f16_to_f32(&all, &mut fast);
        for (half, fast) in all.iter().zip(&fast) {
            let slow = half.to_f32();
            assert!(
                slow.to_bits() == fast.to_bits() || (slow.is_nan() && fast.is_nan()),
                "{:#06x}: {slow} vs {fast}",
                half.0
            );
        }
        assert_eq!(contiguous_strides(&[2, 3, 4]), [12, 4, 1]);
        assert_eq!(contiguous_strides(&[5]), [1]);
    }

    #[test]
    fn rows_follow_strides() {
        let mut seen = Vec::new();
        for_each_row(&[2, 3], &[4, 1], |i, o, n| seen.push((i, o, n)));
        assert_eq!(seen, [(0, 0, 3), (3, 4, 3)]);
        seen.clear();
        for_each_row(&[2, 2], &[1, 2], |i, o, n| seen.push((i, o, n)));
        assert_eq!(seen, [(0, 0, 1), (1, 2, 1), (2, 1, 1), (3, 3, 1)]);
    }

    #[test]
    fn multi_arrays_hold_host_data() {
        let data: Vec<f32> = (0..6).map(|v| v as f32 * 0.5).collect();
        let array = MultiArray::from_slice(&data, &[2, 3]).unwrap();
        assert_eq!(array.shape(), [2, 3]);
        assert_eq!(array.data_type().unwrap(), DataType::Float32);
        assert_eq!(array.to_vec::<f32>().unwrap(), data);
        assert!(array.to_vec::<i32>().is_err());
        let half = MultiArray::zeros(&[2, 3], DataType::Float16).unwrap();
        array.copy_to(&half).unwrap();
        assert_eq!(half.to_f32().unwrap(), data);
        let ints = MultiArray::from_slice(&[7i32, -1], &[2]).unwrap();
        assert_eq!(ints.to_f32().unwrap(), [7.0, -1.0]);
        let big = MultiArray::from_slice(&[9f32; 12], &[3, 4]).unwrap();
        array.copy_into_region(&big).unwrap();
        assert_eq!(
            big.to_vec::<f32>().unwrap(),
            [0.0, 0.5, 1.0, 9.0, 1.5, 2.0, 2.5, 9.0, 9.0, 9.0, 9.0, 9.0]
        );
        assert!(
            big.copy_into_region(&array).is_err(),
            "larger than the destination"
        );
        assert!(array.copy_into_region(&half).is_err(), "data type");
        let padded = MultiArray::from_slice(&[9f32; 5], &[5]).unwrap();
        padded.write_padded(&[1f32, 2.0]).unwrap();
        assert_eq!(padded.to_vec::<f32>().unwrap(), [1.0, 2.0, 0.0, 0.0, 0.0]);
        assert!(
            padded.write_padded(&[1f32; 6]).is_err(),
            "longer than the array"
        );
        assert!(padded.write_padded(&[1i32]).is_err(), "data type");
        assert!(ints.copy_into_region(&big).is_err(), "rank and data type");
        assert!(MultiArray::from_slice(&data, &[4]).is_err());
    }
}
