use std::{ffi::c_int, fmt};

use crate::{
    Stream,
    error::{self, Error, Result, check},
    sys,
};

/// Element type of an [`Array`] (`mlx_dtype`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
    BF16,
    C64,
}

impl Dtype {
    const ALL: [Self; 14] = [
        Self::Bool,
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F16,
        Self::F32,
        Self::F64,
        Self::BF16,
        Self::C64,
    ];

    /// NumPy/MLX spelling: `float32`, `float16`, `bfloat16`, `int32`, …
    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::U64 => "uint64",
            Self::I8 => "int8",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::F16 => "float16",
            Self::F32 => "float32",
            Self::F64 => "float64",
            Self::BF16 => "bfloat16",
            Self::C64 => "complex64",
        }
    }

    /// Parses [`Dtype::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|dtype| dtype.name() == name)
    }

    pub(crate) fn raw(self) -> sys::mlx_dtype {
        self as sys::mlx_dtype
    }

    pub(crate) fn from_raw(raw: sys::mlx_dtype) -> Self {
        Self::ALL[usize::try_from(raw).expect("valid mlx_dtype")]
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Rust scalar types that map to an MLX [`Dtype`].
pub trait Element: Copy + sealed::Sealed + 'static {
    const DTYPE: Dtype;
    #[doc(hidden)]
    unsafe fn item(arr: sys::mlx_array) -> Result<Self>;
    #[doc(hidden)]
    unsafe fn data(arr: sys::mlx_array) -> *const Self;
}

macro_rules! element {
    ($($ty:ty => $dtype:ident, $item:ident, $data:ident;)*) => {$(
        impl sealed::Sealed for $ty {}
        impl Element for $ty {
            const DTYPE: Dtype = Dtype::$dtype;
            unsafe fn item(arr: sys::mlx_array) -> Result<Self> {
                let mut value = <$ty>::default();
                // SAFETY: valid handle and out pointer; the caller checked the dtype.
                check(unsafe { sys::$item(&mut value, arr) })?;
                Ok(value)
            }
            unsafe fn data(arr: sys::mlx_array) -> *const Self {
                // SAFETY: valid, evaluated handle.
                unsafe { sys::$data(arr) }
            }
        }
    )*};
}

element! {
    bool => Bool, mlx_array_item_bool, mlx_array_data_bool;
    u8 => U8, mlx_array_item_uint8, mlx_array_data_uint8;
    u16 => U16, mlx_array_item_uint16, mlx_array_data_uint16;
    u32 => U32, mlx_array_item_uint32, mlx_array_data_uint32;
    u64 => U64, mlx_array_item_uint64, mlx_array_data_uint64;
    i8 => I8, mlx_array_item_int8, mlx_array_data_int8;
    i16 => I16, mlx_array_item_int16, mlx_array_data_int16;
    i32 => I32, mlx_array_item_int32, mlx_array_data_int32;
    i64 => I64, mlx_array_item_int64, mlx_array_data_int64;
    f32 => F32, mlx_array_item_float32, mlx_array_data_float32;
    f64 => F64, mlx_array_item_float64, mlx_array_data_float64;
}

/// An MLX array: a reference-counted handle to a (possibly not yet computed) tensor.
///
/// MLX is lazy: operations build a graph and nothing runs until the array is evaluated
/// ([`Array::eval`], [`crate::eval`]) or read ([`Array::item`], [`Array::to_vec`]).
/// Cloning is cheap and shares the underlying data.
///
/// Arrays are neither `Send` nor `Sync`: MLX graphs must be built and evaluated from one
/// thread. Create models on the thread that runs them.
pub struct Array {
    pub(crate) raw: sys::mlx_array,
}

impl Array {
    /// Takes ownership of a handle returned by mlx-c.
    pub(crate) fn from_raw(raw: sys::mlx_array) -> Result<Self> {
        if raw.ctx.is_null() {
            Err(error::take())
        } else {
            Ok(Self { raw })
        }
    }

    /// Calls an mlx-c function that writes a new array into its `res` out-parameter.
    pub(crate) fn try_from_op(op: impl FnOnce(*mut sys::mlx_array) -> c_int) -> Result<Self> {
        error::init();
        // SAFETY: a fresh empty handle for the out-parameter; freed on drop.
        let mut out = Self {
            raw: unsafe { sys::mlx_array_new() },
        };
        check(op(&mut out.raw))?;
        Ok(out)
    }

    /// Copies `data` into a new array of the given `shape` (row-major).
    pub fn from_slice<T: Element>(data: &[T], shape: &[i32]) -> Result<Self> {
        error::init();
        let expected = shape
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(usize::MAX))
            .product::<usize>();
        if expected != data.len() {
            return Err(Error::ShapeMismatch {
                len: data.len(),
                shape: shape.to_vec(),
            });
        }
        // SAFETY: `data` holds `prod(shape)` elements of `T::DTYPE`; mlx copies it.
        Self::from_raw(unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                c_int::try_from(shape.len()).expect("rank fits in i32"),
                T::DTYPE.raw(),
            )
        })
    }

    /// A 0-dimensional array holding `value`.
    pub fn scalar<T: Element>(value: T) -> Result<Self> {
        Self::from_slice(&[value], &[])
    }

    /// An array of zeros, computed on `stream`.
    pub fn zeros(shape: &[i32], dtype: Dtype, stream: &Stream) -> Result<Self> {
        // SAFETY: valid shape pointer and stream.
        Self::try_from_op(|res| unsafe {
            sys::mlx_zeros(res, shape.as_ptr(), shape.len(), dtype.raw(), stream.raw)
        })
    }

    pub fn shape(&self) -> Vec<i32> {
        // SAFETY: the shape pointer is valid for `ndim` elements while `self` lives.
        unsafe {
            let ndim = sys::mlx_array_ndim(self.raw);
            if ndim == 0 {
                return Vec::new();
            }
            std::slice::from_raw_parts(sys::mlx_array_shape(self.raw), ndim).to_vec()
        }
    }

    pub fn ndim(&self) -> usize {
        // SAFETY: valid handle.
        unsafe { sys::mlx_array_ndim(self.raw) }
    }

    /// Number of elements.
    pub fn size(&self) -> usize {
        // SAFETY: valid handle.
        unsafe { sys::mlx_array_size(self.raw) }
    }

    pub fn dtype(&self) -> Dtype {
        // SAFETY: valid handle.
        Dtype::from_raw(unsafe { sys::mlx_array_dtype(self.raw) })
    }

    /// Computes the array (and the graph it depends on).
    pub fn eval(&self) -> Result<()> {
        error::init();
        // SAFETY: valid handle.
        check(unsafe { sys::mlx_array_eval(self.raw) })
    }

    fn require<T: Element>(&self) -> Result<()> {
        if self.dtype() == T::DTYPE {
            Ok(())
        } else {
            Err(Error::DtypeMismatch {
                expected: T::DTYPE,
                actual: self.dtype(),
            })
        }
    }

    /// The value of a single-element array (evaluates it).
    pub fn item<T: Element>(&self) -> Result<T> {
        error::init();
        self.require::<T>()?;
        // SAFETY: dtype checked; mlx evaluates before reading.
        unsafe { T::item(self.raw) }
    }

    /// Copies the elements to the host in row-major order (evaluates the array).
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        self.require::<T>()?;
        // Views (transposes, slices) are not row-major in memory; copy them first.
        let stream = Stream::current()?;
        // SAFETY: valid handles.
        let contiguous = Self::try_from_op(|res| unsafe {
            sys::mlx_contiguous(res, self.raw, false, stream.raw)
        })?;
        contiguous.eval()?;
        let len = contiguous.size();
        // SAFETY: evaluated, row-contiguous array of `len` elements of `T`.
        unsafe {
            let data = T::data(contiguous.raw);
            if data.is_null() {
                return Err(error::take());
            }
            Ok(std::slice::from_raw_parts(data, len).to_vec())
        }
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        // SAFETY: adds a reference to the same array in a fresh handle.
        unsafe {
            let mut raw = sys::mlx_array_new();
            sys::mlx_array_set(&mut raw, self.raw);
            Self { raw }
        }
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed once.
        unsafe { sys::mlx_array_free(self.raw) };
    }
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Array")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .finish()
    }
}

/// Owned `mlx_vector_array`, used to pass argument lists to and from mlx-c.
pub(crate) struct VectorArray(pub(crate) sys::mlx_vector_array);

impl VectorArray {
    pub(crate) fn new() -> Self {
        // SAFETY: fresh empty vector, freed on drop.
        Self(unsafe { sys::mlx_vector_array_new() })
    }

    pub(crate) fn from_arrays(arrays: &[&Array]) -> Self {
        let raw: Vec<sys::mlx_array> = arrays.iter().map(|a| a.raw).collect();
        // SAFETY: the vector copies (adds references to) every handle.
        Self(unsafe { sys::mlx_vector_array_new_data(raw.as_ptr(), raw.len()) })
    }

    /// New handles for every element.
    pub(crate) fn to_arrays(&self) -> Result<Vec<Array>> {
        // SAFETY: owned, valid vector.
        unsafe { read_vector(self.0) }
    }
}

/// New handles for every element of a vector owned elsewhere.
///
/// # Safety
/// `raw` must be a valid `mlx_vector_array` for the duration of the call.
pub(crate) unsafe fn read_vector(raw: sys::mlx_vector_array) -> Result<Vec<Array>> {
    // SAFETY: indices are in range; each `get` fills a fresh handle.
    unsafe {
        (0..sys::mlx_vector_array_size(raw))
            .map(|i| Array::try_from_op(|res| sys::mlx_vector_array_get(res, raw, i)))
            .collect()
    }
}

impl Drop for VectorArray {
    fn drop(&mut self) {
        // SAFETY: owned vector, freed once.
        unsafe { sys::mlx_vector_array_free(self.0) };
    }
}
