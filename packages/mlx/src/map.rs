//! String-keyed maps of mlx-c (`mlx_map_string_to_array`, `mlx_map_string_to_string`), used
//! for keyword arguments and safetensors files. The public API takes and returns
//! [`BTreeMap`]s; these owned handles only exist at the C boundary.

use std::{
    collections::BTreeMap,
    ffi::{CStr, CString, c_char},
};

use crate::{
    Array,
    error::{self, Error, Result, check},
    sys,
};

/// mlx-c iterators return `2` at the end of the map.
const END: i32 = 2;

pub(crate) fn c_string(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::InvalidName(s.to_owned()))
}

/// Copies a NUL-terminated key or value owned by mlx-c.
///
/// # Safety
/// `ptr` must be null or a valid C string for the duration of the call.
unsafe fn read_str(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Owned `mlx_map_string_to_array`.
pub(crate) struct ArrayMap(pub(crate) sys::mlx_map_string_to_array);

impl ArrayMap {
    pub(crate) fn new() -> Self {
        // SAFETY: fresh empty map, freed on drop.
        Self(unsafe { sys::mlx_map_string_to_array_new() })
    }

    /// A map holding new references to `arrays`.
    pub(crate) fn from_arrays(arrays: &BTreeMap<String, Array>) -> Result<Self> {
        error::init();
        let map = Self::new();
        for (key, value) in arrays {
            let key = c_string(key)?;
            // SAFETY: valid map, key and array; the map adds a reference to the array.
            check(unsafe { sys::mlx_map_string_to_array_insert(map.0, key.as_ptr(), value.raw) })?;
        }
        Ok(map)
    }

    pub(crate) fn to_arrays(&self) -> Result<BTreeMap<String, Array>> {
        // SAFETY: owned, valid map.
        unsafe { read_array_map(self.0) }
    }
}

impl Drop for ArrayMap {
    fn drop(&mut self) {
        // SAFETY: owned map, freed once.
        unsafe { sys::mlx_map_string_to_array_free(self.0) };
    }
}

/// New handles for every entry of a map owned elsewhere.
///
/// # Safety
/// `raw` must be a valid `mlx_map_string_to_array` for the duration of the call.
pub(crate) unsafe fn read_array_map(
    raw: sys::mlx_map_string_to_array,
) -> Result<BTreeMap<String, Array>> {
    error::init();
    let mut out = BTreeMap::new();
    // SAFETY: the iterator borrows `raw`, which outlives it; it is freed below.
    unsafe {
        let it = sys::mlx_map_string_to_array_iterator_new(raw);
        let result = loop {
            let mut key: *const c_char = std::ptr::null();
            // A fresh handle for the value; freed by `Array`'s drop.
            let mut value = Array {
                raw: sys::mlx_array_new(),
            };
            match sys::mlx_map_string_to_array_iterator_next(&mut key, &mut value.raw, it) {
                0 => {
                    out.insert(read_str(key), value);
                }
                END => break Ok(out),
                _ => break Err(error::take()),
            }
        };
        sys::mlx_map_string_to_array_iterator_free(it);
        result
    }
}

/// Owned `mlx_map_string_to_string`.
pub(crate) struct StringMap(pub(crate) sys::mlx_map_string_to_string);

impl StringMap {
    pub(crate) fn new() -> Self {
        // SAFETY: fresh empty map, freed on drop.
        Self(unsafe { sys::mlx_map_string_to_string_new() })
    }

    pub(crate) fn from_strings(strings: &BTreeMap<String, String>) -> Result<Self> {
        error::init();
        let map = Self::new();
        for (key, value) in strings {
            let (key, value) = (c_string(key)?, c_string(value)?);
            // SAFETY: valid map and C strings; the map copies both.
            check(unsafe {
                sys::mlx_map_string_to_string_insert(map.0, key.as_ptr(), value.as_ptr())
            })?;
        }
        Ok(map)
    }

    pub(crate) fn to_strings(&self) -> Result<BTreeMap<String, String>> {
        error::init();
        let mut out = BTreeMap::new();
        // SAFETY: the iterator borrows the owned map, which outlives it; freed below.
        unsafe {
            let it = sys::mlx_map_string_to_string_iterator_new(self.0);
            let result = loop {
                let mut key: *const c_char = std::ptr::null();
                let mut value: *const c_char = std::ptr::null();
                match sys::mlx_map_string_to_string_iterator_next(&mut key, &mut value, it) {
                    0 => {
                        out.insert(read_str(key), read_str(value));
                    }
                    END => break Ok(out),
                    _ => break Err(error::take()),
                }
            };
            sys::mlx_map_string_to_string_iterator_free(it);
            result
        }
    }
}

impl Drop for StringMap {
    fn drop(&mut self) {
        // SAFETY: owned map, freed once.
        unsafe { sys::mlx_map_string_to_string_free(self.0) };
    }
}
