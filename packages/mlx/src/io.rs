//! Safetensors files: named arrays plus string metadata.

use std::{collections::BTreeMap, path::Path};

use crate::{
    Array, Stream,
    error::{self, Result, check},
    function::c_path,
    map::{ArrayMap, StringMap},
    sys,
};

/// The contents of a safetensors file.
#[derive(Debug)]
pub struct Safetensors {
    pub arrays: BTreeMap<String, Array>,
    pub metadata: BTreeMap<String, String>,
}

/// Opens a safetensors file. The arrays are lazy: their data is read from the file when they
/// are first evaluated, so the file must stay in place until then ([`crate::eval`] them to
/// load everything at once). `stream` is where loading runs; use a CPU stream.
pub fn load_safetensors(path: impl AsRef<Path>, stream: &Stream) -> Result<Safetensors> {
    error::init();
    let path = c_path(path.as_ref())?;
    let mut arrays = ArrayMap::new();
    let mut metadata = StringMap::new();
    // SAFETY: valid path and stream; the owned maps are filled in place and freed on drop.
    check(unsafe {
        sys::mlx_load_safetensors(&mut arrays.0, &mut metadata.0, path.as_ptr(), stream.raw)
    })?;
    Ok(Safetensors {
        arrays: arrays.to_arrays()?,
        metadata: metadata.to_strings()?,
    })
}

/// Writes `arrays` (evaluated first) and `metadata` to a safetensors file.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    error::init();
    let path = c_path(path.as_ref())?;
    let arrays = ArrayMap::from_arrays(arrays)?;
    let metadata = StringMap::from_strings(metadata)?;
    // SAFETY: valid path and maps.
    check(unsafe { sys::mlx_save_safetensors(path.as_ptr(), arrays.0, metadata.0) })
}
