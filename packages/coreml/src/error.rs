use std::path::PathBuf;

use objc2::rc::Retained;
use objc2_foundation::NSError;

use crate::DataType;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An error reported by Core ML (`NSError`), with what was being done.
    #[error("Core ML: {context}: {message}")]
    CoreMl { context: String, message: String },
    #[error("{0}: not a compiled Core ML model directory (.mlmodelc)")]
    NotAModel(PathBuf),
    #[error("expected {expected:?} data, the multi-array holds {actual:?}")]
    DataTypeMismatch {
        expected: DataType,
        actual: DataType,
    },
    #[error("unsupported multi-array data type {0}")]
    UnsupportedDataType(isize),
    #[error("{len} elements do not match shape {shape:?}")]
    ShapeMismatch { len: usize, shape: Vec<usize> },
    #[error("multi-array of shape {shape:?} is not contiguous (strides {strides:?})")]
    NotContiguous {
        shape: Vec<usize>,
        strides: Vec<usize>,
    },
    #[error("no feature `{0}`")]
    MissingFeature(String),
    #[error("feature `{0}` is not a multi-array")]
    NotAMultiArray(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub(crate) fn core_ml(context: impl Into<String>, error: &NSError) -> Self {
        Self::CoreMl {
            context: context.into(),
            message: error.localizedDescription().to_string(),
        }
    }
}

/// Maps an `NSError` result to [`Error::CoreMl`] with `context`.
pub(crate) fn check<T>(
    result: Result<T, Retained<NSError>>,
    context: impl FnOnce() -> String,
) -> Result<T> {
    result.map_err(|error| Error::core_ml(context(), &error))
}
