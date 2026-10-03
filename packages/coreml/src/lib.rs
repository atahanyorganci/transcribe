//! Safe Rust bindings to the parts of [Core ML](https://developer.apple.com/documentation/coreml)
//! that running exported models needs, over the `objc2-core-ml` bindings.
//!
//! - [`Model`]: a compiled model (`.mlmodelc`, one function of a multifunction model) loaded
//!   for chosen [`ComputeUnits`]; predictions from named [`MultiArray`]s, with a [`State`]
//!   for stateful models;
//! - [`MultiArray`]: an `MLMultiArray` (float16, float32 or int32), host data in and out,
//!   strides handled;
//! - [`State`]: the state buffers of a stateful model, readable and writable between
//!   predictions;
//! - [`compute_plan`]: where Core ML plans to run each operation of a model (`MLComputePlan`).
//!
//! Core ML has no thread affinity: a [`Model`] can be created on one thread and used on
//! another. It is `Send` but not `Sync`: calls on one model are serialized by `&mut` access
//! of its owner, since concurrent predictions on one `MLModel` aren't documented as safe.
//! Every call runs in an autorelease pool, so threads without a run loop don't accumulate
//! Objective-C temporaries.
//!
//! The crate is empty on targets other than macOS.

#![cfg(target_os = "macos")]

mod array;
mod error;
mod model;
mod plan;

pub use array::{DataType, Element, F16, MultiArray, f16_to_f32};
pub use error::{Error, Result};
pub use model::{ComputeUnits, Feature, Model, ModelOptions, Outputs, State, compiled_models};
pub use plan::{Device, PlannedOperation, compute_plan};
