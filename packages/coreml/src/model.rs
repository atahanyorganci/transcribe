use std::{
    cell::RefCell,
    collections::BTreeSet,
    path::{Path, PathBuf},
    ptr::NonNull,
};

use block2::StackBlock;
use objc2::{
    AnyThread,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureDescription, MLFeatureProvider,
    MLFeatureType, MLFeatureValue, MLModel, MLModelConfiguration, MLMultiArray,
    MLPredictionOptions, MLState,
};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, NSURL};

use crate::{DataType, Element, Error, MultiArray, Result, error::check};

/// Which processors Core ML may run a model on (`MLComputeUnits`). The CPU is always
/// allowed: Core ML falls back to it for operations the other units don't support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComputeUnits {
    CpuOnly,
    CpuAndGpu,
    /// The Neural Engine (and the CPU).
    CpuAndNeuralEngine,
    #[default]
    All,
}

impl ComputeUnits {
    pub const ALL: [Self; 4] = [
        Self::CpuOnly,
        Self::CpuAndGpu,
        Self::CpuAndNeuralEngine,
        Self::All,
    ];

    /// Short name: `cpu`, `gpu`, `ane` or `all`.
    pub fn name(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu",
            Self::CpuAndGpu => "gpu",
            Self::CpuAndNeuralEngine => "ane",
            Self::All => "all",
        }
    }

    /// Parses [`ComputeUnits::name`].
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|units| units.name() == name)
    }

    pub(crate) fn to_ml(self) -> MLComputeUnits {
        match self {
            Self::CpuOnly => MLComputeUnits::CPUOnly,
            Self::CpuAndGpu => MLComputeUnits::CPUAndGPU,
            Self::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
            Self::All => MLComputeUnits::All,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelOptions {
    pub compute_units: ComputeUnits,
    /// Function of a multifunction model to load; `None` loads the default function.
    pub function: Option<String>,
}

/// An input, output or state of a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Feature {
    pub name: String,
    /// `None` for features that aren't multi-arrays.
    pub data_type: Option<DataType>,
    /// The default shape of a multi-array feature.
    pub shape: Vec<usize>,
}

impl Feature {
    fn from_description(description: &MLFeatureDescription) -> Self {
        let dims = |shape: Retained<NSArray<NSNumber>>| -> Vec<usize> {
            shape.iter().map(|n| n.integerValue() as usize).collect()
        };
        // SAFETY: property reads of a valid description.
        unsafe {
            let (data_type, shape) = match description.r#type() {
                MLFeatureType::MultiArray => match description.multiArrayConstraint() {
                    Some(c) => (DataType::from_ml(c.dataType()).ok(), dims(c.shape())),
                    None => (None, Vec::new()),
                },
                MLFeatureType::State => match description.stateConstraint() {
                    Some(c) => (DataType::from_ml(c.dataType()).ok(), dims(c.bufferShape())),
                    None => (None, Vec::new()),
                },
                _ => (None, Vec::new()),
            };
            Self {
                name: description.name().to_string(),
                data_type,
                shape,
            }
        }
    }
}

fn features(dictionary: &NSDictionary<NSString, MLFeatureDescription>) -> Vec<Feature> {
    let mut features: Vec<Feature> = dictionary
        .objects()
        .map(|description| Feature::from_description(&description))
        .collect();
    features.sort_by(|a, b| a.name.cmp(&b.name));
    features
}

/// A compiled Core ML model (`.mlmodelc`), or one function of a multifunction model, loaded
/// for some [`ComputeUnits`].
pub struct Model {
    inner: Retained<MLModel>,
    label: String,
    states: BTreeSet<String>,
}

// SAFETY: `MLModel` has no thread affinity; `Model` is not `Sync`, so predictions on one
// model never run concurrently.
unsafe impl Send for Model {}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl Model {
    /// Loads the compiled model at `path` (a `.mlmodelc` directory). The first load of a
    /// model for the Neural Engine compiles it for the device, which can take seconds; the
    /// result is cached by the system for later loads.
    pub fn load(path: impl AsRef<Path>, options: &ModelOptions) -> Result<Self> {
        let path = path.as_ref();
        if !path.join("coremldata.bin").is_file() {
            return Err(Error::NotAModel(path.to_owned()));
        }
        let label = match &options.function {
            Some(function) => format!("{}#{function}", path.display()),
            None => path.display().to_string(),
        };
        autoreleasepool(|_| {
            let url = NSURL::from_directory_path(path)
                .ok_or_else(|| Error::NotAModel(path.to_owned()))?;
            // SAFETY: plain Objective-C calls on valid objects.
            unsafe {
                let config = MLModelConfiguration::new();
                config.setComputeUnits(options.compute_units.to_ml());
                if let Some(function) = &options.function {
                    config.setFunctionName(Some(&NSString::from_str(function)));
                }
                let inner = check(
                    MLModel::modelWithContentsOfURL_configuration_error(&url, &config),
                    || format!("loading {label}"),
                )?;
                let states = inner
                    .modelDescription()
                    .stateDescriptionsByName()
                    .keys()
                    .map(|name| name.to_string())
                    .collect();
                Ok(Self {
                    inner,
                    label,
                    states,
                })
            }
        })
    }

    /// The model's path (and function, after `#`).
    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn inputs(&self) -> Vec<Feature> {
        // SAFETY: property reads.
        autoreleasepool(|_| unsafe {
            features(&self.inner.modelDescription().inputDescriptionsByName())
        })
    }

    pub fn outputs(&self) -> Vec<Feature> {
        // SAFETY: property reads.
        autoreleasepool(|_| unsafe {
            features(&self.inner.modelDescription().outputDescriptionsByName())
        })
    }

    /// State buffers of a stateful model.
    pub fn states(&self) -> Vec<Feature> {
        // SAFETY: property reads.
        autoreleasepool(|_| unsafe {
            features(&self.inner.modelDescription().stateDescriptionsByName())
        })
    }

    /// New state buffers for a stateful model (zero-initialized by Core ML).
    pub fn new_state(&self) -> State {
        State {
            // SAFETY: plain call on a valid model.
            inner: unsafe { self.inner.newState() },
            names: self.states.clone(),
            label: self.label.clone(),
        }
    }

    /// Runs the model on named inputs.
    pub fn predict(&self, inputs: &[(&str, &MultiArray)]) -> Result<Outputs> {
        self.run(inputs, None)
    }

    /// Runs the model on named inputs and writes the outputs named in `outputs` into those
    /// arrays (`MLPredictionOptions.outputBackings`), which must have the outputs' shapes
    /// and data types and must not be inputs; [`Outputs::get`] returns them. Core ML then
    /// allocates no output arrays: Parakeet's decoder step takes 8 % less time.
    pub fn predict_into(
        &self,
        inputs: &[(&str, &MultiArray)],
        outputs: &[(&str, &MultiArray)],
    ) -> Result<Outputs> {
        autoreleasepool(|_| {
            let keys: Vec<Retained<NSString>> = outputs
                .iter()
                .map(|(name, _)| NSString::from_str(name))
                .collect();
            let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
            let array_refs: Vec<&AnyObject> = outputs
                .iter()
                .map(|(_, array)| array.as_raw().as_ref())
                .collect();
            let backings = NSDictionary::<NSString, AnyObject>::from_slices(&key_refs, &array_refs);
            // SAFETY: plain calls on valid objects.
            let options = unsafe {
                let options = MLPredictionOptions::new();
                options.setOutputBackings(&backings);
                options
            };
            self.run_with(inputs, None, Some(&options))
        })
    }

    /// Runs a stateful model on named inputs; the prediction reads and updates `state`.
    pub fn predict_with_state(
        &self,
        inputs: &[(&str, &MultiArray)],
        state: &mut State,
    ) -> Result<Outputs> {
        self.run(inputs, Some(state))
    }

    fn run(&self, inputs: &[(&str, &MultiArray)], state: Option<&mut State>) -> Result<Outputs> {
        self.run_with(inputs, state, None)
    }

    fn run_with(
        &self,
        inputs: &[(&str, &MultiArray)],
        state: Option<&mut State>,
        options: Option<&MLPredictionOptions>,
    ) -> Result<Outputs> {
        autoreleasepool(|_| {
            let keys: Vec<Retained<NSString>> = inputs
                .iter()
                .map(|(name, _)| NSString::from_str(name))
                .collect();
            // SAFETY: valid objects; the provider only reads the dictionary.
            unsafe {
                let values: Vec<Retained<MLFeatureValue>> = inputs
                    .iter()
                    .map(|(_, array)| MLFeatureValue::featureValueWithMultiArray(array.as_raw()))
                    .collect();
                let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
                let value_refs: Vec<&AnyObject> = values.iter().map(|v| v.as_ref()).collect();
                let dictionary =
                    NSDictionary::<NSString, AnyObject>::from_slices(&key_refs, &value_refs);
                let provider = check(
                    MLDictionaryFeatureProvider::initWithDictionary_error(
                        MLDictionaryFeatureProvider::alloc(),
                        &dictionary,
                    ),
                    || format!("inputs of {}", self.label),
                )?;
                let provider = ProtocolObject::from_ref(&*provider);
                let result = match (state, options) {
                    (Some(state), Some(options)) => {
                        self.inner.predictionFromFeatures_usingState_options_error(
                            provider,
                            &state.inner,
                            options,
                        )
                    }
                    (Some(state), None) => self
                        .inner
                        .predictionFromFeatures_usingState_error(provider, &state.inner),
                    (None, Some(options)) => self
                        .inner
                        .predictionFromFeatures_options_error(provider, options),
                    (None, None) => self.inner.predictionFromFeatures_error(provider),
                };
                let inner = check(result, || format!("running {}", self.label))?;
                Ok(Outputs { inner })
            }
        })
    }
}

/// The outputs of a prediction.
pub struct Outputs {
    inner: Retained<ProtocolObject<dyn MLFeatureProvider>>,
}

// SAFETY: a result provider without thread affinity; not `Sync`.
unsafe impl Send for Outputs {}

impl Outputs {
    /// Multi-array output `name`. The array is Core ML's: it may be strided, and backed by
    /// memory the Neural Engine or GPU wrote.
    pub fn get(&self, name: &str) -> Result<MultiArray> {
        autoreleasepool(|_| {
            // SAFETY: plain calls on valid objects.
            unsafe {
                let value = self
                    .inner
                    .featureValueForName(&NSString::from_str(name))
                    .ok_or_else(|| Error::MissingFeature(name.to_owned()))?;
                let array = value
                    .multiArrayValue()
                    .ok_or_else(|| Error::NotAMultiArray(name.to_owned()))?;
                Ok(MultiArray::from_raw(array))
            }
        })
    }

    pub fn names(&self) -> Vec<String> {
        // SAFETY: property read.
        let mut names: Vec<String> = autoreleasepool(|_| unsafe {
            self.inner
                .featureNames()
                .iter()
                .map(|name| name.to_string())
                .collect()
        });
        names.sort();
        names
    }
}

/// The state buffers of a stateful model ([`Model::new_state`]), used by
/// [`Model::predict_with_state`]. Buffers can be read and written between predictions.
pub struct State {
    inner: Retained<MLState>,
    names: BTreeSet<String>,
    label: String,
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State")
            .field("model", &self.label)
            .field("names", &self.names)
            .finish()
    }
}

impl State {
    /// Runs `f` on buffer `name`, valid only during the call.
    fn with_buffer<R>(&mut self, name: &str, f: impl FnOnce(&MultiArray) -> R) -> Result<R> {
        if !self.names.contains(name) {
            // Core ML raises an Objective-C exception for unknown names.
            return Err(Error::MissingFeature(format!(
                "{}: state {name}",
                self.label
            )));
        }
        let f = RefCell::new(Some(f));
        let result = RefCell::new(None);
        let block = StackBlock::new(|buffer: NonNull<MLMultiArray>| {
            if let Some(f) = f.borrow_mut().take() {
                // SAFETY: Core ML passes a valid array for the duration of the handler; it is
                // retained for the call and released before returning.
                let array = MultiArray::from_raw(unsafe {
                    Retained::retain(buffer.as_ptr()).expect("non-null state buffer")
                });
                *result.borrow_mut() = Some(f(&array));
            }
        });
        autoreleasepool(|_| {
            // SAFETY: the handler is called synchronously, once.
            unsafe {
                self.inner
                    .getMultiArrayForStateNamed_handler(&NSString::from_str(name), &block)
            }
        });
        Ok(result
            .into_inner()
            .expect("getMultiArrayForStateNamed did not call its handler"))
    }

    /// Shape and data type of buffer `name`.
    pub fn buffer_shape(&mut self, name: &str) -> Result<(Vec<usize>, DataType)> {
        self.with_buffer(name, |array| Ok((array.shape(), array.data_type()?)))?
    }

    /// Overwrites buffer `name` with `data` (row-major); `T` must be its data type.
    pub fn write<T: Element>(&mut self, name: &str, data: &[T]) -> Result<()> {
        self.with_buffer(name, |array| array.write(data))?
    }

    /// Copies `source` into buffer `name`, converting the data type and strides; the shapes
    /// must be equal.
    pub fn copy_from(&mut self, name: &str, source: &MultiArray) -> Result<()> {
        self.with_buffer(name, |array| source.copy_to(array))?
    }

    /// Copies `source` into the leading region of buffer `name`
    /// ([`MultiArray::copy_into_region`]): same rank and data type, at most as large.
    pub fn copy_region_from(&mut self, name: &str, source: &MultiArray) -> Result<()> {
        self.with_buffer(name, |array| source.copy_into_region(array))?
    }

    /// Buffer `name` as `f32`, row-major.
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        self.with_buffer(name, |array| array.to_f32())?
    }
}

/// Paths of the compiled models (`*.mlmodelc`) directly in `dir`, sorted.
pub fn compiled_models(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "mlmodelc"))
        .collect();
    paths.sort();
    Ok(paths)
}
