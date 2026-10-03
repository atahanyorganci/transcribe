//! Where Core ML plans to run a model's operations (`MLComputePlan`, macOS 14.4).

use std::{path::Path, sync::mpsc};

use block2::RcBlock;
use objc2::{
    ClassType,
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_core_ml::{
    MLCPUComputeDevice, MLComputeDeviceProtocol, MLComputePlan, MLGPUComputeDevice,
    MLModelConfiguration, MLModelStructureProgramBlock, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSError, NSObjectProtocol, NSString, NSURL};

use crate::{Error, ModelOptions, Result};

/// A processor Core ML runs operations on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Device {
    Cpu,
    Gpu,
    NeuralEngine,
}

impl Device {
    /// Short name: `cpu`, `gpu` or `ane`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::NeuralEngine => "ane",
        }
    }

    fn of(device: &ProtocolObject<dyn MLComputeDeviceProtocol>) -> Option<Self> {
        if device.isKindOfClass(MLNeuralEngineComputeDevice::class()) {
            Some(Self::NeuralEngine)
        } else if device.isKindOfClass(MLGPUComputeDevice::class()) {
            Some(Self::Gpu)
        } else if device.isKindOfClass(MLCPUComputeDevice::class()) {
            Some(Self::Cpu)
        } else {
            None
        }
    }
}

/// One operation of a model's plan.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedOperation {
    /// MIL operator, e.g. `ios18.linear`.
    pub operator: String,
    /// The device Core ML prefers for it; `None` for operations it doesn't run (constants).
    pub device: Option<Device>,
    /// Estimated share of the model's cost, 0 to 1; `None` if not estimated.
    pub cost: Option<f64>,
}

/// The planned operations of the ML program at `path` (a `.mlmodelc`; the function and
/// compute units of `options`), in program order, nested blocks included.
pub fn compute_plan(
    path: impl AsRef<Path>,
    options: &ModelOptions,
) -> Result<Vec<PlannedOperation>> {
    let path = path.as_ref();
    if !path.join("coremldata.bin").is_file() {
        return Err(Error::NotAModel(path.to_owned()));
    }
    let context = || format!("planning {}", path.display());
    struct Sendable(Result<Retained<MLComputePlan>, String>);
    // SAFETY: the plan is only handed from Core ML's completion thread to this one.
    unsafe impl Send for Sendable {}
    let (sender, receiver) = mpsc::channel::<Sendable>();
    autoreleasepool(|_| {
        let url =
            NSURL::from_directory_path(path).ok_or_else(|| Error::NotAModel(path.to_owned()))?;
        // SAFETY: plain Objective-C calls on valid objects; the handler retains the plan and
        // sends it, and is called once.
        unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(options.compute_units.to_ml());
            if let Some(function) = &options.function {
                config.setFunctionName(Some(&NSString::from_str(function)));
            }
            let handler = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
                let result = match Retained::retain(plan) {
                    Some(plan) => Ok(plan),
                    None => Err(error.as_ref().map_or_else(
                        || "no plan".to_owned(),
                        |e| e.localizedDescription().to_string(),
                    )),
                };
                let _ = sender.send(Sendable(result));
            });
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(
                &url, &config, &handler,
            );
        }
        Ok::<_, Error>(())
    })?;
    let plan = receiver
        .recv()
        .map_err(|_| Error::CoreMl {
            context: context(),
            message: "the completion handler was dropped".into(),
        })?
        .0
        .map_err(|message| Error::CoreMl {
            context: context(),
            message,
        })?;
    autoreleasepool(|_| {
        // SAFETY: property reads and plan queries on valid objects.
        unsafe {
            let program = plan
                .modelStructure()
                .program()
                .ok_or_else(|| Error::CoreMl {
                    context: context(),
                    message: "not an ML program".into(),
                })?;
            let functions = program.functions();
            let name = options.function.as_deref().unwrap_or("main");
            let function = functions
                .objectForKey(&NSString::from_str(name))
                .or_else(|| functions.objects().next())
                .ok_or_else(|| Error::MissingFeature(format!("function {name}")))?;
            let mut out = Vec::new();
            walk(&plan, &function.block(), &mut out);
            Ok(out)
        }
    })
}

fn walk(
    plan: &MLComputePlan,
    block: &MLModelStructureProgramBlock,
    out: &mut Vec<PlannedOperation>,
) {
    // SAFETY: plan queries and property reads on valid objects.
    unsafe {
        for operation in block.operations().iter() {
            let device = plan
                .computeDeviceUsageForMLProgramOperation(&operation)
                .and_then(|usage| Device::of(&usage.preferredComputeDevice()));
            let cost = plan
                .estimatedCostOfMLProgramOperation(&operation)
                .map(|cost| cost.weight());
            out.push(PlannedOperation {
                operator: operation.operatorName().to_string(),
                device,
                cost,
            });
            for inner in operation.blocks().iter() {
                walk(plan, &inner, out);
            }
        }
    }
}
