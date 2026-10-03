//! Where Core ML plans to run the operations of every model of packages (`MLComputePlan`)
//! and prints a Markdown table.
//!
//! ```sh
//! cargo run --release -p transcribe-model-darwin --example plan -- \
//!     [--units ane|gpu|cpu|all] [--all-functions] models/parakeet-tdt-0.6b-v3 ...
//! ```
//!
//! Per model (the default function of a multifunction model, or every function with
//! `--all-functions`), on the compute units the package records or `--units`: the
//! operations Core ML plans for each device, the estimated share of the cost on each, and
//! the most frequent operators planned for the CPU. A plan is what Core ML intends, not a
//! measurement: models the plan puts on the Neural Engine can still fall back at run time.

use std::{collections::BTreeMap, error::Error, path::PathBuf};

use transcribe_coreml::{ComputeUnits, Device, ModelOptions, compute_plan};
use transcribe_model_darwin::Package;

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: plan [--units ane|gpu|cpu|all] [--all-functions] <package>...";
    let mut units = None;
    let mut all_functions = false;
    let mut packages = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--units" => {
                units = Some(
                    args.next()
                        .as_deref()
                        .and_then(ComputeUnits::parse)
                        .ok_or(usage)?,
                )
            }
            "--all-functions" => all_functions = true,
            _ if arg.starts_with("--") => return Err(usage.into()),
            _ => packages.push(PathBuf::from(arg)),
        }
    }
    if packages.is_empty() {
        return Err(usage.into());
    }
    println!(
        "| package | model | function | units | ANE ops | GPU ops | CPU ops | ANE cost | GPU cost | CPU cost | CPU operators |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for dir in &packages {
        let package = Package::open(dir)?;
        for (name, entry) in &package.manifest().models {
            let (_, path) = package.model(name)?;
            let compute_units = units
                .or_else(|| ComputeUnits::parse(&entry.compute_units))
                .unwrap_or_default();
            let functions: Vec<Option<String>> = match entry.functions.as_slice() {
                [] => vec![None],
                [first, ..] if !all_functions => vec![Some(first.clone())],
                all => all.iter().cloned().map(Some).collect(),
            };
            for function in functions {
                let options = ModelOptions {
                    compute_units,
                    function: function.clone(),
                };
                let plan = compute_plan(&path, &options)?;
                let mut ops: BTreeMap<Device, usize> = BTreeMap::new();
                let mut cost: BTreeMap<Device, f64> = BTreeMap::new();
                let mut cpu: BTreeMap<&str, usize> = BTreeMap::new();
                for op in &plan {
                    let Some(device) = op.device else { continue };
                    *ops.entry(device).or_default() += 1;
                    *cost.entry(device).or_default() += op.cost.unwrap_or(0.0);
                    if device == Device::Cpu {
                        *cpu.entry(&op.operator).or_default() += 1;
                    }
                }
                let mut cpu: Vec<(&str, usize)> = cpu.into_iter().collect();
                cpu.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
                let cpu: Vec<String> = cpu
                    .iter()
                    .take(5)
                    .map(|(op, n)| format!("{op} {n}"))
                    .collect();
                let count = |d| ops.get(&d).copied().unwrap_or(0);
                let share = |d| cost.get(&d).copied().unwrap_or(0.0);
                println!(
                    "| {} | {name} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {} |",
                    package.manifest().name,
                    function.as_deref().unwrap_or("—"),
                    compute_units.name(),
                    count(Device::NeuralEngine),
                    count(Device::Gpu),
                    count(Device::Cpu),
                    share(Device::NeuralEngine),
                    share(Device::Gpu),
                    share(Device::Cpu),
                    cpu.join(", "),
                );
            }
        }
    }
    Ok(())
}
