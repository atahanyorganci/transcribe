//! Times predictions of compiled Core ML models on zero inputs: per-call latency of small
//! models (decoder steps), where the call itself and the device placement dominate.
//!
//! ```sh
//! cargo run --release -p transcribe-coreml --example calls -- \
//!     [--units cpu|gpu|ane|all] [--function NAME] [--calls N] [--idle SECONDS] [--backings] \
//!     model.mlmodelc ...
//! ```
//!
//! Per model: the load time, then the median and 90th percentile of `--calls` predictions
//! (default 200) after 20 warm-up calls; with `--idle`, each timed call follows that pause
//! (clocks drop when the machine idles, lesson `REC-L-0005`). Stateful models get a fresh
//! state. `--backings` writes the outputs into preallocated arrays (`Model::predict_into`).

use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

use transcribe_coreml::{ComputeUnits, DataType, Model, ModelOptions, MultiArray};

fn quantile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let rank = ((q * values.len() as f64).ceil() as usize).clamp(1, values.len());
    values[rank - 1]
}

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: calls [--units cpu|gpu|ane|all] [--function NAME] [--calls N] [--idle SECONDS] [--backings] <model.mlmodelc>...";
    let mut units = ComputeUnits::CpuAndNeuralEngine;
    let mut function = None;
    let mut calls = 200;
    let mut idle = Duration::ZERO;
    let mut backings = false;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--units" => {
                units = args
                    .next()
                    .as_deref()
                    .and_then(ComputeUnits::parse)
                    .ok_or(usage)?
            }
            "--function" => function = Some(args.next().ok_or(usage)?),
            "--calls" => calls = args.next().ok_or(usage)?.parse()?,
            "--idle" => idle = Duration::from_secs_f64(args.next().ok_or(usage)?.parse()?),
            "--backings" => backings = true,
            _ if arg.starts_with("--") => return Err(usage.into()),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    if paths.is_empty() || calls == 0 {
        return Err(usage.into());
    }
    println!("| model | units | load ms | median ms | p90 ms |");
    println!("|---|---|---|---|---|");
    for path in &paths {
        let start = Instant::now();
        let model = Model::load(
            path,
            &ModelOptions {
                compute_units: units,
                function: function.clone(),
            },
        )?;
        let load = start.elapsed();
        let inputs = model
            .inputs()
            .into_iter()
            .map(|f| {
                let data_type = f.data_type.unwrap_or(DataType::Float32);
                Ok((f.name, MultiArray::zeros(&f.shape, data_type)?))
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        let named: Vec<(&str, &MultiArray)> = inputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
        let mut state = (!model.states().is_empty()).then(|| model.new_state());
        let outputs = model
            .outputs()
            .into_iter()
            .map(|f| {
                let data_type = f.data_type.unwrap_or(DataType::Float32);
                Ok((f.name, MultiArray::zeros(&f.shape, data_type)?))
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        let outputs: Vec<(&str, &MultiArray)> =
            outputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
        let mut call = || -> Result<(), Box<dyn Error>> {
            match state.as_mut() {
                Some(state) => model.predict_with_state(&named, state)?,
                None if backings => model.predict_into(&named, &outputs)?,
                None => model.predict(&named)?,
            };
            Ok(())
        };
        for _ in 0..20 {
            call()?;
        }
        let mut times = Vec::with_capacity(calls);
        for _ in 0..calls {
            std::thread::sleep(idle);
            let start = Instant::now();
            call()?;
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "| {} | {} | {:.0} | {:.3} | {:.3} |",
            path.display(),
            units.name(),
            load.as_secs_f64() * 1e3,
            quantile(&mut times, 0.5),
            quantile(&mut times, 0.9)
        );
    }
    Ok(())
}
