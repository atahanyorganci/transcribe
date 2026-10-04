//! Times predictions of compiled Core ML models on zero inputs: per-call latency of small
//! models (decoder steps), where the call itself and the device placement dominate.
//!
//! ```sh
//! cargo run --release -p transcribe-coreml --example calls -- \
//!     [--units cpu|gpu|ane|all] [--function NAME] [--calls N] [--idle SECONDS] [--backings] \
//!     [--interleave] model.mlmodelc ...
//! ```
//!
//! Per model: the load time, then the median and 90th percentile of `--calls` predictions
//! (default 200) after 20 warm-up calls; with `--idle`, each timed call follows that pause
//! (clocks drop when the machine idles, lesson `REC-L-0005`). Stateful models get a fresh
//! state. `--backings` writes the outputs into preallocated arrays (`Model::predict_into`).
//! `--interleave` calls the models in turn, as a pipeline of them would (their weights then
//! compete for the caches), instead of one model at a time.

use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

use transcribe_coreml::{ComputeUnits, DataType, Model, ModelOptions, MultiArray, State};

fn quantile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let rank = ((q * values.len() as f64).ceil() as usize).clamp(1, values.len());
    values[rank - 1]
}

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: calls [--units cpu|gpu|ane|all] [--function NAME] [--calls N] [--idle SECONDS] [--backings] [--interleave] <model.mlmodelc>...";
    let mut units = ComputeUnits::CpuAndNeuralEngine;
    let mut function = None;
    let mut calls = 200;
    let mut idle = Duration::ZERO;
    let mut backings = false;
    let mut interleave = false;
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
            "--interleave" => interleave = true,
            _ if arg.starts_with("--") => return Err(usage.into()),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    if paths.is_empty() || calls == 0 {
        return Err(usage.into());
    }
    println!("| model | units | load ms | median ms | p90 ms |");
    println!("|---|---|---|---|---|");
    struct Caller {
        path: PathBuf,
        load: Duration,
        model: Model,
        inputs: Vec<(String, MultiArray)>,
        outputs: Vec<(String, MultiArray)>,
        state: Option<State>,
        times: Vec<f64>,
    }
    impl Caller {
        fn call(&mut self, backings: bool) -> Result<(), Box<dyn Error>> {
            let inputs: Vec<(&str, &MultiArray)> =
                self.inputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
            let outputs: Vec<(&str, &MultiArray)> =
                self.outputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
            match self.state.as_mut() {
                Some(state) => self.model.predict_with_state(&inputs, state)?,
                None if backings => self.model.predict_into(&inputs, &outputs)?,
                None => self.model.predict(&inputs)?,
            };
            Ok(())
        }
    }
    let zeros = |features: Vec<transcribe_coreml::Feature>| {
        features
            .into_iter()
            .map(|f| {
                let data_type = f.data_type.unwrap_or(DataType::Float32);
                Ok((f.name, MultiArray::zeros(&f.shape, data_type)?))
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()
    };
    let mut callers = Vec::new();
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
        let state = (!model.states().is_empty()).then(|| model.new_state());
        callers.push(Caller {
            path: path.clone(),
            load,
            inputs: zeros(model.inputs())?,
            outputs: zeros(model.outputs())?,
            state,
            model,
            times: Vec::with_capacity(calls),
        });
    }
    let time = |caller: &mut Caller| -> Result<(), Box<dyn Error>> {
        let start = Instant::now();
        caller.call(backings)?;
        caller.times.push(start.elapsed().as_secs_f64() * 1e3);
        Ok(())
    };
    if interleave {
        for _ in 0..20 {
            for caller in &mut callers {
                caller.call(backings)?;
            }
        }
        for _ in 0..calls {
            std::thread::sleep(idle);
            for caller in &mut callers {
                time(caller)?;
            }
        }
    } else {
        for caller in &mut callers {
            for _ in 0..20 {
                caller.call(backings)?;
            }
            for _ in 0..calls {
                std::thread::sleep(idle);
                time(caller)?;
            }
        }
    }
    for caller in &mut callers {
        println!(
            "| {} | {} | {:.0} | {:.3} | {:.3} |",
            caller.path.display(),
            units.name(),
            caller.load.as_secs_f64() * 1e3,
            quantile(&mut caller.times, 0.5),
            quantile(&mut caller.times, 0.9)
        );
    }
    Ok(())
}
