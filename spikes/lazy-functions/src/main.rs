//! Spike: what a multifunction model's functions cost in Neural Engine memory and time,
//! loaded one at a time, and what a function costs when it is first needed (README.md).
//!
//! ```sh
//! cargo run --release -- [--units ane] [--use SECONDS] [--prime] <model.mlmodelc> <function>...
//! ```
//!
//! With `--prime` instead: every function is loaded, predicted once and dropped (so Core ML
//! has compiled it and it holds no memory), the first is loaded and kept, and then each other
//! function is loaded when "requested" (time to its first prediction: what a function loaded
//! on demand costs), predicted again, and dropped.
//!
//! In order, per function: load it (time, memory), its first prediction on zeros (time,
//! memory), a second prediction. Then the first function alone is called every 50 ms for
//! `--use` seconds (Core ML may unload the others meanwhile), and every other function is
//! called once more (time: what an unloaded function costs when needed again). Then the
//! models are dropped one by one (memory).

use std::{
    error::Error,
    path::PathBuf,
    thread::sleep,
    time::{Duration, Instant},
};

use transcribe_coreml::{ComputeUnits, DataType, Feature, Model, ModelOptions, MultiArray};

type Res<T> = Result<T, Box<dyn Error>>;

/// This process's physical footprint and Neural Engine memory (MiB), current and peak, from
/// `proc_pid_rusage(RUSAGE_INFO_V6)` (as `examples/bench.rs`).
fn memory() -> [f64; 4] {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    let mut info = [0u64; 64];
    // SAFETY: the buffer is larger than `rusage_info_v6`.
    let status = unsafe { proc_pid_rusage(std::process::id() as i32, 6, info.as_mut_ptr().cast()) };
    if status != 0 {
        return [0.0; 4];
    }
    [info[9], info[30], info[46], info[47]].map(|b| b as f64 / (1 << 20) as f64)
}

fn zeros(features: Vec<Feature>) -> Res<Vec<(String, MultiArray)>> {
    features
        .into_iter()
        .map(|f| {
            let data_type = f.data_type.unwrap_or(DataType::Float32);
            Ok((f.name, MultiArray::zeros(&f.shape, data_type)?))
        })
        .collect()
}

struct Loaded {
    function: String,
    model: Model,
    inputs: Vec<(String, MultiArray)>,
}

impl Loaded {
    fn predict(&self) -> Res<Duration> {
        let inputs: Vec<(&str, &MultiArray)> =
            self.inputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
        let start = Instant::now();
        self.model.predict(&inputs)?;
        Ok(start.elapsed())
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn row(step: &str, function: &str, time: Option<Duration>) {
    let [footprint, _, neural, peak_neural] = memory();
    let time = time.map_or(String::new(), |t| format!("{:.1}", ms(t)));
    println!("| {step} | {function} | {time} | {neural:.0} | {peak_neural:.0} | {footprint:.0} |");
}

fn main() -> Res<()> {
    let usage = "usage: lazy-functions-spike [--units ane|gpu|cpu|all] [--use SECONDS] <model.mlmodelc> <function>...";
    let mut units = ComputeUnits::CpuAndNeuralEngine;
    let mut use_for = Duration::from_secs(15);
    let mut prime = false;
    let mut rest = Vec::new();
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
            "--prime" => prime = true,
            "--use" => use_for = Duration::from_secs_f64(args.next().ok_or(usage)?.parse()?),
            _ => rest.push(arg),
        }
    }
    let (path, functions) = rest.split_first().ok_or(usage)?;
    let path = PathBuf::from(path);
    if functions.is_empty() {
        return Err(usage.into());
    }
    println!(
        "{} ({}), executable {}\n",
        path.display(),
        units.name(),
        std::env::current_exe()?.display()
    );
    println!(
        "| step | function | ms | Neural Engine MiB | peak Neural Engine MiB | footprint MiB |"
    );
    println!("|---|---|---|---|---|---|");
    row("start", "", None);
    let load = |function: &String| -> Res<(Loaded, Duration)> {
        let start = Instant::now();
        let model = Model::load(
            &path,
            &ModelOptions {
                compute_units: units,
                function: Some(function.clone()),
            },
        )?;
        let f = Loaded {
            function: function.clone(),
            inputs: zeros(model.inputs())?,
            model,
        };
        Ok((f, start.elapsed()))
    };
    if prime {
        let started = Instant::now();
        for function in functions {
            let (f, t) = load(function)?;
            let first = f.predict()?;
            drop(f);
            row("prime: load, predict, drop", function, Some(t + first));
        }
        let (kept, t) = load(&functions[0])?;
        let first = kept.predict()?;
        row("load and keep", &functions[0], Some(t + first));
        println!("| total load | | {:.1} | | | |", ms(started.elapsed()));
        for function in &functions[1..] {
            let (f, t) = load(function)?;
            let first = f.predict()?;
            row(
                "requested: load and first prediction",
                function,
                Some(t + first),
            );
            let second = f.predict()?;
            row("second prediction", function, Some(second));
            drop(f);
            sleep(Duration::from_millis(500));
            row("dropped (after 0.5 s)", function, None);
        }
        return Ok(());
    }
    let mut loaded = Vec::new();
    for function in functions {
        let start = Instant::now();
        let model = Model::load(
            &path,
            &ModelOptions {
                compute_units: units,
                function: Some(function.clone()),
            },
        )?;
        let load = start.elapsed();
        row("load", function, Some(load));
        let f = Loaded {
            function: function.clone(),
            inputs: zeros(model.inputs())?,
            model,
        };
        let first = f.predict()?;
        row("first prediction", function, Some(first));
        let second = f.predict()?;
        row("second prediction", function, Some(second));
        loaded.push(f);
    }
    if loaded.len() > 1 && !use_for.is_zero() {
        let start = Instant::now();
        let mut calls = 0;
        while start.elapsed() < use_for {
            loaded[0].predict()?;
            calls += 1;
            sleep(Duration::from_millis(50));
        }
        row(
            &format!(
                "after {:.0} s of {calls} calls to the first",
                use_for.as_secs_f64()
            ),
            &loaded[0].function,
            None,
        );
        for f in &loaded[1..] {
            let again = f.predict()?;
            row("called again", &f.function, Some(again));
            let next = f.predict()?;
            row("and once more", &f.function, Some(next));
        }
    }
    while let Some(f) = loaded.pop() {
        let function = f.function.clone();
        drop(f);
        sleep(Duration::from_millis(500));
        row("dropped", &function, None);
    }
    Ok(())
}
