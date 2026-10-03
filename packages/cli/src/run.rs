//! The default command: `transcribe <INPUT>`. Uses installed models only, without the
//! network.

use std::{
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use indicatif::{ProgressBar, ProgressStyle};
use transcribe_core::{Audio, Task, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, ComputeUnits, LoadOptions};

use crate::{
    audio,
    catalog::{self, Choice},
    cli::{Cli, Format, Units},
    error::{Error, Result},
    output, prompt,
    settings::Settings,
    store::{Status, Store},
    style,
};

/// After this long, a load is likely the first of the package by this executable, which
/// compiles its models for the Neural Engine (REC-L-0004).
const COMPILE_HINT_AFTER: Duration = Duration::from_secs(3);

pub async fn run(cli: &Cli) -> Result<()> {
    let settings = Settings::resolve(&cli.global, &cli.run)?;
    let input = cli
        .run
        .input
        .clone()
        .expect("clap requires an input without a command");
    let format = settings.format.value;
    if !settings.timestamps.value && matches!(format, Format::Srt | Format::Vtt) {
        return Err(Error::usage(format!(
            "{} needs timestamps; drop --no-timestamps (or `timestamps = false` from the config)",
            format.name()
        )));
    }
    if let Some(output) = &cli.run.output
        && output.exists()
    {
        prompt::confirm(
            &format!("Overwrite {}?", output.display()),
            &format!("overwriting {}", output.display()),
            cli.global.yes,
        )?;
    }
    let samples = audio::read_wav(&input)?;
    let (dir, name) = resolve_model(&settings)?;
    style::detail(2, &format!("package: {}", dir.display()));

    let options = LoadOptions {
        warmup: false,
        compute_units: settings.compute_units.value.map(compute_units),
        ..LoadOptions::default()
    };
    let started = Instant::now();
    let model = load(&dir, &name, options).await?;
    let loaded = started.elapsed();

    let info = model.info().clone();
    if let Some(code) = &settings.language.value {
        // Locales (`de-DE`) go to the model as they are.
        if !code.contains('-') && !info.languages.iter().any(|l| l == code) {
            return Err(
                Error::usage(format!("{name} doesn't transcribe `{code}`")).help(format!(
                    "its languages: {} (or auto)",
                    info.languages.join(", ")
                )),
            );
        }
    }
    if cli.run.translate && !info.translate {
        return Err(Error::usage(format!("{name} doesn't translate"))
            .help("translation needs a multilingual Whisper model, e.g. -m whisper-large-v3"));
    }
    if model.architecture() == "cohere-asr" && matches!(format, Format::Srt | Format::Vtt) {
        style::warning(&format!(
            "{name} has no timestamps: one cue per ~35 s chunk"
        ));
    }
    let transcribe_options = TranscribeOptions {
        language: settings.language.value.clone(),
        task: if cli.run.translate {
            Task::Translate
        } else {
            Task::Transcribe
        },
        timestamps: settings.timestamps.value,
        ..TranscribeOptions::default()
    };

    let duration = Duration::from_secs_f64(samples.len() as f64 / f64::from(audio::SAMPLE_RATE));
    let spinner = spinner(format!("Transcribing {}", input.display()));
    let started = Instant::now();
    let (transcript, _model) = tokio::task::spawn_blocking(move || {
        let mut model = model;
        let transcript = model.transcribe(
            Audio::new(&samples, audio::SAMPLE_RATE),
            &transcribe_options,
        );
        (transcript, model)
    })
    .await
    .map_err(|e| Error::new(e.to_string()))?;
    let transcript = transcript.map_err(|e| Error::from(e).context(&name))?;
    let elapsed = started.elapsed();
    spinner.finish_and_clear();

    let text = output::render(
        format,
        &transcript,
        &output::Meta {
            input: &input,
            model: &name,
            duration,
        },
    );
    match &cli.run.output {
        Some(path) => {
            std::fs::write(path, text).map_err(|e| Error::from(e).context(path.display()))?
        }
        None => {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(text.as_bytes())?;
            stdout.flush()?;
        }
    }
    style::detail(
        1,
        &format!(
            "{}: {} of audio in {:.1} s ({:.0}× real time), language {}; {name} loaded in {:.1} s",
            input.display(),
            clock(duration),
            elapsed.as_secs_f64(),
            duration.as_secs_f64() / elapsed.as_secs_f64().max(1e-9),
            transcript.language.as_deref().unwrap_or("unknown"),
            loaded.as_secs_f64(),
        ),
    );
    Ok(())
}

/// The package to load and the name to show: a directory, or an installed catalog model.
fn resolve_model(settings: &Settings) -> Result<(PathBuf, String)> {
    let value = &settings.model.value;
    if value.contains('/') || value.starts_with('.') || value.starts_with('~') {
        let path = match value.strip_prefix("~/") {
            Some(rest) => PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(rest),
            None => PathBuf::from(value),
        };
        if !path.join("manifest.json").is_file() {
            return Err(Error::new(format!(
                "{}: not a model package (no manifest.json)",
                path.display()
            )));
        }
        let name = path
            .file_name()
            .map_or(value.clone(), |n| n.to_string_lossy().into_owned());
        return Ok((path, name));
    }
    let loaded = catalog::cached_or_embedded(&settings.cache_dir.value);
    let model = loaded.catalog.require(value)?;
    let store = Store::new(settings.models_dir());
    let pull = |size: u64| format!("run `transcribe pull {value}` ({})", style::size(size));
    match model.choose() {
        Choice::Usable(variant) => match store.status(variant) {
            Status::NotInstalled => {
                Err(Error::new(format!("{value} isn't installed")).help(pull(variant.bytes)))
            }
            Status::Current => Ok((store.dir(variant), value.clone())),
            Status::Outdated => {
                style::note(&format!("an update is available: transcribe pull {value}"));
                Ok((store.dir(variant), value.clone()))
            }
        },
        Choice::NeedsNewer(variant) => {
            let dir = store.dir(variant);
            if dir.join("manifest.json").is_file() {
                style::note(&format!(
                    "{value}'s latest version needs a newer transcribe; using the installed one"
                ));
                Ok((dir, value.clone()))
            } else {
                Err(Error::new(format!("{value} needs a newer transcribe"))
                    .help("update transcribe"))
            }
        }
        Choice::Unavailable => Err(Error::new(format!(
            "{value} has no package for {} in this transcribe",
            catalog::platform()
        ))),
    }
}

/// Loads a package on a blocking thread, with a spinner that mentions the Neural Engine
/// compile when the load takes a while.
pub async fn load(dir: &Path, name: &str, options: LoadOptions) -> Result<AnyModel> {
    let spinner = spinner(format!("Loading {name}"));
    let path = dir.to_owned();
    let mut task = tokio::task::spawn_blocking(move || AnyModel::load(path, options));
    let result = tokio::select! {
        result = &mut task => result,
        () = tokio::time::sleep(COMPILE_HINT_AFTER) => {
            spinner.set_message(format!(
                "Loading {name}: compiling for the Neural Engine (first load by transcribe on this Mac; up to a couple of minutes)"
            ));
            task.await
        }
    };
    spinner.finish_and_clear();
    result
        .map_err(|e| Error::new(e.to_string()))?
        .map_err(|e| Error::from(e).context(name))
}

pub fn spinner(message: String) -> ProgressBar {
    if style::quiet() {
        return ProgressBar::hidden();
    }
    let spinner = ProgressBar::new_spinner();
    spinner.set_style(
        ProgressStyle::with_template("{spinner} {msg} ({elapsed})").expect("a valid template"),
    );
    spinner.set_message(message);
    spinner.enable_steady_tick(Duration::from_millis(120));
    spinner
}

pub fn compute_units(units: Units) -> ComputeUnits {
    match units {
        Units::Cpu => ComputeUnits::CpuOnly,
        Units::Gpu => ComputeUnits::CpuAndGpu,
        Units::Ane => ComputeUnits::CpuAndNeuralEngine,
        Units::All => ComputeUnits::All,
    }
}

/// `1:02:05` or `12:31`.
fn clock(duration: Duration) -> String {
    let s = duration.as_secs();
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}
