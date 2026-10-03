//! The commands: `models`, `info`, `pull`, `rm`, `verify`, `config`, `completions`, and the
//! default command ([`crate::run`]).

use std::{collections::HashSet, path::PathBuf, time::Duration};

use clap::CommandFactory;
use indicatif::{ProgressBar, ProgressStyle};
use serde::Serialize;
use transcribe_model_darwin::{LoadOptions, Package};

use crate::{
    catalog::{self, Catalog, Choice, Loaded, Model},
    cli::{Cli, Command},
    error::{Error, Result},
    prompt, run,
    settings::{Settings, Source},
    store::{self, Status, Store},
    style,
};

pub async fn dispatch(cli: Cli) -> Result<()> {
    let Some(command) = &cli.command else {
        return run::run(&cli).await;
    };
    // Shell startup files and packaging run this: it needs no settings, so a broken config
    // file can't break it.
    if let Command::Completions { shell } = command {
        let mut stdout = std::io::stdout();
        clap_complete::generate(*shell, &mut Cli::command(), "transcribe", &mut stdout);
        return Ok(());
    }
    let settings = Settings::resolve(&cli.global, &cli.run)?;
    match command {
        Command::Models { installed, json } => models(&settings, *installed, *json).await,
        Command::Info { model, json } => info(&settings, model, *json),
        Command::Pull {
            models,
            installed,
            all,
            force,
            no_warmup,
        } => pull(&settings, models, *installed, *all, *force, *no_warmup).await,
        Command::Rm { models, all } => rm(&settings, models, *all, cli.global.yes).await,
        Command::Verify { models } => verify(&settings, models).await,
        Command::Config => {
            config(&settings);
            Ok(())
        }
        Command::Completions { .. } => unreachable!("generated above"),
    }
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(concat!("transcribe/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(10))
        .build()?)
}

/// A row of `transcribe models`.
#[derive(Serialize)]
struct Row {
    model: String,
    size: Option<u64>,
    languages: Option<usize>,
    streaming: Option<String>,
    translate: Option<bool>,
    license: Option<String>,
    status: &'static str,
    default: bool,
    path: Option<PathBuf>,
}

fn status_name(store: &Store, model: &Model) -> (&'static str, Option<u64>, Option<PathBuf>) {
    match model.choose() {
        Choice::Usable(variant) => {
            let dir = store.dir(variant);
            match store.status(variant) {
                Status::NotInstalled => ("—", Some(variant.bytes), None),
                Status::Current => ("installed", Some(variant.bytes), Some(dir)),
                Status::Outdated => ("update available", Some(variant.bytes), Some(dir)),
            }
        }
        Choice::NeedsNewer(variant) => {
            let dir = store.dir(variant);
            let installed = dir.join("manifest.json").is_file();
            (
                "needs a newer transcribe",
                Some(variant.bytes),
                installed.then_some(dir),
            )
        }
        Choice::Unavailable => ("not available here", None, None),
    }
}

fn rows(loaded: &Loaded, store: &Store, settings: &Settings, installed_only: bool) -> Vec<Row> {
    let mut known = HashSet::new();
    let mut rows = Vec::new();
    for model in &loaded.catalog.models {
        for variant in &model.variants {
            known.insert(store.dir(variant));
        }
        let (status, size, path) = status_name(store, model);
        if installed_only && path.is_none() {
            continue;
        }
        rows.push(Row {
            model: model.id.clone(),
            size,
            languages: Some(model.languages.len()),
            streaming: model.streaming.clone(),
            translate: Some(model.translate),
            license: Some(model.license.clone()),
            status,
            default: model.id == settings.model.value,
            path,
        });
    }
    for dir in store.installed() {
        if known.contains(&dir) {
            continue;
        }
        let manifest = Package::open(&dir).ok().map(|p| p.manifest().clone());
        rows.push(Row {
            model: dir
                .file_name()
                .map_or(String::new(), |n| n.to_string_lossy().into_owned()),
            size: store::package_size(&dir),
            languages: None,
            streaming: None,
            translate: None,
            license: manifest.map(|m| m.license),
            status: "not in catalog",
            default: false,
            path: Some(dir),
        });
    }
    rows
}

async fn models(settings: &Settings, installed_only: bool, json: bool) -> Result<()> {
    let loaded = catalog::fetch_or_fallback(&client()?, &settings.cache_dir.value).await;
    let store = Store::new(settings.models_dir());
    let rows = rows(&loaded, &store, settings, installed_only);
    if rows.is_empty() && !json {
        style::info(&format!(
            "No models are installed in {}.",
            store.root().display()
        ));
        return Ok(());
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    let table: Vec<[String; 6]> = rows
        .iter()
        .map(|r| {
            [
                format!("{}{}", r.model, if r.default { " *" } else { "" }),
                r.size.map_or(String::new(), style::size),
                r.languages.map_or(String::new(), |n| n.to_string()),
                r.streaming.clone().unwrap_or_default(),
                r.license.clone().unwrap_or_default(),
                r.status.to_owned(),
            ]
        })
        .collect();
    let header = [
        "MODEL",
        "SIZE",
        "LANGUAGES",
        "STREAMING",
        "LICENSE",
        "STATUS",
    ]
    .map(str::to_owned);
    let mut widths = [0; 6];
    for row in std::iter::once(&header).chain(&table) {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    for (i, row) in std::iter::once(&header).chain(&table).enumerate() {
        let line: Vec<String> = row
            .iter()
            .zip(widths)
            .map(|(cell, width)| format!("{cell:<width$}"))
            .collect();
        let line = line.join("  ").trim_end().to_owned();
        println!("{}", if i == 0 { style::bold(&line) } else { line });
    }
    let installed: Vec<&Row> = rows.iter().filter(|r| r.path.is_some()).collect();
    let size: u64 = installed
        .iter()
        .filter_map(|r| r.path.as_deref().and_then(store::package_size))
        .sum();
    let updates = rows
        .iter()
        .filter(|r| r.status == "update available")
        .count();
    let mut footer = format!(
        "{} installed ({}) in {}",
        installed.len(),
        style::size(size),
        store.root().display()
    );
    if updates > 0 {
        footer.push_str(&format!(
            "; {updates} update(s): transcribe pull --installed"
        ));
    }
    style::info(&format!("\n{footer}\ncatalog: {}", loaded.describe()));
    Ok(())
}

fn info(settings: &Settings, id: &str, json: bool) -> Result<()> {
    let loaded = catalog::cached_or_embedded(&settings.cache_dir.value);
    let model = loaded.catalog.require(id)?;
    let store = Store::new(settings.models_dir());
    let chosen = match model.choose() {
        Choice::Usable(v) | Choice::NeedsNewer(v) => Some(v),
        Choice::Unavailable => None,
    };
    let (status, _, path) = status_name(&store, model);
    if json {
        let value = serde_json::json!({
            "model": model,
            "status": status,
            "path": path,
            "variant": chosen.map(|v| (v.runtime.clone(), v.quantization.clone())),
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
        return Ok(());
    }
    println!("{}", style::bold(&model.id));
    println!("  architecture  {}", model.architecture);
    println!("  source        {}", model.source);
    println!("  license       {}", model.license);
    println!(
        "  languages     {} ({})",
        model.languages.len(),
        model.languages.join(" ")
    );
    println!(
        "  streaming     {}",
        model.streaming.as_deref().unwrap_or("unknown")
    );
    println!(
        "  translates    {}",
        if model.translate { "yes" } else { "no" }
    );
    println!("  status        {status}");
    if let Some(path) = &path {
        println!("  installed in  {}", path.display());
    }
    println!("  variants");
    for variant in &model.variants {
        let marker = if chosen.is_some_and(|c| std::ptr::eq(c, variant)) {
            "*"
        } else {
            " "
        };
        println!(
            "  {marker} {} {} on {} ({}): https://huggingface.co/{} @ {}",
            variant.runtime,
            variant.quantization,
            variant.platforms.join(", "),
            style::size(variant.bytes),
            variant.repository,
            &variant.revision[..variant.revision.len().min(12)],
        );
    }
    if let Some(package) = path.and_then(|p| Package::open(p).ok()) {
        println!("  models");
        for (name, entry) in &package.manifest().models {
            println!(
                "    {name}: {} on {}{}",
                entry.compression.as_deref().unwrap_or("not compressed"),
                entry.compute_units,
                match entry.functions.len() {
                    0 => String::new(),
                    1 => ", 1 function".to_owned(),
                    n => format!(", {n} functions"),
                }
            );
        }
    }
    style::info(&format!("catalog: {}", loaded.describe()));
    Ok(())
}

fn download_bar(id: &str) -> ProgressBar {
    if style::quiet() {
        return ProgressBar::hidden();
    }
    let bar = ProgressBar::new(0);
    bar.set_style(
        ProgressStyle::with_template(
            "{msg} [{bar:30}] {bytes}/{total_bytes} {bytes_per_sec} {eta}",
        )
        .expect("a valid template")
        .progress_chars("=> "),
    );
    bar.set_message(id.to_owned());
    bar
}

async fn pull(
    settings: &Settings,
    ids: &[String],
    installed: bool,
    all: bool,
    force: bool,
    no_warmup: bool,
) -> Result<()> {
    let client = client()?;
    let loaded = catalog::fetch(&client, &settings.cache_dir.value)
        .await
        .map_err(|e| e.help("pull needs the catalog; check the network connection"))?;
    let catalog: &Catalog = &loaded.catalog;
    let store = Store::new(settings.models_dir());
    let explicit = !installed && !all;
    let targets: Vec<&Model> = if all {
        catalog
            .models
            .iter()
            .filter(|m| m.usable().is_some())
            .collect()
    } else if installed {
        catalog
            .models
            .iter()
            .filter(|m| {
                m.usable()
                    .is_some_and(|v| store.status(v) == Status::Outdated)
            })
            .collect()
    } else {
        ids.iter()
            .map(|id| catalog.require(id))
            .collect::<Result<_>>()?
    };
    if installed && targets.is_empty() {
        style::info("Every installed model is up to date.");
        return Ok(());
    }
    let mut failed = 0;
    for model in &targets {
        let variant = match model.choose() {
            Choice::Usable(variant) => variant,
            Choice::NeedsNewer(_) => {
                let e = Error::new(format!(
                    "{}: this version needs a newer transcribe",
                    model.id
                ));
                if explicit {
                    e.report();
                    failed += 1;
                } else {
                    style::warning(&e.message);
                }
                continue;
            }
            Choice::Unavailable => {
                Error::new(format!(
                    "{} has no package for {}",
                    model.id,
                    catalog::platform()
                ))
                .report();
                failed += 1;
                continue;
            }
        };
        let status = store.status(variant);
        if status == Status::Current && !force {
            style::info(&format!("{} is up to date", model.id));
            continue;
        }
        let verb = if status == Status::NotInstalled {
            "Downloading"
        } else {
            "Updating"
        };
        style::info(&format!(
            "{verb} {} ({}, {} {}) from huggingface.co/{}",
            model.id,
            style::size(variant.bytes),
            variant.runtime,
            variant.quantization,
            variant.repository
        ));
        let bar = download_bar(&model.id);
        let dir = match store.install(&client, variant, &bar).await {
            Ok(dir) => dir,
            Err(e) => {
                bar.finish_and_clear();
                e.context(&model.id).report();
                failed += 1;
                continue;
            }
        };
        bar.finish_and_clear();
        style::info(&format!("Installed {} in {}", model.id, dir.display()));
        if !no_warmup {
            let options = LoadOptions {
                warmup: true,
                compute_units: None,
                ..LoadOptions::default()
            };
            match run::load(&dir, &model.id, options).await {
                Ok(_) => style::info(&format!("{} is ready", model.id)),
                Err(e) => {
                    e.context("warming up").report();
                    failed += 1;
                }
            }
        }
    }
    if failed > 0 {
        return Err(Error::new(format!(
            "{failed} of {} model(s) failed",
            targets.len()
        )));
    }
    Ok(())
}

/// The installed package directories of `ids`: their variants' directories, or (for
/// packages no longer in the catalog) a directory of that name.
fn installed_dirs(
    settings: &Settings,
    store: &Store,
    ids: &[String],
) -> Result<Vec<(String, PathBuf)>> {
    let loaded = catalog::cached_or_embedded(&settings.cache_dir.value);
    let mut dirs = Vec::new();
    for id in ids {
        let found: Vec<PathBuf> = match loaded.catalog.model(id) {
            Some(model) => model
                .variants
                .iter()
                .map(|v| store.dir(v))
                .filter(|d| d.join("manifest.json").is_file())
                .collect(),
            None => {
                let dir = store.root().join(id);
                if dir.join("manifest.json").is_file() {
                    vec![dir]
                } else {
                    loaded.catalog.require(id)?;
                    vec![]
                }
            }
        };
        if found.is_empty() {
            return Err(Error::new(format!("{id} isn't installed")));
        }
        dirs.extend(found.into_iter().map(|d| (id.clone(), d)));
    }
    Ok(dirs)
}

fn all_installed(store: &Store) -> Vec<(String, PathBuf)> {
    store
        .installed()
        .into_iter()
        .map(|d| {
            let name = Package::open(&d)
                .map(|p| p.manifest().name.clone())
                .unwrap_or_else(|_| d.display().to_string());
            (name, d)
        })
        .collect()
}

async fn rm(settings: &Settings, ids: &[String], all: bool, yes: bool) -> Result<()> {
    let store = Store::new(settings.models_dir());
    let dirs = if all {
        all_installed(&store)
    } else {
        installed_dirs(settings, &store, ids)?
    };
    if dirs.is_empty() {
        style::info("No models are installed.");
        return Ok(());
    }
    let size: u64 = dirs
        .iter()
        .filter_map(|(_, d)| store::package_size(d))
        .sum();
    let names: Vec<&str> = dirs.iter().map(|(n, _)| n.as_str()).collect();
    prompt::confirm(
        &format!("Remove {} ({})?", names.join(", "), style::size(size)),
        &format!("removing {}", names.join(", ")),
        yes,
    )?;
    for (name, dir) in &dirs {
        store.remove(dir).await?;
        style::info(&format!("Removed {name}"));
    }
    Ok(())
}

async fn verify(settings: &Settings, ids: &[String]) -> Result<()> {
    let store = Store::new(settings.models_dir());
    let dirs = if ids.is_empty() {
        all_installed(&store)
    } else {
        installed_dirs(settings, &store, ids)?
    };
    if dirs.is_empty() {
        style::info("No models are installed.");
        return Ok(());
    }
    let mut failed = Vec::new();
    for (name, dir) in dirs {
        let spinner = run::spinner(format!("Verifying {name}"));
        let checked = dir.clone();
        let result = tokio::task::spawn_blocking(move || store::verify(&checked))
            .await
            .map_err(|e| Error::new(e.to_string()))?;
        spinner.finish_and_clear();
        match result {
            Ok(()) => println!("{name}: ok"),
            Err(e) => {
                println!("{name}: {}", e.message);
                failed.push(name);
            }
        }
    }
    if !failed.is_empty() {
        return Err(
            Error::new(format!("{} failed verification", failed.join(", "))).help(format!(
                "download again: transcribe pull --force {}",
                failed.join(" ")
            )),
        );
    }
    Ok(())
}

fn config(settings: &Settings) {
    let loaded = catalog::cached_or_embedded(&settings.cache_dir.value);
    let config = &settings.config;
    let state = if config.read { "found" } else { "not read" };
    let from = |source: &Source| match source {
        Source::Default => String::new(),
        other => format!(", {other}"),
    };
    println!(
        "config file    {} ({state}{})",
        config.path.display(),
        from(&config.source)
    );
    println!(
        "cache          {} ({})",
        settings.cache_dir.value.display(),
        settings.cache_dir.source
    );
    println!("catalog        {}", loaded.describe());
    println!();
    let rows = [
        (
            "model",
            settings.model.value.clone(),
            &settings.model.source,
        ),
        (
            "language",
            settings
                .language
                .value
                .clone()
                .unwrap_or_else(|| "auto".to_owned()),
            &settings.language.source,
        ),
        (
            "format",
            settings.format.value.name().to_owned(),
            &settings.format.source,
        ),
        (
            "timestamps",
            settings.timestamps.value.to_string(),
            &settings.timestamps.source,
        ),
        (
            "compute_units",
            settings
                .compute_units
                .value
                .map_or("package".to_owned(), |u| u.name().to_owned()),
            &settings.compute_units.source,
        ),
    ];
    let width = rows.iter().map(|(_, v, _)| v.len()).max().unwrap_or(0);
    for (key, value, source) in rows {
        println!("{key:<14} {value:<width$}  {source}");
    }
}
