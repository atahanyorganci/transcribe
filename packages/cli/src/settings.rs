//! Settings: the XDG locations, the config file, and precedence (flag > environment variable >
//! config file > default), each value with its source for `transcribe config`.

use std::{
    ffi::OsString,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
};

use clap::ValueEnum;

use crate::{
    cli::{Format, Global, RunArgs, Units},
    error::{Error, Result},
    style,
};

pub const DEFAULT_MODEL: &str = "parakeet-tdt-0.6b-v3";
const KEYS: [&str; 6] = [
    "model",
    "language",
    "format",
    "timestamps",
    "compute_units",
    "cache_dir",
];

/// Where a value comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Default,
    /// An XDG base directory variable.
    Xdg(&'static str),
    ConfigFile,
    Env(&'static str),
    Flag,
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Default => f.write_str("default"),
            Self::Xdg(name) | Self::Env(name) => f.write_str(name),
            Self::ConfigFile => f.write_str("config file"),
            Self::Flag => f.write_str("flag"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Setting<T> {
    pub value: T,
    pub source: Source,
}

fn setting<T>(value: T, source: Source) -> Setting<T> {
    Setting { value, source }
}

#[derive(Clone, Debug)]
pub struct ConfigFile {
    pub path: PathBuf,
    pub source: Source,
    /// Whether it was read (missing, or `--no-config`, otherwise).
    pub read: bool,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub config: ConfigFile,
    pub cache_dir: Setting<PathBuf>,
    pub model: Setting<String>,
    /// `None`: `auto`, the model detects the language.
    pub language: Setting<Option<String>>,
    pub format: Setting<Format>,
    pub timestamps: Setting<bool>,
    /// `None`: each model's own compute units (`package`).
    pub compute_units: Setting<Option<Units>>,
}

impl Settings {
    /// Resolves the settings from the command line, the process environment and the config file.
    pub fn resolve(global: &Global, run: &RunArgs) -> Result<Self> {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or_else(|| Error::usage("HOME isn't set"))?;
        resolve(global, run, &|name| std::env::var_os(name), &home)
    }

    pub fn models_dir(&self) -> PathBuf {
        self.cache_dir.value.join("models")
    }
}

/// An XDG base directory: the variable's value if it is an absolute path (the
/// specification ignores relative ones), else `home/default`.
pub fn base_dir(
    variable: &'static str,
    value: Option<OsString>,
    home: &Path,
    default: &str,
) -> Setting<PathBuf> {
    match value.map(PathBuf::from) {
        Some(path) if path.is_absolute() => setting(path, Source::Xdg(variable)),
        _ => setting(home.join(default), Source::Default),
    }
}

/// Creates `path` and its missing parents with mode 0700 (the XDG specification's mode).
pub fn create_private_dir(path: &Path) -> Result<()> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
        .map_err(|e| Error::from(e).context(path.display()))
}

fn resolve(
    global: &Global,
    run: &RunArgs,
    env: &dyn Fn(&str) -> Option<OsString>,
    home: &Path,
) -> Result<Settings> {
    let env = |name: &'static str| env(name).filter(|value| !value.is_empty());
    let config_path = if let Some(path) = &global.config {
        setting(path.clone(), Source::Flag)
    } else if let Some(path) = env("TRANSCRIBE_CONFIG") {
        setting(PathBuf::from(path), Source::Env("TRANSCRIBE_CONFIG"))
    } else {
        let base = base_dir("XDG_CONFIG_HOME", env("XDG_CONFIG_HOME"), home, ".config");
        setting(
            base.value.join("transcribe").join("config.toml"),
            base.source,
        )
    };
    let explicit = matches!(config_path.source, Source::Flag | Source::Env(_));
    let (table, read) = if global.no_config {
        (toml::Table::new(), false)
    } else {
        match std::fs::read_to_string(&config_path.value) {
            Ok(text) => (parse(&text, &config_path.value)?, true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !explicit => {
                (toml::Table::new(), false)
            }
            Err(e) => {
                return Err(Error::usage(format!(
                    "{}: {e}",
                    config_path.value.display()
                )));
            }
        }
    };
    let file = Config {
        table: &table,
        path: &config_path.value,
    };

    let model = if let Some(model) = &run.model {
        setting(model.clone(), Source::Flag)
    } else if let Some(model) = env("TRANSCRIBE_MODEL") {
        setting(
            model.to_string_lossy().into_owned(),
            Source::Env("TRANSCRIBE_MODEL"),
        )
    } else if let Some(model) = file.string("model")? {
        setting(model, Source::ConfigFile)
    } else {
        setting(DEFAULT_MODEL.to_owned(), Source::Default)
    };
    let auto = |code: String| (code != "auto").then_some(code);
    let language = if let Some(code) = &run.language {
        setting(auto(code.clone()), Source::Flag)
    } else if let Some(code) = file.string("language")? {
        setting(auto(code), Source::ConfigFile)
    } else {
        setting(None, Source::Default)
    };
    let format = if let Some(format) = run.format {
        setting(format, Source::Flag)
    } else if let Some(name) = file.string("format")? {
        let format = Format::from_str(&name, false)
            .map_err(|_| file.invalid("format", "text, srt, vtt or json"))?;
        setting(format, Source::ConfigFile)
    } else {
        setting(Format::Text, Source::Default)
    };
    let timestamps = if run.no_timestamps {
        setting(false, Source::Flag)
    } else if let Some(on) = file.boolean("timestamps")? {
        setting(on, Source::ConfigFile)
    } else {
        setting(true, Source::Default)
    };
    let compute_units = if let Some(units) = run.units {
        setting(Some(units), Source::Flag)
    } else if let Some(name) = file.string("compute_units")? {
        let units = match name.as_str() {
            "package" => None,
            other => Some(
                Units::from_str(other, false)
                    .map_err(|_| file.invalid("compute_units", "package, cpu, gpu, ane or all"))?,
            ),
        };
        setting(units, Source::ConfigFile)
    } else {
        setting(None, Source::Default)
    };
    let cache_dir = if let Some(dir) = &global.cache_dir {
        setting(dir.clone(), Source::Flag)
    } else if let Some(dir) = env("TRANSCRIBE_CACHE_DIR") {
        setting(PathBuf::from(dir), Source::Env("TRANSCRIBE_CACHE_DIR"))
    } else if let Some(dir) = file.string("cache_dir")? {
        setting(file.path_value(&dir, home), Source::ConfigFile)
    } else {
        let base = base_dir("XDG_CACHE_HOME", env("XDG_CACHE_HOME"), home, ".cache");
        setting(base.value.join("transcribe"), base.source)
    };
    Ok(Settings {
        config: ConfigFile {
            path: config_path.value,
            source: config_path.source,
            read,
        },
        cache_dir,
        model,
        language,
        format,
        timestamps,
        compute_units,
    })
}

/// The config file's table; unknown keys are warnings.
fn parse(text: &str, path: &Path) -> Result<toml::Table> {
    let table: toml::Table =
        toml::from_str(text).map_err(|e| Error::usage(format!("{}: {e}", path.display())))?;
    for key in unknown_keys(&table) {
        style::warning(&format!(
            "{}: unknown key `{key}` (ignored)",
            path.display()
        ));
    }
    Ok(table)
}

fn unknown_keys(table: &toml::Table) -> Vec<&str> {
    table
        .keys()
        .map(String::as_str)
        .filter(|key| !KEYS.contains(key))
        .collect()
}

struct Config<'a> {
    table: &'a toml::Table,
    path: &'a Path,
}

impl Config<'_> {
    fn invalid(&self, key: &str, expected: &str) -> Error {
        Error::usage(format!(
            "{}: `{key}` must be {expected}",
            self.path.display()
        ))
    }

    fn string(&self, key: &str) -> Result<Option<String>> {
        match self.table.get(key) {
            None => Ok(None),
            Some(toml::Value::String(value)) if !value.is_empty() => Ok(Some(value.clone())),
            Some(_) => Err(self.invalid(key, "a non-empty string")),
        }
    }

    fn boolean(&self, key: &str) -> Result<Option<bool>> {
        match self.table.get(key) {
            None => Ok(None),
            Some(toml::Value::Boolean(value)) => Ok(Some(*value)),
            Some(_) => Err(self.invalid(key, "true or false")),
        }
    }

    /// A path from the file: `~` is the home directory, relative paths are relative to the
    /// file's directory.
    fn path_value(&self, value: &str, home: &Path) -> PathBuf {
        if let Some(rest) = value.strip_prefix("~/") {
            home.join(rest)
        } else if value == "~" {
            home.to_owned()
        } else {
            let path = PathBuf::from(value);
            if path.is_absolute() {
                path
            } else {
                self.path.parent().unwrap_or(Path::new(".")).join(path)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use clap::Parser;

    use super::*;
    use crate::cli::Cli;

    fn settings(args: &[&str], env: &[(&str, &str)]) -> Result<Settings> {
        let cli = Cli::try_parse_from(["transcribe"].iter().chain(args)).unwrap();
        let env: HashMap<String, OsString> = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), OsString::from(v)))
            .collect();
        resolve(
            &cli.global,
            &cli.run,
            &|name| env.get(name).cloned(),
            Path::new("/home/u"),
        )
    }

    #[test]
    fn xdg_variables_count_only_when_absolute() {
        let home = Path::new("/home/u");
        let dir = |value: Option<&str>| {
            base_dir("XDG_CACHE_HOME", value.map(OsString::from), home, ".cache")
        };
        assert_eq!(
            dir(None),
            setting(PathBuf::from("/home/u/.cache"), Source::Default)
        );
        assert_eq!(dir(Some("relative/cache")).source, Source::Default);
        assert_eq!(
            dir(Some("/var/cache")),
            setting(PathBuf::from("/var/cache"), Source::Xdg("XDG_CACHE_HOME"))
        );

        let s = settings(
            &["a.wav"],
            &[("XDG_CACHE_HOME", ""), ("XDG_CONFIG_HOME", "/nowhere")],
        )
        .unwrap();
        assert_eq!(
            s.cache_dir.value,
            Path::new("/home/u/.cache/transcribe"),
            "empty is unset"
        );
        assert_eq!(s.config.path, Path::new("/nowhere/transcribe/config.toml"));
        assert!(!s.config.read, "a missing default config file is fine");
    }

    #[test]
    fn flags_beat_the_environment_which_beats_the_file_which_beats_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("config.toml");
        std::fs::write(
            &file,
            "model = \"whisper-base\"\nformat = \"srt\"\ncompute_units = \"ane\"\ncache_dir = \"cache\"\nmodle = 1\n",
        )
        .unwrap();
        let config = file.to_str().unwrap();

        let s = settings(&["a.wav", "-c", config], &[]).unwrap();
        assert!(s.config.read);
        assert_eq!(
            s.model,
            setting("whisper-base".to_owned(), Source::ConfigFile)
        );
        assert_eq!(s.format, setting(Format::Srt, Source::ConfigFile));
        assert_eq!(
            s.compute_units,
            setting(Some(Units::Ane), Source::ConfigFile)
        );
        assert_eq!(
            s.cache_dir.value,
            dir.path().join("cache"),
            "relative to the config file"
        );
        assert_eq!(s.language, setting(None, Source::Default));
        assert_eq!(s.timestamps, setting(true, Source::Default));

        let s = settings(
            &["a.wav", "-c", config],
            &[("TRANSCRIBE_MODEL", "cohere-transcribe-03-2026")],
        )
        .unwrap();
        assert_eq!(s.model.source, Source::Env("TRANSCRIBE_MODEL"));
        let s = settings(
            &[
                "a.wav",
                "-c",
                config,
                "-m",
                "x",
                "-f",
                "json",
                "-l",
                "auto",
                "--no-timestamps",
            ],
            &[("TRANSCRIBE_MODEL", "y")],
        )
        .unwrap();
        assert_eq!(s.model, setting("x".to_owned(), Source::Flag));
        assert_eq!(s.format, setting(Format::Json, Source::Flag));
        assert_eq!(s.language, setting(None, Source::Flag), "auto");
        assert_eq!(s.timestamps, setting(false, Source::Flag));

        let s = settings(&["a.wav", "--no-config"], &[("TRANSCRIBE_CONFIG", config)]).unwrap();
        assert!(!s.config.read);
        assert_eq!(s.model.value, DEFAULT_MODEL);
    }

    #[test]
    fn config_errors_name_the_file_and_key() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("config.toml");
        let config = file.to_str().unwrap();
        assert!(
            settings(&["a.wav", "-c", config], &[]).is_err(),
            "an explicit file must exist"
        );
        for (text, key) in [
            ("format = \"mp3\"", "format"),
            ("timestamps = \"yes\"", "timestamps"),
            ("compute_units = \"npu\"", "compute_units"),
            ("model = 3", "model"),
        ] {
            std::fs::write(&file, text).unwrap();
            let e = settings(&["a.wav", "-c", config], &[]).unwrap_err();
            assert_eq!(e.code, 2);
            assert!(
                e.message.contains(&format!("`{key}`")) && e.message.contains(config),
                "{}",
                e.message
            );
        }
        std::fs::write(&file, "model = ").unwrap();
        assert_eq!(settings(&["a.wav", "-c", config], &[]).unwrap_err().code, 2);
        let table: toml::Table = toml::from_str("model = \"x\"\nmodle = \"y\"").unwrap();
        assert_eq!(unknown_keys(&table), ["modle"]);
    }
}
