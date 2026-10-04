//! Model packages: the distribution format of this crate (format 3, specified in
//! `docs/spec/model-package.md` at the repository root).
//!
//! A package is a directory whose `manifest.json` lists every file with its size and
//! SHA-256:
//!
//! - **config** (`config.json`): architecture hyperparameters and decoding rules, read by
//!   the architecture's loader ([`Package::config`]);
//! - **vocabulary** (`vocab.<kind>`), e.g. tiktoken ([`Package::vocabulary`]);
//! - **models** (`coreml/<name>.mlmodelc/…`): compiled Core ML models with their weights,
//!   each with the compute units the exporter chose and, for multifunction models, their
//!   functions ([`Package::model`], [`Package::load_model`]);
//! - **weights** (`weights/<file>`, optional): files the runtime reads itself, e.g. a
//!   transducer decoder's int8 weights ([`Package::weights`]).
//!
//! [`Package::open`] reads and validates the manifest; [`Package::verify`] checks file
//! hashes, e.g. after a download.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use transcribe_coreml::{ComputeUnits, Model, ModelOptions};

/// Package format this crate reads.
pub const FORMAT: u32 = 3;

pub const MANIFEST: &str = "manifest.json";

#[derive(Debug, thiserror::Error)]
pub enum PackageError {
    #[error("reading {path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    #[error("parsing {path}: {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("package format {0} is not supported (expected {FORMAT}); re-export the model")]
    UnsupportedFormat(u32),
    #[error("invalid manifest: {0}")]
    InvalidManifest(String),
    #[error("{path}: {actual} bytes, the manifest lists {expected}")]
    SizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    #[error("{path}: SHA-256 {actual}, the manifest lists {expected}")]
    HashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("vocabulary is {actual}, expected {expected}")]
    VocabularyKind { expected: String, actual: String },
    #[error("the package has no model `{0}`")]
    MissingModel(String),
    #[error("the package has no weights `{0}`")]
    MissingWeights(String),
    #[error("weights `{name}` are {actual}, expected {expected}")]
    WeightsKind {
        name: String,
        expected: String,
        actual: String,
    },
    #[error(transparent)]
    CoreMl(#[from] transcribe_coreml::Error),
}

/// `manifest.json`. Unknown fields are ignored, so later versions of the format may add
/// optional fields.
#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub format: u32,
    /// Package name, e.g. `whisper-tiny.en`.
    pub name: String,
    /// Selects the loader and the meaning of `config` and the models, e.g. `whisper`.
    pub architecture: String,
    /// SPDX license expression of the weights.
    pub license: String,
    /// Where the weights come from (checkpoint URL or name).
    pub source: String,
    pub config: FileEntry,
    pub vocabulary: Vocabulary,
    /// coremltools version that converted the models.
    pub coremltools: String,
    /// Oldest macOS that runs them (stateful and multifunction models need 15.0).
    pub minimum_macos: String,
    /// Model name (defined by the architecture) -> compiled model.
    pub models: BTreeMap<String, ModelEntry>,
    /// Weights name (defined by the architecture) -> a file the runtime reads itself.
    #[serde(default)]
    pub weights: BTreeMap<String, WeightsEntry>,
    /// Files whose terms require a copy with the weights (e.g. a license), at the package
    /// root.
    #[serde(default)]
    pub notices: Vec<FileEntry>,
}

/// A compiled Core ML model (`.mlmodelc` directory) of a package.
#[derive(Clone, Debug, Deserialize)]
pub struct ModelEntry {
    /// The `.mlmodelc` directory, relative to the package.
    pub path: String,
    /// Compute units the exporter chose: `cpu`, `gpu`, `ane` or `all`.
    pub compute_units: String,
    /// Functions of a multifunction model, the default first; empty for one function.
    #[serde(default)]
    pub functions: Vec<String>,
    /// Weight compression (e.g. `6-bit k-means palettes per tensor`), if any.
    #[serde(default)]
    pub compression: Option<String>,
    /// Every file of the directory.
    pub files: Vec<FileEntry>,
}

/// A file of the package.
#[derive(Clone, Debug, Deserialize)]
pub struct FileEntry {
    /// Relative to the package directory, `/`-separated.
    pub path: String,
    pub bytes: u64,
    /// Lowercase hex.
    pub sha256: String,
}

/// A weights file of a package, read by the runtime (not Core ML).
#[derive(Clone, Debug, Deserialize)]
pub struct WeightsEntry {
    /// Format of the file, defined with the architecture, e.g. `transducer-int8`.
    pub kind: String,
    #[serde(flatten)]
    pub file: FileEntry,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Vocabulary {
    /// File format, e.g. `tiktoken`.
    pub kind: String,
    #[serde(flatten)]
    pub file: FileEntry,
}

/// A model package on disk with a validated manifest.
#[derive(Clone, Debug)]
pub struct Package {
    dir: PathBuf,
    manifest: Manifest,
}

impl Package {
    /// Reads and validates `dir/manifest.json`. Does not read the other files.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PackageError> {
        let dir = dir.as_ref().to_owned();
        let path = dir.join(MANIFEST);
        let text = read(&path)?;
        let json = |source| PackageError::Json {
            path: path.clone(),
            source,
        };
        #[derive(Deserialize)]
        struct Header {
            format: u32,
        }
        let header: Header = serde_json::from_slice(&text).map_err(json)?;
        if header.format != FORMAT {
            return Err(PackageError::UnsupportedFormat(header.format));
        }
        let manifest: Manifest = serde_json::from_slice(&text).map_err(json)?;
        validate(&manifest)?;
        Ok(Self { dir, manifest })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn path(&self, file: &FileEntry) -> PathBuf {
        self.dir.join(&file.path)
    }

    /// Parses `config.json` into the architecture's configuration type.
    pub fn config<T: DeserializeOwned>(&self) -> Result<T, PackageError> {
        let file = &self.manifest.config;
        let path = self.path(file);
        let bytes = self.read_checked(file)?;
        serde_json::from_slice(&bytes).map_err(|source| PackageError::Json { path, source })
    }

    /// The vocabulary file's contents; it must be of `kind`.
    pub fn vocabulary(&self, kind: &str) -> Result<Vec<u8>, PackageError> {
        let vocabulary = &self.manifest.vocabulary;
        if vocabulary.kind != kind {
            return Err(PackageError::VocabularyKind {
                expected: kind.to_owned(),
                actual: vocabulary.kind.clone(),
            });
        }
        self.read_checked(&vocabulary.file)
    }

    /// Model `name` and the path of its `.mlmodelc` directory. Checks the size of every
    /// file of the model.
    pub fn model(&self, name: &str) -> Result<(&ModelEntry, PathBuf), PackageError> {
        let model = self
            .manifest
            .models
            .get(name)
            .ok_or_else(|| PackageError::MissingModel(name.to_owned()))?;
        for file in &model.files {
            self.check_size(file)?;
        }
        Ok((model, self.dir.join(&model.path)))
    }

    /// Loads model `name` (function `function` of a multifunction model) on `units`, or on
    /// the compute units the package records. The first load of a model on the Neural
    /// Engine compiles it (seconds).
    pub fn load_model(
        &self,
        name: &str,
        function: Option<String>,
        units: Option<ComputeUnits>,
    ) -> Result<Model, PackageError> {
        let (entry, path) = self.model(name)?;
        let compute_units = units
            .or_else(|| ComputeUnits::parse(&entry.compute_units))
            .unwrap_or_default();
        Ok(Model::load(
            path,
            &ModelOptions {
                compute_units,
                function,
            },
        )?)
    }

    /// The contents of weights file `name`, which must be of `kind`.
    pub fn weights(&self, name: &str, kind: &str) -> Result<Vec<u8>, PackageError> {
        let weights = self
            .manifest
            .weights
            .get(name)
            .ok_or_else(|| PackageError::MissingWeights(name.to_owned()))?;
        if weights.kind != kind {
            return Err(PackageError::WeightsKind {
                name: name.to_owned(),
                expected: kind.to_owned(),
                actual: weights.kind.clone(),
            });
        }
        self.read_checked(&weights.file)
    }

    /// Every file of the package: config, vocabulary, the models' and weights files and the
    /// notices.
    pub fn files(&self) -> Vec<&FileEntry> {
        let m = &self.manifest;
        let mut files = vec![&m.config, &m.vocabulary.file];
        files.extend(m.models.values().flat_map(|model| &model.files));
        files.extend(m.weights.values().map(|weights| &weights.file));
        files.extend(&m.notices);
        files
    }

    /// Checks the size and SHA-256 of every file ([`Package::files`]). Reads all of them:
    /// meant for after a download, not for every load.
    pub fn verify(&self) -> Result<(), PackageError> {
        for file in self.files() {
            let path = self.path(file);
            self.check_size(file)?;
            let actual = sha256(&path)?;
            if actual != file.sha256 {
                return Err(PackageError::HashMismatch {
                    path,
                    expected: file.sha256.clone(),
                    actual,
                });
            }
        }
        Ok(())
    }

    fn check_size(&self, file: &FileEntry) -> Result<(), PackageError> {
        let path = self.path(file);
        let actual = std::fs::metadata(&path)
            .map_err(|source| PackageError::Io {
                path: path.clone(),
                source,
            })?
            .len();
        if actual != file.bytes {
            return Err(PackageError::SizeMismatch {
                path,
                expected: file.bytes,
                actual,
            });
        }
        Ok(())
    }

    fn read_checked(&self, file: &FileEntry) -> Result<Vec<u8>, PackageError> {
        self.check_size(file)?;
        read(&self.path(file))
    }
}

fn read(path: &Path) -> Result<Vec<u8>, PackageError> {
    std::fs::read(path).map_err(|source| PackageError::Io {
        path: path.to_owned(),
        source,
    })
}

fn sha256(path: &Path) -> Result<String, PackageError> {
    let io = |source| PackageError::Io {
        path: path.to_owned(),
        source,
    };
    let mut file = File::open(path).map_err(io)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buffer).map_err(io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn validate(manifest: &Manifest) -> Result<(), PackageError> {
    let invalid = |message: String| Err(PackageError::InvalidManifest(message));
    if manifest.models.is_empty() {
        return invalid("no models".into());
    }
    let mut files: Vec<&FileEntry> = vec![&manifest.config, &manifest.vocabulary.file];
    for (name, model) in &manifest.models {
        let inside = |file: &&FileEntry| {
            file.path
                .strip_prefix(model.path.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
        };
        if model.files.is_empty() || !model.files.iter().all(|f| inside(&f)) {
            return invalid(format!(
                "model `{name}`: its files must be inside `{}`",
                model.path
            ));
        }
        if ComputeUnits::parse(&model.compute_units).is_none() {
            return invalid(format!(
                "model `{name}`: unknown compute units `{}`",
                model.compute_units
            ));
        }
        files.extend(&model.files);
    }
    files.extend(manifest.weights.values().map(|weights| &weights.file));
    files.extend(&manifest.notices);
    let mut seen = std::collections::BTreeSet::new();
    for file in files {
        let path = Path::new(&file.path);
        let relative = !file.path.is_empty()
            && !file.path.contains('\\')
            && path
                .components()
                .all(|component| matches!(component, Component::Normal(_)));
        if !relative {
            return invalid(format!(
                "`{}` is not a relative path inside the package",
                file.path
            ));
        }
        if file.path == MANIFEST || !seen.insert(file.path.as_str()) {
            return invalid(format!("`{}` is listed twice", file.path));
        }
        let hex = file.sha256.len() == 64
            && file
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !hex {
            return invalid(format!(
                "`{}`: sha256 must be 64 lowercase hex digits",
                file.path
            ));
        }
    }
    Ok(())
}
