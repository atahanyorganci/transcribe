//! Model packages: the distribution format of this crate (format 2, specified in
//! `docs/spec/model-package.md` at the repository root).
//!
//! A package is a directory whose `manifest.json` lists four kinds of files, each of which
//! can be versioned, cached and downloaded separately:
//!
//! - **config** (`config.json`): architecture hyperparameters and decoding rules, read by
//!   the architecture's loader ([`Package::config`]);
//! - **vocabulary** (`vocab.<kind>`), e.g. tiktoken ([`Package::vocabulary`]);
//! - **weights** (`weights.safetensors`, or shards): every tensor, once;
//! - **graphs** (`graphs/mlx-<major.minor>/<device>/<name>.mlxfn`): MLX functions that take
//!   the weights as keyword arguments, so they hold no tensors. A graph set is specific to
//!   an MLX minor release and a device; a package may list several, and only one per device
//!   needs to be present.
//!
//! A Core ML package ([`Runtime::CoreMl`]) has no weights or graphs: its computation is a
//! set of compiled Core ML models (`coreml/<name>.mlmodelc`, weights embedded), listed with
//! every file in the manifest's `coreml` section ([`CoreMl`]).
//!
//! [`Package::open`] reads and validates the manifest without touching MLX;
//! [`Package::load`] loads the weights and binds them to the graphs of one device (on the
//! MLX thread); [`Package::verify`] checks file hashes, e.g. after a download.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use transcribe_mlx::{Array, Device, Function, ImportedFunction, Stream, eval, load_safetensors};

/// Package format this crate reads.
pub const FORMAT: u32 = 2;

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
    #[error(
        "no {device} graphs for MLX {mlx} (the package has {available:?}); download them or \
         re-export the model"
    )]
    NoGraphs {
        device: &'static str,
        mlx: String,
        available: Vec<String>,
    },
    #[error("the {device} graphs lack `{name}`")]
    MissingGraph { device: &'static str, name: String },
    #[error("weight `{0}` is in more than one weights file")]
    DuplicateWeight(String),
    #[error("this is a {actual:?} package; expected {expected:?}")]
    Runtime { expected: Runtime, actual: Runtime },
    #[error("the package has no Core ML model `{0}`")]
    MissingModel(String),
    #[error(transparent)]
    Mlx(#[from] transcribe_mlx::Error),
    #[error(transparent)]
    CoreMl(#[from] transcribe_coreml::Error),
}

/// `manifest.json`. Unknown fields are ignored, so later versions of format 2 may add
/// optional fields.
#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub format: u32,
    /// Package name, e.g. `whisper-tiny.en`.
    pub name: String,
    /// Selects the loader and the meaning of `config` and the graphs, e.g. `whisper`.
    pub architecture: String,
    /// SPDX license expression of the weights.
    pub license: String,
    /// Where the weights come from (checkpoint URL or name).
    pub source: String,
    pub config: FileEntry,
    pub vocabulary: Vocabulary,
    /// MLX weights; `null` in Core ML packages.
    pub weights: Option<Weights>,
    /// MLX graph sets; empty in Core ML packages.
    #[serde(default)]
    pub graphs: Vec<GraphSet>,
    /// Compiled Core ML models; absent in MLX packages.
    #[serde(default)]
    pub coreml: Option<CoreMl>,
}

/// What runs a package's computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Runtime {
    /// Weights and `.mlxfn` graphs, run by MLX.
    Mlx,
    /// Compiled Core ML models.
    CoreMl,
}

/// The `coreml` section of a manifest: the package's Core ML models.
#[derive(Clone, Debug, Deserialize)]
pub struct CoreMl {
    /// coremltools version that converted the models.
    pub coremltools: String,
    /// Oldest macOS that runs them (stateful and multifunction models need 15.0).
    pub minimum_macos: String,
    /// Model name (defined by the architecture) -> compiled model.
    pub models: BTreeMap<String, CoreMlModel>,
}

/// A compiled Core ML model (`.mlmodelc` directory) of a package.
#[derive(Clone, Debug, Deserialize)]
pub struct CoreMlModel {
    /// The `.mlmodelc` directory, relative to the package.
    pub path: String,
    /// Compute units the exporter chose: `cpu`, `gpu`, `ane` or `all`.
    pub compute_units: String,
    /// Functions of a multifunction model, the default first; empty for one function.
    #[serde(default)]
    pub functions: Vec<String>,
    /// Weight compression (e.g. `int8 per-channel`), if any.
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

#[derive(Clone, Debug, Deserialize)]
pub struct Vocabulary {
    /// File format, e.g. `tiktoken`.
    pub kind: String,
    #[serde(flatten)]
    pub file: FileEntry,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Weights {
    /// Floating-point dtype of the tensors (`float32`, `float16`, `bfloat16`).
    pub dtype: String,
    pub quantization: Option<Quantization>,
    /// Safetensors files; their tensor names are disjoint.
    pub files: Vec<FileEntry>,
}

/// MLX quantization (`mx.quantize`) of the linear and embedding weights.
#[derive(Clone, Debug, Deserialize)]
pub struct Quantization {
    pub bits: u32,
    pub group_size: u32,
    pub mode: String,
}

/// The graphs exported for one device with one MLX version.
#[derive(Clone, Debug, Deserialize)]
pub struct GraphSet {
    /// MLX version that exported the graphs; they load with the same major.minor version.
    pub mlx: String,
    /// `gpu` or `cpu`.
    pub device: String,
    /// Graph name (defined by the architecture) -> `.mlxfn` file.
    pub files: BTreeMap<String, FileEntry>,
}

/// `0.32.3` -> `0.32`: graphs are compatible within a minor MLX release.
pub fn mlx_series(version: &str) -> &str {
    match version.match_indices('.').nth(1) {
        Some((index, _)) => &version[..index],
        None => version,
    }
}

pub fn device_name(device: Device) -> &'static str {
    match device {
        Device::Gpu => "gpu",
        Device::Cpu => "cpu",
    }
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

    pub fn runtime(&self) -> Runtime {
        if self.manifest.coreml.is_some() {
            Runtime::CoreMl
        } else {
            Runtime::Mlx
        }
    }

    /// The `coreml` section; fails for MLX packages.
    pub fn coreml(&self) -> Result<&CoreMl, PackageError> {
        self.manifest.coreml.as_ref().ok_or(PackageError::Runtime {
            expected: Runtime::CoreMl,
            actual: Runtime::Mlx,
        })
    }

    /// Core ML model `name` and the path of its `.mlmodelc` directory. Checks the size of
    /// every file of the model.
    pub fn coreml_model(&self, name: &str) -> Result<(&CoreMlModel, PathBuf), PackageError> {
        let model = self
            .coreml()?
            .models
            .get(name)
            .ok_or_else(|| PackageError::MissingModel(name.to_owned()))?;
        for file in &model.files {
            self.check_size(file)?;
        }
        Ok((model, self.dir.join(&model.path)))
    }

    /// Every file of a Core ML package: config, vocabulary and the models' files.
    pub fn coreml_files(&self) -> Result<Vec<&FileEntry>, PackageError> {
        let m = &self.manifest;
        let mut files = vec![&m.config, &m.vocabulary.file];
        files.extend(
            self.coreml()?
                .models
                .values()
                .flat_map(|model| &model.files),
        );
        Ok(files)
    }

    /// Checks the size and SHA-256 of every file of a Core ML package
    /// ([`Package::coreml_files`]).
    pub fn verify_coreml(&self) -> Result<(), PackageError> {
        self.verify_files(&self.coreml_files()?)
    }

    fn mlx_weights(&self) -> Result<&Weights, PackageError> {
        self.manifest.weights.as_ref().ok_or(PackageError::Runtime {
            expected: Runtime::Mlx,
            actual: Runtime::CoreMl,
        })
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

    /// The graph set for `device` compatible with the linked MLX, if the manifest lists one.
    /// Its files may be missing (not downloaded).
    pub fn graph_set(&self, device: Device) -> Result<&GraphSet, PackageError> {
        let runtime = transcribe_mlx::version()?;
        let name = device_name(device);
        self.manifest
            .graphs
            .iter()
            .find(|set| set.device == name && mlx_series(&set.mlx) == mlx_series(&runtime))
            .ok_or_else(|| PackageError::NoGraphs {
                device: name,
                mlx: runtime.clone(),
                available: self
                    .manifest
                    .graphs
                    .iter()
                    .map(|set| format!("{} (MLX {})", set.device, set.mlx))
                    .collect(),
            })
    }

    /// Devices whose graphs for the linked MLX are listed and present on disk.
    pub fn devices(&self) -> Vec<Device> {
        [Device::Gpu, Device::Cpu]
            .into_iter()
            .filter(|&device| {
                self.graph_set(device)
                    .is_ok_and(|set| set.files.values().all(|file| self.path(file).is_file()))
            })
            .collect()
    }

    /// Every file `device` needs: config, vocabulary, weights and its graphs.
    pub fn files(&self, device: Device) -> Result<Vec<&FileEntry>, PackageError> {
        let m = &self.manifest;
        let mut files = vec![&m.config, &m.vocabulary.file];
        files.extend(&self.mlx_weights()?.files);
        files.extend(self.graph_set(device)?.files.values());
        Ok(files)
    }

    /// Checks the size and SHA-256 of every file `device` needs ([`Package::files`]).
    /// Reads all of them: meant for after a download, not for every load.
    pub fn verify(&self, device: Device) -> Result<(), PackageError> {
        self.verify_files(&self.files(device)?)
    }

    fn verify_files(&self, files: &[&FileEntry]) -> Result<(), PackageError> {
        for &file in files {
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

    /// Loads the weights and the graphs of `device`, and binds the weights to every graph
    /// (each graph takes all weights as keyword arguments). Compiled graphs fuse kernels;
    /// MLX compiles CPU kernels with a C++ compiler at run time, so only compile GPU graphs
    /// in distributed apps.
    ///
    /// Runs MLX: call it on the MLX thread ([`transcribe_mlx::runtime`]).
    pub fn load(&self, device: Device, compile: bool) -> Result<Graphs, PackageError> {
        let set = self.graph_set(device)?;
        for file in self.files(device)? {
            self.check_size(file)?;
        }
        let stream = Stream::new(Device::Cpu)?;
        let mut weights = BTreeMap::new();
        for file in &self.mlx_weights()?.files {
            for (name, array) in load_safetensors(self.path(file), &stream)?.arrays {
                if weights.insert(name.clone(), array).is_some() {
                    return Err(PackageError::DuplicateWeight(name));
                }
            }
        }
        // Read everything now: compiled graphs then treat the weights as constants, and the
        // files may be replaced while the model is loaded.
        eval(&weights.values().collect::<Vec<_>>())?;
        let mut functions = BTreeMap::new();
        for (name, file) in &set.files {
            let function = ImportedFunction::load(self.path(file))?.bind(&weights)?;
            let function = if compile {
                function.compile(false)?
            } else {
                function
            };
            functions.insert(name.clone(), function);
        }
        Ok(Graphs {
            device,
            functions,
            weights,
        })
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

/// A package's graphs for one device, bound to its weights; lives on the MLX thread.
pub struct Graphs {
    device: Device,
    functions: BTreeMap<String, Function>,
    weights: BTreeMap<String, Array>,
}

impl Graphs {
    pub fn device(&self) -> Device {
        self.device
    }

    /// Removes and returns graph `name`.
    pub fn take(&mut self, name: &str) -> Result<Function, PackageError> {
        self.functions
            .remove(name)
            .ok_or_else(|| PackageError::MissingGraph {
                device: device_name(self.device),
                name: name.to_owned(),
            })
    }

    /// The loaded weights (shared with the graphs).
    pub fn weights(&self) -> &BTreeMap<String, Array> {
        &self.weights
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
    let mut files: Vec<&FileEntry> = vec![&manifest.config, &manifest.vocabulary.file];
    match (&manifest.weights, &manifest.coreml) {
        (Some(weights), None) => {
            if weights.files.is_empty() {
                return invalid("no weights files".into());
            }
            files.extend(&weights.files);
        }
        (None, Some(coreml)) => {
            if !manifest.graphs.is_empty() {
                return invalid("a Core ML package has no MLX graphs".into());
            }
            if coreml.models.is_empty() {
                return invalid("no Core ML models".into());
            }
            for (name, model) in &coreml.models {
                let inside = |file: &&FileEntry| {
                    file.path
                        .strip_prefix(model.path.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
                };
                if model.files.is_empty() || !model.files.iter().all(|f| inside(&f)) {
                    return invalid(format!(
                        "Core ML model `{name}`: its files must be inside `{}`",
                        model.path
                    ));
                }
                if !matches!(model.compute_units.as_str(), "cpu" | "gpu" | "ane" | "all") {
                    return invalid(format!(
                        "Core ML model `{name}`: unknown compute units `{}`",
                        model.compute_units
                    ));
                }
                files.extend(&model.files);
            }
        }
        (Some(_), Some(_)) => return invalid("both MLX weights and Core ML models".into()),
        (None, None) => return invalid("neither MLX weights nor Core ML models".into()),
    }
    for set in &manifest.graphs {
        if !matches!(set.device.as_str(), "gpu" | "cpu") {
            return invalid(format!("unknown device `{}`", set.device));
        }
        files.extend(set.files.values());
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_series_keeps_major_minor() {
        assert_eq!(mlx_series("0.32.3"), "0.32");
        assert_eq!(mlx_series("0.32"), "0.32");
        assert_eq!(mlx_series("1.0.0.dev1"), "1.0");
    }
}
