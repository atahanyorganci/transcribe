//! Model packages (`transcribe_model_darwin::package`), on small packages built here: a
//! weights file, a graph exported from Rust with the weights as keyword arguments, and a
//! manifest listing them.

#![cfg(target_os = "macos")]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use transcribe_coreml::{ComputeUnits, Model, ModelOptions, MultiArray};
use transcribe_mlx::{Array, Stream, export_function_kwargs, ops, runtime, save_safetensors};
use transcribe_model_darwin::{
    Device, Package, PackageError,
    package::{FORMAT, Runtime, mlx_series},
};

fn entry(dir: &Path, path: &str) -> Value {
    let bytes = std::fs::read(dir.join(path)).unwrap();
    let sha256: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    json!({ "path": path, "bytes": bytes.len(), "sha256": sha256 })
}

/// `affine(x) = x * w.scale + w.shift`; the weights are split over two shards.
fn write_package(dir: &Path) -> Value {
    let series = mlx_series(&transcribe_mlx::version().unwrap()).to_owned();
    let graph = format!("graphs/mlx-{series}/gpu/affine.mlxfn");
    let root = dir.to_owned();
    let graph_path = root.join(&graph);
    runtime::run(move || -> transcribe_mlx::Result<()> {
        let scale = BTreeMap::from([(
            "w.scale".to_owned(),
            Array::from_slice(&[2.0f32, 2.0, 2.0], &[3])?,
        )]);
        let shift = BTreeMap::from([(
            "w.shift".to_owned(),
            Array::from_slice(&[1.0f32, 0.0, -1.0], &[3])?,
        )]);
        save_safetensors(root.join("weights-1.safetensors"), &scale, &BTreeMap::new())?;
        save_safetensors(root.join("weights-2.safetensors"), &shift, &BTreeMap::new())?;
        let weights: BTreeMap<String, Array> = scale.into_iter().chain(shift).collect();
        std::fs::create_dir_all(graph_path.parent().unwrap()).unwrap();
        let x = Array::from_slice(&[0.0f32; 3], &[3])?;
        export_function_kwargs(
            &graph_path,
            |args, w| {
                let stream = Stream::new(Device::Gpu)?;
                let y = ops::multiply(&args[0], &w["w.scale"], &stream)?;
                Ok(vec![ops::add(&y, &w["w.shift"], &stream)?])
            },
            &[&x],
            &weights,
            false,
        )
    })
    .unwrap();
    std::fs::write(dir.join("config.json"), r#"{"width": 3}"#).unwrap();
    std::fs::write(dir.join("vocab.test"), "hello").unwrap();
    let mut vocabulary = entry(dir, "vocab.test");
    vocabulary["kind"] = json!("test");
    let manifest = json!({
        "format": FORMAT,
        "name": "affine",
        "architecture": "affine",
        "license": "Apache-2.0",
        "source": "tests/package.rs",
        "config": entry(dir, "config.json"),
        "vocabulary": vocabulary,
        "weights": {
            "dtype": "float32",
            "quantization": null,
            "files": [entry(dir, "weights-1.safetensors"), entry(dir, "weights-2.safetensors")],
        },
        "graphs": [{
            "mlx": transcribe_mlx::version().unwrap(),
            "device": "gpu",
            "files": { "affine": entry(dir, &graph) },
        }],
    });
    write_manifest(dir, &manifest);
    manifest
}

fn write_manifest(dir: &Path, manifest: &Value) {
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(manifest).unwrap(),
    )
    .unwrap();
}

fn package() -> (TempDir, Value) {
    let dir = TempDir::new().unwrap();
    let manifest = write_package(dir.path());
    (dir, manifest)
}

/// Opens the package after `edit`ing its manifest.
fn open_edited(
    dir: &Path,
    manifest: &Value,
    edit: impl FnOnce(&mut Value),
) -> Result<Package, PackageError> {
    let mut manifest = manifest.clone();
    edit(&mut manifest);
    write_manifest(dir, &manifest);
    Package::open(dir)
}

fn run_affine(package: Package, compile: bool) -> Vec<f32> {
    runtime::run(move || {
        let mut graphs = package.load(Device::Gpu, compile).unwrap();
        assert_eq!(graphs.weights().len(), 2);
        let affine = graphs.take("affine").unwrap();
        assert!(matches!(
            graphs.take("affine"),
            Err(PackageError::MissingGraph { .. })
        ));
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        affine.call(&[&x]).unwrap()[0].to_vec::<f32>().unwrap()
    })
}

#[test]
fn loads_binds_and_verifies() {
    let (dir, _) = package();
    let package = Package::open(dir.path()).unwrap();
    assert_eq!(package.manifest().name, "affine");
    assert_eq!(package.devices(), [Device::Gpu]);
    package.verify(Device::Gpu).unwrap();
    assert_eq!(package.files(Device::Gpu).unwrap().len(), 5);

    #[derive(serde::Deserialize)]
    struct Config {
        width: usize,
    }
    assert_eq!(package.config::<Config>().unwrap().width, 3);
    assert_eq!(package.vocabulary("test").unwrap(), b"hello");
    assert!(matches!(
        package.vocabulary("tiktoken"),
        Err(PackageError::VocabularyKind { .. })
    ));

    assert_eq!(run_affine(package.clone(), false), [3.0, 4.0, 5.0]);
    assert_eq!(run_affine(package, true), [3.0, 4.0, 5.0]);
}

#[test]
fn graphs_are_per_device_and_mlx_minor_version() {
    let (dir, manifest) = package();
    let package = Package::open(dir.path()).unwrap();
    assert!(matches!(
        package.graph_set(Device::Cpu),
        Err(PackageError::NoGraphs { device: "cpu", .. })
    ));
    let err = runtime::run(move || package.load(Device::Cpu, false).err().unwrap());
    assert!(matches!(err, PackageError::NoGraphs { .. }), "{err}");

    // Another patch release of the same minor version is compatible; another minor is not.
    let version = transcribe_mlx::version().unwrap();
    let patched = format!("{}.999", mlx_series(&version));
    let package = open_edited(dir.path(), &manifest, |m| {
        m["graphs"][0]["mlx"] = json!(patched)
    })
    .unwrap();
    assert_eq!(package.devices(), [Device::Gpu]);
    let package = open_edited(dir.path(), &manifest, |m| {
        m["graphs"][0]["mlx"] = json!("0.1.0")
    })
    .unwrap();
    assert!(package.devices().is_empty());
    assert!(matches!(
        package.graph_set(Device::Gpu),
        Err(PackageError::NoGraphs { .. })
    ));

    // Listed but not downloaded.
    let package = open_edited(dir.path(), &manifest, |_| {}).unwrap();
    assert_eq!(package.devices(), [Device::Gpu]);
    let graph: PathBuf = package.path(&package.graph_set(Device::Gpu).unwrap().files["affine"]);
    std::fs::remove_file(&graph).unwrap();
    assert!(package.devices().is_empty());
}

#[test]
fn detects_damaged_files() {
    let (dir, manifest) = package();
    let package = Package::open(dir.path()).unwrap();

    // Same size, other content: only the hash catches it.
    std::fs::write(dir.path().join("vocab.test"), "HELLO").unwrap();
    assert!(matches!(
        package.verify(Device::Gpu),
        Err(PackageError::HashMismatch { .. })
    ));
    std::fs::write(dir.path().join("vocab.test"), "hello").unwrap();
    package.verify(Device::Gpu).unwrap();

    // A truncated download fails the size check of every load.
    let package = open_edited(dir.path(), &manifest, |m| {
        m["weights"]["files"][1]["bytes"] = json!(1);
    })
    .unwrap();
    let err = runtime::run(move || package.load(Device::Gpu, false).err().unwrap());
    assert!(
        matches!(err, PackageError::SizeMismatch { expected: 1, .. }),
        "{err}"
    );

    // A weight in two shards.
    let package = open_edited(dir.path(), &manifest, |m| {
        let first = m["weights"]["files"][0].clone();
        let second = m["weights"]["files"][1].clone();
        m["weights"]["files"] = json!([first.clone(), second]);
        std::fs::copy(
            dir.path().join("weights-1.safetensors"),
            dir.path().join("copy.safetensors"),
        )
        .unwrap();
        let mut copy = first;
        copy["path"] = json!("copy.safetensors");
        m["weights"]["files"].as_array_mut().unwrap().push(copy);
    })
    .unwrap();
    let err = runtime::run(move || package.load(Device::Gpu, false).err().unwrap());
    assert!(
        matches!(&err, PackageError::DuplicateWeight(name) if name == "w.scale"),
        "{err}"
    );
}

#[test]
fn rejects_invalid_manifests() {
    let (dir, manifest) = package();
    let dir = dir.path();
    let invalid = |edit: &dyn Fn(&mut Value)| {
        let result = open_edited(dir, &manifest, edit);
        assert!(
            matches!(result, Err(PackageError::InvalidManifest(_))),
            "{:?}",
            result.map(|_| ())
        );
    };
    invalid(&|m| m["config"]["path"] = json!("../config.json"));
    invalid(&|m| m["config"]["path"] = json!("/etc/passwd"));
    invalid(&|m| m["config"]["path"] = json!("./config.json"));
    invalid(&|m| m["config"]["path"] = json!("a\\b"));
    invalid(&|m| m["config"]["path"] = json!("manifest.json"));
    invalid(&|m| m["config"]["path"] = json!("vocab.test"));
    invalid(&|m| m["config"]["sha256"] = json!("ABC"));
    invalid(&|m| m["graphs"][0]["device"] = json!("ane"));
    invalid(&|m| m["weights"]["files"] = json!([]));

    assert!(matches!(
        open_edited(dir, &manifest, |m| m["format"] = json!(1)),
        Err(PackageError::UnsupportedFormat(1))
    ));
    // Neither MLX weights nor Core ML models.
    invalid(&|m| {
        m.as_object_mut().unwrap().remove("weights");
    });
    // Unknown fields are ignored.
    open_edited(dir, &manifest, |m| m["languages"] = json!(["en"])).unwrap();
    assert!(matches!(
        Package::open(dir.join("missing")),
        Err(PackageError::Io { .. })
    ));
}

/// A Core ML package: the `transcribe-coreml` fixture `multi.mlmodelc` (`double`, `negate`)
/// as model `scale`, every file listed.
fn coreml_package() -> (TempDir, Value) {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../coreml/tests/fixtures/multi.mlmodelc");
    let mut files = Vec::new();
    for file in walk(&fixture) {
        let relative = file.strip_prefix(&fixture).unwrap();
        let path = format!("coreml/scale.mlmodelc/{}", relative.to_str().unwrap());
        std::fs::create_dir_all(root.join(&path).parent().unwrap()).unwrap();
        std::fs::copy(&file, root.join(&path)).unwrap();
        files.push(entry(root, &path));
    }
    std::fs::write(root.join("config.json"), r#"{"width": 4}"#).unwrap();
    std::fs::write(root.join("vocab.test"), "hello").unwrap();
    let mut vocabulary = entry(root, "vocab.test");
    vocabulary["kind"] = json!("test");
    let manifest = json!({
        "format": FORMAT,
        "name": "scale",
        "architecture": "scale",
        "license": "Apache-2.0",
        "source": "tests/package.rs",
        "config": entry(root, "config.json"),
        "vocabulary": vocabulary,
        "weights": null,
        "graphs": [],
        "coreml": {
            "coremltools": "9.0",
            "minimum_macos": "15.0",
            "models": {
                "scale": {
                    "path": "coreml/scale.mlmodelc",
                    "compute_units": "cpu",
                    "functions": ["double", "negate"],
                    "compression": null,
                    "files": files,
                }
            }
        }
    });
    write_manifest(root, &manifest);
    (dir, manifest)
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out.sort();
    out
}

#[test]
fn coreml_packages_list_and_load_their_models() {
    let (dir, _) = coreml_package();
    let package = Package::open(dir.path()).unwrap();
    assert_eq!(package.runtime(), Runtime::CoreMl);
    assert!(package.devices().is_empty());
    package.verify_coreml().unwrap();
    assert_eq!(package.coreml_files().unwrap().len(), 5);
    assert!(matches!(
        package.files(Device::Gpu),
        Err(PackageError::Runtime { .. })
    ));
    let (model, path) = package.coreml_model("scale").unwrap();
    assert_eq!(model.functions, ["double", "negate"]);
    let negate = Model::load(
        path,
        &ModelOptions {
            compute_units: ComputeUnits::CpuOnly,
            function: Some("negate".into()),
        },
    )
    .unwrap();
    let x = MultiArray::from_slice(&[1f32, 2.0, 3.0, 4.0], &[4]).unwrap();
    let y = negate.predict(&[("x", &x)]).unwrap().get("y").unwrap();
    assert_eq!(y.to_vec::<f32>().unwrap(), [-1.0, -2.0, -3.0, -4.0]);
    assert!(matches!(
        package.coreml_model("missing"),
        Err(PackageError::MissingModel(_))
    ));
    // A changed file fails verification.
    std::fs::write(
        dir.path().join("coreml/scale.mlmodelc/model.mil"),
        "changed",
    )
    .unwrap();
    assert!(package.verify_coreml().is_err());
}

#[test]
fn rejects_invalid_coreml_manifests() {
    let (dir, manifest) = coreml_package();
    let dir = dir.path();
    let invalid = |edit: &dyn Fn(&mut Value)| {
        let result = open_edited(dir, &manifest, edit);
        assert!(
            matches!(result, Err(PackageError::InvalidManifest(_))),
            "{:?}",
            result.map(|_| ())
        );
    };
    let model = "/coreml/models/scale";
    invalid(&|m| *m.pointer_mut(&format!("{model}/compute_units")).unwrap() = json!("npu"));
    invalid(&|m| {
        *m.pointer_mut(&format!("{model}/path")).unwrap() = json!("coreml/other.mlmodelc")
    });
    invalid(&|m| *m.pointer_mut(&format!("{model}/files")).unwrap() = json!([]));
    invalid(&|m| m["coreml"]["models"] = json!({}));
    invalid(&|m| m["graphs"] = json!([{ "mlx": "0.32.3", "device": "gpu", "files": {} }]));
    invalid(&|m| {
        m["weights"] = json!({ "dtype": "float32", "quantization": null, "files": [] });
    });
    open_edited(dir, &manifest, |_| {}).unwrap();
}
