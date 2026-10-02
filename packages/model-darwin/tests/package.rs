//! Model packages (`transcribe_model_darwin::package`), on a small package built here from
//! the `transcribe-coreml` fixture `multi.mlmodelc` (functions `double` and `negate`).

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use transcribe_coreml::{ComputeUnits, MultiArray};
use transcribe_model_darwin::{
    Package, PackageError,
    package::{FORMAT, MANIFEST},
};

fn entry(dir: &Path, path: &str) -> Value {
    let bytes = std::fs::read(dir.join(path)).unwrap();
    let sha256: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    json!({ "path": path, "bytes": bytes.len(), "sha256": sha256 })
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

fn write_manifest(dir: &Path, manifest: &Value) {
    std::fs::write(
        dir.join(MANIFEST),
        serde_json::to_vec_pretty(manifest).unwrap(),
    )
    .unwrap();
}

/// The fixture as model `scale`, every file listed.
fn package() -> (TempDir, Value) {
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
    std::fs::write(root.join("LICENSE"), "terms").unwrap();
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
        "coremltools": "9.0",
        "minimum_macos": "15.0",
        "notices": [entry(root, "LICENSE")],
        "models": {
            "scale": {
                "path": "coreml/scale.mlmodelc",
                "compute_units": "cpu",
                "functions": ["double", "negate"],
                "compression": null,
                "files": files,
            }
        }
    });
    write_manifest(root, &manifest);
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

#[test]
fn lists_verifies_and_loads_models() {
    let (dir, _) = package();
    let package = Package::open(dir.path()).unwrap();
    assert_eq!(package.manifest().name, "scale");
    package.verify().unwrap();
    // Config, vocabulary, the model's three files and the notice.
    assert_eq!(package.files().len(), 6);
    assert_eq!(package.manifest().notices[0].path, "LICENSE");

    #[derive(serde::Deserialize)]
    struct Config {
        width: usize,
    }
    assert_eq!(package.config::<Config>().unwrap().width, 4);
    assert_eq!(package.vocabulary("test").unwrap(), b"hello");
    assert!(matches!(
        package.vocabulary("tiktoken"),
        Err(PackageError::VocabularyKind { .. })
    ));

    let (model, path) = package.model("scale").unwrap();
    assert_eq!(model.functions, ["double", "negate"]);
    assert!(path.ends_with("coreml/scale.mlmodelc"));
    let x = MultiArray::from_slice(&[1f32, 2.0, 3.0, 4.0], &[4]).unwrap();
    for (function, units, expected) in [
        (None, None, [2f32, 4.0, 6.0, 8.0]),
        (
            Some("negate"),
            Some(ComputeUnits::All),
            [-1.0, -2.0, -3.0, -4.0],
        ),
    ] {
        let loaded = package
            .load_model("scale", function.map(str::to_owned), units)
            .unwrap();
        let y = loaded.predict(&[("x", &x)]).unwrap().get("y").unwrap();
        assert_eq!(y.to_vec::<f32>().unwrap(), expected);
    }
    assert!(matches!(
        package.model("missing"),
        Err(PackageError::MissingModel(_))
    ));
    assert!(matches!(
        package.load_model("scale", Some("missing".into()), None),
        Err(PackageError::CoreMl(_))
    ));
}

#[test]
fn detects_damaged_files() {
    let (dir, manifest) = package();
    let package = Package::open(dir.path()).unwrap();

    // Same size, other content: only the hash catches it.
    std::fs::write(dir.path().join("vocab.test"), "HELLO").unwrap();
    assert!(matches!(
        package.verify(),
        Err(PackageError::HashMismatch { .. })
    ));
    std::fs::write(dir.path().join("vocab.test"), "hello").unwrap();
    package.verify().unwrap();
    // Notices are verified too.
    std::fs::write(dir.path().join("LICENSE"), "TERMS").unwrap();
    assert!(matches!(
        package.verify(),
        Err(PackageError::HashMismatch { .. })
    ));
    std::fs::write(dir.path().join("LICENSE"), "terms").unwrap();
    package.verify().unwrap();

    // A changed model file.
    let mil = dir.path().join("coreml/scale.mlmodelc/model.mil");
    let original = std::fs::read(&mil).unwrap();
    std::fs::write(&mil, "changed").unwrap();
    assert!(package.verify().is_err());
    // A truncated download fails the size check of every load.
    assert!(matches!(
        package.model("scale"),
        Err(PackageError::SizeMismatch { .. })
    ));
    std::fs::write(&mil, original).unwrap();
    let package = open_edited(dir.path(), &manifest, |m| m["config"]["bytes"] = json!(1)).unwrap();
    assert!(matches!(
        package.config::<Value>(),
        Err(PackageError::SizeMismatch { expected: 1, .. })
    ));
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
    let model = "/models/scale";
    invalid(&|m| *m.pointer_mut(&format!("{model}/compute_units")).unwrap() = json!("npu"));
    invalid(&|m| {
        *m.pointer_mut(&format!("{model}/path")).unwrap() = json!("coreml/other.mlmodelc")
    });
    invalid(&|m| *m.pointer_mut(&format!("{model}/files")).unwrap() = json!([]));
    invalid(&|m| m["models"] = json!({}));

    // Format 2 packages (MLX, or Core ML models in a `coreml` section) must be re-exported.
    let err = open_edited(dir, &manifest, |m| m["format"] = json!(2))
        .err()
        .unwrap();
    assert!(
        matches!(err, PackageError::UnsupportedFormat(2)) && err.to_string().contains("re-export"),
        "{err}"
    );
    assert!(matches!(
        open_edited(dir, &manifest, |m| {
            m.as_object_mut().unwrap().remove("models");
        }),
        Err(PackageError::Json { .. })
    ));
    // Unknown fields are ignored.
    open_edited(dir, &manifest, |m| m["languages"] = json!(["en"])).unwrap();
    assert!(matches!(
        Package::open(dir.join("missing")),
        Err(PackageError::Io { .. })
    ));
}
