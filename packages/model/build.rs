//! Generates Burn code for the Whisper graphs exported by `python/export_onnx.py`.
//!
//! Environment variables:
//! - `WHISPER_MODEL` (default `tiny.en`): which `artifacts/onnx/<model>/` to import.
//! - `WHISPER_ONNX_DIR`: import from this directory instead (export-variant ablations).
//! - `BURN_ONNX_DEV=1`: also dump `<graph>.onnx.txt`/`<graph>.graph.txt` next to the code.
//! - `BURN_ONNX_SIMPLIFY=0`: disable burn-onnx graph simplification (ablation).

use std::{env, path::PathBuf};

use burn_onnx::ModelGen;

const GRAPHS: [&str; 2] = ["encoder", "decoder_step"];

fn flag(name: &str, default: bool) -> bool {
    println!("cargo:rerun-if-env-changed={name}");
    env::var(name).map_or(default, |value| {
        !matches!(value.as_str(), "0" | "false" | "")
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=WHISPER_MODEL");
    let model = env::var("WHISPER_MODEL").unwrap_or_else(|_| "tiny.en".to_owned());
    println!("cargo:rustc-env=WHISPER_MODEL={model}");
    println!("cargo:rerun-if-env-changed=WHISPER_ONNX_DIR");
    let dir = env::var("WHISPER_ONNX_DIR")
        .ok()
        .filter(|dir| !dir.is_empty())
        .map_or_else(
            || {
                PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
                    .join("artifacts/onnx")
                    .join(&model)
            },
            PathBuf::from,
        );

    let mut generator = ModelGen::new();
    generator
        .out_dir("model/")
        .development(flag("BURN_ONNX_DEV", false))
        .simplify(flag("BURN_ONNX_SIMPLIFY", true));
    for graph in GRAPHS {
        let path = dir.join(format!("{graph}.onnx"));
        assert!(
            path.exists(),
            "missing {}; run `uv run make_fixtures.py && uv run export_onnx.py --model {model}` \
             in packages/model/python",
            path.display()
        );
        println!("cargo:rerun-if-changed={}", path.display());
        generator.input(path.to_str().expect("utf-8 path"));
    }
    generator.run_from_script();

    if env::var_os("CARGO_FEATURE_ENGINE_ORT").is_some() {
        ort_rpath();
    }
    #[cfg(feature = "engine-torch")]
    torch_shim();
    #[cfg(feature = "engine-mlx")]
    mlx_c();
    if env::var_os("CARGO_FEATURE_ENGINE_EXECUTORCH").is_some() {
        executorch_libs();
    }
}

/// Links the ExecuTorch kernels and delegates. `executorch-sys` links the runtime and
/// extensions; operator and backend registrations happen in static initializers, so those
/// archives are linked whole.
fn executorch_libs() {
    println!("cargo:rerun-if-env-changed=EXECUTORCH_RS_EXECUTORCH_LIB_DIR");
    let dir = PathBuf::from(
        env::var("EXECUTORCH_RS_EXECUTORCH_LIB_DIR")
            .expect("EXECUTORCH_RS_EXECUTORCH_LIB_DIR (see .cargo/config.toml)"),
    );
    let whole = [
        ("configurations", "optimized_native_cpu_ops_lib"),
        ("backends/xnnpack", "xnnpack_backend"),
        ("backends/apple/coreml", "coremldelegate"),
        ("backends/apple/mps", "mpsdelegate"),
    ];
    let normal = [
        ("kernels/optimized", "optimized_kernels"),
        ("kernels/portable", "optimized_portable_kernels"),
        ("kernels/optimized", "cpublas"),
        ("kernels/optimized", "eigen_blas"),
        ("kernels/portable/cpu/util", "kernels_util_all_deps"),
        ("extension/threadpool", "extension_threadpool"),
        ("backends/xnnpack/third-party/XNNPACK", "XNNPACK"),
        (
            "backends/xnnpack/third-party/XNNPACK",
            "xnnpack-microkernels-prod",
        ),
        ("kleidiai", "kleidiai"),
        ("backends/xnnpack/third-party/cpuinfo", "cpuinfo"),
        ("backends/xnnpack/third-party/pthreadpool", "pthreadpool"),
        ("backends/apple/coreml", "coreml_util"),
        ("backends/apple/coreml", "coreml_inmemoryfs"),
    ];
    for (sub, name) in whole {
        println!("cargo:rustc-link-search=native={}", dir.join(sub).display());
        println!("cargo:rustc-link-lib=static:+whole-archive={name}");
    }
    for (sub, name) in normal {
        println!("cargo:rustc-link-search=native={}", dir.join(sub).display());
        println!("cargo:rustc-link-lib=static={name}");
    }
    println!("cargo:rustc-link-lib=dylib=sqlite3");
    for framework in [
        "Accelerate",
        "CoreML",
        "Foundation",
        "Metal",
        "MetalPerformanceShaders",
        "MetalPerformanceShadersGraph",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

/// A package directory inside the uv venv's `site-packages` (e.g. `torch`, `mlx`).
#[cfg(any(feature = "engine-torch", feature = "engine-mlx"))]
fn site_package(name: &str, marker: &str) -> PathBuf {
    let lib = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("python/.venv/lib");
    std::fs::read_dir(&lib)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path().join("site-packages").join(name))
        .find(|path| path.join(marker).exists())
        .unwrap_or_else(|| {
            panic!("python package `{name}` not found; run `uv sync` in packages/model/python")
        })
}

/// Compiles the vendored mlx-c against the MLX wheel (`$MLX_DIR` or the venv's `mlx`).
#[cfg(feature = "engine-mlx")]
fn mlx_c() {
    println!("cargo:rerun-if-env-changed=MLX_DIR");
    println!("cargo:rerun-if-changed=third_party/mlx-c");
    let mlx = env::var("MLX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| site_package("mlx", "lib/libmlx.dylib"));
    let sources: Vec<PathBuf> = std::fs::read_dir("third_party/mlx-c/mlx/c")
        .expect("vendored mlx-c")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "cpp"))
        .collect();
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .files(sources)
        .include("third_party/mlx-c")
        .include(mlx.join("include"))
        .warnings(false)
        .flag("-w")
        .compile("mlxc");
    let lib = mlx.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}

/// Compiles `cpp/torch_shim.cpp` against libtorch: `$LIBTORCH`, or the `torch` wheel in
/// `python/.venv` (so the Rust engine and the Python exporter use the same libtorch).
#[cfg(feature = "engine-torch")]
fn torch_shim() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-changed=cpp/torch_shim.cpp");
    let torch = env::var("LIBTORCH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| site_package("torch", "include"));
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .file("cpp/torch_shim.cpp")
        .include(torch.join("include"))
        .include(torch.join("include/torch/csrc/api/include"))
        // libtorch's headers are not warning-clean.
        .warnings(false)
        .flag("-w")
        .compile("torch_shim");
    let lib = torch.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    for name in ["torch", "torch_cpu", "c10"] {
        println!("cargo:rustc-link-lib=dylib={name}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}

/// `ort-sys` extracts pyke's prebuilt ONNX Runtime (static) and Dawn (`@rpath` dylib) to
/// `~/Library/Caches/ort.pyke.io/dfbin/<target>/<dist hash>`; the hash is the
/// `aarch64-apple-darwin` + `coreml,webgpu` row of ort-sys 2.0.0-rc.13's `dist.tsv`.
fn ort_rpath() {
    const DIST: &str = "c887d7ec10b06832d95e0fa035a28425794b26e1a5c34804bda7c6b50f7197a3";
    let home = env::var("HOME").expect("HOME");
    let dir = PathBuf::from(home)
        .join("Library/Caches/ort.pyke.io/dfbin/aarch64-apple-darwin")
        .join(DIST);
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
}
