//! Compiles the vendored mlx-c against a prebuilt MLX and links `libmlx.dylib`.
//!
//! `MLX_DIR` must point at an MLX install with `include/` and `lib/libmlx.dylib` (the Nix dev
//! shell provides the `mlx-metal` wheel's). `lib/` also holds `mlx.metallib`, which MLX loads
//! from next to `libmlx.dylib` at run time.
//!
//! Exposes `DEP_MLX_LIB_DIR` to direct dependents (`links = "mlx"`) so their tests and
//! examples can add an rpath; distributed apps bundle the libraries and use a relative rpath.

use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=MLX_DIR");
    println!("cargo:rerun-if-changed=vendor/mlx-c");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return; // The crate is empty on other targets.
    }

    let mlx = PathBuf::from(env::var("MLX_DIR").unwrap_or_else(|_| {
        panic!(
            "MLX_DIR is not set: point it at an MLX install with include/ and lib/libmlx.dylib \
             (`nix develop` provides one)"
        )
    }));
    let lib = mlx.join("lib");
    assert!(
        lib.join("libmlx.dylib").exists(),
        "{} does not contain libmlx.dylib",
        lib.display()
    );

    let sources: Vec<PathBuf> = std::fs::read_dir("vendor/mlx-c/mlx/c")
        .expect("vendored mlx-c")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "cpp"))
        .collect();
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .files(&sources)
        .include("vendor/mlx-c")
        .include(mlx.join("include"))
        // MLX's headers are not warning-clean.
        .warnings(false)
        .flag("-w")
        .compile("mlxc");

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    // This crate's own tests; dependents read `DEP_MLX_LIB_DIR`.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    println!("cargo:lib_dir={}", lib.display());
}
