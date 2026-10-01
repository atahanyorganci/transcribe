//! Tests and examples link `libmlx.dylib` (`@rpath/libmlx.dylib`): point their rpath at the
//! library `transcribe-mlx` linked (`DEP_MLX_LIB_DIR`). Distributed apps bundle the libraries
//! and set a relative rpath instead (see the repository README).

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_MLX_LIB_DIR");
    if let Ok(dir) = std::env::var("DEP_MLX_LIB_DIR") {
        // This package's own linked targets: unit and integration tests, examples.
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
