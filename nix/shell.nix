{...}: {
  perSystem = {
    pkgs,
    lib,
    self',
    ...
  }: {
    devShells.default = pkgs.mkShell {
      packages = with pkgs; [
        (rust-bin.fromRustupToolchainFile ../rust-toolchain.toml)
        cargo-deny
        # Python workspace (pyproject.toml, packages/model-mlx).
        uv
      ];
      # The `cc` crate passes `--target=arm64-apple-macosx`, the same platform as the
      # wrapper's `arm64-apple-darwin`.
      NIX_CC_WRAPPER_SUPPRESS_TARGET_WARNING = 1;
      # transcribe-mlx compiles mlx-c against this MLX and links its libmlx.dylib.
      shellHook = lib.optionalString (self'.packages ? mlx) ''
        export MLX_DIR="${self'.packages.mlx}"
      '';
    };
  };
}
