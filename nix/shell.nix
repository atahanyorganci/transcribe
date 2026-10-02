{...}: {
  perSystem = {pkgs, ...}: {
    devShells.default = pkgs.mkShell {
      packages = with pkgs; [
        (rust-bin.fromRustupToolchainFile ../rust-toolchain.toml)
        cargo-deny
        # Python workspace (pyproject.toml, packages/models).
        uv
      ];
    };
  };
}
