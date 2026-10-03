# The `transcribe` command (packages/cli) with its shell completions, for Apple silicon:
# `nix build .#transcribe`, `nix run . -- models`. A flake-parts module (import-tree loads every
# file under nix/).
{self, ...}: {
  perSystem = {
    pkgs,
    system,
    ...
  }: let
    inherit (pkgs) lib;
    root = ../..;
    workspace = lib.importTOML (root + "/Cargo.toml");

    transcribe = pkgs.rustPlatform.buildRustPackage {
      pname = "transcribe";
      inherit (workspace.workspace.package) version;

      # The Rust workspace and the catalog snapshot the binary embeds; docs, the Python side
      # and test data stay out, so changing them doesn't rebuild the package.
      src = lib.fileset.toSource {
        inherit root;
        fileset = lib.fileset.unions [
          (root + "/Cargo.toml")
          (root + "/Cargo.lock")
          (root + "/catalog.json")
          (lib.fileset.fileFilter (file: file.name == "Cargo.toml" || file.hasExt "rs") (root + "/packages"))
        ];
      };
      cargoLock.lockFile = root + "/Cargo.lock";
      cargoBuildFlags = ["--package" "transcribe-cli"];
      cargoTestFlags = ["--package" "transcribe-cli"];

      nativeBuildInputs = [pkgs.installShellFiles];
      # Core ML, Foundation and Security; the model packages need macOS 15.
      buildInputs = [pkgs.apple-sdk_15];

      # `transcribe --version` reports the commit (the build script falls back to git, which
      # the source doesn't have).
      env.TRANSCRIBE_BUILD_COMMIT = self.shortRev or self.dirtyShortRev or "unknown";

      # The CLI's tests run it against a local HTTP server that imitates the Hub.
      __darwinAllowLocalNetworking = true;

      postInstall = lib.optionalString (pkgs.stdenv.buildPlatform.canExecute pkgs.stdenv.hostPlatform) ''
        installShellCompletion --cmd transcribe \
          --bash <($out/bin/transcribe completions bash) \
          --fish <($out/bin/transcribe completions fish) \
          --zsh <($out/bin/transcribe completions zsh)
      '';

      meta = {
        description = "Speech to text on Apple silicon with the published transcribe models";
        homepage = "https://github.com/atahanyorganci/transcribe";
        license = lib.licenses.asl20;
        mainProgram = "transcribe";
        # Core ML on the Neural Engine (transcribe-model-darwin).
        platforms = ["aarch64-darwin"];
      };
    };
    # Apple silicon only; the condition sits inside the values (a condition on the whole
    # config would need `pkgs` before the config exists: infinite recursion).
    darwin = system == "aarch64-darwin";
  in {
    packages = lib.optionalAttrs darwin {
      inherit transcribe;
      default = transcribe;
    };
    checks = lib.optionalAttrs darwin {inherit transcribe;};
  };
}
