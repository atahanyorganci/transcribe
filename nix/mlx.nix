# Prebuilt MLX (headers, libmlx.dylib, mlx.metallib) from the `mlx-metal` wheel on PyPI.
#
# Pinned to the version the Python exporters use (packages/model-mlx/pyproject.toml), so
# `.mlxfn` files are produced and consumed by the same MLX build. Building MLX from source would need
# Xcode's optional Metal Toolchain component; the wheel ships the compiled kernels.
{
  perSystem = {
    pkgs,
    lib,
    system,
    ...
  }: {
    packages = lib.optionalAttrs (system == "aarch64-darwin") {
      mlx = pkgs.stdenvNoCC.mkDerivation (finalAttrs: {
        pname = "mlx";
        version = "0.32.3";
        # macOS 26 build (as installed by uv on this machine); the macosx_14_0 wheel
        # (sha256-/bqI7ZExRIzxY74setY3R0bYgYIF8oZXqpG2xpBQ9pE=) supports older macOS.
        src = pkgs.fetchurl {
          url = "https://files.pythonhosted.org/packages/ee/38/cb985ca86979ca6f954a2a45eb6e3f9b787c5d55227564a04f87953b3d56/mlx_metal-${finalAttrs.version}-py3-none-macosx_26_0_arm64.whl";
          hash = "sha256-NK6bg60vDM3T5dSOw1F25xGfVwae7xhxIpFtyUGkrh8=";
        };
        nativeBuildInputs = [pkgs.unzip];
        unpackPhase = ''
          unzip -q "$src" 'mlx/*'
        '';
        installPhase = ''
          mkdir -p "$out"
          cp -R mlx/include mlx/lib mlx/share "$out/"
        '';
        # Keep the dylibs byte-for-byte (install names, code signatures).
        dontFixup = true;
        meta = {
          description = "MLX array framework for Apple silicon (prebuilt)";
          homepage = "https://github.com/ml-explore/mlx";
          license = lib.licenses.mit;
          platforms = ["aarch64-darwin"];
        };
      });
    };
  };
}
