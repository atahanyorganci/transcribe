{
  perSystem = {...}: {
    treefmt = {
      projectRootFile = "flake.nix";
      programs = {
        deadnix.enable = true;
        alejandra.enable = true;
        mdsh.enable = true;
        # Python (packages/models); settings in the root pyproject.toml.
        ruff-format.enable = true;
        ruff-check.enable = true;
      };
    };
  };
}
