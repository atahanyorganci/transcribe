//! Records what `transcribe --version` reports: the commit this binary was built from
//! (`TRANSCRIBE_BUILD_COMMIT` when set, as the Nix package does; else git) and the release of
//! the catalog it embeds (`catalog.json` at the repository root).

use std::process::Command;

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    println!("cargo:rerun-if-changed={root}/catalog.json");
    println!("cargo:rerun-if-changed={root}/.git/HEAD");
    println!("cargo:rerun-if-changed={root}/.git/refs/heads");
    println!("cargo:rerun-if-env-changed=TRANSCRIBE_BUILD_COMMIT");

    let from_env = std::env::var("TRANSCRIBE_BUILD_COMMIT")
        .ok()
        .filter(|c| !c.is_empty());
    let commit = from_env.unwrap_or_else(|| git_commit(root));
    println!("cargo:rustc-env=TRANSCRIBE_BUILD_COMMIT={commit}");

    // The release date without parsing JSON in a build script: the value of "updated".
    let catalog = std::fs::read_to_string(format!("{root}/catalog.json")).unwrap_or_default();
    let updated = catalog
        .split("\"updated\":")
        .nth(1)
        .and_then(|rest| rest.split('"').nth(1))
        .unwrap_or("unknown")
        .to_owned();
    println!("cargo:rustc-env=TRANSCRIBE_CATALOG_UPDATED={updated}");
}

fn git_commit(root: &str) -> String {
    Command::new("git")
        .args(["-C", root, "rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned())
}
