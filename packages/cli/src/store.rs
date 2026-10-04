//! The models directory (`<cache>/models`): installed packages, each named after its
//! repository; installs (into a staging directory, every file checked, then renamed into
//! place) and removals under a lock.

use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::Duration,
};

use futures_util::{StreamExt, TryStreamExt, stream};
use indicatif::ProgressBar;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use transcribe_model_darwin::{
    Package,
    package::{FileEntry, Manifest},
};

use crate::{
    catalog::Variant,
    error::{Error, Result},
    settings, style,
};

/// Files downloaded at a time.
const PARALLEL: usize = 4;
/// Attempts per file; each starts the file over (no resuming, CLI-0002).
const ATTEMPTS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    NotInstalled,
    /// Its manifest is the catalog's.
    Current,
    /// Installed, but the catalog has another release.
    Outdated,
}

#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Where `variant` is installed.
    pub fn dir(&self, variant: &Variant) -> PathBuf {
        self.root.join(variant.directory_name())
    }

    pub fn status(&self, variant: &Variant) -> Status {
        match sha256_file(&self.dir(variant).join("manifest.json")) {
            Err(_) => Status::NotInstalled,
            Ok(hash) if hash == variant.manifest.sha256 => Status::Current,
            Ok(_) => Status::Outdated,
        }
    }

    /// Installed package directories (those with a manifest), sorted.
    pub fn installed(&self) -> Vec<PathBuf> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .is_some_and(|n| !n.to_string_lossy().starts_with('.'))
                    && p.join("manifest.json").is_file()
            })
            .collect();
        dirs.sort();
        dirs
    }

    async fn lock(&self) -> Result<Lock> {
        settings::create_private_dir(&self.root)?;
        let path = self.root.join(".lock");
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(|e| Error::from(e).context(path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Lock(file)),
            Err(fs::TryLockError::WouldBlock) => {
                style::info(
                    "waiting for another transcribe to finish installing or removing models…",
                );
                let file = tokio::task::spawn_blocking(move || file.lock().map(|()| file))
                    .await
                    .map_err(|e| Error::new(e.to_string()))??;
                Ok(Lock(file))
            }
            Err(fs::TryLockError::Error(e)) => Err(Error::from(e).context(path.display())),
        }
    }

    /// Downloads `variant` and installs it, replacing an installed version once the new one
    /// is complete. `bar` counts the bytes of the files.
    pub async fn install(
        &self,
        client: &reqwest::Client,
        variant: &Variant,
        bar: &ProgressBar,
    ) -> Result<PathBuf> {
        let _lock = self.lock().await?;
        let staging_root = self.root.join(".staging");
        // With the lock held, any staging directory is left over from an interrupted install.
        let _ = fs::remove_dir_all(&staging_root);
        settings::create_private_dir(&staging_root)?;
        let staging = staging_root.join(format!(
            "{}.{}",
            variant.directory_name(),
            std::process::id()
        ));
        fs::create_dir(&staging)?;
        let mut guard = Staging(Some(staging.clone()));

        let manifest_url = format!("{}manifest.json", variant.url);
        let bytes = get(client, &manifest_url).await?.bytes().await?;
        if bytes.len() as u64 != variant.manifest.bytes
            || hex(Sha256::digest(&bytes)) != variant.manifest.sha256
        {
            return Err(Error::new(format!(
                "{}: manifest.json doesn't match the catalog",
                variant.package
            )));
        }
        let manifest: Manifest = serde_json::from_slice(&bytes)
            .map_err(|e| Error::new(format!("{manifest_url}: {e}")))?;
        if manifest.format != variant.requires.format {
            return Err(Error::new(format!(
                "{}: package format {} but the catalog says {}",
                variant.package, manifest.format, variant.requires.format
            )));
        }
        let files = files(&manifest);
        for file in &files {
            relative(&file.path)?;
        }
        check_free_space(&self.root, variant.bytes)?;
        fs::write(staging.join("manifest.json"), &bytes)?;

        bar.set_length(files.iter().map(|f| f.bytes).sum());
        bar.set_position(0);
        stream::iter(files.iter().copied())
            .map(|file| download(client, &variant.url, &staging, file, bar))
            .buffer_unordered(PARALLEL)
            .try_collect::<Vec<()>>()
            .await?;

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(staging.join(&manifest.config.path))?)?;
        let graph = config
            .get("coreml_version")
            .and_then(serde_json::Value::as_u64);
        if graph != Some(u64::from(variant.requires.graph)) {
            return Err(Error::new(format!(
                "{}: coreml_version {} but the catalog says {}",
                variant.package,
                graph.map_or("missing".to_owned(), |g| g.to_string()),
                variant.requires.graph
            )));
        }
        Package::open(&staging)?;

        let target = self.dir(variant);
        if target.exists() {
            let old = staging_root.join(format!(
                "{}.old.{}",
                variant.directory_name(),
                std::process::id()
            ));
            fs::rename(&target, &old)?;
            if let Err(e) = fs::rename(&staging, &target) {
                let _ = fs::rename(&old, &target);
                return Err(Error::from(e).context(target.display()));
            }
            let _ = fs::remove_dir_all(&old);
        } else {
            fs::rename(&staging, &target)?;
        }
        guard.0 = None;
        let _ = fs::remove_dir(&staging_root);
        Ok(target)
    }

    /// Removes an installed package.
    pub async fn remove(&self, dir: &Path) -> Result<()> {
        let _lock = self.lock().await?;
        fs::remove_dir_all(dir).map_err(|e| Error::from(e).context(dir.display()))
    }
}

/// Holds the models directory's lock until dropped.
struct Lock(#[allow(dead_code)] fs::File);

/// Deletes a staging directory unless the install completed (also when the install is
/// cancelled, e.g. by Ctrl-C).
struct Staging(Option<PathBuf>);

impl Drop for Staging {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_dir_all(&path);
            // `.staging` itself, when no other install uses it.
            if let Some(parent) = path.parent() {
                let _ = fs::remove_dir(parent);
            }
        }
    }
}

/// Every file a manifest lists: config, vocabulary, the models' and weights files and the
/// notices.
fn files(manifest: &Manifest) -> Vec<&FileEntry> {
    let mut files = vec![&manifest.config, &manifest.vocabulary.file];
    files.extend(manifest.models.values().flat_map(|m| &m.files));
    files.extend(manifest.weights.values().map(|w| &w.file));
    files.extend(&manifest.notices);
    files
}

/// A manifest path as a relative path of normal components.
fn relative(path: &str) -> Result<PathBuf> {
    let parsed = PathBuf::from(path);
    if path.is_empty()
        || path.contains('\\')
        || !parsed
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(Error::new(format!(
            "invalid path in the manifest: {path:?}"
        )));
    }
    Ok(parsed)
}

async fn download(
    client: &reqwest::Client,
    base: &str,
    staging: &Path,
    file: &FileEntry,
    bar: &ProgressBar,
) -> Result<()> {
    let url = format!("{base}{}", encode_path(&file.path));
    let target = staging.join(relative(&file.path)?);
    if let Some(parent) = target.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let partial = target.with_file_name(format!(
        "{}.part",
        target
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default()
    ));
    let mut attempt = 0;
    loop {
        attempt += 1;
        let mut received = 0;
        let error = match fetch_to(client, &url, &partial, &mut received, bar).await {
            Ok(hash) if received == file.bytes && hash == file.sha256 => {
                tokio::fs::rename(&partial, &target).await?;
                return Ok(());
            }
            Ok(_) => Error::new(format!(
                "{}: size or SHA-256 doesn't match the manifest",
                file.path
            )),
            Err(e) => e.context(&file.path),
        };
        bar.dec(received);
        let _ = tokio::fs::remove_file(&partial).await;
        if attempt >= ATTEMPTS {
            return Err(error);
        }
        style::detail(1, &format!("retrying {} ({})", file.path, error.message));
        tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
    }
}

/// Streams `url` into `path`; returns its SHA-256.
async fn fetch_to(
    client: &reqwest::Client,
    url: &str,
    path: &Path,
    received: &mut u64,
    bar: &ProgressBar,
) -> Result<String> {
    let response = get(client, url).await?;
    let mut out = tokio::fs::File::create(path).await?;
    let mut hasher = Sha256::new();
    let mut body = response.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        hasher.update(&chunk);
        out.write_all(&chunk).await?;
        *received += chunk.len() as u64;
        bar.inc(chunk.len() as u64);
    }
    out.flush().await?;
    Ok(hex(hasher.finalize()))
}

async fn get(client: &reqwest::Client, url: &str) -> Result<reqwest::Response> {
    style::detail(2, &format!("GET {url}"));
    client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| Error::from(e).context(url))
}

/// Percent-encodes a manifest path for a URL (`/` kept).
fn encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use std::io::Read;

    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(hex(hasher.finalize()));
        }
        hasher.update(&buffer[..n]);
    }
}

/// Checks every installed file's size and SHA-256.
pub fn verify(dir: &Path) -> Result<()> {
    Package::open(dir)?.verify()?;
    Ok(())
}

/// The size of an installed package: the files its manifest lists, and the manifest.
pub fn package_size(dir: &Path) -> Option<u64> {
    let package = Package::open(dir).ok()?;
    let manifest = fs::metadata(dir.join("manifest.json")).ok()?.len();
    Some(package.files().iter().map(|f| f.bytes).sum::<u64>() + manifest)
}

fn check_free_space(dir: &Path, needed: u64) -> Result<()> {
    enough(available(dir), needed)
}

/// Whether `needed` bytes and a 10 % margin fit in `available`; an unknown capacity (the
/// query can fail, e.g. in Nix's build environment) doesn't block the install.
fn enough(available: Option<u64>, needed: u64) -> Result<()> {
    let Some(available) = available else {
        return Ok(());
    };
    let needed = needed + needed / 10;
    if available < needed {
        return Err(Error::new(format!(
            "not enough disk space: {} needed, {} available",
            style::size(needed),
            style::size(available)
        )));
    }
    Ok(())
}

/// The space an install can use: the volume's capacity for important usage (free space plus
/// what macOS can purge; `df` counts only the former). That query answers 0 rather than an
/// error where its service can't be reached (a Nix build user, CLI-L-0001), so 0 falls back
/// to the volume's available capacity, without purgeable space.
fn available(dir: &Path) -> Option<u64> {
    use objc2_foundation::{
        NSURLVolumeAvailableCapacityForImportantUsageKey, NSURLVolumeAvailableCapacityKey,
    };

    // SAFETY: Foundation constants, valid for the process's lifetime.
    let (important, plain) = unsafe {
        (
            NSURLVolumeAvailableCapacityForImportantUsageKey,
            NSURLVolumeAvailableCapacityKey,
        )
    };
    capacity(dir, important)
        .filter(|&bytes| bytes > 0)
        .or_else(|| capacity(dir, plain).filter(|&bytes| bytes > 0))
}

fn capacity(dir: &Path, key: &objc2_foundation::NSURLResourceKey) -> Option<u64> {
    use objc2_foundation::{NSArray, NSNumber, NSString, NSURL};

    let url = NSURL::fileURLWithPath(&NSString::from_str(dir.to_str()?));
    let values = url
        .resourceValuesForKeys_error(&NSArray::from_slice(&[key]))
        .ok()?;
    let value = values.objectForKey(key)?;
    let number = value.downcast_ref::<NSNumber>()?;
    u64::try_from(number.longLongValue()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_paths_must_stay_inside_the_package() {
        assert!(relative("coreml/encoder.mlmodelc/weights/weight.bin").is_ok());
        for bad in ["", "/etc/passwd", "../x", "a/../b", "a\\b", "./a"] {
            assert!(relative(bad).is_err(), "{bad}");
        }
        assert_eq!(encode_path("coreml/a b+c.bin"), "coreml/a%20b%2Bc.bin");
    }

    #[test]
    fn free_space_is_needed_with_a_margin_unless_unknown() {
        assert!(enough(Some(1_100), 1_000).is_ok());
        assert!(
            enough(Some(1_099), 1_000)
                .unwrap_err()
                .message
                .starts_with("not enough disk space")
        );
        assert!(
            enough(None, u64::MAX / 2).is_ok(),
            "an unknown capacity doesn't block"
        );
        // Also where the capacity for important usage answers 0 (a Nix build, CLI-L-0001).
        let dir = tempfile::tempdir().unwrap();
        assert!(available(dir.path()).is_some_and(|bytes| bytes > 0));
    }
}
