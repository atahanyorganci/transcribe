//! The catalog (`docs/spec/catalog.md`, format 2; REC-0025): fetched from the catalog
//! repository with the cached copy's ETag, cached in the cache directory, and the snapshot
//! embedded at build time as the last fallback.

use std::{
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

use reqwest::{
    StatusCode,
    header::{ETAG, IF_NONE_MATCH},
};
use serde::{Deserialize, Serialize};
use transcribe_model_darwin::{cohere, nemotron, package, parakeet, whisper};

use crate::{
    error::{Error, Result},
    settings, style,
};

pub const URL: &str =
    "https://huggingface.co/datasets/yorganci/transcribe-catalog/resolve/main/catalog.json";
pub const FORMAT: u32 = 2;
/// The runtime this build implements.
pub const RUNTIME: &str = "coreml";
const EMBEDDED: &str = include_str!("../../../catalog.json");
const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Catalog {
    pub format: u32,
    pub updated: Option<String>,
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Model {
    pub id: String,
    pub architecture: String,
    pub source: String,
    pub license: String,
    #[serde(default)]
    pub languages: Vec<String>,
    #[serde(default)]
    pub streaming: Option<String>,
    #[serde(default)]
    pub translate: bool,
    pub variants: Vec<Variant>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Variant {
    pub runtime: String,
    pub quantization: String,
    pub platforms: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accelerators: Vec<String>,
    pub requires: Requires,
    pub package: String,
    pub repository: String,
    pub revision: String,
    pub url: String,
    pub manifest: Hashed,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct Requires {
    pub format: u32,
    pub graph: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Hashed {
    pub bytes: u64,
    pub sha256: String,
}

/// The catalog URL: `TRANSCRIBE_CATALOG_URL` (a mirror, or tests), else the catalog repository.
pub fn url() -> String {
    std::env::var("TRANSCRIBE_CATALOG_URL")
        .ok()
        .filter(|url| !url.is_empty())
        .unwrap_or_else(|| URL.to_owned())
}

/// This host as a catalog platform: `<os>-<arch>` with Rust's names, e.g. `macos-aarch64`.
pub fn platform() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// The version of an architecture's model signatures this build runs (the catalog's
/// `requires.graph`, the config's `coreml_version`).
pub fn supported_graph(architecture: &str) -> Option<u32> {
    match architecture {
        whisper::ARCHITECTURE => Some(whisper::COREML_VERSION),
        parakeet::ARCHITECTURE => Some(parakeet::COREML_VERSION),
        nemotron::ARCHITECTURE => Some(nemotron::COREML_VERSION),
        cohere::ARCHITECTURE => Some(cohere::COREML_VERSION),
        _ => None,
    }
}

impl Variant {
    /// Whether it is for this build's runtime and this host's platform.
    pub fn runs_here(&self) -> bool {
        let platform = platform();
        self.runtime == RUNTIME && self.platforms.contains(&platform)
    }

    /// Whether this build reads its package format and runs its architecture's models.
    pub fn supported(&self, architecture: &str) -> bool {
        self.requires.format == package::FORMAT
            && supported_graph(architecture) == Some(self.requires.graph)
    }

    /// The installed package's directory name: its repository's name.
    pub fn directory_name(&self) -> &str {
        self.repository
            .rsplit('/')
            .next()
            .unwrap_or(&self.repository)
    }
}

/// What this build can do with a model.
#[derive(Clone, Copy, Debug)]
pub enum Choice<'a> {
    /// The variant it installs and runs: the first usable one in the catalog's order
    /// (REC-0026 is open; until it is decided, the publisher's order decides).
    Usable(&'a Variant),
    /// A variant for this platform and runtime exists, but needs a newer `transcribe`.
    NeedsNewer(&'a Variant),
    /// No variant for this platform and runtime.
    Unavailable,
}

impl Model {
    pub fn choose(&self) -> Choice<'_> {
        let mut here = self.variants.iter().filter(|v| v.runs_here()).peekable();
        let Some(first) = here.peek().copied() else {
            return Choice::Unavailable;
        };
        here.find(|v| v.supported(&self.architecture))
            .map_or(Choice::NeedsNewer(first), Choice::Usable)
    }

    pub fn usable(&self) -> Option<&Variant> {
        match self.choose() {
            Choice::Usable(variant) => Some(variant),
            _ => None,
        }
    }
}

impl Catalog {
    pub fn parse(text: &str, origin: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| Error::new(format!("{origin}: not a catalog: {e}")))?;
        let format = value.get("format").and_then(serde_json::Value::as_u64);
        if format != Some(u64::from(FORMAT)) {
            return Err(Error::new(format!(
                "{origin}: catalog format {} (this transcribe reads {FORMAT})",
                format.map_or("unknown".to_owned(), |f| f.to_string())
            ))
            .help("update transcribe"));
        }
        serde_json::from_value(value)
            .map_err(|e| Error::new(format!("{origin}: invalid catalog: {e}")))
    }

    /// The snapshot embedded at build time.
    pub fn embedded() -> Self {
        Self::parse(EMBEDDED, "the embedded catalog")
            .expect("the embedded catalog is format 2 (tested)")
    }

    pub fn model(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }

    /// The model `id`, or an error naming the closest ids.
    pub fn require(&self, id: &str) -> Result<&Model> {
        self.model(id).ok_or_else(|| {
            let close = self.suggestions(id);
            let error = Error::usage(format!("no model `{id}` in the catalog"));
            if close.is_empty() {
                error.help("list the models: transcribe models")
            } else {
                error.help(format!(
                    "did you mean {}? (transcribe models lists them)",
                    quoted(&close)
                ))
            }
        })
    }

    /// Up to three ids close to `id` (edit distance, or containing it).
    pub fn suggestions(&self, id: &str) -> Vec<&str> {
        let limit = 3.max(id.len() / 3);
        let mut close: Vec<(usize, &str)> = self
            .models
            .iter()
            .map(|m| (distance(id, &m.id), m.id.as_str()))
            .filter(|(d, name)| *d <= limit || (id.len() >= 3 && name.contains(id)))
            .collect();
        close.sort();
        close.into_iter().take(3).map(|(_, name)| name).collect()
    }
}

fn quoted(names: &[&str]) -> String {
    let names: Vec<String> = names.iter().map(|n| format!("`{n}`")).collect();
    names.join(", ")
}

/// Levenshtein distance.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut previous = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let current = row[j + 1];
            row[j + 1] = (previous + usize::from(ca != *cb))
                .min(row[j] + 1)
                .min(current + 1);
            previous = current;
        }
    }
    row[b.len()]
}

/// Where a loaded catalog comes from.
#[derive(Clone, Debug)]
pub enum Origin {
    /// From the catalog repository just now (or confirmed unchanged).
    Fetched,
    /// The cached copy, last fetched at `fetched`.
    Cached { fetched: Option<SystemTime> },
    /// The snapshot built into this binary.
    Embedded,
}

#[derive(Clone, Debug)]
pub struct Loaded {
    pub catalog: Catalog,
    pub origin: Origin,
}

impl Loaded {
    /// `2026-10-03T15:35:44Z, cached 2 h ago` and the like.
    pub fn describe(&self) -> String {
        let release = self.catalog.updated.as_deref().unwrap_or("unknown");
        match &self.origin {
            Origin::Fetched => format!("{release}, fetched now"),
            Origin::Cached { fetched } => match fetched.and_then(|t| t.elapsed().ok()) {
                Some(age) => format!("{release}, cached {} ago", ago(age)),
                None => format!("{release}, cached"),
            },
            Origin::Embedded => format!("{release}, built into transcribe"),
        }
    }
}

fn ago(age: Duration) -> String {
    let minutes = age.as_secs() / 60;
    match minutes {
        0 => "less than a minute".to_owned(),
        1..=59 => format!("{minutes} min"),
        60..=2879 => format!("{} h", minutes / 60),
        _ => format!("{} days", minutes / 1440),
    }
}

fn cache_files(cache_dir: &Path) -> (PathBuf, PathBuf) {
    (
        cache_dir.join("catalog.json"),
        cache_dir.join("catalog.etag"),
    )
}

fn read_cached(cache_dir: &Path) -> Option<(Catalog, Option<SystemTime>)> {
    let (path, _) = cache_files(cache_dir);
    let text = std::fs::read_to_string(&path).ok()?;
    let catalog = Catalog::parse(&text, &path.display().to_string()).ok()?;
    let fetched = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    Some((catalog, fetched))
}

/// The cached catalog, else the embedded one; no network.
pub fn cached_or_embedded(cache_dir: &Path) -> Loaded {
    match read_cached(cache_dir) {
        Some((catalog, fetched)) => Loaded {
            catalog,
            origin: Origin::Cached { fetched },
        },
        None => Loaded {
            catalog: Catalog::embedded(),
            origin: Origin::Embedded,
        },
    }
}

/// Fetches the catalog (a conditional request with the cached copy's ETag; 5 s timeout) and
/// caches it.
pub async fn fetch(client: &reqwest::Client, cache_dir: &Path) -> Result<Loaded> {
    let url = url();
    let (path, etag_path) = cache_files(cache_dir);
    let cached = read_cached(cache_dir);
    let etag = cached
        .as_ref()
        .and_then(|_| std::fs::read_to_string(&etag_path).ok())
        .map(|etag| etag.trim().to_owned())
        .filter(|etag| !etag.is_empty());
    let mut request = client.get(&url).timeout(TIMEOUT);
    if let Some(etag) = &etag {
        request = request.header(IF_NONE_MATCH, etag);
    }
    style::detail(2, &format!("GET {url}"));
    let unreachable =
        |e: reqwest::Error| Error::from(e).context(format!("can't fetch the catalog ({url})"));
    let response = request.send().await.map_err(unreachable)?;
    if response.status() == StatusCode::NOT_MODIFIED
        && let Some((catalog, _)) = cached
    {
        // Record when it was last confirmed.
        if let Ok(file) = std::fs::File::options().append(true).open(&path) {
            let _ = file.set_modified(SystemTime::now());
        }
        return Ok(Loaded {
            catalog,
            origin: Origin::Fetched,
        });
    }
    let response = response.error_for_status().map_err(unreachable)?;
    let etag = response
        .headers()
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let text = response.text().await.map_err(unreachable)?;
    let catalog = Catalog::parse(&text, &url)?;
    settings::create_private_dir(cache_dir)?;
    write_atomically(&path, text.as_bytes())?;
    match etag {
        Some(etag) => write_atomically(&etag_path, etag.as_bytes())?,
        None => {
            let _ = std::fs::remove_file(&etag_path);
        }
    }
    Ok(Loaded {
        catalog,
        origin: Origin::Fetched,
    })
}

/// [`fetch`], or the cached or embedded catalog with a note when the repository can't be
/// reached.
pub async fn fetch_or_fallback(client: &reqwest::Client, cache_dir: &Path) -> Loaded {
    match fetch(client, cache_dir).await {
        Ok(loaded) => loaded,
        Err(e) => {
            let loaded = cached_or_embedded(cache_dir);
            style::note(&format!(
                "offline: catalog {} ({})",
                loaded.describe(),
                e.message
            ));
            loaded
        }
    }
}

fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&temporary, bytes)
        .and_then(|()| std::fs::rename(&temporary, path))
        .map_err(|e| Error::from(e).context(path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variant(runtime: &str, platform: &str, format: u32, graph: u32) -> Variant {
        Variant {
            runtime: runtime.to_owned(),
            quantization: "6bit".to_owned(),
            platforms: vec![platform.to_owned()],
            accelerators: vec![],
            requires: Requires { format, graph },
            package: "p".to_owned(),
            repository: "yorganci/p-6bit-coreml".to_owned(),
            revision: "r".to_owned(),
            url: "u".to_owned(),
            manifest: Hashed {
                bytes: 1,
                sha256: "0".repeat(64),
            },
            bytes: 1,
        }
    }

    fn model(variants: Vec<Variant>) -> Model {
        Model {
            id: "whisper-base".to_owned(),
            architecture: "whisper".to_owned(),
            source: String::new(),
            license: "MIT".to_owned(),
            languages: vec![],
            streaming: None,
            translate: false,
            variants,
        }
    }

    #[test]
    fn the_embedded_catalog_is_format_2_with_a_usable_variant_of_each_model() {
        let catalog = Catalog::embedded();
        assert!(catalog.models.len() >= 14);
        assert_eq!(platform(), "macos-aarch64");
        for model in &catalog.models {
            assert!(model.usable().is_some(), "{}", model.id);
        }
        assert!(catalog.model(crate::settings::DEFAULT_MODEL).is_some());
    }

    #[test]
    fn choosing_takes_the_first_supported_variant_for_this_platform() {
        let here = platform();
        let onnx = variant("onnx", "linux-x86_64", 4, 1);
        let newer = variant(RUNTIME, &here, 3, 99);
        let mut good = variant(RUNTIME, &here, 3, whisper::COREML_VERSION);
        good.quantization = "int8".to_owned();
        assert!(matches!(
            model(vec![onnx.clone()]).choose(),
            Choice::Unavailable
        ));
        assert!(
            matches!(model(vec![onnx.clone(), newer.clone()]).choose(), Choice::NeedsNewer(v) if v.requires.graph == 99)
        );
        let m = model(vec![onnx, newer, good]);
        assert!(matches!(m.choose(), Choice::Usable(v) if v.quantization == "int8"));
        assert_eq!(m.variants[2].directory_name(), "p-6bit-coreml");
    }

    #[test]
    fn unknown_names_suggest_close_ones() {
        let catalog = Catalog::embedded();
        assert_eq!(
            catalog.suggestions("whisper-larg-v3")[0],
            "whisper-large-v3"
        );
        assert!(
            catalog
                .suggestions("parakeet")
                .contains(&"parakeet-tdt-0.6b-v3")
        );
        let e = catalog.require("whsiper-base").unwrap_err();
        assert!(e.help.unwrap().contains("`whisper-base`"));
        assert!(
            catalog
                .suggestions("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz")
                .is_empty()
        );
        assert_eq!(distance("kitten", "sitting"), 3);
    }

    #[test]
    fn other_formats_are_rejected() {
        let e = Catalog::parse(r#"{"format": 1, "packages": []}"#, "x").unwrap_err();
        assert!(e.message.contains("format 1"), "{}", e.message);
        assert!(Catalog::parse("[]", "x").is_err());
    }

    #[test]
    fn the_cache_is_read_back_and_ages_are_readable() {
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            cached_or_embedded(dir.path()).origin,
            Origin::Embedded
        ));
        std::fs::write(dir.path().join("catalog.json"), EMBEDDED).unwrap();
        let loaded = cached_or_embedded(dir.path());
        assert!(matches!(loaded.origin, Origin::Cached { fetched: Some(_) }));
        assert!(
            loaded.describe().contains("cached less than a minute ago"),
            "{}",
            loaded.describe()
        );
        std::fs::write(dir.path().join("catalog.json"), "{").unwrap();
        assert!(
            matches!(cached_or_embedded(dir.path()).origin, Origin::Embedded),
            "a broken cache is ignored"
        );
        assert_eq!(ago(Duration::from_secs(3 * 3600)), "3 h");
    }
}
