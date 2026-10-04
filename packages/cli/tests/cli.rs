//! The `transcribe` binary against a local server that imitates the Hub: the catalog (with an
//! ETag and 304), `resolve` URLs (some answered with relative redirects, as the Hub's 307s),
//! and packages. Runs with temporary XDG directories.

#![cfg(target_os = "macos")]

use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::{Arc, Mutex},
    thread,
};

use sha2::{Digest, Sha256};

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Default)]
struct State {
    /// Path -> body.
    files: HashMap<String, Vec<u8>>,
    /// Requests: (path, If-None-Match).
    log: Vec<(String, Option<String>)>,
}

/// A local "Hub". `/catalog.json` has the ETag of its body; paths under `/redirect/` answer
/// 307 with a relative location.
struct Hub {
    url: String,
    state: Arc<Mutex<State>>,
}

impl Hub {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let state = Arc::new(Mutex::new(State::default()));
        let shared = Arc::clone(&state);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let state = Arc::clone(&shared);
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    if reader.read_line(&mut line).is_err() {
                        return;
                    }
                    let path = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
                    let mut if_none_match = None;
                    loop {
                        let mut header = String::new();
                        if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
                            break;
                        }
                        if let Some((name, value)) = header.split_once(':')
                            && name.eq_ignore_ascii_case("if-none-match")
                        {
                            if_none_match = Some(value.trim().to_owned());
                        }
                    }
                    let mut state = state.lock().unwrap();
                    state.log.push((path.clone(), if_none_match.clone()));
                    let response = if let Some(rest) = path.strip_prefix("/redirect") {
                        format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: {rest}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .into_bytes()
                    } else if let Some(body) = state.files.get(&path) {
                        let etag = format!("\"{}\"", &hex(body)[..16]);
                        if if_none_match.as_deref() == Some(etag.as_str()) {
                            format!("HTTP/1.1 304 Not Modified\r\nETag: {etag}\r\nConnection: close\r\n\r\n").into_bytes()
                        } else {
                            let mut head = format!(
                                "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            )
                            .into_bytes();
                            head.extend_from_slice(body);
                            head
                        }
                    } else {
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_vec()
                    };
                    let _ = stream.write_all(&response);
                });
            }
        });
        Self { url, state }
    }

    fn put(&self, path: &str, body: Vec<u8>) {
        self.state
            .lock()
            .unwrap()
            .files
            .insert(path.to_owned(), body);
    }

    fn requests(&self) -> Vec<(String, Option<String>)> {
        self.state.lock().unwrap().log.clone()
    }

    /// Serves the package in `dir` at `/<repo>/resolve/<revision>/` (its weights and
    /// manifest through `/redirect`) and returns its catalog variant.
    fn serve(&self, dir: &Path, repo: &str, revision: &str, graph: u32) -> serde_json::Value {
        let manifest_bytes = std::fs::read(dir.join("manifest.json")).unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).unwrap();
        let mut paths = vec![
            manifest["config"]["path"].as_str().unwrap().to_owned(),
            manifest["vocabulary"]["path"].as_str().unwrap().to_owned(),
        ];
        for model in manifest["models"].as_object().unwrap().values() {
            paths.extend(
                model["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|f| f["path"].as_str().unwrap().to_owned()),
            );
        }
        for notice in manifest["notices"].as_array().into_iter().flatten() {
            paths.push(notice["path"].as_str().unwrap().to_owned());
        }
        let mut bytes = manifest_bytes.len() as u64;
        for path in &paths {
            let body = std::fs::read(dir.join(path)).unwrap();
            bytes += body.len() as u64;
            self.put(&format!("/{repo}/resolve/{revision}/{path}"), body);
        }
        self.put(
            &format!("/{repo}/resolve/{revision}/manifest.json"),
            manifest_bytes.clone(),
        );
        serde_json::json!({
            "runtime": "coreml",
            "quantization": "6bit",
            "platforms": ["macos-aarch64"],
            "requires": {"format": manifest["format"], "graph": graph},
            "package": manifest["name"],
            "repository": repo,
            "revision": revision,
            "url": format!("{}/redirect/{repo}/resolve/{revision}/", self.url),
            "manifest": {"bytes": manifest_bytes.len(), "sha256": hex(&manifest_bytes)},
            "bytes": bytes,
        })
    }

    fn set_catalog(&self, models: Vec<serde_json::Value>) {
        let catalog =
            serde_json::json!({"format": 2, "updated": "2026-10-03T00:00:00Z", "models": models});
        self.put(
            "/catalog.json",
            serde_json::to_vec_pretty(&catalog).unwrap(),
        );
    }
}

fn model(id: &str, variant: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "architecture": "whisper",
        "source": "https://huggingface.co/openai/whisper-tiny.en",
        "license": "MIT",
        "languages": ["en"],
        "streaming": "retranscription",
        "translate": false,
        "variants": [variant],
    })
}

/// A small package that `Package::open` accepts (its models aren't Core ML models).
fn fake_package(root: &Path, name: &str, weights: &[u8]) -> PathBuf {
    let dir = root.join(name);
    let files: [(&str, &[u8]); 5] = [
        ("config.json", br#"{"coreml_version": 1}"#),
        ("vocab.tiktoken", b"vocabulary"),
        ("coreml/encoder.mlmodelc/weights/weight.bin", weights),
        ("LICENSE", b"license"),
        ("NOTICE", b"notice"),
    ];
    let mut entries = HashMap::new();
    for (path, body) in files {
        std::fs::create_dir_all(dir.join(path).parent().unwrap()).unwrap();
        std::fs::write(dir.join(path), body).unwrap();
        entries.insert(
            path,
            serde_json::json!({"path": path, "bytes": body.len(), "sha256": hex(body)}),
        );
    }
    let manifest = serde_json::json!({
        "format": 3,
        "name": name,
        "architecture": "whisper",
        "license": "MIT",
        "source": "tests",
        "config": entries["config.json"],
        "vocabulary": {"kind": "tiktoken", "path": "vocab.tiktoken", "bytes": 10, "sha256": hex(b"vocabulary")},
        "coremltools": "9.0",
        "minimum_macos": "15.0",
        "models": {"encoder": {
            "path": "coreml/encoder.mlmodelc",
            "compute_units": "ane",
            "functions": [],
            "compression": null,
            "files": [entries["coreml/encoder.mlmodelc/weights/weight.bin"]],
        }},
        "notices": [entries["LICENSE"], entries["NOTICE"]],
    });
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir
}

struct Env {
    dir: tempfile::TempDir,
    catalog: String,
}

impl Env {
    fn new(hub: &Hub) -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            catalog: format!("{}/catalog.json", hub.url),
        }
    }

    fn models_dir(&self) -> PathBuf {
        self.dir.path().join("cache/transcribe/models")
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_transcribe"))
            .args(args)
            .env("XDG_CONFIG_HOME", self.dir.path().join("config"))
            .env("XDG_CACHE_HOME", self.dir.path().join("cache"))
            .env("TRANSCRIBE_CATALOG_URL", &self.catalog)
            .env("NO_COLOR", "1")
            .env_remove("TRANSCRIBE_MODEL")
            .env_remove("TRANSCRIBE_CONFIG")
            .env_remove("TRANSCRIBE_CACHE_DIR")
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn models_json(env: &Env) -> serde_json::Value {
    let output = env.run(&["models", "--json"]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

fn status(rows: &serde_json::Value, id: &str) -> String {
    rows.as_array()
        .unwrap()
        .iter()
        .find(|r| r["model"] == id)
        .unwrap()["status"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn models_fetches_caches_and_falls_back_offline() {
    let hub = Hub::start();
    let work = tempfile::tempdir().unwrap();
    let variant = hub.serve(
        &fake_package(work.path(), "fake", b"weights"),
        "t/fake-6bit-coreml",
        "r1",
        1,
    );
    hub.set_catalog(vec![model("fake", variant)]);
    let env = Env::new(&hub);

    let rows = models_json(&env);
    assert_eq!(status(&rows, "fake"), "—");
    // The second listing revalidates the cached copy: a conditional request, answered 304.
    models_json(&env);
    let catalog_requests: Vec<_> = hub
        .requests()
        .into_iter()
        .filter(|(p, _)| p == "/catalog.json")
        .collect();
    assert_eq!(catalog_requests.len(), 2);
    assert!(
        catalog_requests[0].1.is_none() && catalog_requests[1].1.is_some(),
        "{catalog_requests:?}"
    );

    // Unreachable: the cached copy, with a note.
    let offline = Env {
        dir: env.dir,
        catalog: "http://127.0.0.1:9/catalog.json".to_owned(),
    };
    let output = offline.run(&["models"]);
    assert!(output.status.success());
    assert!(
        text(&output.stderr).contains("offline: catalog 2026-10-03T00:00:00Z, cached"),
        "{}",
        text(&output.stderr)
    );
    assert!(text(&output.stdout).contains("fake"));
}

#[test]
fn pull_verify_and_rm_a_package() {
    let hub = Hub::start();
    let work = tempfile::tempdir().unwrap();
    let variant = hub.serve(
        &fake_package(work.path(), "fake", b"weights"),
        "t/fake-6bit-coreml",
        "r1",
        1,
    );
    hub.set_catalog(vec![model("fake", variant)]);
    let env = Env::new(&hub);

    let output = env.run(&["pull", "fake", "--no-warmup"]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let installed = env.models_dir().join("fake-6bit-coreml");
    assert_eq!(
        std::fs::read(installed.join("coreml/encoder.mlmodelc/weights/weight.bin")).unwrap(),
        b"weights"
    );
    assert!(
        !env.models_dir().join(".staging").exists(),
        "no staging left"
    );
    assert!(
        hub.requests()
            .iter()
            .any(|(p, _)| p.starts_with("/redirect/")),
        "followed the redirects"
    );
    assert_eq!(status(&models_json(&env), "fake"), "installed");
    assert!(text(&env.run(&["pull", "fake"]).stderr).contains("fake is up to date"));

    assert!(env.run(&["verify"]).status.success());
    std::fs::write(installed.join("NOTICE"), "changed").unwrap();
    let output = env.run(&["verify", "fake"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        text(&output.stderr).contains("transcribe pull --force fake"),
        "{}",
        text(&output.stderr)
    );

    let output = env.run(&["rm", "fake"]);
    assert_eq!(output.status.code(), Some(1), "no terminal, no -y");
    assert!(text(&output.stderr).contains("pass -y"));
    assert!(installed.exists());
    assert!(env.run(&["rm", "fake", "-y"]).status.success());
    assert!(!installed.exists());
    assert_eq!(
        env.run(&["rm", "fake", "-y"]).status.code(),
        Some(1),
        "not installed"
    );
}

#[test]
fn a_corrupt_download_installs_nothing() {
    let hub = Hub::start();
    let work = tempfile::tempdir().unwrap();
    let variant = hub.serve(
        &fake_package(work.path(), "fake", b"weights"),
        "t/fake-6bit-coreml",
        "r1",
        1,
    );
    hub.put(
        "/t/fake-6bit-coreml/resolve/r1/coreml/encoder.mlmodelc/weights/weight.bin",
        b"weightz".to_vec(),
    );
    hub.set_catalog(vec![model("fake", variant)]);
    let env = Env::new(&hub);
    let output = env.run(&["pull", "fake", "--no-warmup"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        text(&output.stderr).contains("doesn't match"),
        "{}",
        text(&output.stderr)
    );
    let left: Vec<_> = std::fs::read_dir(env.models_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(left.iter().all(|name| name == ".lock"), "{left:?}");
}

#[test]
fn a_variant_needing_a_newer_transcribe_is_reported() {
    let hub = Hub::start();
    let work = tempfile::tempdir().unwrap();
    let variant = hub.serve(
        &fake_package(work.path(), "fake", b"weights"),
        "t/fake-6bit-coreml",
        "r1",
        99,
    );
    hub.set_catalog(vec![model("fake", variant)]);
    let env = Env::new(&hub);
    assert_eq!(
        status(&models_json(&env), "fake"),
        "needs a newer transcribe"
    );
    let output = env.run(&["pull", "fake"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("needs a newer transcribe"));
}

#[test]
fn an_update_replaces_the_installed_package() {
    let hub = Hub::start();
    let work = tempfile::tempdir().unwrap();
    let v1 = hub.serve(
        &fake_package(&work.path().join("1"), "fake", b"weights 1"),
        "t/fake-6bit-coreml",
        "r1",
        1,
    );
    hub.set_catalog(vec![model("fake", v1)]);
    let env = Env::new(&hub);
    assert!(env.run(&["pull", "fake", "--no-warmup"]).status.success());

    let v2 = hub.serve(
        &fake_package(&work.path().join("2"), "fake", b"weights 2"),
        "t/fake-6bit-coreml",
        "r2",
        1,
    );
    hub.set_catalog(vec![model("fake", v2)]);
    assert_eq!(status(&models_json(&env), "fake"), "update available");
    let output = env.run(&["pull", "--installed", "--no-warmup"]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(text(&output.stderr).contains("Updating fake"));
    let weights = env
        .models_dir()
        .join("fake-6bit-coreml/coreml/encoder.mlmodelc/weights/weight.bin");
    assert_eq!(std::fs::read(weights).unwrap(), b"weights 2");
    assert_eq!(status(&models_json(&env), "fake"), "installed");
}

#[test]
fn transcribing_uses_installed_models_without_the_network() {
    let hub = Hub::start();
    hub.set_catalog(vec![]);
    let env = Env::new(&hub);
    // A WAV of its own: testdata/ isn't in every checkout (the Nix package's source).
    let wav = env.dir.path().join("silence.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
    for _ in 0..1600 {
        writer.write_sample(0i16).unwrap();
    }
    writer.finalize().unwrap();
    let jfk = wav.to_str().unwrap();
    let output = env.run(&[jfk]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = text(&output.stderr);
    assert!(
        stderr.contains("parakeet-tdt-0.6b-v3 isn't installed")
            && stderr.contains("transcribe pull parakeet-tdt-0.6b-v3"),
        "{stderr}"
    );
    let output = env.run(&[jfk, "-m", "whisper-larg-v3"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("did you mean `whisper-large-v3`"));
    assert!(
        hub.requests().is_empty(),
        "the default command doesn't use the network"
    );
}

#[test]
fn config_shows_values_and_their_sources() {
    let hub = Hub::start();
    let env = Env::new(&hub);
    let dir = env.dir.path().join("config/transcribe");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.toml"), "format = \"vtt\"\nmodle = \"x\"\n").unwrap();
    let output = env.run(&["config"]);
    assert!(output.status.success());
    let stdout = text(&output.stdout);
    assert!(stdout.contains("(found, XDG_CONFIG_HOME)"), "{stdout}");
    assert!(
        stdout
            .lines()
            .any(|l| l.starts_with("format") && l.contains("vtt") && l.ends_with("config file"))
    );
    assert!(
        stdout
            .lines()
            .any(|l| l.starts_with("model") && l.ends_with("default"))
    );
    assert!(text(&output.stderr).contains("unknown key `modle`"));
    assert!(env.run(&["--version"]).status.success());

    // Completions need no settings: a broken config file doesn't break them.
    std::fs::write(dir.join("config.toml"), "format = ").unwrap();
    assert_eq!(env.run(&["config"]).status.code(), Some(2));
    for shell in ["bash", "zsh", "fish"] {
        let output = env.run(&["completions", shell]);
        assert!(output.status.success(), "{shell}: {}", text(&output.stderr));
        assert!(text(&output.stdout).contains("transcribe"), "{shell}");
    }
}

/// The real `whisper-tiny.en` package, when exported, served by the local Hub: pulled with
/// its warm-up, then transcribing JFK in every format.
#[test]
fn a_real_package_end_to_end() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/whisper-tiny.en");
    let jfk = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/jfk.wav");
    if !package.join("manifest.json").is_file() || !Path::new(jfk).is_file() {
        eprintln!("skipped: models/whisper-tiny.en or testdata/jfk.wav is missing");
        return;
    }
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(package.join("config.json")).unwrap()).unwrap();
    let graph = config["coreml_version"].as_u64().unwrap() as u32;
    let hub = Hub::start();
    let variant = hub.serve(&package, "t/whisper-tiny.en-6bit-coreml", "r1", graph);
    hub.set_catalog(vec![model("whisper-tiny.en", variant)]);
    let env = Env::new(&hub);
    let output = env.run(&["pull", "whisper-tiny.en"]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(text(&output.stderr).contains("whisper-tiny.en is ready"));

    let run = |format: &str| {
        let output = env.run(&[jfk, "-m", "whisper-tiny.en", "-f", format]);
        assert!(output.status.success(), "{}", text(&output.stderr));
        text(&output.stdout)
    };
    assert!(
        run("text")
            .to_lowercase()
            .contains("ask not what your country can do for you")
    );
    assert!(run("srt").starts_with("1\n00:00:00,000 --> "));
    assert!(run("vtt").starts_with("WEBVTT\n\n00:00:00.000 --> "));
    let json: serde_json::Value = serde_json::from_str(&run("json")).unwrap();
    assert_eq!(json["language"], "en");
    assert!(!json["segments"].as_array().unwrap().is_empty());

    let output = env.run(&[jfk, "-m", "whisper-tiny.en", "-l", "de"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("its languages: en"));
}

/// Against the real catalog repository and the Hub: `pull whisper-tiny.en` into a temporary
/// cache and verify it.
#[test]
#[ignore = "downloads 29 MiB from Hugging Face"]
fn pulls_from_hugging_face() {
    let env = Env {
        dir: tempfile::tempdir().unwrap(),
        catalog:
            "https://huggingface.co/datasets/yorganci/transcribe-catalog/resolve/main/catalog.json"
                .to_owned(),
    };
    let output = env.run(&["pull", "whisper-tiny.en", "--no-warmup"]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(env.run(&["verify", "whisper-tiny.en"]).status.success());
    assert_eq!(status(&models_json(&env), "whisper-tiny.en"), "installed");
}
