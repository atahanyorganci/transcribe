"""`transcribe-publish` (`transcribe_models.publish`) offline: repository names, the checks
before publishing, model cards, uploads against a fake Hugging Face client, the catalog and
downloads as an app does them."""

from __future__ import annotations

import http.server
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, ModelCard

from transcribe_models import manifest as manifests
from transcribe_models import package, publish

PAL6 = package.COMPRESSION["pal6"]
INT8 = package.COMPRESSION["int8"]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def make_package(
    root: Path,
    name: str = "whisper-tiny.en",
    license: str = "MIT",
    compression: str | None = PAL6,
    commit: str | None = COMMIT,
    notices: tuple[str, ...] = ("LICENSE", "NOTICE"),
) -> Path:
    """A package directory with small stand-in files, as `package.write` lays it out, and a
    `reference.json` that isn't part of it."""
    directory = root / name
    contents = {
        "config.json": json.dumps({"languages": {"en": 50259}, "multilingual": False, "coreml_version": 1}),
        "vocab.tiktoken": "vocabulary",
        "coreml/encoder.mlmodelc/model.mil": "program",
        "coreml/encoder.mlmodelc/weights/weight.bin": "weights",
        "LICENSE": "license text",
        "NOTICE": f"{name}\n\nAttribution.\n",
        "reference.json": "{}",
    }
    for path, text in contents.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_text(text)

    def entry(path: str) -> dict:
        return {"path": path, "bytes": (directory / path).stat().st_size, "sha256": manifests.sha256(directory / path)}

    manifest = {
        "format": 3,
        "name": name,
        "architecture": "whisper",
        "license": license,
        "source": "https://example.com/tiny.en.pt",
        "exporter": {"name": "transcribe-models", "version": "0.0.1", "commit": commit},
        "config": entry("config.json"),
        "vocabulary": {"kind": "tiktoken", **entry("vocab.tiktoken")},
        "coremltools": "9.0",
        "minimum_macos": "15.0",
        "models": {
            "encoder": {
                "path": "coreml/encoder.mlmodelc",
                "compute_units": "ane",
                "functions": ["audio_480000"],
                "compression": compression,
                "files": [
                    entry("coreml/encoder.mlmodelc/model.mil"),
                    entry("coreml/encoder.mlmodelc/weights/weight.bin"),
                ],
            }
        },
        "notices": [entry(n) for n in notices],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return directory


class FakeHub:
    """The part of `huggingface_hub.HfApi` that `publish.upload` and `publish.release` use, in
    memory. Repositories are keyed by type (`model`, `dataset`) and id."""

    def __init__(self, cache: Path):
        self.cache = cache
        self.repos: dict[tuple[str, str], dict] = {}
        self.commits: list[tuple[str, list]] = []

    def _repo(self, repo_id, repo_type):
        return self.repos[(repo_type or "model", repo_id)]

    def create_repo(self, repo_id, private=False, exist_ok=False, repo_type=None):
        key = (repo_type or "model", repo_id)
        if key in self.repos and not exist_ok:
            raise ValueError("exists")
        self.repos.setdefault(key, {"private": private, "files": {".gitattributes": b"*.bin lfs\n"}, "sha": "0" * 40})

    def repo_info(self, repo_id, repo_type=None):
        repo = self._repo(repo_id, repo_type)
        return SimpleNamespace(private=repo["private"], sha=repo["sha"])

    def update_repo_settings(self, repo_id, private, repo_type=None):
        self._repo(repo_id, repo_type)["private"] = private

    def list_repo_files(self, repo_id, repo_type=None):
        return sorted(self._repo(repo_id, repo_type)["files"])

    def hf_hub_download(self, repo_id, filename, revision=None, repo_type=None):
        repo = self._repo(repo_id, repo_type)
        assert revision == repo["sha"]
        path = self.cache / (repo_type or "model") / repo_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(repo["files"][filename])
        return str(path)

    def fetch(self, url: str) -> bytes:
        """A model repository's `resolve` URL, as `publish.release` downloads it."""
        repo_id, rest = url.removeprefix("https://huggingface.co/").split("/resolve/")
        revision, path = rest.split("/", 1)
        repo = self._repo(repo_id, None)
        assert revision == repo["sha"], "pinned to the repository's current commit"
        return repo["files"][path]

    def create_commit(self, repo_id, operations, commit_message, repo_type=None, parent_commit=None):
        repo = self._repo(repo_id, repo_type)
        if parent_commit is not None and parent_commit != repo["sha"]:
            raise RuntimeError("the parent commit is not the head: a concurrent commit")
        for op in operations:
            if isinstance(op, CommitOperationAdd):
                with op.as_file() as file:
                    repo["files"][op.path_in_repo] = file.read()
            else:
                assert isinstance(op, CommitOperationDelete)
                del repo["files"][op.path_in_repo]
        self.commits.append((repo_id, operations))
        repo["sha"] = f"{len(self.commits):040x}"
        return SimpleNamespace(oid=repo["sha"])


def test_repository_names() -> None:
    """`<namespace>/<source model name>-<compression>-coreml`, the names agreed for REC-0022."""
    expected = {
        "whisper-tiny.en": "yorganci/whisper-tiny.en-6bit-coreml",
        "whisper-base": "yorganci/whisper-base-6bit-coreml",
        "whisper-base.en": "yorganci/whisper-base.en-6bit-coreml",
        "whisper-small": "yorganci/whisper-small-6bit-coreml",
        "whisper-small.en": "yorganci/whisper-small.en-6bit-coreml",
        "whisper-medium": "yorganci/whisper-medium-6bit-coreml",
        "whisper-medium.en": "yorganci/whisper-medium.en-6bit-coreml",
        "whisper-large-v3-turbo": "yorganci/whisper-large-v3-turbo-6bit-coreml",
        "whisper-large-v3": "yorganci/whisper-large-v3-6bit-coreml",
        "parakeet-tdt-0.6b-v2": "yorganci/parakeet-tdt-0.6b-v2-6bit-coreml",
        "parakeet-tdt-0.6b-v3": "yorganci/parakeet-tdt-0.6b-v3-6bit-coreml",
        "nemotron-3.5-asr-0.6b": "yorganci/nemotron-3.5-asr-streaming-0.6b-6bit-coreml",
        "parakeet-realtime-eou-120m": "yorganci/parakeet-realtime-eou-120m-v1-int8-coreml",
        "cohere-transcribe-03-2026": "yorganci/cohere-transcribe-03-2026-6bit-coreml",
    }
    for name, repo in expected.items():
        compression = INT8 if name == "parakeet-realtime-eou-120m" else PAL6
        models = {"frontend": {"compression": None}, "encoder": {"compression": compression}}
        assert publish.repository({"name": name, "models": models}) == repo
    # Non-default compressions keep the source's name and change the label.
    assert publish.repository({"name": "whisper-large-v3-int8", "models": {"e": {"compression": INT8}}}) == (
        "yorganci/whisper-large-v3-int8-coreml"
    )
    assert publish.repository({"name": "whisper-small-fp16", "models": {"e": {"compression": None}}}, "me") == (
        "me/whisper-small-fp16-coreml"
    )
    with pytest.raises(ValueError, match="compressions"):
        publish.label({"name": "x", "models": {"a": {"compression": PAL6}, "b": {"compression": INT8}}})
    with pytest.raises(ValueError, match="no source model"):
        publish.base_model("unknown-model")


def test_every_exporter_ships_a_publishable_license() -> None:
    """Every checkpoint's terms name a license text that exists and a license the cards
    know; the NVIDIA Open Model License's notice is in its attribution."""
    from transcribe_models import cohere, nemotron, parakeet, whisper
    from transcribe_models.reference import nemotron as rn
    from transcribe_models.reference import parakeet as rp

    terms = [whisper.terms("large-v3"), cohere.TERMS]
    terms += [parakeet.terms(name) for name in rp.CHECKPOINTS]
    terms += [nemotron.terms(checkpoint) for checkpoint in rn.CHECKPOINTS.values()]
    for t in terms:
        assert (package.LICENSES / t.text).is_file(), t
        assert t.license in publish.LICENSES, t
        assert t.attribution.strip(), t
    eou = nemotron.terms(rn.CHECKPOINTS["realtime-eou-120m"])
    assert eou.attribution.startswith("Licensed by NVIDIA Corporation under the NVIDIA Open Model License")
    assert "NVIDIA Parakeet TDT 0.6B v3" in parakeet.terms("tdt-0.6b-v3").attribution


def test_publishes_only_complete_packages_of_a_clean_commit(tmp_path: Path) -> None:
    assert publish.publishable(make_package(tmp_path / "ok"))["name"] == "whisper-tiny.en"
    with pytest.raises(ValueError, match="LICENSE or NOTICE"):
        publish.publishable(make_package(tmp_path / "a", notices=("LICENSE",)))
    with pytest.raises(ValueError, match="clean commit"):
        publish.publishable(make_package(tmp_path / "b", commit=f"{COMMIT}-dirty"))
    with pytest.raises(ValueError, match="clean commit"):
        publish.publishable(make_package(tmp_path / "c", commit=None))
    with pytest.raises(ValueError, match="license"):
        publish.publishable(make_package(tmp_path / "d", license="GPL-3.0-only"))
    damaged = make_package(tmp_path / "e")
    (damaged / "coreml/encoder.mlmodelc/weights/weight.bin").write_text("weightz")
    with pytest.raises(ValueError, match="SHA-256"):
        publish.publishable(damaged)
    (damaged / "coreml/encoder.mlmodelc/weights/weight.bin").unlink()
    with pytest.raises(ValueError, match="missing"):
        publish.publishable(damaged)


def test_card_metadata_and_body(tmp_path: Path) -> None:
    directory = make_package(tmp_path)
    manifest = publish.publishable(directory)
    text = publish.card(directory, manifest, "yorganci/whisper-tiny.en-6bit-coreml")
    data = ModelCard(text).data
    assert data.license == "mit"
    assert data.base_model == "openai/whisper-tiny.en"
    assert data.base_model_relation == "quantized"
    assert data.pipeline_tag == "automatic-speech-recognition"
    assert data.language == ["en"]
    assert "coreml" in data.tags and "6bit" in data.tags
    assert "# whisper-tiny.en-6bit-coreml" in text
    assert f"at commit `{COMMIT}`" in text
    assert "| `encoder` | CPU and Neural Engine | `audio_480000` | 6-bit k-means palettes per tensor |" in text
    assert "whisper-tiny.en\n\nAttribution.\n```" in text  # the NOTICE, verbatim
    assert "## Evaluation" not in text

    other = make_package(
        tmp_path / "nvidia", name="parakeet-realtime-eou-120m", license="LicenseRef-NVIDIA-Open-Model-License"
    )
    data = ModelCard(publish.card(other, publish.publishable(other), "r/x")).data
    assert (data.license, data.license_name, data.license_link) == ("other", "nvidia-open-model-license", "LICENSE")
    assert data.base_model == "nvidia/parakeet_realtime_eou_120m-v1"


def test_card_shows_evaluations_of_this_build_only(tmp_path: Path) -> None:
    directory = make_package(tmp_path)
    manifest = publish.publishable(directory)
    reports = tmp_path / "reports"
    summary = {"wer": 0.034, "substitutions": 3, "deletions": 1, "insertions": 0, "words": 118}
    for name, age in (("librispeech-20", 0), ("fleurs-de", -3600)):
        report = reports / name / "whisper-tiny.en.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"summary": summary}))
        built = (directory / "manifest.json").stat().st_mtime
        os.utime(report, (built + 10 + age, built + 10 + age))
    text = publish.card(directory, manifest, "r/x", reports)
    assert "| LibriSpeech test-clean, 20 utterances | 3.40 % | 3 | 1 | 0 | 118 |" in text
    assert "FLEURS de" not in text  # older than the package: an earlier build's


def test_upload_converges_the_repository(tmp_path: Path) -> None:
    directory = make_package(tmp_path / "pkg")
    hub = FakeHub(tmp_path / "cache")
    repo = "yorganci/whisper-tiny.en-6bit-coreml"
    model, first = publish.upload(directory, hub, private=True)
    key = ("model", repo)
    assert hub.repos[key]["private"] is True
    listed = {f["path"] for f in manifests.files(manifests.read(directory))}
    assert set(hub.repos[key]["files"]) == listed | {"manifest.json", "README.md", ".gitattributes"}
    assert "reference.json" not in hub.repos[key]["files"]
    assert hub.repos[key]["files"]["manifest.json"] == (directory / "manifest.json").read_bytes()
    assert model["id"] == "whisper-tiny.en"
    assert first["revision"] == hub.repos[key]["sha"] and len(hub.commits) == 1
    assert first["url"] == f"https://huggingface.co/{repo}/resolve/{first['revision']}/"
    assert first["manifest"] == {
        "bytes": (directory / "manifest.json").stat().st_size,
        "sha256": manifests.sha256(directory / "manifest.json"),
    }
    files = manifests.files(manifests.read(directory))
    assert first["bytes"] == sum(f["bytes"] for f in files) + first["manifest"]["bytes"]

    # The same package again: no commit, and the visibility follows the request.
    assert publish.upload(directory, hub, private=False) == (model, first)
    assert len(hub.commits) == 1 and hub.repos[key]["private"] is False

    # A file the package no longer has is deleted in the next commit.
    hub.repos[key]["files"]["coreml/old.mlmodelc/weights/weight.bin"] = b"old"
    _, third = publish.upload(directory, hub, private=False)
    assert len(hub.commits) == 2 and third["revision"] != first["revision"]
    assert "coreml/old.mlmodelc/weights/weight.bin" not in hub.repos[key]["files"]


def test_catalog_model_and_variant(tmp_path: Path) -> None:
    """A model's capabilities come from its config and architecture (REC-0023); a variant pins
    the package and says what a reader must support."""
    directory = make_package(tmp_path / "w", name="whisper-large-v3-int8", compression=INT8)
    config = {"languages": {"en": 1, "de": 2, "haw": 3}, "multilingual": True, "coreml_version": 1}
    (directory / "config.json").write_text(json.dumps(config))
    manifest = json.loads((directory / "manifest.json").read_text())
    model = publish.catalog_model(directory, manifest)
    assert model == {
        "id": "whisper-large-v3",
        "architecture": "whisper",
        "source": "https://huggingface.co/openai/whisper-large-v3",
        "license": "MIT",
        "languages": ["de", "en", "haw"],
        "streaming": "retranscription",
        "translate": True,
    }
    variant = publish.catalog_variant(directory, manifest, "yorganci/whisper-large-v3-int8-coreml", "abc")
    assert {k: variant[k] for k in ("runtime", "quantization", "platforms", "requires", "package")} == {
        "runtime": "coreml",
        "quantization": "int8",
        "platforms": ["macos-aarch64"],
        "requires": {"format": 3, "graph": 1},
        "package": "whisper-large-v3-int8",
    }
    nemotron = {"architecture": "nemotron-rnnt"}
    assert publish.capabilities(nemotron, {"languages": ["en"], "coreml_version": 2})["streaming"] == "native"
    english = {"architecture": "whisper"}
    assert publish.capabilities(english, {"languages": {"en": 1}, "multilingual": False})["translate"] is False


def _model(id_: str) -> dict:
    return {"id": id_, "architecture": "x", "source": "s", "license": "MIT", "languages": [], "streaming": "x"}


def _variant(quantization: str, revision: str) -> dict:
    return {"runtime": "coreml", "quantization": quantization, "revision": revision}


def test_merge_replaces_variants_in_place_and_sorts_models() -> None:
    catalog = publish.empty_catalog()
    catalog = publish.merge(catalog, _model("whisper-base"), _variant("6bit", "a"))
    catalog = publish.merge(catalog, _model("whisper-base"), _variant("int8", "b"))
    catalog = publish.merge(catalog, _model("cohere"), _variant("6bit", "c"))
    catalog = publish.merge(catalog, _model("whisper-base") | {"license": "Apache-2.0"}, _variant("6bit", "d"))
    assert [m["id"] for m in catalog["models"]] == ["cohere", "whisper-base"]
    whisper = catalog["models"][1]
    assert [(v["quantization"], v["revision"]) for v in whisper["variants"]] == [("6bit", "d"), ("int8", "b")]
    assert whisper["license"] == "Apache-2.0", "the model's fields come from the latest package"
    with pytest.raises(ValueError, match="format"):
        publish.parse_catalog(json.dumps({"format": 1, "packages": []}), "old")


def test_release_commits_the_catalog_once_per_change(tmp_path: Path) -> None:
    hub = FakeHub(tmp_path / "cache")
    published = [publish.upload(make_package(tmp_path / n, name=n), hub, private=False) for n in ("whisper-tiny.en",)]
    catalog, commit = publish.release(hub, published, fetch=hub.fetch)
    repo = hub.repos[("dataset", "yorganci/transcribe-catalog")]
    assert commit == repo["sha"] and repo["private"] is False
    assert json.loads(repo["files"]["catalog.json"]) == catalog
    assert catalog["format"] == 2 and catalog["updated"].endswith("Z")
    assert [m["id"] for m in catalog["models"]] == ["whisper-tiny.en"]
    card = repo["files"]["README.md"].decode()
    assert "viewer: false" in card and "| `whisper-tiny.en` | `whisper` | 1 | retranscription | no | MIT |" in card

    # Nothing new: no commit, the released catalog unchanged.
    commits = len(hub.commits)
    again, none = publish.release(hub, published, fetch=hub.fetch)
    assert none is None and again == catalog and len(hub.commits) == commits

    # A second model is added in one commit; the first stays.
    more = [publish.upload(make_package(tmp_path / "eou", name="parakeet-realtime-eou-120m"), hub, private=False)]
    catalog, commit = publish.release(hub, more, fetch=hub.fetch)
    assert [m["id"] for m in catalog["models"]] == ["parakeet-realtime-eou-120m", "whisper-tiny.en"]
    assert len(hub.commits) == commits + 2  # the package, then the catalog


def test_release_refuses_what_readers_couldnt_use(tmp_path: Path) -> None:
    hub = FakeHub(tmp_path / "cache")
    (model, variant) = publish.upload(make_package(tmp_path / "p"), hub, private=True)
    with pytest.raises(ValueError, match="private"):
        publish.release(hub, [(model, variant)], fetch=hub.fetch)
    hub.update_repo_settings(variant["repository"], private=False)
    wrong = variant | {"manifest": {"bytes": variant["manifest"]["bytes"], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="doesn't match"):
        publish.release(hub, [(model, wrong)], fetch=hub.fetch)

    # Another release landing between reading the catalog and committing makes this one fail
    # instead of overwriting it.
    publish.release(hub, [(model, variant)], fetch=hub.fetch)
    commit = hub.create_commit

    def racing(repo_id, operations, commit_message, repo_type=None, parent_commit=None):
        if repo_type == "dataset":
            hub.repos[("dataset", repo_id)]["sha"] = "f" * 40
        return commit(repo_id, operations, commit_message, repo_type=repo_type, parent_commit=parent_commit)

    hub.create_commit = racing
    with pytest.raises(RuntimeError, match="concurrent"):
        publish.release(hub, [(model, variant | {"quantization": "int8"})], fetch=hub.fetch)


def test_check_downloads_and_verifies_like_an_app(tmp_path: Path) -> None:
    source = make_package(tmp_path / "hosted")
    manifest = manifests.read(source)
    variant = publish.catalog_variant(source, manifest, "r/x", "rev") | {"url": source.as_uri() + "/"}
    directory = publish.check(variant, tmp_path / "out")
    assert directory.name == "x" and manifests.verify(directory) == manifest
    assert not (directory / "reference.json").exists() and not list(directory.rglob("*.partial"))

    wrong = variant | {"manifest": {"bytes": 1, "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="catalog"):
        publish.check(wrong, tmp_path / "out2")
    (source / "LICENSE").write_text("changed")
    with pytest.raises(ValueError, match="LICENSE"):
        publish.check(variant, tmp_path / "out3")


def test_downloads_follow_redirects_without_carrying_the_token_off_the_host(tmp_path: Path) -> None:
    seen: dict[str, str | None] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen[self.path] = self.headers.get("Authorization")
            if self.path == "/same":  # a relative redirect, as the Hub's 307s
                self.send_response(307)
                self.send_header("Location", "/file")
            elif self.path == "/away":  # another host, as the Hub's 302s to its CDN
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/file")
            else:
                self.send_response(200)
                self.send_header("Content-Length", "5")
            self.end_headers()
            if self.path == "/file":
                self.wfile.write(b"bytes")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        digest = publish._download(f"{base}/same", tmp_path / "a", "token")
        assert (tmp_path / "a").read_bytes() == b"bytes" and digest == manifests.sha256(tmp_path / "a")
        assert seen == {"/same": "Bearer token", "/file": "Bearer token"}
        seen.clear()
        publish._download(f"{base}/away", tmp_path / "b", "token")
        assert seen == {"/away": "Bearer token", "/file": None}
    finally:
        server.shutdown()
