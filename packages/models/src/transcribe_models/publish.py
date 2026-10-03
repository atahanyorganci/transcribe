"""`transcribe-publish`: publishes model packages on Hugging Face, one repository per package
(REC-0022), records them in the catalog (`docs/spec/catalog.md`) and checks published ones.

    transcribe-publish upload models/<package>... [--private] [--dry-run] [--namespace yorganci]
                              [--catalog catalog.json] [--reports testdata/eval]
    transcribe-publish check [<package>...] [--catalog catalog.json] [--out DIR] [--anonymous]

`upload` converges a repository on a package: one commit with exactly the files its manifest
lists, `manifest.json` and a model card (`README.md`), deleting any other file, and no commit
when the repository already holds them; the visibility follows `--private`. Only verified
packages of a clean commit, with their license and notice, are published. `check` downloads
catalog entries over plain HTTPS as an app would (`docs/spec/model-package.md`,
Distribution) and verifies them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from transcribe_models import manifest as manifests
from transcribe_models import paths

NAMESPACE = "yorganci"
REPOSITORY = "https://github.com/atahanyorganci/transcribe"
HUB = "https://huggingface.co"
CATALOG_FORMAT = 1

# Package name (without a compression suffix) -> the source model's Hugging Face repository;
# Whisper's are `openai/whisper-<checkpoint>`. Repository names follow the source's name.
BASE_MODELS = {
    "parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
    "nemotron-3.5-asr-0.6b": "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "parakeet-realtime-eou-120m": "nvidia/parakeet_realtime_eou_120m-v1",
    "cohere-transcribe-03-2026": "CohereLabs/cohere-transcribe-03-2026",
}
# Package name suffixes of non-default compressions (`transcribe-export --compression`).
SUFFIXES = ("-pal6", "-int8", "-fp16")
# Weight compression recorded in the manifest (`package.COMPRESSION`) -> repository label.
LABELS = {
    "6-bit k-means palettes per tensor": "6bit",
    "int8 linear symmetric per output channel": "int8",
}
# The manifest's SPDX license -> Hugging Face card metadata.
LICENSES = {
    "MIT": {"license": "mit"},
    "Apache-2.0": {"license": "apache-2.0"},
    "CC-BY-4.0": {"license": "cc-by-4.0"},
    "LicenseRef-OpenMDW-1.1": {"license": "other", "license_name": "openmdw-1.1", "license_link": "LICENSE"},
    "LicenseRef-NVIDIA-Open-Model-License": {
        "license": "other",
        "license_name": "nvidia-open-model-license",
        "license_link": "LICENSE",
    },
}
# Evaluation reports (`transcribe-eval --reports` subdirectories) shown on a card, in order,
# when a report of the build exists. The long clip is decoded as the runtime does by default,
# with timestamps (Whisper's long-form decoding rather than fixed 30 s windows).
SETS = {
    "librispeech-20": "LibriSpeech test-clean, 20 utterances",
    "librispeech-long-timestamps": "LibriSpeech test-clean, 62 s clip, long-form with timestamps",
    "fleurs-de": "FLEURS de, 10 utterances",
    "fleurs-fr": "FLEURS fr, 10 utterances",
    "fleurs-es": "FLEURS es, 10 utterances",
    "fleurs-ja": "FLEURS ja, 10 utterances",
}
UNITS = {"cpu": "CPU", "gpu": "CPU and GPU", "ane": "CPU and Neural Engine", "all": "all"}


def base_model(name: str) -> str:
    """The source model's Hugging Face repository of package `name`."""
    base = next((name[: -len(s)] for s in SUFFIXES if name.endswith(s)), name)
    if base.startswith("whisper-"):
        return f"openai/{base}"
    if base not in BASE_MODELS:
        raise ValueError(f"{name}: no source model on Hugging Face is known (publish.BASE_MODELS)")
    return BASE_MODELS[base]


def label(manifest: dict) -> str:
    """The package's weight compression as a repository label: `6bit`, `int8` or `fp16`."""
    compressions = sorted({m["compression"] for m in manifest["models"].values()} - {None})
    if not compressions:
        return "fp16"
    if len(compressions) > 1 or compressions[0] not in LABELS:
        raise ValueError(f"{manifest['name']}: no repository label for compressions {compressions}")
    return LABELS[compressions[0]]


def repository(manifest: dict, namespace: str = NAMESPACE) -> str:
    """`<namespace>/<source model name>-<label>-coreml`, e.g. `yorganci/whisper-large-v3-6bit-coreml`."""
    source = base_model(manifest["name"]).split("/")[1].lower().replace("_", "-")
    return f"{namespace}/{source}-{label(manifest)}-coreml"


def publishable(directory: Path) -> dict:
    """The verified manifest of the package in `directory`, if it can be published: every file
    as listed, its `LICENSE` and `NOTICE`, written at a clean commit."""
    manifest = manifests.verify(directory)
    notices = {n["path"] for n in manifest.get("notices", [])}
    if not {"LICENSE", "NOTICE"} <= notices:
        raise ValueError(f"{directory}: the package has no LICENSE or NOTICE; re-export it")
    if manifest["license"] not in LICENSES:
        raise ValueError(f"{directory}: no Hugging Face metadata for license {manifest['license']!r}")
    commit = (manifest.get("exporter") or {}).get("commit")
    if not commit or commit.endswith("-dirty"):
        raise ValueError(f"{directory}: exported at {commit or 'an unknown commit'}; re-export it at a clean commit")
    return manifest


def machine() -> str:
    """The machine class, e.g. `Apple M4`."""
    try:
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        return result.stdout.strip() or platform.machine()
    except OSError:
        return platform.machine()


def evaluations(directory: Path, manifest: dict, reports: Path | None) -> list[tuple[str, dict]]:
    """(set, report summary) of `transcribe-eval` reports of this build: newer than its
    manifest, so a report of an earlier export of the package isn't shown."""
    if reports is None:
        return []
    built = (directory / "manifest.json").stat().st_mtime
    found = []
    for name in SETS:
        report = reports / name / f"{manifest['name']}.json"
        if report.is_file() and report.stat().st_mtime > built:
            found.append((name, json.loads(report.read_text())["summary"]))
    return found


def card(directory: Path, manifest: dict, repo: str, reports: Path | None = None) -> str:
    """The repository's model card (`README.md`): Hugging Face metadata, what the package is,
    its models, usage, evaluation of this build and its license notice."""
    from huggingface_hub import ModelCardData

    config = json.loads((directory / manifest["config"]["path"]).read_text())
    languages = sorted(config.get("languages") or [])
    base = base_model(manifest["name"])
    data = ModelCardData(
        language=languages or None,
        base_model=base,
        base_model_relation="quantized",
        pipeline_tag="automatic-speech-recognition",
        tags=["coreml", "apple-silicon", "neural-engine", label(manifest)],
        **LICENSES[manifest["license"]],
    )
    exporter = manifest["exporter"]
    size = sum(f["bytes"] for f in manifests.files(manifest)) + (directory / "manifest.json").stat().st_size
    count = len(manifests.files(manifest)) + 1
    lines = [
        "---",
        data.to_yaml(),
        "---",
        "",
        f"# {repo.split('/')[1]}",
        "",
        f"[`{base}`]({HUB}/{base}) for Apple silicon: a [transcribe]({REPOSITORY}) model package of compiled "
        "Core ML models, mostly on the Neural Engine. The `transcribe-model-darwin` Rust crate loads it "
        "(`AnyModel::load`).",
        "",
        "| | |",
        "|---|---|",
        f"| Package | `{manifest['name']}`: format {manifest['format']}, architecture `{manifest['architecture']}` |",
        f"| Source weights | {manifest['source']} |",
        f"| License | {manifest['license']} ([LICENSE](LICENSE), [NOTICE](NOTICE)) |",
        f"| Languages | {len(languages)}: {', '.join(languages)} |" if languages else "| Languages | — |",
        f"| Size | {size / 2**20:,.0f} MiB in {count} files |",
        f"| Requires | macOS {manifest['minimum_macos']} on Apple silicon |",
        f"| Built with | {exporter['name']} {exporter['version']} at commit `{exporter['commit']}`, "
        f"coremltools {manifest['coremltools']} |",
        "",
        "## Models",
        "",
        "| Model | Compute units | Functions | Weights |",
        "|---|---|---|---|",
    ]
    for name, model in manifest["models"].items():
        functions = ", ".join(f"`{f}`" for f in model["functions"]) or "one"
        weights = model["compression"] or "float16, not compressed"
        lines.append(f"| `{name}` | {UNITS[model['compute_units']]} | {functions} | {weights} |")
    lines += [
        "",
        "## Usage",
        "",
        f"Download `manifest.json` and every file it lists from `{HUB}/{repo}/resolve/<revision>/<path>`, "
        "checking each file's size and SHA-256 against the manifest, then load the directory:",
        "",
        "```rust",
        "use transcribe_core::{Audio, TranscribeOptions, Transcriber};",
        "use transcribe_model_darwin::{AnyModel, LoadOptions};",
        "",
        f'let mut model = AnyModel::load("{manifest["name"]}", LoadOptions::default())?;',
        "let transcript = model.transcribe(Audio::new(&samples, 16_000), &TranscribeOptions::default())?;",
        "```",
        "",
        "The first load on a machine compiles the models for the Neural Engine (seconds to a couple of minutes); "
        "later loads are fast.",
    ]
    if found := evaluations(directory, manifest, reports):
        lines += [
            "",
            "## Evaluation",
            "",
            f"Error rates of this build with `transcribe-eval` ({machine()}; characters for Japanese, words "
            "otherwise):",
            "",
            "| Set | Error rate | Substitutions | Deletions | Insertions | Reference units |",
            "|---|---|---|---|---|---|",
        ]
        for name, summary in found:
            lines.append(
                f"| {SETS[name]} | {summary['wer'] * 100:.2f} % | {summary['substitutions']} | "
                f"{summary['deletions']} | {summary['insertions']} | {summary['words']} |"
            )
    notice = (directory / "NOTICE").read_text(encoding="utf-8").rstrip()
    lines += ["", "## License", "", "```", notice, "```", ""]
    return "\n".join(lines)


def entry(manifest: dict, directory: Path, repo: str, revision: str | None) -> dict:
    """The package's catalog entry (`docs/spec/catalog.md`)."""
    path = directory / "manifest.json"
    size = sum(f["bytes"] for f in manifests.files(manifest)) + path.stat().st_size
    return {
        "name": manifest["name"],
        "repository": repo,
        "revision": revision,
        "url": f"{HUB}/{repo}/resolve/{revision}/",
        "manifest": {"bytes": path.stat().st_size, "sha256": manifests.sha256(path)},
        "bytes": size,
        "architecture": manifest["architecture"],
        "license": manifest["license"],
    }


def upload(directory: Path, api, *, private: bool, namespace: str = NAMESPACE, reports: Path | None = None) -> dict:
    """Publishes the package in `directory` with `api` (a `huggingface_hub.HfApi`) and returns
    its catalog entry; see the module documentation."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    directory = Path(directory)
    manifest = publishable(directory)
    repo = repository(manifest, namespace)
    readme = card(directory, manifest, repo, reports)
    local = {f["path"] for f in manifests.files(manifest)} | {"manifest.json", "README.md"}
    api.create_repo(repo, private=private, exist_ok=True)
    info = api.repo_info(repo)
    if info.private != private:
        api.update_repo_settings(repo, private=private)
    remote = set(api.list_repo_files(repo)) - {".gitattributes"}

    def same(path: str, content: bytes) -> bool:
        return path in remote and Path(api.hf_hub_download(repo, path, revision=info.sha)).read_bytes() == content

    if (
        remote == local
        and same("manifest.json", (directory / "manifest.json").read_bytes())
        and same("README.md", readme.encode())
    ):
        revision = info.sha
    else:
        operations = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(directory / p))
            for p in sorted(local - {"README.md"})
        ]
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode()))
        operations += [CommitOperationDelete(path_in_repo=p) for p in sorted(remote - local)]
        digest = manifests.sha256(directory / "manifest.json")
        commit = api.create_commit(repo, operations=operations, commit_message=f"{manifest['name']} ({digest[:12]})")
        revision = commit.oid
    return entry(manifest, directory, repo, revision)


def read_catalog(path: Path) -> dict:
    if not path.is_file():
        return {"format": CATALOG_FORMAT, "packages": []}
    catalog = json.loads(path.read_text())
    if catalog.get("format") != CATALOG_FORMAT:
        raise ValueError(f"{path}: catalog format {catalog.get('format')} is not {CATALOG_FORMAT}")
    return catalog


def update_catalog(path: Path, entry: dict) -> None:
    """Adds `entry` to the catalog at `path`, replacing the package's previous entry; packages
    are sorted by name."""
    catalog = read_catalog(path)
    packages = [p for p in catalog["packages"] if p["name"] != entry["name"]] + [entry]
    catalog["packages"] = sorted(packages, key=lambda p: p["name"])
    path.write_text(json.dumps(catalog, indent=2) + "\n")


class _NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follows redirects (the Hub answers 302 to its CDN and 307 to relative paths) and drops
    the token when one leaves the Hub's host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def _download(url: str, out: Path, token: str | None) -> str:
    """Downloads `url` to `out` and returns its SHA-256."""
    import hashlib

    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    digest = hashlib.sha256()
    with urllib.request.build_opener(_NoAuthRedirect).open(request) as response, out.open("wb") as file:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            file.write(chunk)
    return digest.hexdigest()


def check(entry: dict, out: Path, token: str | None = None) -> Path:
    """Downloads the package of catalog `entry` into `out/<name>` as an app would: the
    manifest (checked against the entry), then every file it lists, each to a temporary name,
    checked and renamed into place; then verifies the package. Returns its directory."""
    directory = out / entry["name"]
    directory.mkdir(parents=True, exist_ok=False)
    partial = directory / "manifest.json.partial"
    if _download(entry["url"] + "manifest.json", partial, token) != entry["manifest"]["sha256"]:
        raise ValueError(f"{entry['name']}: manifest.json doesn't match the catalog")
    partial.rename(directory / "manifest.json")
    for file in manifests.files(manifests.read(directory)):
        target = directory / file["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        if _download(entry["url"] + urllib.parse.quote(file["path"]), partial, token) != file["sha256"]:
            raise ValueError(f"{entry['name']}: {file['path']} doesn't match its SHA-256")
        partial.rename(target)
    manifests.verify(directory)
    return directory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-publish", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("upload", help="publish packages and record them in the catalog")
    up.add_argument("packages", nargs="+", type=Path, help="package directories")
    up.add_argument("--private", action="store_true", help="make the repositories private (default: public)")
    up.add_argument("--dry-run", action="store_true", help="check the packages and write their cards; upload nothing")
    up.add_argument("--namespace", default=NAMESPACE, help=f"Hugging Face user or organization (default: {NAMESPACE})")
    up.add_argument(
        "--reports", type=Path, default=paths.repo_root() / "testdata" / "eval", help="transcribe-eval reports"
    )
    ch = commands.add_parser("check", help="download catalog entries as an app would and verify them")
    ch.add_argument("names", nargs="*", help="package names (default: every catalog entry)")
    ch.add_argument("--out", type=Path, help="download directory (default: a new temporary one)")
    ch.add_argument("--anonymous", action="store_true", help="download without the Hugging Face token")
    for command in (up, ch):
        command.add_argument("--catalog", type=Path, default=paths.repo_root() / "catalog.json", help="catalog file")
    args = parser.parse_args(argv)

    if args.command == "upload":
        if args.dry_run:
            cards = Path(tempfile.mkdtemp(prefix="transcribe-cards-"))
            for directory in args.packages:
                manifest = publishable(directory)
                repo = repository(manifest, args.namespace)
                (cards / f"{repo.split('/')[1]}.md").write_text(card(directory, manifest, repo, args.reports))
                files = manifests.files(manifest)
                size = sum(f["bytes"] for f in files) / 2**20
                print(f"{manifest['name']} -> {repo}: {len(files) + 2} files, {size:,.0f} MiB")
            print(f"cards: {cards}")
            return
        from huggingface_hub import HfApi

        api = HfApi()
        for directory in args.packages:
            print(f"{directory.name} …", flush=True)
            published = upload(directory, api, private=args.private, namespace=args.namespace, reports=args.reports)
            update_catalog(args.catalog, published)
            print(f"  {published['repository']} @ {published['revision']}", flush=True)
    else:
        from huggingface_hub import get_token

        entries = read_catalog(args.catalog)["packages"]
        if args.names:
            entries = [e for e in entries if e["name"] in args.names]
        token = None if args.anonymous else (os.environ.get("HF_TOKEN") or get_token())
        out = args.out or Path(tempfile.mkdtemp(prefix="transcribe-check-"))
        for e in entries:
            directory = check(e, out, token)
            print(f"{e['name']}: {len(manifests.files(manifests.read(directory)))} files verified in {directory}")


if __name__ == "__main__":
    main()
