# `transcribe-models` - Speech models for transcribe: ports, export and evaluation

The Python side of the repository: PyTorch ports of the speech models, converted with
coremltools and written as [model packages](../../../docs/spec/model-package.md) that
`transcribe-model-darwin` runs from Rust on Core ML; their verification against the
reference implementations (openai-whisper, NVIDIA NeMo); the Python twins of the Rust
decoders; and evaluation by word error rate and energy. It is a member of the repository's
uv workspace.

## API

- **`transcribe_models.manifest`:** `read(dir)`, a package's manifest; formats other than
  `FORMAT` (3) raise `ValueError` ([model-package.md](../../../docs/spec/model-package.md)).
  `files(manifest)`, every file entry (config, vocabulary, models, notices);
  `verify(dir)`, the manifest after checking every file's path, size and SHA-256 (as
  `Package::verify`); `sha256(path)`. Imports no coremltools.
- **`transcribe_models.package`:** writing and running packages.
  - `write(out, name=, architecture=, terms=, source=, config=, vocabulary=, models=)`:
    compiles each `Model(name, package, compute_units, functions, compression)`
    (`.mlpackage`) into a format 3 package, writes the license text and `NOTICE` of
    `Terms(license, text, attribution)` (`notice`), records the exporter (`exporter()`:
    version and commit) and returns its manifest. License texts are in `LICENSES`
    (`transcribe_models/licenses/`, copied from their publishers).
  - `save_multifunction(packages, out)`: one multifunction model from single-function
    ones, shared weights stored once.
  - `compress(package, out, compression, palettes)` with `COMPRESSION` (`pal6`, `int8`,
    `fp16`) and `KMeansPalettes` (k-means cached across the functions of a model).
  - `load(dir, name, function, compute_units)`: a `Runner` whose `predict` keeps every
    input alive and copies the outputs ([MODELS-L-0002](lessons/MODELS-L-0002-coremltools-inputs.md));
    `size(manifest)`, the bytes of a package's models and weights files; `Weights`, a weights
    file the runtime reads itself (the manifest's `weights`).
- **`transcribe_models.native_decoder`:** the transducers' int8 decoder step
  ([native-decoder.md](../../../docs/spec/native-decoder.md)): `write_decoder` (the
  exporters' weights file), `Decoder` (the twins' step, bit for bit the Rust decoder's).
- **`transcribe_models.whisper`, `transcribe_models.parakeet`, `transcribe_models.nemotron`,
  `transcribe_models.cohere`:** per architecture, the PyTorch modules converted,
  `export(name, root, compression)`, `write_references(out)`, and `Whisper(dir,
  short_windows=True)` / `Parakeet(dir)` / `Nemotron(dir)` / `Cohere(dir)`: the Python twins
  of the Rust decoders on the package's Core ML models ([export.md](spec/export.md));
  `Nemotron(dir).stream(language, latency)` is the twin of a Rust stream (`push`, `finish`).
  `nemotron.TorchNemotron` and `cohere.TorchCohere` run the same decoding with the float32
  ports, to check them against the references.
- **`transcribe_models.decode.whisper`, `transcribe_models.decode.parakeet`,
  `transcribe_models.decode.nemotron`, `transcribe_models.decode.cohere`:** decoding on the
  host, shared by the twins and specified by
  [whisper-decoding.md](../../model-darwin/docs/spec/whisper-decoding.md),
  [parakeet-decoding.md](../../model-darwin/docs/spec/parakeet-decoding.md),
  [nemotron-decoding.md](../../model-darwin/docs/spec/nemotron-decoding.md) and
  [cohere-decoding.md](../../model-darwin/docs/spec/cohere-decoding.md): windows,
  prompts, the sampler (`sample`, `SamplerState`) and segments; chunks at quiet points
  (`chunks`, `quietest`), the greedy TDT loop, words and token times; the encoder window
  plans (`Planner`, `windows`, `subsampled`), the block RNN-T loop with its restarts after
  utterance ends (`Greedy`), language tags, segments and streams (`Stream`); Cohere's chunks
  (`chunks`), prompt and greedy loop, and its vocabulary (byte fallback, special tokens). A
  subclass supplies the model calls (`encode` and `step`, or `encode_window` and `block`).
- **`transcribe_models.reference`:** the test audio (`reference_audio`, `read_wav`,
  `REFERENCE_AUDIO`, `LONG_AUDIO`), the export gate (`SANITY_WER`), and per architecture
  the reference implementation and checkpoint: `reference.whisper` (`load`,
  `decoding_config`), `reference.parakeet` (`load`, `CHECKPOINTS`, `LANGUAGES`, `Dims`,
  `dims_of`, `vocabulary_file`, `punctuation`, `nemo_hypothesis`), `reference.nemotron`
  (the same for the cache-aware checkpoints, `CHECKPOINTS` of `Checkpoint`s with their
  package, license and its text and attribution, attention contexts, languages and default
  compression; plus `load(name, right)`, `set_context`, `prompts`, `nemo_language`,
  `language_tags`, `eou_token`), `reference.cohere` (transformers: `load`, `generate`, `REPO`, `Dims`,
  `dims_of`, `prompts`, `pieces`, `vocabulary_file`, `mel_filters`). After NeMo's
  `transcribe`, the model is put back in eval mode
  ([MODELS-L-0005](lessons/MODELS-L-0005-nemo-transcribe-train.md)).
- **`transcribe_models.eval`:** datasets, WER and runners
  ([evaluation.md](spec/evaluation.md)).
- **`transcribe_models.publish`:** publishing on Hugging Face
  ([REC-0022](../../../docs/decisions/REC-0022-hugging-face.md)): `repository(manifest,
  namespace)` (`<namespace>/<source model>-<6bit|int8|fp16>-coreml`, from `BASE_MODELS`
  and `LABELS`), `publishable(dir)`, `card(dir, manifest, repo, reports)`, `upload(dir, api,
  private=)` (the package's catalog model and variant), and the catalog
  ([catalog.md](../../../docs/spec/catalog.md), format 2,
  [REC-0025](../../../docs/decisions/REC-0025-catalog-repository.md)): `model_id(name)`,
  `capabilities(manifest, config)`, `catalog_model(dir, manifest)`, `catalog_variant(dir,
  manifest, repo, revision)`, `merge(catalog, model, variant)`, `catalog_card(catalog,
  repo)`, `release(api, published, namespace=, fetch=, dry_run=)` (one verified commit of
  the catalog repository), `check(variant, out, token)`.
- **`transcribe_models.paths`:** `repo_root()` (the directory whose `pyproject.toml`
  declares the uv workspace), `models_dir()`.

Exported packages go to `<repo>/models/` and test audio to `<repo>/testdata/`, both
gitignored and shared with the Rust tests ([REC-0003](../../../docs/decisions/REC-0003-repo-layout.md)).

## Application

All four are console scripts installed by `uv sync` and run from anywhere in the
repository. Every run is sized to finish within 10 minutes on the development machine
([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)).

### `transcribe-export`

- `transcribe-export whisper <checkpoint>... [--compression pal6|int8|fp16] [--out DIR]`:
  OpenAI checkpoints (`tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`,
  `medium.en`, `large-v3-turbo`, `large-v3`) → `models/whisper-<checkpoint><suffix>`.
- `transcribe-export parakeet <checkpoint>... [--compression …] [--out DIR]`: NVIDIA
  Parakeet TDT (`tdt-0.6b-v2`, `tdt-0.6b-v3`) → `models/parakeet-<checkpoint><suffix>`.
- `transcribe-export nemotron <checkpoint>... [--compression …] [--out DIR]`: NVIDIA's
  cache-aware RNN-T checkpoints, offline and streamed: `3.5-asr-0.6b` (Nemotron 3.5 ASR) →
  `models/nemotron-3.5-asr-0.6b<suffix>`, `realtime-eou-120m` (Parakeet realtime EOU) →
  `models/parakeet-realtime-eou-120m<suffix>`.
- `transcribe-export cohere transcribe-03-2026 [--compression …] [--out DIR]`: Cohere
  Transcribe → `models/cohere-transcribe-03-2026<suffix>` (gated checkpoint: `hf auth
  login` and the accepted terms; transformers ≥ 5.4).
- Each export converts the checkpoint, checks it against the reference and writes
  `reference.json` ([export.md](spec/export.md)). `--compression`: 6-bit palettes by
  default (int8 for Parakeet realtime EOU, whose end-of-utterance detection palettes
  erase: [MODELS-L-0008](lessons/MODELS-L-0008-palettes-erase-eou.md)); other compressions
  add a suffix (`-pal6`, `-int8`, `-fp16`) and are not covered by the tests.
- `transcribe-export references <package>...`: rewrites `reference.json` from a package's
  models, without the checkpoint.
- Dependencies: coremltools 9.0 and PyTorch; the `whisper` extra (openai-whisper) and the
  `parakeet` extra (NVIDIA NeMo, [MODELS-0002](decisions/MODELS-0002-nemo-reference.md);
  Parakeet and Nemotron) for checkpoints, tokenizer assets and the references.

### `transcribe-eval`

`transcribe-eval <package>... [--set librispeech-20|librispeech-long|fleurs-de|fleurs-es|fleurs-fr|fleurs-ja]
[--language CODE|auto] [--timestamps] [--short-windows] [--latency SECONDS] [--reference]
[--reference-device D] [--baseline NAME] [--limit N] [--reports DIR]`: WER (CER for ja, zh and ko), error counts,
real-time factor and tokens per second for each package, and differences against a
baseline run with a 95 % interval; `--reference` runs openai-whisper, NeMo or transformers
([evaluation.md](spec/evaluation.md), [MODELS-0001](decisions/MODELS-0001-eval-method.md)). Dependencies: the `eval` extra
(jiwer, soundfile, openai-whisper); datasets download to `testdata/` on first use.

### `transcribe-power`

`transcribe-power <package>... [--audio a.wav,b.wav] [--loop SECONDS] [--samples N]`:
energy per transcription. Measures idle power, then for each clip and package runs the Rust
`bench --loop` (a release build of the example) and samples CPU, GPU and Neural Engine
power with `powermetrics` (passwordless `sudo`) once it has warmed up; prints ms per
transcription, mean power per unit, joules per transcription, in total and above idle.
A directory of clips is transcribed in turn; `--no-boost` turns off the busy CPU core
(DARWIN-0003) and `--bench PATH` measures another build's `bench`.

### `transcribe-trace`

`transcribe-trace <package> [--audio CLIP|DIR] [--loop SECONDS] [--skip SECONDS] [--boost]
[--keep PATH]`: where Core ML's time goes inside predictions. Records the Rust `bench --loop`
with Instruments (`xctrace`, the "Core AI" template), then prints from the trace the Neural
Engine's hardware time per prediction of every compiled program (`ane-hw-intervals`) and
the CPU's hottest frames, leaf and anywhere in the stack (`time-profile`), after `--skip`
seconds of loading. The busy CPU core is off unless `--boost` (it would fill the CPU
samples). Needs Xcode's command-line tools.

### `transcribe-publish`

Publishes packages on Hugging Face, one repository per package
([REC-0022](../../../docs/decisions/REC-0022-hugging-face.md)), and releases them in the
catalog repository `yorganci/transcribe-catalog` (a dataset; [catalog.md](../../../docs/spec/catalog.md),
[REC-0025](../../../docs/decisions/REC-0025-catalog-repository.md)) that every reader
downloads from; this repository's `catalog.json` is the released catalog's snapshot.

- `transcribe-publish upload <package>... [--private] [--dry-run] [--no-release]
  [--namespace yorganci] [--reports testdata/eval] [--catalog catalog.json]`: publishes only verified packages
  with `LICENSE` and `NOTICE`, exported at a clean commit. One commit per repository with
  exactly the files the manifest lists, `manifest.json` and a model card (`README.md`:
  license, source model, languages, models, usage, the `transcribe-eval` reports newer than
  the package, the notice); files the package doesn't have are deleted, and nothing is
  committed when the repository already holds the package. The visibility follows
  `--private`. Public uploads are then released (below) unless `--no-release`. `--dry-run`
  checks the packages and writes their cards to a temporary directory.
- `transcribe-publish release <package>... [--dry-run] [--namespace yorganci] [--catalog
  catalog.json]`: releases packages already uploaded, pinned to their repositories' current
  commits. A release reads the catalog repository's `catalog.json`, adds or replaces the
  packages' variants (and their models' capabilities), verifies each variant (its repository
  public, its manifest downloaded anonymously from its `url` matching), and commits
  `catalog.json` and the card in one commit against the commit it read (`parent_commit`),
  so a concurrent release fails; nothing is committed when nothing changed. The snapshot is
  rewritten to the released catalog. `--dry-run` verifies without committing.
- `transcribe-publish check [<model>...] [--remote] [--out DIR] [--anonymous] [--catalog
  catalog.json]`: downloads catalog variants (of the snapshot, or the catalog repository
  with `--remote`) over plain HTTPS as an app would (the manifest checked against the
  catalog, every file to a temporary name, checked, renamed) and verifies them; the token
  (`hf auth login`) goes to the Hub only, not to its CDN.
- Dependencies: the `publish` extra (huggingface_hub) and a token with write access to the
  namespace's repositories (models and the catalog's dataset).

### Tests

`uv run pytest` (from the repository root): the package writer, loader and compression on
tiny Core ML models, the host sampler against openai-whisper's logit filters, the host
greedy TDT and block RNN-T loops against NeMo's label looping, Nemotron's window plans
(offline and streamed, any push sizes) against NeMo's encoded length, streams against
offline decoding (the same tokens, commits never revised, restarts after utterance ends),
prompts, language tags and utterance ends, Cohere's chunks, vocabulary and
greedy loop, the splitting, chunking and timestamp rules,
WER and normalization, the publisher offline (repository names, the checks before
publishing, every exporter's license terms, cards, uploads against a fake Hub, catalog
models, variants, merges and releases (verification, no-op releases, concurrent releases),
downloads and redirects), and an evaluation smoke test when `whisper-tiny.en` and
LibriSpeech are present.
