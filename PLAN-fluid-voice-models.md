# Plan: the FluidVoice model set

[FluidVoice](https://github.com/altic-dev/FluidVoice) is an open-source macOS dictation app
(Swift, GPL-3.0). This document records which speech models it supports, how each one is
implemented, and what this repository needs to support the same models.

Sources, read on 2026-10-01:

- FluidVoice `main`: `Sources/Fluid/Persistence/SettingsStore.swift` (`enum SpeechModel`),
  `Sources/Fluid/Services/*Provider.swift`, `ASRService.swift`,
  `ExternalCoreMLModelRegistry.swift`.
- FluidAudio at the revision FluidVoice pins (`altic-dev/FluidAudio@09c23cc`):
  `Sources/FluidAudio/ModelNames.swift`, `ASR/Parakeet/AsrModels.swift`, `ASR/Cohere/*`.

> **License:** FluidVoice is GPL-3.0 from 2026-02-23 (Apache-2.0 before) and this
> repository is Apache-2.0. Use it as a reference for model choice and API design only; do
> not copy code. FluidAudio's and transcribe.cpp's licenses have not been checked.

## 1. FluidVoice's models

There are 16 entries in `SettingsStore.SpeechModel`. `qwen3-asr` is disabled
(`qwenPreviewEnabled = false`; requests are routed to Parakeet v3), and
`nemotron-3.5-streaming-320` is hidden from the model picker. The rest are listed in the
picker. Defaults: **Parakeet TDT v3** on Apple silicon, **Whisper Base** on Intel.

| ID | Display name | Languages | Download | Min. RAM | Platform |
|---|---|---|---|---|---|
| `parakeet-tdt` | Parakeet TDT v3 (Multilingual) | 25 European | 461 MiB | 4 GB | Apple silicon |
| `parakeet-tdt-v2` | Parakeet TDT v2 (English Only) | English | 443 MiB | 4 GB | Apple silicon |
| `parakeet-realtime` | Parakeet Flash (Beta) | English, streaming | 428 MiB | 4 GB | Apple silicon |
| `nemotron-3.5-offline` | Nemotron 3.5 Multilingual | about 40 | 531 MiB | 8 GB | Apple silicon |
| `nemotron-3.5-streaming` | Nemotron Speech 3.5, Ultra Fast Low Latency | about 40, streaming | 668 MiB | 8 GB | Apple silicon |
| `nemotron-3.5-streaming-320` | (hidden; same artifacts as above) | about 40 | 668 MiB | 8 GB | Apple silicon |
| `cohere-transcribe-6bit` | Cohere Transcribe | 14, chosen manually | 1.54 GiB | 8 GB | Apple silicon, macOS 15+ |
| `qwen3-asr` | Qwen3 ASR (Beta), **disabled** | 30 | about 2.0 GiB | 8 GB | Apple silicon, macOS 15+ |
| `apple-speech` | Apple ASR Legacy | System languages | Built in | 2 GB | Any Mac |
| `apple-speech-analyzer` | Apple Speech | en es fr de it ja ko pt zh | Built in | 2 GB | macOS 26+ |
| `whisper-tiny` | Whisper Tiny | 99 | 44 MiB | 2 GB | Any Mac |
| `whisper-base` | Whisper Base | 99 | 81 MiB | 3 GB | Any Mac |
| `whisper-small` | Whisper Small | 99 | 257 MiB | 4 GB | Any Mac |
| `whisper-medium` | Whisper Medium | 99 | 793 MiB | 5 GB | Any Mac |
| `whisper-large-turbo` | Whisper Large Turbo (large-v3-turbo) | 99 | 845 MiB | 6 GB | Apple silicon |
| `whisper-large` | Whisper Large (large-v3) | 99 | 1.55 GiB | 8 GB | Apple silicon |

FluidVoice's own ratings, shown in the app (not measurements): accuracy 0.98 for Cohere and
0.96 for Parakeet TDT v2; speed 1.0 for the Parakeet models and Nemotron streaming. Whisper
Tiny rates 0.9 for speed and 0.4 for accuracy.

## 2. How FluidVoice implements them

### Abstraction

`protocol TranscriptionProvider` (`Services/TranscriptionProvider.swift`). Each model family
has one provider, and `ASRService` picks it from the selected `SpeechModel`. The protocol has:

- `isAvailable`, `isReady`, and `prepare(progressHandler:)` (download, compile, load);
- `transcribe(_ samples: [Float])` taking 16 kHz mono PCM;
- `transcribeStreaming` (fast pass for the live preview) and `transcribeFinal` (best
  quality, e.g. vocabulary rescoring when recording stops);
- `transcribeDictionaryTraining`, `supportsWordTimings` and `transcribeWithWordTimings`;
- `prefersNativeFileTranscription` and whole-file transcription.

### Runtimes

| Models | Provider | Runtime | Artifacts |
|---|---|---|---|
| Parakeet TDT v3 / v2 | `FluidAudioProvider` | FluidAudio `AsrManager` / `AsrModels` on Core ML | `FluidInference/parakeet-tdt-0.6b-v3-coreml`, `…-v2-coreml` on Hugging Face |
| Parakeet Flash | `ParakeetRealtimeProvider` | FluidAudio `StreamingEouAsrManager`, 160 ms chunks | `FluidInference/parakeet-realtime-eou-120m-coreml/160ms` |
| Nemotron 3.5 (all three) | `NemotronProvider` | FluidAudio `NemotronStreamingAsrManager` on Core ML | `BarathwajAnandan/nemotron-3.5-asr-offline-6bit-CoreML` and `…-streaming320-int8-CoreML` |
| Cohere Transcribe | `ExternalCoreMLTranscriptionProvider` | FluidAudio `CohereTranscribeAsrManager` on Core ML | `BarathwajAnandan/cohere-transcribe-03-2026-CoreML-6bit` (from `CohereLabs/cohere-transcribe-03-2026`) |
| Qwen3 ASR (disabled) | routed to `FluidAudioProvider` (Parakeet v3) | FluidAudio still has `Qwen3AsrManager` | `FluidInference/qwen3-asr-0.6b-coreml/{f32,int8}` |
| Apple ASR Legacy | `AppleSpeechProvider` | `SFSpeechRecognizer` with `SFSpeechAudioBufferRecognitionRequest`; `requiresOnDeviceRecognition = false`, so it may use Apple's servers | None |
| Apple Speech | `AppleSpeechAnalyzerProvider` | `SpeechAnalyzer` + `SpeechTranscriber` (Swift-only API, macOS 26) | Downloaded by the OS |
| Whisper (all sizes) | `WhisperProvider` | transcribe.cpp (`altic-dev/transcribe-cpp-swift` 0.1.2, a ggml runtime); Metal on Apple silicon, CPU on Intel | `handy-computer/<model>-gguf` on Hugging Face, `whisper-<size>-Q8_0.gguf` (8-bit). Older installs used whisper.cpp `ggml-*.bin` |

### Per-model details

**Parakeet TDT v2/v3** (NVIDIA FastConformer encoder, token-and-duration transducer):
- Four Core ML models: `Preprocessor` (mel spectrogram, CPU only), `Encoder`, `Decoder`
  (prediction network) and `JointDecision`, with vocabulary `parakeet_vocab.json`.
  FluidAudio's default is `.cpuAndNeuralEngine`, to keep work off the GPU.
- The decoder loop is in Swift (`TdtDecoderV2`/`V3`). Each step the joint network outputs a
  token and how many encoder frames to skip.
- Optional custom-vocabulary boosting on the final pass: a CTC model
  (`parakeet-ctc-110m`) rescores user terms. FluidVoice keeps two managers, a plain one for
  the live preview and a boosted one for the final transcript.

**Parakeet Flash** (`parakeet_realtime_eou_120m-v1`): a streaming transducer with
end-of-utterance detection. Files: `streaming_encoder`, `decoder`, `joint_decision` and
`vocab.json`; `.cpuAndNeuralEngine`; FluidAudio also ships 320 ms and 1280 ms chunk variants.

**Nemotron 3.5:**
- Uses FluidAudio's cache-aware streaming FastConformer RNN-T pipeline. Files:
  `preprocessor`, `encoder`, `decoder`, `joint`, `joint_decision` (`.mlpackage`),
  SentencePiece `tokenizer.model` and `metadata.json`.
- The offline model is 6-bit and the streaming model int8 (320 ms chunks).
- It loads on `.cpuAndNeuralEngine` and falls back to `.cpuAndGPU`. FluidVoice picks chunk
  boundaries itself, searching ±2 s for a quiet point.

**Cohere Transcribe:**
- An encoder-decoder model like Whisper, quantized to 6 bits, split into five Core ML
  packages: `cohere_frontend`, `cohere_encoder`, `cohere_cross_kv_projector`,
  `cohere_decoder_fullseq_masked` (prompt) and `cohere_decoder_cached` (per token).
- A `coreml_manifest.json` defines the audio window and its overlap. Long audio is chunked
  and the chunks merged (`CohereAudioChunkPlanner`, `CohereChunkMerge`).
- The language is selected through prompt tokens. Compute setting `.aneSmall`.

**Qwen3-ASR 0.6B** (disabled): an audio encoder plus the Qwen3 language model. Files:
`qwen3_asr_audio_encoder_v2`, embeddings, `decoder_prefill`/`decoder_stack`/`lm_head` and a
stateful decoder.

**Whisper:**
- GGUF Q8_0 weights with ggml kernels (Metal). On Apple silicon it refuses to run unless
  the Metal backend loaded.
- The language comes from settings or is detected.
- Large and large-turbo are hidden on Intel.

### Why it is fast

Parakeet and Nemotron are transducers: one encoder pass, then a tiny joint network per
emitted token. There is no large autoregressive decoder, which is where Whisper spends most
of its time (see `docs/benchmarks/2026-10-01-whisper-export-routes.md`). Everything except
Whisper and Apple Speech runs as quantized Core ML on the Neural Engine.

## 3. What we have

- `transcribe-core`: `Transcriber` trait for offline, whole-buffer transcription only.
- `transcribe-mlx`: safe MLX bindings, `.mlxfn` import, MLX thread runtime.
- `transcribe-model-darwin`: Whisper on MLX (fp32 exports; greedy decoding; no timestamps;
  30 s windows). Tested with `tiny.en` and `tiny`.
- Model packages (format 2, [`docs/model-format.md`](docs/model-format.md)):
  - a manifest with sizes and SHA-256, and separate config, vocabulary, weights
    (safetensors, sharded) and per-MLX-version, per-device graphs;
  - graphs take the weights as keyword arguments, so they hold no tensors;
  - Rust side: `package::Package` (open, verify, load); Python side:
    `transcribe_model_mlx.package` (`packages/model-mlx`).

## 4. What supporting this set requires

### 4.1 Model families

Decoding strategy decides most of the work. Models in the same family share a decode loop.

| Family | Models | Status | New work |
|---|---|---|---|
| Encoder-decoder (autoregressive) | Whisper, Cohere Transcribe, Qwen3-ASR | Whisper done | Generalise the Whisper loop: prompt builder, stop rules, cache layout per model |
| Transducer (TDT / RNN-T) | Parakeet TDT v2/v3, Parakeet Flash, Nemotron | Missing | Encoder + prediction-net + joint graphs; TDT/RNN-T greedy loop; streaming encoder cache |
| CTC | Parakeet CTC (vocabulary boosting) | Missing | One graph, argmax and collapse; keyword rescoring later |
| OS speech | Apple Speech | Missing | `SFSpeechRecognizer` through objc2, or a Swift shim for `SpeechAnalyzer` |

### 4.2 Per family

1. **Exporter** (`packages/model-mlx`: `models/<arch>.py` + `export/<arch>.py`) that builds
   the model in MLX Python and writes a model package, verified token for token (or by word
   error rate) against the reference implementation:
   - Parakeet: start from `senstella/parakeet-mlx`; reference NVIDIA NeMo.
   - Nemotron: NeMo; no MLX port is known, so port it or use Core ML (4.4).
   - Cohere, Qwen3-ASR: Hugging Face transformers; port to MLX or use Core ML.
2. **Front end in the graph**, as Whisper does now: mel bins (80/128), NeMo normalisation,
   windowing.
3. **Tokenizer, decode side:** tiktoken (done), SentencePiece (Parakeet, Nemotron),
   byte-level BPE (Qwen). Decoding is a table lookup plus byte merging.
4. **Variable-length input:** shape buckets (e.g. 10/30/60 s) or shapeless export; Whisper
   stays fixed at 30 s.
5. **Reference fixtures and tests**, like `reference.json`.

### 4.3 Shared infrastructure

- **Model format:** done (format 2, `docs/model-format.md`). The manifest has `architecture`,
  `vocabulary.kind`, graph sets, and `weights.quantization`. Still to add, as optional
  manifest fields, are capabilities for a model picker (streaming, timestamps, translate,
  languages).
- **Loader:** `load(dir) -> Box<dyn DynTranscriber>` that dispatches on `architecture`.
  `Transcriber` has an associated `Error`, so `transcribe-core` needs an object-safe wrapper
  with a common error type.
- **Streaming API** in `transcribe-core`: a session that accepts audio chunks and returns
  partial and final text, with end-of-utterance events. Needed for dictation, Parakeet
  Flash and Nemotron streaming. This is the largest gap in the current trait.
- **Quantization:**
  - MLX supports 4/8-bit weights at export time. The manifest already describes them
    (`weights.quantization`); the exporter does not write them yet.
  - Weights are stored once per package. fp32 weights are 145 MB for tiny, and would be
    about 6 GB for large-v3 (3 shards) and 3.2 GB for large-v3-turbo. Graphs are a few
    hundred KiB per device.
- **Model management:** a catalog of manifest URLs, downloads with progress, unloading.
  Sizes, SHA-256 and MLX-version selection are in the package format.
- **Evaluation:** word error rate and real-time factor on LibriSpeech test-clean plus local
  recordings, run for every model and quantization.
- **Licenses per model:** Whisper MIT; Parakeet CC-BY-4.0 (requires attribution). Nemotron,
  Cohere Transcribe and Qwen3-ASR are unverified.

### 4.4 MLX or Core ML

FluidVoice runs everything except Whisper on Core ML and the Neural Engine. In our Whisper
study:

| Route | Encoder | Decoder step |
|---|---|---|
| Core ML | 6.8 ms (best) | 2.54 ms |
| MLX | 8.0 ms | 1.38 ms (best) |

Transducers spend almost all their time in the encoder, so Core ML could be the better route
for Parakeet and Nemotron, and the Neural Engine also uses less power. Plan: implement
Parakeet on MLX first (an MLX port exists, and it reuses our tooling). Then benchmark one
Core ML export against it before committing to a `transcribe-coreml` crate. Core ML
bindings are cheap to add: `objc2-core-ml` worked in the export-route study.

### 4.5 All Whisper sizes

Detailed plan, including quantization and timestamps: [`PLAN-whisper-parity.md`](PLAN-whisper-parity.md).

- **What already works:** the exporter reads every size-dependent value from the
  checkpoint (`dims`, `n_mels` 80/128, `num_languages`, special tokens). The Rust side reads
  them from `config.json`. Large-v3's extra language (`yue`) and token shift come from the
  tokenizer, and turbo's 4 decoder layers from `dims`. The shared code should therefore
  handle `base`…`large-v3-turbo`, but this is **unverified**. Exporting `base.en` and
  `large-v3-turbo` was attempted and blocked: `openaipublic.azureedge.net` did not resolve.
- **Remaining work:**
  1. Export and test every size: `tiny`/`base`/`small`/`medium` (+ `.en`), `large-v1/v2/v3`,
     `large-v3-turbo`. Fall back to `openaipublic.blob.core.windows.net` or Hugging Face
     checkpoints if the CDN stays unavailable.
  2. fp16 and 8-bit weights. Verify the transcript (an exact token match may not hold) and
     measure word error rate.
  3. Check memory and export time for large-v3 (1.55B parameters) on 36 GB; export one
     device at a time.
  4. Better long-audio handling:
     - timestamp tokens, so windows are cut at segment ends instead of fixed 30 s
       boundaries;
     - prompt conditioning on the previous window;
     - a no-speech probability check;
     - optional temperature fallback and beam search.

## 5. Phases

1. **Foundation:** model format 2 (done), loader with `DynTranscriber`, word-error-rate
   harness.
2. **Whisper complete:** every size; fp16/int8; timestamps and conditioned long-form decoding.
3. **Parakeet TDT v2/v3 on MLX:** transducer loop, SentencePiece, shape buckets. Compare
   with `parakeet-mlx` and NeMo.
4. **Streaming API**, then Parakeet Flash (end of utterance) and Nemotron streaming.
5. **Core ML route evaluation:** Parakeet encoder on the Neural Engine vs MLX; decide on a
   `transcribe-coreml` crate.
6. **Cohere Transcribe and Nemotron offline** (MLX port or Core ML, depending on phase 5).
7. **Apple Speech** as the no-download fallback (`SFSpeechRecognizer`, then `SpeechAnalyzer`).
8. **Optional:** CTC vocabulary boosting, Qwen3-ASR, Intel support (CPU-only route;
   MLX does not support Intel).
