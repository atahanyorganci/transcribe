---
id: REC-0010
status: proposed
provenance:
  - PLAN-fluid-voice-models.md (deleted in this branch; at commit 4c2e49b)
  - FluidVoice main, read on 2026-10-01 (sources listed in the evidence)
supersedes: []
superseded-by: []
---

# REC-0010: Target FluidVoice's model set

## Question

The repository started with Whisper. Which speech models should it support? FluidVoice, an
open-source macOS dictation app, is a working reference for which models a dictation
product on Apple silicon needs, how fast they are and how they run.

## Options

- **Whisper only,** every size.
- **FluidVoice's set:** six Whisper sizes, Parakeet TDT v2/v3, Parakeet Flash (streaming),
  Nemotron 3.5 (offline and streaming), Cohere Transcribe, and Apple's speech APIs.
- **A larger set:** also Qwen3-ASR (disabled in FluidVoice), Whisper large-v1/v2, CTC models
  for vocabulary boosting, Intel support.

## Decision

FluidVoice's enabled set, in this order of model families:

1. **Encoder-decoder:** Whisper `tiny`, `base`, `small`, `medium`, `large-v3-turbo`,
   `large-v3` (done: [REC-0006](REC-0006-quantization.md) and the Whisper specs); then Cohere
   Transcribe.
2. **Transducers:** Parakeet TDT v2/v3, then Parakeet Flash and Nemotron streaming (needs
   [REC-0012](REC-0012-streaming-api.md)), Nemotron offline.
3. **OS speech:** Apple Speech (`SFSpeechRecognizer`, then `SpeechAnalyzer`) as the
   no-download fallback.

Optional, not targeted: Qwen3-ASR, CTC vocabulary boosting, Whisper large-v1/v2, Intel
(MLX has no Intel backend).

## Consequences

- New decode loops (transducer greedy loop, streaming encoder cache), tokenizers
  (SentencePiece, byte-level BPE) and a streaming API in `transcribe-core`.
- The runtime for transducers was open: MLX or Core ML on the Neural Engine
  ([REC-0011](REC-0011-coreml-route.md)). Settled by [REC-0017](REC-0017-coreml-only.md):
  Core ML for every model.
- An object-safe loader that picks the implementation from a package's `architecture`
  (done as `AnyModel`).
- Licenses per model: Whisper MIT; Parakeet CC-BY-4.0 (attribution required); Nemotron,
  Cohere Transcribe and Qwen3-ASR unverified. FluidVoice is GPL-3.0 since 2026-02-23 and
  this repository is Apache-2.0: FluidVoice is a reference for model choice and API design
  only, and its code is not copied.
- Work items are GitHub issues: loader [#1](https://github.com/atahanyorganci/transcribe/issues/1), model management [#2](https://github.com/atahanyorganci/transcribe/issues/2),
  manifest capabilities [#3](https://github.com/atahanyorganci/transcribe/issues/3), Parakeet [#4](https://github.com/atahanyorganci/transcribe/issues/4), streaming models
  [#5](https://github.com/atahanyorganci/transcribe/issues/5), Cohere and Nemotron [#6](https://github.com/atahanyorganci/transcribe/issues/6), Apple Speech [#7](https://github.com/atahanyorganci/transcribe/issues/7). Each
  family's runtime choice is a decision when it is made.

## Evidence

FluidVoice's models and how it runs them, as read from its source on 2026-10-01. Ratings
and sizes are FluidVoice's, not our measurements.

Sources, read on 2026-10-01:

- FluidVoice `main`: `Sources/Fluid/Persistence/SettingsStore.swift` (`enum SpeechModel`),
  `Sources/Fluid/Services/*Provider.swift`, `ASRService.swift`,
  `ExternalCoreMLModelRegistry.swift`.
- FluidAudio at the revision FluidVoice pins (`altic-dev/FluidAudio@09c23cc`):
  `Sources/FluidAudio/ModelNames.swift`, `ASR/Parakeet/AsrModels.swift`, `ASR/Cohere/*`.

> **License:** FluidVoice is GPL-3.0 from 2026-02-23 (Apache-2.0 before) and this
> repository is Apache-2.0. Use it as a reference for model choice and API design only; do
> not copy code. FluidAudio's and transcribe.cpp's licenses have not been checked.

### 1. FluidVoice's models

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

### 2. How FluidVoice implements them

#### Abstraction

`protocol TranscriptionProvider` (`Services/TranscriptionProvider.swift`). Each model family
has one provider, and `ASRService` picks it from the selected `SpeechModel`. The protocol has:

- `isAvailable`, `isReady`, and `prepare(progressHandler:)` (download, compile, load);
- `transcribe(_ samples: [Float])` taking 16 kHz mono PCM;
- `transcribeStreaming` (fast pass for the live preview) and `transcribeFinal` (best
  quality, e.g. vocabulary rescoring when recording stops);
- `transcribeDictionaryTraining`, `supportsWordTimings` and `transcribeWithWordTimings`;
- `prefersNativeFileTranscription` and whole-file transcription.

#### Runtimes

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

#### Per-model details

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

#### Why it is fast

Parakeet and Nemotron are transducers: one encoder pass, then a tiny joint network per
emitted token. There is no large autoregressive decoder, which is where Whisper spends most
of its time ([REC-0001](REC-0001-mlx-route.md)). Everything except
Whisper and Apple Speech runs as quantized Core ML on the Neural Engine.

### Model families

Decoding strategy decides most of the work; models in the same family share a decode loop.

| Family | Models | New work |
|---|---|---|
| Encoder-decoder (autoregressive) | Whisper, Cohere Transcribe, Qwen3-ASR | Generalize the Whisper loop: prompt builder, stop rules, cache layout per model |
| Transducer (TDT / RNN-T) | Parakeet TDT v2/v3, Parakeet Flash, Nemotron | Encoder, prediction-net and joint graphs; TDT/RNN-T greedy loop; streaming encoder cache |
| CTC | Parakeet CTC (vocabulary boosting) | One graph, argmax and collapse; keyword rescoring |
| OS speech | Apple Speech | `SFSpeechRecognizer` through objc2, or a Swift shim for `SpeechAnalyzer` |

### Implemented

- 2026-10-01: Parakeet TDT 0.6B v2 and v3 on MLX, GPU only
  ([REC-0013](REC-0013-parakeet-graphs.md), [REC-0014](REC-0014-parakeet-precisions.md)).
  On an Apple M4 the 8-bit v3 package (656 MiB) transcribes 11 s in 0.12 s and 62 s in
  0.74 s, against 0.57 s and 2.41 s for Whisper large-v3-turbo-q8; FluidVoice's Core ML v3
  is 461 MiB.
- 2026-10-02: Core ML is the only runtime ([REC-0017](REC-0017-coreml-only.md)): Whisper
  `tiny.en`, `base(.en)`, `small(.en)`, `medium(.en)`, `large-v3-turbo` and `large-v3`, and
  Parakeet TDT 0.6B v2 and v3, as Core ML packages with 6-bit weights, mostly on the Neural
  Engine. Whisper `tiny` (multilingual) is not exported: at 6 bits it failed the coverage
  gate. On an Apple M4 the v3 package (475 MiB) transcribes 11 s in 46 ms and 62 s in
  0.45 s, against 0.36 s and 1.84 s for Whisper large-v3-turbo (583 MiB).
- 2026-10-02: Nemotron 3.5 ASR offline ([REC-0019](REC-0019-nemotron-offline.md)): a
  cache-carrying windowed encoder on the Neural Engine and block greedy RNN-T decoding,
  502 MiB, 28 languages ready for transcription with detection. On an Apple M4 it
  transcribes 11 s in 64 ms and 62 s in 0.49 s, within 0–2 pp of NeMo's float32 WER.
- 2026-10-02: Cohere Transcribe ([REC-0020](REC-0020-cohere-transcribe.md)): the 2B encoder
  in four segment models and a stateful decoder, all on the Neural Engine, 1,490 MiB,
  14 languages (English when none is given). On an Apple M4 it transcribes at RTF 0.024–0.027
  with transformers' WER (LibriSpeech-20 0.80 %).
- 2026-10-02: Nemotron streaming and Parakeet Flash (Parakeet realtime EOU,
  `parakeet-realtime-eou-120m`, int8, 132 MiB) stream natively
  ([REC-0021](REC-0021-cache-aware-streams.md)) in chunks of 80 ms to 1.12 s and 160 ms;
  their tokens equal NeMo's with the same attention context. On an Apple M4 a 320 ms
  Nemotron stream runs at RTF 0.032 with text 0.08 s behind the audio (median), and
  Parakeet realtime EOU at RTF 0.016, committing each utterance at its `<EOU>` (0.6 s after
  its last word, median). The other models stream by re-transcription
  ([REC-0012](REC-0012-streaming-api.md)).
