---
id: REC-0021
status: proposed
provenance:
  - branch feat/streaming (issue #5), 2026-10-02
  - REC-0012 (streaming API), REC-0019 (Nemotron offline), REC-0010 (model set)
  - nvidia/parakeet_realtime_eou_120m-v1 (model card, NeMo checkpoint config); NeMo 3.0.0 voice agent (`streaming_asr.py`)
supersedes: []
superseded-by: []
---

# REC-0021: Stream the cache-aware RNN-T models natively in windows of one attention chunk, and restart the utterance after an end-of-utterance token

## Question

[REC-0012](REC-0012-streaming-api.md) has streaming models implement the stream natively.
Nemotron 3.5 ASR was trained with four lookaheads (80 ms to 1.12 s chunks) and Parakeet
realtime EOU ([REC-0010](REC-0010-model-set.md)'s "Parakeet Flash") with one (160 ms); both
are cache-aware FastConformers with an RNN-T decoder, which
[REC-0019](REC-0019-nemotron-offline.md) runs offline in windows that carry the encoder's
caches. How do they stream: which contexts and window sizes, what the package must add,
what a stream commits, and what to do after Parakeet realtime EOU's `<EOU>`, after which
NeMo's offline transcription emits nothing more?

## Options

- **Window size of a stream:**
  - **A. One attention chunk per window** (1, 4, 7 or 14 frames for Nemotron, 2 for
    Parakeet realtime EOU): a window runs as soon as its chunk's audio is in, and its
    frames are the offline frames with that context.
  - **B. The offline windows (98 frames and up)** with a mask: 7.8 s of delay.
- **Which contexts:** every one the checkpoint was trained with (one function each), or
  only the default.
- **What a native stream commits:** the sentence or utterance segments once their end is
  decided (tokens are never revised), or every token at once (then segments aren't the
  offline transcript's).
- **After an utterance end:**
  - **R0. Nothing:** NeMo's offline behavior; the model emits nothing after its first
    `<EOU>`.
  - **R1. Reset the decoder** (blank label, zero LSTM state).
  - **R2. Restart the utterance at the next chunk:** the decoder and the encoder's caches,
    as NeMo's streaming does (`reset_state` after `<EOU>` or `<EOB>`).
- **Parakeet realtime EOU's weights:** 6-bit palettes (the default), int8, or float16.

## Decision

- **A, one chunk per window, for every trained context.** The package has one encoder and
  front-end function per offline window size and one per stream context
  (`window_<N>_chunk_<C>`; `coreml_version` 2). A stream picks the context whose chunk is
  closest to `StreamOptions::latency` (Nemotron 80, 320 (default, NVIDIA's), 560, 1,120 ms;
  Parakeet realtime EOU 160 ms). Its function loads on first use, so loading a package
  costs no more than before.
- **The encoder takes `cached`** (how many cached attention frames to attend to, 0 to
  `left`) instead of inferring the first window from `lead`: windows smaller than the left
  context leave the cache partly empty, and NeMo masks the empty part. `lead` is the
  slice's mel frames before the audio, which the second window of 1-frame windows also has.
  The prompt input is optional (Parakeet realtime EOU has none).
- **Commit decided segments:** a sentence end commits once the next token starts a word,
  an utterance end at once; the tokens after the last commit are the tentative segment,
  which only grows. A stream's final transcript is the offline transcript with
  timestamps.
- **R2, restart at the next chunk** for `<EOU>` and `<EOB>` (end of a backchannel), offline
  and streamed: decoding stops at the next chunk boundary; the decoder resets; the next
  window starts there with `cached` = 0 (an offline window that went past it is cut, and
  the next re-encodes its frames). The rule depends on the tokens only, so offline and
  streamed tokens stay equal. `<EOU>` sets `end_of_utterance`; neither is text.
- **int8 for Parakeet realtime EOU:** 6-bit palettes keep its words but erase its
  `<EOU>`s ([MODELS-L-0008](../../packages/models/docs/lessons/MODELS-L-0008-palettes-erase-eou.md));
  int8 keeps all of them at 132 MiB. Checkpoints carry their default compression.
- **One architecture, `nemotron-rnnt`,** and one Rust type, `Nemotron`, for both
  checkpoints: the differences (prompt, contexts, utterance ends) are config. NeMo's 80 ms
  mode for Parakeet realtime EOU (chunks of 2 frames shifted by 1) is not offered: it
  overlaps chunks and doesn't equal any offline decoding.

One stream function per trained context is superseded by [REC-0032](REC-0032-one-length.md) (2026-10-05): packages stream at the offline context only (Nemotron 1.12 s), with the window files use; the rest of this decision stands.

## Consequences

- Native streams are checked like offline decoding: the float32 ports' streams equal NeMo
  offline with the same context, token for token (JFK at every context), and
  `reference.json` records stream updates that the Rust tests reproduce.
- A stream commits at sentence ends; Nemotron punctuates sparsely on some speech (two
  sentence ends in the 62 s clip), so text can stay tentative for many seconds. Tentative
  text of a native stream is final, only not yet segmented: apps that act on committed
  text only wait longer than the text delay below.
- The restart makes the packages' transcripts differ from NeMo's offline ones after the
  first utterance end (NeMo stops there); the exporter compares them up to it. NeMo's
  streaming also drops its feature buffer at a restart; here the 9 mel frames before the
  next window stay.
- Exporting Nemotron takes longer: 469 s on an Apple M4 (262 s before), of which 273 s
  convert seven encoder functions and 145 s verify, within
  [REC-0005](REC-0005-test-budget.md)'s 10 minutes. The first stream of each context
  compiles its function (about 12 s once per executable,
  [REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)).

## Evidence

Float32 ports against NeMo 3.0.0 (float32, offline with the same attention context; audio
pushed 1,000 samples at a time): tokens and frames equal for Nemotron at `[56, 0]`,
`[56, 3]`, `[56, 6]` and `[56, 13]` on JFK and the 62 s clip, and for Parakeet realtime
EOU at `[70, 1]` on JFK and on the 62 s clip up to NeMo's first `<EOU>`; offline windows
equal on both.

LibriSpeech-20 WER, packages streamed in 100 ms pushes against NeMo float32 offline with the
stream's context (Apple M4):

| Model | Mode | Package | NeMo |
|---|---|---|---|
| Nemotron 3.5 ASR | offline (`[56, 13]`) | 2.00 % | 2.00 % |
| Nemotron 3.5 ASR | stream 80 ms | 2.60 % | 2.60 % |
| Nemotron 3.5 ASR | stream 320 ms | 2.20 % | 2.60 % |
| Nemotron 3.5 ASR | stream 560 ms | 1.80 % | 2.00 % |
| Nemotron 3.5 ASR | stream 1,120 ms | 2.60 % | 2.00 % |
| Parakeet realtime EOU | offline (`[70, 1]`) | 2.00 % | 2.20 % |
| Parakeet realtime EOU | stream 160 ms | 2.00 % | 2.20 % |

Streams in Rust on the 62 s clip, 100 ms pushes, Apple M4 (`examples/stream`). Text delay:
at each push that adds text, the audio pushed minus the end of the last segment; commit
delay: the audio pushed when a segment commits minus its end. Offline RTF for comparison:
Nemotron 0.0079, Parakeet realtime EOU 0.0047.

| Model | Chunk | Windows | Push p95 | RTF | Text delay median / p95 | Commit delay median |
|---|---|---|---|---|---|---|
| Nemotron 3.5 ASR | 80 ms | 774 | 18.1 ms | 0.110 | −0.02 / 0.02 s | −0.02 s |
| Nemotron 3.5 ASR | 320 ms | 194 | 11.6 ms | 0.032 | 0.08 / 0.22 s | 0.22 s |
| Nemotron 3.5 ASR | 560 ms | 111 | 12.5 ms | 0.020 | 0.14 / 0.34 s | 0.46 s |
| Nemotron 3.5 ASR | 1,120 ms | 56 | 13.6 ms | 0.012 | 0.18 / 0.76 s | 0.98 s |
| Parakeet realtime EOU | 160 ms | 387 | 2.7 ms | 0.016 | 0.04 / 0.10 s | 0.60 s (at `<EOU>`) |

(A frame's audio is complete 64 ms before its token's nominal end, so delays can be
negative. A window's encode costs about the same whatever its size up to 14 frames: the
Neural Engine call dominates.)

Token-for-token equality of streams and offline decoding holds in float32 (the ports). In
float16 on the Neural Engine, windows of 14 and 98 frames round differently: the package's
1.12 s stream and its offline decoding (same attention) differ in 5 of JFK's 44 tokens or
frames, and the 62 s clip's tokens shift after the first difference (404 and 399 tokens).
The tests reproduce each mode's references; streams are compared with offline by WER.

After an utterance end, Parakeet realtime EOU on the 62 s clip (WER against the clip's
transcript):

| After `<EOU>` | WER |
|---|---|
| R0 nothing (NeMo offline) | 74.65 % (the text stops at 14 s) |
| R1 decoder reset (float32 port) | 7.75 % ("after early nightfall", "number ten fresh nelly is waiting on you" lost) |
| R2 restart at the next chunk (float32 port) | 2.11 % |
| R2 (int8 package) | 2.82 % |

Compression of Parakeet realtime EOU: [MODELS-L-0008](../../packages/models/docs/lessons/MODELS-L-0008-palettes-erase-eou.md)
(`<EOU>` frames on the 62 s clip: float32, float16 and int8 176, 300, 370, 630, 773; 6-bit
palettes none). Package sizes: Nemotron 514 MiB (502 MiB before the stream functions),
Parakeet realtime EOU 132 MiB.
