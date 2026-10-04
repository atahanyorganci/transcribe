# Spike: Whisper's prompt in one call

Evidence for [REC-0031](../../docs/decisions/REC-0031-whisper-prompt.md). The decoder
prompts every window token by token: `<|startoftranscript|>`, the language and the task on
multilingual models, three Neural Engine calls of 15.7 ms each on large-v3. The spike exports
a stateless prompt model, as Cohere's (REC-0029), and checks it against the package.

## Files

- `prompt.py`: `<package> <checkpoint> <wav> <out dir>`. Exports `prompt_<samples>.mlmodelc`
  for the window's encoder length: openai-whisper's decoder over the 3 prompt tokens in one
  call, `(tokens [1, 3], cross_k, cross_v [layers, frames, d]) -> (logits [3, vocab], k, v
  [layers, 3, d])`, float16 with the decoder's 6-bit palettes (`package.KMeansPalettes`
  clusters the same weights the same way). Then on the clip, with the package's front end and
  encoder: A, the prompt token by token through the package's decoder (the Python twin); B,
  the prompt model on the encoder's output, its keys and values written into a fresh decoder
  state; then up to `--steps` plain greedy steps from each. Prints the logits' differences,
  the no-speech probability, and whether the greedy tokens agree.

```sh
.venv/bin/python spikes/whisper-prompt/prompt.py models/whisper-large-v3 large-v3 \
    testdata/dictation/7176-88083-0022.wav /tmp/whisper-prompt/large-v3
target/release/examples/calls --units ane --calls 60 models/whisper-large-v3/coreml/decoder.mlmodelc
target/release/examples/calls --units ane --calls 60 /tmp/whisper-prompt/large-v3/prompt_160000.mlmodelc
```

The checkpoint downloads to `~/.cache/whisper` (large-v3 2.9 GB, turbo 1.6 GB).

## Results (2026-10-03)

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. A 9.5 s dictation clip
(LibriSpeech `7176-88083-0022`, the 10 s encoder length), English, with timestamps.

Agreement (maximum difference over the maximum; argmax):

| | large-v3-turbo | large-v3 |
|---|---|---|
| `<|startoftranscript|>` logits | 1.67e-3, same argmax | 4.11e-4, same argmax |
| language-position logits | 6.02e-3, same argmax | 1.14e-3, same argmax |
| first sampled token's logits | 5.49e-3, same argmax | 1.89e-3, same argmax |
| no-speech probability | 0.000000 / 0.000000 | 0.001782 / 0.001782 |
| greedy steps after the prompt, logits | 1.05e-2 over 41 steps | 2.84e-3 over 37 steps |
| greedy tokens | identical (42) | identical (38) |

Time per call (`examples/calls`, zeros, median of 200 / 60, two runs), and cost:

| | large-v3-turbo | large-v3 |
|---|---|---|
| decoder step | 2.801 / 2.802 ms | 15.682 / 15.674 ms |
| prompt model (3 tokens, the 10 s cross keys and values as inputs) | 2.361 / 2.352 ms | 13.670 / 13.680 ms |
| prompt: 3 steps → 1 call | 8.40 → 2.36 ms | 47.0 → 13.7 ms |
| prompt model on disk (6-bit) | 114 MB (decoder 114 MB) | 575 MB (decoder 576 MB) |
| prompt model, Neural Engine memory | 114 MiB | 575 MiB |
| export | 55 s | 153 s |

The prompt model costs less than one decoder step: it has no 256-position self-attention
cache to read. Its weights are the decoder's, stored and loaded again.
