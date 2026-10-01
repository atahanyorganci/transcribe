# Parakeet export

How `transcribe-export parakeet` turns an NVIDIA Parakeet TDT checkpoint into a
[Parakeet TDT package](../../../../docs/spec/parakeet-package.md) and checks it.

## Checkpoints

`tdt-0.6b-v2` (English) and `tdt-0.6b-v3` (25 European languages): the `.nemo` files of
`nvidia/parakeet-tdt-0.6b-v2` / `-v3` on Hugging Face (CC-BY-4.0), downloaded to
`~/.cache/transcribe/parakeet/` on first use. NVIDIA NeMo (`nemo_toolkit[asr]`, the
`parakeet` extra) loads them on the CPU in float32: the model is also the reference
([MODEL-MLX-0002](../decisions/MODEL-MLX-0002-nemo-reference.md)).

## Conversion

`convert` asserts the configuration this implementation covers (dw-striding subsampling by
8, relative-position attention without input scaling or linear biases, untied position
biases, full attention context, batch-norm convolution modules, per-feature normalized
128-bin log-mel features, TDT decoding with a ReLU joint) and maps the state dict as
[parakeet-package.md](../../../../docs/spec/parakeet-package.md) lists. Durations and
`max_symbols` come from the checkpoint's decoding configuration; the vocabulary from its
`tokenizer.vocab`; languages from the model cards.

Precision (`--dtype`, `--bits`, `--group-size`): every tensor except the front end is cast
to the compute dtype; with `--bits`, the encoder's linear layers are quantized (affine).
Package names: `parakeet-<checkpoint>`, plus `-f16`, `-bf16`, `-q8`, `-q4` (quantized
packages imply float16), `-g32`/`-g128`. Graphs are exported for the GPU only.

## Verification

On the GPU graphs (compiled), against NeMo:

| Check | float32 | Other precisions |
|---|---|---|
| Features on JFK (11 s), valid frames | max abs. difference < 2e-3 | same |
| Encoder output (joint projection) on JFK, padded to its bucket | max difference < 1e-3 of the largest value | reported only |
| Greedy decoding of JFK and of the long-form clip (62 s) | tokens, frames, durations and text equal to NeMo's `transcribe` | WER ≤ 10 % against NeMo |

Accuracy of reduced-precision packages is measured with `transcribe-eval`
([evaluation.md](evaluation.md)).

## `reference.json`

The Python decoder's transcripts of the exported GPU graphs: JFK without and with
timestamps; the long-form clip with timestamps, whole and in 30 s chunks, and without
timestamps in 30 s chunks. Each case records the audio, the timestamps flag, the chunk
length, language, text and segments. `transcribe-export references` rewrites the file.
