# Native transducer decoder (`transducer-int8` weights)

The decoder step of Parakeet TDT ([parakeet-package.md](parakeet-package.md)), Nemotron and
Parakeet realtime EOU ([nemotron-package.md](nemotron-package.md)) packages of
`coreml_version` 3: the weights file the exporter writes (`transcribe_models.native_decoder`)
and the step both runtimes compute from it (`transcribe_model_darwin`'s `native_decoder`,
and the same Python module for the twin), to the bit, so the Python twin's
`reference.json` holds the Rust decoder token for token. Why the step runs natively in int8:
[REC-0030](../decisions/REC-0030-native-decoder.md).

## File

`weights.decoder` in the manifest, kind `transducer-int8`, by convention
`weights/decoder.safetensors`: a [safetensors](https://github.com/huggingface/safetensors)
file (an 8-byte little-endian header length, a JSON header with each tensor's `dtype`,
`shape` and `data_offsets`, then the data, little-endian):

| Tensor | dtype | shape | Meaning |
|---|---|---|---|
| `embed.q`, `embed.scale` | I8, F32 | `[labels, H]`, `[labels]` | the prediction network's embedding, labels = vocabulary and blank (NeMo's blank row is zero) |
| `lstm.<l>.ih.q`, `lstm.<l>.ih.scale` | I8, F32 | `[4H, H]`, `[4H]` | LSTM layer l's input weights (gates i, f, g, o) |
| `lstm.<l>.hh.q`, `lstm.<l>.hh.scale` | I8, F32 | `[4H, H]`, `[4H]` | its recurrent weights |
| `lstm.<l>.bias` | F32 | `[4H]` | `b_ih + b_hh` |
| `pred.q`, `pred.scale`, `pred.bias` | I8, F32, F32 | `[J, H]`, `[J]`, `[J]` | the joint's prediction projection (`joint.pred`) |
| `joint.q`, `joint.scale`, `joint.bias` | I8, F32, F32 | `[O, J]`, `[O]`, `[O]` | the joint's output layer (`joint.joint_net.2`); O = labels (+ TDT durations) |
| `joint.exact` | F32 | `[E, J]` | the output layer's last E rows in float32 (TDT: the E = `num_durations` duration rows; RNN-T: E = 0) |

Layers `l` count from 0 while `lstm.<l>.bias` exists. H and J are multiples of 16. A matrix
`X` is `X.q` (int8, row-major) with one scale per row, `X.scale`: the exporter quantizes
NeMo's float32 rows symmetrically, `s = max |w| / 127` (1 for a zero row), `q = rint(w / s)`
clamped to ±127.

## Step

All arithmetic is IEEE float32 with round-to-nearest-even, each operation rounded in the
order written (no fused multiply-add), except the integer sums, which are exact.

- **quantize(x)** (a vector): `m = max |x_i|`; `s = m / 127` (1 if m = 0); `q_i =
  clamp(rint(x_i / s), -127, 127)` (ties to even). Returns `(q, s)`.
- **apply(X, (q, s))**: `y_r = (f32(Σ_c X.q[r, c] q_c) X.scale[r]) s`, the sum exact in
  integers, converted to float32 once.
- **exp(x)**: `x = clamp(x, -87, 88)`; `k = rint(x LOG2E)`; `r = (x - k LN2_HI) - k LN2_LO`;
  `p = P0`, then `p = p r + P_i` for i = 1…6; result `p · 2^k` (exact). Constants by their
  float32 bits: LOG2E `0x3FB8AA3B`, LN2_HI `0x3F318000`, LN2_LO `0xB95E8083`, P0…P6
  `0x3AB60B61` (1/720), `0x3C088889` (1/120), `0x3D2AAAAB` (1/24), `0x3E2AAAAB` (1/6),
  `0x3F000000` (1/2), `0x3F800000`, `0x3F800000`. **σ(x)** = `1 / (1 + exp(-x))`;
  **tanh(x)** = `2 σ(2x) - 1`.
- **predict(label, (h, c))**, the prediction network: the input is `(embed.q[label],
  embed.scale[label])` (not re-quantized). For each layer l: `(hq, hs) = quantize(h_l)`;
  `gates = bias_l + apply(ih_l, input)`, then `gates = gates + apply(hh_l, (hq, hs))`; with
  `i, f, g, o` the four H-wide slices, `c'_l = σ(f) c_l + σ(i) tanh(g)` and `h'_l = σ(o)
  tanh(c'_l)`; the next layer's input is `quantize(h'_l)`. Then `g = pred.bias +
  apply(pred, quantize(h'_last))`. Returns `g` and `(h', c')`.
- **joint(frame, g)**: `z = max(frame + g, 0)`; `logits = joint.bias + apply(joint,
  quantize(z))`; then each of the last E rows is replaced, `logits[O - E + r] =
  joint.bias[O - E + r] + Σ_c joint.exact[r, c] z_c`, the sum taken in order of c from 0.

The decoding loops ([parakeet-decoding.md](../../packages/model-darwin/docs/spec/parakeet-decoding.md),
[nemotron-decoding.md](../../packages/model-darwin/docs/spec/nemotron-decoding.md)) start
from zero states with label = blank and call `predict` again only after emitting a token (a
blank leaves its input, so its output, unchanged); `joint` runs once per frame visited.
Best tokens and durations are the first index of the largest logit.
