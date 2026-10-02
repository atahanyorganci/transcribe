"""NVIDIA Parakeet TDT on Core ML: PyTorch ports of the model for coremltools, the export
of Core ML packages, and `Parakeet`, the Python twin of the Rust Core ML decoder.

The package (`docs/spec/parakeet-package.md`, Core ML models) has three models:

* `frontend` (float32, CPU), one function per audio bucket `audio_<samples>`:
  `(audio [n] f32, length [1] i32) -> (mel [1, n_mels, n / 160 + 1] f32, mel_length [1] i32)`,
  NeMo's `FilterbankFeatures` like `models.parakeet.log_mel` (the STFT as a convolution
  with a windowed Fourier basis);
* `encoder` (float16, Neural Engine), same functions:
  `(mel, mel_length) -> (enc [1, frames, joint_hidden] f32, enc_length [1] i32)`: dw-striding
  subsampling, conformer layers and the joint's encoder projection, masked to the valid
  length like `models.parakeet.encoder`;
* `decoder` (one greedy TDT step): `(enc [1, joint_hidden] f32, label [1] i32, h, c
  [layers, 1, pred_hidden] f32) -> (token [1] i32, duration [1] i32, h_out, c_out)`: the
  prediction network on `label`, the joint on one encoder frame, the best token (blank
  included) and the best duration chosen independently. The host runs the TDT loop.

The Neural Engine runs attention over long inputs poorly (15 s: 27 ms, 30 s: 100 ms,
60 s: 297 ms on an M4), so the encoder stops at 30 s and longer audio is chunked in 30 s
windows. A 15 s bucket keeps short audio fast. Not 15 s chunks: Parakeet v3 switched a
23 s Spanish FLEURS utterance to English in a 15 s chunk starting mid-sentence.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F

from transcribe_model_mlx import paths
from transcribe_model_mlx.coreml import package as cpkg
from transcribe_model_mlx.decode import parakeet as decode
from transcribe_model_mlx.export import parakeet as mlx_export
from transcribe_model_mlx.models import parakeet as pm

# Version of the Core ML models' signatures (`coreml_version` in config.json).
COREML_VERSION = 1
AUDIO_BUCKETS = (15 * pm.SAMPLE_RATE, 30 * pm.SAMPLE_RATE)
# At most a quarter of a chunk (`decode.parakeet.Parakeet.chunks`).
CHUNK_OVERLAP = AUDIO_BUCKETS[-1] // 4


def function_name(samples: int) -> str:
    return f"audio_{samples}"


# PyTorch ports -------------------------------------------------------------------------


class Weights(torch.nn.Module):
    """NeMo state-dict tensors (float32) as buffers, with names `.` -> `__`."""

    def __init__(self, sd: dict[str, torch.Tensor], prefixes: tuple[str, ...]):
        super().__init__()
        for k, v in sd.items():
            if k.startswith(prefixes) and v.dtype.is_floating_point:
                self.register_buffer(k.replace(".", "__"), v.detach().float().clone())

    def p(self, name: str) -> torch.Tensor:
        return getattr(self, name.replace(".", "__"))


def _time_mask(x: torch.Tensor, n: torch.Tensor, axis: int) -> torch.Tensor:
    shape = [1] * x.dim()
    shape[axis] = x.shape[axis]
    keep = (torch.arange(x.shape[axis], dtype=torch.float32) < n).to(x.dtype).reshape(shape)
    return x * keep


class Frontend(torch.nn.Module):
    """`models.parakeet.log_mel` with the STFT as a strided convolution."""

    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        window = sd["preprocessor.featurizer.window"].float()
        left = (pm.N_FFT - pm.WIN_LENGTH) // 2  # torch.stft centers a shorter window
        window = F.pad(window, (left, pm.N_FFT - pm.WIN_LENGTH - left)).double()
        n = torch.arange(pm.N_FFT, dtype=torch.float64)
        k = torch.arange(pm.N_FFT // 2 + 1, dtype=torch.float64)[:, None]
        angle = 2 * math.pi * k * n / pm.N_FFT
        basis = torch.cat([torch.cos(angle) * window, -torch.sin(angle) * window])  # [2 * bins, n_fft]
        self.register_buffer("basis", basis.float()[:, None, :])
        self.register_buffer("filters", sd["preprocessor.featurizer.fb"][0].float())  # [n_mels, bins]

    def forward(self, audio: torch.Tensor, length: torch.Tensor):
        n = audio.shape[0]
        x = torch.cat([audio[:1], audio[1:] - pm.PREEMPH * audio[:-1]])
        x = x * (torch.arange(n, dtype=torch.float32) < length.float()).float()
        pad = pm.N_FFT // 2
        spectrum = F.conv1d(F.pad(x[None, None], (pad, pad)), self.basis, stride=pm.HOP_LENGTH)  # [1, 2B, T]
        bins = self.filters.shape[1]
        power = spectrum[:, :bins] ** 2 + spectrum[:, bins:] ** 2
        mel = torch.log(torch.matmul(self.filters, power) + pm.LOG_GUARD)  # [1, n_mels, T]
        valid = torch.div(length, pm.HOP_LENGTH, rounding_mode="floor")
        count = valid.float()
        mask = (torch.arange(mel.shape[2], dtype=torch.float32) < count).float()[None, None]
        reference = mel[:, :, :1]
        mean = reference + ((mel - reference) * mask).sum(-1, keepdim=True) / torch.clamp(count, min=1.0)
        variance = (((mel - mean) * mask) ** 2).sum(-1, keepdim=True) / (count - 1.0)
        std = torch.sqrt(variance) * (count > 1).float() + pm.NORM_EPS
        return ((mel - mean) / std) * mask, valid.to(torch.int32)


class Encoder(Weights):
    """`models.parakeet.encoder` after the front end: `(mel [1, n_mels, T], mel_length [1])`
    -> `(enc [1, T', joint_hidden], enc_length [1])`, batch norms folded."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: pm.Dims):
        super().__init__(sd, ("encoder.", "joint.enc."))
        self.dims = dims
        for i in range(dims.n_layers):
            b = f"encoder.layers.{i}.conv.batch_norm"
            scale = self.p(f"{b}.weight") / torch.sqrt(self.p(f"{b}.running_var") + 1e-5)
            self.register_buffer(f"bn_scale_{i}", scale)
            self.register_buffer(f"bn_shift_{i}", self.p(f"{b}.bias") - self.p(f"{b}.running_mean") * scale)

    @staticmethod
    def _stage(n: torch.Tensor) -> torch.Tensor:
        return torch.floor((n - 1.0) / 2.0) + 1.0

    def forward(self, mel: torch.Tensor, mel_length: torch.Tensor):
        d = self.dims
        n = mel_length.float()
        x = _time_mask(mel.transpose(1, 2)[:, None], n, 2)  # [1, 1, T, F]
        pe = "encoder.pre_encode.conv"
        x = F.conv2d(x, self.p(f"{pe}.0.weight"), self.p(f"{pe}.0.bias"), stride=2, padding=1)
        n = self._stage(n)
        x = _time_mask(F.relu(x), n, 2)
        for dw, pw in ((2, 3), (5, 6)):
            x = F.conv2d(
                x, self.p(f"{pe}.{dw}.weight"), self.p(f"{pe}.{dw}.bias"), stride=2, padding=1, groups=x.shape[1]
            )
            n = self._stage(n)
            x = F.conv2d(x, self.p(f"{pe}.{pw}.weight"), self.p(f"{pe}.{pw}.bias"))
            x = _time_mask(F.relu(x), n, 2)
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        x = F.linear(x, self.p("encoder.pre_encode.out.weight"), self.p("encoder.pre_encode.out.bias"))
        pos = self._positions(t)
        key = (torch.arange(t, dtype=torch.float32) < n).reshape(1, 1, 1, t)
        for i in range(d.n_layers):
            x = self._layer(i, x, pos, key, n)
        enc = F.linear(x, self.p("joint.enc.weight"), self.p("joint.enc.bias"))
        return enc, n.to(torch.int32)

    def _positions(self, t: int) -> torch.Tensor:
        d = self.dims.d_model
        positions = torch.arange(t - 1, -t, -1, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
        angles = positions * div
        return torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(2 * t - 1, d)

    def _ln(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dims.d_model,), self.p(f"{name}.weight"), self.p(f"{name}.bias"), pm.LN_EPS)

    def _ff(self, name: str, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.linear1.weight"))
        return F.linear(y * torch.sigmoid(y), self.p(f"{name}.linear2.weight"))

    def _attention(self, name: str, x: torch.Tensor, pos: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        _, t, d = x.shape
        h = self.dims.n_heads
        dk = d // h

        def heads(y):
            return y.reshape(1, -1, h, dk).transpose(1, 2)  # [1, h, n, dk]

        q = heads(F.linear(x, self.p(f"{name}.linear_q.weight")))
        k = heads(F.linear(x, self.p(f"{name}.linear_k.weight")))
        v = heads(F.linear(x, self.p(f"{name}.linear_v.weight")))
        pp = heads(F.linear(pos[None], self.p(f"{name}.linear_pos.weight")))  # [1, h, 2t - 1, dk]
        q_u = q + self.p(f"{name}.pos_bias_u")[None, :, None, :]
        q_v = q + self.p(f"{name}.pos_bias_v")[None, :, None, :]
        bd = q_v @ pp.transpose(-1, -2)  # [1, h, t, 2t - 1]
        # rel_shift: bd[i, t - 1 - i + j], the score for relative position i - j.
        bd = F.pad(bd, (1, 0)).reshape(1, h, 2 * t, t)[:, :, 1:].reshape(1, h, t, 2 * t - 1)[..., :t]
        scores = (q_u @ k.transpose(-1, -2) + bd) * dk**-0.5
        scores = torch.where(key > 0, scores, torch.full_like(scores, pm.ATTN_MASK))
        out = torch.softmax(scores, dim=-1) @ v
        return F.linear(out.transpose(1, 2).reshape(1, t, d), self.p(f"{name}.linear_out.weight"))

    def _conv(self, i: int, name: str, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.pointwise_conv1.weight")[:, :, 0])
        a, b = y.chunk(2, dim=-1)
        y = _time_mask(a * torch.sigmoid(b), n, 1).transpose(1, 2)  # [1, d, t]
        k = self.dims.conv_kernel
        y = F.conv1d(y, self.p(f"{name}.depthwise_conv.weight"), padding=(k - 1) // 2, groups=y.shape[1])
        y = y * getattr(self, f"bn_scale_{i}")[None, :, None] + getattr(self, f"bn_shift_{i}")[None, :, None]
        y = (y * torch.sigmoid(y)).transpose(1, 2)
        return F.linear(y, self.p(f"{name}.pointwise_conv2.weight")[:, :, 0])

    def _layer(self, i: int, x, pos, key, n):
        b = f"encoder.layers.{i}"
        x = x + 0.5 * self._ff(f"{b}.feed_forward1", self._ln(f"{b}.norm_feed_forward1", x))
        x = x + self._attention(f"{b}.self_attn", self._ln(f"{b}.norm_self_att", x), pos, key)
        x = x + self._conv(i, f"{b}.conv", self._ln(f"{b}.norm_conv", x), n)
        x = x + 0.5 * self._ff(f"{b}.feed_forward2", self._ln(f"{b}.norm_feed_forward2", x))
        return self._ln(f"{b}.norm_out", x)


class Decoder(Weights):
    """One greedy TDT step (`models.parakeet.decode_steps` without the loop state)."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: pm.Dims, durations: tuple[int, ...]):
        super().__init__(sd, ("decoder.", "joint.pred.", "joint.joint_net."))
        self.dims = dims
        self.register_buffer("durations", torch.tensor(durations, dtype=torch.int32))

    def forward(self, enc: torch.Tensor, label: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        d = self.dims
        blank = d.vocab_size
        x = F.embedding(label, self.p("decoder.prediction.embed.weight"))  # [1, H]; blank is zeros
        hs, cs = [], []
        r = "decoder.prediction.dec_rnn.lstm"
        for layer in range(d.pred_layers):
            gates = F.linear(x, self.p(f"{r}.weight_ih_l{layer}"), self.p(f"{r}.bias_ih_l{layer}")) + F.linear(
                h[layer], self.p(f"{r}.weight_hh_l{layer}"), self.p(f"{r}.bias_hh_l{layer}")
            )
            i, f, g, o = gates.chunk(4, dim=-1)
            c_new = torch.sigmoid(f) * c[layer] + torch.sigmoid(i) * torch.tanh(g)
            x = torch.sigmoid(o) * torch.tanh(c_new)
            hs.append(x)
            cs.append(c_new)
        g = F.linear(x, self.p("joint.pred.weight"), self.p("joint.pred.bias"))
        z = F.relu(enc + g)
        logits = F.linear(z, self.p("joint.joint_net.2.weight"), self.p("joint.joint_net.2.bias"))[0]
        token = torch.argmax(logits[: blank + 1]).to(torch.int32).reshape(1)
        duration = self.durations[torch.argmax(logits[blank + 1 :])].reshape(1)
        return token, duration, torch.stack(hs), torch.stack(cs)


# Conversion ----------------------------------------------------------------------------


def convert(module: torch.nn.Module, example: tuple, inputs: list, outputs: list, precision, out: Path) -> Path:
    """Traces `module` with `example` and converts it to an ML program at `out`."""
    module = module.eval()
    with torch.inference_mode():
        exported = torch.export.export(module, example).run_decompositions({})
    model = ct.convert(
        exported,
        inputs=inputs,
        outputs=outputs,
        minimum_deployment_target=cpkg.TARGET,
        compute_precision=precision,
        skip_model_load=True,
    )
    model.save(str(out))
    return out


# Package name suffix per encoder compression (`coreml.package.COMPRESSION`); 6-bit
# palettes are the default (REC-0011).
SUFFIX = {"pal6": "", "int8": "-int8", "fp16": "-fp16"}


def convert_models(nemo, tmp: Path, decoder_units: str, compression: str = "pal6") -> list[cpkg.Model]:
    """The three models; `compression` applies to the encoder (the decoder step is 33 MB and
    limited by per-call latency, so it stays float16)."""
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    dims = mlx_export.dims_of(nemo)
    durations = tuple(int(d) for d in nemo.cfg.decoding.durations)
    i32 = np.int32
    frontends, encoders = {}, {}
    frontend, encoder = Frontend(sd), Encoder(sd, dims)
    palettes = cpkg.KMeansPalettes(6)
    for samples in AUDIO_BUCKETS:
        name = function_name(samples)
        frames = pm.mel_frames(samples)
        frontends[name] = convert(
            frontend,
            (torch.zeros(samples), torch.tensor([samples], dtype=torch.int32)),
            [ct.TensorType("audio", shape=(samples,)), ct.TensorType("length", shape=(1,), dtype=i32)],
            [ct.TensorType("mel"), ct.TensorType("mel_length", dtype=i32)],
            ct.precision.FLOAT32,
            tmp / f"frontend_{samples}.mlpackage",
        )
        encoders[name] = convert(
            encoder,
            (torch.zeros(1, dims.n_mels, frames), torch.tensor([frames - 1], dtype=torch.int32)),
            [
                ct.TensorType("mel", shape=(1, dims.n_mels, frames)),
                ct.TensorType("mel_length", shape=(1,), dtype=i32),
            ],
            [ct.TensorType("enc", dtype=np.float32), ct.TensorType("enc_length", dtype=i32)],
            ct.precision.FLOAT16,
            tmp / f"encoder_{samples}.mlpackage",
        )
        encoders[name] = cpkg.compress(
            encoders[name], tmp / f"encoder_{samples}-{compression}.mlpackage", compression, palettes
        )
    state = (dims.pred_layers, 1, dims.pred_hidden)
    decoder = convert(
        Decoder(sd, dims, durations),
        (
            torch.zeros(1, dims.joint_hidden),
            torch.tensor([dims.vocab_size], dtype=torch.int32),
            torch.zeros(state),
            torch.zeros(state),
        ),
        [
            ct.TensorType("enc", shape=(1, dims.joint_hidden)),
            ct.TensorType("label", shape=(1,), dtype=i32),
            ct.TensorType("h", shape=state),
            ct.TensorType("c", shape=state),
        ],
        [
            ct.TensorType("token", dtype=i32),
            ct.TensorType("duration", dtype=i32),
            ct.TensorType("h_out", dtype=np.float32),
            ct.TensorType("c_out", dtype=np.float32),
        ],
        ct.precision.FLOAT32 if decoder_units == "cpu" else ct.precision.FLOAT16,
        tmp / "decoder.mlpackage",
    )
    names = list(frontends)
    return [
        cpkg.Model("frontend", cpkg.save_multifunction(frontends, tmp / "frontend.mlpackage"), "cpu", names),
        cpkg.Model(
            "encoder",
            cpkg.save_multifunction(encoders, tmp / "encoder.mlpackage"),
            "ane",
            names,
            cpkg.COMPRESSION[compression],
        ),
        cpkg.Model("decoder", decoder, decoder_units),
    ]


# Python twin of the Rust decoder -------------------------------------------------------


@dataclasses.dataclass
class Chunk:
    """Encoder output of one chunk: `[frames, joint_hidden]` float32 rows."""

    enc: np.ndarray
    frames: int


class Parakeet(decode.Parakeet):
    """A Parakeet TDT Core ML package: the decoding rules of `decode.parakeet.Parakeet`
    (chunks, words, segments) with Core ML models; one decoder call per greedy step."""

    def __init__(self, directory: Path, compute_units: dict[str, str] | None = None):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self.vocab = decode.Vocab(self.directory / manifest["vocabulary"]["path"])
        units = compute_units or {}
        c = self.config
        self.rate = c["sample_rate"]
        self.frame_samples = c["hop_length"] * c["subsampling"]
        self.buckets = c["audio_buckets"]
        self.blank = c["blank"]
        self.punctuation = set(c["punctuation"])
        self.frontends = {
            n: cpkg.load(directory, "frontend", function_name(n), units.get("frontend")) for n in self.buckets
        }
        self.encoders = {
            n: cpkg.load(directory, "encoder", function_name(n), units.get("encoder")) for n in self.buckets
        }
        self.decoder = cpkg.load(directory, "decoder", None, units.get("decoder"))
        self.stats = decode.Stats()

    def encode(self, samples: np.ndarray) -> Chunk:
        n = next(b for b in self.buckets if b >= len(samples))
        padded = np.zeros(n, np.float32)
        padded[: len(samples)] = samples
        length = np.array([len(samples)], np.int32)
        features = self.frontends[n].predict({"audio": padded, "length": length})
        out = self.encoders[n].predict({"mel": features["mel"], "mel_length": features["mel_length"]})
        frames = int(out["enc_length"].reshape(-1)[0])
        return Chunk(np.asarray(out["enc"], np.float32)[0], frames)

    def decode(self, chunk: Chunk) -> list[decode.Token]:
        """Greedy TDT decoding of one chunk, one decoder call per step (the rules of
        `models.parakeet.decode_steps`)."""
        d = self.config["dims"]
        shape = (d["pred_layers"], 1, d["pred_hidden"])
        h = c = np.zeros(shape, np.float32)
        label, t, count, last_t = self.blank, 0, 0, -1
        tokens = []
        while t < chunk.frames:
            out = self.decoder.predict(
                {"enc": chunk.enc[t : t + 1], "label": np.array([label], np.int32), "h": h, "c": c}
            )
            self.stats.decoder_calls += 1
            token, duration = int(out["token"].reshape(-1)[0]), int(out["duration"].reshape(-1)[0])
            if token == self.blank and duration == 0:
                duration = 1
            t_label = t
            t += duration
            if token != self.blank:
                count = count + 1 if last_t == t_label else 1
                last_t = t_label
                if count >= self.config["max_symbols"] and last_t == t and t < chunk.frames:
                    t += 1
                label, h, c = token, np.asarray(out["h_out"], np.float32), np.asarray(out["c_out"], np.float32)
                tokens.append(decode.Token(token, t_label, duration))
        return tokens


# Export ----------------------------------------------------------------------------------


def verify(out: Path, nemo, sd: dict, dims: pm.Dims) -> None:
    """Checks the PyTorch ports against NeMo in float32 (features and encoder output on
    JFK), then the package's transcripts of JFK and the long-form clip against NeMo's by
    word error rate (the Neural Engine computes in float16)."""
    from transcribe_model_mlx.eval import wer

    audio = mlx_export.reference_audio()
    n = len(audio)
    with torch.inference_mode():
        mel_ref, mel_len = nemo.preprocessor(input_signal=torch.from_numpy(audio)[None], length=torch.tensor([n]))
        enc_ref, enc_len = nemo.encoder(audio_signal=mel_ref, length=mel_len)
        proj_ref = nemo.joint.project_encoder(enc_ref.transpose(1, 2))[0].numpy()
        bucket = AUDIO_BUCKETS[0]
        padded = torch.zeros(bucket)
        padded[:n] = torch.from_numpy(audio)
        mel, mel_length = Frontend(sd)(padded, torch.tensor([n], dtype=torch.int32))
        enc, enc_length = Encoder(sd, dims)(mel, mel_length)
    valid = int(mel_len)
    mel_err = float((mel[0, :, :valid] - mel_ref[0, :, :valid]).abs().max())
    frames = int(enc_len)
    enc_err = float(np.abs(enc[0, :frames].numpy() - proj_ref).max() / np.abs(proj_ref).max())
    print(f"  PyTorch port vs NeMo: features max|Δ| {mel_err:.1e}, encoder max|Δ|/max {enc_err:.1e}")
    assert int(enc_length) == frames
    assert mel_err < 2e-3 and enc_err < 1e-3, "the PyTorch port differs from NeMo"

    exported = Parakeet(out)
    chunk = exported.encode(audio)
    assert chunk.frames == frames, (chunk.frames, frames)
    err = np.abs(chunk.enc[:frames] - proj_ref)
    print(f"  Core ML encoder vs NeMo: max|Δ|/max {err.max() / np.abs(proj_ref).max():.1e}")
    normalize = wer.normalizer("en")
    cases = [("jfk", audio)]
    long = paths.repo_root() / mlx_export.LONG_AUDIO
    if long.exists():
        cases.append(("long", mlx_export.read_wav(long)))
    for label, samples in cases:
        text_ref = mlx_export.nemo_hypothesis(nemo, samples)[0]
        text = exported.transcribe(samples).text
        error = wer.errors(normalize(text_ref), normalize(text)).wer
        print(
            f"  {label} coreml: {text[:110]!r}\n  {label} nemo:   {text_ref[:110]!r}\n  {label} WER vs NeMo {error:.1%}"
        )
        assert error <= mlx_export.SANITY_WER, f"{label}: transcript differs from NeMo's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): JFK without and with timestamps; the long-form clip with timestamps."""
    exported = Parakeet(out)
    root = paths.repo_root()
    cases = [(mlx_export.REFERENCE_AUDIO, False), (mlx_export.REFERENCE_AUDIO, True)]
    if (root / mlx_export.LONG_AUDIO).exists():
        cases += [(mlx_export.LONG_AUDIO, True), (mlx_export.LONG_AUDIO, False)]
    results = []
    for audio_path, timestamps in cases:
        transcript = exported.transcribe(mlx_export.read_wav(root / audio_path), timestamps=timestamps)
        results.append(
            {
                "device": "coreml",
                "audio": audio_path,
                "timestamps": timestamps,
                "chunk_samples": None,
                "language": transcript.language,
                "text": transcript.text,
                "segments": [dataclasses.asdict(s) for s in transcript.segments],
            }
        )
    return {"cases": results}


def write_references(out: Path) -> None:
    """Rewrites `out/reference.json` from the package's models (no checkpoint needed)."""
    (out / "reference.json").write_text(json.dumps(reference_cases(out), indent=1, ensure_ascii=False) + "\n")


def export(name: str, root: Path, compression: str = "pal6", decoder_units: str = "ane") -> Path:
    """Exports checkpoint `name` (e.g. `tdt-0.6b-v3`) to `root/parakeet-<name>-coreml<suffix>`
    (`SUFFIX` of the encoder's `compression`), verifies it against NeMo and writes
    `reference.json`."""
    package_name = f"parakeet-{name}-coreml{SUFFIX[compression]}"
    print(package_name)
    nemo = mlx_export.load_reference(name)
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    dims = mlx_export.dims_of(nemo)
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        models = convert_models(nemo, tmp, decoder_units, compression)
        vocab = mlx_export.vocabulary_file(name, tmp / "vocab.sentencepiece")
        pieces = vocab.read_text(encoding="utf-8").split("\n")[:-1]
        config = {
            "sample_rate": pm.SAMPLE_RATE,
            "hop_length": pm.HOP_LENGTH,
            "subsampling": pm.SUBSAMPLING,
            "dtype": "float16",
            "coreml_version": COREML_VERSION,
            "dims": dataclasses.asdict(dims),
            "blank": dims.vocab_size,
            "durations": [int(d) for d in nemo.cfg.decoding.durations],
            "max_symbols": int(nemo.cfg.decoding.greedy.get("max_symbols", 10)),
            "audio_buckets": list(AUDIO_BUCKETS),
            "chunk_overlap": CHUNK_OVERLAP,
            "languages": mlx_export.LANGUAGES[name],
            "punctuation": mlx_export.punctuation(pieces),
        }
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="parakeet-tdt",
            license="CC-BY-4.0",
            source=mlx_export.CHECKPOINTS[name],
            config=config,
            vocabulary=("sentencepiece", vocab),
            models=models,
        )
    seconds = round(time.perf_counter() - start, 1)
    verify(out, nemo, sd, dims)
    write_references(out)
    size = sum(f["bytes"] for m in manifest["coreml"]["models"].values() for f in m["files"]) / 2**20
    print(f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s)")
    return out
