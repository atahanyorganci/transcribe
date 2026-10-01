"""Exports NVIDIA Parakeet TDT checkpoints (`.nemo`) as model packages for
`transcribe-model-darwin`, GPU graphs only.

For each checkpoint writes the package (`docs/spec/parakeet-package.md`)
`models/parakeet-<name><suffix>/`:

    manifest.json         package identity, files, sizes and SHA-256
    config.json           dimensions, durations, decoding rules, audio buckets
    vocab.sentencepiece   SentencePiece pieces, one per line, in id order
    weights.safetensors   converted weights (see `models/parakeet.py`)
    graphs/mlx-<major.minor>/gpu/{encoder,decoder}.mlxfn

plus `reference.json` (not part of the package): transcripts of the exported graphs by the
Python decoder, which the Rust tests must reproduce. The export is verified against NVIDIA
NeMo, the reference implementation: features, encoder output, and float32 greedy decoding
token for token with frames and durations.

Usage: transcribe-export parakeet tdt-0.6b-v2 tdt-0.6b-v3 [--out models] [--bits 8]
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np

from transcribe_model_mlx import package, paths
from transcribe_model_mlx.models import parakeet as pm

CHECKPOINTS = {
    "tdt-0.6b-v2": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/resolve/main/parakeet-tdt-0.6b-v2.nemo",
    "tdt-0.6b-v3": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/main/parakeet-tdt-0.6b-v3.nemo",
}
# Languages from the model cards: v2 is English; v3 covers 25 European languages.
LANGUAGES = {
    "tdt-0.6b-v2": ["en"],
    "tdt-0.6b-v3": sorted("bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()),
}
CACHE = Path.home() / ".cache" / "transcribe" / "parakeet"
REFERENCE_AUDIO = "testdata/jfk.wav"
LONG_AUDIO = "testdata/librispeech-long.wav"
GRAPH_VERSION = 1
# Quantized: every linear layer of the encoder (including 1x1 convolutions and the
# subsampling output); the prediction network and the joint stay in the compute dtype.
QUANTIZABLE = re.compile(
    r"^encoder\.layers\.\d+\.(feed_forward[12]\.linear[12]|self_attn\.linear_(q|k|v|out|pos)"
    r"|conv\.pointwise_conv[12])\.weight$|^encoder\.pre_encode\.out\.weight$"
)


@dataclasses.dataclass(frozen=True)
class Precision:
    dtype: str = "float32"
    bits: int | None = None
    group_size: int = 64

    def suffix(self) -> str:
        parts = [f"q{self.bits}"] if self.bits else []
        if self.dtype != ("float16" if self.bits else "float32"):
            parts.append({"float32": "f32", "float16": "f16", "bfloat16": "bf16"}[self.dtype])
        if self.bits and self.group_size != 64:
            parts.append(f"g{self.group_size}")
        return "".join(f"-{p}" for p in parts)

    def quantization(self) -> pm.Quantization | None:
        return pm.Quantization(self.bits, self.group_size) if self.bits else None


def checkpoint_path(name: str) -> Path:
    """The `.nemo` file of checkpoint `name`, downloaded to the cache on first use."""
    path = CACHE / f"parakeet-{name}.nemo"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {CHECKPOINTS[name]}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            with urllib.request.urlopen(CHECKPOINTS[name]) as response:
                shutil.copyfileobj(response, tmp)
        Path(tmp.name).rename(path)
    return path


def load_reference(name: str):
    """The NeMo model (float32, CPU, eval mode): the reference implementation."""
    import nemo.utils
    from nemo.collections.asr.models import ASRModel

    nemo.utils.logging.setLevel(logging.ERROR)
    return ASRModel.restore_from(str(checkpoint_path(name)), map_location="cpu").eval()


def vocabulary_file(name: str, out: Path) -> Path:
    """Writes the SentencePiece pieces in id order (from the checkpoint's
    `tokenizer.vocab`, `<piece>\\t<score>` lines) to `out`."""
    with tarfile.open(checkpoint_path(name)) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("_tokenizer.vocab"))
        lines = tar.extractfile(member).read().decode("utf-8").splitlines()
    pieces = [line.split("\t")[0] for line in lines if line]
    out.write_text("".join(f"{piece}\n" for piece in pieces))
    return out


def dims_of(nemo) -> pm.Dims:
    c = nemo.cfg
    return pm.Dims(
        n_mels=c.preprocessor.features,
        d_model=c.encoder.d_model,
        n_layers=c.encoder.n_layers,
        n_heads=c.encoder.n_heads,
        ff_dim=c.encoder.d_model * c.encoder.ff_expansion_factor,
        conv_kernel=c.encoder.conv_kernel_size,
        subsampling_channels=c.encoder.subsampling_conv_channels,
        pred_hidden=c.decoder.prednet.pred_hidden,
        pred_layers=c.decoder.prednet.pred_rnn_layers,
        joint_hidden=c.joint.jointnet.joint_hidden,
        vocab_size=c.decoder.vocab_size,
        num_durations=len(c.decoding.durations),
    )


def convert(nemo) -> pm.Model:
    """The NeMo state dict as MLX weights (float32), and the model description."""
    c = nemo.cfg
    enc = c.encoder
    assert enc.subsampling == "dw_striding" and enc.subsampling_factor == pm.SUBSAMPLING
    assert enc.self_attention_model == "rel_pos" and not enc.xscaling and not enc.use_bias and enc.untie_biases
    assert list(enc.att_context_size) == [-1, -1] and enc.conv_norm_type == "batch_norm"
    pre = c.preprocessor
    assert (pre.normalize, pre.window, pre.n_fft, pre.features) == ("per_feature", "hann", pm.N_FFT, 128)
    assert round(pre.window_size * pm.SAMPLE_RATE) == pm.WIN_LENGTH
    assert round(pre.window_stride * pm.SAMPLE_RATE) == pm.HOP_LENGTH
    assert c.decoding.model_type == "tdt" and c.joint.jointnet.activation == "relu"
    dims = dims_of(nemo)
    sd = {k: v.detach().float().numpy() for k, v in nemo.state_dict().items() if v.dtype.is_floating_point}
    w: dict[str, np.ndarray] = {}

    window = sd.pop("preprocessor.featurizer.window")
    left = (pm.N_FFT - pm.WIN_LENGTH) // 2  # torch.stft centers a shorter window
    w["frontend.window"] = np.pad(window, (left, pm.N_FFT - pm.WIN_LENGTH - left))
    w["frontend.mel_filters"] = sd.pop("preprocessor.featurizer.fb")[0]

    for i in (0, 2, 5):  # conv and depthwise convs: [out, in, kh, kw] -> [out, kh, kw, in]
        w[f"encoder.pre_encode.conv.{i}.weight"] = sd.pop(f"encoder.pre_encode.conv.{i}.weight").transpose(0, 2, 3, 1)
        w[f"encoder.pre_encode.conv.{i}.bias"] = sd.pop(f"encoder.pre_encode.conv.{i}.bias")
    for i in (3, 6):  # 1x1 convs as linear layers
        w[f"encoder.pre_encode.conv.{i}.weight"] = sd.pop(f"encoder.pre_encode.conv.{i}.weight")[:, :, 0, 0]
        w[f"encoder.pre_encode.conv.{i}.bias"] = sd.pop(f"encoder.pre_encode.conv.{i}.bias")
    out = sd.pop("encoder.pre_encode.out.weight")  # columns (channel, freq) -> (freq, channel)
    channels = dims.subsampling_channels
    w["encoder.pre_encode.out.weight"] = (
        out.reshape(out.shape[0], channels, -1).transpose(0, 2, 1).reshape(out.shape[0], -1)
    )
    w["encoder.pre_encode.out.bias"] = sd.pop("encoder.pre_encode.out.bias")

    for i in range(dims.n_layers):
        b = f"encoder.layers.{i}.conv"
        for name in ("pointwise_conv1", "pointwise_conv2"):
            w[f"{b}.{name}.weight"] = sd.pop(f"{b}.{name}.weight")[:, :, 0]
        w[f"{b}.depthwise_conv.weight"] = sd.pop(f"{b}.depthwise_conv.weight").transpose(0, 2, 1)
        mean, var = sd.pop(f"{b}.batch_norm.running_mean"), sd.pop(f"{b}.batch_norm.running_var")
        gamma, beta = sd.pop(f"{b}.batch_norm.weight"), sd.pop(f"{b}.batch_norm.bias")
        eps = nemo.encoder.layers[i].conv.batch_norm.eps
        scale = gamma / np.sqrt(var + eps)
        w[f"{b}.bn_scale"], w[f"{b}.bn_shift"] = scale, beta - mean * scale

    for layer in range(dims.pred_layers):
        r = "decoder.prediction.dec_rnn.lstm"
        w[f"lstm.{layer}.weight"] = np.concatenate(
            [sd.pop(f"{r}.weight_ih_l{layer}"), sd.pop(f"{r}.weight_hh_l{layer}")], axis=1
        )
        w[f"lstm.{layer}.bias"] = sd.pop(f"{r}.bias_ih_l{layer}") + sd.pop(f"{r}.bias_hh_l{layer}")

    w.update(sd)  # everything else keeps its NeMo name and layout
    weights = {k: mx.array(np.ascontiguousarray(v)) for k, v in w.items()}
    mx.eval(weights)
    durations = tuple(int(d) for d in c.decoding.durations)
    max_symbols = int(c.decoding.greedy.get("max_symbols", 10))
    return pm.Model(dims, weights, durations=durations, max_symbols=max_symbols)


def punctuation(pieces: list[str]) -> list[str]:
    """Punctuation characters of the vocabulary, as NeMo's `extract_punctuation_from_vocab`:
    Unicode category P* in pieces that aren't special (`<…>`, `[…]`, `##…`, `▁…`, blank)."""
    import unicodedata

    special = re.compile(r"^\[.*\]$|^<.*>$|^##|^\u2581|^\s*$")
    return sorted(
        {ch for piece in pieces if not special.match(piece) for ch in piece if unicodedata.category(ch).startswith("P")}
    )


def precision_weights(weights: dict[str, mx.array], precision: Precision) -> dict[str, mx.array]:
    """Casts to the compute dtype (the float32 front end excepted) and quantizes the
    encoder's linear layers."""
    dtype = getattr(mx, precision.dtype)
    out = {}
    for name, w in weights.items():
        if name.startswith("frontend."):
            out[name] = w
            continue
        w = w.astype(dtype)
        if precision.bits and QUANTIZABLE.search(name):
            prefix = name.removesuffix(".weight")
            q, scales, biases = mx.quantize(w, precision.group_size, precision.bits)
            out[name], out[f"{prefix}.scales"], out[f"{prefix}.biases"] = q, scales, biases
        else:
            out[name] = w
    mx.eval(out)
    return out


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as file:
        assert file.getframerate() == pm.SAMPLE_RATE and file.getnchannels() == 1
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def reference_audio() -> np.ndarray:
    from transcribe_model_mlx.export import whisper as whisper_export

    return whisper_export.reference_audio()  # downloads testdata/jfk.wav on first use


def nemo_hypothesis(nemo, audio: np.ndarray):
    """NeMo's transcription of `audio` (batch 1, greedy, its default decoding): text,
    tokens, frames and durations."""
    hyp = nemo.transcribe([audio], batch_size=1, return_hypotheses=True, timestamps=True, verbose=False)[0]
    return hyp.text, hyp.y_sequence.tolist(), list(hyp.timestamp["timestep"]), list(hyp.token_duration)


# Encoder output must match NeMo within this fraction of its largest value.
ENCODER_RTOL = 1e-3
# Reduced-precision exports: transcripts may differ from NeMo's by at most this WER.
SANITY_WER = 0.1


def verify(out: Path, nemo, model: pm.Model, exact: bool) -> None:
    """Checks the exported graphs against NeMo: features, encoder output (JFK, padded to its
    bucket) and greedy decoding of JFK and of the long-form clip (tokens, frames and
    durations equal for float32; within `SANITY_WER` otherwise)."""
    import torch

    from transcribe_model_mlx.decode.parakeet import Parakeet

    audio = reference_audio()
    n = len(audio)
    exported = Parakeet(out)
    with torch.inference_mode():
        mel_ref, mel_len = nemo.preprocessor(input_signal=torch.from_numpy(audio)[None], length=torch.tensor([n]))
        enc_ref, enc_len = nemo.encoder(audio_signal=mel_ref, length=mel_len)
        proj_ref = nemo.joint.project_encoder(enc_ref.transpose(1, 2))[0].numpy()
    mel, _ = pm.log_mel(model.weights, mx.array(audio), mx.array([n], dtype=mx.int32))
    mel_err = float(np.abs(np.array(mel)[: int(mel_len)] - mel_ref[0].numpy().T[: int(mel_len)]).max())
    chunk = exported.encode(audio)
    assert chunk.frames == int(enc_len), (chunk.frames, int(enc_len))
    enc = np.array(chunk.enc.astype(mx.float32))[: chunk.frames]
    enc_err = float(np.abs(enc - proj_ref).max() / np.abs(proj_ref).max())
    print(f"  features max|Δ| {mel_err:.1e}, encoder max|Δ|/max {enc_err:.1e}")
    assert mel_err < 2e-3, f"features differ by {mel_err}"
    if exact:
        assert enc_err < ENCODER_RTOL, f"encoder output differs by {enc_err} of its range"

    cases = [("jfk", audio)]
    long = paths.repo_root() / LONG_AUDIO
    if long.exists():
        cases.append(("long", read_wav(long)))
    for label, samples in cases:
        text_ref, tokens_ref, frames_ref, durations_ref = nemo_hypothesis(nemo, samples)
        tokens = exported.tokens(samples)
        text = exported.vocab.decode([t.id for t in tokens])
        print(f"  {label} mlx:  {text[:110]!r}\n  {label} nemo: {text_ref[:110]!r}")
        if exact:
            assert [t.id for t in tokens] == tokens_ref, f"{label}: tokens differ from NeMo's"
            assert [t.frame for t in tokens] == frames_ref, f"{label}: frames differ from NeMo's"
            assert [t.duration for t in tokens] == durations_ref, f"{label}: durations differ from NeMo's"
            assert text == text_ref, f"{label}: text differs from NeMo's"
        else:
            from transcribe_model_mlx.eval import wer

            normalize = wer.normalizer("en")
            error = wer.errors(normalize(text_ref), normalize(text)).wer
            print(f"  {label} word error rate vs NeMo float32: {error:.1%}")
            assert error <= SANITY_WER, f"{label}: transcript differs from NeMo's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts of the exported graphs by the Python twin of the Rust
    decoder (GPU, compiled): JFK without and with timestamps; the long-form clip with
    timestamps, whole and in 30 s chunks, if it exists."""
    from transcribe_model_mlx.decode.parakeet import Parakeet

    exported = Parakeet(out)
    root = paths.repo_root()
    cases = [(REFERENCE_AUDIO, False, None), (REFERENCE_AUDIO, True, None)]
    if (root / LONG_AUDIO).exists():
        cases += [
            (LONG_AUDIO, True, None),
            (LONG_AUDIO, True, 30 * pm.SAMPLE_RATE),
            (LONG_AUDIO, False, 30 * pm.SAMPLE_RATE),
        ]
    results = []
    for audio_path, timestamps, chunk in cases:
        transcript = exported.transcribe(read_wav(root / audio_path), timestamps=timestamps, chunk_samples=chunk)
        results.append(
            {
                "device": "gpu",
                "audio": audio_path,
                "timestamps": timestamps,
                "chunk_samples": chunk,
                "language": transcript.language,
                "text": transcript.text,
                "segments": [dataclasses.asdict(s) for s in transcript.segments],
            }
        )
    return {"cases": results}


def write_references(out: Path) -> None:
    (out / "reference.json").write_text(json.dumps(reference_cases(out), indent=1, ensure_ascii=False) + "\n")


def export(name: str, root: Path, precision: Precision | None = None) -> Path:
    """Exports checkpoint `name` (e.g. `tdt-0.6b-v2`) to `root/parakeet-<name><suffix>`
    with GPU graphs, verifies it against NeMo and writes `reference.json`."""
    precision = precision or Precision()
    package_name = f"parakeet-{name}{precision.suffix()}"
    print(package_name)
    nemo = load_reference(name)
    model = convert(nemo)
    model = dataclasses.replace(
        model,
        weights=precision_weights(model.weights, precision),
        dtype=getattr(mx, precision.dtype),
        quantization=precision.quantization(),
    )
    out = root / package_name
    with tempfile.TemporaryDirectory() as tmp:
        vocab = vocabulary_file(name, Path(tmp) / "vocab.sentencepiece")
        pieces = vocab.read_text(encoding="utf-8").split("\n")[:-1]
        config = {
            "sample_rate": pm.SAMPLE_RATE,
            "hop_length": pm.HOP_LENGTH,
            "subsampling": pm.SUBSAMPLING,
            "dtype": precision.dtype,
            "graph_version": GRAPH_VERSION,
            "dims": dataclasses.asdict(model.dims),
            "blank": model.blank,
            "durations": list(model.durations),
            "max_symbols": model.max_symbols,
            "decode_steps": pm.DECODE_STEPS,
            "audio_buckets": list(pm.AUDIO_BUCKETS),
            "warmup_samples": pm.WARMUP_SAMPLES,
            "chunk_overlap": 15 * pm.SAMPLE_RATE,
            "languages": LANGUAGES[name],
            "punctuation": punctuation(pieces),
        }
        encoder_args, decoder_args = pm.example_inputs(model)
        start = time.perf_counter()
        manifest = package.write(
            out,
            name=package_name,
            architecture="parakeet-tdt",
            license="CC-BY-4.0",
            source=CHECKPOINTS[name],
            config=config,
            vocabulary=("sentencepiece", vocab),
            weights=model.weights,
            graphs=[
                package.Graph("encoder", model.encoder_fn(), encoder_args),
                package.Graph("decoder", model.decoder_fn(), decoder_args),
            ],
            devices=["gpu"],
            dtype=precision.dtype,
            quantization=dataclasses.asdict(precision.quantization()) if precision.bits else None,
        )
        seconds = round(time.perf_counter() - start, 1)
    verify(out, nemo, model, exact=precision == Precision())
    write_references(out)
    weights = sum(f["bytes"] for f in manifest["weights"]["files"]) / 2**20
    graphs = sum(f["bytes"] for g in manifest["graphs"] for f in g["files"].values()) / 2**10
    print(f"  wrote {out} (weights {weights:.0f} MiB, graphs {graphs:.0f} KiB; {seconds} s)")
    return out
