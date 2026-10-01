"""Parakeet TDT v3 components: FluidAudio's Core ML models on each compute unit against the
MLX packages on the GPU, 15 s of audio (FluidAudio's window, one of our buckets).

    uv run --with coremltools==9.0 python spikes/coreml-parakeet/components.py <coreml-dir> <mlx-package>...

- Encoder: Core ML Preprocessor (CPU, as FluidAudio pins it) + Encoder per compute unit;
  MLX `encoder` graph (features, subsampling, conformer, joint encoder projection).
- Decoding step: Core ML Decoder + JointDecision predictions per step (FluidAudio runs one
  of each per step; the joint also projects the encoder frame); MLX: one 8-step `decoder`
  call divided by 8.
- Load: model load per compute unit in this process (the Neural Engine compilation is cached
  by the OS after the first load on a machine).

Median and minimum of timed calls after warm-up calls.
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

import coremltools as ct
import mlx.core as mx
import numpy as np

from transcribe_model_mlx.decode.parakeet import Parakeet

SAMPLES = 240_000  # 15 s
WARMUP, RUNS = 3, 20


def machine() -> str:
    def sh(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    gpu = next(
        (
            line.split("= ")[1]
            for line in sh("ioreg", "-rc", "AGXAccelerator", "-d1").splitlines()
            if '"gpu-core-count"' in line
        ),
        "?",
    )
    memory = int(sh("sysctl", "-n", "hw.memsize")) >> 30
    chip, macos = sh("sysctl", "-n", "machdep.cpu.brand_string"), sh("sw_vers", "-productVersion")
    return f"{chip}, {gpu}-core GPU, {memory} GiB, macOS {macos}, MLX {mx.__version__}, coremltools {ct.__version__}"


def timed(fn, warmup=WARMUP, runs=RUNS) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3, min(times) * 1e3


def audio() -> np.ndarray:
    with wave.open("testdata/librispeech-long.wav") as f:
        pcm = np.frombuffer(f.readframes(SAMPLES), "<i2")
    return pcm.astype(np.float32) / 32768.0


def coreml(directory: Path, samples: np.ndarray) -> None:
    units = {
        "Neural Engine (CPU_AND_NE)": ct.ComputeUnit.CPU_AND_NE,
        "GPU (CPU_AND_GPU)": ct.ComputeUnit.CPU_AND_GPU,
        "CPU (CPU_ONLY)": ct.ComputeUnit.CPU_ONLY,
        "all (ALL)": ct.ComputeUnit.ALL,
    }
    t = time.perf_counter()
    pre = ct.models.CompiledMLModel(str(directory / "Preprocessor.mlmodelc"), ct.ComputeUnit.CPU_ONLY)
    print(f"  Preprocessor load (CPU): {(time.perf_counter() - t) * 1e3:.0f} ms")
    inputs = {"audio_signal": samples[None], "audio_length": np.array([len(samples)], np.int32)}
    pre_med, pre_min = timed(lambda: pre.predict(inputs))
    features = pre.predict(inputs)
    print(f"  Preprocessor (CPU) 15 s: median {pre_med:.1f} ms, min {pre_min:.1f} ms")
    for label, unit in units.items():
        t = time.perf_counter()
        enc = ct.models.CompiledMLModel(str(directory / "Encoder.mlmodelc"), unit)
        dec = ct.models.CompiledMLModel(str(directory / "Decoder.mlmodelc"), unit)
        joint = ct.models.CompiledMLModel(str(directory / "JointDecision.mlmodelc"), unit)
        load = (time.perf_counter() - t) * 1e3
        enc_in = {"mel": features["mel"], "mel_length": features["mel_length"].astype(np.int32)}
        enc_med, enc_min = timed(lambda enc=enc, enc_in=enc_in: enc.predict(enc_in))
        encoded = enc.predict(enc_in)["encoder"]  # [1, 1024, 188]
        state = {
            "targets": np.array([[8192]], np.int32),
            "target_length": np.array([1], np.int32),
            "h_in": np.zeros((2, 1, 640), np.float32),
            "c_in": np.zeros((2, 1, 640), np.float32),
        }

        def step(dec=dec, joint=joint, state=state, encoded=encoded):
            out = dec.predict(state)
            joint.predict({"encoder_step": encoded[:, :, 10:11], "decoder_step": out["decoder"]})

        step_med, step_min = timed(step, warmup=5, runs=100)
        print(
            f"  {label}: load {load:.0f} ms; encoder 15 s median {enc_med:.1f} ms (min {enc_min:.1f}); "
            f"preprocessor + encoder {pre_med + enc_med:.1f} ms; decoder + joint step median {step_med:.2f} ms "
            f"(min {step_min:.2f})"
        )


def mlx_package(directory: str, samples: np.ndarray) -> None:
    t = time.perf_counter()
    p = Parakeet(directory)
    load = (time.perf_counter() - t) * 1e3
    enc_med, enc_min = timed(lambda: p.encode(samples))
    chunk = p.encode(samples)
    state = p.initial_state()

    def call():
        mx.eval(p.decoder(chunk.enc, chunk.enc_length, *state))

    call_med, call_min = timed(call, warmup=5, runs=100)
    steps = p.config["decode_steps"]
    print(
        f"  {p.name} (GPU): load {load:.0f} ms; encoder 15 s median {enc_med:.1f} ms (min {enc_min:.1f}); "
        f"decoder step median {call_med / steps:.2f} ms (min {call_min / steps:.2f}; {steps} steps per call)"
    )


def main() -> None:
    directory, packages = Path(sys.argv[1]), sys.argv[2:]
    print(f"Machine: {machine()}")
    samples = audio()
    print("Core ML (FluidAudio's Parakeet TDT v3 conversion):")
    coreml(directory, samples)
    print("MLX:")
    for package in packages:
        mlx_package(package, samples)


if __name__ == "__main__":
    main()
