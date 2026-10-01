"""`transcribe-profile`: times the parts of a Whisper decoder step and encoder window on the
GPU with random weights of the real shapes (speed depends only on shapes and dtypes), and
reports achieved bandwidth and compute next to this machine's ceilings.

    transcribe-profile whisper --dims large-v3 --dtype float16 [--bits 8]

Ceilings are measured, not looked up: one large matrix-vector product (bandwidth) and a
4096³ matrix product (compute).
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable

import mlx.core as mx

# name -> (d_model, heads, encoder layers, decoder layers)
DIMS = {
    "large-v3": (1280, 20, 32, 32),
    "large-v3-turbo": (1280, 20, 32, 4),
    "medium": (1024, 16, 24, 24),
}
VOCAB, CTX, AUDIO = 51866, 448, 1500


def bench(f: Callable, n: int = 10) -> float:
    """Milliseconds per call of `f` (evaluated), after one warm-up call."""
    mx.eval(f())
    mx.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    mx.synchronize()
    return (time.perf_counter() - start) / n * 1e3


def ceilings(dtype: mx.Dtype) -> tuple[float, float]:
    """(GB/s of a large matrix-vector product, TFLOPS of a 4096³ matrix product), best of
    three: the machine's practical ceilings for the decoder and the encoder."""
    w = mx.random.normal((40960, 1280)).astype(dtype)
    x = mx.random.normal((1, 1280)).astype(dtype)
    a = mx.random.normal((4096, 4096)).astype(dtype)
    mx.eval(w, x, a)
    gbs = max(w.nbytes / bench(lambda: x @ w.T) / 1e6 for _ in range(3))
    tflops = max(2 * 4096**3 / bench(lambda: a @ a) / 1e9 for _ in range(3))
    return gbs, tflops


def linear(x, w, q):
    """`x @ w.T` with `w` plain or `(packed, scales, biases, group, bits)`."""
    if q is None:
        return x @ w.T
    packed, scales, biases, group, bits = w
    return mx.quantized_matmul(x, packed, scales, biases, True, group, bits)


def make_weight(shape, dtype, bits, group):
    w = (mx.random.normal(shape) * 0.02).astype(dtype)
    if not bits:
        return w, w.nbytes
    packed, scales, biases = mx.quantize(w, group, bits)
    return (packed, scales, biases, group, bits), packed.nbytes + scales.nbytes + biases.nbytes


def decoder(dims: str, dtype: mx.Dtype, bits: int | None, group: int, ceiling_gbs: float) -> None:
    d, h, _, layers = DIMS[dims]
    hd = d // h
    print(f"decoder step ({layers} layers{f', q{bits} g{group}' if bits else ''})")
    shapes = [(3 * d, d), (d, d), (d, d), (d, d), (4 * d, d), (d, 4 * d)]  # qkv, out, cross q, out, mlp
    weights, nbytes = [], 0
    for _ in range(layers):
        layer = []
        for shape in shapes:
            w, n = make_weight(shape, dtype, bits, group)
            layer.append((w, shape))
            nbytes += n
        weights.append(layer)
    emb, emb_bytes = make_weight((VOCAB, d), dtype, bits, group)
    x = mx.random.normal((1, 1, d)).astype(dtype)
    x4 = mx.random.normal((1, 1, 4 * d)).astype(dtype)
    mx.eval(weights, emb, x, x4)
    q = bits

    def linears():
        return [linear(x4 if shape[1] == 4 * d else x, w, q) for layer in weights for w, shape in layer]

    ms = bench(linears)
    achieved = nbytes / ms / 1e6
    print(f"  linear layers       {ms:7.2f} ms  {achieved:5.0f} GB/s ({achieved / ceiling_gbs:4.0%} of ceiling)")
    ms = bench(lambda: linear(x, emb, q))
    print(f"  logits              {ms:7.2f} ms  {emb_bytes / ms / 1e6:5.0f} GB/s")

    qv = mx.random.normal((1, h, 1, hd)).astype(dtype)
    self_kv = [mx.random.normal((1, h, CTX, hd)).astype(dtype) for _ in range(2)]
    cross_kv = [mx.random.normal((1, h, AUDIO, hd)).astype(dtype) for _ in range(2)]
    cross_strided = [mx.random.normal((1, AUDIO, d)).astype(dtype) for _ in range(2)]
    mask = mx.where(mx.arange(CTX) <= 10, 0.0, -mx.inf).astype(dtype).reshape(1, 1, 1, CTX)
    mx.eval(qv, self_kv, cross_kv, cross_strided, mask)
    sdpa = mx.fast.scaled_dot_product_attention
    ms = bench(lambda: [sdpa(qv, *self_kv, scale=hd**-0.5, mask=mask) for _ in range(layers)])
    print(f"  self-attention      {ms:7.2f} ms")
    ms = bench(lambda: [sdpa(qv, *cross_kv, scale=hd**-0.5) for _ in range(layers)])
    print(f"  cross-attention     {ms:7.2f} ms (head-major K/V)")

    def strided():
        k, v = (c.reshape(1, AUDIO, h, hd).transpose(0, 2, 1, 3) for c in cross_strided)
        return [sdpa(qv, k, v, scale=hd**-0.5) for _ in range(layers)]

    print(f"  cross-attention     {bench(strided):7.2f} ms (time-major K/V, transposed views)")

    stacked = mx.random.normal((layers, 1, CTX, d)).astype(dtype)
    new = mx.random.normal((1, 1, d)).astype(dtype)
    write = (mx.arange(CTX) == 10).reshape(1, CTX, 1)
    mx.eval(stacked, new, write)
    ms = bench(lambda: [mx.stack([mx.where(write, new, stacked[i]) for i in range(layers)]) for _ in range(2)])
    print(f"  cache where+stack   {ms:7.2f} ms  (rewrites {2 * stacked.nbytes / 2**20:.0f} MiB)")

    caches = [mx.random.normal((1, h, CTX, hd)).astype(dtype) for _ in range(2 * layers)]
    update = mx.random.normal((1, h, 1, hd)).astype(dtype)
    offset = mx.array([10], dtype=mx.int32)
    mx.eval(caches, update)

    def in_place():
        nonlocal caches
        caches = [mx.slice_update(c, update, offset, (2,)) for c in caches]
        return caches

    ms = bench(in_place)
    print(f"  cache slice_update  {ms:7.2f} ms  (per-layer caches, donated)")


def encoder(dims: str, dtype: mx.Dtype, bits: int | None, group: int, ceiling_tflops: float) -> None:
    d, h, layers, dec_layers = DIMS[dims]
    hd = d // h
    print(f"encoder window ({layers} layers)")
    x = mx.random.normal((1, AUDIO, d)).astype(dtype)
    qkv, _ = make_weight((3 * d, d), dtype, bits, group)
    out, _ = make_weight((d, d), dtype, bits, group)
    w1, _ = make_weight((4 * d, d), dtype, bits, group)
    w2, _ = make_weight((d, 4 * d), dtype, bits, group)
    kv, _ = make_weight((2 * d, d), dtype, bits, group)
    mx.eval(x, qkv, out, w1, w2, kv)
    sdpa = mx.fast.scaled_dot_product_attention
    q = bits

    def attention():
        y = linear(x, qkv, q).reshape(1, AUDIO, 3, h, hd).transpose(2, 0, 3, 1, 4)
        o = sdpa(y[0], y[1], y[2], scale=hd**-0.5).transpose(0, 2, 1, 3).reshape(1, AUDIO, d)
        return linear(o, out, q)

    def mlp():
        y = linear(x, w1, q)
        return linear(0.5 * y * (1 + mx.erf(y / math.sqrt(2))), w2, q)

    heads = mx.random.normal((1, h, AUDIO, hd)).astype(dtype)
    mx.eval(heads)
    flops = layers * (2 * AUDIO * d * 4 * d + 2 * 2 * AUDIO * d * 4 * d + 4 * h * AUDIO * AUDIO * hd)
    a, s, m = (
        bench(attention) * layers,
        bench(lambda: sdpa(heads, heads, heads, scale=hd**-0.5)) * layers,
        bench(mlp) * layers,
    )
    c = bench(lambda: [linear(x, kv, q) for _ in range(dec_layers)])
    total = a + m + c
    print(f"  attention blocks    {a:7.0f} ms  (sdpa {s:.0f} ms)")
    print(f"  MLP blocks          {m:7.0f} ms")
    print(f"  cross K/V           {c:7.0f} ms  ({dec_layers} fused [2D, D] products)")
    achieved = flops / total / 1e9
    print(f"  total               {total:7.0f} ms  {achieved:.1f} TFLOPS ({achieved / ceiling_tflops:4.0%} of ceiling)")
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    mx.eval(sdpa(heads, heads, heads, scale=hd**-0.5))
    print(
        f"  sdpa 1500×1500 peak +{(mx.get_peak_memory() - before) / 2**20:.0f} MiB "
        f"(score matrix would be {h * AUDIO * AUDIO * heads.itemsize / 2**20:.0f} MiB)"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-profile", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(required=True)
    whisper = sub.add_parser("whisper")
    whisper.add_argument("--dims", choices=sorted(DIMS), default="large-v3")
    whisper.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    whisper.add_argument("--bits", type=int, choices=[4, 8])
    whisper.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    whisper.add_argument("--part", choices=["decoder", "encoder", "both"], default="both")
    args = parser.parse_args(argv)
    mx.set_default_device(mx.gpu)
    dtype = getattr(mx, args.dtype)
    gbs, tflops = ceilings(dtype)
    print(f"ceilings ({args.dtype}): {gbs:.0f} GB/s matrix-vector, {tflops:.1f} TFLOPS matrix product")
    if args.part in ("decoder", "both"):
        decoder(args.dims, dtype, args.bits, args.group_size, gbs)
    if args.part in ("encoder", "both"):
        encoder(args.dims, dtype, args.bits, args.group_size, tflops)


if __name__ == "__main__":
    main()
