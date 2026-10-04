"""The transducers' int8 decoder step (`transcribe_models.native_decoder`,
`docs/spec/native-decoder.md`): its arithmetic, the weights file, and the step against
float32."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from transcribe_models import native_decoder as nd


def test_exp_is_within_a_few_ulps() -> None:
    x = np.linspace(-87, 88, 400_001, dtype=np.float32)
    want = np.exp(x.astype(np.float64))
    assert (np.abs(nd.exp(x) - want) / want).max() < 3e-7
    assert nd.exp(np.float32(0)) == 1
    assert nd.exp(np.float32(-200)) == nd.exp(np.float32(-87))  # clamped
    t = np.linspace(-10, 10, 2001, dtype=np.float32)
    assert np.abs(nd.tanh(t) - np.tanh(t.astype(np.float64))).max() < 3e-7


def test_constants_are_the_specified_bits() -> None:
    bits = [int(np.float32(c).view(np.uint32)) for c in (nd.LOG2E, nd.LN2_HI, nd.LN2_LO, *nd.EXP_POLY)]
    assert bits[:3] == [0x3FB8AA3B, 0x3F318000, 0xB95E8083]
    assert bits[3:] == [0x3AB60B61, 0x3C088889, 0x3D2AAAAB, 0x3E2AAAAB, 0x3F000000, 0x3F800000, 0x3F800000]


def test_quantizes_ties_to_even() -> None:
    q, s = nd.quantize(np.array([127.0, -63.5, 0.5, 1.5, 2.5], np.float32))
    assert s == 1 and q.tolist() == [127, -64, 0, 2, 2]
    q, s = nd.quantize(np.zeros(4, np.float32))
    assert s == 1 and not q.any()
    rows, scales = nd.quantize_rows(np.array([[2.0, -1.0], [0.0, 0.0]], np.float32))
    assert rows.tolist() == [[127, -64], [0, 0]] and scales.tolist() == [np.float32(2 / 127), 1.0]


def test_products_are_exact() -> None:
    rng = np.random.default_rng(0)
    q = rng.integers(-127, 128, (5, 1280)).astype(np.int8)
    x = rng.integers(-127, 128, 1280).astype(np.int8)
    m = nd.Matrix(q, np.linspace(0.5, 1.5, 5, dtype=np.float32))
    sums = (q.astype(np.int64) @ x.astype(np.int64)).astype(np.float32)
    np.testing.assert_array_equal(m.apply(x, np.float32(0.25)), (sums * m.scale) * np.float32(0.25))


def random_decoder(layers: int = 2, labels: int = 33, hidden: int = 64, outputs: int = 38) -> dict:
    g = torch.Generator().manual_seed(0)
    sd = {"decoder.prediction.embed.weight": torch.randn(labels, hidden, generator=g) / 2}
    sd["decoder.prediction.embed.weight"][-1] = 0  # blank
    for layer in range(layers):
        for kind in ("ih", "hh"):
            sd[f"decoder.prediction.dec_rnn.lstm.weight_{kind}_l{layer}"] = (
                torch.randn(4 * hidden, hidden, generator=g) / 8
            )
            sd[f"decoder.prediction.dec_rnn.lstm.bias_{kind}_l{layer}"] = torch.randn(4 * hidden, generator=g) / 10
    sd["joint.pred.weight"] = torch.randn(hidden, hidden, generator=g) / 8
    sd["joint.pred.bias"] = torch.randn(hidden, generator=g) / 10
    sd["joint.joint_net.2.weight"] = torch.randn(outputs, hidden, generator=g) / 8
    sd["joint.joint_net.2.bias"] = torch.randn(outputs, generator=g) / 10
    return sd


def float32_step(sd: dict, label: int, h, c, frame: np.ndarray):
    x = sd["decoder.prediction.embed.weight"][label]
    hs, cs = [], []
    r = "decoder.prediction.dec_rnn.lstm"
    for layer in range(len(h)):
        gates = sd[f"{r}.weight_ih_l{layer}"] @ x + sd[f"{r}.bias_ih_l{layer}"]
        gates = gates + sd[f"{r}.weight_hh_l{layer}"] @ h[layer] + sd[f"{r}.bias_hh_l{layer}"]
        i, f, g, o = gates.chunk(4)
        c_new = torch.sigmoid(f) * c[layer] + torch.sigmoid(i) * torch.tanh(g)
        x = torch.sigmoid(o) * torch.tanh(c_new)
        hs.append(x)
        cs.append(c_new)
    z = torch.relu(torch.from_numpy(frame) + sd["joint.pred.weight"] @ x + sd["joint.pred.bias"])
    return (sd["joint.joint_net.2.weight"] @ z + sd["joint.joint_net.2.bias"]).numpy(), torch.stack(hs), torch.stack(cs)


def test_weights_file_round_trips(tmp_path: Path) -> None:
    sd = random_decoder()
    path = nd.write_decoder(tmp_path / "decoder.safetensors", sd, exact_rows=5)
    tensors = nd.read_safetensors(path)
    assert tensors["embed.q"].dtype == np.int8 and tensors["embed.q"].shape == (33, 64)
    assert tensors["lstm.1.bias"].shape == (256,) and "lstm.2.bias" not in tensors
    np.testing.assert_array_equal(tensors["joint.exact"], sd["joint.joint_net.2.weight"][-5:].numpy())
    raw = path.read_bytes()
    assert (8 + int.from_bytes(raw[:8], "little")) % 8 == 0  # data aligned to 8 bytes


def test_step_follows_float32(tmp_path: Path) -> None:
    sd = random_decoder()
    decoder = nd.Decoder(nd.write_decoder(tmp_path / "decoder.safetensors", sd, exact_rows=5))
    state, h, c = decoder.initial_state(), torch.zeros(2, 64), torch.zeros(2, 64)
    rng = np.random.default_rng(1)
    for step in range(20):
        frame = rng.standard_normal(64).astype(np.float32)
        g, after = decoder.predict(step % 32, state)
        logits = decoder.joint_logits(frame, g)
        want, h, c = float32_step(sd, step % 32, h, c, frame)
        assert np.abs(logits - want).max() < 0.05 * np.abs(want).max()
        # The float32 rows: the joint's last rows on the step's own (unquantized) joint input.
        z = np.maximum(frame.astype(np.float64) + g, 0)
        rows = sd["joint.joint_net.2.weight"][-5:].double().numpy() @ z + sd["joint.joint_net.2.bias"][-5:].numpy()
        np.testing.assert_allclose(logits[-5:], rows, rtol=1e-5, atol=1e-6)
        assert np.array_equal(decoder.joint_logits(frame, g), logits)  # deterministic
        state = after
