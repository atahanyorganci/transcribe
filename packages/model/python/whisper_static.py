"""Static-shape Whisper graphs shared by the ONNX export and the PyTorch benchmarks.

The OpenAI checkpoint is split into two graphs with fixed shapes:

* `Encoder`: log-mel `[B, n_mels, 3000]` -> per-layer cross-attention keys/values
  `[n_text_layer, B, 1500, n_text_state]`. The cross-attention K/V projections are
  folded into the encoder so the decoder never recomputes them.
* `DecoderStep`: one token per call with a preallocated self-attention KV cache of
  `n_text_ctx` (448) positions. The cache is updated with a positional `Where` and
  attention is masked additively, so no tensor shape depends on the decoding step.
  This keeps the graph friendly to ahead-of-time compilers, autotuners and ONNX
  importers (no dynamic `Slice`/`ScatterND`).

Indices (`tokens`, `offset`) are int32: that is Burn's default int type, WGSL has no
64-bit integers, and the CubeCL CPU backend fails to compile fused int64 kernels.

Both modules reuse the parameters of `whisper.Whisper`, so every framework runs the
same weights and the same arithmetic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
import whisper
from torch import Tensor, nn

INDEX_DTYPE = torch.int32


@dataclass(frozen=True)
class Special:
    """Special token ids needed to drive greedy decoding."""

    sot: int
    eot: int
    no_timestamps: int
    prompt: tuple[int, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def load(name: str = "tiny.en", device: str = "cpu") -> whisper.Whisper:
    """Load an OpenAI Whisper checkpoint in f32, in eval mode."""
    model = whisper.load_model(name, device=device)
    return model.float().eval()


def special_tokens(model: whisper.Whisper) -> Special:
    tokenizer = whisper.tokenizer.get_tokenizer(
        model.is_multilingual,
        num_languages=model.num_languages,
        language="en" if model.is_multilingual else None,
        task="transcribe" if model.is_multilingual else None,
    )
    return Special(
        sot=tokenizer.sot,
        eot=tokenizer.eot,
        no_timestamps=tokenizer.no_timestamps,
        prompt=tuple(tokenizer.sot_sequence_including_notimestamps),
    )


def decode_text(model: whisper.Whisper, tokens: list[int]) -> str:
    tokenizer = whisper.tokenizer.get_tokenizer(
        model.is_multilingual, num_languages=model.num_languages
    )
    return tokenizer.decode([t for t in tokens if t < tokenizer.eot])


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    n_head: int,
    mask: Tensor | None = None,
    sdpa: bool = False,
) -> Tensor:
    """Multi-head attention over `[B, T, D]` projections."""
    b, tq, d = q.shape
    tk = k.shape[1]
    hd = d // n_head
    q = q.view(b, tq, n_head, hd).transpose(1, 2)
    k = k.view(b, tk, n_head, hd).transpose(1, 2)
    v = v.view(b, tk, n_head, hd).transpose(1, 2)
    if sdpa:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        w = (q @ k.transpose(-1, -2)) * (hd**-0.5)
        if mask is not None:
            w = w + mask
        o = w.softmax(dim=-1) @ v
    return o.transpose(1, 2).reshape(b, tq, d)


class Encoder(nn.Module):
    def __init__(self, model: whisper.Whisper, sdpa: bool = False):
        super().__init__()
        encoder = model.encoder
        self.n_head = model.dims.n_audio_head
        self.sdpa = sdpa
        self.conv1 = encoder.conv1
        self.conv2 = encoder.conv2
        self.register_buffer(
            "positional_embedding", encoder.positional_embedding.clone(), persistent=False
        )
        self.blocks = encoder.blocks
        self.ln_post = encoder.ln_post
        self.cross_key = nn.ModuleList(b.cross_attn.key for b in model.decoder.blocks)
        self.cross_value = nn.ModuleList(b.cross_attn.value for b in model.decoder.blocks)

    def forward(self, mel: Tensor) -> tuple[Tensor, Tensor]:
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1) + self.positional_embedding
        for block in self.blocks:
            h = block.attn_ln(x)
            a = attention(
                block.attn.query(h),
                block.attn.key(h),
                block.attn.value(h),
                self.n_head,
                sdpa=self.sdpa,
            )
            x = x + block.attn.out(a)
            x = x + block.mlp(block.mlp_ln(x))
        x = self.ln_post(x)
        cross_k = torch.stack([key(x) for key in self.cross_key])
        cross_v = torch.stack([value(x) for value in self.cross_value])
        return cross_k, cross_v


class DecoderStep(nn.Module):
    def __init__(self, model: whisper.Whisper, sdpa: bool = False):
        super().__init__()
        decoder = model.decoder
        self.n_head = model.dims.n_text_head
        self.n_ctx = model.dims.n_text_ctx
        self.sdpa = sdpa
        self.token_embedding = decoder.token_embedding
        self.positional_embedding = decoder.positional_embedding
        self.ln = decoder.ln
        self.attn_ln = nn.ModuleList(b.attn_ln for b in decoder.blocks)
        self.attn = nn.ModuleList(b.attn for b in decoder.blocks)
        self.cross_attn_ln = nn.ModuleList(b.cross_attn_ln for b in decoder.blocks)
        self.cross_query = nn.ModuleList(b.cross_attn.query for b in decoder.blocks)
        self.cross_out = nn.ModuleList(b.cross_attn.out for b in decoder.blocks)
        self.mlp_ln = nn.ModuleList(b.mlp_ln for b in decoder.blocks)
        self.mlp = nn.ModuleList(b.mlp for b in decoder.blocks)
        self.register_buffer(
            "positions", torch.arange(self.n_ctx, dtype=INDEX_DTYPE), persistent=False
        )

    def forward(
        self,
        tokens: Tensor,  # [B, 1] int32
        offset: Tensor,  # [1] int32, position of `tokens`
        self_k: Tensor,  # [L, B, n_ctx, D]
        self_v: Tensor,  # [L, B, n_ctx, D]
        cross_k: Tensor,  # [L, B, 1500, D]
        cross_v: Tensor,  # [L, B, 1500, D]
    ) -> tuple[Tensor, Tensor, Tensor]:
        # `index_select` exports as `Gather`; `pos[offset]` would export as `GatherND`, whose
        # burn-onnx 0.21 codegen leaves the output rank un-inferable.
        x = self.token_embedding(tokens) + self.positional_embedding.index_select(0, offset)
        # Full-shape mask: burn-ndarray's `mask_where` broadcasts the values to the mask
        # but not the mask itself, so a `[1, n_ctx, 1]` mask would fail there.
        write = (self.positions == offset).view(1, self.n_ctx, 1).expand_as(self_k[0])
        mask = torch.where(self.positions <= offset, 0.0, float("-inf"))
        mask = mask.view(1, 1, 1, self.n_ctx)

        new_k, new_v = [], []
        for i, attn in enumerate(self.attn):
            h = self.attn_ln[i](x)
            k = torch.where(write, attn.key(h), self_k[i])
            v = torch.where(write, attn.value(h), self_v[i])
            new_k.append(k)
            new_v.append(v)
            a = attention(attn.query(h), k, v, self.n_head, mask=mask, sdpa=self.sdpa)
            x = x + attn.out(a)

            h = self.cross_attn_ln[i](x)
            a = attention(
                self.cross_query[i](h), cross_k[i], cross_v[i], self.n_head, sdpa=self.sdpa
            )
            x = x + self.cross_out[i](a)
            x = x + self.mlp[i](self.mlp_ln[i](x))

        x = self.ln(x)
        logits = x @ self.token_embedding.weight.T
        return logits, torch.stack(new_k), torch.stack(new_v)


def empty_cache(model: whisper.Whisper, batch: int = 1, device="cpu") -> tuple[Tensor, Tensor]:
    d = model.dims
    shape = (d.n_text_layer, batch, d.n_text_ctx, d.n_text_state)
    return torch.zeros(shape, device=device), torch.zeros(shape, device=device)


@torch.inference_mode()
def greedy_decode(
    model: whisper.Whisper,
    encoder: Encoder,
    step: DecoderStep,
    mel: Tensor,
    special: Special,
    max_tokens: int = 128,
    stop_at_eot: bool = True,
) -> tuple[list[int], Tensor]:
    """Reference greedy decoding (batch 1). Returns generated tokens and all step logits."""
    device = mel.device
    cross_k, cross_v = encoder(mel)
    self_k, self_v = empty_cache(model, mel.shape[0], device)

    fed = list(special.prompt)
    generated: list[int] = []
    all_logits = []
    offset = 0
    while True:
        token = torch.tensor([[fed[offset]]], dtype=INDEX_DTYPE, device=device)
        position = torch.tensor([offset], dtype=INDEX_DTYPE, device=device)
        logits, self_k, self_v = step(token, position, self_k, self_v, cross_k, cross_v)
        all_logits.append(logits[0, -1])
        offset += 1
        if offset < len(fed):
            continue  # still consuming the prompt
        next_token = int(logits[0, -1].argmax())
        if (stop_at_eot and next_token == special.eot) or len(generated) >= max_tokens:
            break
        generated.append(next_token)
        fed.append(next_token)
    return generated, torch.stack(all_logits)
