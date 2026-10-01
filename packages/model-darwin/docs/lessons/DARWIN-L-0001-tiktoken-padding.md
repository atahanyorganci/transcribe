---
id: DARWIN-L-0001
status: graduated
graduated-to: packages/model-darwin/src/whisper/vocab.rs (decodes_bytes_and_skips_special_tokens)
provenance:
  - commit f294261 (Vocab::parse)
---

# Whisper's multilingual vocabulary contains a token line that is only base64 padding

## What happened

`vocab.tiktoken` has one `<base64 token bytes> <rank>` line per token. The multilingual
vocabulary has the line `= 50256`, which a strict base64 decoder (the `base64` crate's
`STANDARD` engine) rejects. Expected: every line holds a valid base64 encoding of at least
one byte.

## Why

The line encodes an empty token as `=`: padding with no data, which strict decoders reject.
Python's `base64.b64decode`, which tiktoken and openai-whisper use, accepts it and returns
empty bytes, so the token decodes to no text.

## Rule

A tiktoken line whose encoded part is only `=` padding is an empty token, as Python decodes
it.

## Graduated

`Vocab::parse` treats padding-only lines as empty tokens, and
`decodes_bytes_and_skips_special_tokens` parses a vocabulary with such a line (`= 4`) and
asserts that it decodes to empty text.
