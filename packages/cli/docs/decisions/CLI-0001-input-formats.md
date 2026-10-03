---
id: CLI-0001
status: open
provenance:
  - PLAN-cli.md (branch feat/cli)
  - user, 2026-10-03: no audio from stdin; supported file formats an open decision; v1
    implements only the most basic formats
supersedes: []
superseded-by: []
---

# CLI-0001: Which audio file formats `transcribe` reads, and how it decodes them

## Question

Every model takes 16 kHz mono float samples. Users have WAV, MP3, M4A (voice memos,
podcasts), FLAC and video files. Which formats does the CLI read, decoded by what, and what
does that add to the binary and its licenses (`cargo deny`: MIT, Apache-2.0, Unicode-3.0,
Zlib)? Audio from stdin is out of scope (user, 2026-10-03).

## Options

- **A. WAV only** (`hound`, already a workspace dependency): any sample rate and channel
  count, mixed to mono and resampled in Rust (a resampler crate or our own windowed sinc).
  Other formats need `ffmpeg -i in -ar 16000 -ac 1 out.wav` first.
- **B. Core Audio formats through AVFoundation** (`objc2-avf-audio`): `AVAudioFile` decodes
  and `AVAudioConverter` mixes to mono and resamples: WAV, AIFF, CAF, MP3, AAC/M4A, ALAC,
  FLAC. Only system frameworks; `objc2-avf-audio` passes the license check.
- **C. B and video containers** (`.mp4`, `.mov`, `.m4v`) through `AVAssetReader`
  (`objc2-av-foundation`): the audio track of a video file.
- **D. Symphonia** (pure Rust decoders): MPL-2.0, not in the license allow-list.
- **E. ffmpeg** (a subprocess or libav bindings): an external install or LGPL/GPL code.

## Decision

Open. v1 implements A, WAV only (user, 2026-10-03: only the most basic formats).

## Consequences

To be written with the decision: the formats the CLI's spec lists, its error for others,
and its tests' fixtures.

## Evidence

- A license check of `objc2-avf-audio` 0.3.2 with the planned CLI dependencies against the
  repository's `deny.toml` passes (2026-10-03).
- Memory: a whole file decoded at 16 kHz float is 230 MB per hour of audio.
