---
id: REC-0023
status: proposed
provenance:
  - PLAN-cli.md (branch feat/cli): `transcribe models` would list languages and streaming
  - user, 2026-10-03: skip languages in the CLI for now; record the packaging question as open
  - issue #3 (manifest capabilities for a model picker), REC-0022 (catalog format 1)
  - user, 2026-10-03: add them to the catalog (format 2, REC-0025)
supersedes: []
superseded-by: []
---

# REC-0023: Where a package's capabilities (languages, streaming, translation) are published for model pickers

## Question

A model picker (the CLI's `transcribe models`, an app's settings) lists packages before
downloading them. The catalog ([catalog.md](../spec/catalog.md), format 1) has each
package's name, size, architecture and license, but not what it can do: its languages,
whether it streams natively or by re-transcription, whether it translates. Those live in
each architecture's `config.json` (or follow from the architecture), which means a download
and an architecture-specific reader. Where should they be published, and in what shape?

## Options

- **A. Optional catalog fields:** `languages` (ISO 639-1 codes), `streaming`
  (`native` / `retranscribe`), `translate`, maybe `timestamps`, written by
  `transcribe-publish` from the package's config. Format 1 allows optional fields; packages
  and their hashes don't change, only `catalog.json`.
- **B. Manifest capabilities (issue #3):** the same fields as optional manifest fields, which
  the catalog copies. One source of truth inside the package, but every manifest changes, so
  every package is re-published (new commits, new catalog entries).
- **C. Readers fetch `config.json`:** a picker downloads each package's manifest and config
  (1–5 KB each) and reads them per architecture. No format change, but every reader knows
  every architecture's config, and listing needs the network.
- **D. Nothing published:** apps hard-code what they show.

## Decision

A, as fields of the models in catalog format 2 ([REC-0025](REC-0025-catalog-repository.md),
user 2026-10-03): `languages` (the model's codes: ISO 639-1, or ISO 639-3 where Whisper uses
it), `streaming` (`native` or `retranscription`) and `translate` (to English).

## Consequences

- `transcribe-publish` derives them when it writes the catalog: `languages` from the config
  (Whisper's code-to-token map, the others' lists), `streaming` from the architecture
  (`nemotron-rnnt` is native), `translate` from Whisper's `multilingual`.
- Pickers (`transcribe models`, apps) show them without downloading packages.
- They describe the model, so they sit on the model, not its variants; a runtime that doesn't
  implement native streaming yet still lists the model as `native` and streams it as it can.
- More capabilities are optional fields: no new format.

## Evidence

What the packages' configs hold today (2026-10-03, the 14 published packages):

| Architecture | Packages | `config.json` | Languages field | Streaming | Translation |
|---|---|---|---|---|---|
| `whisper` | 9 | 1.6–3.3 KB | `languages`: code → token id (1 for `.en`, 99 or 100) | re-transcription | multilingual checkpoints |
| `parakeet-tdt` | 2 | 0.7–1.0 KB | `languages`: list (1, 25) | re-transcription | no |
| `nemotron-rnnt` | 2 | 0.8–4.6 KB | `languages`: list (1, 28) | native | no |
| `cohere-asr` | 1 | 4.7 KB | `languages`: list (14) | re-transcription | no |
