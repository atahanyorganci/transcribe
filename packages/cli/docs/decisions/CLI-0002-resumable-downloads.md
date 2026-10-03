---
id: CATALOG-0001
status: open
provenance:
  - PLAN-cli.md (branch feat/cli)
  - user, 2026-10-03: resuming downloads an open decision
  - REC-0022 evidence (Hub behaviour: 302 to the CDN, 206 for range requests)
supersedes: []
superseded-by: []
---

# CATALOG-0001: Whether and how the downloader resumes interrupted downloads

## Question

Packages are 29 MiB to 1.5 GiB in 17 to 29 files; the largest file is 574 MiB. A dropped
connection, a laptop going to sleep or Ctrl-C interrupts a download. What does the
downloader (`transcribe-catalog`, used by the CLI and apps) keep and continue, and what
starts over?

## Options

- **A. No resume:** a file that fails is downloaded again from its start (with retries);
  an interrupted install leaves a staging directory that the next install deletes, so the
  package downloads again from zero.
- **B. Resume within an install:** a retry continues the failed file with
  `Range: bytes=<n>-` from its partial bytes; an interrupted install still starts over.
- **C. Resume across runs:** the staging directory is keyed by package and catalog
  revision rather than process, kept after an interruption; the next install keeps
  completed, verified files and continues partial ones with `Range`, re-requesting the
  `resolve` URL (the CDN's signed redirect may have expired). Needs the install lock so two
  processes don't share a staging directory.

## Decision

Open.

## Consequences

To be written with the decision: the staging layout in the catalog crate's spec, the
progress reporting of resumed bytes, and tests that interrupt a download.

## Evidence

- The Hub answers range requests on `resolve` URLs with 206, through the CDN redirect
  (REC-0022, checked 2026-10-03).
- Package sizes: 29 MiB (`whisper-tiny.en`) to 1,490 MiB (`cohere-transcribe-03-2026`);
  the largest files are Whisper large-v3's decoder (574 MiB) and encoder (533 MiB) weights.
- A full download of every package took 13–130 s each on the development connection
  (REC-0022).
