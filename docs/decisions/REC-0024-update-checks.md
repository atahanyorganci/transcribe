---
id: REC-0024
status: superseded
provenance:
  - PLAN-cli.md (branch feat/cli): `transcribe models` checks for updates, `transcribe pull`
    downloads them
  - user, 2026-10-03: check for updates on Hugging Face; option C chosen
  - REC-0022 (one repository per package under `yorganci`, the catalog)
supersedes: []
superseded-by: [REC-0025]
---

# REC-0024: The CLI finds updates on Hugging Face: the organization's listing, then each installed package's manifest on `main`

## Question

REC-0022 pins every package to a commit in `catalog.json`, which is embedded in a binary,
so an updated package would reach CLI users only with a new binary. The packages are public
repositories under `yorganci`, so the CLI can ask the Hub. How does `transcribe models` find
updates and new packages, what does `transcribe pull` install, and how does an older binary
avoid a package it can't run?

## Options

- **A. The embedded catalog only:** no network in `models`; updates arrive with a new
  binary.
- **B. Each installed repository's `main`:** one `HEAD` of `resolve/main/manifest.json` per
  installed package. Exact (the manifest's blob hash), but no discovery of new packages.
- **C. The organization's listing, then B:** one API call lists every repository under
  `yorganci` with `main`'s commit; a `HEAD` of the manifest tells whether an installed
  package changed; a repository the binary doesn't know is a new package.
- **D. A catalog repository on the Hub** (`yorganci/transcribe-catalog`) that
  `transcribe-publish` updates after the packages: one conditional request, hashes pinned,
  a release step; one more repository and publishing step.

## Decision

C (user, 2026-10-03). Superseded the same day by [REC-0025](REC-0025-catalog-repository.md):
a catalog repository on the Hub (option D, extended to every platform).

- **`transcribe models`:** lists the organization's repositories
  (`GET /api/models?author=yorganci&expand[]=sha`). For each installed package,
  `HEAD https://huggingface.co/<repo>/resolve/main/manifest.json`: its `x-linked-etag` is
  the git blob SHA-1 of the manifest on `main`; if it differs from the installed manifest's
  (`sha1("blob <len>\0" + bytes)`), an update is available. A commit that changes only the
  card leaves the manifest, and so the status, unchanged. A repository the embedded catalog
  doesn't list is a new package; its manifest (a few KB) gives its name, size, license and
  format.
- **`transcribe pull`:** installs `main` as of the check, pinned to that commit
  (`x-repo-commit`) for the whole download, after checking compatibility: the manifest's
  `format` is one the binary reads, its `architecture` one it runs, and the config's
  `coreml_version` one that architecture's loader accepts (the config is fetched before the
  models). Otherwise: `this version of <name> needs a newer transcribe`, and the installed
  version stays.
- **The embedded catalog** stays: offline listings and names, the sizes and licenses of known
  packages, and the fallback when the Hub can't be reached (with a note).
- **Publishing:** what is on `main` is live for CLI users. An incompatible package change
  raises the manifest `format` or the architecture's `coreml_version`, so older binaries
  detect it (as REC-0018 and the architecture specs already require).

## Consequences

- `transcribe models` makes one API request and one `HEAD` per installed package (in
  parallel), within the anonymous limits (500 API and 3,000 resolver requests per 5 minutes
  per IP). Unreachable: the embedded catalog with `offline: …`.
- The integrity of an update rests on HTTPS and the manifest's hashes from the same commit,
  not on a hash pinned in the binary: write access to `yorganci` is what publishing trusts.
- A bad upload is live at once; there is no release step. Re-publishing the previous
  manifest rolls back.
- Which repositories count as packages: open (the organization's listing or the
  `yorganci` collection).
- REC-0022's catalog and pinning stay for the embedded catalog and for apps that pin.

## Evidence

Anonymous requests, 2026-10-03:

| Request | Returns | Limit |
|---|---|---|
| `GET /api/models?author=yorganci&expand[]=sha&expand[]=lastModified` | 14 repositories with `main`'s commit in one response; no file hashes | API: 500 / 5 min |
| `GET /api/collections/yorganci/<slug>` | the collection's 14 items (`id`, `position`, `lastModified`), no commits | API: 500 / 5 min |
| `HEAD /<repo>/resolve/main/manifest.json` | 307; `x-repo-commit` (`main`'s commit), `x-linked-etag` (the manifest's git blob SHA-1, equal to the installed manifest's), about 0.28 s | resolvers: 3,000 / 5 min |
| `GET` of the same with `If-None-Match` | 304, no body | resolvers |
| `GET /api/models/<repo>/refs` | branches: `main` only; no tags | API |
