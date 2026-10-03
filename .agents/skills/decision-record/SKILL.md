---
name: decision-record
description: Write a decision record for the whole repo at `${repoRoot}/docs/decisions/` (prefix REC) or for a package at `packages/${packageName}/docs/decisions/` using the prefix from the table below. Used when a technical decision that has multiple options, consequences, reasoning and evidence needs to be recorded.
---

# /decision-record

## Where it goes

- Everyone must know it to write correct code: `docs/decisions/`, prefix `REC`.

| Scope                                                     | Prefix      |
| --------------------------------------------------------- | ----------- |
| All packages                                              | `REC`       |
| `transcribe-core` (`packages/core`)                       | `CORE`      |
| `transcribe-coreml` (`packages/coreml`)                   | `COREML`    |
| `transcribe-model-darwin` (`packages/model-darwin`)       | `DARWIN`    |
| `transcribe-models` (`packages/models`, Python)           | `MODELS`    |
| `transcribe-cli` (`packages/cli`)                         | `CLI`       |

Retired prefixes (never reused): `MODEL-MLX` (`transcribe-model-mlx`, renamed
`transcribe-models`; its records are `MODELS-*` now), `MLX` (`transcribe-mlx`, deleted with
MLX support; its records are indexed in REC-0017).

A decision that two packages must both follow to stay compatible (for example the model package format, written by `transcribe-models` and read by `transcribe-model-darwin`) is a root `REC` decision.

Prefixes are never reused. When a package is renamed or folded into another, its records keep their slugs and are renumbered under the new prefix, with the rename noted at the end.

## Steps

1. Next id: the highest number in that folder plus one, zero-padded to four. Ids are never reused.
2. File name `ID-slug.md`. The slug is the subject in two or three words, `page-packing`, `c-boundary`, never the sentence; the sentence is the title inside. Lowercase, hyphens. The file never moves after this.
3. Default status is `open` for decisions that are not yet decided. `proposed` is for decisions that are tentatively implemented or is to be implemented in the future. `accepted` is for decisions that are implemented and accepted. `rejected` is for decisions that are not implemented or their implementations are reverted. `superseded` is for decisions that are superseded by a new decision and is no longer relevant.
4. Never edit an `accepted` record's body. Write a successor and cross-link `supersedes` and `superseded-by`.

## The gate for `accepted`

Only a human review can allow a decision to be accepted.

## Evidence is the numbers

The Evidence section carries the tables the decision rests on, in full: the rows measured, before and after, the sign counts. Refused options carry their numbers there too, because a rejection without numbers is not a rejection. Every table of timings names the machine class it was taken on, M1 Max or Zen 5, never a hostname or a path, because a number without its machine is comparable to nothing. Command lines stay out; the provenance links keep them reachable. A promised follow-up decision is filed as its own record with status `open`; ordinary implementation TODOs do not require separate decision records (they are GitHub issues).

## Template

```md
---
id: REC-0000
status: open # `open`, `proposed`, `accepted`, `rejected`, `superseded`
provenance: [] # links: the commits, PRs, or documents this was written from
supersedes: []
superseded-by: []

---

# REC-0000-the-decision _(one sentence: the decision)_

## Question

_What had to be decided, and what forces deciding it now?_

## Options

- **Option A**: _Description of the first option._
- **Option B**: _Description of the second option._

## Decision

_Which option, and the reason the forcing function points at?_

## Consequences

_What the rest of the repo now has to do; what to watch for?_

## Evidence

_Numbers, links, spike tags; appending later is fine_
```
