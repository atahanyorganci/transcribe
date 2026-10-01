---
name: lesson
description: Lesson is post-mortem record of a unexpected behavior, bug, undocumented dependency behavior, etc. A piece of knowledge that can only be learned by experience. After solving a difficult problem, write a lesson to capture the knowledge.
---

# /lesson

## Before writing

Does a reasonable and experienced developer would have expected this behavior? If yes, it is not a lesson. Note this is not part of regular development process. It's part of post-mortem process where we are trying to understand why the problem happened and how to prevent it in the future.

## Steps

1. Id: `<PREFIX>-L-<NNNN>`. The prefix comes from the scope table of the `decision-record` skill (`REC` for root, `CORE`, `MLX`, `DARWIN`, `MODEL-MLX`); the number is the highest in that `docs/lessons/` folder plus one, zero-padded to four. Ids are never reused.
2. File `ID-slug.md` in the scope's `${repoRoot}/packages/${packageName}/docs/lessons/`, or `${repoRoot}/docs/lessons/` at root. The slug is the subject in two or three words, `measurement-noise`, `span-table-defects`; the rule is the title inside.
3. Fill `provenance`: links to the PR, issue, commits, or spike tag it came from.
4. If possible, after filing try to encode this information as part of the test suite, lint rule and spec line.

## Template

```markdown
---
id: REC-L-0000
status: active # active | graduated | archived
graduated-to: "" # path to the test, rule, or spec line
provenance: [] # links: the PR, issue, commits, or spike tag it came from
---

# <one sentence: the thing we now know>

## What happened

<the failure, concretely: input, expected, actual>

## Why

<the cause, once known>

## Rule

<the sentence a test or a spec line will enforce>

## Why it is not a test yet

<required while it is not; on graduation this section becomes `## Graduated`, naming the test and what it asserts>
```
