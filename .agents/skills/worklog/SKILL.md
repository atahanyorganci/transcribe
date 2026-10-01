---
name: worklog
description: Create or update the WORKLOG.md on a task branch. Where I am, what I tried, what is next, open threads. Use at the start of a session, before ending one, whenever direction changes, or when the user asks for a worklog update.
---

WORKLOG.md is an append only file that captures the state of the task branch. It is used to track the progress of the task and the open threads.

## Rules

- Lives at `${repoRoot}/WORKLOG.md`, is not committed to the repository, and is ignored in `.gitignore`.
- Work happens on task branches (`<type>/<topic>`, e.g. `docs/reorganize`), not on `main`; the worklog describes the current branch.
- It captures the state of the task branch at the time of the writing.
- It contains steps that are backtracked or reverted.
- Captures references to documentation, references to decisions, references to lessons, references to tests.

## Steps

1. If the file exists, read it fully before changing anything. If the file doesn't exist, create it from the template.
2. If the file describes another branch, start a new one: the old branch's state is either merged (in decisions, lessons, specs, issues) or abandoned.
3. Append, don't rewrite: add a dated entry to the relevant sections. Steps that were backtracked or reverted stay, marked as such, with the reason.
4. Before ending a session or merging, move every entry under `## Decisions` to a decision record or the PR description, every surprise to a lesson, and every unfinished work item to a GitHub issue.

## Template

```markdown
# WORKLOG: <branch>

_Description of the task branch in 2-3 sentences._

## Plan

_Detailed plan of the task branch. What are the steps? What are the dependencies? What are the open threads? What are the decisions taken? What are the lessons learned? What are the tests written? What are the documentation written?_

## Open threads

_List of open threads. What are the questions? What are the blockers? What are the dependencies? What are the decisions taken? What are the lessons learned? What are the tests written? What are the documentation written?_

## Decisions

_List of decisions taken on this branch that must reach a decision file or the PR description before merge._

## Next-up

_The next concrete steps, in order._
```
