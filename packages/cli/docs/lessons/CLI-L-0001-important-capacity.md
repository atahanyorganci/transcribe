---
id: CLI-L-0001
status: graduated
graduated-to: "packages/cli/src/store.rs::tests::free_space_is_needed_with_a_margin_unless_unknown"
provenance:
  - branch feat/nix-package (nix/pkgs/transcribe.nix), 2026-10-03
---

# Foundation's capacity for important usage answers 0, not an error, where its service can't be reached: in a Nix build it made `pull` refuse every install

## What happened

The CLI checks free space before a download against the volume's capacity for important
usage (`NSURLVolumeAvailableCapacityForImportantUsageKey`, which counts purgeable space; on
the development Mac it reported 103.5 GB where `df` reported 14.7 GB). Built by Nix
(`nix build .#transcribe`, the builder running as a `_nixbld` user, no sandbox), the CLI's
tests failed: the unit test expecting a positive capacity for `/` failed, and every
`transcribe pull` in the integration tests stopped with
`not enough disk space: 0 MiB needed, 0 MiB available`. The same tests pass in a user's
session.

## Why

The query didn't fail (`resourceValuesForKeys:error:` returned a value): it answered 0. The
important-usage capacity comes from a system service, which a process without a user session
apparently can't reach; Foundation reports that as no capacity rather than as an error. The
volume's plain available capacity (`NSURLVolumeAvailableCapacityKey`, from the file system)
is unaffected.

## Rule

A capacity of 0 for important usage is "unknown": the CLI falls back to the volume's
available capacity (without purgeable space), and checks nothing when that is unknown too.

## Graduated

`free_space_is_needed_with_a_margin_unless_unknown` asserts a positive capacity for a
temporary directory; it runs in the Nix build (`checkPhase`), where the important-usage
query answers 0, so the fallback is exercised there and the normal path everywhere else.
