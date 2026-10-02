---
name: spec
description: Spec is a living document that describes the contract between a package and its users, in terms of services, layers and applications.
---

Each package has a `docs/SPEC.md`, a living document that describes the contract between the package and its users. The vocabulary comes from `effect` (services, layers, applications); this repository is Rust and Python, so the terms map as below.

## Rules

A package can contain none or multiple services, layers and applications. Sections a package doesn't have are skipped.

**Services** define a contract between users and implementors: in Rust a trait (`Transcriber`), or a component with its own invariants that users build on (the decoder state in `Whisper`). A service abstracts over functionality that can be tested independently, may be implemented in multiple ways or places, or mocked in tests. For example `Transcriber` is a service: `Whisper` implements it on Core ML, and another runtime or a test implementation could too.

**Layers** produce a concrete implementation of a service: in Rust the type and its constructor (`Whisper::load(dir, options) -> Whisper`, which implements `Transcriber`). A package can contain multiple layers for the same service.

**Applications** have entry points that end users interact with: binaries, examples and CLIs (`transcribe-export`, `examples/bench.rs`). Describe the entry points, their configuration and their dependencies.

**API** is for library packages whose contract is a set of types and functions rather than services (for example the Core ML bindings in `transcribe-coreml`). List what users call and the invariants they rely on (threading, errors, versions), not every function.

`SPEC.md` doesn't contain implementation details such as wire formats or algorithms. Those go to `${repoRoot}/packages/<package-name>/docs/spec/**/*.md`. A contract that two packages implement together (for example the model package format, written in Python and read in Rust) goes to `${repoRoot}/docs/spec/**/*.md`, and both packages' specs link to it.

## Template

```md
# `<crate-or-distribution-name>` - _Package Summary_

_Package description around 2-3 sentences_

## Services

### `Transcriber`

_Description of `Transcriber` service. What does it abstract over?_

## Layers

### `Whisper`

_Summary of `Whisper` implementation, how does it implement `Transcriber` service?_

## API

_The types and functions users call, and the invariants they rely on._

## Application

_Description of the application. What are the entry points? What are configurations? What are the dependencies?_
```
