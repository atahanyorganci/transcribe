# Spike: loading a multifunction model's functions when they are needed

Evidence for [DARWIN-0004](../../packages/model-darwin/docs/decisions/DARWIN-0004-lazy-functions.md).
Every model loads and warms all functions (encoder lengths) at load time; on the Neural
Engine each function holds its own copy of the weights. The spike measures what one
function costs in Neural Engine memory and time, loaded alone, unloaded by Core ML, dropped,
and loaded on demand.

## Files

- `src/main.rs` (`lazy-functions-spike`): `<model.mlmodelc> <function>...` on `--units`.
  Default mode, per function in order: load (time, memory), first prediction on zeros,
  second prediction; then the first function alone every 50 ms for `--use` seconds; then
  every other function called once more (its cost after Core ML unloaded it); then the
  models dropped one by one. `--prime`: every function loaded, predicted once and dropped;
  the first loaded and kept; then each other function loaded when "requested" (time to its
  first prediction), predicted again, dropped. Memory is `proc_pid_rusage(RUSAGE_INFO_V6)`
  as in `examples/bench.rs`: the footprint and the Neural Engine memory the process owns,
  current and lifetime peak.

```sh
cd spikes/lazy-functions && cargo build --release && cd ../..
B=spikes/lazy-functions/target/release/lazy-functions-spike
$B --units ane models/parakeet-tdt-0.6b-v3/coreml/encoder.mlmodelc audio_80000 audio_160000 audio_240000 audio_480000
$B --prime --units ane models/parakeet-tdt-0.6b-v3/coreml/encoder.mlmodelc audio_80000 audio_160000 audio_240000 audio_480000
```

Core ML compiles a Neural Engine model on the first load per executable path, and its cache
evicts (lesson [REC-L-0004](../../docs/lessons/REC-L-0004-ane-compile-cache.md)): run twice
for warm-cache numbers.

## Results (2026-10-03)

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. Parakeet TDT v3's
encoder (6-bit palettes, 466 MB in the package), warm compile cache:

| Step | 5 s | 10 s | 15 s | 30 s |
|---|---|---|---|---|
| load, ms | 202.8 | 154.0 | 152.5 | 152.6 |
| Neural Engine MiB after the load (cumulative) | 426 | 868 | 1,326 | 1,812 |
| … after the first prediction | 436 | 887 | 1,355 | 1,871 |
| first prediction / second, ms | 22.2 / 9.6 | 29.3 / 15.0 | 30.6 / 25.9 | 92.3 / 86.5 |
| after 15 s calling only the 5 s function: Neural Engine MiB | 436 | | | |
| called again / once more, ms | | 63.1 / 15.4 | 65.6 / 27.6 | 115.4 / 87.3 |
| Neural Engine MiB after dropping (30 s first) | 0 | 436 | 887 | 1,355 |

- Memory is taken at the load, 426–486 MiB per function, though the package stores the
  weights once; a prediction adds 10–60 MiB.
- Core ML unloads idle functions by itself (all but the used one after 15 s); a call after
  that costs 28–48 ms more than a warm one. Dropping the model frees its memory within 0.5 s.
- First loads in a new executable (cold cache): 11.7, 10.8, 12.2 and 14.9 s. During those,
  Neural Engine memory stayed at one function: the previous function, idle for more than
  10 s, had been unloaded.

`--prime` (load, predict, drop each function; keep the 5 s one), warm cache:

| Step | ms | Neural Engine MiB | peak |
|---|---|---|---|
| prime 5 s / 10 s / 15 s / 30 s (load and first prediction) | 227.6 / 185.0 / 191.8 / 242.5 | 436 … 516 | 516 |
| load and keep 5 s | 162.1 | 436 | 516 |
| total load | 1,012 | | |
| requested 10 s: load and first prediction (second: 14.4) | 168.7 | 887 | 887 |
| requested 15 s (second: 25.9) | 234.7 | 904 | 904 |
| requested 30 s (second: 87.0) | 303.4 | 951 | 951 |
| after dropping a requested function (0.5 s) | | 436 | |

Eager loading (today) peaks at 1,871 MiB in about the same total time (bench: 0.9 s).

Cohere Transcribe's `encoder_0` (one of four segments; 3 lengths), warm cache: loads 105.9,
69.4, 72.2 ms; Neural Engine 337, 701, 1,097 MiB after the loads, 1,165 MiB after the
predictions; first / second prediction 27.6 / 12.6, 40.9 / 23.6, 79.3 / 71.2 ms; cold first
loads 7.5, 7.9, 9.9 s.

The compile cache evicts: compiling Cohere's `encoder_0` (three functions) from the same
executable evicted Parakeet's 30 s function, whose next load took 15.5 s.

Whisper prompt models (`spikes/whisper-prompt`, one function): large-v3-turbo 114 MiB,
large-v3 575 MiB of Neural Engine memory, as large as the decoders' weights.
