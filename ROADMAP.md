# Roadmap

The cross-crate view for [mi-for-the-rust-of-us](https://github.com/mi-for-the-rust-of-us): what is shipped, what is next, and the work that belongs to no single crate.

**This file is not the authority on any individual crate.** Each repository keeps its own `CHANGELOG.md`, which is the record of what actually shipped, and each keeps a detailed roadmap of its own (a root `ROADMAP.md`, or `docs/roadmaps/` for hf-fetch-model). This page exists for the questions those files structurally cannot answer: how the six crates constrain each other, and which pieces of work cut across all of them.

## Where things stand

| Crate | Released | MSRV | Next |
|---|---|---|---|
| [candle-mi](https://github.com/mi-for-the-rust-of-us/candle-mi) | [![crates.io](https://img.shields.io/crates/v/candle-mi.svg)](https://crates.io/crates/candle-mi) | [![MSRV](https://img.shields.io/crates/msrv/candle-mi.svg)](https://crates.io/crates/candle-mi) | A padding mask for `PlainTransformer` (shipped in `0.2.4`), so that bidirectional batches can mix lengths, as the constructed-model work asks for it. The `0.3.0` API-ergonomics batch stays parked: every item in it is a breaking change, and they are worth more done together |
| [hf-fetch-model](https://github.com/mi-for-the-rust-of-us/hf-fetch-model) | [![crates.io](https://img.shields.io/crates/v/hf-fetch-model.svg)](https://crates.io/crates/hf-fetch-model) | [![MSRV](https://img.shields.io/crates/msrv/hf-fetch-model.svg)](https://crates.io/crates/hf-fetch-model) | `0.15.0`: a multi-GPU `--check-gpu` matrix, gated on second-GPU hardware |
| [anamnesis](https://github.com/mi-for-the-rust-of-us/anamnesis) | [![crates.io](https://img.shields.io/crates/v/anamnesis.svg)](https://crates.io/crates/anamnesis) | [![MSRV](https://img.shields.io/crates/msrv/anamnesis.svg)](https://crates.io/crates/anamnesis) | `0.8.0`: Python bindings (Phase 8). Then `0.8.5`: Lethe encode completion |
| [hypomnesis](https://github.com/mi-for-the-rust-of-us/hypomnesis) | [![crates.io](https://img.shields.io/crates/v/hypomnesis.svg)](https://crates.io/crates/hypomnesis) | [![MSRV](https://img.shields.io/crates/msrv/hypomnesis.svg)](https://crates.io/crates/hypomnesis) | `0.3.0`, mostly gated candidates, with one change decided (JSON `spilled` becomes `null` when unmeasurable) and one un-gated (a unified spill-condition core) |
| [candle-fused-attn](https://github.com/mi-for-the-rust-of-us/candle-fused-attn) | [![crates.io](https://img.shields.io/crates/v/candle-fused-attn.svg)](https://crates.io/crates/candle-fused-attn) | [![MSRV](https://img.shields.io/crates/msrv/candle-fused-attn.svg)](https://crates.io/crates/candle-fused-attn) | Chosen: a minimal reproduction of the elementwise slowdown candle 0.11.1 brought into its training call, reported upstream, and a control run of one kernel on the next rental. Then candidates, not yet chosen: why the A100 is slower than PyTorch's SDPA (a profile with counters, then a per-card occupancy lever; an opt-in 3xTF32 path for sm_80 / sm_90 if the gap remains), and larger tiles at 8 warps per SM on consumer cards, through swizzled shared memory |
| [vast-skopos](https://github.com/mi-for-the-rust-of-us/vast-skopos) | [![crates.io](https://img.shields.io/crates/v/vast-skopos.svg)](https://crates.io/crates/vast-skopos) | [![MSRV](https://img.shields.io/crates/msrv/vast-skopos.svg)](https://crates.io/crates/vast-skopos) | `0.6.0`, a first draft of candidates: what a box costs now, stopped boxes included; prices rounded as the dashboard rounds them; and what `vas offers` sees against the dashboard's search, which can list different machines for what looks like the same query |

The two badge columns are read from crates.io when the page is shown, so they cannot fall behind; the MSRV is the `rust-version` of the latest published release.

All six are pre-1.0 and all six are on **edition 2024**. APIs may change between minor versions.

## Cross-cutting work

These are the items that no single repository owns, listed roughly by how much they change for people outside this organization.

### Python reach

anamnesis `0.8.0` ships `pip install anamnesis-quant` via PyO3 and maturin (the distribution name differs from the crate's; anamnesis's roadmap says why). The [interop contract](https://github.com/mi-for-the-rust-of-us/anamnesis/blob/main/docs/python-interop.md) is fixed before the bindings exist rather than retrofitted after: typed exceptions, owned NumPy arrays, and `ml_dtypes.bfloat16` when that package is importable, for callers who ask for bf16 at all, since the output dtype is now the caller's choice.

This is the single largest audience change on the roadmap, and it is worth being precise about why it sits on anamnesis rather than candle-mi. Dequantization and format conversion are a problem Python already has and solves slowly. Mechanistic interpretability in Rust is a problem most Python users do not have. The crate that should cross the language boundary first is the one whose value does not depend on the reader adopting Rust.

### Dictionary training

Reference-grade TopK sparse-autoencoder training is planned, as a sibling crate rather than inside candle-mi, and has no version assigned yet. candle-mi is not a training crate: training capability lives beside it, the way candle-fused-attn carries the trainable attention. Today candle-mi can *load and use* SAEs, CLTs and PLTs, and nothing on this stack can *train* them, which means every experiment is limited to dictionaries somebody else published, for models somebody else chose.

Masked-diffusion models are the proving ground, because no public dictionary exists for them at all, so an SAE trained on this stack is the only way DLM-Scope-style analysis happens.

The groundwork is already carrying real weight rather than waiting to be tested. The trainable-backbone work of v0.1.20 through v0.1.22 (`track_op` dispatch, always compiled, and `OthelloGpt::init`, under `diffusion`, in v0.1.20; the checkpointable `AdamW` in v0.1.21; then `fold_ema` and a single-launch multi-tensor `AdamW` on CUDA in v0.1.22; the optimizer pieces sit behind the `training` feature) is what a multi-epoch, multi-stage masked-diffusion training run is currently running on, staged across process boundaries and validated step-for-step against a PyTorch oracle. The same run is where candle-fused-attn came from: its step measured 5.1× slower than the PyTorch reference on 2026-07-29 (RTX 5060 Ti, batch 64), and 0.90× the PyTorch time on 2026-10-04 with candle-fused-attn 0.3.0 (RTX 5090, batch 128). The SAE trainer lands on tested ground.

### Edition 2024, done

All six crates are on edition 2024. anamnesis migrated in `0.7.3` and hf-fetch-model in `0.11.3`, one crate at a time as planned; candle-fused-attn and vast-skopos started there.

Worth keeping the reason it was treated as a real migration rather than a manifest edit. The `rust_2024_compatibility` lint group surfaced exactly one issue class in both crates, and it was the one that does not announce itself: **`tail_expr_drop_order`**, relative drop order changing in Rust 2024. One site in anamnesis's threaded dequant dispatch (a `handle.join()`), nineteen across hf-fetch-model's async stack, every one a `while let … .await` loop over a `JoinSet`, a stream or a response's chunks, or an async function's tail. Each site was read, and none held a lock, a temp-file guard or a semaphore permit across the changed drop point, so nothing changed behaviour. Neither crate was exposed to the usual hazards: `unsafe_op_in_unsafe_fn` and `static_mut_refs` did not apply. The risk was never compilation; it was silent behaviour change in concurrent code, where the compiler can say where to look but not whether it matters, which is why every site was read rather than trusted.

### Release lockstep

This is the constraint most likely to bite someone who edits one manifest without reading another.

`candle-mi` and `hf-fetch-model` both depend on `anamnesis`, and `candle-mi` depends on `hf-fetch-model`. If the two `anamnesis` requirements ever land in different semver-compatible ranges, cargo resolves **two copies** of anamnesis into the same tree, and the format types stop being the same types. Any anamnesis version bump therefore has to move through `hf-fetch-model` and `candle-mi` together, not independently. The same hazard produced the `windows-sys` deduplication in candle-mi v0.1.18.

`hypomnesis` is the loose one: candle-mi takes it optionally behind the `memory` feature, hf-fetch-model takes it only behind its `cli` feature (since `0.12.2`), and nothing in the public API crosses between them, so its releases do not need coordinating.

`candle-fused-attn` couples on a different axis: not on any crate of this organization, but on **candle** itself. Its only dependency is `candle-core` 0.11, and candle-mi takes it optionally behind its `fused-attn` feature since `0.2.2`. Its ops are `CustomOp`s on candle-mi's own tensors, so if the two ever resolved different candle minors, cargo would build two `candle-core`s and the tensors would stop being the same type. A candle `0.12` bump therefore moves through candle-fused-attn first, then candle-mi.

`vast-skopos` couples to nothing: it depends on no crate of this organization and none depends on it, so it releases on its own schedule.

A second, subtler coupling surfaced with hypomnesis `0.2.8`, which made `cli` a **default** feature. hf-fetch-model was taking hypomnesis with defaults on, and because cargo unions features across the graph, that dragged `clap` (four crates), `anstyle` and `ctrlc` into **candle-mi's** build regardless of candle-mi's own `default-features = false`. Fixed in hf-fetch-model 0.11.3, and moot since 0.12.2, which takes hypomnesis only behind its `cli` feature: a candle-mi build without `memory` now compiles no hypomnesis at all. The general lesson: **an optional-by-default feature in a leaf crate is not local to that crate**, and a `default-features = false` opt-out only holds if every path to the dependency also opts out.

A third coupling runs through the **C runtime**, and only on Windows. candle-mi enabled `tokenizers`' `esaxx_fast`, which compiles C++ against the static runtime (`/MT`); `cudaforge` 0.1.8, a build dependency of candle's CUDA kernels, started building them against the dynamic one (`/MD`), and from then on any fresh resolve of candle-mi with `cuda` failed to link (`LNK2038`). Nothing in candle-mi changed, and no lane could see it: CI runs on Linux, and the MSRV probe builds without CUDA. askesis found it on a re-pin; candle-mi `0.2.4` drops `esaxx_fast`, which only sped up tokenizer training. The lesson: **a feature enabled on a dependency is also a set of compiler flags**, and a lockfile protects only its own repository, never a dependent.

### Documentation and CI hygiene

- **Per-feature rustdoc lane: done.** Deferred from candle-mi v0.1.21, which found five broken intra-doc links that no existing lane could catch; candle-mi's `ci.yml`, `publish.yml` and `preflight.ps1` now all run rustdoc per feature. The one gap found after that, a `fused-attn` lane present in `ci.yml` and preflight but missing from `publish.yml`, closed in `0.2.2`.
- **Lane and feature lists: checked since candle-mi `0.2.2`.** The lanes were hand-maintained in four places (`ci.yml`, `publish.yml`, `preflight.ps1`, the docs.rs list) and the feature list in two more (the README and crate-docs tables), and they had drifted: the docs.rs list omitted `training` until 0.1.23, so `optim::AdamW`, `fold_ema` and `FoldPath` shipped in 0.1.22 with **no docs.rs pages at all**, and `0.2.2` found `fused-attn` missing from the publish lanes, the docs.rs list and both tables. candle-mi's `scripts/lane-parity.ps1` ([#2](https://github.com/mi-for-the-rust-of-us/candle-mi/issues/2)) now fails CI and preflight when any of them disagree, and the docs.rs list names every feature docs.rs can build.
- **Clippy on test and example targets: done, but not gating.** Since v0.2.0 every candle-mi clippy lane passes `--all-targets`, across twelve feature lanes. The lanes still run `-W clippy::pedantic` rather than `-D`, so a pedantic finding in a test or example is a warning, not a failure. Making it gate means respecting two measurement traps, or the lane will lie: cargo does not re-emit diagnostics for **fresh units** (a warm `target/` under-reports, so local preflight disagrees with a cold CI runner), and `-D warnings` **aborts the build before later targets compile**, so a gating lane reveals findings in waves rather than all at once.
- **Every crate now has an MSRV lane** alongside rolling `stable`. hf-fetch-model was the last gap, and closing it immediately surfaced a real failure, a clippy lint that fired on the MSRV toolchain and not on stable. A stable-only CI cannot see version drift in either direction.

  The floors are not uniform, and that is dependency-driven rather than a choice. **1.88** for anamnesis, hypomnesis and vast-skopos. **1.94** for candle-fused-attn, whose `candle-core` 0.11.1 calls `__cpuid_count` outside an `unsafe` block, which x86_64 accepts only from 1.94 (fixed upstream in [candle#4097](https://github.com/huggingface/candle/pull/4097), not yet released). **1.95** for hf-fetch-model and candle-mi, through `hf-hub` 1.0's mandatory `hf-xet`. That last floor was wrong twice, and both times the same way. In August, `xet-core-structures` declared no `rust-version` while calling `str::floor_char_boundary`, stable since 1.91, so cargo's MSRV resolution reported 1.89. In December, `hf-xet` itself declared none, and a fresh resolve took `hf-xet` 1.8 and with it `sysinfo` 0.39, which needs 1.95. hf-fetch-model's MSRV lane kept passing on 1.91 throughout, because it built `--locked` against an older `hf-xet` until `0.14.2` moved its lockfile to 1.8.2, while `cargo add hf-fetch-model` failed below 1.95. candle-mi found it first, with a CI job that builds a fresh resolve on the MSRV toolchain; hf-fetch-model moved to 1.95 in `0.14.2`. **Neither the declared metadata nor a lockfile proves a floor: only a build from a fresh resolve does.**

### Upstream candle

Two threads, both feeding [huggingface/candle](https://github.com/huggingface/candle). Two of our pull requests are merged so far: [#3944](https://github.com/huggingface/candle/pull/3944) (2026-09-24, a CUDA `copy_strided_src` that over-copied from an offset source) and [#4097](https://github.com/huggingface/candle/pull/4097) (2026-12-12, the `__cpuid_count` fix that sets candle-fused-attn's floor). Still open, beside the three below: [#3628](https://github.com/huggingface/candle/pull/3628), which bounds the pickle VM's working set and nesting depth.

**The fused-operation cluster.** Nine related issues and pull requests, mapped in a [posted comment on candle#2168](https://github.com/huggingface/candle/issues/2168#issuecomment-5150289607); drafts and the tracker live in candle-mi's `docs/upstream/`.

**Three open pull requests, all from actually training a model on this stack**, all measured on the same RTX 5060 Ti:

| PR | What it does | Effect |
|---|---|---|
| [#3819](https://github.com/huggingface/candle/pull/3819) | `AdamW::step_t`, `set_step_t`, `moments` | Makes optimizer state reachable, so a run staged across processes resumes instead of re-applying Adam's warm-up bias correction at every boundary |
| [#3822](https://github.com/huggingface/candle/pull/3822) | Store the first gradient directly instead of adding it into fresh zeros | `backward()` 413.7 ms to 251.8 ms; whole step 0.521 s to 0.391 s |
| [#3823](https://github.com/huggingface/candle/pull/3823) | Analytic `CustomOp::bwd` for the fused `softmax_last_dim` and `layer_norm` | Step 0.391 s to 0.333 s, 41.9k to 49.2k tokens/s, with step-0 loss bit-identical to PyTorch |

All three are still open with no maintainer review. #3822 and #3823 were re-verified on Apple Silicon (Metal) in December, and another contributor's larger fused-backward work builds on #3823 as its first step. A triage comment on #3823 (2026-10-01) offers the maintainers the shorter route where one exists: closing #3822 in favour of the earlier, equivalent #3578, and either #3823 or the overlapping #3724 and #3613.

#3823 is a correctness fix before it is a performance one. Those fused ops record no backward op, so `backward()` reaches them and stops: every parameter upstream trains as if frozen, with no error, no warning, and a loss that still goes down.

candle-mi already defends against that without waiting for a merge. Its `nn_ops` module probes once per process whether the installed `candle-nn`'s fused ops actually carry gradients, then dispatches on `Tensor::track_op`: an inference forward takes the fused kernel and stays byte-identical to calling it directly, while a forward under a `VarMap` takes the composed form when the runtime cannot back-propagate through the fused one. Fast when the runtime supports it, correct when it does not.

candle-fused-attn is the same pattern, taken to the size of a crate. candle has no fused attention that can train, and none in fp32 on CUDA: `candle-flash-attn` is f16/bf16 and forward-only, and candle's own fp32 fused paths, on Metal and CPU, are forward-only too. Rather than wait for one, candle-fused-attn ships it as `CustomOp`s over **stock** candle 0.11: no fork, no `[patch]`, nothing to upstream before it is usable.

That is the pattern for everything upstream here: ship the local defense first, then send the fix. Upstream reacts on a scale of weeks to months, so nothing on this roadmap is scheduled behind a merge. Current training runs consume the two performance patches through a `[patch.crates-io]` pointing at a local candle clone; if the PRs land, that patch section is deleted and nothing else changes.

## How this roadmap decides what to build

Two rules, and hypomnesis is the clearest example of both.

**Demand gates features.** hypomnesis's `0.3.0` section is mostly a list of things deliberately *not* built yet: a segmented per-process VRAM API, per-process attribution inside the spill tracker, a `GpuDeviceInfo::fits()` library method. Each one records what would un-gate it, and until that happens it stays unbuilt. Unshipped work with a written reason is more useful than a promise with a date. The gate works in both directions: the unified spill-condition core sat on that list until v0.2.13, when a real run hit the case it covers, and it was un-gated on the spot.

**Dogfooding supplies the demand.** Nine of the ten hypomnesis releases from v0.2.4 to v0.2.13 originate in a written report from a real research run, not from a feature wishlist; the tenth came from a self-audit. `hmn watch` exists because a 15-hour training campaign had no way to attach to a job already running. `--follow-new` exists because `hmn watch` attached to 19 sequential test processes and froze its PID set at the wrong moment. The `cli` feature became default-on because a rented-GPU deploy ran `cargo install hypomnesis`, got exit 0, and got no binary.

The consequence worth stating plainly: **if you want something here, an issue describing the run that needed it will move it much further than a feature request.**

## Not planned

- **An inference engine.** candle-mi recomputes the full sequence at every generation step and ships no KV cache, on purpose, because interventions have to be re-observed at every position. For serving, use [candle-vllm](https://github.com/EricLBuehler/candle-vllm), [vllm.rs](https://github.com/guoqingbao/vllm.rs) or [vLLM](https://github.com/vllm-project/vllm).
- **A training loop inside candle-mi.** This one is a scope boundary, not an absence: training on this stack is active and load-bearing, and it is where all three candle pull requests above came from. candle-mi ships the pieces a loop cannot reconstruct for itself, namely backbones that carry gradients end to end over a `VarMap`, seeded from-scratch initialization so a reference model is reproducible from `(config, seed)` alone, backward-safe fused-op dispatch, a checkpointable `AdamW` whose moments and step counter survive a process boundary, and `fold_ema`, the fused update primitive for a parameter EMA. The loop itself, along with the learning-rate schedule, the EMA's shadow parameters and when to fold them, the decay/no-decay split, the data loader and the prefetch pipeline, lives in the consumer. Today that consumer trains candle-mi's own `OthelloGpt` over a `VarMap`, so the trained object and the probed object are literally the same object and cannot drift apart. Those pieces graduate into candle-mi if a second consumer needs them: one consumer is an experiment, two is an API.
- **GPU backends nobody here can test.** Intel Arc, AMD integrated GPUs and Intel-Mac Metal stay in hypomnesis's carried-forward table, each waiting on hardware access or a contributor PR. Shipping untested FFI is against the discipline these crates are written to. The rule works: AMD discrete GPUs on Linux left that table in hypomnesis `0.2.16`, once a contributor reported from an 8× MI300X node and the ROCm SMI backend could be tested on it.

## Where the detail lives

| Question | Where |
|---|---|
| What shipped, and when | Each crate's `CHANGELOG.md` |
| What a specific crate plans next | Each crate's `ROADMAP.md` |
| Why an interpretability finding came out the way it did | candle-mi's [`docs/experiments/`](https://github.com/mi-for-the-rust-of-us/candle-mi/tree/main/docs/experiments) |
| API reference | docs.rs, linked from every repository sidebar |
