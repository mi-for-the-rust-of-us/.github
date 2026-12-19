# .github

Organization-level defaults for [mi-for-the-rust-of-us](https://github.com/mi-for-the-rust-of-us).

Nothing here is a crate. This repository holds the content GitHub renders on the
organization itself, the cross-crate roadmap, the check that keeps both in step
with the repositories they describe, and any community health files the six
crate repositories inherit when they do not define their own.

| Path | What it does |
|---|---|
| `profile/README.md` | Rendered on the [organization landing page](https://github.com/mi-for-the-rust-of-us). This exact path is the only one GitHub reads. |
| `ROADMAP.md` | The cross-crate roadmap: how the crates constrain each other, and the work that belongs to no single one. |
| `scripts/drift_check.py` | Checks the pages against the organization: every public repository named, a crates.io version and MSRV badge for every crate, every phrase that counts the crates right, every link into a repository still resolving. |
| `.github/workflows/drift.yml` | Runs that check on the 1st and 15th of each month, and on every push and pull request. |

Versions and MSRVs appear on these pages only as badges read from crates.io, so
they cannot fall behind. What a badge cannot carry (what a crate does, what it
plans next) is written by hand: a release that changes it should update these
pages too, and the drift check catches what a script can see when that is
forgotten.

The crates live in their own repositories:
[candle-mi](https://github.com/mi-for-the-rust-of-us/candle-mi),
[hf-fetch-model](https://github.com/mi-for-the-rust-of-us/hf-fetch-model),
[anamnesis](https://github.com/mi-for-the-rust-of-us/anamnesis),
[hypomnesis](https://github.com/mi-for-the-rust-of-us/hypomnesis),
[candle-fused-attn](https://github.com/mi-for-the-rust-of-us/candle-fused-attn) and
[vast-skopos](https://github.com/mi-for-the-rust-of-us/vast-skopos).
[parallel-commitment](https://github.com/mi-for-the-rust-of-us/parallel-commitment)
is not a crate: it holds a 4-page research note measured with them.
