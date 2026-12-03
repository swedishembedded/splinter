<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Engineering cleanup: one path per mechanism

Scope: the technical debt the campaigns left in Splinter's code (parallel intervention paths, dataset options threaded through one request, the size of `splinter-pipelines`, hand-copied contracts, dead and experiment-named code), each with its target design and safety net.

## Status

`generation run` is retired, `dataset build` and the repair fork's CLI are
gone (the silent-flag defects of SC-1 went with them), and the campaign
factory module is deleted. What is left is refactoring, scheduled after the
release.

## Finish for release

- [ ] `crates/agent/src/policy_endpoint.rs` answers as `"minimind"`: a
  library double named after one sample. Take the id from the caller.

## Not started (outside this release)

- **SC-2 One intervention interface and one execution path (L).**
- **SC-3** Per-view option types and composable curation filters for dataset
  projection (M).
- **SC-4** Split `splinter-pipelines` (M/L).
- **SC-6** The training-records contract copied by hand: a fixture sync check
  against brain's training-records fixtures and an ATIF fixture corpus from
  sven.
- **SC-9** Retire the prose-reading filters of `experiences rationalise`
  (after path-guided unhinted resampling replaces them).
- **SC-8** Move the in-process examination (`pipelines/src/{exam,exam_set,
  exam_seal,sealed,canaries}.rs`, `release/`) to the examiner once it owns
  repository-snapshot tasks.
