<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Validation program

Scope: establish, with independent oracles, that Splinter selects valid tasks, records what the student did, builds the intended training data, supplies correct rewards and makes sound statistical and release decisions.

## Status

Phases 0-12 ran on CPU in three waves (2026-11-23/24): golden references and
independent oracles per category under `validation/`, 114 gaps found, 92
fixed with regression specs, 19 rejected with reasons
(`validation/gaps.yaml`); continual-learning metrics agree with an
independent numpy implementation over 400 matrices; the judged kinds graded
only through a calibrated judge on a live hosted model
(`make test/conformance/live`).

## Finish for release

- [ ] G-NEW-06: the learning-method smokes run against the current brain
  (`make test/methods`); 9 of 12 clear their bars. Continued pretraining
  (0.00 to 0.38, bar +0.50), GRPO (0.34 to 0.42, bar +0.10) and
  conversation self-play (0.34 to 0.02, bar +0.15) do not since the
  smokes train through brain's API. With them, repeated seeds, negative
  controls and stored baselines (G-EK-14).

## Needs a GPU run or hardware

- Phases 13-15: GPU numerics, real-model integration, learning-performance
  campaigns; the learning runs, negative controls and update checks of
  12B-12E. G-NEW-03 (brain supervises the assistant header on plain
  conversations) is brain's.

## Not started (outside this release)

- One external differential per remaining category: rewards (datasets:
  the reference projector; graphs: NetworkX; retrieval: rank-bm25).
