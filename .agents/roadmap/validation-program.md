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
  (`make test/methods`); 10 of 12 clear their bars. Conversation self-play
  clears it (0.34 to 0.54, bar +0.15) now that its run names the advantage
  normalisation and floor its dataset was built for: brain's own default is
  mean-centred with no floor, which pushed every failed conversation down.
  GRPO now asks for the standardised advantage it is defined by and gains
  between -0.02 and +0.09 over five rounds (bar +0.10) across learning rates
  of 1e-4 to 1e-3, token-sum aggregation and no dual clip, and two rollout
  seeds: short of the bar on this warm start (0.34; 0.39 when the bar was set).
  Continued pretraining on raw text (bar +0.50) scores 0.17 to 0.49 at 5e-3
  as the order of the document's paragraphs changes, 0.37 to 0.62 at 1e-2,
  and 0.00 to 0.08 below 2e-3: its score is set by the optimiser's path, not
  by a defect found in the data or the rendering. With them, repeated seeds,
  negative controls and stored baselines (G-EK-14).

## Needs a GPU run or hardware

- Phases 13-15: GPU numerics, real-model integration, learning-performance
  campaigns; the learning runs, negative controls and update checks of
  12B-12E. G-NEW-03 (brain supervises the assistant header on plain
  conversations) is brain's.

## Not started (outside this release)

- One external differential per remaining category: rewards (datasets:
  the reference projector; graphs: NetworkX; retrieval: rank-bm25).
