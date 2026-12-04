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

The learning-method smokes run against the current brain (`make
test/methods`, G-NEW-06): 10 of 12 clear their bars. Conversation self-play
clears it (0.34 to 0.54, bar +0.15) since its run names the advantage
normalisation and floor its dataset was built for. Two fall short with no
defect found: GRPO, with the standardised advantage it is defined by, gains
-0.02 to +0.09 over five rounds (bar +0.10) across learning rates 1e-4 to
1e-3, token-sum aggregation, no dual clip and two rollout seeds, from a warm
start of 0.34 (0.39 when the bar was set); continued pretraining on raw text
(bar +0.50) scores 0.17 to 0.49 at 5e-3 as the order of the document's
paragraphs changes, 0.37 to 0.62 at 1e-2 and 0.00 to 0.08 below 2e-3, a score
set by the optimiser's path.

## Needs a GPU run or hardware

- Phases 13-15: GPU numerics, real-model integration, learning-performance
  campaigns; the learning runs, negative controls and update checks of
  12B-12E. G-NEW-03 (brain supervises the assistant header on plain
  conversations) is brain's.

## Not started (outside this release)

- The two method smokes short of their bars: why the GRPO smoke's warm start
  fell from 0.39 to 0.34; whether continued pretraining's spread over
  paragraph orders is the method on noise-dominated tokens or brain's raw-text
  optimiser, and a smoke that scores the mean over orders. With them, repeated
  seeds, negative controls and stored baselines for every smoke (G-EK-14).

- One external differential per remaining category: rewards (datasets:
  the reference projector; graphs: NetworkX; retrieval: rank-bm25).
