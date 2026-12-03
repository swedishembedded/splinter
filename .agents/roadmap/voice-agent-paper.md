<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Voice agent paper: claims still to prove

Scope: the work the paper `papers/learning-voice-agent` still needs before it may claim more than its stored runs show.

## Status

The paper states only what a stored run proves (`data/runs/*.json`, listed
in `data/runs.csv`). Work stopped on 2026-10-10. Rules: a pre-registration in
`papers/learning-voice-agent/prereg/` is committed before its run; a held-out
split runs once per recipe; voices are labelled synthetic portrayals. To fold
a finished run in: copy its report to `data/runs/`, add its row to
`data/runs.csv`, its table to the paper's `scripts/build_data.py` and its paragraph to
`sections/06-results.tex`.

Measured so far: procedures and do-rules taught 24/24 each, avoid-rules 1/8;
the same on Qwen3-4B and 14B; teaching does not survive recognition for facts
with names and numbers; the model reader found 47/52 with 4/38 false
readings on a second phrasing set.

## Needs a GPU run or hardware

- A1 new procedures and rules with unseen vocabulary (Wilson lower bound
  >= 0.80 taught, < 0.20 untaught); A2 several rules together (dev 8/16;
  try a per-rule check turn); A14 avoid-rules (likely needs a decoder token
  ban); A4/A13 teaching through recognition and recovery from a mishearing;
  A5 30 spoken conversations over 4 voices; A6 selection at 50/200/1000 facts;
  A7 procedures carried out with tools; A8 first-sound latency p50 <= 1.5 s;
  A9 GRPO, DPO and best-of-n over 3 seeds; A10 pronunciation lessons; A11/A15
  readers on fresh authored sets; A12 an independent review of every number.
- Runs queued on 2026-10-10 whose reports were never folded in: RL seeds,
  latency repeats, the taught-procedure dev split, the second utterance set
  re-scored.

## Not started (outside this release)

- B1-B5 need the user: real phrasings, the listening study (35 of 100 ratings
  left), blind pronunciation confirmation, ~100 recorded prompts, then
  naturalness training.
- A trained persona adapter beating the prompted base; speech understanding
  without a transcript; imitation from one spoken example; a live client with
  barge-in.
