<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Document learning: one command from documents to datasets and an evaluated model

Scope: the learning factory's path from user-supplied documents (files, directories, JSON Lines) to verified closed-book tasks, datasets (SFT, continued pretraining, preference, policy-gradient, portable exports) and a trained, evaluated, released candidate through brain's API, run by one `splinter run` that binds inputs, models and parameters at invocation (milestones DL-1 to DL-8).

## Status

DL-1 to DL-7 are done and documented (`docs/guides/documents.md`): runtime
bindings and the standard workflows in `crates/factory/stdlib/`
(`corpus.prepare`, `knowledge.tasks`, `learning.documents@1` and others), one
document reader (`splinter_knowledge::corpus::read`), task catalogues and
windowed generation, teacher, judge, calibration and candidate in
`answer.collect`, block-bounded continued pretraining and the other dataset
views, `model.train` continuing from a `start` model with `task.anchor` and
paired evaluation, the template and the sample. The full chain ran on local
models; the third run showed the documents learned.

## Finish for release

- [ ] A role used only by a stage that a `when:` leaves out is still bound, so
  the document workflows' `judge` must be given even when no task needs it.
  Bind a role only when a stage that runs uses it.

## Needs a GPU run or hardware

- DL-8, qualification on a real teacher, judge and brain student. The next
  real run's `calls.jsonl`, `training.json` and report verify what scripted
  models could not: how many arithmetic proposals each admission rule refuses
  and why; whether `working` evaluates; `queued_ms` against `elapsed_ms`;
  whether one epoch with the best evaluation and the sized replay hold
  retention (earlier runs lost 0.92 to 0.56 and 0.891 to 0.578); raw-text
  records trained by a real brain; the upper bound of a stage's
  `concurrency`; a continued adapter of another rank.

## Not started (outside this release)

- `overlap_groups` over a corpus larger than memory (needs an index; measure on
  DL-8's corpus first). A judge calibrated on code-gradable answers is trusted
  on kinds code cannot grade; labels a person wrote
  (`splinter judge calibrate`) remain the stronger measurement.
- Deferred by decision: reference reuse without a teacher call,
  component-level verdicts, cross-document synthesis, online RL on document
  tasks, raw-text full-weight pretraining from `model.train`, CSV/Parquet/PDF/
  EPUB inputs, Parquet and Hub export layouts, token and currency budgets in
  `plan`, study arms (after DL-8), learning which generation strategies help.
