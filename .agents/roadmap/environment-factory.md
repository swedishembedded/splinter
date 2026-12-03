<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Environment factory: objectives compiled into validated training environments

Scope: the environment factory (`splinter env`, `splinter-knowledge::factory`): verifiability classification, Harbor-format environment artifacts, the generator plugins, admission with a verifier red team, the base pass-rate band and the reward-versus-held-out divergence alarm.

## Status

Built, CPU only: verifiability classification that travels with every reward
and verdict label (`factory::objective`, `RewardProvenance`); Harbor task
folders with `[metadata.splinter_env]` (`factory::artifact`); plugins
`program-output-lua`/`-python`, `db-workflow`, `repository-mutants` (eight
original projects under `tasks/`, split by repository), `repository-bugs`,
`firmware-emulator` (Cortex-M33 library run in `vemu`; tests `#[ignore]`d
without `vemu`, `clang`, `lld`) and `document-questions`; admission
(structural, reference-passes, nop-fails, robust, reproducible, novel,
red-team and base-band gates) with a red team that catches every deliberately
weak verifier in `crates/knowledge/tests/it/factory_admission.rs`; the
divergence alarm (`factory::alarm`); the store and compiler.

## Finish for release

- [ ] The factory does not yet consume `compile`, the store or the
  divergence alarm: wire them in as operations (the alarm fed one observation
  per evaluation).

## Needs a GPU run or hardware

- Base pass-rate bands on real weights: `env band` records a measurement made
  elsewhere. A closed-book attempter for the program-output environments and a
  sven episode for `db-workflow` need a card.

## Not started (outside this release)

- An interactive-human plugin (rubric plus a calibrated judge with a human
  slice); such skills stay labelled `proxy`, `calibrated-judge` or
  `human-evidence`.
- Firmware faults in interrupt-driven and peripheral code.
- Admission cost: thousands of short processes per environment, dominated by
  namespace start.
