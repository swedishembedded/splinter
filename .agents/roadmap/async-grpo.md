<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Asynchronous GRPO: continuous grouped rollouts into an online brain job

Scope: the controller that keeps sven rollouts of many task groups in flight against brain serving the current policy, scores complete groups, filters the ones with no signal, bounds staleness by policy version, applies token backpressure from the learner, streams qualifying groups into brain's streaming policy-gradient job, and records every group's lifecycle durably so a run resumes without repeating finished rollouts.

## Status

Built (reference design: TRL's `AsyncGRPOTrainer`; sven runs and records each
rollout, brain serves, trains and publishes versions, Splinter decides which
tasks are drawn, which groups qualify and when the run ends): the controller
with bounded staleness, token backpressure, no-signal filtering and durable
group records; a revision manifest that pins every run's Splinter, sven and
brain commits and refuses a resume by other ones (`splinter_core::revision`);
merged append-only sessions (`SessionRecord::segments`: one record per
append-only segment, the history as sampled), checked on a real brain by
`make test/contract/brain/session` (`samples/brain-session`: every behaviour
log-probability reproduced within 1.2e-4).

## Finish for release

- [ ] Move the `Cargo.lock` pins of sven and brain to their published mains;
  with sven's main, delete `system_dynamic_suffix` from
  `crates/agent/src/system_prompt.rs`.

## Needs a GPU run or hardware

- Synchronous against asynchronous at equal generated and trained tokens,
  updates, GPU hours and wall time on Qwen3-0.6B and Qwen3-4B (A34-A36): seeds
  2-3 of S and A, the score-centred arm C, the 4B pair, `max_output_tokens`
  and retention (a container restart lost the first partial runs).
- `token-sum` against `seq-mean` on merged records, and the merge rate on
  traced online sessions at the real task set.

## Not started (outside this release)

- Adaptive difficulty (tasks near the capability frontier) once the loop is
  measured; sharing the frozen base between loads (27-28 s before the first
  rollout).
