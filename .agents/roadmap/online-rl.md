<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Online reinforcement learning on any environment

Scope: `train.online` over any bench environment's task set run as proper multi-turn agent episodes in each task's own environment, with sound version handling, observable training health, a frontier task selection and a watchdog.

## Status

Built (`docs/guides/training.md`): rollouts that get exactly the tools,
configuration and sandbox their task declares (A0; `make test/online/tools`),
one truncation classifier with truncated rollouts scored as failures (A1),
version pinning and epochs (A2), training-health observation, frontier
selection and the watchdog with its CPU fault-injection harness
(`make test/online/watchdog`).

## Needs a GPU run or hardware

- The end-to-end check: a recipe `tasks.pin` of a bench environment's task set
  into `train.online` with `agent: { agent: sven, environment: ... }`, run
  against a served model.
- The watchdog's fault-injection run recorded as evidence (skipped by decision
  on 2026-11-27; built and documented).
