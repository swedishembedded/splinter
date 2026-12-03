<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Brain through its API only

Scope: retiring every in-process use of brain from Splinter, so that Splinter reaches brain only through its API (HTTP OpenAI-compatible endpoints with `policy_trace`, `/v1/jobs` training jobs, adapter serving, D-Bus), and the gate that keeps it so.

## Status

Decision (2026-11-13): brain's main job is serving many processes at once;
Splinter has no in-process fallback, and a concurrency gap is fixed in brain.
Done: generation, training (`sft`, `policy_gradient`, `dpo`, `full_train`,
`merge`), dataset checks (`check_dataset` with per-record counts), scoring
(`/v1/run`), embeddings, speech (`/v1/audio/*`), the device inventory
(`/v1/devices`) and toy checkpoints all go through a served brain, either
given (`--brain-endpoint`) or started and owned by Splinter (`ManagedBrain`).
Verified against a real server on 2026-11-18. `splinter-model` links two
brain crates, each a `[[brain.exception]]` of `architecture.toml`:
`brain-survival` (survival arithmetic, no model: stays) and `brain` with the
`timeline` feature for the timeline model.

## Finish for release

- [ ] Move the timeline model onto `timeline_train` and the served horizon
  model's actions once brain closes its gaps, then drop the `brain` exception:
  `timeline_train` params `additive`, `lr`, `mask_rate`, `max_tokens`, the
  forecast weight and the backbone choice; a calibration installed on a served
  model; a synthetic-population action; installing a released model directory
  as `local/<name>`; served `predict` with next-event curves and value
  forecasts, and `eval`/`calibrate` of ensembles (brain's ledger).
- [ ] Retire `BrainDefaults` (`orchestrator::config::set_brain_defaults`).

## Not started (outside this release)

- `/v1/audio/speech` `seed` and reference voice (a speaker profile's voice);
  defaults of the `policy_gradient` params in `GET /v1/capabilities`; which
  stored chat model fits which card at which context (brain gaps).
