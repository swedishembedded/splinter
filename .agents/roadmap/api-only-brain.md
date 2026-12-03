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

- [ ] Move the timeline model onto brain's served actions and drop the `brain`
  exception. `timeline_train` (every `TrainSpec` choice), `timeline_synthesize`
  (shifted or not, by digest), `timeline_calibrate` (a calibrated copy
  installed as `local/<name>`), `install_checkpoint` and the served model's
  `predict` (with `next_events` and `forecast`) and `eval` all exist. Two
  brain gaps keep them from replacing the SDK path, both found against a real
  server on the CPU:
  - A checkpoint installed by `install_as` or `install_checkpoint` is served
    only from the server's next start: `predict` and `eval` of a model trained
    or installed in the same run answer 404 (`model 'local/<name>' not found`),
    and nothing rescans the model store. `timeline_calibrate` is not affected
    (it reads the store's directory). brain needs to serve a model as soon as
    it is installed.
  - `eval` answers the weighted mean event likelihood of the subjects it is
    given, and no per-subject value, which the paired likelihood difference
    between two models is taken over (`TimelineModel::event_nll_each`). A
    cluster per call reproduces it exactly, but one `eval` costs about 0.19 s
    on the CPU, so scoring 350 subjects takes about 68 s per arm and the
    cohorts the specs use (thousands) are out of reach. brain needs a
    per-subject (or per-group) likelihood in `eval`'s answer.
  Once both exist: the managed server must also start without `--serve-adapters`
  over a store that holds no chat model (`orchestrator::brain_service`), and
  `eval` always runs its group bootstrap, which the scoring does not read.

## Not started (outside this release)

- Retire `BrainDefaults` (`orchestrator::config::set_brain_defaults`).
- `/v1/audio/speech` `seed` and reference voice (a speaker profile's voice);
  defaults of the `policy_gradient` params in `GET /v1/capabilities`; which
  stored chat model fits which card at which context (brain gaps).
