<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Brain through its API only

Scope: retiring every in-process use of brain from Splinter, so that Splinter reaches brain only through its API (HTTP OpenAI-compatible endpoints with `policy_trace`, `/v1/jobs` training jobs, adapter serving, D-Bus), and the gate that keeps it so.

## Status

Decision (2026-11-13): brain's main job is serving many processes at once;
Splinter has no in-process fallback, and a concurrency gap is fixed in brain.
Done: generation, training (`sft`, `policy_gradient`, `dpo`, `full_train`,
`merge`), a run checked before it is queued (`train` with `validate_only`),
dataset checks (`check_dataset` with per-record counts, and each record
rendered by its chat template with the per-token loss mask), a checkpoint
exported as a quantized GGUF (`export`, `splinter release export --gguf`, of a
merge or of a full checkpoint by its published manifest), a full fine-tune as
a factory candidate (`full_train` checked with `validate_only`, asked under the
stage's resume key, installed with `install_as` and served by name),
scoring (`/v1/run`), embeddings, speech (`/v1/audio/*`), the device
inventory (`/v1/devices`) and toy checkpoints all go through a served brain,
either given (`--brain-endpoint`) or started and owned by Splinter
(`ManagedBrain`). Verified against a real server on 2026-11-18; the run
check, the rendered records and the export on 2026-12-14
(`splinter-pipelines/methods/brain_api`, CPU toy base); the full fine-tune from
the workbench's form and `release export --gguf` through the command line on
2026-12-15 (`splinter/it/started_brain`, CPU toy base). The timeline (survival)
model follows the same rule: it is trained (`timeline_train`, every encoder
size and training choice), calibrated (`timeline_calibrate`), installed
(`install_checkpoint`) and asked (`predict`, `eval` with a per-subject
likelihood and no bootstrap) as jobs and a served model of a brain server,
and `splinter-model` no longer links the `brain` crate. The one brain crate it
still links is `brain-survival` (survival arithmetic, no model), a
`[[brain.exception]]` of `architecture.toml`.

## Finish for release

Nothing is open for the release.

## Not started (outside this release)

- Retire `BrainDefaults` (`orchestrator::config::set_brain_defaults`).
- `/v1/audio/speech` `seed` and reference voice (a speaker profile's voice);
  defaults of the `policy_gradient` params in `GET /v1/capabilities`; which
  stored chat model fits which card at which context (brain gaps).
- A checkpoint a job installs (`install_as`) is served only by a server
  started on it: brain lists the models it was started with, so a full
  candidate's load check is refused in brain's words until a server is
  started on the installed checkpoint (`splinter/it/started_brain` restarts
  one and resumes the run). Serving an installed checkpoint without a
  restart is brain's gap.
