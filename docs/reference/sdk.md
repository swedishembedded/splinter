<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Rust SDK

Everything the command line does, a program can do through one dependency, the `splinter-sdk` crate.
The command line and every program under `samples/` depend on the SDK and on nothing else of Splinter's;
if they need more, the SDK is missing something.

```rust
use splinter_sdk::learn::LearnRequest;
use splinter_sdk::Splinter;

let splinter = Splinter::from_env()?;
let learned = splinter.learn(&LearnRequest {
    sources: vec!["./manual.md".into()],
    goal: Some("the console and power limits".into()),
    ..LearnRequest::default()
})?;
```

## The handle

A `Splinter` owns what a process shares: the runtime with its loaded models, the trainer, and where
progress is reported. It hands each command a context of its own, so a policy alias that moves between two
commands is seen by the second. Every command that writes state runs as a recorded run (`Splinter::run` is the
one place that wrapping lives), readable and cancellable from any process. `Splinter::from_env` reads the
configuration from the environment as described in [configuration](../getting-started/configuration.md).

## Jobs

`Splinter::jobs()` returns a `Jobs` handle for work that runs outside the
process: `submit`, `list`, `reconcile`, `retry`, `show` and `cancel`. The
launcher is the local one, the controller's name and the attempt root come from
the configuration (`Config::jobs`), and a submission is idempotent by the job
specification's digest: resubmitting the same specification names the same job
and starts nothing twice. What each call returns is the durable job record
(`store::jobs::JobRecord`), not a process handle.

## Reading runs

`splinter_sdk::query` reads factory run directories as typed, serialisable values without the database schema:
`runs`, `stages`, `trials` and `trial` (with its trace in steps), `records` (with their provenance), `progress`,
`evaluations` and `events`, each listing by `Page`; `release` names what trained the candidate a release stage
promoted (its training stage, dataset and dataset product, checked against the run) and `supervised_step` the
trace step a dataset record's supervised message renders, with its tool calls and the grade of its trial. `splinter query` prints the same values; see
[Querying runs](query.md). `splinter_sdk::project::snapshot` reads the project the same way: its resolved
settings and every run with the verdict `project status` gives it. `runs` and `stages` take the reader's host
name: a run's database is read only on its controller's host, its plain files anywhere else.
`splinter_sdk::compute::of` reads where a run ran (`splinter query compute`): the jobs of a `Jobs` handle that ran
its controller, beside what the run recorded itself (`query::compute::recorded`), each kind recorded or absent.
`splinter_sdk::report` renders a comparison of runs, a loop's generations, a study's arms, a probe and a run's
compute as the text `splinter query` prints for them; the workbench shows the same text.

## A project's own tasks

`splinter_sdk::project::init` writes an empty project (`splinter init DIR`). `splinter_sdk::authoring` writes, revises and
records a project's tasks without a recipe, as `splinter tasks new` does: a `TaskDraft` (a task as a form gives it, its
files named on the host) becomes a `TaskManifest`, `create_task` writes it into a collection and never over a task,
`revise_task` replaces a manifest, `record_revision` records a task changed in its files, and `locate` reads a task
reference (`ID` or `COLLECTION:ID`). Each returns the task's `Revision` (the digest a run's lock pins, with the one it
replaced) and the collection's `Snapshot`; `revisions` and `snapshots` read the project's records back.
`validate_tasks` checks tasks as `splinter tasks validate` does, from their files and from attempts on the execution
worker, appends each `Validation` to the project's records and returns them with the runs it made; `validations` reads
them back. `plan_tasks_run` generates the recipe of a run of chosen tasks (`RunRequest`: tasks, model, agent,
environment, attempts, seed) and plans it without running anything (`RunPlan`: the run directory, the recipe, its
stages, the seed); `start_tasks_run` starts it as a detached job or in this process (`Launch`), the run keeping the
recipe as its own. `splinter_sdk::authoring::proposals` proposes tasks imported from directories or a generator stage's
product (`import_tasks` with an `ImportSource`), lists them (`proposals`), and admits or rejects one (`admit_task`,
`reject_task`); `plan_variants` and `start_variants` generate the variants of a task (`VariantsRequest`), proposed from
the run's `variants` stage once it ends. See [Tasks](tasks.md#project-tasks). `splinter_sdk::capabilities` lists, shows and judges a
project's capabilities (`list`, `show`, `status`, returning a `CapabilityStatus` with its evidence), as
`splinter capability` does; see [Capabilities](evaluation.md#capabilities). `capabilities::evaluate` evaluates a
candidate on a capability's collections and promotes it by its requirements from a generated recipe
(`plan_evaluation` over an `EvaluationRequest`, then `start_evaluation` forks the candidate's run as a detached job).
`splinter_sdk::attempts` finds the attempts running now from what their worker recorded (`live_attempts`, each
with a `LiveStatus`: live, gone with why, no live view with why), and reaches one through sven: `follow` (a bounded
stream of `LiveEvent`s a `Transcript` folds), `correct` (one line that steers its turn) and `attach` (sven's own
interface on this terminal), as `splinter attempts` does; see
[Live attempts](../guides/learning-factory.md#live-attempts).

`splinter_sdk::dataset_specs` builds datasets across a project's runs, as `splinter dataset spec` and
`splinter dataset snapshot` do: `load` reads a `DatasetSpec` (`splinter.dataset-spec/v1`) and `DatasetSpec::problems`
checks it alone (`compatible` says which projection an objective is made by); `preview` returns a `DatasetPreview`
(sources, waterfall, every admitted and excluded trial, tasks and families, tokens, samples and every `CheckResult`)
and keeps nothing; `build` returns a `Built` snapshot (new, or the one the same inputs made); `snapshots`, `snapshot`
and `export` (a `SnapshotExport`, read by brain first) read and write them; see
[Datasets](datasets.md#dataset-specifications-and-snapshots). A release, the release store's or a run's promotion,
is read as one `release::adapter::AdapterRelease` (`release::adapter::named`) and leaves through
`release::standalone::export_adapter` (a directory plain brain serves), `release::merge::merge` (folded into its base
by brain) and `hub::publish_model` (a model repository, private unless approved public); `release::rollback` takes a
`RollbackRequest` (alias, earlier release, approval); see [Releases](../guides/releases.md).

`splinter_sdk::endpoint` serves those values read-only over HTTP and reads them back: `serve_run` beside a
controller (`carry_out_served`), `Routes::project` with `serve_until` for a whole project, and `Client` (found
through a run's record by `Client::of_run`, verifying TLS against the authority the run publishes) for a reader;
`ServerTls` and `Authority` are the two sides of an endpoint's TLS; see [Status endpoint](endpoint.md).

## What a caller works with

- **The commands**, one module each, with their requests and reports: `ask`, `sources`,
  `sessions`, `claims`, `absorb`, `tasks`, `timeline`, `solving`, `verify`, `critique`, `datasets`, `train`,
  `release`, `eval`, `lineage`, `status`, `doctor`, `state`, `router`, `served` (rollouts over a served
  policy) and the rest. `absorb::consolidate` takes a
  generation of a policy's claims into the weights.
- **What a command works with:** `Config`, `Context`, `Runtime`, the roles (`roles`), the recorded run (`runs`) and the pipeline
  engine (`pipeline`) a new pipeline is defined on.
- **The layers a caller reaches into**, each under one name: `vocabulary` (what Splinter talks about), `store` (durable
  state), `measure` (verifiers, the release gate), `data` (training data from experience), `knowledge` (intake and
  task generation), `agent` (the sven adapter), `model` (the brain adapter) and `sandbox`.

The crate documents every public item (`#![warn(missing_docs)]`); build the reference with `cargo doc -p splinter-sdk
--no-deps`. The samples under `samples/` are programs written on the SDK alone; see the [examples](../examples/index.md).
