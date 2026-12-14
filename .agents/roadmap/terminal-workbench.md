<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Terminal workbench: a resumable research project in the terminal

Scope: the project a researcher opens with `splinter` in a task repository - every run restarted where it stopped after any crash, a terminal interface (keyboard and mouse) over runs, stages, trials, conversation traces, datasets, training and evaluations, and the structured query and control verbs that interface is built on (items TW-1 to TW-12).

## Status

Designed 2026-12-13 from a cross-project plan, a critique of it against the
sources, and a study of a terminal monitor whose interaction model this one
follows.

Verified 2026-12-14 against a real brain (`brain serve --training`, one
card, CUDA) with Qwen3-0.6B, in an `agent-sft` task repository with a
`splinter.yaml` (two tasks, sven attempts in the `confined` sandbox, an
imported dataset, a 600-step LoRA): `run --detach --serve-status`,
`project status` and `query progress` (frames growing) while it trained;
the controller killed with SIGKILL mid-training, `project recover --apply`
(a second recover started nothing), the run completed with its committed
stages' products unchanged and brain training the candidate once.
`--job-owner` of another host read stages and progress from the files
(no database opened, checked by tracing the reader), and the endpoint
answered with its token and refused without it. The kill found two
defects, both fixed: a restarted controller lost the frames its job sent
while none listened (now followed through `brain-job.json`, the curve whole
and each frame once, `crates/model/src/served_train/job_record_tests.rs`),
and the command line could not detach a correction as the workbench does
(`derive corrections --detach`, `crates/splinter/tests/it/derive_cli.rs`;
the demo recipe now states the step budget a real trainer requires).
`derive corrections --detach` on a finished run's failed trials, the same
model as teacher, launched the fork as a job: the teacher located each fork
point, the continuations ran against brain, `derivation.json` named the
source run and trials, and the source run's files were unchanged.

Built: **TW-6, reading a run across hosts.** A reader on another host
than the run's controller never opens its database: the controller
rewrites `state/status.json` after its commits (a derived view of the
stages, their slot counts and the lease, replaced whole by rename, never
a source of truth; stage and lease changes at once, slot changes at most
once a second, the heartbeat publishing what is pending;
`splinter_store::factory::runstate::status`), and such a reader merges it
with the event log and the committed product manifests, which win
(`splinter_store::factory::observed`). `run::read_run` and
`run::snapshot_of` choose the database only when the lease owner's host
is the reader's, and say which they read (`ReadFrom`); `project status`,
`status RUN`, the query verbs and the workbench read through them
(`crates/store/tests/it/factory_observed.rs`,
`crates/factory/tests/it/run_reading.rs`,
`crates/app/tests/spec/cross_host.rs`).
The workbench draws which it read a run from (`RunSummary::source`:
database, files, or the endpoint with its address) in the runs list's
`from` column and beside the run in the header
(`crates/app/tests/spec/remote.rs`, `crates/tui/tests/render.rs`).
`query progress` (and so `/v1/run/progress`) carries a committed
stage's checkpoints and selected step, which the endpoint reader places
on its curves as the local reader does (`crates/app/tests/spec/remote.rs`).
A trial's conversation read through an endpoint looks its slot up among
its task's trials once and remembers it (the workbench's trial key holds
no pass), so later parts ask only for the trial
(`crates/app/tests/spec/remote.rs`).

Built: **TW-6 (endpoint) and TW-12, a run's and a project's state served
read-only.** `splinter_sdk::endpoint`: a hand-rolled HTTP/1.1 server
(`GET` only, one request per connection) behind a bearer token generated
per endpoint and written `0600`, compared in constant time; request heads
bounded in size and time, requests bounded at once and per second; a run
named by its place in the project, never opened as a path. `run` and
`resume --serve-status [ADDR]` serve the run beside its controller,
recorded in `state/endpoint.json` (what was asked, where it answers) so a
controller `project recover` restarts serves it too; `project serve`
serves the project snapshot and every run's routes. The routes
(`splinter.endpoint/v1`, documented in the manual's status endpoint page)
answer the query verbs' JSON. The workbench reads a run through its
endpoint when the run records one and its controller runs on another host
(`read::EndpointRun`), and falls back to the files when it does not answer
(`crates/sdk/tests/it/endpoint_http.rs`, `endpoint_routes.rs`).
`/v1/run/records` serves a dataset's records by page with their provenance
(sealed refused with `403`), and the workbench reads a remote run's records
and the records a trial became through it; each route answers what the
local query answers (`crates/app/tests/spec/remote.rs`).

Decisions:

- **TLS beyond loopback, under an authority per endpoint.** Each start
  issues a fresh authority and the endpoint's certificate through
  `splinter_model::fleet_tls::issue_for` (the fleet's issuer, generalised
  to subjects of names and addresses), discards the authority's key at
  once and keeps the server key in memory; the authority's certificate is
  published beside the token (`state/endpoint.ca.pem`,
  `project-endpoint.ca.pem`) and readers trust it alone
  (`endpoint::{ServerTls, Authority}`, rustls with ring). A record that
  says TLS is never read in plaintext. `--allow-plaintext-status` (run,
  resume) and `--allow-plaintext` (`project serve`) are the explicit
  opt-out to plain HTTP beyond loopback
  (`crates/sdk/tests/it/endpoint_tls.rs`, `factory_cli.rs`).
- **No control routes.** Control stays with the CLI verbs (`resume`,
  `cancel`, `fork`, `project recover`). A control surface would need: an
  authorisation model finer than one bearer token (who may cancel which
  run), idempotency keys on every mutation, the same checks the CLI makes
  (a changed lock refuses resume, a live controller refuses a second),
  confirmation against the identity a client drew (TW-9), an audit line
  per request in the run's event log, and TLS before it is offered beyond
  loopback.
A detached controller started with `--serve-status`, killed and
restarted by `project recover --apply`, serves the run again under a new
token recorded beside the run; the workbench's reader reads the files
while nothing answers and follows the new endpoint (a reader is renewed
whenever the record's token changes, even at the same address)
(`crates/splinter/tests/it/project_recovery.rs`).

Built: **TW-3, a job handed over before its controller crashed is adopted,
never launched again.** `JobLauncher::recover` finds the launch of a claimed
attempt whose launch record was never written; the Slurm launcher submits each
attempt under a name of its own (`splinter-<spec>-a<attempt>`) and finds it
with `squeue --name`, refusing to guess between two. The job controller asks
before it marks such a job lost and before it launches a retry
(`crates/sandbox/tests/it/slurm.rs`, `crates/orchestrator/tests/it/controller.rs`).
A job that ended while no controller watched is not listed by `squeue` and
stays lost.

Built: **TW-4, training progress kept with the run.** The brain trainer
appends every frame of a training job (`run_spread_action`, and the
feedback regime) to `progress.jsonl` in its attempt directory, the frame's
value as sent, never truncated; `model.train` commits the file with its
product; `observe::progress::progress_of` reads a committed stage's view or
an uncommitted one's working directory into typed points, a restarted job's
frames as a new segment (`crates/factory/tests/it/training_progress.rs`).
An online training stage appends its learner's step frames, as brain sent
them, to `work/<stage>/learner/progress.jsonl` and commits the file with its
product (`crates/factory/tests/it/online/brain.rs`; the committed copy is
asserted in `crates/pipelines/tests/it/online_weights.rs`); the in-process
`brain/train` scratch jobs keep theirs beside the checkpoint
(`crates/model/tests/scratch_progress.rs`). The online file's step frames
carry their figures under `pg` (the reader names them `pg.kl` and the like) and
no top-level `loss` unless brain sends one.

Built: **TW-5, query verbs.** `splinter_factory::query` (the SDK's
`query`, the CLI's `splinter query`) reads runs, stages with their
origin, trials by page under a typed filter, one trial with its ATIF
trace in steps, dataset records with provenance, training progress,
evaluations and events, line by line and paged; every path confined to
the run (`view::confined`), a protected evaluation refused as sealed
(`crates/factory/tests/it/queries.rs`,
`crates/splinter/tests/it/factory_cli.rs`). `view::read_trials` streams
trials for the readers that walk them once.
A stage the run state never began is listed by the keys `splinter plan
--expanded` computes for it, so a row keeps its key when its stage starts
(`crates/factory/tests/it/queries.rs`).
`query project [DIR]` is the project snapshot: the project file as resolved,
and every discovered run with `project status`' verdict, reason and
controller job (`crates/splinter/tests/it/project_cli.rs`).
Lineage is not a query verb: `splinter lineage ID [--up|--down] [--depth N]`
with `--json` or `--yaml` already prints the typed walk of what an artifact
came from and what came from it, and it reads the state root through the
context rather than a run directory, so a `query lineage` would only repeat it.

Built: **TW-1, a project that restarts where it stopped.** `splinter.yaml`
(`splinter_orchestrator::project`) pins the state root, the attempt root and
default bindings under the flags (`crates/splinter/tests/it/project_cli.rs`).
`run --detach` and `resume --detach` check the run as `run` does
(`splinter_sdk::factory::prepare`) and submit `splinter resume RUN` with the
command's global flags, carried as given with paths made absolute
(`crates/splinter/src/cli/carried.rs`). `project status` reads every run
without writing (`RunState::open_read_only`, `run::lease_status`) and gives a
verdict; `project recover --apply` reconciles, then relaunches each
resumable run's controller job as its next attempt (`JobController::relaunch`)
or submits one for a run no job ran (`splinter_sdk::project`,
`crates/splinter/tests/it/project_recovery.rs`). Documented in the learning
factory guide and the configuration page.

Built: **TW-2, faults at the persistence and submission boundaries.** A
controller is ended in a child process at each crash point of every stage
(each run-state commit, a product's first blob, a product committed before
the run state records it; `splinter_store::faults::injection::arm_process`)
and resumed: no committed stage is computed again, the run state is never
ahead of the products, and a crash between a run-state commit and its event
line loses only the line (`crates/factory/tests/it/crash_points.rs`); a full
disk at the event line does the same (`crates/store/tests/it/factory_runstate.rs`).
The real binary's detached controller is killed at its attempt stage, through
a stand-in worker that reports over a FIFO: `project status` says
`resumable`, `recover --apply` restarts it once and the restart repeats no
committed stage, a second detach or a controller of another process never
runs beside it, a changed pinned task makes it `changed` and refuses resume,
and the project's pinned state root survives the home directory
(`crates/splinter/tests/it/project_recovery.rs`). A scheduler accepting a job
before its id is recorded is covered by TW-3.

Built: **a disk that fills inside a commit.** Every write that takes space
(a blob's bytes, a written-then-renamed file, a view copy, the run state's
commit, event line and status file) passes `splinter_store::faults::space`;
`injection::fill_disk` (`fill_disk_process` for a controller) fails that
write and every later one with `ENOSPC` until freed, and a run-state commit
as SQLite's `SQLITE_FULL`, its transaction rolled back. The commit is
injected at the call: rusqlite offers no VFS hook short of registering an
unsafe one. At each write of a publish the committed products stay valid,
the failed one is not committed and leaves no temporary blob, and the
publish completes once space returns (`crates/store/tests/it/disk_full.rs`);
at each write of a controller's run it stops with the full disk named, the
run verifies, the run state is never ahead of the products, and a resume
repeats no committed stage (`crates/factory/tests/it/crash_points.rs`).
Fixed on the way: an attempt's success and its slot's trial were two
commits (`RunState::succeed_attempt`), and a trial reached the arm's attempt
log after the run state recorded it, so a stop between lost it (now written
first, atomically). SQLite's own full-database path is exercised too: with
the database capped at its size (`RunState::limit_pages`, `max_page_count`),
a change that needs new pages fails inside SQLite as on a full disk, leaves
nothing of itself, keeps the lease, and succeeds once there is room. Left
for a mounted small file system: a write that the operating system cuts off
partway (inside SQLite's WAL or a blob) rather than before its first byte.

Decisions made while building TW-1:

- A sixth verdict, `cancelled`: a run a person stopped (`splinter cancel`,
  or its controller job cancelled) is never restarted by `recover`.
- A run whose controller recorded a stage failure needs `attention`, not a
  restart: restarting is safe only for a controller that died without
  saying why.
- A lost controller job on the local launcher is provably gone (its
  processes are asked of the operating system) and is restarted; on any
  other launcher its fate is unknown and it needs a person.
- `recover` restarts a dead controller with the stored command of the job
  that ran it, not the flags of the invocation that recovers, so a run keeps
  the machine settings it was started with.

Built: **TW-7, the application core and renderer, with the first read-only
views of TW-8.** `splinter-app` (tier `interaction`, on the SDK alone): the
read model and its readers behind `read::ProjectSource` (runs, stages with
state and reuse origin, trials, a conversation by part, events; paths
confined to a listed run, strings sanitised, trajectories bounded), one
`BINDINGS` table (help screen and status hints), the pure reducer,
back/forward with per-subject memory of selection, scroll, sort and filter,
the filter language with units and live parse errors, column priorities,
pane geometry shared by drawing, paging and the mouse, and the demo project
(`demo::build`: the vim recipe run to the end, forked, and interrupted by a
lost worker, on the factory's controller with a scripted worker and trainer
that write the factory fixtures' recorded sven trials). `splinter-tui`
(surface): renderer and per-frame hit map, mouse (click, double click, right
click menu, wheel, splitter drag and reset), terminal with input and writer
threads (no frame drawn while the writer is busy; restored on exit, panic,
SIGTERM and Ctrl+Z), the event loop, readers run per subscription.
`splinter tui [--run DIR] [--no-mouse] [--read-only] [--demo]`. Views: runs
and stage trees, trials with a summary, the conversation (chat with folded
tool calls, raw JSON, YAML), events; context menus list control actions
disabled with the command that performs them. Tests: reducer specs and
property tests of selection, scroll, wrap and filter
(`crates/app/tests/spec`), rendered buffers and hit regions at three sizes
(`crates/tui/tests/render.rs`), a pseudo-terminal journey of the binary
(`crates/splinter/tests/it/tui_journey.rs`). The readers read run
directories; when the paged query verbs of TW-5 land they implement
`ProjectSource` instead.

Built: **TW-8 training view, with TW-7's tiered history and plots.** The
workbench lists the runs `project status` lists (the SDK's discovery under
`splinter.yaml`'s run roots). `history::Tiered` keeps a live ring of exact
samples and a coarse ring of buckets (min, max, mean, gaps) merged in pairs
when full, so a whole run stays in bounded memory with spikes and gaps
intact at any width. View `5`: a training stage's series (loss first, every
numeric field brain sent, `null` a gap) with trends, and the selected series
plotted per column (range, mean, gap marks, checkpoints on the axis, the
selected step), by step or wall clock (`x`; a restarted job's clock carried
on). The reader follows the progress file with the factory's
`ProgressCursor` (only appended whole lines) and `checkpoints_of`; the demo
trainer writes frames and a curve (`crates/app/tests/spec/training.rs`,
`crates/tui/tests/render.rs`, the journey).

Built: **TW-8 overview, evaluations, models and jobs.** View `0`: each run's
verdict, reason and action from `project status` (behind
`read::ProjectServices`, answered by the session's `Splinter` handle; the
demo builds its own over a hidden `.home`), committed stages and running
stages' progress (training step, rollout slots); below, every run's findings
from `observe::findings` (deterministic rules over the observation, problems
first), `Enter` leading to the evidence (trials, curves, evaluation,
release). `6` evaluations (decision, difference, interval, paired outcome,
both arms' Wilson intervals, the candidate's pass rate per task, the
interval seed: drawn and printed, `--seed`); `7` candidates and releases
with the chain from the recipe graph (training, dataset, the attempt stages
it drew from); `8` jobs from the state root's records. Observations are
remade only when a run's event trail changes. The demo recipe ends in a
release (`crates/app/tests/spec/project.rs`, `crates/tui/tests/render.rs`,
the journey).

Built: **TW-8 datasets and conversation-to-record.** View `9`, on the
SDK's `query::records` and the dataset description: a run's datasets, the
filtering waterfall with each exclusion reason unfolding into its excluded
trials (each opening its task's trials, slot filtered), and records by page
(`]`/`[`, `v` for the split) with their provenance, a record opening the
trials it came from; a trial's conversation names the records it became and
their supervised messages, and marks each step a supervised message renders
(`supervised in DATASET SPLIT#LINE` on its heading, from the data layer's
`supervised_steps` below) (`crates/app/tests/spec/datasets.rs`).

Built: **TW-7 screens in the manual.** The workbench guide shows the
demo's runs, models (the release with what trained it) and datasets views
at 100x30 as text, redrawn by a render test that fails when a view changes
(an ignored companion rewrites them; `crates/tui/tests/render.rs`). No
image is committed: `make docs/screenshots` draws every view at two sizes
as HTML pages under `target/screenshots`.

Built: **TW-7 rendering budget.** `crates/tui/tests/budget.rs` reduces and
draws every view of a synthetic project far larger than a screen (hundreds
of runs, tens of thousands of trials, thousands of steps and findings, a
hundred thousand training steps) and holds the median frame to a budget; it
is ignored outside the release profile.

Built: **TW-11, bare `splinter` opens the workbench** per decision 0002:
on a terminal (standard input and output both) inside a task repository
(`splinter_sdk::project::is_task_repository`: a `splinter.yaml` or a
`recipes/` directory) it opens the workbench, anywhere else the REPL;
`splinter repl` starts the REPL everywhere (`crates/splinter/src/entry.rs`,
its unit test and the journey's three bare cases). The workbench's `:`
line takes a sentence too (several words whose first is no command),
routed as `splinter "SENTENCE"` routes it: a settled command runs as a
detached job, an unsure reading is asked back with each candidate's
command, a read-only session routes nothing
(`crates/app/tests/spec/sentences.rs`, a scripted classifier).

Built: **TW-10 run comparison.** `observe::compare::runs` (the SDK's
`query::compare`, `splinter query compare RUN RUN... [--seed N]`) matches
evaluations by stage id across runs; each side is the evaluation `query
evaluations` reads, and each pair is comparable only with the same task set
(ids and digests), plan digest, plan seed, baseline binding, candidate base
and protocol read from the stage identities, else every difference is listed
and nothing is paired; a comparable pair is the probe's paired per-task
bootstrap (`crates/factory/tests/it/compare.rs`, the CLI shape in
`crates/splinter/tests/it/factory_cli.rs`, a row in the validation map).
The workbench marks runs (`c`) and compares them (`C`, `Request::Compare`,
read-only, with the views' seed) into a report: per evaluation each pair
comparable with its numbers or every differing aspect and none
(`crates/app/tests/spec/compare.rs`).

Built: **TW-10 saved views.** `query::views` (`splinter query view
save|list|show|run`): `splinter.view/v1` YAML in the project's `views/`
(kind trials, records or stages; named runs inside the project or every run
under its run roots, by recipe; the trial filter; sort; columns), checked
whole and written by rename, listed with the files that do not load, run
through `query::trials`, `records` and `stages`, `null` sorting last
(`crates/factory/tests/it/saved_views.rs`, the CLI query spec).
The workbench saves the trials filter and sort in force (`:save NAME`,
translated to the trial filter grammar, a term without a form refused by
name), lists the views (`:saved`) and runs one (`:saved NAME`) into a report
(`crates/app/tests/spec/saved_views.rs`).

Built: **TW-10 loop, study and probe readers.** `query::campaign`
(`splinter query loop|study|probe`): a loop directory's `gN` runs with
their release, its per-candidate readings by purpose and the observed
evaluations; a study's cells in its order with their axis values
(`Study::cell_values`), run and evaluations; a probe run compared again with
the run it forked on the one knob whose value differs (`knobs::value_of`)
(`crates/factory/tests/it/lineage.rs`, `study.rs`, `observe.rs`, the CLI
query spec). A recipe with workflow stages is observed through its compiled
graph (the workflows read from the run's recorded repository, the recipe's
own stages when they no longer compile there), so an evaluation inside a
workflow (a lineage generation's own `gN.measured`) is observed under its
expanded key, compared and listed, and the loop reader carries it as the
generation's `measurement` in place of its release's reading
(`crates/factory/tests/it/lineage.rs`).
The workbench reads them with `:loop DIR`, `:study STUDY DIR` and `:probe
RUN` into a report, paths confined to the project
(`crates/app/tests/spec/campaign.rs`).

Built: **TW-10 corrected and counterfactual continuations.**
`derive::corrections` (`splinter derive corrections`): a fork correction
exists only as recipe stages, so the run is forked with
`STAGE-corrected-failures` (`attempts.failures`, `include_solved`),
`STAGE-corrected-located` (an `agent` over each failure) and
`STAGE-corrected` (`continue_from`, `tasks` the chosen trials' tasks) added,
and carried out; `--solved-alone` adds `STAGE-corrected-sft` with
`continued: counterfactual`. A chosen slot must be its task's last failed
attempt (the one `continue_from` continues); the derived run's
`derivation.json` names the source run and trials
(`crates/factory/tests/it/interventions.rs`). The failures stage names the
chosen trials' tasks (`attempts.failures`' `tasks`, absent by default so a
recipe without it keeps its identity), so the locating teacher runs over the
chosen trials alone (the same test counts its calls). The workbench marks
trials (`c`) and asks for their correction (`:correct ROLE INSTRUCTION
SCHEMA`), the derived run handed to `project::detach` as a run is
(`crates/app/tests/spec/corrections.rs`).

Built: **TW-10 trial exclusion through the review file.** The review
format (`splinter.review/v1`, its writer and readers) is
`splinter_factory::review`, re-exported as `splinter_sdk::review`;
`derive::exclude` (`splinter derive exclude RUN --stage --slot --reason`)
appends a rejection naming the trial's target and trace digest
(`review::append_trial`), and `dataset.project` with `reviews: FILE` (pinned
like any input, `sft` only) leaves such a trial out as `rejected_in_review`
until a later approval of the target (`crates/factory/tests/it/trial_exclusion.rs`,
the review unit tests). The workbench's reject of a trial calls it.

Built: **TW-8 data layer, an evaluation's arm trials.** An arm is
committed to the run's product store and never viewed in the run;
`query::arm_trials` and `arm_trial` (`splinter query trials|trial --stage
EVAL --arm baseline|candidate`) read it by the digest the evaluation's result
names, through the same file source an attempt stage's view is read
through (`query::trials::Source`), paged, filtered, sealed refused
(`crates/factory/tests/it/arm_trials.rs`). The workbench's `Enter` on an
evaluation opens its candidate arm's trials through these reads (a stage key
`EVAL/_arms/SIDE` is read from the product), and each trial's conversation
with `arm_trial` (`crates/app/tests/spec/project.rs`).

Built: **TW-8 data layer, releases with their lineage.**
`lineage::releases` (`splinter release list --lineage [--depth
N]`): every release of the state root with its lineage walked up as
`splinter lineage --up` walks it (`crates/pipelines/tests/it/lineage.rs`,
`crates/splinter/tests/it/json_output.rs`). The workbench's models view
lists them after a run's candidates and releases (`stored`, the lineage
below each; `ProjectServices::releases`, `crates/app/tests/spec/project.rs`).

Built: **TW-8 release acceptance path.** A promotion that promotes a
candidate names what trained it in `release.json` (`trained_from`: the
training stage, the dataset stage and its product digest, no directory: the
run is the one holding the release); `query::release` reads it back checked
against the run's dataset product, and `query::supervised_step` goes from a
record (split, line, supervised message) to the trace step it renders (by
id) with its tool calls and its trial (pass, slot, the attempt whose trace
it names) with its grade (`crates/factory/tests/it/release_path.rs`). The
workbench's `Enter` on a release opens that dataset's records, a record its
attempt, whose conversation marks the step; a release that promoted
nothing, one made before `trained_from`, one whose dataset changed and a
stored release say so (`crates/app/tests/spec/acceptance.rs`, over the
demo).

Decisions:

- **The release store's releases name no factory record.** They are made
  by absorb, consolidation and predictive release over the experience
  database; no factory run writes one, so their lineage
  (`release list --lineage`) is the walk they have and the workbench says
  they name no factory run.

Built: **TW-8 data layer, compute.** `splinter_sdk::compute::of`
(`splinter query compute RUN`): the state root's jobs that ran the run's
controller (launcher, the workers asked for, every attempt's last record
with the ranks its launch started; `Workspace::job_history`), and what the
run recorded (`query::compute::recorded`): each committed training stage's
devices from brain's account in its report, each brain server committed
stages reached from their revision manifests, and the run's `baseline-v1`
record (`baseline.json`). Each kind is recorded or absent with why; nothing
is sampled (`crates/factory/tests/it/compute.rs`,
`crates/splinter/tests/it/project_cli.rs`). `/v1/run/compute` serves what
the run records, its jobs absent with why (they are the reader's state
root's, read locally), and the workbench's `:compute` of a remote run reads
it there (`compute::of_reader`). An evaluation or rollout stage records the
servers it reached but no device time of its own: brain accounts device
time per training job only. The workbench shows it with `:compute` for the run in focus,
each absent kind with why (`crates/app/tests/spec/campaign.rs`).
The workbench's comparison, campaign and compute reports are the command
line's text, rendered once by `splinter_sdk::report`; the command line's
text is pinned byte for byte over the demo
(`crates/splinter/tests/it/report_text.rs`).

Built: **TW-8 data layer, a supervised message mapped to its step.** The
`sft` projection records in `supervision.jsonl`, for each supervised
message, the trace step it renders (`supervised_steps`: the agent step whose
calls, scoped as the record names them by `splinter_data::scoped_call_id`,
are the message's, or the last that said the same answer); `query::records`
returns it, absent for a product made before
(`crates/factory/tests/it/record_steps.rs`). Datasets imported or extended
from records (`dataset.import`, `dataset.extend`) have no trace and record
none.

Built: **TW-9, control.** Every action is a request
(`splinter_app::control::Request`) the reducer emits and the event loop
performs on a thread of its own through `SdkControl`, each by the SDK call
its CLI verb makes; anything that carries a run out is a detached job
(`project::detach`, `project::fork`, `project::replicate`), so closing the
workbench stops nothing. New run (`+`, `:new`): the project's recipes and
the standard workflows, a form generated by `binding_form::form` (type,
default, description, allowed values from the operation registry) beside
the raw `splinter.bindings/v1` document, both editing one value, every edit
checked as `validate` checks it (every problem at once) with the expanded
plan shown when valid, the bindings optionally written to
`bindings/RECIPE.yaml`; the workbench goes to the run once it is listed.
Resume, retry (a failed stage resumes its run, a failed or lost job is
`jobs retry`), fork (the same form), replicate (`fork --replicate`: every
seed the run's recipe states drawn again, `bindings::reseed`), cancel
(confirmed, refused when the run in focus is no longer the one the dialog
named), verify (a report) and export (`exports/NAME.tar.zst`). Review
decisions on trials, tasks and records through the shared
`splinter_sdk::review` writer `view --reviews` uses. Play hands the terminal
to `splinter play ... --no-run` with the input thread held, takes it back
and resumes the run detached. `--read-only` disables every mutating action
with why and its command. Enablement follows the run's verdict, a sealed
stage (`query::is_sealed`) and an interactive one. Tests: reducer specs of
every action's enablement and dialogs (`crates/app/tests/spec/control.rs`),
the form drawn (`crates/tui/tests/render.rs`), the CLI and the workbench
giving the same expanded plan, the same problems and the same stage
identities (`crates/splinter/tests/it/workbench_control.rs`), the
replicate (`crates/splinter/tests/it/project_cli.rs`) and a pseudo-terminal
journey: a new run on the demo project's teacher recipe, watched running,
cancelled on a yes, resumed (`crates/splinter/tests/it/tui_journey.rs`).
A run read through its status endpoint says which stages are sealed and
interactive: `query stages` rows carry both (`query::is_sealed`,
`query::interactive_stages`, the one derivation the file reader uses too),
the endpoint refuses a sealed stage's trials, trial and progress with `403`,
and the file readers refuse them as well, so a refused read is never
answered from the files (`crates/sdk/tests/it/endpoint_routes.rs`,
`crates/app/tests/spec/remote.rs`, enablement compared on both reads).
The decisions of the project's review file (`review::read`, the shared
`splinter.review/v1` reader) are shown on the trials, tasks and records they
concern, a decision `splinter view` made about a trial's file included: a
`review` column with the one that stands (a trial's own last approval or
rejection over its task's, a note deciding nothing), each with its note in
the trial's summary and above the records, and a `review=` filter term
(`crates/app/tests/spec/reviews.rs`, `crates/tui/tests/render.rs`).
Play is driven end to end: the demo has `runs/played`, an interactive
stage with one session played by the scripted worker's `play`, and a
pseudo-terminal journey plays another through a stand-in worker's scripted
session; the terminal is handed over and taken back, the run is resumed
detached and lists the new session (`crates/splinter/tests/it/tui_journey.rs`).
The worker of a played session keeps the terminal's foreground process group
(`crates/factory/tests/it/worker_play.rs`).
The bindings document is edited in `editor::TextEditor`, reducer state with
no I/O: undo and redo of whole edits (a word typed, a paste, a field's edit;
bounded), a selection by shifted keys, `Ctrl+A` or a mouse drag (`Hit::Text`
per drawn character, `MouseAction::Drag`), cut, copy and paste through the
workbench's own clipboard (`crates/app/tests/spec/editor.rs`, the form's hit
regions in `crates/tui/tests/render.rs`). Nothing reaches the system
clipboard: the terminal layer writes no OSC 52 sequence, and the workbench
spawns no program to copy.
Rejecting a trial in the workbench is `derive::exclude` (a rejection naming
its trace, which `dataset.project`'s `reviews:` honours), task and record
decisions the shared review writer (`crates/app/tests/spec/reviews.rs`,
`crates/app/tests/spec/control.rs`).

Decisions:

- **The project is the task repository**, the working directory `init`
  writes (`recipes/`, `collections/`, `environments/`, `reviews/`). A small
  `splinter.project/v1` file adds only what nothing else holds: the run roots
  to discover, the state root and job attempt root to pin, and a default
  `splinter.bindings/v1` file. Model defaults stay in the bindings file,
  connections and grants in the machine configuration, interface layout in a
  per-user file. A repository without the file still opens: the working
  directory is the run root.
- **The interface owns no work.** Every action it offers is a CLI verb with
  `--json` and `--yaml` output first, so a script or an agent runtime drives
  the same project the same way. Neither sven nor brain depends on Splinter,
  so an agent reaches it through those verbs, never a library.
- **Closing it detaches.** A run is started as a job (`splinter jobs submit`,
  detached workers, found again after a restart); its controller holds the
  run's fenced lease and skips committed stages, so restarting a dead
  controller of an unchanged run is always safe and is done on open without
  asking. Only an external job whose fate is unknown needs a person; it is
  never resubmitted blindly.
- **YAML for what people write and read; the stores keep their formats.**
  Project file, bindings, saved views and filters, and `--yaml` output are
  YAML; every detail view can show its object as YAML. Content-addressed
  products, ATIF traces, `controller.db`, and append-only logs (events,
  reviews, training progress) keep their formats: changing a hashed
  product's serialisation changes its identity, and a YAML log cannot be
  appended to or read line by line safely.
- **Bare `splinter`** opens the interface on a terminal inside a project;
  the REPL and the sentence front door keep working
  (`.agents/decisions/0002-bare-splinter-opens-the-workbench.md`).
- **Interaction model:** one thread owns the interface state; readers feed
  it over bounded channels; a pure `reduce(state, model, event, now,
  effects)` does no I/O and reads no clock; one bindings table generates the
  help screen, the status hints and the manual's key table; a hit map
  rebuilt every frame resolves the mouse against the identities actually
  drawn, so a click or drag can never act on a row that moved; input draws at
  once, data updates are coalesced, and nothing is drawn while the terminal
  writer is blocked (a stalled SSH session stalls nothing else); expensive
  readers run only while a view subscribes to them; every untrusted string
  (traces, tool output, task text) is sanitised of control and escape
  sequences before it is drawn.
- **No value is invented.** Unmeasured, pending, stale, estimated and
  unknown states are distinct and visible, never `0`; a stage shows whether
  it ran, was reused, was imported by a fork, waits, or was halted by a floor.
- **Sealed material is refused by type.** An examination's hidden tests,
  solutions and item-level verdicts never reach a view; only the signed
  aggregate does.
- **Layering:** a new tier between `sdk` and `surface` holds the
  terminal-independent application state (`splinter-app`); the renderer
  (`splinter-tui`) is a `surface` crate next to the binary. The conversation
  view renders ATIF itself: only the adapters reach sven.

What exists and is reused: the durable controller and its product store
(`splinter-factory::run`, `splinter-store::factory`), resume, fork, cancel,
`loop`, `study`, `probe`, `observe` (the insights), `lineage`, the job
system with its local and Slurm launchers (`splinter-sandbox::job`),
`--detach-on-interrupt` and the trainer's resume key, `play`, and the
`splinter.review/v1` review file `splinter view` writes.

### Definition of done, checked 2026-12-14

Each criterion the workbench was planned against, with what shows it.

- **Independent of any web platform**: nothing in Splinter depends on one;
  `make check/gates/repo-scope` passes.
- **Project survives restarts**: `splinter.yaml` pins the state and job roots
  on the project's volume; `project_recovery.rs` restarts with the home state
  deleted.
- **Idempotent resume**: `crash_points.rs` kills the controller at every
  crash point and at every write of a full disk; no committed stage is
  recomputed. Repeated on gpu0 with a real brain run.
- **Closing the workbench never stops work**: every action that runs is
  detached (`workbench_control.rs`); a SIGKILLed controller left brain's job
  training (gpu0 run).
- **Ambiguous external jobs are never resubmitted**: Slurm attempts are
  adopted by name (`slurm.rs`, `controller.rs`); a lost non-local job is
  `attention`, never restarted.
- **Every object inspectable through its relations**: release to dataset
  record to trace step to tool call to grade (`acceptance.rs`,
  `release_path.rs`).
- **Mouse equals keyboard**: `mouse.rs`, the hit-map render specs and the
  pseudo-terminal journeys.
- **YAML for configuration and export**: `splinter.yaml`, bindings, saved
  views, `--yaml` on every command (`json_output.rs`).
- **Complete conversations**: ATIF steps, tool calls and supervision marks
  (`conversation.rs`), sealed stages refused at every layer.
- **Datasets traced to experience and admission**: waterfall, record
  provenance and supervised steps (`datasets.rs`, `queries.rs`).
- **Training visible and recoverable**: progress frames kept with the run
  and followed across a controller restart (gpu0 run: every frame, once).
- **Evaluations grounded**: comparison pairs numbers only for comparable runs
  (`compare.rs`), nested workflow evaluations observed.
- **Large data loaded incrementally**: paged queries, streaming trials,
  viewport rendering, the release-only frame budget (`budget.rs`).
- **Local and Slurm**: local launcher verified end to end; Slurm against
  stand-in scheduler programs only (below).
- **Untrusted terminal content inert**: every drawn string sanitised
  (`readers.rs`), the text forms of `query` likewise.
- **Crash boundaries and interaction tested automatically**: the suites
  above; the whole workspace suite passes (with `brain` on `PATH` for the
  samples and `TMPDIR` outside the repository).
- **Every operation programmable**: each workbench action is an SDK call
  with a CLI verb.
- **Existing commands unchanged**: bare `splinter` keeps the REPL outside a
  project and with `splinter repl` (decision 0002); the CLI specs pass.
- **Offline demo**: `splinter tui --demo` holds finished, forked, failing,
  played and released runs.
- **Documented**: `docs/guides/workbench.md`, the query and endpoint
  references; `make docs/check` passes.

## Needs a GPU run or hardware

- The TW-2 matrix on a real Slurm cluster (allocation expiry, a node lost
  mid-training) and in a container restarted on a persistent volume.
- A long training run watched from a second machine that shares the run's
  files over a network file system (TW-4, TW-6): the reader on another host
  is verified with `--job-owner` on the controller's machine only.
