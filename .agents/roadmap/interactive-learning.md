<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Interactive learning: teaching a model a capability from an empty project

Scope: the workbench path from an empty project to a released, verified model improvement - project and task authoring, live and corrected agent attempts through Sven, message-level trajectory refinement with replay, graded and calibrated semi-autonomous curation, interactive datasets, capability-oriented evaluation and model release - as required in `.agents/research/interactive-learning-workbench.md` (items IL-1 to IL-8).

## Status

Where it stands (2026-12-15). Every item IL-1 to IL-8 is built in the
domain, the SDK, the CLI and the workbench, and the end-to-end
qualification (`make test/e2e/workbench`) passes every mandatory check on
real components without a card (the execution worker in the confined
sandbox, sven on its mock model, brain on the CPU toy base, a Hub
emulator). What is not yet shown, item by item (the detail of each is
below and under the open headings):

| Item | Open |
|---|---|
| IL-1 authoring | runs on a served model (a task created and run, variants by a served author); attack probes and a detached import through a real worker and controller (verified in process and in the worker suite); a reward an agent's background process writes after verification starts is not guarded |
| IL-2 live attempts | the docker same-user case (needs a rootful daemon); reading a live attempt from a second machine (verified with a stand-in sven and socket) |
| IL-3 refinement | the acceptance on a served model; a user turn cannot be omitted or replaced in a derived trajectory (by design) |
| IL-4 curation | a decision model that meets its criteria (needs a real base and more labels); the curation draft in a pseudo-terminal journey |
| IL-5 datasets | the acceptance on a served model |
| IL-6 training and evaluation | continuing a full champion with `start:`; a full candidate's base weights digest (its manifest digest is recorded) |
| IL-7 release | the release store's single-file consolidation checkpoints are not exported |
| IL-8 qualification | the served run (`make test/e2e/workbench/served`, Qwen3-4B on one card) to its gate's decision: its first run was refused with evidence and its second stopped during evaluation; the research series; container loss on a persistent volume; a real brain process killed mid-job (the client side is tested against a stand-in) |

Specified 2026-12-14. Built on the terminal workbench
(`.agents/roadmap/terminal-workbench.md`): projects that restart where they
stopped, the query and endpoint surfaces, the workbench's views and control.
Already in place and reused: `splinter init --template`, `splinter play`
(Sven in the task's sandbox, `guided` sessions), review decisions with
`derive exclude` feeding `dataset.project` (supervised fine-tuning only),
`derive corrections` and `continued: counterfactual`, the dataset objectives
and projections with supervision provenance, `model.train` through brain with
progress kept, evaluation plans and `query compare`, releases, aliases and
`publish` (a private dataset repository). Training-set fit is labelled apart
from validation loss.

IL-1, built so far: `splinter init DIR` without a template writes an empty
project (`splinter.yaml`, `collections/tasks.yaml` over `tasks/`,
`environments/default.yaml` with its Dockerfile, `capabilities/`, `tasks/`;
`splinter_sdk::project::init`); `splinter tasks new` writes a task as a
`splinter.task/v1` file (flags or `--spec`, never over a task), each
revision recorded by the digest the lock pins with the one it replaced and
each collection change as a content-addressed snapshot in `records/`
(`splinter_sdk::authoring`); `splinter tasks validate` checks a task's
files (image, instruction, verifier, nothing hidden within reach) and runs
`nop` and `oracle` attempts through `attempt.collect` on the worker
(verifier runs, doing nothing fails, reference passes), each result
appended to `records/task-validations.jsonl`; `tasks.pin` takes `ids`;
`splinter tasks run` generates an `attempt.collect` over a pin of exactly
the chosen tasks (agent by name or `profiles/NAME.yaml` profile), shows the
plan (`--plan`), keeps the recipe as the run's own and starts it detached
(`plan_tasks_run`, `start_tasks_run`). Validated on the real worker: a
manifest task with a solution is valid; one whose start already matches
its expected files fails `nothing-fails`. Capabilities
(`splinter.capability/v1`, `capabilities/NAME.yaml`) by reference, every
problem named; `splinter capability list|show|status`, the status from the
project's evaluations and attempts with its evidence
(`splinter_sdk::capabilities`). In the workbench: the project's configuration as a
form beside its YAML (`p`, `:config`), every problem shown, saved atomically
(`Project::save`); the Tasks view (`t`) over the project's collections, each
task's attempts and passes across runs and its attempts listed, played in
Sven where an interactive stage holds it; a new task written from a form
beside its YAML (`T`), the Tasks view then opening on it selected, and a task's new revision (Edit), each edit checked by
`authoring::problems`; tasks validated (`V`), the last validation shown;
chosen tasks run from a form whose plan is shown (`R`), detached; tasks
imported as proposals (`splinter tasks import`: Harbor task folders,
manifests, or a generator stage's product such as a repository's history,
practice from documents or sessions, or a task's variants), each kept as a
copy named by its pinned digest, inspected, then admitted into a collection
(revision and snapshot recorded) or rejected with the reason
(`splinter_sdk::authoring::proposals`); `splinter tasks vary` generating a
task's variants from a recipe whose product is proposed; in the workbench
the import form (`I`), the proposed tasks beside a task's attempts with the
decision form, and Generate variants on a task; the
Capabilities view (`a`) with each status and its evidence; a capability
naming its datasets and releases by reference (`RUN#STAGE`) and compared
across releases (each release's promoted candidate judged by its
evaluations on the capability), in `capability status` and the
Capabilities view; the
overview's project lines and next steps, which a project without runs opens
on.

IL-2, built so far: a headless sven attempt serves its session on a control
socket the host reaches (a short host directory bound at `/splinter/live`;
proot binds a socket with a long host path elsewhere); the worker fixes the
session id (sven names a session after its trace's stem), records it with the
socket, slot, start and identities in the trial's `agent/live.json` before the
agent starts, connects from the host and records why when it cannot; the report
and the graded trial carry `live` with the interventions counted;
`attempt.collect` takes `live` (on by default), evaluation arms never serve one.
`splinter_agent::live` reaches a session only through the `sven` executable
(probe with why it is gone, a bounded follower over `sven attach --events`, a
one-line correction, `sven attach --tui`); `splinter_sdk::attempts` and
`splinter attempts live|follow|correct|attach` find running attempts again from
the records after any restart (live, gone with why and never a success, or no
live view with why). `query trial` marks `intervention` and
`after_intervention`, the trial filter takes `interventions`; the workbench's
Attempts view (`A`) follows the selected attempt live, attaches (`e`, the
terminal handed over as Play does) and corrects (`s`, `:steer`), and its
conversation marks interventions. Verified: the worker suite's corrected live
attempt (real worker, proot, sven's mock model: followed, corrected through
`sven attach`, the verifier passes because of the correction, the trajectory
and report record it), the adapter against real sven, app specs; by hand,
the same attempt on the real worker listed, followed, attached to
(`splinter attempts attach`, left with sven's `/quit`), corrected and finished
through the `splinter` binary, its report counting the intervention.
A run's status endpoint serves its running attempts read-only
(`/v1/run/attempts`, and `/v1/run/attempt` for one session's bounded
transcript read through `sven attach --events`; token required, a protected
evaluation's stage never listed or read; correction and attach stay with the
attempt's host); the workbench lists and follows the attempts of a run read
through its endpoint (they name it and refuse `e` and `s` with why; an endpoint
that does not answer is said), and the overview counts the running attempts
(live, gone and without a live view, each with why) and opens the Attempts
view. Verified with a stand-in sven and control socket (sdk endpoint tests, app
specs); not with a controller on a second machine.
An agent running as another container user than the worker, whose socket the
host cannot connect to (a connection closed without a word, or refused by the
system), is recorded `unavailable` with the reason and the session id kept,
shown as no live view and never as gone or a failure; verified on the
decision itself in the worker's suite (`test_live_user.py`) against a socket
that behaves so, and in the SDK on a recorded attempt; by hand with real
sven run as another user (its socket is `0600` to that user, a root host
connects and is closed on without a word).

## Not started (outside this release)

In order; each is usable on its own and ends in its acceptance.

- **IL-1 Project and task authoring.** Built (see Status). Also built:
  validation's adversarial probes (`splinter_knowledge::factory::attack::
  sandbox_probes`, each one attempt of the worker's `adversary` agent in the
  task's own sandbox, recorded as an `attack:NAME` check; a verifier that
  passes one makes the task not valid, naming the shortcut; verified with
  the stub worker in `splinter-factory/it/task_validation` and on the real
  worker under proot in `test_adversary.py`, which also found and fixed a
  reward an agent planted in `/logs/verifier` standing for the verifier's);
  the one-step import (`tasks import --from-repository|--from-documents|
  --from-sessions`, a generated recipe whose run proposes its `tasks` stage
  when it commits, `task_proposals::settle` from `carry_out`; `tasks vary`
  runs the same; sessions read by `source.sessions`; verified in
  `splinter-factory/it/task_import` and `splinter/it/import_cli`, the
  latter carried out against a scripted endpoint; the workbench's Import
  form offers the three sources and starts the run, app unit tests); a task
  written, revised, imported or admitted is listed at once
  (`Effect::Reread` of the inventory, app spec). What remains: the
  acceptance run with a real model (create and run a task from an empty
  project without writing a recipe: `tasks run` has been planned and
  started against the worker, its attempts not made on a served model yet;
  generating ten variants with a served author model and running the
  admitted ones, verified with a scripted author and the stub worker, not
  yet on brain); the adversarial probes and a detached import run on a
  real worker through `tasks validate` and the controller job (verified in
  process and on the worker suite only); an agent's background process that
  writes the reward after verification starts is not guarded against.
- **IL-2 Live attempts and intervention through Sven.** Built (see
  Status). The acceptance through a factory run is automated by the
  end-to-end qualification (`make test/e2e/workbench`): the base agent's
  live attempt on the real worker in the confined sandbox is followed and
  corrected through `splinter attempts`, the correction found by `query
  trial` on the committed stage. What remains: the docker case ran on a rootless daemon (`test_live_docker.py`,
  an image built from a pinned base already in the local store): an image that
  sets another user serves its session, the host is refused the private socket
  and the attempt records `unavailable` with why and runs on (it had failed:
  the agent could not bind in a directory only the worker could write, and an
  image with no `/workspace` could not start the agent); followed and
  corrected in docker is skipped there with its reason, since a rootless
  daemon runs a container's root as another host user than the worker, and
  needs a rootful daemon.
- **IL-3 Trajectory refinement.** A project-wide Trajectories view; stable
  message identifiers; message dispositions (supervise, context only,
  omit) as append-only annotations; derived trajectories by content
  identifier; a projection preview through the dataset's own projection
  (tokens by the target tokenizer, rendered record, loss mask); structural
  and causal validation with evidence classes; replay of a derived
  trajectory with the verifier. Acceptance: refine a trajectory into a
  valid training record, replay it, and find the original unchanged.
  Domain built (`splinter_factory::refine`, `::trajectories`): message
  ids `DIGEST#STEP` on every queried step; `splinter.annotation/v1`
  dispositions and notes in `annotations/messages.jsonl`; derived
  trajectories `trajectories/HEX.json`; structural and causal validation
  with evidence classes; the preview through the build's one per-trial
  projection (`run::dataset::trial_record`), tokens counted by brain's
  dataset check; `attempt.collect` `replay:` and a replay recorded as an
  event a dataset checks against the replay's trial; `dataset.project`
  `annotations:` and `admit:`; `splinter trajectories` over
  `splinter_sdk::trajectories`. Verified on recorded traces with the
  scripted worker and trainer (`splinter-factory/it/trajectory_refinement`,
  `splinter/it/trajectories_cli`). The Trajectories view is built:
  `splinter_factory::trajectories::list` (every trial of the project's
  committed, unsealed attempt stages with family, capabilities, agent,
  model, status, verification, review, admitting datasets, interventions
  and refinement state; `KEY=VALUE` filter before paging), `splinter
  trajectories list`, and the workbench's `y` view paging it and opening
  the conversation (app reducer and render specs, the guide's screen).
  The message-level editor is built in the conversation viewer: messages
  marked by `MessageId` (`c`, `J` and shift-arrow ranges, ctrl/shift-click);
  supervise, context only, omit and restore with a typed reason, and
  notes, through `annotate`/`note` (author: the configuration's owner),
  refused in the SDK's words; undo before a commit appends the reverse
  marking; the recorded view names each disposition (omitted struck) and
  `P` shows the projected record from `preview` (draft, or the current
  commit): counts, tokens (absent with why), per-message loss mask,
  structural and causal findings, evidence class, revisions, replays and
  the record line; `E`/`b` replace or add a message in the editor and
  commit it (earlier edits carried on); `W` commits, `=` compares
  revisions message by message; `@` starts `start_replay` as a detached
  job (`splinter trajectories replay --project`), refused when not needed
  (`check_replay`); the replay's fork keeps only the stages its tasks come
  from. `demo::refine` refines one demo trajectory for the guide's
  screens, and every demo attempt records its own session id. Verified: app reducer specs, `TestBackend`
  render specs at three sizes with hit maps, the guide's screens, and the
  acceptance as a pseudo-terminal journey on the demo
  (`splinter/it/tui_refinement`: a failed action context only, a check
  omitted, the projected record with tokens and loss mask inspected,
  committed, replayed as a detached job on a stand-in worker, verified
  derived, the recorded run unchanged). The preview renders the record
  through brain's `check_dataset` with `render` (target's chat template and
  tokenizer, the dataset's reasoning mode, the build's own line): per
  example, its runs of one loss-mask value, shown by `P` (so also by the
  dataset builder's `:record`) and `splinter trajectories preview`; without
  a brain, or from one that renders nothing, the per-message mask with why
  (`Trainer::render_lines`; `splinter-factory/it/trajectory_refinement`,
  `brain_trainer`, the app's refinement spec, `splinter/it/trajectories_cli`
  against the stand-in brain; a started brain renders the toy base's
  records with runs that expand to its counts,
  `splinter-pipelines/methods/brain_api`).
  Counterfactual trajectories (requirements section 10, with branching and
  generated corrections from section 7), domain built
  (`splinter_factory::refine::counterfactual`, `::transformation`,
  `trajectories::{derive, counterfactuals, compare, choose}`): a
  counterfactual is a derived trajectory carrying its transformation
  (branch, correct-action, replace-tool-call, remove-redundant,
  remove-instructions, alternative-solution, inject-fault, shorten,
  generate-correction), branch point, the turn its continuation adds, the
  reason and the proposal it applies, named by a `counterfactual`
  annotation event, never a `commit` (no dataset applies it to the
  recorded trial). `replay` runs it: the kept steps' tool calls again, the
  agent on from the branch point (an injected fault's failed result pinned
  on its kept call); a generated correction runs as
  `derive::corrections` restricted to its trial, the teacher held to the
  branch point by a generated schema (`keep_through` constant), its
  guidance the continuation's turn. Evidence: verified derived only once a
  run its trial backs passes; `compare` sets the original beside the
  derived execution (actions, messages, tokens, verification); `choose`
  writes which side trains as review decisions of both trials (the derived
  side only once verified). Verified with the scripted worker and teacher
  (`splinter-factory/it/counterfactuals`). Model proposals and batches
  (`counterfactual.propose`, `counterfactual.apply`,
  `splinter_factory::transform_proposal`, `trajectories::{run_batch,
  proposals, accept}`): a model answers structured data only (kind,
  message ids, reason), checked against a schema and the trajectory (no
  kind that writes a message), kept in `trajectories/proposals.jsonl` until
  a person accepts it, the counterfactual then naming the proposal;
  batches are factory runs with one item per trajectory, what a run
  committed stored when it ends and before the next is planned, so a
  stopped batch continues without asking twice; a transformation that names
  no message is applied to each selected trajectory once. Verified with a
  scripted proposer (`splinter-factory/it/counterfactual_batches`).
  `splinter_sdk::counterfactuals` and `splinter trajectories
  branch|transform|correct|counterfactuals|compare|choose|propose|proposals|
  accept|batch` (`splinter/it/counterfactuals_cli` on the demo with a
  stand-in worker); in the message editor `>` branch, `!` generated
  correction (the `teacher` role), `:transform`, `:propose-transforms`,
  `:accept-transform`, `:cf-compare`, `:train`, each run as a detached job
  and listed with its run, evidence and choice in `P` (app specs, the
  guide's screens, the `splinter/it/tui_counterfactuals` pseudo-terminal
  journey on the demo: a failed attempt branched and corrected by a
  scripted teacher, both verified on a stand-in worker, a scripted model's
  proposal accepted and run, compared, the derived side chosen, the
  recorded run unchanged). The editor writes a corrected action or replaced
  call itself: `:transform correct-action|replace-tool-call REASON` opens
  the selected message prefilled (the action as a message, or its calls),
  checked as the SDK checks a counterfactual (`check_derive`, nothing
  written), and saving makes the counterfactual and starts its run as a
  detached job (the journey writes one and finds its run verified). A
  counterfactual batch over the trajectories marked in the Trajectories
  view (`c` marks, drawn with a `+`; `:cf-batch propose MODEL|apply KIND
  REASON`): each marked trial resolved to its real slot through
  `splinter_sdk::trajectories::slot_of`, started detached through
  `start_batch`, its progress read from its run alone
  (`counterfactuals::batch_progress`, over the reader curation batches
  share) and shown in the view's title, what it committed stored as the
  page is read (app reducer, control and read specs, the render spec at
  three sizes with its hit map, `splinter-factory/it/counterfactual_progress`,
  the `splinter/it/tui_counterfactual_batch` pseudo-terminal journey). What
  remains: the acceptance run on a served model and the real worker.
  An injected fault is the failed result of the kept call: the
  counterfactual keeps the action with its recorded results and names the
  calls it pins (`Counterfactual::pinned`, the continuation's `pinned`),
  the worker stages them and passes sven `--pinned-results`, so the agent
  reads the fault as the tool's own result and the trace marks the
  observation `extra.sven.pinned`; the comparison lists such a step as an
  injected fault (`splinter-factory/it/counterfactuals`, the worker's
  `test_agents` and, on real sven's mock model, `test_pinned`).
- **IL-4 Graded, calibrated curation.** Grading policies apart from task
  verification; curation examples and policies; a structured decision
  model; calibration on a separate labelled collection (false acceptance and
  rejection apart); resumable batch curation; a Curation view with the
  review queue. Acceptance: apply ten reviewed decisions to a hundred more
  trajectories with measured decision quality, interrupted and continued.
  Domain built (`splinter_factory::curation`, `::curate`, the
  `curation.grade` and `curation.propose` operations): grading policies
  (`splinter.grading-policy/v1`, criteria by verifier, code measures or a
  schema-checked model role) and append-only grades with policy version,
  model identity and input digest, a person's apart, disagreements read
  back; curation policies (`splinter.curation-policy/v1`) and examples from
  reviews and corrections; proposals checked against the schema, the
  trajectory and the policy, kept and never applied until a person accepts;
  calibration on a labelled collection disjoint by trace from the examples
  (false acceptance and rejection apart, admission and disposition
  agreement, Wilson intervals), routing every proposal to a person below the
  policy's criteria; batches as factory runs with one item per trajectory,
  resumed without asking twice; the review queue's groups and verdicts
  written through the review and annotation writers. Verified with the
  scripted worker and decision model (`splinter-factory/it/curation`: ten
  reviews, calibration, a hundred more stopped and continued, corrections).
  `splinter curation grade|person-grade|grades|disagreements|example|
  examples|check|propose|calibrate|queue|accept|reject|change|dataset|
  compare` over `splinter_sdk::curation` (`splinter/it/curation_cli`); a
  decision model's training set projected from reviewed examples (calibrated
  traces left out) and a candidate held to the policy's criteria on unseen
  trajectories. The decision model end to end without a recipe written by
  hand (`curate::decision_model`): `splinter curation train-decision-model`
  names the model by what it is made from, writes its records and starts a
  generated recipe (`dataset.import`, then the training form's
  `model.train`) detached, its settings held to brain's contract;
  `release-decision-model` keeps the run's candidate as a champion record
  (`champion:curation/decision-models/ID#model`, served from its adapter),
  calibrates it, compares it with the current model and releases it
  (`curation/decision-models.jsonl`) only when it meets every criterion;
  `propose` and `calibrate` without `--model` ask the latest release
  (`splinter-factory/it/decision_model` with the stub trainer and scripted
  models; `splinter/it/curation_models_cli`: `propose` against a live
  stand-in endpoint, the training planned, refused in brain's words, and
  started). The Curation view (`u`): policies with problems and
  calibrations (false acceptance and rejection with intervals), each
  curation policy's queue by group with counts, a proposal beside its
  trajectory (dispositions and reasons per message, routing, grades),
  verdicts through `decide` from a form (accept, reject, change prefilled),
  `accept_routine` with its calibration, a person's grade, policies edited
  beside YAML, batches over marked trials, the trajectory selected in the
  Trajectories view or a stage started detached (`start_batch`), each trial
  named by the slot its own pass recorded (`trajectories::slot_of`), stored
  as the view reads (`import_batches`), and each unfinished batch's progress
  (items done, failed with why, running or stalled) read from its run state
  (`batch_progress`) and listed under the queue, its run opened from the
  policies' menu
  (`splinter-app/spec/curation`, `curation_control`, the tui render and
  budget specs, the `splinter/it/tui_curation` pseudo-terminal journey).
  Run on a started CPU brain over a toy base (`splinter/it/started_brain`,
  ignored): `train-decision-model` ran as a detached job over two reviewed
  examples and committed an adapter, and `release-decision-model` served it
  through brain's adapter directory as the policy's decision role, calibrated
  it on three labelled trajectories the model was not trained on and refused
  it with the criteria's evidence: every reply was an abstention (not a
  decision of the policy's schema), so false acceptance and rejection are
  unmeasured, never `0`, and admission agreement's interval (0 to 0.56) falls
  below the 0.7 required. No release was written. A connection that names no
  URL asks whatever brain `sven` finds on the machine, so the project names
  the started brain's. What remains: the acceptance run on a served model and
  the worker, and a decision model that meets the criteria (a toy base cannot,
  nor can three labels measure it); the draft of a proposal's change in the
  conversation viewer not run through the pseudo-terminal journey. A
  proposal's dispositions are changed in the conversation viewer: the
  Curation view's menu opens the trajectory with them as a draft, the
  refinement's disposition commands change it, and `W` writes it through
  `decide` (`splinter-app/spec/curation_draft`).
- **IL-5 Interactive datasets.** A builder over sources, revisions,
  annotations, policies and objective with a preview; mandatory checks
  (schema, template, length, mask, duplicates, sensitive data, evaluation
  leakage, family separation); immutable snapshots and revisions; export
  checked by brain. Acceptance: build, inspect and export a dataset from
  reviewed trajectories of several runs; a changed annotation makes a new
  revision and leaves the first unchanged.
  Domain built (`splinter_factory::dataset_spec`): `splinter.dataset-spec/v1`
  specifications over the trials of several runs, projected by
  `dataset.project`'s own SFT projection (`run::dataset::sft::project`, the
  stage's engine taking its sources as a value); objective and projection
  compatibility from one table (`run::dataset::compatible`); the eight
  mandatory checks, the template one through brain's dataset check
  (`Trainer::check_lines`); immutable snapshots in a product store under
  `datasets/snapshots/` keyed by every input's digest; preview; export with
  the portable formats, read by brain first; `splinter dataset spec` and
  `splinter dataset snapshot` over `splinter_sdk::dataset_specs`. Verified
  with the scripted worker and trainer (`splinter-factory/it/dataset_builder`,
  `splinter/it/dataset_spec_cli`). A curation policy is a source
  (`curation: NAME`): its review queue over the sources' trials, only its
  `approved` group admitted (`not_accepted_by_curation` otherwise, with
  where the trace stands), the policy's version and every accepted trace
  in the snapshot (`splinter-factory/it/dataset_builder`). Preference,
  feedback and distill specifications are built across runs by their own
  views (`run::dataset::views::project`, the stage's engine taking its
  sources as a value): a pair joins a pass and a fail of one task in two
  runs, trials named by `RUN/STAGE`; brain reads a pair as its two
  conversations; policy gradient (one policy's samples) and retrieval
  (answers' passages) are refused with why. The workbench's dataset
  builder (`control::datasets`): the specification as a form beside its
  YAML, opened on a run or the marked trials, every edit previewed, saved
  once its snapshot is built; `:snapshots`, `:record` (to the trial),
  `:snapshot-export` (`splinter-app` spec `datasets`, the
  `tui_journey` pseudo-terminal journey). The project's snapshots are rows
  of the Datasets view beside a run's datasets (name, digest, objective,
  records, created, sources); the selected one's provenance (sources,
  curation policy, annotation and review revisions, seed, split, checks)
  is its detail, its records page in the records pane
  (`splinter_sdk::dataset_specs::snapshot_records`, each record with its
  trial), and a record leads to its trial in its own run
  (`splinter-app` spec `snapshots`, `splinter-tui` render spec,
  `splinter-factory/it/dataset_builder`). Built, inspected, exported with
  brain's real dataset check and trained without a recipe (`splinter
  dataset snapshot train`: the snapshot's records imported, then the
  training form's `model.train`, checked by brain with `validate_only`;
  a specification's `usage_policy` states the terms its release carries)
  in the end-to-end qualification on the CPU toy base (IL-8). What
  remains: the same on a served Qwen3.
- **IL-6 Training and capability evaluation.** Built: a training
  configuration over `model.train` as a form beside its YAML (the Datasets
  view's Train a candidate on it) and `splinter dataset train`, a fork of
  the dataset's run with one more training stage, resolved and held to the
  contract brain publishes for its training action
  (`GET /v1/capabilities`), and checked by brain as its stage would send it
  (`train` with `validate_only`, the datasets published to the artifact
  store first: brain's footprint, cards and per-dataset counts, or its
  refusal naming dataset and line; `Trainer::validate`,
  `TrainingForm::validate`), with `checkpoint_every`, started detached;
  `curation train-decision-model` checks its run the same way over the
  records it writes (`splinter-factory/it/brain_trainer`, the app's
  training spec and `splinter/it/curation_models_cli` against the
  stand-in brain). The `full` method trains a full-weight candidate:
  `model.train` with `method: full` is checked and trained as brain's
  `full_train` under the stage's resume key, installed as
  `local/<the key>` and served by name; the candidate commits the
  checkpoint's files (`kind: full`, `installed_as`), evaluation serves it by
  name and promotion keeps its checkpoint with the champion
  (`splinter-factory/it/full_candidates`, `brain_trainer`,
  `splinter-model/served_full` on the stand-in brain); the form, `dataset
  train --method full` and the SDK's plan send its settings as `full_train`
  takes them. A started brain on the CPU toy base answers the check
  (`splinter-pipelines/methods/brain_api`: plan, footprint, the dataset's
  counts; brain refuses `checkpoint_every` without the run's `resume_key`,
  so the check sends the run's own key), and a pseudo-terminal journey of
  the form against it shows brain's `full_train` answer, starts the fork,
  which trains every weight on brain, and commits the full candidate on the
  same running server, which serves the installed checkpoint at once
  (`splinter/it/started_brain`, ignored). A full candidate records the
  checkpoint-manifest digests brain reports of its base and of the installed
  files (`base_manifest_digest`, `installed_manifest_digest`; absent when
  brain does not report them), and a checkpoint brain says it did not serve
  (`served: false`) fails the load check in brain's words and the run says
  why (`splinter-factory/it/full_candidates`, `splinter-model/served_full`). Evaluation collections by kind are built: a
  capability's `collections:` (baseline, transfer, negative control,
  efficiency) beside `evaluations` and `retention`, and `final:` a
  collection that says `sealed: true` with the protected plan examining
  it; `collection::load` and `task_sources` refuse a sealed collection
  (so resolve refuses pins, attempts, dataset projection, development
  plans and harness search on it, and bound folders reaching its tasks),
  and `query::sealed` refuses every stage of a run that read it before
  it was sealed (queries, saved views, the endpoint); baselines record
  their configuration (models, agents, sandboxes) and each candidate is
  compared with them (`splinter-factory/it/sealed_collections`). The
  final collection's signed examination is labelled `final` in
  `capability status`, matched by the content of the capability's final
  plan (an observed evaluation carries its plan's digest), verified on a
  protected evaluation with a signing examiner in
  `splinter-factory/it/sealed_collections`. Capability
  acceptance is built: `splinter_factory::capability::acceptance::judge`
  judges each requirement (`acceptance.min_pass_rate`,
  `acceptance.min_difference`, `retention.max_drop`; met, failed or
  unmeasured) on a candidate's evaluations with the next learning step,
  used by `capability status` and by `promotion`'s `capability: NAME`
  (a failed or unmeasured requirement is not promoted, each judgement
  recorded in `release.json` and the report; limits no evaluation of the
  recipe measures refused at resolve); the Capabilities view lists them
  and opens the run's datasets from one not met. Verified with the
  scripted worker and trainer (`splinter-factory/it/capability_acceptance`).
  Evaluate and promote without a recipe is built: `splinter capability
  evaluate CAPABILITY --candidate RUN#STAGE [--promote [--requires
  PURPOSE]] [--final] [--plan]` (`splinter_factory::capability::evaluate`,
  `splinter_sdk::capabilities::evaluate`) forks the candidate's run with
  one evaluation per evaluation collection of the capability, each against
  the base under the same agent, budget and environment, the plans written
  under `evaluations/CAPABILITY/` by content, and a promotion held to the
  capability's requirements (a promotion that does not require a target
  is held to the retention limit alone); the Models view's candidate menu
  (`:evaluate CAPABILITY`) and the Capabilities view's capability menu
  call it (`splinter-factory/it/capability_evaluation`,
  `splinter/it/authoring_cli`, `splinter-app` spec
  `capability_evaluation`).
  Acceptance: train a candidate and measure its improvement on unseen
  tasks and its retention.
- **IL-7 Release.** The Models view with parentage and decisions;
  standalone adapter export shown to serve on brain; merge and export
  through brain; publication to a Hugging Face model repository (private by
  default, licences and sensitive data checked, a model card from
  evidence); rollback. Acceptance: export and serve a validated model
  without Splinter.
  Built (`splinter_pipelines::release::{standalone, merge}`, `rollback`):
  `splinter release export` writes an adapter release as a directory plain
  `brain serve --serve-adapters` serves, shown on a toy base with a real
  brain (`splinter-pipelines/methods/release`); `splinter release merge`
  through brain's `merge` job, the weights checked against brain's digest
  and related to the release and candidate (`merged.json`); `rollback
  --to`, the artifact verified, moving on approval with the history kept
  (`splinter-pipelines/it/release_tools`); `splinter release export --gguf
  TIER` (`release::gguf`): the release merged by brain, the merge written
  as a quantized GGUF by brain's `export` job, fetched and checked against
  brain's digest, related to release, candidate and merge
  (`exported.json`), an interrupted export carried on without merging or
  exporting twice (`release_tools`, `release_faults`,
  `splinter-model/served_train_jobs` against the stand-in brain). `splinter publish
  model`: a release in a Hugging Face model repository, private by default,
  terms, secrets and item-level material checked, a card from the recorded
  evidence, public only on approval with a licence
  (`splinter-pipelines/it/hub_model`, against the Hub emulator). A run's
  promoted release (`release.json`) goes the same way: one
  `release::adapter::AdapterRelease` read from either kind, which export,
  merge and publication take (`splinter_factory::promoted` reads the run's
  side; `release_tools`, `hub_model`).
  The base's licence is read from its checkpoint's metadata
  (`splinter_model::licence`) and recorded with the release
  (`provenance.base_license`); public publication needs `--license` only
  when the base states none (`hub_model`). The Models view's release
  actions (`control::releases`): export, merge, a GGUF export
  (`:release-gguf TIER DIR`), publication (public ones
  planned by `hub::plan_model_publication` and confirmed against the
  drawn identity) and rollback (confirmed against the alias's release)
  on `RUN#STAGE` or a stored id (`splinter-app` spec `releases`, the
  `tui_journey` export journey on the demo). Against a started brain on the CPU toy
  base (`splinter-pipelines/methods/brain_api`): a merge exported as a Q8_0
  GGUF, fetched and checked by digest; `release export --gguf Q8_0` end to
  end through the command line on a started brain, of a run's adapter
  release (merged, exported, fetched, `exported.json`) and of a full
  candidate's (exported from its checkpoint with no merge)
  (`splinter/it/started_brain`, ignored). A full candidate's release leaves
  by the same paths as an adapter's: one `release::model::ModelRelease`
  whose weights are an adapter or a checkpoint, exported with
  `checkpoint-manifest.json`, written as a GGUF from its published
  manifest, published with every file, never merged
  (`splinter-pipelines/it/release_full`). The base a full candidate was
  trained from is named by the checkpoint-manifest digest brain reports for
  it, recorded on the candidate beside the digest of the installed files
  (`base_manifest_digest`, `installed_manifest_digest`); the release's
  `base_digest` stays the digest of the base weights file, which brain
  reports for an adapter only. A factory run's promoted
  adapter, trained on the CPU toy base, exported and served by plain brain
  is a step of the end-to-end qualification (IL-8). The Models view's candidate
  detail is built (`splinter_factory::observe`: a candidate's resolved
  training configuration, its parent and each release's decision with the
  capability requirements judged): the parent (the base, a candidate of
  the run or a champion's adapter), the configuration with an unstated
  setting absent, the datasets it trained on (`m` shows the dataset in the
  Datasets view), its evaluations and its release decision
  (`splinter-app` spec `candidates`, `splinter-factory/it/observe`,
  `capability_acceptance`). A champion's adapter is named by its digest and
  the run's own release when that made it the champion; a release of
  another run or of the state root's store is not named. A run's promoted
  adapter release enters the release store with `splinter release admit RUN
  --alias ALIAS` (its gate the run's promotion, no training summary the run
  did not measure), so alias moves, the served manifest and `rollback`
  cover it like any release (`splinter-pipelines/it/factory_release`).
- **IL-8 Qualification.** The end-to-end procedure of the requirements,
  the fault tests they list, the research series, and the product
  measurements taken before the work as the reference; carried out with
  each item, not after the last.
  Fault matrix (requirements section 17): each condition, the test that
  covers it, and what it shows (committed artifacts verify, completed
  operations do not run again, what cannot be recovered is reported).
  Covered before IL-8 (`terminal-workbench.md`, TW-2 to TW-4):
  - Controller termination at every durability boundary:
    `splinter-factory/it/crash_points` (child killed at each run-state
    commit, first blob and product commit; resume repeats nothing) and
    `splinter/it/project_recovery` (the real detached controller and its
    worker SIGKILLed; `recover --apply` restarts once).
  - Disk exhaustion at every write: `splinter-store/it/disk_full`,
    `crash_points` (full disk), `factory_runstate` (event line).
  - Incomplete writes: a product killed at its first blob (`crash_points`);
    a torn progress line (`served_train::job_record` specs); a torn record
    line is reported, never skipped (`project_records`).
  - Controller killed mid-training: the job adopted from `brain-job.json`,
    every frame once (`served_train::job_record` specs; gpu0 run).
  - Scheduler job accepted before its id was recorded:
    `splinter-sandbox/it/slurm`, `splinter-orchestrator/it/controller`.
  - Curation batch stopped by its model server going away, continued
    without asking twice: `splinter-factory/it/curation` (in process).
  Added for IL-8:
  - Brain server termination during training
    (`served_train::job_record` specs, a stand-in brain that dies mid-stream):
    back with the job, it is followed on with no second job and every
    frame once; back without it (restarted), the job is reported lost
    with brain's words, never a success, and a resume asks for it once,
    the curve continuing; unreachable past the reconnects, the job stays
    recorded and a resume adopts it. Fixed on the way: a job whose brain
    could not be reached lost its record, so the resume asked for a second
    job beside one that may still train.
  - Interrupted model export (`splinter-pipelines/it/release_faults`, a
    child killed at each crash point of `release export`): the directory
    holds nothing or the whole export (adapter hashing to its manifest's
    and the release's digest), the retry completes, a whole export is not
    written again and a changed one is refused. Fixed on the way: a killed
    export left a partial directory that a retry refused as holding files
    (now written beside it and renamed into place whole). A GGUF export
    (`release export --gguf`) killed at each of its crash points and its
    merge's: `exported.json` is whole and its file hashes to its digest, a
    retry completes, merging again only when no merge was recorded and
    exporting again only when no export was (`release_faults`); brain's
    export job is adopted from its record or answered from what it made
    (`splinter-model/served_train_jobs`).
  - Interrupted merge (`release_faults`, a child killed at each crash
    point of `release merge`; `splinter-model/served_train_jobs`, a merge whose
    process died while brain merged): the retry completes, a recorded
    merge is answered from its record (weights verified) without asking
    the trainer, and brain's merge job is followed from its record, never
    asked for twice. Fixed on the way: an interrupted merge's directory
    refused every retry, its record was written in place, and brain's
    merge job was not recorded, so a retry would have asked for a second.
    A merge whose brain job ended and was forgotten before `merged.json`
    was written adopts the checkpoint installed under its name, its weights
    verified against brain's digest (`splinter-model/served_train_jobs`):
    what a merge job answered is kept in its working directory before brain
    forgets the job, and the same request there is answered from it.
  - Interrupted curation (`splinter-factory/it/curation_faults`, the batch
    in a child ended after five answers, and at the first, middle and last
    record it stores into the project): run again it asks only about the
    trajectories nothing was decided for, each once; the queue ends with
    one proposal per trajectory and a further run asks nothing. Fixed on
    the way: a batch killed while storing its run's results planned a
    smaller batch next and asked again about what the first run had
    decided (the run is now named among the batch's inputs until its
    results are stored, and the next batch stores them first).
  - Interrupted dataset build (`splinter-factory/it/dataset_faults`, a
    child killed at each crash point of a specification's build: records
    and checks written, snapshot record written, the snapshot's first blob
    and every step of its commit): no partial snapshot is ever listed, the
    next build completes once (reusing a snapshot committed before the
    crash) and an identical build reuses it. No defect found.
  - Network failure for remote reading (`splinter-app/spec/remote_faults`,
    the reader on another host behind a relay that drops every answer
    mid-body; the endpoint stopping whole is `remote` and
    `remote_attempts`): a cut answer is never taken (the reader says it was
    cut off), the run is listed from its files and says so, the running
    attempts and a live session are reported unreadable and the
    workbench keeps what it read before as stale with why, and the
    endpoint is read again once the network is back. Fixed on the way: a
    cut answer was reported as one that is not JSON, blaming the server.
  - Agent termination during an attempt (worker suite
    `test_live.py::test_an_agent_killed_mid_attempt...`, real sven on its
    mock model SIGKILLed while it serves its live session;
    `splinter-core/it/factory/classify`): the attempt still has its
    report, carrying the agent's exit code, never a reward of 1, and the
    classifier makes it an agent error (`agent_killed`, the signal named),
    never graded and retried as an infrastructure failure. Fixed on the
    way: the kill was invisible in the report, so the attempt was graded a
    model's 0.
  - Worker termination during an attempt, the controller alive
    (`splinter-factory/it/worker_faults`, a stand-in worker process that
    records each attempt's live session as the worker does and is then
    SIGKILLed; `interrupted_runs` for losses that spend no retry): the run
    stops naming the signal, no attempt of the batch is recorded, the live
    records stay unfinished with nothing serving their sessions (the SDK
    lists them gone with why), and a resume attempts each lost slot once
    and completes. No defect found.
  - Workbench termination mid-edit (`splinter/it/tui_faults`, the real
    binary on a pseudo-terminal SIGKILLed with the configuration form
    edited and with the new-task form filled in, neither saved): the
    project's files are byte for byte the committed ones (the task
    committed before, its revision and snapshot records), and reopened the
    workbench lists the committed task, holds no form and quits cleanly.
    Draft semantics: an open form, with its undo, is held in the
    workbench's memory and is lost with it; nothing of it reaches the
    project until saved. A message disposition or note is an append-only
    event in `annotations/messages.jsonl` from the moment it is applied
    (CLI, or a Curation verdict accepted), so everything applied before a
    kill is kept and a derived trajectory exists only once committed
    (written whole and renamed). No defect found.
  Remaining: container loss on a persistent volume (hardware); the
  workbench's message editor once it exists (its drafts then need the
  same test); a process-level kill of a brain job's own process (the
  stand-in brain's outage covers the client's side only).
  End-to-end qualification (`make test/e2e/workbench
  WORKBENCH_OUT=DIR`, `scripts/e2e/workbench/qualify.py`): the
  requirements' procedure on real components without a GPU, every
  mandatory check asserted and the product measurements written to the
  run's `report.md` and `report.json` (never to tracked files). Components:
  the execution worker in its `confined` sandbox, sven on its mock model as
  the base agent (a profile of the project), brain serving and training
  the toy qwen3 base on the CPU (its template given a place for tool calls
  so sven can be served on it), a scripted author and decision model, and
  a Hub emulator. The steps: an empty project initialised and opened in
  the workbench; a capability with held-out, transfer and retention
  collections and their tasks written; the task validated; run live with
  the base agent; watched in the Attempts view; followed and corrected
  through sven; finished with one intervention; graded (code and a person
  apart); a wait omitted and the closing reply set to context; the
  projected record inspected in the editor (`P`) and through the command
  line, rendered by brain token by token; committed, replayed and verified
  with the original unchanged; six variants written, admitted and run (the
  mock solves three); six reviewed (two examples, four labels); a curation
  policy; the decision model calibrated on the labels; a batch curated; the
  uncertain (the corrected attempt) shown in the Curation view and decided
  by the person; a dataset built from what curation accepted, inspected,
  exported with brain's check and trained (brain's `validate_only` first)
  as a detached run; the Training view followed; the controller SIGKILLed
  mid-training, the workbench reopened, `project recover --apply`; the run
  finished with no stage computed again, one training job and every step
  once; the candidate and the base evaluated on held-out, transfer and
  retention tasks through sven against brain by `splinter capability
  evaluate --promote` (its recipe and plans generated, the run keeping the
  recipe); the capability's gate refusing the candidate with each
  requirement judged (the toy does not learn to call a tool, so its pass
  rate stays at the base's); a second `capability evaluate --promote
  --requires retention` over the same evaluations (none computed again)
  making a release held to the retention limit alone; the Models view
  listing the candidate once with both decisions; that release exported,
  served by plain brain under its digest, published to a private model
  repository with its card, and its lineage read (the run's `observe`: the
  release's candidate, its training, its dataset and the attempt stages it
  drew from, and the snapshot's curation policy). The product measurements
  in the run's report: time to the first attempt, review time, wrong
  automated decisions (only decisions the decision model made on its own
  that a person reversed; its calibration disagreements are reported
  apart), work repeated after the kill, transfer, retention, improvement
  per training record, hand-written configuration files (card hours not
  measured: no card). Result (2026-12-15, after `capability evaluate`):
  every mandatory check passes, the completion criterion that no standard
  operation needs a recipe or an evaluation plan written by hand among
  them. The configuration still written by hand, each a choice no command
  can make: the capability and its three collections, sven's mock
  responses and the profile that runs them, the live and the evaluation
  environments (a confined sandbox; the machine's strongest would be
  Docker), the grading and curation policies and the dataset
  specification. Fixed on the way, each with a regression test: a
  confined attempt with a confined network failed before its session
  started (its socket filter refuses the control socket); the worker's
  progress reached `--json` answers; an approval had no command
  (`derive approve`); a replay or correction of an agent bringing its own
  model lost its profile and was refused; the workbench's projected record
  of such an attempt had no target (now the specification that learns from
  it); a promotion narrowed to retention promoted nothing; a snapshot could
  not be trained without a recipe; a release trained on trajectories could
  not be published (no terms could be stated, and a training report's
  token counts were taken for credentials); the Models view listed a
  candidate once per promotion stage of its run, the second time with its
  evaluations' purposes unrecorded (`splinter-app` spec `candidates`); a
  candidate's detail said "another model's: " for records of an agent that
  brings its own model (`splinter-factory/it/observe`); a promotion naming
  a capability judged its acceptance criteria whatever it required, so a
  release requiring only retention could not name the capability
  (`capability_acceptance`).
  On a served model (`make test/e2e/workbench/served`, `qualify.py
  --model`): the same procedure with sven on a model of the store, served
  by brain on one card, as the base agent and the evaluated candidate; the
  model's files are linked into brain's own store under the run's
  directory, so the store is only read. Its capability is a ledger format
  the held-out tasks name and never define (both numbers joined by `+`,
  `->`, the sum): the base does not know it, the person corrects the live
  attempt through sven, and six failed variants are corrected by replacing
  the action that wrote the answer, each committed and replayed (verified
  by the task's verifier); four plain sums the base solves are kept beside
  them, and retention is six plain sums. Chosen: Qwen3-4B on gpu0 (CUDA,
  `--max-batch 8`): serving it took about 20 GB of the 24 GB card and a
  rank-16 LoRA on its 3.3k-token records about 20.6 GB (brain's
  `validate_only`), so the two share the card in turn; Qwen3-1.7B (about
  15 GB serving, 14 GB training) could not follow a format it was given
  (it copied the example), and Qwen3-8B does not fit training on one card.
  Budget: 11 records, 30 steps of one record, learning rate 2e-4, rank 16;
  brain trained at about 116 optimiser tokens per second on the P40 (load
  224 s, steps 817 s, finalising 155 s of 1203 s). Result (2026-12-15, the
  format then putting the sum first, `5 (2+3)`): 48 checks passed through
  the export (live attempt corrected, refinement replayed, variants
  corrected and replayed, curation, dataset, training with the controller
  killed and recovered, no stage computed again and every step once,
  `capability evaluate`, the release over the same evaluations); the gate
  refused the candidate with each requirement judged: held-out 1 of 6
  against the base's 0 of 6 (`min_pass_rate` and `min_difference` failed),
  transfer 1 of 3 against 0 of 3, retention 6 of 6 against 6 of 6 (met);
  the candidate wrote the format on six of nine unseen tasks but a wrong
  sum, which it had to write before the numbers it adds. Card hours: 0.618
  for the run, 0.339 of them training. The format now puts the sum last and
  the corrected variants span the held-out values' range, 40 steps. That
  run (same model, card and settings; 11 records, 877 supervised tokens,
  about 20.9 GB on the card by `validate_only`) passed 41 checks through
  training: the live attempt corrected, six variants corrected and
  replayed, curation, the dataset, 40 steps trained once each with the
  controller killed and recovered and no stage computed again, and the
  evaluation generated from the capability. It was stopped while the
  evaluations ran, so it established no gate decision: nothing was
  promoted, and whether this candidate improves on the held-out tasks is
  not known. Card hours: 0.746 for the run until stopped, 0.432 of them
  training (load 251 s, steps 1124 s, finalising 154 s). Fixed on the way,
  each with a regression test: `trajectories commit --edits` refused its
  documented `{replace: ...}` maps and every JSON file (`trajectories_cli`);
  a qualification interrupted in a step wrote its report as passed
  (`scripts/e2e/workbench/test_record.py`). Unverified: the served
  procedure's steps after the evaluation (the gate on a promoted
  candidate, the Models view's wording for a served model's records, plain
  brain answering on the card) have not run on a served model; the toy
  scenario passes every check after these changes.
  Seen, by design: a user turn cannot be omitted or replaced in a derived
  trajectory, so a correction a person sent stays in its record as
  context, and a training request that defines what the held-out tasks
  only name teaches nothing (an earlier run: held-out 0 of 6, and the
  candidate lost the newline on retention, 0 of 6).

## Needs a GPU run or hardware

- The served qualification with the sum-last ledger format on gpu0
  (`make test/e2e/workbench/served`) run to its end: the gate's decision on
  the candidate (promoted, or refused with its evidence), the release path
  on a served model and card hours per verified improvement; the first
  run's refusal and the second's partial result are recorded under IL-8.
- The research series on the hash-transformation benchmark (IL-8), with
  Qwen3-8B as the target.
