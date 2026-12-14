<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Interactive learning workbench: requirements

The requirements for making the terminal workbench a complete workbench for
teaching a model a capability: start from an empty project, author tasks,
run and correct agents, refine and curate their trajectories, build a
dataset, train, prove transfer and retention, release. Status and order of
work: `.agents/roadmap/interactive-learning.md`. Written in controlled
language (ASD-STE100 style): one instruction per sentence.

## 1. Rules

- Keep the existing architecture: the factory executes operations, the
  store keeps artifacts, the workbench (`splinter-app`, `splinter-tui`) is
  the one interface. Do not develop a second workbench.
- Make each operation an SDK call first. Use it from the CLI and the
  workbench. Do not implement one operation in two components.
- Sven executes agents and owns agent sessions. Do not implement an agent
  runtime in Splinter.
- Brain executes models: inference, training, adapter operations, model
  export. Use its API. Do not implement training or model conversion in
  Splinter.
- YAML for definitions people edit; ATIF for trajectories; JSONL for
  training records and append-only records; the existing canonical formats
  for content-addressed artifacts. Do not change an artifact format without
  a technical requirement.
- Keep original experience immutable. Keep verification out of the agent's
  reach. Keep training and evaluation data apart. Keep every human decision
  and every model decision recorded and reproducible.
- Do not release a model without evidence of improvement. A completed
  training job is not evidence.
- An unmeasured value is absent, never 0. An estimate says it is one.

## 2. Objects

Splinter manages these objects and the relations between them: project,
capability, task (and its revisions), collection (and its snapshots),
environment, attempt, trajectory, annotation, grading policy, curation
policy, dataset, experiment, candidate, evaluation, release.

| Object | Mutability |
|---|---|
| Project configuration, capability, policies | editable, versioned |
| Task revision | immutable once an attempt used it |
| Original trajectory | immutable |
| Annotation, review decision | append-only |
| Derived trajectory, dataset snapshot, checkpoint, evaluation, release | immutable |
| Champion alias | movable |

## 3. Project

- `splinter init DIR` without `--template` makes an empty project that opens
  in the workbench: `splinter.yaml` and the directories the objects below
  need, nothing else. The templates stay.
- The workbench shows the project configuration and changes it, validating
  every change before it is saved.
- The overview shows capabilities, tasks, running and finished attempts,
  trajectories awaiting review, datasets, training jobs, candidates,
  evaluations, releases and errors that need a person, each with its next
  operations; an operation that cannot run says why.
- Acceptance: initialise an empty project, open it, add a task, close the
  workbench, open it again: everything committed is there.

## 4. Capability

- A capability (`splinter.capability/v1`, `capabilities/NAME.yaml`) states
  what a model should learn: description, task collections, training
  objectives, evaluation collections, acceptance criteria, retention
  requirements. It refers to tasks, datasets, experiments and releases; it
  copies none.
- Its status comes from evaluations, never from training loss: not
  measured, baseline measured, in development, improvement measured,
  acceptance criteria met, regression found; each with its evidence.
  Capabilities compare across releases.

## 5. Tasks

- A Tasks view. A task is created without a recipe: identifier,
  instruction, family, environment, input files, tools, execution limits,
  verifier, expected output; in the existing task formats; Harbor import
  and export stay.
- Each task revision has a content identifier. Changing a task makes a new
  revision related to the old one; a revision an attempt used never
  changes. Adding a task to a collection makes a new collection snapshot
  and invalidates no earlier attempt.
- Validation before execution: the environment, the files, the verifier
  runs, the reference solution passes when there is one, doing nothing
  fails; the verifier stays out of the agent's reach; the result is
  recorded.
- Generation from tasks, documents, repositories, agent sessions,
  instructions and capabilities, through the existing generators; generated
  tasks are inspected, rejected or admitted before they join a collection.
- Acceptance: create a task in the workbench, validate it, generate ten
  variants, inspect and admit some, run them; earlier attempts stay valid.

## 6. Agent execution

- Select tasks, a model, an agent profile, an environment and a number of
  attempts; the plan is computed and shown; the factory runs it. No recipe
  is written by hand for a standard operation; the generated recipe is
  kept with the experiment.
- Each attempt runs in its environment through the existing sandbox and
  Harbor integration, without access to the verifier or other attempts;
  the environment identity, starting state and every model and agent
  setting needed to reproduce it are recorded.
- Live execution in an Attempts view: agent status, current message, tool
  calls and results, elapsed time, tokens, errors, model and environment;
  incomplete data marked incomplete.
- Human intervention extends `splinter play` and goes through Sven: start a
  guided attempt; attach to a running attempt where the runtime supports
  it; send a correction; detach and let the agent continue. One
  authoritative session; attaching never starts a second agent. Each
  intervention is recorded in the trajectory with its relation to the
  actions after it.
- The session has a durable identifier recorded with the attempt; a lost
  connection is restored when the session lives, and the reason is shown
  when it does not; an incomplete attempt is never reported as a success.
- Acceptance: start an autonomous attempt, watch its messages and tool
  calls, attach through Sven, correct the agent, detach, let it finish, and
  find the correction in the trajectory Splinter shows.

## 7. Trajectories

- A project-wide Trajectories view, filtered by task, family, capability,
  agent, model, status, verification, review status, dataset and human
  intervention; paged; the conversation viewer stays.
- Refinement never changes the original: each refinement is its own object
  with a content identifier and its relation to the original.
- Each message has a stable identifier. One or more messages take a
  disposition, with a reason and an author; a later decision supersedes an
  earlier one, which stays in the history:

  | Disposition | Training context | Training loss |
  |---|---|---|
  | Supervise | included | included |
  | Context only | included | excluded |
  | Omit | excluded | excluded |

  Supervision applies only to messages the objective can supervise.
- Editor operations: annotate, change supervision, omit, restore, replace
  or add a message in a derived trajectory, select a part, branch, generate
  a correction, replay, compare revisions; on several messages at once;
  undo before commit; a new revision after it.
- Projection preview: the original with omitted messages shown, the
  projected trajectory, each message's supervision; original, projected,
  supervised and context tokens by the target model's tokenizer; omitted
  and supervised message counts; the rendered training record and the loss
  mask Brain will use; the same projection as the dataset build.
- Structural validation: message order, tool call and result pairing,
  references, tool definitions, system instructions; an invalid record is
  refused, never silently dropped.
- Causal validation: a transformation that changes the environment history
  needs a replay; one that removes needed instructions needs independent
  verification. Evidence classes: original recorded execution, verified
  derived execution, unverified synthetic trajectory, invalid; a dataset
  policy states which it admits.
- Acceptance: mark a failed action context only, omit an unneeded message,
  inspect the projected record with its token counts and loss mask, replay
  it, verify the task result, and find the original unchanged.

## 8. Grading

- Task verification (did the agent complete the task) and trajectory
  grading (how good were its actions) are separate measurements.
- Configurable criteria: correctness, tool use, efficiency, recovery,
  instruction compliance, independence, output quality, training
  suitability; deterministic where code can measure, a model otherwise;
  evidence kept with each grade.
- A grading policy is versioned YAML naming the model role and the output
  schema; every model output is validated against it; the policy, model
  and input digest are recorded; a changed policy overwrites no earlier
  grade.
- Human grades are kept apart from model grades; disagreements are shown
  and feed the policy.

## 9. Curation

- Approve or reject a trajectory or a derived trajectory, and name the
  objectives it suits. A rejected trajectory stays in the store and may
  serve as a negative example.
- Curation examples: reviewed trajectories with the decisions, reasons,
  grading policy, objective and resulting projection, kept in the project.
- A curation policy (versioned YAML): admission and exclusion criteria,
  message rules, evidence and grading requirements, decision model, human
  review requirements; examples as the model's input.
- The decision model returns structured output only: each affected
  message, the operation, a reason, and whether a person must review it.
  Its output is validated before anything is applied; no executable
  instruction from it is accepted.
- Calibration on a separate human-labelled collection never used to build
  the policy: false acceptance and false rejection apart, agreement on
  dispositions and on admission; confidence alone is not evidence; below
  the stated criteria every decision goes to a person.
- Batch curation over a collection, in parallel within resource limits;
  each decision stored; an interrupted batch continues without repeating a
  decided item.
- A Curation view: unreviewed, approved, rejected, needing replay, needing
  a person, conflicting; each proposal accepted, rejected or changed; a
  person's correction becomes another example.
- A specialised decision model may be trained through Brain on reviewed
  examples, kept apart from the task-solving model, evaluated on unseen
  trajectories and released only when it meets its criteria.
- Acceptance: review ten trajectories, make a policy from them, calibrate,
  apply it to a hundred more, correct its mistakes, stop the batch,
  continue it, and find nothing repeated.

## 10. Counterfactual trajectories

- Extend the existing correction and continuation mechanisms; keep the
  original; record the source, the branch point and each transformation.
- Transformations: correct a failed action, replace a wrong tool call,
  remove redundant actions or unneeded instructions, generate an
  alternative solution, inject a controlled fault, generate a recovery,
  shorten a long solution; chosen by a person, proposed by a model, or
  applied in a batch.
- Replay restores the environment before the branch point, runs the
  alternative through Sven, records the trajectory and runs the
  independent verifier; a successful original does not imply a successful
  derivation.
- Original and derived side by side: actions, messages, tokens and
  verification; the person chooses which trains; every revision stays.

## 11. Datasets

- An interactive builder over the existing projections: sources and their
  revisions, collections, curation policies, annotation revisions,
  admission, objective, target model, sequence length, validation split,
  sampling; a preview before the build.
- Each objective (sft, cpt, preference, feedback, policy gradient, distill,
  retrieval) uses its own projection; an incompatible combination is
  refused.
- Inspection: sources, admitted and excluded with each reason, training
  and validation records, distribution over tasks and families, supervised
  tokens; each record opens and leads to its trajectory.
- Mandatory checks: schema, tokenizer and chat template, length, loss
  mask, duplicates, sensitive information, evaluation data in training,
  separation of training and evaluation families. A failing check stops
  the build.
- A dataset is an immutable snapshot recording every source, projection,
  annotation revision, policy, seed and split; a changed input makes a new
  snapshot; a dataset a training used never changes.
- Export: Brain-compatible JSONL, the manifest, supervision, admission and
  exclusion records, the existing portable formats.
- Acceptance: select reviewed trajectories from several runs, build an SFT
  dataset, inspect records and masks, export, validate through Brain,
  change one annotation, build again, and find the first dataset
  unchanged.

## 12. Training

- A configuration form over `model.train`: base, dataset, objective,
  method, rank, learning rate, budget, precision, length, accumulation,
  replay, evaluation and checkpoint intervals, devices; resolved and
  validated through Brain before it runs; unsupported combinations refused.
- The job, dataset, base, parameters and seeds are recorded; the adapter or
  checkpoint is an immutable artifact.
- The Training view shows what Brain sends and why something is absent.
- Recovery adopts the existing job, never starts a duplicate, restores the
  progress history and shows the recovered checkpoint.
- Experiments duplicate and vary through fork and study, reuse what did not
  change, and show the differences between configurations and results.

## 13. Evaluation and transfer

- Evaluation collections are made apart from training collections:
  baseline, training tasks, held out, transfer, retention, negative
  control, efficiency. The final collection is sealed and never used for
  training, curation or parameter choice.
- The baseline is measured before training under the configuration the
  candidate is evaluated under.
- Transfer: unseen tasks with other instructions, other values, the same
  procedure, other families; without the training corrections; independent
  completion.
- Retention against the champion; every regression recorded; a candidate
  failing a mandatory retention limit is not promoted.
- Paired evaluations, recorded seeds, task and success counts,
  uncertainty intervals, missing attempts shown; training accuracy is never
  evidence of transfer.
- Comparison of bases, candidates, releases, methods, dataset revisions,
  policies and budgets, each with its evidence; incompatible evaluations
  are not compared without the reason.
- Each candidate is judged against its capability's requirements, the
  decision and its evidence recorded.

## 14. Continual learning

- Training continues from a released adapter, related to its parent, with
  replay; new capabilities and retention measured.
- Replay datasets are chosen by task or capability; the sampling and the
  replay share are recorded; retention is measured under each.
- An autonomous learning policy (targets, generation and attempt limits,
  curation policies, budgets, evaluation and review requirements, stop
  conditions) runs on the factory, stops on its stop conditions or a failed
  mandatory verification, asks for review where it must, and never removes
  a human approval requirement.

## 15. Release

- The Models view shows each candidate, its parent, datasets,
  configuration, evaluations, release decision and the champion.
- A standalone adapter exports with its base identity, digest, manifest
  and evaluation report, and is shown to serve on Brain without Splinter.
- Merging and other model formats go through Brain; the artifact is
  validated and related to its candidate.
- Publication extends the existing mechanism to Hugging Face model
  repositories, private by default; public publication needs explicit
  approval; model and dataset licences and sensitive information are
  checked; a model card is generated from the recorded evidence; no
  protected evaluation material is published.
- Rollback moves the champion alias to an earlier release whose artifacts
  are verified present, on approval, keeping the whole history.

## 16. Workbench

- Views around project objects: Overview, Capabilities, Tasks, Attempts,
  Trajectories, Curation, Datasets, Training, Evaluations, Models,
  Experiments, Jobs; Events and the navigation history stay.
- Keyboard and mouse, multiple selection, context menus with the reason
  for each unavailable operation, selection and scroll kept across views.
- Forms beside their YAML, each updating the other, validated with every
  error shown, with the plan shown before execution.
- Every measurement leads to its source: release, training run, dataset,
  record, trajectory, task and environment, with annotations and
  verification.
- Responsive during background work, paged, bounded memory, never blocked
  on the network; the terminal performance tests extended to the new views.

## 17. Persistence and recovery

- Content identifiers for immutable artifacts; operation identity from
  every input, the operation's version, configuration, seeds, model and
  environment identities; reuse only on a matching identity.
- Atomic commits; nothing incomplete exposed as complete; digests checked
  before reuse; append-only decisions; concurrent writers fenced.
- Local and Slurm execution through the job abstraction; submission
  recorded before what depends on it; external jobs reconciled after a
  controller failure; no replacement for a job whose state is unknown.
- Fault tests: workbench, controller, agent, worker and Brain server
  termination; container loss; network failure; disk exhaustion;
  incomplete writes; interrupted curation, dataset build and model export.
  Committed artifacts stay valid, completed operations do not run again,
  and what cannot be recovered is reported.

## 18. Research validation

- Controlled experiments, one variable at a time, a constant evaluation
  protocol, several seeds, variability reported, negative results kept.
- Initial setting: two 24 GB cards (one inferring, one training where the
  configuration permits; sequential when training needs both), memory
  checked before a run, card time recorded; the hash-transformation
  benchmark with independently generated instances and executable
  verification; Qwen3-8B as the target, smaller models for integration;
  Brain's support for each regime and model checked before it runs.
- Series: complete corrected trajectories (reference); failed actions
  masked; redundant actions omitted; verified counterfactuals; teacher
  trajectories; human-curated; model-curated; preference pairs; privileged
  teacher context; new records with replay; shuffled instructions
  (negative control); selected subsets.
- Measured per experiment: baseline, candidate, held-out, transfer and
  retention success rates; records, supervised tokens, optimizer steps;
  card hours; human review time; total time.

## 19. Ownership

| Where | What |
|---|---|
| `splinter-core` | object definitions and contracts |
| `splinter-store`, `splinter-expdb` | durable state, experience records and queries |
| `splinter-data` | annotations, projections, validation |
| `splinter-factory` | reusable operations |
| `splinter-agent` | Sven integration |
| `splinter-model` | Brain integration |
| `splinter-sdk` | shared public operations |
| `splinter-app`, `splinter-tui` | interaction state, rendering and input |
| Sven | durable session identifiers, live session events, attachment, intervention, detachment, recovery; ATIF compatible |
| Brain | training record validation, loss mask inspection, decision model training, job monitoring, continuation, adapter merging, model export |

No new crate where an existing one has the responsibility; the existing
dependency rules hold.

## 20. Completion

The work is complete when a person starts from an empty project and
produces a verified model improvement without changing Splinter's source
or writing a recipe for a standard operation; can inspect every learning
decision, reproduce every experiment and continue after any recoverable
failure; and the released model runs without Splinter. The end-to-end
procedure: initialise; open; create a capability and a task with its
environment and verifier; validate; run the base model; watch; attach
through Sven and correct; return; inspect and grade the trajectory; change
supervision and omit a message; inspect the projected record; replay and
verify; generate and run more tasks; review some; make a curation policy;
calibrate; batch-curate; review the uncertain; build, inspect and export a
dataset; configure and start training; watch it; kill the controller;
reopen; recover; finish; evaluate on unseen tasks; measure retention;
compare with the base; promote when every requirement is met; export the
adapter; serve it on Brain; publish to a private model repository; inspect
the release's lineage. It passes only when every mandatory check passes.

Product measurements, taken before the work as the reference: time from
initialisation to the first attempt; hand-written configuration files;
time to review a trajectory and per thousand; wrong automated decisions;
work repeated after a failure; card hours per verified improvement;
improvement per training record; transfer to unseen tasks; retention.
