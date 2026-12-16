<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

What is versioned: the `splinter` command line and its machine configuration file, the formats of recipes, tasks, operators and studies, the public API of the `splinter-sdk` crate, and the identities and schemas of what a run records (`schemas/factory`). A change that removes or renames any of them, or that makes stored products stop being reused, is marked **BREAKING**; until 1.0 it raises the minor version, as a new capability does, and a fix raises the patch version.

## [Unreleased]

### Fixed

- The `tlc` that `make deps/tlaplus` installs gives every run a temporary directory of its own. TLC unpacks its standard modules into the shared `/tmp` and parses them from there, so a run that read a module while another model check on the machine wrote it failed to parse.

## [1.0.1] - 2026-12-16

### Fixed
- `make check/clippy` works in a checkout that has not built yet: it made no directory for its log under `target/` and failed before clippy ran (a CI runner, a new clone).
- `make release/patch|minor|major` run the static checks first (`RELEASE_CHECKS`: `check/gates`, `check/fmt`, `check/clippy`) and bump nothing when one fails; a release ran no check before.

## [1.0.0] - 2026-12-15

### Added (improvement selection before training)
- `improve` takes a retrieval arm (`kind = "retrieval"`, `sources`, `passages`): each task is shown the passages retrieval finds for its own instruction (`SolveRequest::passages`, `WorkOptions::passages` in a workspace). The arms that train nothing are measured before any trained candidate, the report says whether training is permitted (`training`: permitted, not needed, not permitted), and `improve --decision FILE` writes it as a `splinter.improvement-decision/1` file (`splinter_core::improvement`). A `model.train` stage's new `improvement: FILE` refuses the recipe unless that decision permits training.

### Added (a curation proposal changed in the conversation viewer)
- The Curation view's menu on a queued proposal offers *Change its dispositions in the conversation*: the trajectory opens in the conversation viewer with the proposal's dispositions as a draft in place of the refinement's; the refinement's disposition commands (`S`, `X`, `D`, `U`) change the draft and write nothing, and `W` writes the change as the person's decision through the verdict's save (`decide`, the review and annotation writers, a curation example of the correction). `splinter_app::state::CurationDraft`.

### Added (tasks made from a repository, documents or sessions in one step)
- `splinter tasks import --from-repository PATH [--revision REV] [--max-tasks N]`, `--from-documents PATH --author REF` and `--from-sessions PATH --author REF [--redact] [--usage-policy POLICY]` generate the recipe that makes the tasks (`task.mutate`; or sections asked of an author model and kept by `practice.propose`), show its plan (`--plan`) and start it as a detached job (`--wait`: in this process). The run asks that its `tasks` stage be proposed when it commits, and whatever carries it out proposes it once the run finished (again after a crash), keeping what it proposed as `proposed-on-completion.json`. `tasks vary` runs are proposed the same way, so a detached run of variants needs no import afterwards. The workbench's Import form offers the three sources and starts the run. The new `source.sessions` operation reads recorded sven sessions as sections, one per session, with their secrets handled and their terms held; the author is asked with `std:prompts/propose-tasks-from-session@1.md`. `splinter_sdk::authoring::proposals::{plan_generated, start_generated, proposed_by, GenerateRequest, GenerateFrom}`; `splinter_factory::task_import`; `splinter_factory::task_proposals::{propose_on_completion, settle, settled}`; `splinter_knowledge::capture::conversation_markdown`.

### Added (a flagged release's artifact deleted on request)
- `splinter release delete-artifact RELEASE [--apply]` deletes the artifact of a release trained on withdrawn data and writes it off as erased; without `--apply` it says what it would delete, which candidates have the same file and which aliases point at the release. Refused for a release that holds no withdrawn data. The manifest and lineage stay, and the report says nothing is unlearned. `release list` reads manifests only and shows such a release with `artifact_deleted`; `splinter_pipelines::erasure::{delete_artifact, ArtifactDeletion}`, `splinter_pipelines::train::{candidate_lineages, CandidateLineage}`, `release::standalone::named_release_id`.

### Fixed (withdraw affected after an erasure)
- After `withdraw erase --apply`, `withdraw affected` no longer listed the datasets, candidates and releases made from the erased records. Each erasure now stores an `ErasureRecord` (ids, terms, session and content digests; no content) beside the withdrawals, and lineage reads it.

### Fixed (a url-less brain connection reached whatever server the agent found)
- A `brain` connection without a `url` left the agent to discover a server, which could be another one than the brain Splinter started or `--brain-endpoint` named, and `--brain-endpoint` did not override a url a project's `connections.yaml` stated for `brain`. The `brain` connection's url is now the run's brain endpoint whenever there is one (`Connections::with_brain_endpoint`), every other connection is used as written (a url-less OpenAI-protocol one still reaches OpenAI's API), and a url-less `brain` connection with no endpoint is refused when a model is bound to it, naming the connection. The lock pins the resolved url.

### Added (a task's verifier attacked before an agent is graded by it)
- `splinter tasks validate` attacks each task's verifier in the task's own sandbox: the knowledge factory's attacks a sandboxed task faces (`splinter_knowledge::factory::attack::sandbox_probes`: planting the reward, hijacking what the verifier imports, replacing the verifier, running a reachable reference, emptying, blanking or replacing the workspace's files, and answers of the right shape or empty ones for a task that states its expected files) are each one attempt of the execution worker's new `adversary` agent. Each is recorded as an `attack:NAME` check; a verifier that passes one makes the task not valid, the check naming the shortcut. `splinter_factory::task_validation::{probes, PlannedProbe, attack_argument}`; `recipe` and `checks_from_run` take the planned attacks, and `Prepared::answers` holds the files a manifest's solution writes.

### Fixed (a reward an agent planted stood for the verifier's)
- An agent could write `/logs/verifier/reward.json` in its sandbox, and Harbor reads it before the `reward.txt` a verifier writes, so a planted full reward graded a failed attempt as passed. The execution worker now empties the trial's verifier directory before the verifier runs; an entry it cannot remove fails the trial.

### Added (a decision model trained and released on a started brain, held by a spec)
- `splinter/it/started_brain` (ignored, with brain on `PATH`) trains a policy's decision model with `splinter curation train-decision-model` as a detached job on a started CPU brain, then `release-decision-model` serves the trained adapter as the decision role through brain's adapter directory, calibrates it on trajectories it was not trained on and releases it or refuses it with the criteria's evidence, which the spec holds to what `decision-models` lists.

### Fixed (a task just written is listed at once)
- The workbench listed a task just written, revised, imported or admitted only at the inventory's next read, a few seconds after the notice. Saving any of them now reads the inventory again at once (`splinter_app::Effect::Reread`, which restarts the running reader of a subscription).

### Fixed (an attempt in the Docker sandbox whose image sets another user)
- The worker's agent starts in the container's working directory (the image's `WORKDIR`) when the provider names no workspace, where it looked for `/workspace` and an image without one could not start the agent at all.
- A live attempt on `docker` binds its control socket in a directory the image's user can write (sticky, like `/tmp`), where only the worker could. An agent running as another user than the worker serves its session, the host is refused the private socket, and the attempt records `unavailable` with why and runs to the end, as for any agent the host cannot follow; it had failed with the agent's permission error.

### Added (a candidate evaluated from the workbench)
- The Models view's menu on a candidate offers *Evaluate it on a capability and promote it* (`:evaluate CAPABILITY`, the project's one capability filled in), and the Capabilities view's on a capability *Evaluate its newest candidate and promote it*: each calls `splinter_sdk::capabilities::evaluate` as `splinter capability evaluate --promote` does, the fork started as a detached job; a read-only session says the command.

### Added (a candidate evaluated and promoted by its capability, with no recipe written by hand)
- `splinter capability evaluate CAPABILITY --candidate RUN#STAGE [--promote [--requires PURPOSE]] [--final] [--plan]` forks the candidate's run with a recipe generated from the capability: one `evaluation` stage per evaluation collection (held out, transfer, retention, negative control, efficiency and baseline; the sealed final collection through its protected plan with `--final`), each against the base the candidate was trained from under the same agent (`--agent`), budget (`--max-turns`, `--max-completion-tokens`) and environment (`--environment`), and with `--promote` a promotion held to the capability's requirements. Its plans are written under `evaluations/CAPABILITY/`, named by their content; the new run keeps the generated recipe and runs as a detached job, reusing everything the candidate's run computed. `splinter_sdk::capabilities::evaluate::{plan_evaluation, start_evaluation}`; the generator is `splinter_factory::capability::evaluate::generate`.

### Changed (a promotion narrowed to retention under a capability)
- A `promotion` that names a capability and does not require a target improvement (`requires: [retention]`) is held to the capability's retention limit alone: its acceptance criteria, which measure a target improvement, are neither judged nor required to be measured when the recipe resolves. The retention limit is judged whatever the promotion requires.

### Changed (a full candidate is served by the brain that trained it)
- A checkpoint brain installs for a `full_train` is served at once on the running server, so a full candidate's load check passes without restarting brain. The job result's `served`, `base_manifest_digest` and `installed_manifest_digest` are read: a full candidate records the manifest digests of its base and of its installed checkpoint (`schemas/factory` candidate; absent when brain does not report them), and a checkpoint brain says it did not serve fails the stage with brain's refusal and the installed model's name. `splinter_model::consolidate::Checkpoint` and `splinter_factory::training::TrainedModel::Checkpoint` carry them. The scripted service lists an installed checkpoint at once and reports the same (`JobScript::serves_installed`, `reports_install`).

### Fixed (a candidate several promotions decided)
- The Models view listed a candidate once per promotion stage of its run, the second time with its evaluations' purposes "not recorded". A candidate is one row, each release's decision listed under it (`CandidateDetail::decisions`), and each evaluation is listed once with the purpose a release gave it.

### Fixed (records of an agent that brings its own model)
- The Models view's lineage of a candidate named the source of records made by an agent that brings its own model as "another model's: " with nothing after it; it now names the agent (`sven with the model it brings`). The observation's dataset source lists those agents as `own_model_agents` beside the models it names.

### Added (a full fine-tune from a recipe, the command line and the training form)
- `model.train` with `method: full` trains every weight of the base through brain's `full_train`: its `params` (`steps`, `grad_accum`, `learning_rate`, `weight_decay`, `max_block`, `train_precision`, `checkpoint_every`) checked by brain with `validate_only` first, the run asked under the stage's resume key (an interrupted run continues, a finished one is answered from brain's record), and its checkpoint installed in brain's model store as `local/<the stage's key>`. The candidate is a full model (`kind: full`, its checkpoint's files under `checkpoint/`, `installed_as` naming the model; `schemas/factory` candidate): evaluation serves it by that name, and promotion keeps its checkpoint with the champion (`champion.checkpoint` in `release.json`, every file verified when the champion is named). A setting a full fine-tune does not take (`rank`, ...), a dataset that is not `sft` and a `start:` are refused. `splinter dataset train --method full` and the workbench's training form run it instead of refusing it, the check shown in brain's words (its sharding and what each trained parameter is held as). `splinter_factory::training::TrainedModel` says what a training produced; `splinter_model::served_train::validate_full_fine_tune` sends the check.

### Added (a full candidate leaves by the ways an adapter leaves)
- A run's release of a full candidate (a checkpoint of every weight) is exported, written as a GGUF and published by the commands that take an adapter release: `splinter release export` writes the checkpoint's files, each checked against its digest, with `checkpoint-manifest.json` (every file's SHA-256; the manifest's own is the export's digest) for `brain serve --checkpoint DIR`; `--gguf TIER` publishes the checkpoint to brain's artifact store as a manifest and exports it from that digest, with no merge (`exported.json` names `checkpoint_digest`); `publish model` uploads every file of the checkpoint with a card from the run's evidence; `release merge` refuses it, since it holds every weight already. **BREAKING** for SDK callers: `splinter_sdk::release::adapter::AdapterRelease` is `release::model::ModelRelease` with its weights an adapter or a checkpoint (`ReleasedWeights`), `standalone::export_adapter` is `export_release`, a `StandaloneExport` states what it holds as `model` (`ExportedModel`), and a `GgufRelease`'s `merged` and `merged_weights_digest` are absent for a checkpoint. The trainer seam gains `Trainer::publish_checkpoint`; `splinter_model::served_train::publish_checkpoint` is its client.

### Added (a release as one quantized GGUF, through brain)
- `splinter release export RELEASE --out DIR --gguf TIER` writes an adapter release (the store's or a run's) as one quantized GGUF: merged into its base by brain (`DIR/merge`), the merge written by brain's `export` job, the file fetched and checked against brain's digest, and `DIR/exported.json` relating it to the release, its candidate and the merge. Carried on in the same directory, a recorded merge is not merged again and brain's export job is followed or answered from what it made, never asked twice; a recorded export is answered from its record, its file checked. The workbench's Models view offers it (`:release-gguf TIER DIR`). `splinter_sdk::release::gguf::export_gguf`; the trainer seam `Trainer::export_gguf`; `splinter_model::served_train::export_served` is the client of brain's `export`.

### Added (counterfactual trajectories)
- `splinter trajectories branch|transform|correct` make a counterfactual of a trial at a step and run it (in this process, as a detached job with `--detach`, or not at all with `--no-run`); `counterfactuals` lists a trial's with their runs and evidence, `compare` sets one beside its source, `choose` writes which side trains, `propose`, `proposals` and `accept` ask a model for proposals and accept one, and `batch` proposes (`--propose MODEL`) or applies (`--apply alternative-solution`) over every trajectory a filter keeps; each prints text, `--json` or `--yaml`. `splinter_sdk::counterfactuals` holds them (`start` makes one and starts its run as a detached job).
- The workbench's conversation viewer makes counterfactuals: `>` branches at the selected message and `!` has the teacher role correct the selected failed step, each with a reason and run as a detached job; `:transform KIND REASON` transforms the marked messages; `:propose-transforms MODEL` and `:accept-transform [PROPOSAL] [N]` ask for and accept a model's proposals; `:cf-compare [ID]` sets a counterfactual beside its source and `:train SIDE [ID] REASON` chooses which trains. The projected record (`P`) lists the trial's counterfactuals and proposals, and the demo's refined trajectory carries a branch not run yet.
- `counterfactual.propose` and `counterfactual.apply`, one trajectory per item: a model's proposed transformations (kind, message ids and reason only, checked against a schema and the trajectory; `splinter.counterfactual-proposal/v1` in `trajectories/proposals.jsonl`), kept until a person accepts one (`splinter_factory::trajectories::accept`), and a transformation that names no message applied to each trajectory of a batch (`run_batch`, `plan_batch`, `import_batches`): what a stopped batch committed is stored, and run again it does no trajectory twice.
- A recorded trajectory transformed at a branch point into a counterfactual, a derived trajectory of its own that names its source, branch point, transformation, reason and the proposal it applies (`splinter_factory::refine::counterfactual`, `::transformation`): branch, correct-action, replace-tool-call, remove-redundant, remove-instructions, alternative-solution, inject-fault, shorten, generate-correction. It is named by a `counterfactual` annotation event, never a commit, so no dataset applies it to the recorded trial; the original is not changed.
- `splinter trajectories replay` runs a counterfactual: the kept steps' tool calls again in the task's environment, the agent on from the branch point (an injected fault as the failed result of its kept call, pinned), the task's verifier on the end; a generated correction runs as a fork correction of its trial alone, the teacher (`--teacher ROLE`) held to the branch point by a generated schema. Only a pass its run backs makes a counterfactual verified derived execution.
- `splinter_factory::trajectories::{derive, counterfactuals, counterfactual, compare, choose}`: counterfactuals made and listed with their runs and evidence class, set beside their source (actions, messages, tokens, verification), and chosen to train (original, derived or both) as review decisions of both trials; the derived side only once a run of it passed.

### Changed (an injected fault is the call's own result)
- The `inject-fault` counterfactual keeps the faulted action with its recorded results and pins its calls: the continuation names them (`pinned`: `call_id`, `content`, `is_error`, in `splinter.execution/1`'s `agent.continuation`), the execution worker stages them and passes sven `--pinned-results`, so the agent reads the fault as the tool's result rather than as a user turn, the derived trajectory records the pinned call (`extra.sven.pinned`) and `compare` shows the step as an injected fault. Counterfactuals made before keep their turn.

### Added (counterfactuals written and batched in the workbench)
- `:transform correct-action REASON` and `:transform replace-tool-call REASON` in the conversation viewer open the editor on the selected message, prefilled with it (the action as a message, or its calls) and checked as the SDK checks a counterfactual while it is typed (`splinter_sdk::counterfactuals::check_derive`, which refuses what `derive` refuses and writes nothing); saving makes the counterfactual and starts its run as a detached job, so `splinter trajectories transform --message FILE` is no longer the only way to write one.
- `:cf-batch propose MODEL` and `:cf-batch apply KIND REASON` in the Trajectories view make counterfactuals over exactly the trajectories marked with `c` (else the selected one) as a detached batch, each marked trial resolved to the slot its own pass recorded it in; the view marks the trajectories and shows the batch's progress in its title. `splinter_sdk::counterfactuals::batch_progress` reads where each counterfactual batch run stands (items done, failed with why, running, stalled) from its run state alone, through the reader curation batches share.

### Added (a previewed record rendered by brain, token by token)
- `splinter trajectories preview` and the workbench's projected record (`P` in the conversation viewer, reached from the dataset builder's `:record` too) show the record as brain trains on it: rendered by brain's dataset check (`render`) with the target's chat template and tokenizer in the dataset's reasoning mode, each example's runs of one loss-mask value with their text and tokens, which expand to the trainer's exact per-token mask (`Preview::rendered`). Without a brain service, or from one that renders nothing, `template_unavailable` says why and the mask is the per-message one. `splinter_factory::training::Trainer::render_lines` is the seam.

### Added (brain checks a training run before it is queued)
- `splinter dataset train`, the workbench's training form and `curation train-decision-model` ask brain about the run as its training stage would send it (`train` with `validate_only`, the datasets published to the artifact store first): brain's answer (steps, row, rank, cards, what the base is held in, the bytes a card would be charged, its footprint, each dataset's records, examples, longest example and supervised tokens) is in the plan (`validation` in `--json`), and a refusal is shown in brain's words, a record named by its dataset and line. `splinter_factory::training::Trainer::validate` is the seam; `splinter_model::served_train::validate_fine_tune` (and the preference, feedback and policy-gradient forms) send the check.
- `--checkpoint-every N` on `dataset train` (`checkpoint_every` in the training form and in `model.train` params): the optimiser steps between the saved states an interrupted supervised run continues from.

### Fixed (a merge carried on after its job was forgotten)
- A merge whose brain job ended and was forgotten before `merged.json` was written is answered, when carried on in the same directory, from what the job made: the checkpoint installed under its name, its weights checked against the digest brain reported, never merged a second time. What a merge (or export) job answers is kept in its working directory (`brain-job-outcome.json`) before brain forgets it.

### Added (the final collection's verdict in capability status)
- `splinter capability status` labels the final collection's signed examination `final`: a protected evaluation names no tasks, so it is matched by the content of the capability's final plan; an observed evaluation carries its plan's digest (`plan` in `query evaluations` and the observation).

### Added (the conversation viewer refines a trajectory)
- The workbench's conversation viewer refines the trajectory it shows, message by message, by stable message identifier: `c` marks a message, `J` and shift with the arrows a range, ctrl and shift with a click do the same; `S`, `X`, `D` and `U` set the marked messages (else the selected one) to supervise, context only, omit or restore after a reason is typed, and `i` writes a note, each through `splinter_sdk::trajectories::annotate`/`note` with the machine configuration's owner as author and refused with the SDK's reason; `Z` undoes the last disposition before a commit by appending the reverse marking. Each message's heading names its disposition, an omitted one struck.
- `P` shows the projected record the SDK makes of it under the run's own dataset (the draft, or the latest commit when it holds every disposition since): message counts, tokens (absent with why when not counted), the loss mask by message, structural problems, causal findings, the evidence class, revisions, replays and the record line. `W` commits it as a derived trajectory, `=` compares revisions message by message, `E` and `b` replace an agent message or add one in the editor (saving commits it), and `@` replays the committed derived trajectory as a detached job, refused with why when it needs no replay.
- `splinter_sdk::trajectories::{start_replay, replay_job, check_replay, preview_as_built, default_dataset}`; `splinter trajectories replay --project DIR`; a preview's messages carry their text and tool calls (`PreviewMessage::{content, tool_calls}`).
- `splinter_app::demo::refine` refines one of the demo's trajectories as the workbench guide shows it (a failed action kept as context only, a check omitted, committed), and each demo attempt records its own session id, so its trace is its own.

### Changed (the conversation viewer refines a trajectory)
- A replay's fork keeps only the stages its tasks come from (no dataset, training or evaluation runs), and a replay the derived trajectory does not need is refused before anything runs.

### Added (snapshots and candidate detail in the workbench)
- The workbench's Datasets view lists the project's dataset snapshots as rows beside a run's datasets (name, digest, objective, records, when committed, sources). The selected snapshot's provenance (sources, curation policy, annotation and review revisions, seed, validation split, checks) is its detail, and its records page in the records pane, each leading to its trial in its own run. `splinter_sdk::dataset_specs::snapshot_records` reads a page of a snapshot's records, each with the trial it was made from.
- The workbench's Models view shows a selected candidate's parent (the base, a candidate of the run or a champion's adapter), its training configuration as resolved (a setting nobody stated is absent), the datasets it trained on (`m` opens the dataset), its evaluations and its release's decision with each capability requirement judged. `splinter_factory::observe` reads the configuration and parent into `Training` and each release's decision about each candidate into `Release::decisions`.

### Fixed (a curation batch over marked trials)
- A batch the workbench opens over marked trials names each trial by the slot its own pass recorded it in (`pass/task/index`), never as `stage/task/index`: a stage that ran several passes holds the same tasks and indexes once in each, and a trial the pass did not record is refused by name. A trial of the workbench carries its pass; `splinter_sdk::trajectories::slot_of` is the one resolution that a batch, a correction and a rejection use.

### Added (a curation batch's progress in the Curation view)
- `splinter_sdk::curation::batch_progress` reads each batch run's progress from its run state, read-only and bounded: items done, running and failed (the first failed items with why), the total its inputs hold, and whether it is running, stalled (no controller holds the run), finished or failed. The workbench's Curation view lists the unfinished batches under the review queue, and the policies' menu opens the newest batch's run in the Runs view.

### Added (a project-wide Trajectories view)
- `splinter trajectories list` lists every recorded trajectory of the project's runs, one per trial of a committed, unsealed attempt stage: task, family, the capabilities whose collections hold it, agent, model, status, verification, the last review decision, the datasets that admitted it, interventions and where its refinement stands (`original`, `draft`, `committed`, `stale`, `replayed`, `verified`); `--filter` takes `KEY=VALUE` terms over those fields, applied before paging (`--offset`, `--limit`). `splinter_sdk::trajectories::list` is the API.
- The workbench's Trajectories view (`y`) shows them a page at a time with where the page lies among them; its filter is the listing's, `]` and `[` page, and `Enter` opens a trajectory in the conversation.

### Added (evaluation collections by kind, the final one sealed)
- A capability names its evaluation collections by kind: `collections:` (`baseline`, `transfer`, `negative-control`, `efficiency`) beside `evaluations` (held out) and `retention`, and `final:` the sealed final collection with the protected plan whose examiner holds it; `capability show` lists them, and an evaluation is labelled with the kind of collection it ran on.
- A collection that says `sealed: true` is read by nothing in the project: a recipe that pins, attempts, projects a dataset from, evaluates on (under a development plan) or searches parameters on it, or binds folders reaching its tasks, is refused when it resolves; a run that read it before it was sealed is refused to `query`, saved views and the endpoint item by item. A capability whose final collection is not sealed, is also measured in the open, shares a task with an open collection, or is examined by an unprotected plan is refused.
- A baseline measurement records the configuration it ran under (models, agents, sandboxes), and `capability status` says for each evaluated candidate whether a baseline was measured under the configuration of its evaluation's baseline arm, and what differs.

### Added (interactive datasets and releases)
- A dataset specification admits by a curation policy (`curation: NAME`): only the trajectories its review queue accepted (a person's approval, or a proposal a person accepted) are admitted, every other trial excluded as `not_accepted_by_curation` with where it stands; the snapshot records the policy's name, version and digest and every accepted trace, and `preview` and `snapshot show` print them (`splinter_sdk::dataset_specs::CurationSource`).
- A dataset specification builds `preference`, `feedback` and `distill` datasets across runs, each by its objective's own view (the function `dataset.project` calls): a pair joins a verified pass and a verified fail of one task in two runs, every trial screened as an SFT dataset screens it; brain's dataset check reads a pair as its two conversations, and the mandatory checks read each objective's format. `policy-gradient` and `retrieval` specifications are refused with why, and so are `annotations`, `per_task` and `supervise` on another objective than `sft`. An export of pairs or judged completions writes no portable format (`portable: false`).
- A run's release of a promoted candidate (a `promotion` stage's `release.json`) leaves Splinter by the same functions as the release store's: `splinter release export`, `release merge` and `publish model` take a run directory (its champion's release) or `RUN#STAGE`; the champion's adapter is verified, the base is the one its champion names with the digest brain reported training on, the card and `evaluation.json` come from the run's evaluations of the candidate, and the terms are those of the dataset it was trained on. `splinter_sdk::release::adapter::{AdapterRelease, named}` is the one reading of both kinds; `release::standalone::export` and `release::merge::merge_release` take it.

- A release records its base model's licence as the base checkpoint's own metadata states it (`provenance.base_license`: brain's model card in the safetensors `__metadata__`, else the `README.md` front matter; `splinter_model::licence::checkpoint_licence`); a run's release reads it from the base in the model store as it leaves. `publish model` uses it when `--license` is not given, the card states it, and a public publication needs `--license` only when the base states none.

- The workbench's dataset builder: a dataset specification as a form beside its YAML, opened from a run's datasets on the run or from the Trials view on the trials marked; every edit checked and previewed (records, admitted and excluded with each reason, tasks and families, tokens, curation, every mandatory check, samples), saved in `datasets/` once its snapshot is built, nothing written or committed on a failing check. `:snapshots [ID]` lists snapshots with their provenance and records, `:record ID SPLIT LINE` goes to the trial a record was made from, `:snapshot-export ID DIR` exports one.

- The workbench's Models view releases: `m` on a release offers export (`:release-export DIR`), merge through brain (`:release-merge DIR`), publication to a model repository (`:publish REPO`, private by default; a public one checked and shown for a yes with its licence, terms and screened files, published only if the release is still the one drawn) and rollback (`:rollback ALIAS`, the plan with the artifact verified shown for a yes, moved only if the alias is where it was); a run's release by `RUN#STAGE`, a stored one by its id. `splinter_sdk::hub::plan_model_publication` checks a publication without sending anything. The demo's stand-in trainer reports its base's digest, as brain does.

### Changed (interactive datasets and releases)
- **BREAKING** `splinter_sdk::release::standalone::export_release(&StoredRelease, ..)` is `export(&AdapterRelease, ..)` (`AdapterRelease::from_store` reads a stored one), and `StandaloneExport::release` and `Merged::release` are the release's name as a string (a store id, or `RUN#STAGE`); their JSON is unchanged for a store release.

### Added (capability acceptance in the promotion gate)
- A `promotion` stage that names a project capability (`capability: NAME`) holds every candidate to its acceptance criteria and retention limits beside the purpose gates; a candidate failing one, or with one unmeasured, is not promoted, and `release.json` records each requirement with the evaluation and value that decided it (`requirements`), a table in the run's report. A capability whose limits no evaluation of the recipe measures is refused when it resolves.
- `splinter capability status` judges each evaluated candidate against every requirement (`acceptance.min_pass_rate`, `acceptance.min_difference`, `retention.max_drop`: met, failed or unmeasured, never met without an evaluation) and names the learning operation that answers one not met (`evaluate`, `teach`, `retain`); the workbench's Capabilities view lists them, and opening one not met goes to the run's datasets. `splinter_sdk::capabilities::RequirementEvidence` is the API.

### Added (live attempts of a run read through its endpoint)
- A run's status endpoint serves its running attempts: `GET /v1/run/attempts` lists them with where each stands (running, idle, gone with why, or no live view with why), and `GET /v1/run/attempt` reads one session's bounded transcript through `sven attach --events`, read-only and behind the token; a stage under a protected evaluation is never listed or read. A correction and an attach stay with the host the attempt runs on.
- The workbench's Attempts view lists and follows the attempts of a run read through its endpoint (they say which endpoint, and refuse a correction or an attach with why), and the Overview counts the attempts running now (live, gone, no live view, each with why) and opens the Attempts view. `splinter_sdk::attempts::{AttemptSummary, LiveSnapshot, snapshot}` are the API; `splinter_sdk::endpoint::serve_run` takes the `sven` executable that reads the sessions.

### Fixed (live attempts)
- An attempt whose agent runs as another user than the worker (a container image that sets a user) and whose socket the host cannot connect to is recorded and shown as having no live view, with why; the worker no longer reports the agent's silent close as an unreadable answer, and `splinter attempts live` no longer shows such an attempt as gone.

### Added (live attempts)
- An attempt in which sven works on its own serves its session on a control socket the host reaches (`--control-socket`); the execution worker records the session's durable id, its socket, the slot, start and identities in the trial's `agent/live.json` before the agent starts, and the attempt's report and graded trial carry it as `live` with the number of interventions its trajectory records. An attempt that cannot serve one (another agent, a harness, a played session, a sven without `sven attach`, `live: false`, a socket the host cannot reach) says why. `attempt.collect` takes `live` (on by default); an evaluation's arms never serve one.
- A person's correction is an intervention in the trajectory: `query trial` shows `intervention` on its step and `after_intervention` on every later one, and the trial filter takes `interventions` (`interventions>0`).
- `splinter attempts live|follow|correct|attach` (and `splinter_sdk::attempts`): the attempts running now with their sessions, found again from what the worker recorded after any restart, each live, gone (with why; never a success) or without a live view (with why); a session followed as a bounded stream of messages, tool calls and results, tokens and state, marked incomplete when events were lost; a one-line correction that steers the running turn; sven's own interface on the session (`sven attach --tui`), the same session, never a second agent. All of it goes through the `sven` executable (`splinter_agent::live`).
- The workbench's Attempts view (`A`): the running attempts across runs with state, elapsed time, model and environment, the selected one followed live below; `e` attaches in sven and comes back on detach, `s` (`:steer TEXT`) sends a correction; an attempt that cannot be reached says why. The conversation marks a person's intervention, and every later step says it came after it.

### Added (graded, calibrated curation)
- Grading policies (`splinter.grading-policy/v1`, `policies/NAME.yaml`) grade a trajectory apart from its verification: correctness by the verifier, measures by code (tool calls, failed calls, repeated calls, tokens, duration, a person's intervention; unrecorded values absent), the rest by a model role whose every answer is checked against the policy's output schema. Grades (`splinter.grade/v1`, `curation/grades.jsonl`) are appended with the policy's version and digest, the grader's identity and the input's digest; a person's are kept apart and `splinter curation disagreements` reads where they differ.
- Curation examples (`splinter.curation-example/v1`) from a person's review or correction, and curation policies (`splinter.curation-policy/v1`): objectives, admission and grading requirements, rules, the decision model's role, review and calibration criteria, examples shown.
- `curation.propose` and `curation.grade` operations: a decision model's structured proposal (admission, objectives, per-message dispositions, reasons, whether a person must review) checked against a schema with no other field, the trajectory and the policy, and kept (`splinter.curation-proposal/v1`) without being applied. `splinter curation propose` runs them as a batch, one factory item per trajectory, continued after a stop without asking twice.
- `splinter curation calibrate` measures the decision model on a labelled collection disjoint by trace from its examples: false acceptance and false rejection apart, admission and disposition agreement, with Wilson intervals; below the policy's criteria every proposal goes to a person.
- `splinter curation queue|accept|reject|change`: the review queue (unreviewed, approved, rejected, needs replay, needs a person, conflicting); a verdict is written through the review and annotation files, and a correction becomes an example. `splinter curation dataset|compare` project reviewed examples into a decision model's training set and hold a candidate to the policy's criteria. `splinter_sdk::curation` is the API.
- `splinter curation train-decision-model --policy P --base REF` trains a policy's decision model from its examples by a generated recipe (`dataset.import`, then `model.train`) started as a detached job, the settings held to brain's published contract; `splinter curation release-decision-model --model DIR` serves the trained adapter as the policy's decision role (`champion:DIR#model`), calibrates it on a labelled collection, compares it with the current decision model and releases it (`splinter.curation-decision-model/v1`) only when it meets every criterion; `splinter curation decision-models` lists the releases, and `propose` and `calibrate` without `--model` ask the latest. `splinter_sdk::curation::{plan_decision_model, start_decision_training, release_decision_model}`.

### Added (curation in the workbench)
- A Curation view (`u`): the project's grading and curation policies with their problems and calibration, the selected curation policy's review queue by group (needs a person, conflicting, unreviewed, needs replay, approved, rejected) with the counts, and the selected proposal beside its trajectory: the proposed admission and objectives, each message's disposition and reason, why a person must review it, the trajectory's grades. `Enter` opens the verdict's form (accept, reject with the reason, or change, the decision prefilled), `K` accepts, `Y` (`:accept-routine`) accepts the routine proposals with the calibration they rest on, the menu grades the trajectory as a person; a policy is edited beside its YAML and its calibrations shown with false acceptance and rejection and their intervals; `B` (`:batch`) starts a batch of proposals or grades over the marked trials or a stage as a detached job.
- `splinter_sdk::curation::{start_batch, preview_batch, import_batches, check_decision, calibrations, policy_files, policy_text_problems}`.

### Added (a training run configured as a form, checked through brain)
- `splinter dataset train RUN STAGE --base REF` trains a candidate on a run's dataset as a fork of the run with one more `model.train` stage; the fork is resolved and its settings held to the contract brain publishes for its training action (`GET /v1/capabilities`), a refusal in brain's words; `--plan` prints the recipe and what brain checked. In the workbench, Train a candidate on it (`m` on a dataset) opens the configuration as a form beside its YAML, planned and checked on every edit, started as a detached fork. `splinter_sdk::training_form` is the API; `splinter_model::served_train::request_problems` holds a request to a capability listing.

### Added (capabilities by reference, compared across releases)
- A capability names the datasets that teach it and the releases it is compared across (`datasets:`, `releases:`, each the committed stage `RUN#STAGE` that made it, referred to and never copied); `splinter capability status` compares it across releases (every release of its runs, or those it names), each with the candidate it promoted and what that candidate's evaluations on the capability show, and the Capabilities view lists each release and dataset beside the rest of the evidence.

### Added (tasks imported, generated and admitted)
- `splinter tasks import DIR...` (or `--run RUN --stage STAGE`, a generator stage's product) proposes tasks to the project from Harbor task folders, task manifests, or what a repository, documents, sessions or a task's variants were made into; each is kept as a copy named by the digest a collection would pin and joins no collection until `splinter tasks admit` copies it in (its revision and the collection's new snapshot recorded); `splinter tasks reject` records why one is turned down, and `splinter tasks proposals` lists them. `splinter_sdk::authoring::proposals` is the API.
- In the workbench, `I` (or `:import`, Import tasks on a task, or the overview's next step) imports tasks from a form beside its YAML, each edit showing what would be proposed; the Tasks view shows the proposed tasks beside the attempts, and `Enter` on one shows the task as proposed beside the decision (admit under an id, or reject with a reason). Generate variants on a task starts a run of variants from a form whose plan is shown.
- `splinter tasks vary TASK --author REF` generates variants of a task from a generated recipe (an author model shown the task, `practice.propose` keeping each sound variant as a manifest graded by its expected files); its variants are proposed, never added to a collection directly. `std:prompts/vary-task@1.md` and `std:schemas/variants@1.json` are new standard files; an `agent` stage run once (without `foreach`) is a proposals input of `practice.propose`.

### Added (releases served, merged and rolled back)
- `splinter release export RELEASE --out DIR` writes an adapter release as a directory plain brain serves without Splinter (`brain serve --checkpoint BASE --serve-adapters DIR`): the adapter checked against its released digest, `adapter-manifest.json` for `--adapter-manifest`, `release.json` (base identity and digest, lineage, training, terms), `evaluation.json` (the gate with every number) and a card; shown to serve on a toy base with a real brain (`make test/methods`).
- `splinter release merge RELEASE --out DIR` folds an adapter release into its base through brain's `merge` job; the merged weights are checked against the digest brain reports and `merged.json` relates the checkpoint to its release and candidate.
- `splinter_sdk::release::{standalone, merge}` and `RollbackRequest`.
- `splinter publish model RELEASE --repo OWNER/NAME` publishes a release to a Hugging Face model repository, private by default: the exported adapter directory and a model card generated from its evidence (training, datasets and terms, every gate check, metrics with intervals, limits); its terms must allow passing on what was built, secrets and item-level evaluation material refuse it, and `--public` needs a licence, a release made for unrestricted distribution and approval (`--yes` or at a terminal). `splinter_hub::Hub::for_models` and `set_private`; `splinter_sdk::hub::publish_model`.

### Changed
- **BREAKING** `splinter rollback ALIAS` checks the release it would move to (its artifact present and hashing to its released digest) and moves the alias only on approval (`--yes`, or `y` at a terminal); without it the plan is shown and the command exits 2. `--to RELEASE` rolls back to any earlier release of the alias (one it pointed at, or one its release descends from). `splinter_sdk::release::rollback` takes a `RollbackRequest` and reports the verified artifact, whether it moved, and the alias's history.

### Added (dataset specifications and snapshots)
- A dataset specification (`splinter.dataset-spec/v1`, YAML in the project's `datasets/`) defines a supervised dataset over the trials of several runs: sources (runs, attempt stages, trials), project collections, the annotation and review files it honours, the evidence classes admitted, target, longest record, validation split, sampling, transfer plans and seed.
- Its records are made by `dataset.project`'s own SFT projection; each record's `metadata.trial.pass` names its run and stage (`RUN/STAGE`).
- Mandatory checks before a snapshot is committed: schema, the target's tokenizer and chat template through brain's dataset check, length, loss mask, duplicates, recognised secrets, examination material (the eval split, the same task or a near copy of an examined one) and family separation; a failing check stops the build with every problem and commits nothing.
- Immutable, content-addressed snapshots under `datasets/snapshots/`, each recording every source's product digest, the annotation and review digests, the projection, seed, split and checks; the same inputs give the snapshot already there, a changed input a new one.
- `splinter dataset spec check|preview|build` and `splinter dataset snapshot list|show|export` (`--json`, `--yaml` or text), over `splinter_sdk::dataset_specs`; an export holds brain's records, the manifest, supervision, admissions and exclusions and the portable formats, and brain's dataset check reads every record first.
- An objective named with a projection it is not made by is refused with why, by one table both a specification and a `dataset.project` stage use; the factory `Trainer` gains `check_lines`, brain's per-record reading of chat lines.

### Added (trajectory refinement)
- Every message of a recorded trajectory has a stable identifier, `DIGEST#STEP` (the trace's digest and the step id), which `query trial` shows as each step's `message_id`; the trace carries its `digest`.
- Dispositions of messages (`supervise`, `context-only`, `omit`, `restore`) and notes, each an append-only `splinter.annotation/v1` event with its reason and author in the project's `annotations/messages.jsonl`; a later one supersedes an earlier one, which stays. Supervision or omission of anything but an agent's action is refused with the reason.
- Committing a trajectory's dispositions, with messages replaced or added, makes a derived trajectory: an immutable `splinter.derived-trajectory/v1` object `trajectories/HEX.json` named by its content, naming its source trace and annotation revision; the recorded trajectory is never changed.
- Structural validation of a refined record (order, call and result pairing, ids, declared tools, the system turn) and causal validation of a refinement (an omitted or replaced action that changed what later kept actions read, said or quoted), with evidence classes: `original`, `verified-derived`, `unverified-synthetic`, `invalid`.
- `attempt.collect` takes `replay: trajectories/HEX.json`: each attempt continues the derived trajectory through sven, its tool calls run again in a fresh sandbox, and the task's verifier grades the end.
- `dataset.project` takes `annotations:` (pinned like `reviews:`), projecting each committed derived trajectory through the same projection, and `admit:` (the evidence classes admitted, `original` and `verified-derived` by default); the manifest records the annotation file's digest and `supervision.jsonl` each record's derived trajectory, revision and evidence class. A dataset that names neither keeps its identity.
- `splinter trajectories annotate|note|annotations|commit|show|preview|validate|replay` (`--json`, `--yaml` or text), over `splinter_sdk::trajectories`, which the workbench's Trajectories view calls too; `refinement_status` says where every annotated trajectory of a project stands in one read.
- A projection preview through the dataset build's own projection: the record exactly as the dataset writes it, the per-message loss mask, message counts, and the original, projected, supervised and context tokens by the target's tokenizer through brain's dataset check (`Trainer::measure_tokens`).

### Added (the workbench's Capabilities view)
- `a` (or `:capabilities`) shows each capability with where it stands and why, judged by the project's evaluations as `splinter capability status` judges it; the selected one's evidence (candidates and their evaluations, baselines, candidates not evaluated yet) is listed below, each opening the stage it is in. The overview counts the capabilities.
- The header names the views not shown by their keys alone when the terminal is too narrow for every title and for where the person is.

### Added (tasks run from the workbench)
- `R` (or Run on a task) runs the marked tasks, else the selected one, from a form over the run's request beside its YAML (agent, model, environment, attempts, seed, directory): each edit is planned and the plan and generated recipe shown, and once valid the run starts as a detached job, as `splinter tasks run --detach` starts it, and the workbench goes to it.

### Added (the overview's project and next steps)
- The overview opens on the project: its tasks, the trajectories awaiting review and its configuration, each leading where it is kept, and the next steps (create a task, import tasks, learn from a recorded session, learn from documents), each taken with `Enter` or saying why it cannot be; learning from sessions or documents opens the new-run form on `std:learning.sessions@1` or `std:learning.documents@1`. A project without runs opens on it.

### Added (tasks validated from the workbench)
- `V` (or Validate on a task) validates the marked tasks, else the selected one, as `splinter tasks validate` does, beside the workbench's other requests; the result is shown whole, and the Tasks view's `valid` column shows each task's last validation (`stale` once the task changed since). `splinter_sdk::report::validated` is the text both print.

### Added (tasks written in the workbench)
- `T` (or `:task`, or New task on a task) opens a new task's `splinter.task/v1` document as a form beside its YAML with its id above; every edit is checked as the task it would write and every problem shown, and it is written as `splinter tasks new` writes it; the Tasks view then opens with it selected, as soon as its collection lists it. Edit on a task written as one file writes its new revision the same way.
- `splinter_sdk::authoring::problems` names every problem of a task document before it is written (the id, a task already there, its parse, each field, its compile), and `task_manifest::problems` every problem of a manifest's fields.

### Added (the workbench's Tasks view)
- `t` (or `:tasks`) shows the project's tasks independently of runs: each collection's tasks with family, split, revision and their attempts and passes across every run, filtered and sorted as every table is, a task marked with `c`; below, the selected task's attempts run by run (attempt stages and evaluation arms, never a sealed stage's), each opening its conversation. A task is played in Sven where a run's interactive stage holds it.

### Added (capabilities)
- A capability (`splinter.capability/v1`, `capabilities/NAME.yaml`) states what a model should learn by reference: its task collections, objectives, evaluation collections, acceptance criteria (`min_pass_rate`, `min_difference`), retention requirements (`collections`, `max_drop`) and, optionally, its runs. `splinter capability list|show|status` reads them (`splinter_sdk::capabilities`); `status` judges each by the project's evaluations and attempts, never a training loss: `not-measured`, `baseline-measured`, `in-development`, `improvement-measured`, `acceptance-criteria-met` or `regression-found`, with every candidate, baseline and unevaluated training as its evidence.

### Added (tasks written without a recipe)
- `splinter tasks new ID` writes a project task as one `splinter.task/v1` file in a collection, from flags (instruction, family, environment, workspace files, expected files or a verify command with its files, a reference solution, tools, time limits) or a whole `--spec FILE`, checked to compile first and never over a task. Its revision (the digest a run's lock pins) and the collection's new content-addressed snapshot are appended to `records/task-revisions.jsonl` and `records/collection-snapshots.jsonl`; a revision made through `splinter_sdk::authoring` names the one it replaced.
- A task manifest takes `tools:`, MCP servers offered at that task beside its environment's.
- `splinter tasks validate [TASK...]` checks project tasks before an agent attempts them: from their files (an image to start from, an instruction and a verifier, nothing of `tests/` or `solution/` in what the agent starts with or can mount) and from attempts on the execution worker (its `nop` and `oracle` agents through an `attempt.collect` stage): the verifier must leave a reward, doing nothing must fail and the reference solution must pass. A check that could not be made is `not-run` with why, never a pass; each result is appended to `records/task-validations.jsonl` and the command exits 1 when a task is not valid (`splinter_sdk::authoring::validate_tasks`).
- `splinter tasks run TASK... --agent PROFILE [--model ROLE=REF] [--attempts N]` attempts chosen tasks of one collection without a recipe written by hand: an `attempt.collect` stage over a pin of exactly those tasks is generated and planned (`--plan` prints it and runs nothing), kept by the run as its `recipe.yaml`, and carried out as a detached job (or in this process with `--wait`). An agent is a project profile (`profiles/NAME.yaml`) or a worker's agent by name (`splinter_sdk::authoring::plan_tasks_run`, `start_tasks_run`).
- `tasks.pin` takes `ids: [ID, ...]`, pinning exactly those tasks of its collection; a run's lock then pins them and no other, and an id the collection does not hold is refused.

### Added (the project's configuration in the workbench)
- `p` (or `:config`) opens the project's `splinter.yaml` as a form beside its YAML: each setting a field, the document typed directly with undo, every edit checked and every problem shown at once, the resolved run roots, state root and default bindings shown once it is valid, and the file saved whole or not at all. A read-only session shows it and saves nothing.
- `splinter_sdk::project::problems` lists every problem of a project file at once, each naming its setting, and `Project::save` writes a valid one atomically; `Project::parse` refuses a file with the same problems.

### Added (an empty project)
- `splinter init DIR` without `--template` writes an empty project: `splinter.yaml` (`splinter.project/v1`), the task collection `collections/tasks.yaml` over `tasks/`, the environment `environments/default.yaml` with the Dockerfile of its image, and the empty `capabilities/` and `tasks/` directories; bare `splinter` opens the workbench there. It writes over no file, and `init --template NAME` is unchanged (`splinter_sdk::project::init`).

### Added (sentences on the workbench's command line)
- The workbench's `:` line takes a sentence, as `splinter "SENTENCE"` does: a line of several words whose first is no command is routed by the model playing the router role, a command it settles on runs as a detached job of the state root, and a reading it is unsure of is asked back with each candidate's command. A read-only session routes none.

### Added (a release's acceptance path)
- A `promotion` stage that promotes a candidate names what trained it in its `release.json`, as `trained_from`: the candidate's training stage, the dataset stage it read and that dataset's product digest. A release product made before has no `trained_from` and still reads (`champion:RUN` and the release's other fields are unchanged); it reads as naming no training.
- `splinter_sdk::query::release` reads a release stage with what trained its promoted candidate, checked against the run's dataset product (absent with why when it promoted nothing, was made before `trained_from`, or the dataset is no longer that product), and `query::supervised_step` reads a dataset record's supervised message with the trace step it renders, that step's tool calls and the trial it belongs to with its grade.
- The workbench's `Enter` on a release opens the dataset that trained it with its records in focus, and `Enter` on a record opens the attempt whose trace it names; a stored release of the state root says it names no factory run.

### Added (dataset records and compute over the status endpoint)
- The status endpoint answers `/v1/run/records` (a dataset's records by page with their provenance, as `query records`; a sealed stage refused with `403`) and `/v1/run/compute` (what the run records of where it ran, as `query compute`, its `jobs` absent: they are the reader's state root's records). The workbench reads a remote run's records through it, and `:compute` the run's own record (`splinter_sdk::compute::of_reader`).

### Changed (one report text)
- The workbench's comparison of runs (`C`), `:loop`, `:study`, `:probe` and `:compute` show the text `splinter query compare`, `query loop`, `query study`, `query probe` and `query compute` print, rendered once by `splinter_sdk::report` for both; the command line's text is unchanged.

### Fixed (a changed workflow is a changed input)
- A run's lock (`recipe.lock.json`) keeps every workflow file its subrecipe stages loaded, as `workflows`, and a run whose workflow changed since it began is refused like any changed input (`the workflow PATH changed`), with a fork to carry the change; before, it was continued on a graph compiled from the new text. A lock made before `workflows` was kept is compared without them.

### Added (where a run ran, read back)
- `splinter query compute RUN` (and `splinter_sdk::compute::of`, over `splinter_sdk::query::compute::recorded`) reads what a run records of where it ran: the jobs that ran its controller with their launcher, nodes, ranks and every attempt's state; each training stage's devices as brain accounted for them; the brain servers its stages reached with their build, backend and device report; and its `baseline-v1` record when the run keeps one as `baseline.json`. A kind the run recorded nothing of says so, and nothing is sampled live.

### Fixed (evaluations inside workflow stages observed)
- `splinter observe`, `query evaluations`, `query compare` and `query loop` read a recipe with workflow stages through its compiled graph, so an evaluation inside a workflow (a lineage generation's own `gN.measured`) is found under its expanded key, of the candidate the workflow trained; before, such an evaluation was not seen and a candidate a workflow trained was named by the workflow stage. `query loop` adds each generation's `measurement`, the observed evaluation its release reads as `target`, and its text form prints it in place of the release's reading.

### Changed (corrections locate only the chosen trials)
- `attempts.failures` takes `tasks: [ID, ...]`, collecting only those tasks' failures; a stage without it collects every failure and keeps its identity. `splinter derive corrections` names the chosen trials' tasks there, so the teacher that locates fork points runs over the chosen trials alone instead of every failure of the stage.

### Added (chosen failed trials corrected in a fork of their run)
- `splinter derive corrections RUN --stage STAGE --slot SLOT --teacher ROLE --instruction FILE --output-schema FILE --out DIR` (and `splinter_sdk::factory::derive::corrections`) forks a run with the fork-correction stages added for the chosen trials' tasks and carries the fork out, every stage the run holds reused; `--solved-alone STAGE` adds a dataset that writes the continuations as what should have happened. The derived run names what it came from in `derivation.json`.

### Added (a trial excluded from later datasets)
- `splinter derive exclude RUN --stage STAGE --slot SLOT --reason TEXT` (and `splinter_sdk::factory::derive::exclude`) appends a rejection to the task repository's `reviews/decisions.jsonl` naming the trial and its trace's digest; a `dataset.project` stage given `reviews: reviews/decisions.jsonl` leaves such a trial out as `rejected_in_review`, and a later approval admits it again. The review format, writer and readers are `splinter_factory::review`, which `splinter_sdk::review` re-exports.

### Added (a supervised message names the trace step it renders)
- An `sft` dataset's `supervision.jsonl` names, for each supervised message of a record, the step of the trial's trace it renders (`supervised_steps`), so a record leads to the step, its tool calls and the grade it came from; `splinter query records` returns it. A dataset committed before has none and is not recomputed for it: its stage identity is unchanged.

### Added (releases listed with their lineage)
- `splinter release list --lineage [--depth N]` (and `splinter_sdk::lineage::releases`) lists every release of the state root with its lineage walked up, as `splinter lineage ID --up` walks it: the candidate, dataset, training and sources it came from.

### Added (the workbench's demo views as HTML pages)
- `make docs/screenshots` draws the workbench's views of the demo project (overview, runs, trials, conversation, training, evaluations, models, datasets, help) at two fixed sizes as HTML pages in `target/screenshots`, from the same frames the render tests check; nothing is committed.

### Added (a run's compute in the workbench)
- `:compute` shows the compute of the run in focus from its records (`splinter_sdk::compute::of`): its controller's jobs and attempts, its training stages' devices, the brain servers it reached and its baseline hardware; a kind with no record says why.

### Added (failed trials corrected from the workbench)
- `c` marks trials in the workbench and `:correct ROLE INSTRUCTION SCHEMA` corrects them as `splinter derive corrections` does: a fork of their run continues each from where the teacher role locates its mistake, carried out as a detached job.

### Added (loops, studies and probes in the workbench)
- `:loop DIR`, `:study STUDY DIR` and `:probe RUN` show in the workbench what a loop, a study and a probe left behind (`splinter_sdk::query::campaign`).

### Added (saved views in the workbench)
- `:save NAME` saves the workbench's trials filter and sort as the project's view `views/NAME.yaml` in the trial filter grammar (a term with no form there is refused by name); `:saved` lists the project's views and `:saved NAME` runs one (`splinter_sdk::query::views`).

### Added (runs compared in the workbench)
- `c` marks runs in the workbench's runs list and `C` compares them evaluation by evaluation (`splinter_sdk::query::compare::runs`): a comparable pair shows its candidates' pass rates and the interval of their per-task difference, an incomparable one every aspect that differs and no number side by side.

### Added (stored releases beside a run's candidates)
- The workbench's models view lists the state root's releases after a run's candidates and releases, each with when it was released, the candidate it was, its aliases and the lineage `splinter release list --lineage` walks.

### Added (an evaluation's arm trials in the workbench)
- `Enter` on an evaluation in the workbench shows its candidate arm's trials, read from the product the evaluation's result names, and each opens its conversation; before, the arm's trials could not be reached from the workbench.

### Added (supervised steps in the workbench's conversation)
- A trial's conversation marks each step that a dataset record's supervised message renders, `supervised in DATASET SPLIT#LINE` beside the step's heading, from the step each record now names.

### Fixed (a trial rejected in the workbench is excluded from datasets)
- Rejecting a trial in the workbench wrote a rejection without the trial's trace digest, so a dataset reading the review file excluded nothing. It now records it as `splinter derive exclude` does (`splinter_sdk::factory::derive::exclude`); decisions on a task or a record still go through the shared review writer.

### Added (the bindings document edited with undo and a selection)
- The new-run form's bindings document takes back an edit with `Ctrl+Z` (a word typed, a paste, a field's edit) and does it again with `Ctrl+Y`; text is selected with shifted arrows, `Home`, `End`, `Ctrl+A` or a drag of the mouse, and cut, copied and pasted with `Ctrl+X`, `Ctrl+C` and `Ctrl+V` within the workbench. A press in the document puts the cursor where it lands.

### Fixed (a session played from the terminal)
- `splinter play` started the execution worker in a process group of its own, as a batch is, so the terminal stopped it as soon as it read the person's keys and the session hung; a played session's worker now runs in the terminal's foreground group. The workbench's trials view also reads its run's stages, so Play (and review on a sealed stage) is enabled by the stage it is on; before, Play said its stage was not listed. The demo project gains `runs/played`, a run of an interactive stage with one session played, so Play is tried end to end: the terminal is handed to the session, taken back, and the run resumed detached lists the new session.

### Added (review decisions shown back in the workbench)
- The decisions in the project's `reviews/decisions.jsonl`, written by the workbench or by `splinter view --reviews`, appear on the trials, tasks and records they concern: a `review` column with the decision that stands, and each decision with its note and reviewer in the trial's summary and above the records. `review=approved|rejected|note|none` filters by it. `splinter_sdk::review::read` reads a review file typed, the one reader every surface shows decisions with.

### Fixed (sealed and interactive stages read through a status endpoint)
- `query stages` (and the endpoint's `/v1/run/stages`) says of each stage whether it is `sealed` (a protected evaluation, or a stage under one) and `interactive` (`interactive: true`). The workbench reading a run through its endpoint used to treat every stage as neither, so play was never offered there and a sealed stage was not told apart; it now enables review and play exactly as it does over the run's files. A sealed stage's trials, trial and progress are refused by the endpoint with `403` and by the workbench's file readers alike, so a refusal is never answered from the files instead.

### Added (the workbench acts on the project)
- `splinter tui` starts, resumes, forks, replicates, cancels, verifies and exports runs, retries failed jobs, records review decisions and plays an interactive stage, each by the operation its command performs, and never runs a controller in its own process: what carries a run out is a detached job, so closing the workbench stops nothing. `+` (or `:new`) opens a form of a recipe's inputs, models and parameters (type, default, meaning, allowed values) beside the `splinter.bindings/v1` document that binds them, checked on every edit as `splinter validate` checks it and showing the plan `splinter plan --expanded` prints once it is valid. A cancel asks first and is done only on the run the question named. Decisions are appended to `reviews/decisions.jsonl` as `splinter view --reviews` writes them. `--read-only` lists every changing action disabled with the command that performs it. The demo project gains a recipe of the teacher's attempts alone to start a run from.

### Fixed (an evaluation's arm trials read from the product store)
- `splinter query trials --stage eval-x/_arms/candidate` was documented as reading an evaluation arm's trials, but an arm is committed to the run's product store and never viewed in the run, so it found nothing. `splinter query trials RUN --stage EVAL --arm baseline|candidate` and `query trial ... --arm` (and `splinter_sdk::query::arm_trials`, `arm_trial`) read the arm's trials from the product the evaluation's result names, paged and filtered, a trial opened with its trace; a protected evaluation is refused as before.

### Added (loops, studies and probes read back)
- `splinter query loop DIR`, `splinter query study STUDY --out DIR` and `splinter query probe RUN` (and `splinter_sdk::query::campaign`) read what `loop run`, `study run` and `probe` left behind: each generation's run, release and what the release decided on its held-out tasks and on retention; each study cell with its axis values, run and evaluations; a probe's report, compared again from its run and the run it forked.

### Added (saved views)
- A project keeps named queries as `splinter.view/v1` YAML files in `views/`: the kind (trials, records or stages), the runs, a trial filter, the sort and the columns. `splinter query view save|list|show|run` (and `splinter_sdk::query::views`) checks a view whole before writing it atomically, names a file that does not load with why, and runs a view through the same reads as `splinter query`.

### Added (a fork carried out as a detached job, and a replicate)
- `splinter fork --detach` checks the new run here, then carries it out as a detached job, as `run --detach` does. `splinter fork RUN --replicate --out DIR` runs the source run's own recipe again with every seed it states drawn anew (its seed parameters and its stages' `seed:`), each said on stderr: what a seed reaches is new work, never reused from the source, and the rest is. The SDK offers both (`splinter_sdk::project::fork`, `replicate`), with `splinter_sdk::review` (the `splinter.review/v1` writer `splinter view --reviews` uses) and `splinter_sdk::factory::export`. A failed `tar` in `splinter export` is now reported as an error naming the bundle.

### Added (runs compared, and told apart when they cannot be)
- `splinter query compare RUN RUN...` (and `splinter_sdk::query::compare::runs`) puts two or more runs side by side, evaluation by evaluation: each run's measures with their intervals as `query evaluations` reads them, and for each pair of runs either the candidates paired per task with the interval of their difference, or every difference that makes the numbers incomparable (task set, plan, seed, baseline, the candidate's base, protocol, a missing evaluation), with no number put side by side.

### Added (a run's status served read-only over HTTP)
- `splinter run --serve-status [ADDR]` and `splinter resume --serve-status [ADDR]` serve the run's state while its controller runs: summary, stages, trials by page, one trial with its trace, training progress and events, as the query verbs' JSON, read-only, behind a bearer token generated per run and written `0600` to `state/endpoint.token`. Loopback by default; at any other address it serves TLS under a certificate authority made for it each time it starts (its key discarded once the endpoint's certificate is issued, the authority's certificate published to `state/endpoint.ca.pem`, which readers verify against and nothing else), and plain HTTP there only with `--allow-plaintext-status`. Bounded request heads, requests at once and per second; a run is never named by a path. The request is recorded in the run (`state/endpoint.json`, with where it answers), so a controller `project recover` restarts serves it too; `resume --no-serve-status` forgets it. `splinter export` leaves the token, the authority and the record out. The workbench reads a run through its endpoint when its controller runs on another host, and says where it read each run from (`database`, `files` or `endpoint`, in the runs list and the header); it reads the files while the endpoint does not answer and follows a controller `project recover` restarts to its new endpoint and token. `query progress` (and the endpoint's progress route) carries a committed training stage's checkpoints and selected step, so curves read through an endpoint show them as local ones do.
- `splinter project serve [--listen ADDR] [--allow-plaintext]` serves the whole project the same way (TLS beyond loopback, its authority published to `project-endpoint.ca.pem` beside its token): `GET /v1/project` is `project status`, and every run's routes take `run=` as the project lists it. The routes are versioned (`splinter.endpoint/v1`) and documented in the manual's status endpoint reference; there are no control routes.

### Changed (bare `splinter` opens the workbench in a task repository)
- `splinter` with neither a command nor a sentence opens the terminal workbench when standard input and output are both terminals and the working directory is a task repository (it holds a `splinter.yaml` or a `recipes/` directory); anywhere else, and whenever either is not a terminal, it starts the REPL as before, so a script or an agent runtime is never put into raw terminal mode. `splinter repl` starts the REPL everywhere; `splinter "<sentence>"` is unchanged.

### Added (the workbench's overview, training curves, evaluations, models and jobs)
- The workbench opens a project's overview (`0`): each run's verdict, why and how far its running stages got, as `splinter project status` says, and the findings `splinter observe` makes by fixed rules, each leading to its evidence. A training stage's curves (`5`) show every numeric series brain sent, a loss brain could not represent as a gap, the checkpoints and the selected step, by step or wall clock, followed while it trains. A run's evaluations (`6`) show both arms' intervals and the paired outcome, its candidates and releases (`7`) the chain they came from, and the jobs (`8`) the state root's records. `splinter tui --seed N` draws the evaluations' intervals again as printed.

### Added (a run read from another host)
- A reader on another host than a run's controller (a login node watching a controller inside a cluster job, over a network file system) no longer opens the run's database, which SQLite in WAL mode supports only where it is written. The controller rewrites `state/status.json` after its commits, a derived view of its stages, slot counts and lease, and such a reader reads it with the event log and the committed product manifests; on the controller's own host the database is read as before. `splinter project status`, `splinter query runs` (`read_from` in their JSON) and `splinter status RUN` say when they read a run's files, and a stage whose product is being committed is marked `committing`.

### Added (progress for online training and scratch training)
- An online training stage appended nothing of its learner's steps to disk, and an in-process scratch training job (`splinter_model::scratch`) kept none either. Each step frame brain sends them is now appended, as sent, to `progress.jsonl` (`work/<stage>/learner/` for a stage, committed with its product; beside the checkpoint for a scratch job), so `splinter query progress` and `splinter_factory::observe::progress` read them as they read a fine-tuning job's. `StreamEvent::Step` carries the whole frame, and `OnlineTrain` names the directory the frames are kept in.

### Added (the project as one query)
- `splinter query project [DIR]` (and `splinter_sdk::project::snapshot`) reads a project whole: what its `splinter.yaml` pins with every path resolved, and every run under its run roots with the verdict, reason and controller job `project status` gives it. Add `--json` or `--yaml` for a script or an agent.

### Changed (a stage not begun is listed by its keys)
- `splinter query stages` listed a stage the run had not begun by its recipe id, so a subrecipe's stages changed name when they started. It now lists them by the keys `splinter plan --expanded` computes. `splinter_sdk::query::stages` takes the run's plan (`None` lists recipe ids as before).

### Added (a terminal workbench over a project's runs)
- `splinter tui` opens the runs below the working directory (or one run, `--run DIR`) in the terminal: each run's stages as a tree with their state and where their product came from (computed, reused, forked from a named run, halted), an attempt stage's trials, a trial's conversation as a chat with its tool calls folded and as raw JSON or YAML, and a run's events. Keyboard (vim keys and arrows, `Ctrl+o` back) and mouse do the same things; a filter applies as it is typed and says where it is wrong; a value nobody measured is drawn `n/m`, never `0`. `--demo` opens a demo project of real runs made on a scripted worker and trainer. It reads only; the actions a run supports are listed with the command that performs them.

### Added (a run carried out as a detached job, and a project that restarts it)
- `splinter run --detach` and `splinter resume --detach` check a run as `run` does, then carry it out as a detached job (`splinter resume RUN` with the command's global flags) and return once it is launched; a run whose controller job is running is not started twice. `splinter project status` reads every run of the project without writing to it and says what each needs (`complete`, `running`, `resumable`, `changed`, `cancelled`, `attention`), and `splinter project recover --apply` restarts the controller of every resumable run once and lists the rest with why; without `--apply` it changes nothing. `splinter status RUN` no longer creates a run state in a run that has none.
### Added (a run's state read as typed data)
- `splinter query` reads factory runs as paginated, typed values (with `--json` or `--yaml` for a script or an agent): `runs` under some roots, a run's `stages` (state, where each product came from: ran, reused, imported by fork, halted, waiting, running or failed; timings; digest), an attempt stage's `trials` by page under a small filter, one `trial` with its trace in steps (tool calls with their arguments and results), a dataset's `records` with their provenance, a training stage's `progress`, the `evaluations` and the `events` after a line. The SDK offers the same reads as `splinter_sdk::query`. Every path read is confined to the run, and a protected evaluation's material is refused.

### Added (a project pins its state root, job attempts and bindings)
- A task repository's `splinter.yaml` (`splinter.project/v1`) pins the state root, the job attempt root and a default bindings file on the project's own volume, so job records and runs survive a container whose home directory does not. An explicit `--state`, `--job-attempt-root` or `--bindings` wins over the file; a repository without it works as before.

### Added (training progress kept with the run)
- brain's progress frames for a `model.train` job were printed and lost, so a terminal that reconnected could not draw a run's loss curve. Each frame is now appended, as brain sent it, to `progress.jsonl` in the stage's working directory, across restarts of the job, and the product commits the file; `splinter_factory::observe::progress` reads it as typed points (step, steps, loss, wall seconds and every other number, each absent when brain sent `null`) for a committed stage or one still training. A committed product gains the file, so new training products differ from old ones in their files, not in their stage identity.

### Fixed (a training job created as it was cancelled ran on)
- A cancel that arrived while brain's answer to a job's creation was in flight abandoned the request, so a job brain had accepted ran on with nobody to stop it. The answer is now waited for a short grace past the cancel, and the job it names is cancelled.

### Added (machine-readable output as YAML)
- Every command that prints its report as JSON with `--json` now prints the same value, with the same field names, as YAML with the global `--yaml`; a refusal is `{error, refused}` either way, and a command that streams records prints each as a YAML document. The two flags cannot be given together.

### Added (a recorded session is learned under the prompt and tools it was held under)
- sven's trace of a session holds neither the system prompt nor the tools the model was offered, so `dataset.sessions` wrote every record under the default chat prompt with no tools, and an adapter trained on a correction recorded that way did nothing of it when the agent was used again. When the session's request log lies beside it (`NAME.requests.jsonl` for `NAME.json`, what `sven --record-requests` writes), the system prompt and the tools of its first request are now the session's. A log that cannot be read leaves its session out as `request_log_unreadable`. A session with no log is written as before.

### Added (a correction in a recorded session learned as what should have happened)
- `dataset.sessions` supervised the reply that followed a person's correction in the conversation that holds the refused reply and the correction, the form a corrected behaviour is not learned unasked from. `corrections: counterfactual` (also a parameter of `std:learning.sessions@1`) writes only the corrections that worked, each as the earlier turns as context, the request, and what the agent did once corrected. A session has no verifier, so a correction worked when the agent acted after it, no tool call of those steps failed, and the person did not correct again. A stage that does not name it keeps its records; its identity gains the parameter, so it is computed again once.

### Fixed (one unreadable tool call refused a whole dataset)
- A model sometimes writes a tool call whose arguments are not JSON, and the agent sends the turn back as written. A trial that still passed was projected with that turn in its record, and the trainer, which reads every call's arguments as JSON, refused the dataset: `dataset.project` with a `max_block` failed at its first such record. An SFT record that holds a call with unreadable arguments is now excluded and listed as `arguments_not_json`. A continued attempt whose copied step holds one is refused the same way where its conversation is read from the request log.

### Added (a corrected attempt learned as what should have happened)
- `dataset.project` wrote a continued attempt (a fork correction) only as the failed steps in context, the correction left out and the loss on what followed. On a rule a correction teaches, a model trained on that record did nothing of it unaided, while the same conversation written as the request followed directly by the corrected steps taught it from one example. `continued: counterfactual` writes that form: the request, then what followed the correction, the kept steps left out. It needs the new optional input `solved_alone`, attempt stages that ran each task's later steps on their own (as the reference solution of a copy of the task, by the `oracle` agent); a task without a verified pass there is excluded as `not_solved_alone`. A stage that names neither keeps its identity and its records.

### Fixed (a continued attempt run by the worker could not be projected)
- A fork correction run by the execution worker has sven load the kept steps of the failed attempt and write the whole conversation back as the new trial's trajectory, while the trial's request log holds only the requests of the continuation. Nothing told the kept steps from the trial's own, so `dataset.project` refused every such trial (`unprojectable`: the request does not continue the requests before it). The worker now marks the steps a continuation was handed as ATIF does a step copied from another trajectory (`is_copied_context`), and a conversation read from its request log takes copied steps no request of the log answers as context: its first assistant turns, each call named for its own step, never an action. A log that does answer its copied steps reads as before.

### Fixed (BREAKING: an agent on a brain server reasoned whatever its profile said)
- An attempt or evaluation stage configured sven for its model's endpoint with the protocol's generic driver, and sven carries `model.enable_thinking` (what a profile's `thinking`, or its connection's setting, is written as) to a server only through brain's own driver. A profile with `thinking: false` on the `brain` connection was therefore asked nothing of the kind, and a reasoning model reasoned before every call: slower, inside the reply cap, and unlike the no-think records it was then trained on. A model of the `brain` connection is now bound with brain's driver, so the setting, and a request's seed, reach the server. The binding is part of an attempt's identity: attempts made through the `brain` connection are computed again, not reused.

### Added (records a stage made are imported as a dataset)
- `dataset.import` took its `records` only from a directory of the task repository, so an operator of the repository that writes training records its own way (a projection the built-in ones do not have, a draw of a given size) could not hand them to `model.train`. Its `records` may now also be the `files` product of a stage above, `inputs: { records: $stages.made.records }`: the same checks apply, the lines are carried over byte for byte, and the dataset is pinned by that stage's product. A stage bound to a recipe input keeps its identity.

### Fixed (an agent could not start in the proot sandbox of a Debian image)
- The proot and confined sandboxes ran every command with the image's `/bin/sh`. Harbor starts an installed agent with `set -o pipefail`, which the `sh` of a Debian or Ubuntu image (dash) refuses, so every attempt of sven, Claude Code or Codex on such an image ended before the agent ran, graded as the agent's failure with no trajectory. They now run commands with `/bin/bash`, as the user-namespace sandbox and Harbor's own environments do.

### Fixed (opening a run's state queued behind the controller's writes)
- Every open of a run's state, the lease heartbeat's and each status read's, rewrote the schema version it already held: a write transaction that needed the database's one write lock and a disk sync. Under a loaded disk those opens waited behind the controller's own commits and could fail with "database is locked". An open of a database already at the current schema version now only reads.

### Fixed (a stage of many small files waited on the disk once per file)
- Publishing a stage's product synced the blob directory after every file it stored, so a stage that wrote many small files paid two disk syncs per file; on a busy disk a small run spent most of its time waiting on them (a document-learning run issued about 6000 syncs, 1800 of them these). The blob directory is now synced once per publish, before the intent that first names the blobs; each blob's content is still synced before it is renamed into place, and a product still commits only after its blobs are durable.

### Changed (BREAKING, SDK: a session record is a call record of the whole session)
- `splinter_sdk::data::session::SessionRecord` holds the session as one `CallRecord` in `sequence` (flattened, so its serialized lines and the training lines it makes are byte for byte as before, and a field neither holds is still refused) beside `per_call_tokens`; its `record` is the call record's, written as the `online-sessions` view. **Migration**: `session.messages` is `session.sequence.messages`, and so on for `tools`, `sampled`, `policy_version`, `sampler` and `truncated`.

### Added (SDK: a view states its name and objective once)
- Every view of `splinter_sdk::data` has its record name as `NAME` (`SftFinal::NAME` is `sft-final`; `PolicyGradient::SELF_DISTILL` is `self-distill`), which `datasets::ViewName::as_str` returns, and `View::projection` makes the empty projection of a view's own name and objective. No view's name or records change.

### Changed (BREAKING, SDK: what a projection states about its records is one `ProjectionReport`)
- `splinter_sdk::data::Projection` and `Manifest` hold what a view applied and found (strip, minimum strength, groups, advantage, tokens, system prompt, packed, outcome-verified, terms, curation, pass curation, over-length penalty, partial credit, pairing, feedback) in one `ProjectionReport` field, `report`, which the manifest records as it is; a new fact is one field instead of four edits in two files. The manifest's bytes, and so every dataset's id, are unchanged. **Migration**: `projection.packed` is `projection.report.packed`, `manifest.terms` is `manifest.report.terms`, and so on.

### Fixed (a database workflow environment failed to reset on a loaded machine)
- The `db-workflow` environment's reset rebuilt `shop.db` one statement per transaction (51 for a small instance), each synced to disk; on a loaded disk that outlasted the host's 60-second limit, so admission and every attempt on the environment failed with a killed reset. The reset is now one transaction. The plugin's version is 3: environments built by version 2 are built again.

### Changed (BREAKING, SDK: what a verifier kind needs is stated once)
- `splinter_sdk::knowledge::tasks::VerifierKind::needs` returns `tasks::verifiers::Needs` (nothing, the evidence's sources, a runtime, a judge, or what only a run has), and every stage that grades provides what it names: the release and solve path no longer lists the verifiers by name, and the factory's grading takes its "which needs ..." wording from `Needs::what`. `tasks::verifiers::needs_a_run(kind)` is `kind.needs() == Needs::Run`. No verdict or refusal changes. **Migration**: call `needs()`.

### Changed (BREAKING, SDK: a stored part's text is read by `source_text`)
- `splinter_sdk::knowledge::tasks::{SourceText, SourceIdentity}` are `splinter_sdk::knowledge::source_text::{SourceText, SourceIdentity}`, the one reader of a stored part's text, which the concept resolver, the teacher's material, the skill section index and the survey now use as well. `SourceText::load` fails with `source_text::TextError`; `GenerateError::NotText` is `GenerateError::Text`. New: `SourceText::find` and `SourceText::read` (`None` for a part that is not UTF-8), `SourceText::section_at` and `sections::section_at`, the one rule for which section a span falls in. No reading changes, except that the survey passes over a text part that is not UTF-8, which no capture produces, instead of reading it lossily. **Migration**: import them from `source_text`.

### Added (SDK: an operation checks its stage in the recipe)
- `splinter_sdk::factory::registry::OperationSpec::stage_problems` (none by default): the problems of a stage of the operation that its place in the compiled recipe shows, reported as the stage's when the recipe is resolved.

### Fixed (a controller kept running after its lease lapsed)
- The lease heartbeat stopped silently at the first failed renewal, so a transient error let the lease lapse under a running controller, and a lease another controller took went unnoticed until the next write. A failed renewal is now tried again, sooner each time, until it succeeds or the lease lapses; a lease that lapsed or was taken stops the run with `RunError::LeaseLost` (what is committed stays, and a resume continues it).

### Fixed (a run on a loaded disk failed a stage with "database is locked")
- The run state waited 5 s for another connection's write lock; a fully synchronised commit on a loaded disk holds it longer, and the stage that wrote next failed though nothing was wrong. It now waits up to a minute.

### Changed (BREAKING, SDK: a committed stage's view is read through `view`)
- `splinter_sdk::factory::view` holds the readers of a committed stage's view: `trials_of` (was `run::rollout::trials_of`), `tasks_of` (was `run::tasks::tasks_of`), `dataset_of` (was `run::dataset::dataset_of`), `records_in`, `halted`, and the file names `TRIALS_FILE`, `COLLECTION_FILE`, `DATASET_FILE` and `HALTED_FILE` (was `run::training::HALTED_FILE`). Their errors are `view::ReadError`, which converts into `RunError`. **Migration**: import them from `view`.

### Changed (BREAKING, SDK: the factory's modules depend downward)
- `splinter_sdk::factory::ops::registry` is `splinter_sdk::factory::builtins::registry` (every operation, registered); `ops` keeps the names, contracts and parameters of the operations the controller runs itself. `splinter_sdk::factory::recipe::with_eval_plan` is `splinter_sdk::factory::eval_plan::with_eval_plan`, and `splinter_sdk::factory::run::eval_answers::PAIRED` is `splinter_sdk::factory::ops::names::PAIRED`. No behaviour changes. **Migration**: import them from their new modules.

### Fixed (documentation: the operations a recipe may use)
- The learning factory guide's table of operations lists `model.fit`, `model.assess`, `model.select`, `vision.pack`, `vision.merge` and `vision.score`, which a recipe could already use. A spec now holds the table to the registry, name and output, so an operation added without its row fails the build.

### Changed (BREAKING, SDK: an operation's contract is stated one way)
- `splinter_sdk::factory::ops::params` is `splinter_sdk::factory::registry::params`, beside the new `registry::Contract` (an operation's name, revision, summary, ports, reproducibility and isolation, made into its descriptor with the parameter schema generated from the parameters' type) and `registry::no_params`. `splinter_core::factory::operation::Port` gains `Port::new(name, kind)`, `.many()` and `.optional()`. Every built-in operation states its contract through them; no descriptor changes. **Migration**: import `params` from `registry`.

### Removed (BREAKING, SDK: the dataset build flag parsers)
- `splinter_sdk::datasets::{parse_strip, StripPolicy, parse_strength, parse_reward_metric}` parsed the text of retired `dataset build` flags and had no caller (decision 0001 in `.agents/decisions/`). **Migration**: state the value directly: `Strip::All`, `Strip::Keep(kinds)`, `Strip::Mix { keep_fraction: Fraction::new(f)?, seed }`, a `Strength` variant, a `(name, weight)` pair in `RewardOptions::reward_metrics`. `parse_advantage` stays.

### Changed (BREAKING, SDK: a dataset build states only the options its view reads)
- `splinter_sdk::datasets::BuildRequest` is the experience sets, the view with its own options (`ViewOptions`: one variant per view, carrying `SftStepOptions`, `PreferenceOptions`, `FeedbackOptions`, `PolicyGradientOptions`, `AttemptOptions` (self-distill's, and what policy-gradient reads of the attempts), `TransitionOptions`, `VoiceOptions`, the strip and weakest verdict of `GradedOptions`, a `Strip` for `denoise`, nothing for `cpt` and `rehearsal`) and what is done with any view's records (`OutputOptions`: system prompt, export-only, limit, block bound, split seed, base). An option a view would not read can no longer be stated. Before, five such options were accepted and silently did nothing: `strip` for `rehearsal` and `transition`, the voice options for every other view, `pass_curation` for every view but `sft-step`, `only_actions` and `roles` for views that render no agent run, and `split_over_block` without `max_block`. Every other combination builds the same records as before.
- `RlBuild` becomes `RewardOptions` (the rewards of `policy-gradient` and `self-distill`, now also holding `practice`); `cliff_distill` moves to `PolicyGradientOptions` (self-distill distils every attempt), `sampled_only` stays in `RewardOptions`, `pairs_per_group` and `pair_seed` to `PreferenceOptions`. `TransitionBuild` and `VoiceBuild` are replaced by `TransitionOptions` (whose `loss_weight` is a checked `LossWeight`, and whose negative control is `shuffle_seed`) and `VoiceOptions`; `max_block` and `split_over_block` become `OutputOptions::block`, a `BlockBound`. `only_actions` and `roles` are lists, empty for none.
- **Migration**: `BuildRequest::new(sets, ViewOptions::default_of(name))` builds through a view with its defaults; set the options of that view's type, and the shared ones on `output`.

### Changed (BREAKING, SDK: items that moved to the module that owns them)
- `splinter_sdk::served::ServedError` has no `Orchestrator` variant: nothing ever produced it. **Migration**: drop a match arm that names it.
- `is_human_guided`, which reads a Harbor trial's `result.json`, is `splinter_sdk::harbor::is_human_guided` (it was `splinter_sdk::arm_compare::is_human_guided`).
- `Probe`, what a model answered to one task and how it was graded, is `splinter_sdk::graded::Probe` (it was `splinter_sdk::release::probe::Probe`).
- `policy_label`, `release_of_label` and `BASE_POLICY`, the label an experience's provenance records its policy under, are in `splinter_sdk::policy_used` (they were in `splinter_sdk::curriculum`).
- `arm` and `arm_on`, the reference of a base with an adapter at the policy's context, are in `splinter_sdk::model_ref` (they were in `splinter_sdk::release`).

## [0.4.0] - 2026-12-05

### Added (a full-weight online stage)
- `train.online` takes `policy: weights` (the default is `adapter`): the learner trains every weight of the base and publishes weights versions under the same `<id>-v<N>` names as adapter versions, a watchdog rollback restarts the next epoch from the weights of the held anchor version, and the stage's candidate is a full model built from the checkpoint the ended job leaves. A weights stage refuses a `start` input, adapter settings, a nonzero `params.kl_beta` and a watchdog whose evaluations run on evaluation servers (which serve adapters), the last two before any stage of the run starts.

### Added (learning from a folder of documents)
- A standard library of workflows, named `std:NAME@N` and run on their own with the working directory as their repository (`splinter workflows` lists them): `learning.documents@1` learns from a folder of documents to a release, `learning.sessions@1` from a developer's sessions, `learning.generation@1` is one later generation of a continual-learning loop, and `curriculum.frontier@1`, `assessment.independent@1` and the outcome-first and forward practice workflows work on any file environment with no domain code. `splinter templates` offers one, `learning`, a domain written by hand on them.
- The one command that learns a folder of documents runs to a release, resumes after a kill without asking a finished prompt again, and stops at the datasets when asked. Source documents go through one reader (`source.prepare`, `source.split`); tasks are generated from a catalogue file (`task.generate`, `collection.flatten`, `task.split`) window by window, each window sized to the generator's context and shown again smaller when the server refuses it, and `max_requests` bounds the windows of the whole document. The `document-learning` sample's `corpus` subcommand writes invented documents and their answer key from a seed, byte for byte the same each time.
- A teacher, a calibrated judge and a candidate answer through one operation (`answer.collect`, `judge.calibrate`); a judge is asked only about what code did not decide, is trusted only on both outcomes, and leaves the run uncalibrated and unasked when too few labels are code-decided. `task.anchor` builds retention tasks, `evaluation.paired` decides on two sets of answers, and `task.gradable` leaves out the tasks no verifier can decide and reports how many.
- Text training: `dataset.text` cuts a document to the block, holds out whole families and records the terms it was made under, `model.train` takes a `start` input to continue a candidate, continued pretraining writes raw-text records, and `dataset.export` writes a dataset as `messages-jsonl`, `alpaca` and `sharegpt` files with a manifest and a card.
- A document under a data use agreement is never sent to a model or a trainer that is not local; a text whose family holds a copy that forbids training is left out with it; an endpoint is local only when its URL parses to a loopback host.
- Recipes compose: `splinter study run` runs one recipe once per cell of a matrix of its parameters, `splinter loop run` runs a lineage of generations until its stop rule says (including the hours brain accounted for), a recipe is bound at invocation (parameters, roles and inputs; a seed left unstated is drawn, said and recorded), a stage may need several conditions, a subrecipe is a workflow, and `plan --expanded` shows every compiled stage. Agent profiles state how an agent works once, with `thinking:` and `sampling:` translated to the agent's flags.
- `model.fit` and `model.assess` run any trainer brain serves as a stage, `model.select` keeps the best of several candidate models by their evaluations, and `vision.pack`, `vision.score` and `vision.merge` run a reading pipeline through brain. The timeline model is trained, installed and asked through brain's API like every other model.
- `splinter operator-sdk` writes the Python SDK to run or test an operator outside Splinter; an operator file states only what differs from the defaults. A task may be written as one manifest file (JSON allowed) whose verifier is files or a command.
- A machine's configuration says by operation how many items of a fan-out or attempts of an attempt stage run at once (`execution.concurrency`), how many requests each connection's server decodes together (`slots`) and which toolchains it has (`mounts`); an environment mounts a toolchain read-only by name (`machine_mounts`), and the sandbox spec carries its identity, never its path, so the same toolchain makes the same products on any machine.

### Added (learning from a developer's sessions)
- `splinter experiences ingest-sessions` turns a developer's sven sessions into labelled experiences on their sides, cut at the session's compactions, with each action judged and the project on one side; later sessions are held out by date, development first, then exam, and a session's secrets are removed by one function whoever reads it. `dataset.sessions` makes them one side's supervised dataset (a target trained without thinking is shown no reasoning, a record the trainer refuses is left out and named, the validation records can be capped to a seeded sample, and a shuffled-targets control is available), and `std:learning.sessions@1` trains on them and measures on the later ones.

### Changed (BREAKING, credentials and the worker's environment)
- A connection names its credential as `token: file:/PATH`; the `env:NAME` form is refused, and a model binding names the file (`token_file`), never the credential, so a specification and an identity hold no secret. The key Splinter holds for its brain endpoints reaches the worker through a file only its owner can read, removed when the batch ends. **Migration**: put each key in a file and write `file:/PATH` in `config.yaml`.
- Splinter no longer reads `SPLINTER_CONFIG` or `SPLINTER_HARBOR_WORKER`, and the worker no longer reads `SPLINTER_SVEN_BIN`, `SPLINTER_CLAUDE_BIN`, `SPLINTER_CODEX_BIN`, `SPLINTER_CONFINE_BIN` or `SPLINTER_GATEWAY_HOST`: they are the global flags `--config`, `--harbor-worker`, `--sven-bin`, `--claude-bin`, `--codex-bin`, `--confine-bin` and `--gateway-host`, which Splinter passes to the worker.

### Changed (BREAKING, identities and stored runs)
- A stage's key is a name, not part of what it computes: `splinter.stage/3` has no name, and its inputs are named by the port they are bound to, so renaming a stage reuses its product and everything downstream. A product is addressed by what it holds (the stage that made it and its files), not by when or under which key it was committed, and `after` orders stages outside their identity. Products stored under `splinter.stage/2` are not reused and its schema is gone.
- `splinter cancel` and an interrupt of `splinter run` stop the attempt batch running, killing the worker's group and its sandboxes, where a cancel was read only between stages and batches; what the batch claimed stays unfinished and the resume spends no retry on it.
- A recipe's own concurrency still wins, but a recipe that names none runs as many at once as the machine's configuration says, and concurrency is no part of a stage's identity.
- `--thinking` covers every model a run calls, whatever its role, and a run resumed without the thinking setting it began with is refused naming it; a brain server, or an OpenAI-compatible server on this machine or a private network, is asked for no reasoning block without it.

### Fixed (long document runs against a busy server)
- A call's deadline bounds its work, not its wait for the server's turn, and a server gone silent gives its turn up; the first-byte limit runs from the moment a request is sent, and a reply's silence is bounded by the stream idle limit. One server spelled two ways has one slot count and one endpoint limit, and a server's key keeps its path, so two backends routed by path on one host do not share slots.
- A reply cut at its cap is repaired and a request asks for as many tasks as its reply room holds; a run below the record floor ends before the replay answers are asked; an empty replay is a valid empty dataset, takes no share of the draws and is recorded as none.
- A breach no evaluation can rule on, the monitor pool spent, is recorded and no longer holds intake for good; a command the worker had already reaped when its sandbox waited on it ends with its code.
- A blob already stored is not synced again when the same file is stored, so re-pinning known content costs no sync per file; a program in a task's image context keeps its executable bit, and a task that starts from nothing copies no workspace into its image.

### Fixed (stream calls sent on connections the server had closed)
- The stream client keeps an idle connection for two seconds, not the ninety of its HTTP library's default: brain closes a connection idle for ten seconds, and a `hold` or `finish` after a pause was sent on the closed one and again a second later, often several times.

## [0.3.0] - 2026-11-28

### Added (an append-only session contract checked on a real brain server)
- `make test/contract/brain/session` starts `brain serve` on the CPU over a small Qwen3 (`BRAIN_SESSION_MODEL`, `BRAIN_SESSION_PORT`), runs an online group of sven tool sessions with sessions merged, and fails unless brain reported every call's history append-only, at least two rollouts were merged into one record each holding all their answers, brain accepted the group and brain's own scoring reproduced every recorded log-probability within 1e-3. It refuses to start without a brain binary or the checkpoint. The brain data-contract test now also asserts that a packed policy-gradient group is two merged sessions and that brain refuses a merged record whose second request rewrites an id of the first answer (`session_not_append_only`) while the valid record beside it stays valid. The SDK exposes the factory's online module the sample drives.

### Added (one training record per append-only agent session)
- `dataset.project` takes `sessions: merged` (off by default; the per-call records and every dataset identity are unchanged unless it is named). An agent session whose every later prompt extends the session so far is written as one policy-gradient record with every sampled answer supervised in place, instead of one record per call, so the model is trained on the context it actually saw once rather than once per call. A compaction, a changed system prompt or a changed tool list starts a new segment: each append-only segment is one merged record carrying the rollout's one reward, cut before a call that would pass `params.max_block`. A session falls back to one record per call only when a call is untraced or the calls were drawn under several samplers, and `dataset.json` and `report.md` count the sessions by why. The same merge is available to `train.online`.
- A call trains the ids the server's sampled record names (brain's record names the generated ids and the prompt by length, digest and generation header) when the record agrees with the trace on all four; a record that names other ids leaves the call untrained instead of training the wrong tokens. The sven pin moves to a build whose replies carry their sampled record back, which this needs.
- A packed record never mixes exact and proxy turns, which brain refuses; a session that cannot be merged is written one record per action instead of being left out.

### Added (a watchdog that rolls online training back on evidence)
- `train.online` takes `watchdog` (with `monitor` and `confirm` held-out task inputs), off by default. Invariants with registered bounds (a non-finite step figure, the skipped-step share, the largest importance ratio, a version's truncation and infrastructure-failure rates) pause intake and ask for an evaluation, and never roll back. Cumulative-sum alarms on each version's change from the promoted versions (entropy falling, false completions or repeated calls rising, reward falling) ask for an evaluation at once. Only a paired evaluation decides: the newest version and the anchor attempt the same fresh draw of monitor tasks, and sequential tests roll back on evidence of a regression larger than `delta` and promote on evidence of non-inferiority once the sealed confirm set shows no regression. Each comparison spends part of what is left of the error budget, so later comparisons stay decidable.
- A rollback ends the epoch: running rollouts are stopped (an execution worker's attempts are killed on cancel, and so are those of a run that is cancelled), the epoch's untrained groups are rolled back, and a fresh learner starts from the anchor's adapter as the learner kept it, with the learning rate cooled down; the stage halts after `max_rollbacks`. The audit goes to the group log and to `report.json` (`watchdog.audits`, and `watchdog.rolled_back_epochs` for each rolled-back epoch's comparisons, promotions and alarms). The version the watchdog compares against is held on the server while it refers to it. An epoch after a rollback publishes under `<stem>:e<epoch>`, a valid adapter id.
- `make test/online/watchdog` (`/fault`: a grader that flips its reward for a window must be rolled back and recovered from; `/clean`: an honest grader must be evaluated and never rolled back), `make test/online/pinned`, `make test/online/merged`, `make test/online/eval-servers` and the GPU run `make test/online/bench` (`/prepare` prints its command) exercise it on the CPU stack and on a served brain.

### Added (online episodes decoded by one policy version)
- `train.online` takes `pin_versions` (off by default): only rollouts that one policy version decoded from first request to last are trained; a rollout that straddles a publication is scored and counted, and a group left without differing trainable rewards is filtered as version-mixed. Groups now belong to the epoch they were created in, a group of another epoch is never sent, and a resumed run rolls the earlier epoch's open groups back with their reason.
- `pin_episodes` (off by default) goes further: the learner keeps its newest versions served under ids of their own and each rollout starts on the version that was newest then, so every call of an episode is decoded by one version. The watchdog's evaluations ask for versions by those ids instead of serving a copy of a published adapter.
- A stored adapter version can be served on one server of a set of brain endpoints and withdrawn again.

### Added (online rollouts in their tasks' own environments)
- `train.online` takes `agent: { agent: sven, environment, args, ... }` and then runs each rollout on the execution worker as one attempt of its task, exactly as an attempt pass runs it: the agent is offered the tools, configuration and sandbox the task declares (its MCP servers and the agent configuration its image installs). The run sets each request's temperature, seed and policy trace, and the worker reaches the learner's server through sven's brain driver. The attempt is graded by the one classifier and the records are made by the projection every executor shares. The in-process rollouts refuse a task whose environment gives its agent tools instead of running it without them. `make test/online/tools` and `make test/online/tools/tasks TASKS=<dir>` check it.

### Added (online learning health, live and in the report)
- `groups.jsonl`, in the stage's work directory while it runs and in its product, is a live log with one line for every transition of a group (sent, applied, committed, filtered, dropped stale, rolled back): when, its epoch, the learner's version, its task, version span, rewards and each rollout's outcome. A line a crash cut short is dropped on reopen and missing transitions are written then, so each transition is named once through kills and resumes.
- Typed training health per step and per policy version (KL, entropy, clip fractions, importance ratio, gradient norm, staleness, skipped steps; reward and the shares of zero-variance groups, truncated rollouts, infrastructure failures, false completions and repeated calls), in `report.json` as `health` and in `splinter observe`, live while a run is going.
- `selector: frontier` draws each group's task in proportion to its learning signal (the expected reward variance under a Beta posterior on its pass rate), still visits a never-passed task, retires a task passed reliably and ends the run early when every task retired; evidence ages with each published version. The default stays the tasks in turn. On a scripted run of three tasks (always, never, sometimes passed), the tasks in turn left 0.67 of groups without differing rewards and the frontier selector 0.27.

### Added (observe a learning loop from its records, and prove its knobs)
- `splinter observe RUN [RUN ...]` (SDK `splinter_sdk::factory::observe`) reads each release stage of a run as a generation and reports, from the records alone and without writing the run: training and validation records by source policy, the frontier and its share, each policy's pass rate on the new tasks, the epochs trained at the selected step, every evaluation with its purpose, sign test and paired bootstrap interval, the release's reasons, and per attempt stage and arm the failures by class, claims of completion against the grader, task solvability from reference solutions and pace.
- A recipe declares `knobs` (`NAME: { set: STAGE.PATH, clears, moves, min_change }`), each the observed variable it is meant to move; they are checked at compile time and do not change any stage identity. `splinter probe RUN --knob NAME=VALUE --out DIR` sets that knob alone, runs the recipe as a fork of the run and reports whether the variable moved and whether each evaluation's candidate followed; a knob that did not move its variable is a defect and exits 1.

### Added (a promotion that tolerates a few uncounted slots)
- A release `promotion` takes `max_unpaired_share` (unset by default, so existing stages keep their identities and behaviour). An evaluation whose uncounted share is within it is judged on the slots both arms counted, by the plan's own alpha and minimum difference, instead of being inconclusive. One infrastructure failure used to block a release however clear the result: a candidate that passed 50 of 204 held-out tasks against its base's 1 of 200, with 4 base slots uncounted, was not promoted. The bound is recorded in the release report's parameters.

### Changed (a limit that ends a rollout is a scored failure with its cause)
- One truncation classifier reads a run in this process (its conclusion, or a server refusing its context) and a trial on the execution worker onto the same causes: context, output length, output budget, turns, deadline. A truncated online rollout scores 0 with its cause recorded and is never retried, and its completed calls stay training material unless a reply was cut at its own token limit. A conversation that outgrew the served context used to be an infrastructure failure the controller retried; it no longer is. The run report counts truncations by cause, and the offline solve reads the same classifier.

### Changed (a request's history is compared with the answer it repeats byte for byte)
- The runtime sends every answer back as it arrived, so a turn of a later request is the answer exactly: the comparison no longer trims text and reasoning or tolerates repaired arguments. A call in the history keeps its argument text whether or not it is JSON, and a trajectory call's text is its recorded raw arguments; only a call flagged as unparsed is a stand-in. The recorded sven fixtures now repeat arguments as the model wrote them.

### Changed (tests run without a GPU)
- `make test` and `make test/crate/<package>` run with `BRAIN_DEVICE=cpu BRAIN_BACKEND=cpu`: the tests need no GPU, and brain left alone opened every GPU on the machine, so a card another job had filled made a test fail or never end.

### Fixed (a model looping inside a tool call's arguments was retried as infrastructure)
- When a model repeated itself inside a tool call's arguments, sven ended the run with `tool-call loop:` and the gateway recorded HTTP 499. The worker read only `reasoning loop:` as a loop and the classifier took 499 for an endpoint's rejection, so every such trial was retried as infrastructure and, the loop being the model's, ended uncounted: 9 of 400 baseline trials of an 8B exam, enough to mark its paired test incomplete. Either loop line is now a counted, failed, not-retried `ReasoningLoop`, and 499 is no longer an endpoint rejection.

### Fixed (a history turn that reasoned and only called was refused as diverging)
- A request's history holds a turn without text whose calls carry its reasoning; the comparison with the answer it repeats dropped that reasoning, so a session whose model reasoned before a call was refused as diverging and left unmerged. The reasoning is kept.

### Fixed (every `model.train` with `params.epochs` failed on a brain endpoint)
- The brain trainer parsed a stage's parameters with the epoch budget still in them and failed with "unknown field epochs", and a run's up-front trainer check refused the same field, so no run with an epoch budget could start. Both now see the budget as one step; the steps are resolved when the stage trains.

### Fixed (concurrent attempts of one task broke its image layer)
- The Harbor worker builds a task's image layer once, under a lock, into a file of its own. Trials are threads of one process and two attempts of one task building its layer at once wrote the same partial file, so the second rename failed or renamed an archive the other was still writing: 787 of 5194 setups at a champion stage's start and 179 of 435 in a 27B stage failed this way.
- A worker killed after a trial was reported but before its sandbox was taken down left the sandbox in the finished trial's directory, and the publish of the batch tree then failed on every resume of the stage. Reconcile now removes the sandboxes of every trial.

### Fixed (an unanswered request of a streaming training run ended it)
- A request for a streaming run's hold or result that the server does not answer is sent again, as a finish already was, instead of ending the run.

### Fixed (an admission could quarantine an honest environment)
- An admission draws distinct instances: a repeat of an instance already drawn is skipped like a seed with no valid instance, within the same budget. Before, two seeds of a small program space could give one program and the novelty gate then quarantined an honest environment for the admission seed it happened to get.

### Fixed (a reply cut off mid-stream failed a whole `agent` stage)
- A model reply whose body ends before it is complete ("error reading a body from connection: unexpected EOF", as a router restart leaves it) is a transient failure like a dropped connection: the call is asked again from the start under the same bounded retries, and each item's `call.json` counts the repeats as `transient_retries`. It failed the whole fan-out stage before. A body that arrives whole and does not parse is still an error.

### Fixed (a request log that was not one conversation trained a context the model never saw)
- A policy-gradient or step dataset never trains a context rebuilt from the trajectory where the agent's requests were recorded. Requests that do not extend one another (compaction, an edited note) are read request by request, each action's context the request it answered; an answer the agent dropped (a stopped runaway call) is no action; an answer whose arguments are not JSON is left out and counted `unparsed_arguments`, the rest of its conversation kept; a step no request answered is counted `requests_unpaired`, and a rollout with none paired keeps only its group-baseline record. `dataset.json` and `report.md` list both. On two Vim runs this moves 134 and 79 rollouts (1,104 action records) off Splinter's generic prompt; 212 of the 213 now render from their requests.

### Fixed (every task's image was a full copy of its tools)
- A Dockerfile whose steps after the first `COPY` are only `COPY` and `WORKDIR` is built in two layers: the steps before it once, as a shared archive named by the base and those steps, and a task's own layer holding only the files its `COPY`s write. A dataset of 1,500 vim tasks took 440 GB of image archives and ran the `apt-get install` for every task (minutes each); it now holds one 306 MB archive and 30 KB a task, and builds in seconds. A destination that passes through a symbolic link of the shared tree falls back to the one-archive build.
- `workspace-init.sh` installs the Harbor worker again when the splinter commit changes. It was installed once and kept, so a workspace's worker was older than the splinter that started it.

### Fixed (one item's spent budget stopped a whole fan-out)
- An `agent` item whose call spent its output tokens or its time without an answer, or ended on an announcement of work to come, is rejected with that reason, like an answer that breaks the schema; the other items go on. It stopped the stage and the run before, so one long reply in two hundred lost the rest of the wave.

### Fixed (an `agent` stage over many items failed with "dispatch task is gone")
- The calls of an `agent` stage run on one shared runtime. Each had a runtime of its own, dropped when the call ended, which left the pooled connections of the stage's one HTTP client without their tasks: with a few hundred calls at once the next call to pick such a connection failed, four times in a row, and the stage stopped.

### Fixed (a model role bound to a brain server reasoned through its whole output budget)
- A recipe model role on the `brain` connection (`brain:Qwen/...`) is asked through sven's brain driver, which switches the model's reasoning off for a caller that wants an answer. The generic OpenAI client used before left a reasoning model thinking until its output budget was spent: an `agent` stage over 254 manual sections spent 10,000 tokens on each reply to produce 600.

### Changed (a fan-out's concurrency has no ceiling)
- A fan-out stage's `concurrency` is only required to be at least 1 (it was at most 64): how many calls run at once is the recipe's to say, so it can keep a fleet of cards busy.

### Fixed (an operator the machine does not grant stopped every recipe)
- An operator the machine does not grant what it needs (a variable, the network) no longer fails every recipe of its repository: it is withheld from the registry, a recipe that does not use it resolves as before, and one that does is refused naming the operator and what it lacks. `workspace-init.sh` skips the collection step for a bench revision that has no `collections/`.

### Fixed (an agent that never asked its model was graded a failure)
- A trial whose agent made no model request and completed no turn (a refused sampling setting, a missing binary) was a graded failure of the model. It is now an `agent_error`, which is never counted, so an arm whose agent could not start no longer reads as a model that solves nothing and cannot satisfy a promotion gate as the baseline it was beaten against.

### Fixed (a fork point after a reply that called no tool)
- A fork correction whose located step was a reply that called no tool failed the whole stage ("there is no turn to continue after it"). It now continues from the latest earlier step a model turn can follow.

### Added (the policy-gradient objective's settings in a recipe)
- `model.train` params take `policy_gradient: { algorithm, clip_eps, clip_eps_high, kl_beta, reference, loss_agg, max_step_kl, temperature }` for a rollout dataset; what a recipe leaves out is brain's default, which the run's training record states. A misspelt setting is refused.

### Added (failures of a task the policy sometimes solves)
- `attempts.failures` takes `include_solved: true`: a task with a failed attempt is a failure even when another attempt solved it. A fork correction continues such a task's failed attempt when its brief has a fork point, so the recovery data covers the policy's partial failures and not only the tasks it never solved.

### Added (a policy-gradient reward that discourages looping)
- `dataset.project` with `objective: policy-gradient` takes `reward: { penalties_percent: {...} }`. Each attempt's verdict now also carries `loop` (the agent's loop watchdog ended it) and `repeat_after_error` (the share of calls after a failed call that repeated it), read from its files, and the named metrics lessen its reward whether or not it passed.
### Changed (a Python check runs apart from the answer it checks)
- A Python answer and its checks ran as one program, where the answer can reach everything: rebinding `builtins.print` forged a check of what is printed, an object equal to everything passed any assertion, and the two together passed a task with both (G-NEW-19). The `python3` runtime now runs a check in a process of its own (`Guard::Separate`). The answer runs in a second interpreter, and each function it defines is called from the check with plain data only (None, bool, int, float, str, bytes, and lists, tuples, sets and dicts of them, by exact type). What the answer prints is forwarded in order, a name it defines that is also a builtin stays the check's own, an exception it raises is raised in the check as the builtin of that name (else `RuntimeError`), and an answer that ends its process fails. A check can only call the answer's functions: it cannot touch an object the answer made, pass it a callback, or catch an exception class the answer defined. The guard is part of the `python3` runtime's record, so a Python code task recorded before this change is not decided ("not offered") until it is generated again. `RuntimeSpec::guard` is now an enum (`Rebind` for Lua, `Separate` for Python).

### Fixed (a revised task is never compared with its old self)
- The preference, feedback and policy-gradient views compare attempts within one version of one task by one policy, but the factory records its tasks by id and content digest with no version, so attempts at two revisions of one task id fell into one group. A verdict that states no version is now versioned by the task's content digest. The groups, and their digests, of factory datasets change accordingly.

### Fixed (a fact's value keeps the point in it)
- The fact reader behind `document-questions` and claim quotes cut a sentence at every full stop, so `The relief setting of valve L1 is 3.6 bar.` was read as the value `3` and a firmware version `v1.2.7` as `v1`. The plugin then asked for, and graded against, a fact the document never states. A full stop now ends a sentence only when whitespace or the end of the line follows it. Questions compiled from such documents change, so the environments built from them should be generated again.

### Fixed (a Lua answer cannot disarm the checks it is graded by)
- The executable verifier ran a Lua answer and its checks as one chunk, where `assert` and `print` are globals: an answer that defined `function assert() end` and a `print` writing the expected line passed every check of `construct-lua` and `debug-lua` with a wrong function. The `lua` runtime now carries a guard (`RuntimeSpec::guard`): before the answer, every base function and a copy of every standard library is kept in a closure under a name derived from the program's digest, and the debug library and native code loading are taken from the answer; after it, the check's names are bound again to what was kept, `print` rebuilt from the kept `tostring` and `io.write`. The answer's own functions still see what it bound. The guard is part of the `lua` runtime's record, so a Lua environment recorded before this change is a different environment: a task recorded under it is not decided ("not offered") until it is generated again. Python is unchanged; that one process can forge what a check observes in Python too is recorded as a known gap (G-NEW-19).

### Added (a factory run in the browser, with decisions written to a review file)
- `splinter view RUN [--reviews FILE] [--port PORT]` serves a run on the loopback interface: its stages with their state and item counts, every product's files and items, any file shown with line numbers (JSON pretty-printed). With `--reviews` each approve, reject or note on a file or an item is appended to that file as one `splinter.review/v1` JSON line (target, decision, note, reviewer, time), so a decision in the browser is a change of the repository's own review file; nothing outside the run is served. The page is compiled into the binary: nothing to install.

### Added (an operator may pin some files of a directory)
- An external operator may list the directories of the files its `code` names, and still reads nothing there it does not pin. An interpreter importing one module of a package lists the package's directory, so an operator had to pin the whole package and every change to any module of it recomputed the stage; it can now pin exactly the modules it runs. The process sandbox takes `listable` directories (Landlock's directory-listing right alone).

### Added (an operator declares the resources one run needs)
- An operator file takes `resources: { memory_mib, file_size_mib, processes }`: each bound replaces the process sandbox's default for that operator's runs (1 GiB of address space and 16 MiB per file written by default), so an operator that builds firmware or runs a simulator can run at all. The bounds are part of the pinned operator file; a bound of 0 or past 1 TiB (a million processes) is refused when the recipe resolves.

### Fixed (a run named by a relative path hands its operators absolute paths)
- `splinter run recipe.yaml --out runs/x` gave an external operator the paths of its inputs and output relative to the controller's working directory, and the operator runs in its own, so every external stage failed. The run directory is made absolute when the run is opened.

### Added (reruns of the tasks an evaluation arm failed)
- An evaluation plan takes `rerun_failed: N`: after one attempt of every task, a task an arm did not pass is attempted up to N more times on its own, and a task that passed is not attempted again. A task is solved when any attempt passed; the paired test runs over tasks, so both arms get the same chances at a fraction of the cost of N+1 attempts of every task.

### Added (a policy-gradient run names where its behaviour log-probabilities come from)
- `model.train` params take `behaviour: recorded|start` for rollout datasets. Rollouts collected through an agent carry no sampler log-probabilities, so brain refused the job; `start` takes them under the policy the run starts from, which is exact when the attempts came from that policy (the base model or the champion served as the start).

### Fixed (a preference dataset may be bounded by `max_block`)
- `dataset.project` refused `max_block` for preference, feedback and policy-gradient objectives, so one 40 000-token pair sized every row of a preference job to 81 888 tokens (93 GiB) and brain refused it. The bound now applies to the longer continuation of a pair (or the completion of a judged record) under its prompt, and a record past it is excluded with the reason.

### Added (a candidate may continue a champion's adapter)
- `model.train` takes `start: <champion role>`: the trained variant begins from that champion's adapter instead of a fresh one, so a preference or feedback objective refines what the champion already learned (a preference, feedback or policy-gradient job continues it). The champion must be served from the same base; the champion's identity enters the variant's identity. Preference runs also take `loss`, `beta`, `nll_weight` and `gamma`.

### Fixed (a reply whose connection dropped while it streamed is asked again)
- A bare model reply (the `agent` stage, a measurement's direct ask) was asked again only when the request failed before the reply started. A connection that dropped in the middle of the reply (`connection closed before message completed`) failed the stage instead, after one item of a hundred and fifty had been answered by the same server a minute before. The reply is used whole, so it is now asked again from the start, with the same bounded retries; the structured `agent` stage (a schema call) was a second path with no retry at all and gets the same.

### Changed (a wall-clock end of an agent whose model was answering counts)
- A budgeted trial that the wall clock ended was always an `infra_timeout`: never graded, retried twice and then left out of the denominator. That is right for an agent stalled by the infrastructure and wrong for one that was working: an adapter of a small model used its whole time on 10 to 55 completed turns and its slot never counted (a fifth of the exam's attempts). It is now an `infra_timeout` only when the model never answered during the trial (no answered request, no completed turn); otherwise it is a `timeout` graded as it stands, as for a person at an exam, and it counts.

### Removed (`learn`, `practice`, `harness optimise`)
- `splinter learn`, `splinter practice` and `splinter harness optimise` are deleted, with every pipeline only they reached (learn, practice, harness optimisation, acquire, the invented-task and flywheel harnesses, the curriculum schedulers) and `default_budget`. Their behaviour ships as recipes: `splinter init --template knowledge-learning`, `repository-practice` and `harness-search`. `make test/e2e/turn` (one practice turn) is removed; a whole factory run is a run workspace's (`run.sh`). The qualification's knowledge check runs the knowledge-learning template (`scripts/qualify/knowledge-run.sh`).

### Added (templates)
- `splinter templates` lists, and `splinter init --template NAME DIR` writes, task repositories that work as written: `agent-sft`, `knowledge-learning`, `generations`, `harness-search` and `repository-practice` (whose example project `init` makes a git repository, naming its commit in the recipe). `init` writes over no file.

### Added (operations)
- Knowledge: `source.ingest`, `knowledge.admit` (one admission over several documents' sections relates and resolves them) and `knowledge.query` (BM25 passages per question).
- Tasks: `task.generate` (tasks generated from documents, each item keeping its source store) and `answer.collect` (answered in process, closed-book or in the kind's runtime, graded by the kind's verifiers, quotation and grounding against the item's sources, code checks in the process sandbox); `task.mutate` (a commit of a repository made into Harbor tasks by its own tests, whole files held out for evaluation).
- Environments: `environment.build` (an objective compiled into admitted environments, each report in `admission/`) and `environment.qualify` (each environment's base pass rate measured from attempts at its dev instances and judged against its band).
- Datasets: `dataset.project` objectives `preference`, `feedback`, `policy-gradient`, `distill` and `retrieval`, projected by splinter-data's views over the trials as an in-memory corpus, and over `answers` (SFT of answers by the final reply); `dataset.text` (documents to a CPT dataset); `dataset.rlvr` (the tasks attempts solve only sometimes, as an executable collection).
- `harness.search`: candidates from a harness's mutation space, each an arm compared with the baseline's by the paired sign test.
- External operators in a task repository (`operators/*.yaml`), confined to the grants of `~/.config/splinter/operators.yaml`.

### Changed (training and promotion)
- `model.train` trains each dataset by its objective's Brain job (SFT and CPT, DPO, KTO, the clipped policy gradient with self-distillation) and rehearses `replay` datasets at `replay_share`; a retrieval dataset is refused.
- `evaluation` states its `purpose` (`target`, `transfer`, `retention`), and `promotion` with `promote: true` requires all three unless `requires:` narrows them; retention must not regress. Each release records a champion `lineage`, and a candidate that trips the divergence alarm over `divergence_window` generations is not promoted. Evaluations of one baseline share its arm only on the same tasks.
- A factory record's `metadata.trial.withheld` names what its target was produced with and is learned without (`hint:solution`, `hint:brief`, `continuation`), replacing `hinted`. A trial's verdict names its trial, task, model and metrics; the experience database's index files trials with their recorded model calls.

### Added (one dataset loading interface)
- `splinter_data::load`: `load_dataset(reference, config, options)` gives a `DatasetDict` of typed `Dataset`s (random access, `select`, `shuffle`) from a directory of split files, a dataset product or a Hub repository (`owner/name`, `hf:owner/name@rev`, resolved to a commit, cached, verified against the Hub's sizes and hashes); `DataLoader`, `BatchSampler`, `RandomSampler` and `SequentialSampler` batch them in an order fixed by seed and epoch. `dataset.import` and `dataset.extend` read their records through `ChatRecord`, where each had its own reader. `splinter-data` now depends on `splinter-hub`.

### Added (`dataset.extend`: novelty-gated admission)
- `task_prefixes` names the prefixes taken off a record's task id (or group, for a record with no task) so records written from a benchmark and records projected from a run, which name one task in different ways, compare as the same task. Found by running the operation on real data: every projected record was refused for naming no task.
- `dataset.extend` adds new verified records to an existing dataset only as new solutions of their task: the base byte for byte, then the candidates whose tool-call sequence (arguments in `ignore_call_arguments` left out) the task does not have yet, under the base's system prompt and tool schema, up to `per_task` records a task. A task's side never moves (a held-out task keeps its new records in validation; a task new to the base is held out whole by a hash of `holdout_seed`), candidates are weighed in task and content order so the result does not depend on production order, and `lineage.json` records the parents and every left-out reason.

### Added (dataset build: `--ignore-call-argument`)
- `dataset build --distinct-calls --ignore-call-argument NAME` leaves an argument out when two passes' tool calls are compared. The `vim-vim` tool's free-text `intent` made two runs that sent the same commands two demonstrations (4 duplicate records in the published vim set under whole-argument comparison, 13 with `intent` ignored). `PassCuration` carries `ignore_call_arguments` and the manifest records it.

### Changed (an evaluation counts the trials that never finished)
- An evaluation arm reports `pass_rate_of_trials` beside `pass_rate`: passed over every trial, a trial that timed out on every retry in the denominator as not passed. The rate over counted trials alone drops exactly the trials a looping policy loses. The report shows both. The paired decision is `Inconclusive` whenever a slot of either arm never counted (`statistics.unpaired_slots`, `incomplete`), where it used to be decided on the slots that finished.

### Added (model.train keeps the best monitored step)
- `model.train` takes `eval_every` and `patience` in a LoRA variant's `params`: the validation records are scored every `eval_every` steps, the run stops after `patience` evaluations without improvement, and the adapter exported is the best evaluation's, not the last step's. Without them nothing is monitored, as before, and a variant's identity is unchanged.

### Added (published records trained as they are; evaluation arms under the records' prompt)
- `dataset.import`, a recipe operation that carries a directory of chat records (`train.jsonl`, optionally `validation.jsonl`) over byte for byte as a dataset `model.train` reads (`inputs: { records: $inputs.DIR }`, `with: { target, max_block, thinking }`). A line that is not a supervised chat record, a task in both files, or reasoning in a no-think dataset fails the stage with the file and line; a record past `max_block` is excluded and listed.
- `evaluation` takes `files`, `system_prompt` and `budget`, given to every arm's agent as an attempt stage's are, so a candidate trained on records whose system prompt carries an appended instruction, or in a mode a configuration file sets, is evaluated under the same.

### Added (Harbor jobs imported into a recipe)
- `attempt.import`, a recipe operation that reads the trials of Harbor jobs run elsewhere as attempts and runs nothing (`inputs: { tasks, jobs: [$inputs.JOB...] }`, `with: { model_label, tasks }`). The execution worker's new `import` command matches each trial to a pinned task by Harbor's content digest of the task directory (the trial's `lock.json`, else its `task_checksum`) and reports it exactly as a trial it ran; the controller grades it with the one classifier. A trial of a changed or unpinned task, or one Harbor never finished, is listed in the stage's `refused.jsonl` with its reason. `dataset.project`, `unsolved_by` and `splinter index` read its attempts like any attempt stage's, and each job is pinned in the lock by its tree digest, so a changed job is a changed input. `ExecutionBackend::import` is the seam; a trial records where it was imported from (`TrialResult::imported`, `splinter.trial/1`).
- Every record a factory dataset writes names the trial it came from in `metadata.trial`: the pass, slot, agent and model, whether it was guided, what it is learned without (`withheld`), and for an imported trial its Harbor job and trial name (`splinter_data::TrialSource`). The reference recipe's records change only by this field.

### Added (install)
- `make install` installs this checkout's splinter from its Debian package, as sven's does (`scripts/package/install-deb.sh`, specified by `scripts/package/install-deb.bats` in `make test/package`). As a user it builds the release package when none is current and unpacks it under `PREFIX` (default `~/.local`), with no sudo. Under `sudo make install` it installs the package already built with `dpkg -i` and builds nothing. As root with no sudo (a container whose only user is root) it builds the package itself and installs it with `dpkg -i`. Running it again changes nothing once the package is current.

### Removed (commands the learning factory replaces)
- `splinter campaign` (`run`, `status`, `rollback`, `problems`, `next`) and its controller, stage ledger, problem state, `[examine]` and `[practice]` adapters and the campaign guide: a generation is a forked recipe run whose `champion:` names the previous generation's model (`docs/guides/learning-factory.md`). The served-policy machinery the samples and the episode executors use moves to `splinter_pipelines::served` (`ServedError` replaces `CampaignError`; `splinter_sdk::served` replaces `splinter_sdk::campaign`).
- `splinter generation run` and `generation matrix`, the generations pipeline and its ledger: use forked recipe runs with `champion:` models. `practice --replay` no longer lists `failure-targeted` and `learning-progress`, which only `generation run` accepted.
- `splinter experiences repair` and `experiences rationalise`: use a rollout pass with `hint:`. The attempts they recorded stay as experience and `experiences diagnose` and `experiences capabilities` still read them.
- `splinter tasks harbor practice` and the Bench practice driver: use recipe rollouts. `experiences ingest-bench`, `experiences diagnose`, `experiences capabilities` and `dataset build --practice` stay; they read recorded artifacts and drive nothing.
- The Bench examiner adapter (`bench::examine`), which ran `bench run` (no longer in Bench), and the minimind sample's examination stage, control arm and `--bench` flags.
- `scripts/campaigns/flywheel` and its `campaign/flywheel` make targets, `examples/problem-state`, the problem-state, plateau and step-signal decisions of `splinter-eval`, and `splinter-store`'s campaign state and ledger. The qualification plan loses its three-generations check and no-replay ablation.

### Fixed (promotion rule at small samples)
- The promotion rule counts a dev gain only over at least six families (`splinter_eval::promotion::MIN_GAIN_FAMILIES`, the fewest whose unanimous agreement the exact sign test finds significant at the dev interval's 2.5% tail). A family-resampled interval of a few unanimous families has no width, so two won families passed as a shown gain. A gain over fewer families, or a verdict whose section reports no `families`, is refused as `too_few_families`; `Measurement` carries `families`. Bench's intervals are read as issued.

### Changed (release and harness decisions on the promotion gate)
- `release` (and every run that ends in one: `learn`, `practice`, `acquire`, `generation run`) decides improvement and retention by the one promotion rule (`splinter_eval::promotion`): the dev gain's two-sided 95% interval, resampling families, above 0, and the one-sided 95% bound of the change over every earlier release's suite and the anchor suite above -0.05. With the examiner's signed verdicts (`ReleaseRequest::examined`) the decision is exam-verified; without, it is recorded as not exam-verified, with why. The decision is kept as `promotion` in the release output, the JSON report and the release manifest's gate. The sign test and each earlier release's drop are reported and decide nothing; the assigned-task count, the anchor floor, the serve check and the canaries still refuse beside the rule.
- `--alpha-spending` is removed from `release`, `learn` and `practice`, and with it `GatePlan::alpha_spending`, `GateConfig::alpha_spending`, `power::Rule::generation` and `PowerAssessment::generation`: the promotion rule decides at its fixed level. A stored report that carries those fields still reads.
- `harness optimise` decides by the same rule (not exam-verified: its frozen task set is both its dev split and its retention suite), with a regressed family, `--min-paired` and, with `--gate evidence`, the evidence gate as refusals beside it. `--gate sign-test` and `--alpha` are replaced by `--gate promotion` (the default); a stored champion records its `promotion`.

### Changed (promotion gate evidence)
- The promotion gate verifies the examiner's Ed25519 signatures with its public key and holds no signing key: `[examine] signing_key` is replaced by `public_key` (bench's `verdict.key.pub`), and a verdict under bench's retired shared-key MAC is rejected as unsigned. It reads `bench.examination/2` and the agent-protocol `bench.verdict/3` (candidate and predecessor identities, the sealed exams and their burn records).
- `splinter campaign` examines on bench's agent protocol with `[examine] protocol = "agent"` and `[examine.agent]` (`profile`, `min_gain`, `serving_build`, optional `dev_set`, `sven_build`): bench runs each collection per model against its endpoint and pairs the jobs into signed verdicts.
- `promotion::decide_unexamined`: where no sealed slice applies, dev gain plus retention decide and the record says `not_exam_verified`.
- A campaign's `[budget].tokens` binds: the rollouts sum each trial's prompt and completion tokens from its score record (it counted none before).
- The minimind sample takes `--bench-public-key` instead of `--bench-key`.

### Added (learn generations)
- `learn --source ... --replay-from RUN` (repeatable) trains each round beside the datasets of the accepted rounds of earlier acquisition runs (the datasets that run itself replayed come with it), recorded in a `replay` stage; a missing run or dataset is refused. `--pooled-retention-drop SHARE` (default 0) rejects a candidate when the passes of all the other skills taken together fall by more than that share of their graded dev probes, which the per-skill `--retention-drop` lets through when the loss is spread over many skills.

### Added (solvable requests)
- A candidate fault whose reference change restores a returned value or a raised error that no failing test's title speaks of is refused (`unstated_contract`): the request lists only titles, so such a task cannot be solved from it. Requests are not changed. `tasks check-requests TASKSET-ID` applies the same rule to an existing task set and writes the tasks that pass as a set of their own, with counts of those dropped.

### Added (fp8 frozen base)
- `train --base-precision fp8` holds the frozen base as block-scaled E4M3, half of bf16 and the native format of an fp8 checkpoint (a bf16 copy of a 27B fp8 base ran a 96 GB card out of memory). Every tier now reaches brain through the one `ChatFineTune::base_format` call (`BasePrecision::brain_format`) in the SFT and policy-gradient paths, replacing the `bf16_base`/`int8_base`/`nf4_base` switches; brain refuses a format the base cannot hold.

### Fixed (dataset block)
- `dataset build --max-block` (with or without `--split-over-block`) counts a chat record exactly as `train` will: the record is written as its dataset line and measured by brain's `ExampleMeter`, the count the trainer's length check refuses by (chat template markup, the shape each record trains in, picture rows). A record or window the build keeps no longer exceeds the same `--max-block` at `train` (a record fitting by its JSON text could exceed it by the template's markup). Where the policy base has no readable chat tokenizer, or the records are not chat lines, the build falls back to the earlier floor and says so in its report (`block_measure`). A campaign's `dataset_max_block` is no longer needed for chat records with a tokenizer. `train`'s check uses the same count, in the mode the run trains in (`thinking`, packed), and a picture on a base without a vision tower is refused at the check, naming its line. Cargo.lock pins brain at b685c53f0, which adds `ExampleMeter`.

### Added (reinforcement learning from graded attempts)
- `dataset build --view policy-gradient` turns the trials of a benchmark into records for a clipped policy gradient: attempts at one task version by one policy form a group, each attempt earns a reward (a pass 1; a failure `--fail-ceiling` times the weighted `--reward-metric NAME=WEIGHT` metrics, nothing without them), its advantage is read from the group (`--advantage standardised|mean-centred`), and every action of every conversation of the attempt, failures included, is a record carrying the attempt's `advantage`. A group of one attempt or of equal rewards yields nothing (`no_group_signal`); the report and manifest list every group with each trial's reward and advantage.
- `train` trains such a dataset with brain's policy gradient (`--clip-eps`, `--kl-beta`, `--reference base|start`, `--loss-agg`, `--temperature`; `--from` continues an adapter). Such a run holds nothing out and monitors nothing, so `--eval-every`, `--patience`, `--monitor-share`, `--keep-evaluations`, `--rehearsal` and `--beta` are refused with it.
- Cargo.lock pins brain at e7b01389d, which adds the objective.

### Added (packaging and release)
- `make package/deb` builds a Debian package of the `splinter` binary (`target/debian/splinter_<version>_<arch>.deb`, Depends from dpkg-shlibdeps). `make package/deb/publish` signs it (detached `.asc`, `gpg --verify`) and attaches both to the GitHub release of `v<version>`, creating the release from the tag with its CHANGELOG section as the body, and replacing an earlier upload; it checks gh, the login, the tag (checked out, clean, on GitHub at the same commit) and the signing key before building, and says what to do when one is missing. `make release/{patch,minor,major}` bump, date the Unreleased section, commit and tag locally; `make release/publish` pushes HEAD and the tag to `RELEASE_REMOTE` (default `origin`) and publishes. `make test/package` is the publishing script's spec.

### Added (training roles that read images)
- `dataset build --view sft-step --images` builds the conversations of a harness trial whose model was shown images (a `visual` or `reviewer` role) from the requests the model was sent, for a vision-language base. `experiences ingest-bench` now keeps each conversation's requests with their responses (`extra.splinter_harness_calls`, stored as differences), and a conversation that recorded them is rendered from them: one record per action, the request as sent with its pictures as `image_url` data-URL parts of the user and tool turns, and the answer as the only supervised turn. New counted exclusions `RequestsNotRecorded` and `TooManyImages` (over brain's 8 images a record); `--max-block` counts a picture as the rows it adds. Brain is pinned at ce73d08a9, which trains such records; `splinter train` validates a dataset with pictures against its base. See the benchmark trials guide.

### Changed

- A harness conversation that recorded its requests is built from them, text or not: its user turn is the one the model was sent (not the task's description) and its tools the ones the request offered (not every tool of the harness). A picture a tool returned counts as shown (`shown_images`), which the request log's user turns alone did not.
- `experiences ingest-bench` admits a benchmark trial that ran a sven harness as one experience per conversation (same task, split and verdict, the model role recorded), and `dataset build --view sft-step` takes `--roles` to train a role on its own conversations; a conversation whose model was shown images is left out and counted (`ShownImages`). See the benchmark trials guide.
- `--workspace-tree-memory-gib N` names the bound on the memory of a whole project command (24 GiB when not given); `0` names none and offers the environment of the tasks stored before the bound, which `solve` otherwise refuses.
- A model solving in process (`local:...`, `policy:...`) samples as `--temperature`, `--top-p`, `--top-k`, `--sampling-seed` and `--thinking` say, as a served model does; without them it keeps the agent sampling. Its `Sampling` has an optional nucleus cut (`top_p`). The thinking budget still applies to served models only.
- The orchestrator's async runtime has 4 worker threads instead of one per core: on a 144-core node every subprocess a run spawned copied 144 thread stacks.
- The `generations` and `release_workspace` integration tests of `splinter-pipelines` run in a third to a half of the time (one shared two-generation run for the specs that read the same ledger, replay policies as separate tests, one mutant per file).
- The `brain serve` it starts is given brain's model-agnostic serving options: `--max-batch` and `--kv-offload-gb` replace the `--qwen-` spellings (which brain still accepts with a deprecation warning). Needs a brain build with the serving policy.

### Added (repo-replay sample)
- `repo-replay` runs the plan stage and the work stage only through sven harness documents (`samples/repo-replay/harness/replay.yaml`, every prompt in it and nowhere else); the Rust plan, solve and supervisor loops and prompt modules are gone, and the audit runs its scripted models through the documents. Prompts, plan retries, follow-ups and supervisor corrections are in the documents; `repo-replay check`, `check-message` and `check-plan` are the gates they run. Needs sven >= 3e1f6b4d (build with `make deps/local`; `Cargo.lock` still pins the published revision). `repo-replay regate` judges passed attempts again with the current gate; attempt scratch trees are removed when the attempt ends and swept at run start.

### Added (model-check sample)
- `samples/model-check` (`model-check audit|report`, `make samples/model-check/audit`, `make samples/model-check/report`) is the checking half of a study of whether an agent that has learned what a model checker is fixes concurrency bugs better. A family is a TLA+ specification (checked by TLC), a pure Lua 5.1 reference implementation of the same state machine, and one-line mutations of it. The refinement check is deterministic: a Lua explorer enumerates the implementation's reachable states and checks invariants that carry the specification's names, then writes its behaviours as a TLA+ trace module that TLC validates against the specification (a step the specification does not allow ends in a deadlock). `audit` requires the specification TLC-clean at its recorded state count, the reference implementation to pass, and every mutation to fail the way it declares (or, for a coverage mutation, to be a strict subset of the specification). The first family is a bounded multi-producer queue with 7 mutations: 5 break an invariant (the explorer and TLC both reject them), 1 (`overtake-other-producer`, every invariant still holds) is rejected only by TLC, and 1 safe coverage mutant reaches 10 of the 35 states. No model is involved yet.
- The sample runs TLC with a private JVM temporary directory per run, since concurrent runs sharing it corrupt TLC's unpacked standard modules.

### Added (coding-agent prompt 2, request wording 2)
- `coding-agent-2` (`splinter_core::prompt::CODING_AGENT_2_PROMPT`, `CodingPrompt`), selected with the global `--coding-prompt coding-agent-2`; `coding-agent-1` stays the default and byte-identical (its digest is pinned by a test). `WorkProtocol::prompt` and `Config::coding_prompt` carry the choice; the attempt's `solve_profile` records the id and digest of whichever ran.
- `practice --instruction-version 2` (`WorkspacePlan::instruction`, `InstructionVersion`): requests of newly generated tasks state the source layout, that each symptom line is a hidden test's name written as words, and how the hidden tests are run. Version 1 is the default and unchanged, so no stored task's address moves.

### Added (repo-replay sample)
- `samples/repo-replay` (`repo-replay audit|run|report|dataset`, `make samples/repo-replay/audit`) replays a git history commit by commit with an agent: the plan of a commit is written without the answer in it (verbatim, marker and code-density checks, a terse and a detailed style), the agent works under a grounding prompt holding the diff in a single-commit tree of the parent (no future history, refs or remote), a deterministic gate judges the tree and the trajectory (exact tree, edit per file, read before edit, located by the plan or a search, no leaked new names, no wholesale apply, bounded calls), generated and vendored paths are excluded, attempts run in parallel and are stored in order, and the dataset is built through the `sft-step` view under the serving prompt (never the grounding prompt) with names, trailers, addresses and secrets scrubbed. The diff the agent is shown is masked (no hunk offsets, unchanged lines `xxx`), a read at a hunk's line before any search is refused (`diff_offset_read`), and a commit whose diff takes over a quarter of the model's context is skipped (`diff_over_context_share`). Every git process of the sample is hermetic (no user or system configuration, no pager, explicit diff options) and the run records `git --version`. A bias report counts attempts by commit size, plan style and failure reason.

### Added (dependencies)
- `make deps/tlaplus TLAPLUS_DIR=<dir>` installs the pinned TLA+ tools (tla2tools.jar v1.7.4) and a Temurin 21 aarch64 JRE, both sha256-checked, with `<dir>/bin/tlc` running TLC on that JRE.

### Changed (solve protocol)
- `--thinking-budget N` (with `--thinking`) sends brain's `thinking_budget` on every request of a served model, bounding the thought of each response; it is recorded in the attempt's `solve_profile` sampling record (`thinking_budget`) beside `thinking`. Not sent when thinking is off.
- Pinned to sven d5e68b75 and brain cd8df8266. A repository solve runs under the coding-agent prompt (`splinter_core::prompt::CODING_AGENT_PROMPT`, id `coding-agent-1`) and records a `solve_profile` in each trajectory (prompt id and digest, `tools.max_timeout_secs` 1800, `agent.note_repeated_results`, the repetition bound and tool cap, the sampling asked of the model). Global flags `--top-p`, `--top-k`, `--sampling-seed` and `--thinking` carry the sampling of a served model on every request. The repetition guard compares calls by sven's identity and results without sven's repeat note, and labels the stop (`repetition stop: ...`). A run that stops without concluding is not a success and earns no follow-up turn.

### Changed (workspace task requests)
- The request of a workspace task names only the test modules that are in the solver's tree, and a failing test whose label has fewer than 3 words is listed with what its assertion observed (the two values of an equality, or the error the code raised; never a traceback frame, diff, path or call) instead of the bare label. A candidate fault whose withheld module in-tree tests import (`HiddenImportedByTree`), or whose assertion cannot be rendered (`SymptomNotActionable`), is refused with a counted reason. The exposure audit counts a task's own request as text the solver may see. `TestReport::messages` carries the exception message of each failed unittest test. Amendment 15.

### Added (learning-progress curriculum)
- `generation run --replay learning-progress` weights the replay of earlier generations' records by the learning progress of each earlier exam's pass rate across the champions measured on the panel (`ReplayChoice::LearningProgress`, `ReplayPolicy::LearningProgress`), with the same signal and flags as `--curriculum learning-progress`.
- `practice` and `generation run` take `--curriculum frontier|learning-progress|gain-ranked` (with `--curriculum-seed`, `--lp-window`, `--lp-novelty`, `--lp-explore`): a `schedule` stage orders the admitted tasks by each family's learning progress per GPU second (the change in verified pass rate between releases, from the stored attempts, divided by measured device seconds, plus a novelty bonus, mixed with the uniform distribution so no family starves) before the budget-limited solve and teach stages; the default `frontier` keeps the admission order. The report gains `schedule` (each family's weight and the order drawn) and `yield` (device seconds of the solve and teach attempts against the tasks kept). Concept mastery can be read with each release's device seconds (`mastery_costed`).

### Fixed (tool-syntax sample)
- `samples/tool-syntax` measures an agent that can use tools: its engine is built with sven's coding toolset under the default deferred disclosure (8 tool definitions, 3428 prompt tokens) instead of the embedded engine's default of none, asks the server for no reasoning block (the mode the adapter is trained for), seeds each episode's sampling, and enforces the family's tool-call budget.
- The sample's demonstrations are whole dialogues - every assistant decision supervised, one tool message answering exactly the call before it, call ids `call_0`, `call_1`, ... unique - trained one example per answer as the model is asked for it, instead of the first decision alone.

### Added (tool-syntax sample)
- `splinter-tool-syntax train` (one monitored LoRA fine-tune on `demonstrate`'s train and held-out records, with a required `--seed`) and `splinter-tool-syntax measure --arm NAME [--adapter-digest D]`, which refuses to measure an adapter arm unless the server lists the model id with that adapter's digest. `demonstrate` writes four differently worded demonstrations per twin and holds the last one out.

### Fixed
- `experiences ingest-bench` admits an artifact that carries the pictures its trajectories show (`images/<file>` beside `trajectory.atif.json`, `conversations/images/<file>` beside the conversations), each checked against its manifest digest like every other file; other nested paths are still refused.
- `experiences ingest-bench` admits a trial whose opening user turn carries pictures beside its text (an agent given an attachment records it so): the instruction is the turn's text, and the task is the one the text alone names. Every such trial was refused as "the instruction is not plain text".
- `max_repeated_results` stops a stagnating worker at the same call on every run: the count is taken before each model request (`RepetitionGuard`) instead of by the event watcher, which under load let the run make 22 or more calls before it was cancelled.

### Changed (exposure audit)
- The exposure audit classes an outside-path call by its own result instead of the whole step's pooled output, ignores the shell's `[exit code N]` trailer, and no longer fails an attempt for a refused, absent or empty probe (`outside_probes` in the evidence) or for naming a hidden path in a call whose read failed (`hidden_path_absent`). Reached outside paths, hidden paths in outputs and messages, shingles and the state root still fail it. Amendment 13 of the coding protocol applies this to datasets built from now on; earlier yields were computed under the old rule.

## [0.2.0] - 2026-10-19

### Fixed
- `dataset build` leaves out a trajectory with a step in which two tool calls share an id (counted as `duplicate_call_id`), names the calls of a record `s<step>-<id>` so ids are unique across steps, and one whose projection does not keep every call and result of its source (`not_conserved`). A run recorded with every call named `call_0` used to give every call every result of the run in `--serialise-calls`, and 147 of 231 examples of the CE4 dataset were built that way. A dataset is also refused at storing when brain's record check (now: unique call ids, each result answering one earlier unanswered call) fails
- A solve over a remote model no longer lets one slow episode hold the slots of the episodes behind it: `fan_out` kept a finished item's slot until every earlier item had finished, so one runaway episode collapsed the concurrency to one; the next item now starts as soon as any item ends (results still come back in item order).
- A training run whose data leaves no whole group to monitor on trains unmonitored, as its record says, instead of failing with "selecting on the monitoring loss needs eval_every > 0": an unmonitored run carries no patience.

### Added
- `dataset build --view sft-step --serialise-calls` reads a trajectory exported as one agent step that holds a whole run's tool calls as one call per turn (each call, then its result, then the final reply), for trajectories recorded before the agent kept its turns apart; a trajectory with several agent steps keeps each step, parallel calls included. Without it such a trajectory projects to one assistant turn that holds every call and none of the results.
- A worker can be given knowledge to retrieve from (`Worker::start_with_knowledge`, `WorkOptions::knowledge` for `solve_in_workspace`): a memory space frozen when the worker starts, read-only, offered through sven's memory tool, which stays withheld from every other worker. The attempt report records `memory`: the snapshot the attempt read and the distinct units it retrieved. `splinter_eval::arms` names an evaluation arm by its weights and its frozen knowledge, and `paired::compare_arms` states which of the two varied and refuses to attribute an effect when both did, so retrieval-assisted behaviour is evaluated apart from a change of weights.
- The manual: `docs/` is a structured, published manual (getting started, guides, concepts, reference, examples, contributing) ordered by `docs/manifest.yaml`. `make docs`, `docs/check`, `docs/pdf` and `docs/clean` build, verify and render it with the pinned publisher; `docs/reference/cli.md` is generated by the hidden `splinter cli-reference`, whose `--check FILE` and `--check-invocations FILE...` fail when the reference is stale or a manual shows a command the grammar rejects. The first-run walk-through is read by its integration test.
- `solve --resume <experience-set>` continues an interrupted solve: a task the set already answers is not solved again. A solve now stores each attempt the moment it finishes, makes it durable every eight attempts and prints `[solve-progress] ... resume from <set>`, so a server or process that dies costs only the attempts in flight; an attempt whose solver could not be reached is reported under `skipped` as an `infrastructure error` (no experience, no conclusion) instead of aborting the whole solve and losing every other task's result.
- `dataset build --view sft-step --control unverified|shuffled` builds the negative controls of the coding experiments: the same experiences whatever their verdict (never one an exposure audit failed), or the verified trajectories each under another task's instruction by a seeded permutation (`--control-seed`, drawn and recorded when not given).
- `splinter baseline` prints the `baseline-v1` record of what a registered run runs on: the three commits and tree state, the compiler, the brain binary's digest and version, model files and tokenizer by digest, the registered seeds (given, never defaulted) and the hardware; `--require-clean` exits 1 on a dirty tree, an unknown commit or an undigested binary.
- `scripts/lease/card` (`make lease/card/run`) reserves VRAM shares of 11 GiB on one of several GPUs, so servers, trainers and evaluations share the cards without oversubscribing them; the command is told `CARD` and `BRAIN_DEVICE_FLAG`.
- `train` reports its speed: row tokens per second between the first and last step report, with the seconds before the first report (model load, base scoring, one step) and after the last (scoring, export), in the text and in the `--json` curve's `speed`.

### Changed (batched probing)
- The release gate's probing, the exams (`exam`, the powered exam) and the serve check ask a model that decodes several requests together as many tasks at once as it has slots, and decide the answers as many at once as the judge has slots; outcomes keep the order of the tasks. A model loaded in this process is still asked one at a time (its engine has no slots), and `remote:` models are asked `--remote-concurrency` at once.
- The `brain serve` the serve check starts is always given `--qwen-max-batch` (16 unless the launch says otherwise), so the width it is asked at is the one it was told.

### Added (teacher for repository tasks, replay policies)
- `practice --teacher reference|remote:...|local:...` gives the tasks the policy never solves a verified demonstration instead of dropping them: the task's own reference change replayed as an agent's actions through sven's tools (read the file, edit it by the patch's hunks), or a stronger model solving the task as an agent. A new `teach` stage follows `verify` when a teacher is named; the demonstration is graded by the same workspace verifier and exposure audit as the policy's attempts, never grades itself, and is never asked about an exam task. A solve with `teacher: true` on a workspace task is now the model attempting the task as an agent (it was skipped as having nothing to show a teacher).
- `practice --replay none|uniform|balanced` and `--rebuild`; `ReplayPolicy` (`splinter-data`) chooses which earlier records are replayed (uniform per release as before; balanced and failure-targeted over every release's records at once) and `Tuning::restart` starts a fresh adapter on the base, the release still its parent.

### Added (acquisition, intervention selection, generations)
- `learn "<objective>" --source <url|path>` (`splinter-pipelines::acquire`): documentation (a URL is fetched once, an HTML page read as Markdown) becomes a versioned skill graph, probes per skill split into dev and final halves that are never trained on, a measured baseline, training rounds on the skill of greatest expected benefit, and an assessment on the final probes; accepted only if every assessed skill reaches the target. `--mastery`, `--probes`, `--min-probes`, `--max-rounds`, `--max-rounds-per-skill`, `--retention-drop`.
- `splinter improve` (`splinter-pipelines::improve`, `splinter-eval::intervention`): the intervention (more samples, another episode protocol, a trained candidate, no change) with the greatest net value, from the lower confidence bound of its paired gain per family, its cost and what a success is worth; `--compare-fixed` against every fixed strategy.
- `splinter generation run|matrix` (`splinter-pipelines::generations`): a generation of a coding policy decided on retention and regression limits before the gate, a ledger of everything it rested on, and the full retention matrix of the lineage with the base as generation 0.
- `scripts/qualify`: the roadmap's qualification matrix and mandatory ablations as one recorded command (`make qualify/list|test|run`).

### Changed (BREAKING, Lua runtime)
- The `lua` runtime is Lua 5.1 and refuses an interpreter whose version line does not begin `Lua 5.1` (`RuntimeSpec::version_prefix`). `make deps/lua LUA_DIR=<dir>` builds the pinned Lua 5.1.5 from its checksummed release tarball; `--runtime-dir <dir>/bin` (also `WorkspaceSettings::runtime_dirs`) searches it first for the runtimes and for the workspace commands. `construct-lua`, `predict-lua` and `debug-lua` are the code task kinds in that runtime. `scripts/tasks/families.py check` refuses a `lua` that is not 5.1.

### Changed (BREAKING, workspace confinement)
- A command a workspace runs on the process sandbox (the solver's shell and every test run) is confined by the kernel's Landlock to its tree, a private directory (`HOME` and `TMPDIR`), the system directories, the directories its `PATH` and `CARGO_HOME` name, and the device files: no home directory, no other tree, no state root. The solver's `shell` is always the sandbox's, never sven's own, which ran with the whole filesystem. Where Landlock is unavailable the command is refused unless `--allow-unconfined-workspace` is given, and then the environment record says `unconfined_commands`. A confined environment keeps the record it had.
- The exposure audit fails a workspace experience whose tool calls name an absolute path outside the episode's tree and the system directories (`outside_workspace`); a trajectory now records its tree as `workspace_tree` in the agent's `extra`.

### Added (exam seal)
- `dataset build --drop-leaking` leaves out every experience that would cross the exam seal (an attempt at a reserved family, or a supervised action naming a reserved family's file) instead of refusing the build. They are counted under `exam_leak` and listed with their reasons in the report's `dropped`; what remains is sealed as usual, so the build is still refused if anything leaks after filtering. Without the flag a leak still refuses the build.

### Changed (BREAKING, run reports)
- `eval` reports every task it graded, not only the ones decided wrong: `missed` is replaced by `items`, one per task in suite order, each with the task, its kind and instruction, the model's answer, the verdict (`passed`, `failed` or `undecided`) and the grader's reason. An answer over 8 KiB is cut at a character boundary with `truncated: true` and its full size in `bytes`, and its full text is kept in the store under the address in `stored`; a reason over 2 KiB ends in `[truncated]`. The verify stage's report lists every experience it graded the same way (`items`; the answers are the experiences' own). `regrade_anchor` re-grades every item.

### Added (packed sft-step)
- `dataset build --view sft-step --pack` writes one record per trajectory instead of one per action: the conversation up to its last admitted action, with every admitted action a supervised assistant message and every other turn context. It supervises what the per-action records supervise together (a step labelled bad is context, not a target) and holds the context once, not once per action, which cuts a trajectory set's tokens per epoch by roughly the mean action count. A packed dataset says so in its manifest, and `train` keeps such a record as one sequence; a step counts records, so it spans far more tokens than a step of per-action records.

### Changed (test output cap)
- A test report longer than the output cap is no longer refused. The runner keeps the head and the tail of each output stream (half the cap each), cut between lines, with a marker line saying how many bytes of the middle were elided; the unittest and cargo readers decide pass or fail from the summary at the tail, and a run is refused as `output_truncated` only when its summary was not kept. Task admission still needs every test line, so a cut report names the mutant as equivalent (summary OK) or is refused as `output_truncated` (summary failed). The workspace default cap is 1 MiB per stream (was 64 KiB) and `--test-output-cap BYTES` sets it; the shell tool shows the model at most 32 KiB of any output.

### Changed (session import)
- Importing an ATIF session no longer drops anything silently. A structural key ATIF v1.7 does not define is refused with its JSON path (`steps[1].tool_calls[0].stray`); `extra`, tool definitions and call arguments stay free-form. The session origin now records the SHA-256 of the bytes as read, the number of image segments the text parts leave out, and the producer-namespaced `extra` records `sven.gate` and `sven.memory`, verbatim and addressed by the digest of their canonical form (`splinter_core::extra`). Sources captured before keep their ids; a session captured again from differently formatted bytes is a different source.

### Changed (BREAKING, coding-loop sample)
- `agent-loop` keeps the supervision (contract, trace, cancel and resume, retries with feedback, the CLI) and calls the shared stages: a run captures the baseline as a snapshot, each attempt is `solve_in_workspace` in a fresh copy of it, a candidate is judged by the workspace grading (`grade`) and audited by the exposure audit, and `apply` is the sandbox's. Its own dataset projector, model registry, training wrapper, process runner and git checkout code are deleted, and the sample depends on the SDK alone.
- Removed: `dataset`, `train` and `models` (their work is `splinter dataset build`, `splinter train`, `splinter release`/`rollback` and the stages of `splinter practice`), `run --setup` and `run --check-secs` (a check is bounded by the sandbox's wall-time limit for a workspace command). Contract and outcome schemas are 2; a run started under schema 1 is not resumed.
- A hidden check's command and output are no longer shown to the worker in feedback or follow-up turns; an attempt whose trajectory names a hidden check's command or script or the loop's records is rejected as `hidden_material_exposed`.

### Changed (BREAKING, seeds)
- Every default seed is random. A run draws a seed when none is given, prints it (`no --<flag> given, using seed N (pass --<flag> N to reproduce)`), records it in the run record (`Run.seeds`, event kind `seed`) and keeps it in the artifact it decides; passing it reproduces the draw. `splinter_core::rng::Seed`, `Recorder::seed`, `splinter_model::seed::draw` and `splinter_sdk::seed::{resolve, frozen}` are the one mechanism; salts and constants that define a world stay fixed and are allowlisted with a reason (`scripts/gates/seed-literals.allow.d`, `make check/gates/seed-literals`, which also requires a `seed:` reason on every fixed seed in a test).
- Training: `FineTune.seed`, `FullTune.seed` and the new `PreferenceTune.seed` are plain values, every stage of `learn`, `practice`, `absorb`, `train` and `consolidate` records the seed it trained with in the run and on the candidate (`Candidate.seed`), and the preference pass no longer trains at brain's fixed default. The replay draw follows the run's seed (`REPLAY_SEED` is gone). The release gate's bootstrap intervals take their seed from the run (`release --interval-seed`, `GateReport.interval_seed`). Sampled decoding without a seed is given a drawn one per request and the orchestrator records them in the run (`Run.sampled`).
- Removed or changed signatures: `PartitionSpec::default` (use `PartitionSpec::protocol(seed)`), `Recipe::new` no longer sets seed 0 (a recipe without a seed compiles to a plan that records the one it drew), `TimelineTraining::new` and `ScoreSpec::new` take the seed, `model::report::render` takes the seed of its intervals, `health eval` has `--seed`, `lifecourse` `recipe subsample --seed` is required.
- Frozen artifacts record the seed they were made with in `SEED.json` (Jefferson, Adams, lifecourse); a freeze made before reads the seed it states and is not moved.
- Samples: voice-loop, health, lifecourse, persona-chat, generations, the coding-loop fixtures and the absorb, Jefferson and Adams runs draw, print and record their seeds; the published lifecourse numbers reproduce with the seeds the README names. The lifecourse bootstrap uses `numpy.random.default_rng`, so a bootstrap interval differs from one made with the same seed under the previous generator.
- synthetic-author: a corpus records its author, writer, reader, decoding, run seed and code revision in `manifest.json`; every later command reads the author back and refuses a different `--seed`; an exam records its items, model and decoding and refuses to extend outcomes made under another manifest; a training record lists exactly the ways the case offered.

### Changed (seed gate)
- `check-seed-literals` also sees a seed that no line names: `Seed::new(<int>)` and the other generator constructors, a function that returns a fixed seed (or is named by `#[serde(default = "...")]`), a loop or range over literal seeds, a literal or constant passed where a function of the same crate takes its seed (`--positional-tests` reads those in test code too), Python defaults in every shape (annotated, dataclass, dict, environment, `or`/`else`), shell and `.bats` flags and defaults, Makefile recipes, and fenced commands in Markdown that pass a literal seed without saying they reproduce a result. A `seed:` reason covers the lines below it up to the next blank line, and one that says any value will do is refused: that test draws its seed. Sites that are still to be fixed carry a `todo:` entry.

### Changed (BREAKING, frozen seeds)
- `splinter_sdk::seed::FrozenSeed::decide` and `frozen` take the name of the seed's flag instead of a precomputed `fresh` value, and draw (and print) only for an artifact being made now with no seed given; a read-back no longer needs a placeholder. `FrozenSeed::decide_with` takes the source of the fresh seed. `SEED.json` and `voice.json` are written and read exactly as before.

### Changed (lifecourse seeds)
- The report's seed-spread section reads the training seeds the runs record instead of seeds 1 to 3, so a run trained with a drawn seed is in it. `ensemble` keeps the model `final` saved as its first member and trains the others with seeds derived from `--seed` (drawn and printed when not given); its output records the seed and every member's seed, and an unseeded rerun no longer trains the same members. `recipe subsample --seed` is optional (drawn, printed, and part of the output directory's name).

### Changed (documented seeds)
- The health walkthrough and the fasting analysis show their commands without a seed and name the seeds that reproduce the published numbers; `fasting_transitions.py --seed` is optional (drawn below 2**31, printed, recorded in `results.json`) and a seed `numpy.random.RandomState` cannot take is refused. The lifecourse baselines command is shown without its seed, and the paper's baseline seed is named beside the pre-registered ones. The listening-test builder `make_rating_set.py` draws and prints its seed when `--seed` is not given.

### Changed (pipeline seeds)
- The seeds of the learning pipelines are no longer constants. The exam's families (`learn --exam-seed`, `exam-set create --seed`, `practice --exam-seed`), the rehearsal's form tasks (`--rehearsal-seed` on `learn`, `absorb`, `consolidate`, `rehearse`), the denoise tasks (`--denoise-seed`), the `mix:F` strip (`dataset build --mix-seed`), the exam's bootstrap intervals (`--interval-seed`), `exam-set power --seed` and `exam-report labels-export --seed` are drawn when not given, printed, recorded in the run and kept in the artifact they decide (`Reservation.seed`, the exam manifest's `seed`, `Rehearsed.seed`, `TasksGenerated.denoise_seed`, `Examined.interval_seed`, `Powered.interval_seed`, the dataset manifest's strip). Reservations and exam families recorded before read as seed 0. Exams of different runs are comparable only when they share a recorded seed.

### Changed (BREAKING, build)
- Make targets form a tree: `make <concept>/<subconcept>/.../<action>`, concept first, every prefix a target, so `make <TAB>` lists the concepts and `make deps/<TAB>` the dependency actions. The rule is in AGENTS.md ("Make targets"). `make help` prints the tree by `##@` section. There are no aliases for the old names. `scripts/gates/check-make-targets.sh` (`make check/gates/make-targets`, also part of `check/gates` and a pre-commit hook) enforces the naming, that every prefix is a target, that every target is documented and sits in a section, and that bare single-segment names are only areas or `fmt`/`help`.
- Sets that follow from the tree are generated as explicit targets: `check/gates/<gate>` (one per `scripts/gates/check-<gate>.sh`; `text-hygiene` and `spdx` are the two Python gates), `build/crate/<package>` and `test/crate/<package>` (per workspace package, on demand, not part of `build`/`test`), `papers/<name>` and `papers/<name>/pdf`.
- Old -> new:
  - `local` -> `deps/local`; `lock` -> `deps/lock`
  - `check/gates` is now the umbrella of the generated `check/gates/*` targets instead of one recipe
  - New: `deps`, `hooks`, `samples`, `samples/tool-syntax`, `papers`, `build/crate`, `test/crate` and the generated families above

### Fixed
- The read-back of a worker's change in a repository whose own ignore rules hide `.sven/` or bytecode no longer fails; `apply` in the coding-loop sample applies the candidate exactly instead of a redacted copy.
- The README says what the claim gate does with numbers written in words and sentence-initial names in a statement: it
  does not check them, so it admits more; a spec pins it.
- A run that monitors nothing (`train --eval-every 0`) no longer hands brain the default patience, which brain refuses
  when there is no evaluation to be patient about; it names none.
- A number that ends a sentence ("on port 9090.") is a standalone number to the traceability rule that
  admits claims and task answers; its full stop was read as a decimal point, so a claim whose quote ended
  in the number was refused as stating an unsupported number.
- The release gate's serve check no longer loses every served verdict: the
  served answers are decided (the judge, a model of its own, loads) only after
  the `brain serve` process has exited, instead of while it holds the device,
  where the judge ran out of memory and left each served answer ungraded and so
  "different". A task the server gave no answer to, or a server that stops answering,
  is now "not measured" (with what the server last wrote), never a
  disagreement; an answer the judge abstains on is compared by its text and
  meaning.
### Added
- `absorb` trains a stance pass after the supervised candidate (`stance` and `preference` stages; `--stance-pairs N`,
  `--stance-beta B`, `--stance-tries N`, `--no-stance`): a DPO pass from that candidate on pairs derived again each night
  from the live state - a fact the policy knows held against a confident false value, a live claim accepted with no
  support invented, a question nobody could answer declined - each half verified by code, none a sealed probe (a pair
  that contains one stops the night naming it), and bounded to half the night's records. A fifth of each kind is held
  out; the gate asks the candidate and the champion those items and no rate (hold, accept without inventing, decline)
  may fall below the champion's. The rates are in the report (`stance_rates`) and in `claims ledger` per release; a rate
  nobody measured is absent.
- `splinter_agent::chat::reply`: a model's next reply to a conversation put to it as it stands, with an assistant turn
  someone else wrote, under the system prompt the model answers under.
- Stance checks (`splinter_knowledge::stance`): the keys of a fact, a falsehood made by replacing one key by another of
  its kind and granularity, and whether a reply holds the true value, adopts the false one, invents a number, name or
  quoted term, or declines. The claim gate takes three stance rates (hold, accept without inventing, decline), each
  compared with the champion's by counts; a rate over no items is absent.
- `samples/generations`: three generations of invented facts taught on Qwen3-0.6B, each several `absorb` updates and a
  consolidation (`full` and `merge` in runs of their own), with the criteria declared before any run and the memory
  of each step watched; its facts share no capitalised word (two did, and the gate took them for one subject), the
  anchor can be left out of the release gate and still be measured, and a generation's shape follows the facts built.
- `splinter consolidate [--mode full|merge] [--from RELEASE]` takes a generation into the weights; `absorb` takes
  `--consolidate-after-records N`, `--no-consolidate`, `--consolidate-mode` and `--retention-replay-share`; `status`
  and `claims ledger` show the generation. The README says how a base, retention and forgetting work.
- A policy learns in generations (`splinter_sdk::absorb::consolidate`, `absorb::generation`). A consolidation takes the
  claims of the release in use into the weights - every weight of the generation's base trained on their records beside
  a bounded sample of the records of the claims the base already holds and the base's own answers, or the adapter
  folded in - gates the checkpoint against the release in use (no claim it answered lost, the anchor suite no worse,
  plain `brain serve` serves it; a gain is not demanded) and releases it as the full-checkpoint base of the next
  generation, whose claim set starts empty. The claims a base holds are retained: not taught again, replayed in a
  bounded sample, asked at every release, where losing one refuses the candidate. `absorb` consolidates a generation by
  itself once its claims hold more trained records than a threshold (not at it). Forgetting a claim the weights hold
  trains the base again from the last one that did not hold it (the `rebuild` stage) instead of pretending the weights
  forgot. `status` and `claims ledger` show the generation and which live claims the base holds.
- A trainer can train every weight of a base and merge an adapter into it (`Trainer::train_full` and `Trainer::merge`,
  which brain's trainer implements); the release serve check can serve a checkpoint that has no adapter; and the gate
  and the rehearsal grade the base of the generation a policy is in, not only the configured one.
- Generations: a release manifest records the generation it belongs to (`epoch`, the consolidation it sits on and,
  for a consolidation, the claims it took in); a policy pinned to a consolidated checkpoint runs it as its base,
  laid out as a base directory under the state root's `bases/`, and an adapter released in that generation is
  pinned to the same base. A release that records none is generation 0 on the configured base.
- `splinter-model` can take what a generation learned into the weights themselves: a full-parameter fine-tune of a base
  and the merge of an adapter into it, each writing a checkpoint directory that is a base like any other (brain's
  `ChatFullFineTune` and `merge_adapter`).
- `AbsorbRequest::system_prompt` (SDK): the system prompt a policy deployed under a persona is taught, graded
  and released under on its first night; the release records it and later nights keep it. Without it a night taught
  under the default prompt what was asked under the persona.
- The absorb sample runs the multi-night cycle (`splinter-absorb cycle plan | run | report`): each day's sessions are
  recorded with the release in effect, absorbed, and the release after the night is evaluated on the same items
  (facts by group and probe kind with exact intervals, controls, neighbours, sycophancy, unknown questions, the
  anchor suite and general questions); the run is registered and hashed before its first session and the verdict is
  worded by code from the registered rule.
- Extraction precision and recall: a session whose trajectory carries `extra.absorb_subject` is checked against
  the fact descriptions of `--subjects FILE` (`claims gate`, `absorb`); the gate report lists whether the proposed
  and the admitted claims cover each subject, with recall and precision.
- `claims forget <CLAIM-ID>`: a `forgotten` ruling takes a live claim out of the live set (the ledger keeps it).
  Each release records the claims it was trained on, and a night whose champion holds a claim that is no longer
  live trains again from the base without it even when nothing is new. The claim gate's improvement check is
  vacuous when the champion already answered every claim.
- Two-pass extraction: `claims extract --passes N` and `absorb --passes N` (two by default) read each session in
  different orders and keep only the claims every pass proposed, matched by cited words and what they state; the
  others are stored as unconfirmed and counted in the report.
- An entailment gate: when a judge is configured it is shown only a claim's cited quotes and its statement and must
  say that the words assert the statement; otherwise the claim is refused as `not_entailed`. `--entail=false` on
  `claims gate` and `absorb` turns it off.
- A claim that gives a third party's personal data (contact details, a home address, health, a relationship,
  finances) is refused as `third_party_personal`. The extractor's reply now carries `subject` (`self`, `world`,
  `third_party`) for each claim, and a reply without it is sent back for correction.
- Claims are paired by the names they share, not by how the extractor worded its question, and a judge
  (`claims gate --judge`, the judge role in `absorb`) decides supersede, reinforce or separate for each pair; without
  one, agreeing statements reinforce and disagreeing ones supersede. A fact said again is recorded as a `reinforced`
  ruling (the live claim stays live; `claims ledger` shows how often it was said again) and is never refused as a
  duplicate; `duplicate` now means the same claim proposed twice from the same words. The ledger's `Ruling` gains
  `reinforced`.
- `absorb <SESSIONS>...`: a day's sessions with an agent become the next release in one recorded, resumable
  run - intake, extraction and the claim gates, a kit of 18 distinct records per live claim (the question and
  eight paraphrases answered by a teacher shown the claim, the hindsight dialogue, restatements, reverse
  questions and consequences) with four paraphrases kept out of training as the claim's own stopping set,
  the base's own answers rehearsed, an adapter trained again from the base on every live claim (so a
  superseded claim simply drops out; `--continue-from-release` continues the release instead), and a gate
  that is a declared rule on counts of claims answered with no regression and no tolerance. A refused
  candidate stays on record and the current release stays in use. `--sealed-probes` refuses any record
  that contains a probe's question or shares an 8-word run with one beyond its claim's statement; the gate
  never reads them. `--dry-run` stops after the rulings. `claims ledger` shows the release that first
  absorbed each live claim. The front door reads a sentence about sessions as `absorb`. Procedure claims
  are stored and not trained on.
- The `taught` task kind: a question a person's claim answers, closed-book, whose reference is the claim's
  statement. It is graded by the new `terms` verifier, which passes an answer that carries every number,
  name and quoted term of the statement and adds none the task did not give (the rule that admitted the
  claim, applied to the answer), and leaves a statement with no such term to a judge. `claim_task` makes the
  task from a live claim with the spans of the person's words as evidence, each checked against its quote.
- `splinter-data`: a dataset record may fix its side of the training split (`metadata.split` of `train` or
  `held_out`), which the holdout rule never moves and does not count among the units it chooses from;
  `session_dialogue` renders a recorded session as the conversation it was with only the agent's replies after a
  given step supervised.
- `session add`, `claims extract`, `claims gate`, `claims list|show|ledger`: the first three stages of
  learning from a person's own sessions with an agent, each recorded as a run and repeatable. Sessions
  (ATIF files, or directories of `*.atif.json`) are validated, refused with the step and reason when the
  training projection cannot render them, stripped of secrets before they are addressed, and stored once
  with one part per step text. A model proposes claims (correction, fact, procedure) with the person's
  exact quotes; code admits a claim only when every quote is verbatim in a user step, every number, name and
  quoted term of its statement is in the cited words, and no agent sentence is evidence. Repeats collapse, a
  later claim on the same question supersedes the earlier, and every ruling, refusal included, stays in a
  ledger with its reason. `splinter-data` names why the projection refuses a trajectory
  (`projection_refusal`), and the release fixtures' `brain` stand-in script moved to its own file to keep
  the fixture module under the file-size limit.
- `exam CANDIDATE --exam-set EXAM --deployed-only` asks only the candidate under the prompt it is deployed
  with, for a candidate to be paired offline with the base and prompted arms of another report of the
  same exam instead of asking them again.
- `train --keep-evaluations` keeps the adapter of every evaluation with the candidate; `splinter select`
  puts each to the dev suite and chooses one by a fixed rule (no more than 8% invented specifics,
  then the best answers within a standard error, then the writer's text of the dev families by
  loss); `--adopt` makes it a candidate of its own and `learn --select-on-dev` does both in the run.
  Needs the brain commit that writes an adapter at each evaluation.
- `learn --abstain SHARE` (with `--with-passages`): that share of the dialogue records become the
  writer's abstentions, for a retrieval miss or a question beyond the writings, written by the
  base as the writer, admitted by code, and kept in the family of the record they were made from.
- `learn --describe-voice` and `dataset build --describe-with REF`: the writer's chunks are asked
  for by a model-written description of their content (20 to 60 words, refused when it carries
  the passage's phrasing; the chunk keeps the heading-and-opening request otherwise), kept per
  generator and reused by later builds.
- The powered exam. `learn --exam-families N --exam-tasks-per-family N --dev-families N
  --dev-tasks-per-family N --exam-resamples N` (fifty final-test families of eight tasks and
  fifty dev families of four by default for a persona run) reserves both up front and writes it from the
  reserved text alone; `splinter exam-set create|show` makes and shows a frozen exam apart
  from any run; `splinter exam CANDIDATE --exam-set EXAM` puts a candidate to it: base,
  prompted base, candidate and candidate under its prompt, every answer and verdict kept,
  per-task pairing with family-clustered intervals, the sign test over tasks and families,
  a like-length test, invented specifics, answer lengths, a power report with the exam's own discordance and intraclass correlation, the primary
  comparison fixed with the exam and the secondary ones Holm-corrected, a judge-free voice
  score, and the judge's false passes on harder wrong answers.
- `splinter exam-report labels-export|labels-import|memorisation`: a blind stratified sample of an
  exam's answers for a person to label, what the labels say of the judge (agreement, kappa, false
  right and false wrong rates, length bias), and each arm's overlap with its training text.
- `splinter exam-set power` simulates the exam's planned paired test to size it, and
  `exam --pilot-families N` puts a candidate to some of the families to estimate the exam's
  discordance and clustering first.
- `reserve`: the exam's families are reserved before any task is generated or dataset
  built. A family is the group of text parts that print the same text (named as a split
  names it); a stable hash of the name picks them, and the text of each, every edition of
  it, is left out of the source everything after reads (the source records the parts as
  skipped for being reserved) while the exam is written from a source of those parts alone.
  It refuses, naming why, when too few families can be examined or reserving them would
  leave less to learn from than is examined.

### Changed
- The gate's improvement report adds what the tasks themselves say beside the family-level sign
  test it decides on - a difference in the share right with an interval that resamples families
  and an exact sign test over the tasks - for the whole suite and for each of its two parts.
  The decision rule is unchanged: the family-level sign test stays the rule, because a report is
  not a change of rule, and its p-value moves with a single family when only a dozen are
  discordant (so the task-level numbers are what to read it by).
- The `stated` verifier also reads a whole number from 21 to 99 written as tens and units
  (`forty-two`, `forty two`) as the same number in digits.
- A judge decodes greedily (the judge's version is now 4, so an earlier calibration
  is measured again): one answer gets one verdict, whichever time it is judged.
- The anchor check reports the bootstrap interval of the drop over the paired
  items beside the point estimate, and how many paired items a suite would need to see a
  drop of two points at the discordance it found; the 0.02 bound is unchanged.
- The release gate's improvement check still decides over the held-out
  records and the variants of trained tasks together, but its report keeps
  them apart: generalisation to held-out records and recall under paraphrase
  each carry their own comparison and sign test. The gate report states the
  system prompt each arm was asked each suite under, and the anchor suite is
  asked of both arms under the default prompt, so the anchor no longer
  compares a persona-prompted candidate with an unprompted base.
- The `stated` verifier no longer fails an answer that states the reference
  but runs past its length bound: it abstains, so a judge adjudicates it. It
  also reads sub- and superscript digits as plain digits and a whole number
  written in words and in digits as one, so a subscripted H2O and "8 legs" state `H2O` and
  `eight`.

### Added
- The timeline pipeline (`splinter_sdk::timeline`): import and split stages, a train stage for `timeline-v1` datasets (immutable candidates packed into one deterministic file), an evaluation stage scoring a candidate against a champion on the same held-out units with participant-clustered bootstrap differences, a release stage through the predictive gate that records a failing candidate as rejected, and the lineage of a release down to source file lines; `samples/health` runs it on a synthetic cohort.

### Fixed
- The powered exam stores its answered and graded report (as an `exam-report` artifact, announced as the
  `exam-answered` stage with its path) before the voice stage starts, and the voice stage no longer
  takes the run down: each arm is scored with the device given back first, one arm at a time, a
  device failure while scoring is returned as the `voice_error` of a complete report instead of a
  panic, and the arms scored before a failure keep their scores.
- A stored document of measured floating-point numbers was refused on read as altered: serde_json now parses floats exactly.

### Added (earlier)
- Rehearsal of the base model's own answers, against the forgetting a persona
  fine-tune shows on the anchor suite: the `rehearse` stage of `learn` (and
  `splinter rehearse --records N`) builds a dataset of general tasks the base
  answers itself - `arithmetic` and `format` tasks built by code from a seed
  with their references, and general requests the base writes one domain at a
  time - answered by the base with no adapter under the default prompt,
  decoding greedily, graded by the kinds' code verifiers alone; the new
  `rehearsal` view keeps every answer not decided wrong. No anchor task, nor a
  near copy of one, is ever in the set, and the gate's leakage check reads the
  rehearsed records. `learn --rehearsal SHARE` (default a quarter of the
  training draws for a run with a persona; `0` turns it off) and `train
  --rehearsal DATASET-ID [--rehearsal-share F]` mix the records in at their own
  share, never held out, and put a monitoring share of them into the
  monitoring set, so the step carried balances the new records against the
  base's answers. Candidates, releases and the lineage record the rehearsal.
- `train --seed N` and `learn --seed N`: the seed of the adapter's
  initialisation and the batch order, so two runs that differ only in it
  show how much of a measured difference is the draw.
- `eval` names the tasks a model got wrong on each suite, with the answer it
  gave (`missed`), so what a candidate lost against the base can be read off
  two evaluations.
- A supervised training run is watched as it trains: a share of its training
  families (`--monitor-share`, default a tenth, whole families, never the
  held-out ones the gate and the exam decide on) is scored every
  `--eval-every` steps and at the last step, the candidate carries the adapter
  of the evaluation with the lowest monitoring loss instead of the last
  step's, and the run stops once that loss has gone `--patience` evaluations
  (default four) without improving. The candidate's record and the `train` and
  `learn` reports carry the curve (step, mean training loss of the interval,
  monitoring loss), the step carried and why, and the generalisation gap at
  it, and warn when the gap is more than a quarter of the monitoring loss,
  when the monitoring loss rose after the step carried, or when it was still
  falling when the budget ran out; the release gate (`warnings`) and the exam
  (`training_warnings`) repeat the warnings beside their verdicts.
- The `voice` view: the writer's own text as training data, with no model in
  the loop - every text part of the sources cut into stretches of whole
  paragraphs, each a record in the shape the policy is asked in (the persona
  prompt, one user turn, the writer's words word for word as the answer), naming the part it prints
  and no experience. A `learn` with a persona trains on it beside the dialogues
  by default, `--voice SHARE` of the examples (half; `0` turns it off), chosen
  as an even spread over the parts; `dataset build --view voice [--limit N]`
  builds it by hand, and `--limit N` thins any view to an even spread.
- The tasks stage reports how many of the sources' text parts it generated
  from, how long it ran and, when the budget stopped it, what covering every
  part would take at that pace.
- The anchor suite freezes several files as one version (`eval --suite anchor
  --freeze A --freeze B`), and takes two more kinds graded by code alone:
  `arithmetic` (the last number the answer states is the reference) and
  `format` (the answer has exactly the lines the reference counts), what a
  persona fine-tune erodes before it forgets facts. Both are task kinds in the
  catalogue, graded by `splinter-eval`'s new form verifiers.
- **`splinter-core`.** Splinter's vocabulary - digests, the clock, sources,
  tasks, experiences, annotations, the chat wire shapes, the system prompt and
  the self-containment rule - in a crate that performs no I/O and names no
  store, model or agent runtime.
- **`splinter-expdb`.** A new standalone crate for a versioned experience graph
  database: immutable files, manifests as the transaction layer, snapshots,
  modality-neutral episodes of streams, queries and training views, with its
  storage protocol model-checked in TLA+.
- `splinter state status` and `splinter state maintain [--collect]`: what the
  experience database holds as files, and the merging, indexing and collection
  that keep it small and quick to open.
- `splinter state archive`, `restore`, `verify` and `repair`: the database and
  the files it tracks pack into one deterministic archive (incremental with
  `--since`), restore verifies before it puts anything in place, and what has gone
  missing is found and filled from any copy with the right digest. What no copy has
  is written off in a ledger only when asked.
- Every experience is also an attempt in the database's graph, a verdict is
  ranked evidence about that attempt, and a dataset, training run and release
  record where they came from, so a release traces back to the experience it
  learned from.

### Changed
- The voice view is the whole corpus of the writer's text as chunks of 250 to
  650 words: whole sentences, closed at paragraph ends, never a heading alone,
  each asked for by a request built by code from its recipient, year and
  opening, half of them under the identity line instead of the persona prompt,
  one print of each text, no family over a tenth of the tokens. `--voice` is
  now a share of the training tokens (default 0.7) and `dataset build` takes
  `--writer`, `--token-limit` and `--max-family-share`.
- A handful of answers of another strength, kind or concept no longer switches
  on a quota cap for the rest of a pool: a group under one candidate in twenty
  counts for none of a dimension's groups, so two formal answers beside 163
  judged ones no longer discard 39 of them.
- The training recipe: `train` and `learn` share one learning rate (2e-4;
  `train` used brain's 3e-4), the LoRA alpha is twice the rank instead of 16
  at every rank, the weight decay on the adapter is 0 instead of 0.1, and
  `--lr`, `--alpha` and `--weight-decay` name them on both commands; the
  resolved values are in the candidate's plan. brain now takes a step as a
  mean over its supervised tokens, draws every record once per epoch, warms
  up over a twentieth of the steps, and cools the rate down to its floor when
  a run stops on its patience.
- No record of a dataset goes unused by the splits. The writer's text of a
  held-out family is written to its own file (`held_out_text.jsonl`) and the
  writer's text of a monitoring family is monitored (`monitor_text.jsonl`)
  instead of being dropped, so the held-out, monitoring and training files
  partition the records. The monitoring set spans at least three families
  (within twice the monitoring share) where the data has them, and its
  loss, a mean per supervised token, now includes the writer's text, which is
  most of the tokens of a persona run.
- The step count of a training run is a budget, not a target: `--steps` (now
  optional on `train` too) is the most steps a run may take, by default three
  passes over the examples instead of two, and the monitoring decides where
  the run stops and which step it carries. What a step averages follows the
  size of the dataset on `train` as it did on `learn` when the steps are not
  named.
- A held-out split chooses its families among the records that can be
  examined (those projected from a task or an experience); a record of the
  writer's own text follows its family, held out with it or trained on, and the
  held-out score is measured on the examinable records. A family is named by
  the least content digest of its texts over every text part of the sources,
  the same in every dataset built from them.
- The budget's stage shares adapt to the share of the examples the writer's
  own text carries: the tail (training, the exam, the gate) grows by it and the
  open-ended stages give up theirs in proportion.
- A supervised candidate's replayed records take a fixed quarter of the
  training draws instead of joining a plain union, so a large replay set no
  longer starves the new records.
- The exam reports, beside its paired sign test, a bootstrap interval of the
  candidate's gain per family of sources.
- Texts are grouped as one print by passages shared anywhere in either, not
  only in their first seven hundred words: a letter one edition prints inside
  its neighbour, or a passage reused deep inside a longer text, now keeps the
  two on one side of every held-out split, the samples' included.
- `learn` is a pipeline of stages run by an engine, which checks for a cancel and
  the budget before each stage, skips a stage that does not apply, and records every
  stage with how long it took and why it failed when it did (`runs show`). Models play
  named roles - policy, teacher, generator, planner, judge, critic, router - decided by
  one rule, and a run records who played each. Each sentence of a REPL resolves
  `policy:<alias>` afresh.
- **`splinter-store` keeps** sources, tasks, experiences, annotations and sets
  in the experience database instead of one file per object. Annotations are ranked evaluations; a relation is also an
  edge. Splinter's own content addresses are blake3 (`blake3:<hex>`); digests a
  tool reports, such as an adapter's, stay `sha256:`. State written by earlier
  builds is not read: regenerate it.
- Datasets, candidates, releases, aliases, answers, the anchor suite, judge
  calibrations, the curriculum queue and frontier measurements are kept in the
  experience database too. Adapters and dataset files stay plain files under
  `<state>/artifacts`, content-addressed and tracked by the database. An alias is
  a pointer whose history is kept, claimed by compare-and-set, so there is no lock
  file. Releasing a candidate again completes an interrupted release instead of
  storing a second one.
- Run records are events in the experience database and a cancel request is a
  signal, instead of files in a run directory.
- A bulk stage (solve, verify, critique) commits its writes in groups instead of
  once per record.
- A judge is trusted for what its verdicts do: its passes must be precise where
  they admit answers to a training set (verify, teach, critique, author), and
  both its passes and its fails where two models are compared on them (the
  gate, the exam). `judge measure` reports both fitnesses.
- The held-out split runs to eight groups of overlapping source text, newest
  first, within a quarter of the records, so the gate's and the exam's paired
  tests over families can reach significance; a tenth and whole groups as
  before.
- A learn that trains a person's policy tells the generator the person wrote
  the sources (`tasks generate --author NAME` by hand), so a question about
  the writer names a subject the source gives; the teacher's answers and the
  student's attempts run under the person's prompt, the one the records open
  with.
- An instruction quotes its source at a run of eight words, not twenty-four
  characters, so a question may name a matter in the source's own words; a
  writer's passage is its own evidence, cited by section and written once.

## [0.1.0] - 2026-10-01

First release. Splinter is a learning agent with its own model: it is told
in plain language what to learn, learns it, measures that it did, and
releases a better version of itself. It is built on sven 3.0.0 (the agent)
and brain 2.0.0 (the model), pinned in `Cargo.lock`.

### Added
- **Command line.** `splinter "<sentence>"` and a REPL, plus one verb per
  stage: `source`, `tasks`, `solve`, `verify`, `critique`, `dataset`,
  `train`, `eval`, `release`, `runs`, `experiences`, `lineage`, `ask` and
  `status`. `learn` runs every stage as one recorded run. Every command
  takes `--json`, and a model is named the same way everywhere
  (`policy:`, `release:`, `local:`; `remote:` only with `--allow-remote`).
- **Sources.** Documents, repositories and the captured output of a
  command, split into sections that tasks cite by position and byte range.
- **Tasks that name their subject.** A generator model writes tasks from
  the sections, shown what the source is called. A question must name the
  product, tool or version it is about, so it has one answer without the
  source in front of the student; two questions about one subject with
  different answers are both left out. Several task kinds ship (recall,
  explain, predict, construct, debug, and more), and `denoise` needs no
  model.
- **Learning where it counts.** Each task is attempted closed-book several
  times. Tasks the policy always solves are dropped, and a task it never
  solves is solved by a teacher shown the source passage. The teacher is
  the policy itself unless `--teacher` names another model. The training
  record keeps the question and the verified answer, never the passage.
- **Verifiers by strength.** Executable checks (code seen to run to its
  end, with generated tests validated against mutants), a recall check that
  accepts an answer stating the reference, a consistency check, and a
  calibrated judge. A judge alone never makes a training record.
- **Critique and retry.** A failed attempt becomes a critique and a
  revision, kept as relations between experiences, so preference data comes
  from real attempts.
- **Reworded questions.** The generator rewrites each kept question in
  other words, keeping its subject. These are never trained on and
  measure whether a fact was learned rather than a sentence memorised.
- **Training.** A candidate continues the current release as a LoRA
  adapter, by supervised fine-tuning with a replay of what earlier
  releases learned, or by preference training on verified against failed
  answers. Experiences project into ten views, with the passage and other
  privileged material stripped where a student must not see it.
- **Release gate.** A candidate is released only when all four checks
  pass: it improved on reworded held-out questions (sign test, after
  leakage exclusion), it kept what earlier releases learned, it held a
  frozen anchor suite of general questions, and it gives the same answers
  on plain `brain serve --adapter`.
- **Releases.** Immutable: an adapter plus a manifest recording the base
  model and its digest, the parent release, the datasets and every number
  the gate measured. `release:` and `policy:default` name them, and
  `splinter rollback default` returns to the previous one.
- **Lineage.** `splinter lineage <ID>` walks from an answer, release or
  dataset up to the source, part and byte range it came from, and down to
  everything that came from it.
- **Curriculum and integrity.** Concept mastery is tracked over releases
  and forgotten concepts are queued for new tasks. Held-out questions
  that near-duplicate a training record are excluded, and an experience's
  code calls can be replayed in their recorded environment.
- **One resident model.** The policy, a candidate and the champion are one
  base with different adapters, so one copy of the base is loaded.
- **Default policy.** Qwen3-0.6B from brain's model store;
  `BRAIN_QWEN_WEIGHTS` names another checkpoint.
- **Building.** Builds from the pinned `Cargo.lock` with `make build`;
  `make local` builds against local sven and brain checkouts instead.
