<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Datasets reference

A dataset is training data projected from attempts, stored with a manifest that names where every
record came from. A recipe makes datasets with the `dataset.*` operations below, a `model.train`
stage reads them, and `dataset export` copies one with its manifest into a directory. The guide to
using them is [Build datasets and train a candidate](../guides/training.md); the standard workflow `knowledge.datasets@1` makes the supervised, continued-pretraining, preference and policy-gradient datasets of a corpus and the exports of the first two in one run ([Learn from documents](../guides/documents.md)).

## Operations

| Operation | Makes |
|---|---|
| `dataset.project` | Training records projected from the `attempts` of an attempt stage, for one objective. |
| `dataset.text` | A continued-pretraining dataset from the documents of an input or of a stage's product, each text cut to fit a block. |
| `dataset.sessions` | A supervised dataset of the agent's good actions in a developer's recorded sven sessions, one side of them. |
| `dataset.export` | A dataset as `messages-jsonl`, `alpaca`, `sharegpt` and `text-jsonl` files with a manifest and a card. It makes files, not a dataset. |
| `dataset.import` | A dataset from training records made elsewhere. |
| `dataset.extend` | A dataset that admits new records of an existing one only as new solutions of their task. |
| `dataset.rlvr` | The tasks a reinforcement learner can learn from, selected by their measured pass rate. It makes a task collection, not a dataset. |

### dataset.project

`dataset.project` takes the `attempts` of an `attempt.collect` or `answer.collect` stage (and, optionally,
`answers`) and writes a dataset. An `sft` dataset may also take `tasks`, a `tasks.pin` stage's tasks: only
trials of those tasks are admitted, every other trial is excluded as `not_in_tasks` and the waterfall gains an
`in_tasks` step. With a `tasks.pin` `holdout` (see [the tasks reference](tasks.md)) it keeps every trial of the
held-out tasks out of a dataset built from attempts that cover all of them. Its parameters:

- `target` (required): the model role the records are for.
- `seed` (required): the seed of the validation split and of any draw the projection makes.
- `objective`: `sft` (the default), `preference`, `feedback`, `policy-gradient`, `distill` or `retrieval`.
  The objective decides the record format and the training regime a `model.train` stage applies to it.
- `admission` and `projection`: an `sft` dataset's only. `admission: verified-success` (the only value)
  admits a trial that was counted and passed at full credit with no veto; every other trial is excluded as
  `not_a_success:<status>`. `projection: native-sft` (the default) writes the conversation exactly as the
  agent's model was sent it, from the requests it recorded; `portable-sft` rebuilds it from the trajectory
  for an agent whose model calls were not recorded, and is required for attempts that run a harness. Another
  objective is projected by its own view, and the stage is refused if it names another projection or admission.
- `preference.pairs_per_task`: for `preference` only, the most pairs one task of one policy gives, drawn by
  the seed when it has more; every pair when unset.
- `min_strength`: for the `answers` of `answer.collect` stages, the weakest verdict a record may rest on.
  `formal` (the default) admits what code decided and never a judge's opinion; `judged` also admits a pass of
  a calibrated judge (an `answer.collect` stage's `judge`), and such a record names its calibration in
  `metadata.trial.calibration` and in its line of `supervision.jsonl`. It is refused where no answers are bound.
  Whatever its value, a teacher's solve (an `answer.collect` stage's `role: teacher`, shown the evidence) enters
  an `sft` dataset only, shown the student the instruction alone, and is excluded as `teacher_solve` from every
  other objective. So is an attempt of the student itself that was shown the evidence (`open_book: true`, recorded
  in the experience's provenance), excluded as `open_book`: the policy would not have acted so on the instruction
  alone.
- `allow_empty`: a projection that leaves no record is an empty dataset instead of a failure (default false). A
  `model.train` stage that rehearses an empty dataset trains without it and its report says `replay: none`.
- `reviews`: an `sft` dataset's only: a review file of the task repository (`reviews/decisions.jsonl`, as
  `splinter derive exclude` and the workbench write it), pinned into the run. A trial whose last approval or rejection
  there is a rejection naming its trace's digest is excluded as `rejected_in_review`, the reviewer's note as the
  detail; a later approval admits it again. A decision added to the file is a changed input: the dataset is computed
  again on the next run of the recipe. The file must exist when the recipe is resolved.
- `annotations`: an `sft` dataset's only: the project's annotation file (`annotations/messages.jsonl`, as
  `splinter trajectories` and the workbench write it), pinned into the run like `reviews`. A trial whose trace it
  committed as a derived trajectory (see [Trajectory refinement](#trajectory-refinement)) is projected with that
  trajectory's dispositions and edits, through the same projection as every other record; an annotation added
  later is a changed input, so the dataset is computed again and the earlier one is left as it was. A refused
  refinement is excluded as `refinement_refused`, a structurally unsound one as `invalid_refinement` (each problem
  in the detail), and a derived trajectory that cannot be read or is not the trial's as `derived_unreadable`. The
  manifest records the file's digest (`annotations`), and each refined record's line of `supervision.jsonl` names
  its derived trajectory (`derived`), the annotation revision it was made from (`revision`) and its evidence class
  (`evidence`).
- `admit`: an `sft` dataset's only: the evidence classes a record may have, of `original`, `verified-derived` and
  `unverified-synthetic`; `[original, verified-derived]` when unset. A record of another class is excluded as
  `not_admitted:CLASS`. `invalid` cannot be admitted. A trial that did not pass is admitted only as
  `verified-derived`: its refinement changed what ran, and a replay of it passed the task's verifier.
- `max_block`: the longest record in the target's tokens; a longer one is excluded and listed.
- `thinking`: train the target to reason before it answers; off means no-think mode.
- `validation`: `{group_by, percent}` holds out whole groups for validation, so that no group is in both files.
  `group_by` is `task` (the default) or `task_family`; `percent` is required and has no default, and 100 is
  refused. Without `validation` nothing is held out.
- `continued`: an `sft` dataset's only: how a continued attempt (a fork correction) is written. `context` (the
  default) keeps the failed attempt's kept steps as context, the loss on what followed; `counterfactual` leaves them
  out, so the record is the request and what should have happened, and needs the `solved_alone` input: the attempts
  that ran each task's later steps on their own, without a verified pass of which a task is excluded
  (`not_solved_alone`). The turn the continuation added is left out either way.
- `supervise`: an `sft` dataset's only: which actions of a record are supervised. `all` (the default)
  supervises every action of the agent. `productive` keeps an action whose tool calls were all answered with
  an error in the record as context (`train: false`), so the target is not taught the failed attempt but still
  sees it; the action that recovers after an error, any action with a call that succeeded, and the final answer
  stay supervised. A record left supervising nothing is excluded as `nothing_supervised`. Whether a result was
  an error is read from the requests the model was sent (the agent marks an error result) against the tool's
  own output in the trajectory, so `productive` needs `projection: native-sft`. The report counts the actions
  kept as context.
- `per_task` and `prefer`: an `sft` dataset's only. `per_task: N` keeps at most N admitted trials of each task
  (after admission, projection and `max_block`); the others are excluded as `per_task_limit`, each with how many
  actions it took. `prefer: fewest-actions` (the default) keeps the trials that took the fewest actions, ties drawn
  by the seed; `prefer: random` draws them by the seed. A trial's draw depends only on the seed and the trial, so
  the same seed keeps the same trials. `prefer` without `per_task`, and `per_task: 0`, are refused.
- `control: shuffled-requests`: an `sft` dataset's only, a negative control. Each record's task request (its
  first user message: the task's instruction with its starting files) is replaced by the request of another
  admitted task, by a derangement of the tasks drawn by the seed: no record keeps its own task's request, every
  record of one task gets the same other task's, and everything else (the system prompt, every action and result,
  the supervision, the task the record is grouped and split by) is the record's own. It needs at least two tasks.
  The manifest says `control: shuffled-requests` and `supervision.jsonl` names the task each record's request is
  from (`request_of`). A dataset made this way keeps the tool-use format and the actions but not the mapping from
  a request to the actions that answer it, so a model that gains as much from it as from the real records gained
  from the format, not from the content.

- `sessions`: a `policy-gradient` dataset's only: how an attempt's agent session is written. `per-call` (the
  default) writes one record per action, each in the context its request was sent. `merged` writes each
  append-only segment of the session as one record, every action supervised in place with the ids it sampled: a
  segment is a run of actions each of whose prompt ids are the previous prompt's, its sampled answer's and the
  turns between, under one tokenizer and tool list. A compaction or a changed system prompt or tool list starts a
  segment, as does an action that would take the segment past `max_block`; every segment's record carries the
  attempt's one reward. The shared context is forwarded once per segment, and trained with answers packed the
  gradient equals the per-action records' under `loss_agg: token-sum` (`seq-mean` weighs records alike). A
  session with an action that carries no exact sampled tokens is written one record per action, counted as
  `untraced` (`mixed_sampler` when an online rollout's calls were drawn under several samplers); a session none
  of whose actions recorded sampled tokens is packed as text. The manifest's `sessions` holds the counts and the
  ids the merged records forward against their per-call records', and `report.md` states them.

A stage that projects a non-`sft` dataset is refused when a source attempt stage is hinted, continued or runs
a harness: such a dataset is projected only from attempts made as the target will be asked.

The product holds `train.jsonl` and `validation.jsonl`, `accepted.jsonl` and `excluded.jsonl` (one line per
trial, with the reason for each exclusion), and the manifest. An `sft` dataset also holds `supervision.jsonl` (each record's
trial, split and supervised messages, and for each supervised message the id of the step of the trial's trace it
renders, `supervised_steps`: the agent step that made the same calls, or the last that said the same answer and made
none; `null` where none did) and `composition.json`, which the manifest names (`composition`) and
`report.md` shows: the records (train and validation), the distinct trials and tasks they are of, the distinct
action sequences (each record's supervised tool calls in order, by tool name and arguments with sorted keys and no
spacing), the supervised and the masked (`train: false`) assistant messages, the characters of the supervised
messages (text, reasoning and each call's name and arguments; tokens are the trainer's to count), the actions
`supervise: productive` kept as context, and the `supervise`, `per_task` and `control` it was built with. Two
arms built from one set of attempts are compared by it before either is trained. Chat records are written as `generic-messages-v2`.
Every record's `metadata.trial` names the pass, slot, agent and model that made its trial, and what the target was
produced with that the record leaves out (`withheld`), so that a hint is never supervised silently.

By objective:

- `sft`: one chat record for each admitted trial, every action of the agent supervised.
- `preference`: pairs of a verified pass preferred over a verified fail of one task, as `generic-preference-v1`
  (the shared prompt, the chosen and the rejected continuation).
- `feedback`: one judged completion for each verified attempt, `desirable` when it passed, as
  `generic-feedback-v1`; the manifest records the class weights a `model.train` stage sends.
- `policy-gradient`: every action of every graded attempt, each record carrying the attempt's `reward`, its
  `group` (the attempts at one task by one policy) and its `rollout`. The trainer computes the advantage from
  the group's rewards.
- `distill`: the attempt's own conversation plus a `teacher_context`, turns that only the teacher sees, built
  from what the verifier recorded. An attempt with nothing of that to show is excluded as
  `no_privileged_context`. See [Build datasets and train a candidate](../guides/training.md).
- `retrieval`: records for a retrieval model.

### dataset.text

`dataset.text` reads the documents of its `documents` input, any `files` product: a directory, a directory bound at
invocation (`--input documents=DIR`), a prepared corpus or one side of a split one (see the learning factory
guide). All of them are read by the one document reader, so a plain tree and a prepared corpus are read alike. Each
document's text becomes records: raw-text records, `{"text": ..., "metadata": {...}}`, with no turn around them. A
text that two documents share is trained on once (`duplicate`); a file that is not text or is empty is left out and
counted. The dataset's objective is `cpt`, and `dataset.json` says `record_kind: text`. Parameters:

- `target` (required) and `seed` (required).
- `validation: {percent}` holds whole groups out, drawn by the seed: the duplicate family of a prepared corpus's
  documents (two editions of one text are never on both sides), else the document.
- `max_block`: the longest record in the target's tokens. A document longer than that is several records, each
  within the block, that joined are the document: every byte is in exactly one of them. A cut falls where a section
  ends (a heading of Markdown, a blank line of plain text), when a section is longer than the block at the end of a
  paragraph, then of a sentence, and only then between characters. A text within the headroom of the block may be
  cut as well. With a trainer the target's own tokenizer counts: the tokens a record takes beyond its text are
  measured on a record of one character, the tokens a byte takes are the highest rate among the records that are
  too long, a cut keeps 5% of the room back, and a record the target still counts past the block is left out and
  listed as `longer_than_max_block`. With no trainer nothing can be measured, so a token is taken to be at most two
  bytes of text and a record's frame one token (the separator the trainer ends a text with). `dataset.json` states
  which in `block.counted_by`.

`dataset.json` holds the combined terms of the documents the records came from as `terms`.

**What is trained.** A record is brain's raw-text record. The trainer encodes the text as it encodes a document of
pretraining and ends it with the separator token (`<|endoftext|>`), and every token of both is supervised: the loss is
the next-token loss over the whole text. No chat template is read and no user or assistant turn is made up, so a
target whose template refuses a conversation without a user turn trains on text all the same. A record is one
example and is never cut by the trainer, so it has to fit the training row: `max_block` keeps it within. The dataset
trains under `model.train`'s `lora` method, by the supervised regime; it is not brain's `pretrain` job, which trains
every weight. A brain that predates raw-text records refuses the dataset when it is first measured, saying that it
does not read them (its `check_dataset` offers no `text` kind in `GET /v1/capabilities`); `splinter dataset check`
shows what the trainer reads before a device is claimed.

### dataset.sessions

`dataset.sessions` reads every `*.json` of its `sessions` input (sven's session store, or a copy of it, bound with
`--input sessions=DIR`) as a recorded session, validated as `session add` validates one; a file that is not a
session is left out and counted as `not_a_session`. A session is put on a side by its project and start, exactly as
`experiences ingest-sessions` puts it (see Learn from your own agent sessions), and only the stage's `side` is read:
the others are counted as `other_side`. Each stretch between compactions is an experience of an observed task whose
instruction is its first user turn; its agent steps are labelled (a failed tool call, or a step the person's next
words correct, is bad), and the `sft-step` view makes one record per good action: the conversation the person had up
to it, that action alone supervised, a bad action left as context. The objective is `sft` and the admission
`observed`. A side is held out by choosing the side, not by a share of it: the stage's side is `train.jsonl`, and the
side `validation` names is `validation.jsonl`, so a `model.train` on the dataset reports the base's and the
candidate's loss on the agent's actions in sessions it never learned from.

A record is written under what the model was shown. sven's trace of a session holds neither the system prompt nor the
tools the model was offered; its request log does. When `NAME.requests.jsonl` (what `sven --record-requests` writes) lies
beside `NAME.json`, the system prompt and the tools of its first request are the session's: every record of it opens
with that prompt and carries those tools. Without a log a record opens with the default chat prompt and carries the
tools the trace names, which is not the context an agent is later used in, and what is learned from it does not show
there. A log that cannot be read leaves its session out as `request_log_unreadable`. Parameters:

- `target`, `side` (`train`, `development` or `exam`) and `seed` (the seed of the project hash) are required.
- `validation`: the side whose records are `validation.jsonl` (another side than `side`); none when unset.
- `validation_records`: the most validation records kept, a sample drawn by `seed` in their original order; every one
  when unset. Scoring a long development window costs a training run its base and candidate evaluations.
- `control: shuffled_targets`: the negative control. Every training record's supervised turn is moved into another
  record (a cycle drawn by `seed`, so none stays in its own conversation) and the turns after it are dropped; the
  validation records stay real. The same actions are learned, none where it was taken, so what training on the real
  records gains over the control on the validation records is what the conversations taught, not the actions' form.
- `redact: true`: the secrets recognised in the sessions are removed before anything is made of them, as `session add`
  removes them (private key blocks, values assigned to secret names, tokens known by their shape). It is off unless
  asked for: the filter recognises shapes, so ordinary words have one too ("the password is the name reversed" loses
  "the"), and a session is otherwise learned as it was said. Turn it on for sessions that may hold a credential; a
  `sessions.corrections` stage over the same sessions takes the same parameter.
- `corrections: counterfactual`: the dataset holds only the corrections that worked, each written as what should have
  happened: what came before the request as context (never supervised), the request, and what the agent did once
  corrected, with neither the attempt the person refused nor their correction. Nobody verified a session, so a
  correction worked when the agent acted after it, none of those tool calls failed, and the person did not correct
  again; corrections that follow one another answer one request, and only the last is written. A session with no such
  correction is counted as `no_correction_that_worked`, and the admission is `observed-correction`. A correction
  written as it happened, in the conversation that holds it, teaches the corrected behaviour only with the correction
  in view; this form teaches it unasked. Each correction is one record supervising every action that followed it,
  not one record an action: learned apart, the first action is taken without the ones that finish the work.
- `reasons` (an input, optional, with `corrections: counterfactual`): the reasons written for the corrections whose
  answer acted on something the agent saw. A person's correction often says when a rule applies; the conversation that
  should have happened leaves the correction out, so its record shows which action followed what the agent saw and never
  why, and a learner shown a few such records learns the actions without their condition. `sessions.corrections` gives
  each step to explain as an item of its own (`correction.md`: the request, what the person said, and the agent's steps
  up to that one with the results it had seen; a step to explain is a tool call of the answer that follows a result of
  the answer), so the writer answers one question and names no step;
  an `agent` stage over it with `std:prompts/reasons@1.md` and `std:schemas/reasons@1.json` writes what
  the agent saw that decides the step (`seen`) and the rule that then applies (`rule`); and `dataset.sessions` given that
  stage's product says the two in one form before the action ("I see SEEN, so RULE."), supervised with it. The form is
  fixed because reasons worded differently teach the wording: a learner shown a few names what it sees correctly and
  then finishes the sentence with another rule's words. A reason is refused, and its action left as it happened, when
  what it says was seen is in no result before the step word for word, or the request already said it
  (`reason_names_nothing_seen`), when its rule is empty (`reason_empty`), leans on the person or on having been told
  (`reason_names_the_correction`) or holds an argument of its action word for word (`reason_repeats_the_action`), when
  the sentence is longer than 60 words (`reason_too_long`) or it names a step that has none
  (`reason_not_a_decided_step`). The input takes several products, each one reading of the corrections by a writer
  (`reasons: [$stages.reasons.output, $stages.again.output]`): an action takes the first reason given for it that is
  not refused, so a writer asked again supplies what an earlier reading got wrong, and only an action left without a
  reason is listed among the exclusions, by its last refusal. What was seen is checked against the session;
  whether the rule is the true one is not decided, so the candidate trained on it is measured like any other.

  ```yaml
  - { id: corrected, uses: sessions.corrections, inputs: { sessions: $inputs.sessions } }
  - id: reasons
    uses: agent
    foreach: $stages.corrected.corrections
    inputs: { input: $item }
    with: { instruction: "std:prompts/reasons@1.md", output_schema: "std:schemas/reasons@1.json", model: student }
  - id: records
    uses: dataset.sessions
    inputs: { sessions: $inputs.sessions, reasons: $stages.reasons.output }
    with: { target: student, side: train, seed: 1, corrections: counterfactual }
  ```
- `development_percent`, `exam_percent`, `development_from` and `exam_from` place the sessions on their sides; give
  every stage of a recipe the same values, so that its sides are one partition.
- `max_block`: the longest record in the target's tokens. A longer conversation is cut into windows that each keep
  the instruction and end on a whole turn, a call kept with the results that answer it. With a trainer the target's
  tokenizer counts a sample (the first 32 records within four blocks), the highest tokens a byte of them takes sizes the cut with 5% of the room
  kept back, a window still over the block is left out as `longer_than_max_block`, and one the trainer refuses (a turn
  its chat template cannot render) as `trainer_refused` with the trainer's reason; with none a token is taken to be
  two bytes of the record's line. `dataset.json` states which in `block.counted_by`.

### dataset.export

`dataset.export` takes the `dataset` of a `dataset.project`, `dataset.text`, `dataset.import` or `dataset.extend`
stage and writes it in formats other readers load. Its one parameter is `formats`: any of `messages-jsonl`, `alpaca`,
`sharegpt` and `text-jsonl`, all four when unset. For each it writes `FORMAT/train.jsonl` and `FORMAT/validation.jsonl`, and
beside them `export.json` and `README.md`.

| Format | A line | Holds |
|---|---|---|
| `messages-jsonl` | `{"messages": [{"role", "content"}], "tools": [...]}` as OpenAI's chat fine-tuning reads it | every conversation, tool calls and tool results included; an assistant turn the record does not train on has `weight: 0` and a trained one `weight: 1` (written only when some assistant turn is not trained) |
| `alpaca` | `{"instruction", "input", "output", "system"}` | one request answered by the one trained assistant turn, after an optional system turn |
| `sharegpt` | `{"conversations": [{"from", "value"}]}` with `system`, `human` and `gpt` | a conversation with a user turn and no tools whose every assistant turn is trained |
| `text-jsonl` | `{"text"}` | a raw text, which is what a continued-pretraining dataset holds, and nothing else |

Only trained assistant turns are outputs; untrained turns stay context. A record a format cannot hold is not
written changed into something else: it is counted in that format's `left_out` in `export.json` under its reason
(`tools`, `several_supervised_turns`, `unsupervised_assistant_turn`, `no_user_turn`, `extra_turns`, `images`,
`rewarded_attempt`, `supervised_context`, `no_supervised_turn`, `not_a_conversation` or `not_raw_text`). A
continued-pretraining record is a text, not a conversation: `text-jsonl` holds it and the three conversation formats
leave it out as `not_a_conversation`, counted; a conversation is left out of `text-jsonl` as `not_raw_text`. The stage
fails when no format holds any record.

Only the conversation (or the text) of a dataset line is read: its metadata, sampled tokens and the context only a teacher was shown
are never in an export.

`export.json` holds, per format, the lines written (by split), the records left out by reason and the digest of each
file; the digest of the dataset product the lines were made from; the digests of the source content under the
records; the records by how they are verified (`judged`: a calibrated judge's verdict, `formal`: a verifier's,
`supplied`: no verdict was made here); and the terms the data came under, which are the combination of the terms of
what it was made from (the most restrictive of each axis, a part that states none counting as unknown). The terms are
absent when no part stated any, which a reader takes as unknown. It is named `export.json` because the product's own
`manifest.json` is the run's record of its files. `README.md` is the dataset's card: what it holds, its terms and how
it was produced.

An export is never a training input: its product is files, and `model.train` takes a dataset.

### dataset.import and dataset.extend

`dataset.import` takes training records made elsewhere, a directory of the repository or the `files` product of a stage above (`target`, `max_block`, `thinking`); a longer record is
excluded and listed, and a record that carries reasoning is refused unless `thinking` is on.

`dataset.extend` admits the records of a new dataset into a base dataset only as new solutions of their task.
Parameters: `target` and `holdout_seed` (required), `per_task` (the most records a task has in the result,
default 4), `ignore_call_arguments` (argument names left out when two solutions' tool calls are compared),
`task_prefixes` (prefixes taken off a record's task id so that datasets written in different ways compare
tasks by one key) and `holdout_percent` (the share of new tasks held out as whole tasks, default 10).

### dataset.rlvr

`dataset.rlvr` keeps the tasks a reinforcement learner can learn from, since a task that the policy always
solves or never solves gives each of its groups the same reward and so no gradient. A task is kept when its
counted attempts number at least `min_attempts` (default 2) and its pass rate is above 0 and below 1, or within
`[min_pass_rate, max_pass_rate]` when either is given. Its product holds each kept task's folder and `rlvr.json`,
every attempted task's counts, pass rate and whether it was kept.

## Trajectory refinement

A person refines a recorded trajectory message by message; the recorded trajectory and its run are never
changed. `splinter trajectories` and the workbench do it through `splinter_sdk::trajectories`.

- **Messages.** Every message (ATIF step) of a trial's trajectory is named `DIGEST#STEP`: its trace's digest
  and its step id, the same on every read (`query trial` shows it as `message_id`).
- **Dispositions.** Each one is an append-only `splinter.annotation/v1` event in the project's
  `annotations/messages.jsonl`, naming one or more messages, a reason and an author. A later disposition of a
  message supersedes an earlier one, which stays in the file; `restore` returns a message to the projection's
  own decision. A note is free text about messages.

  | Disposition | Training context | Training loss |
  |---|---|---|
  | `supervise` | included | included |
  | `context-only` | included | excluded |
  | `omit` | excluded | excluded |

  Supervision applies only to an agent's action (an assistant message without images); omission only to an
  agent's action, which takes the results of its calls with it. The instruction and the system prompt are the
  record's context: supervising or omitting them is refused with the reason, as is a disposition of an agent step
  that says and calls nothing (it records results of earlier calls, decided with the call).
- **Derived trajectories.** Committing a trajectory's effective dispositions, with messages replaced or added,
  makes a derived trajectory: an immutable object `trajectories/HEX.json` (`splinter.derived-trajectory/v1`, HEX
  its content identifier) naming the trial, its trace and the annotation revision (the digest of the trace's
  disposition and note events) it was made from, the refinement, and the derived trajectory in ATIF. A `commit`
  event names it; a dataset reads the latest commit of each trace.
- **Structural validation.** A refined record keeps the system turn first, the request before any action, every
  tool result answering a call of the action before it, every call answered before the next turn (the record's
  last message may end on calls), call ids unique, and every tool it calls declared, with at least one
  supervised message and only assistant messages supervised. An unsound record is refused with each problem.
- **Causal validation.** An omitted, replaced or written action can change the environment the kept actions
  ran in. What is detected: an omitted or replaced call that is not read-only (by its tool's name, or by a
  shell command that runs anything but a reading program or redirects output); a later kept action naming a
  path the changed action may have written; a later kept action naming the exit status, or quoting a line of
  20 or more characters of the output, of a changed action; any written action. What is not: effects the
  arguments do not name (a file a program chooses, environment variables, processes, services, packages), a
  dependence that names neither path nor output, and use of an omitted read that is not repeated. Any finding
  requires a replay.
- **Evidence classes.** `original`: nothing refined, or only what supervises the record and changes no
  environment history the check detects; `verified-derived`: a refinement that needs a replay, replayed and
  passed by the task's verifier; `unverified-synthetic`: one that needs a replay and has none that passed;
  `invalid`: structurally unsound.
- **Replay.** A replay forks the trial's run with an `attempt.collect` stage given `replay:
  trajectories/HEX.json` (sven only, never hinted, interactive, a harness or with `continue_from`): the worker
  runs the derived trajectory's tool calls again in a fresh sandbox through sven, the agent goes on with no added
  turn, and the task's verifier grades the end. The fork keeps only the stages the replay's tasks come from, so it
  builds no dataset and trains and evaluates nothing. A replay is refused before anything runs when the derived
  trajectory needs none (nothing its refinement changed altered what ran), when the run was started from another
  repository than the project that keeps the derived trajectory, or when its stage is not an attempt stage. The
  replay run names what it replayed in `replay.json`, and a `replay` event records the result. A dataset trusts
  the event only after reading the replay's trial again: it must be a verified success of that derived trajectory
  with the trace the event names. `--project DIR` names the project when the command runs elsewhere, as the
  workbench's detached replay job does.
- **Preview messages.** Each message of a preview carries its role, where it came from (a step, an edit, the
  projection), its supervision and disposition, and its text and tool calls as the record holds them.
- **Preview.** `splinter trajectories preview` projects the original, its uncommitted dispositions (`--draft`)
  or a derived trajectory through the dataset build's own projection: the training record exactly as the
  dataset writes it, each message's supervision (the loss mask, per message), the counts of original, omitted,
  supervised and context messages, the original and projected record's tokens and the projected record's
  supervised and context tokens by the target's tokenizer (brain's dataset check; absent when not counted),
  the validation, the evidence class, and what the dataset would exclude it for. With a brain service the record
  is also rendered by brain's dataset check (`render`) with the target's chat template and tokenizer, in the
  dataset's reasoning mode: `rendered.examples`, each example's runs of one loss-mask value (`text`, `tokens`,
  `trained`, `weight` where the record sets one), which expand to the trainer's exact per-token mask. Without one,
  or from a brain that does not render, `template_unavailable` says why and the mask is the per-message one.

```bash
splinter trajectories annotate runs/vim --stage local --slot local/train/001-first/0 \
  --step 4 --disposition context-only --reason "the call failed"
splinter trajectories annotate runs/vim --stage local --slot local/train/001-first/0 \
  --step 2 --disposition omit --reason "not needed"
splinter trajectories preview runs/vim --stage local --slot local/train/001-first/0 --draft --dataset sft
splinter trajectories commit runs/vim --stage local --slot local/train/001-first/0
splinter trajectories validate runs/vim --stage local --slot local/train/001-first/0 \
  --derived blake3:... --dataset sft
splinter trajectories replay blake3:... --out runs/vim-replay
```

`--step N` names a message by its step, `--message DIGEST#STEP` by its identifier; `annotations` shows a
trajectory's effective dispositions and history, `note` writes a note, `show` prints a derived trajectory, and
`commit --edits FILE` adds replaced or inserted messages (a YAML list of `{replace: {step, message}}` and
`{insert: {after, message}}`, a message `{role, content, tool_calls: [{name, arguments, result}]}`). A dataset
then reads the annotations:

```yaml
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts] }
    with: { target: student, seed: 13, annotations: annotations/messages.jsonl }
```

### Counterfactual trajectories

A counterfactual is a recorded trajectory transformed at a branch point and continued by a run, which alone
verifies it; the recorded trajectory and its run are never changed. `splinter trajectories
branch|transform|correct` and the workbench's message editor make one through
`splinter_sdk::counterfactuals`.

- **The object.** A derived trajectory (`trajectories/HEX.json`) that also names its transformation, its branch
  point (the last recorded step it keeps, when it cuts the rest), the turn its continuation adds, the reason and
  the proposal it applies. A `counterfactual` annotation event names it. It is not a commit: no dataset applies
  it to the recorded trial's record, and previewing it as a refinement of the trial is refused. It trains as the
  record of its run.
- **Transformations.**

  | Kind | Steps | Kept | Changed | The continuation goes on |
  |---|---|---|---|---|
  | `branch` | one | through it | nothing | from it |
  | `correct-action` | one, with `--message` | through it | it is replaced by the written action | after the written action runs |
  | `replace-tool-call` | one, with `--message` (the calls) | through it | its calls are replaced, its words kept | after the new calls run |
  | `remove-redundant` | one or more actions | every step | the actions are omitted | after the last kept action |
  | `remove-instructions` | one or more user turns, never the request | every step | the turns are removed | after the last kept action |
  | `alternative-solution` | none | the request | nothing | from the request: a whole new solution |
  | `inject-fault` | one action, `--failure` | through it | its calls are not run again: each result is the failure, an error | after the failed results |
  | `shorten` | the first and last action of a span | every step | the span's actions are omitted | after the last kept action |
  | `generate-correction` | one failed step | before it | nothing | after a teacher's guidance |

  A kept call keeps the step that answers it. A written call carries no result until its run records one. A
  branch after which no turn can follow (a reply that called no tool ends the attempt) is refused, as are a step
  of the wrong kind, a removed request and an empty reason.
- **Runs.** `splinter trajectories replay ID` runs a counterfactual as it replays a derived trajectory: the kept
  steps' tool calls run again in a fresh sandbox through sven, so the environment is what they make of it; the
  agent goes on (after the turn the counterfactual adds; after an injected fault's failed results, which sven is told to
  use in place of running the calls); the task's verifier grades
  the end. A generated correction runs as a fork correction of its trial alone (`derive corrections` with one
  slot, which must be the last failed attempt of its task): the teacher (`--teacher ROLE`) is shown the failed
  attempt and held to the step before the failed one by a generated schema whose `keep_through` is that step
  (kept under `trajectories/corrections/`), and its guidance is the continuation's turn. The run names the
  counterfactual in `replay.json` and a `replay` event records the result.
- **Evidence.** A counterfactual is `unverified-synthetic` until a run its trial backs (read again, as for a
  replay) passes the task's verifier, then `verified-derived`. A successful original says nothing of its
  counterfactuals.
- **Comparison.** `compare ID` sets the recorded trial beside the derived execution (the run that passed, else
  the latest): each side's actions, messages, tokens as the attempt recorded them (absent when it recorded
  none), verification and messages.
- **Which trains.** `choose ID --train original|derived|both` appends an approval of each side that trains and a
  rejection of each that does not, each naming its trace, to the project's review file
  (`reviews/decisions.jsonl`); a dataset with `reviews` honours them. The derived side trains only once a run of
  it passed. Every earlier choice stays in the file.
- **Proposals.** A model may propose transformations (`propose`, or `batch --propose`): its answer is structured
  data checked against a schema (each transformation's kind, the messages it names by identifier, a reason;
  nothing else) and against the trajectory (a kind a model may propose, never one that writes a message; the
  messages its kind takes; a transformation the trajectory can take). A proposal
  (`splinter.counterfactual-proposal/v1`, appended to `trajectories/proposals.jsonl`) keeps the transformations,
  or why there are none, with the model and the input; it changes nothing until `accept` makes a counterfactual
  of it that names the proposal. Accepting one again makes no second one.
- **Batches.** `batch` makes counterfactuals over every trajectory a filter keeps, one factory item per
  trajectory (`counterfactual.propose`, or `counterfactual.apply` for a transformation that names no message),
  its items under `trajectories/batches/ID/` and its run under `runs/counterfactuals/ID/`. A trajectory already
  done (the same model's proposal about the same input, or the same counterfactual) is left out; one the
  transformation cannot take is refused before the run. What the run committed is stored when it ends, however
  it ends, and before the next batch is planned, so a stopped batch continues without doing a trajectory twice. Its
  progress (items done, failed with why, running; stalled when no controller holds its run) is read from the run alone
  (`splinter_sdk::counterfactuals::batch_progress`), and the workbench's Trajectories view starts a batch over the
  trajectories marked in it (`:cf-batch`) and shows that progress.

```bash
splinter trajectories branch runs/vim --stage local --slot local/train/001-first/2 \
  --step 4 --reason "the second action went wrong" --detach
splinter trajectories correct runs/vim --stage local --slot local/train/001-first/2 \
  --step 4 --teacher teacher --reason "a teacher's correction"
splinter trajectories transform runs/vim --stage local --slot local/train/001-first/2 \
  --kind inject-fault --step 2 --failure "permission denied" --reason "recover from a refusal"
splinter trajectories counterfactuals runs/vim --stage local --slot local/train/001-first/2
splinter trajectories compare blake3:...
splinter trajectories choose blake3:... --train derived --reason "the branch solved it"
splinter trajectories batch --propose brain:Qwen/Qwen3-4B --filter verification=failed
splinter trajectories proposals
splinter trajectories accept blake3:... --index 0
```

## Dataset specifications and snapshots

A dataset specification defines a dataset once, over the trials of several runs, and builds it into an
immutable snapshot. It is a YAML file in the project's `datasets/`; `splinter dataset spec` and the workbench's
dataset builder read it through `splinter_sdk::dataset_specs`.

```yaml
schema: splinter.dataset-spec/v1
name: vim-sft
target: "brain:Qwen/Qwen3-8B"
sources:
  - run: runs/vim                 # every committed attempt stage of the run
  - run: runs/vim-corrected
    stages: [local]               # only these attempt stages
    slots: [local/train/001-first/0]  # only these trials
collections: [collections/tasks.yaml]  # only trials of these tasks (others: not_in_tasks)
annotations: annotations/messages.jsonl
reviews: reviews/decisions.jsonl
curation: vim-sft                 # only the trials this policy's review queue accepted
admit: [original, verified-derived]
max_seq_len: 8192
validation: { group_by: task_family, percent: 20 }
per_task: 2
prefer: fewest-actions
transfer: [eval/transfer.yaml]
usage_policy: redistributable     # the terms of the material, as its maker states them
seed: 13
```

- `name`, `target` (a model reference: its tokenizer and chat template check the records), `sources` and `seed`
  are required. `objective` is `sft` when unset and `projection` the objective's own (`native-sft` for `sft`).
- `annotations`, `reviews`, `admit`, `supervise`, `thinking`, `per_task` and `prefer` mean what they mean on
  `dataset.project`; `max_seq_len` is its `max_block`. The annotation and review files are read as they are when
  the build runs, and the snapshot records their digests.
- `curation` names a curation policy of the project (`policies/NAME.yaml`): its review queue is read over every
  trial of the sources, and only the trials it accepted are admitted (approved by a person, or by a proposal a
  person accepted, which records an approval). Every other trial is excluded as `not_accepted_by_curation` with
  where it stands in the queue (`needs-person`, `conflicting`, `needs-replay`, ...). The snapshot records the
  policy's name, version and digest and every trace it accepted, so a new decision is a new snapshot.
- `transfer` names evaluation plans of the project that measure transfer: no task family they examine may be in
  the training records.
- `usage_policy` is what the dataset's maker states about the terms of its material (`redistributable`,
  `research_only`, `noncommercial`, `restricted_DUA`): a candidate trained on the snapshot (`snapshot train`) and its
  release carry those terms. Without it the terms are unstated, and a release trained on it is not published.
- Each objective is made by its own projection: an `sft` dataset by `native-sft` or `portable-sft`, every other
  objective by its own view. A specification that names an objective with a projection it is not made by is refused
  with why.
- A specification builds `sft`, `preference`, `feedback` and `distill` datasets across runs. A `preference` pair is a
  verified pass over a verified fail of one task by one policy, whichever runs the two attempts are in; a `feedback`
  record is each verified attempt's continuation, desirable when it passed; a `distill` record is each attempt with
  the task's reference solution and failed checks beside it for the teacher. A `policy-gradient` dataset is refused
  (its records weigh one policy's own samples of a task in one stage against each other) and so is `retrieval` (its
  records need the source passages only `answer.collect` experiences hold): build them with a recipe's
  `dataset.project` stage. `annotations`, `per_task` and `supervise` shape an `sft` record and are refused for the
  other objectives.

The records are made by `dataset.project`'s own projection of the objective, the function a run's dataset stage
calls: each record is the line the stage writes for its trial (or, for a pair, its two trials), except that the
trials are named by the run and the stage (`RUN/STAGE`), so records of several runs are told apart. Every
objective's trials are screened alike first: the slots named, the collections' tasks, the curation policy's
acceptance and the review file's rejections. Each source run is resolved again from the recipe
and repository it started with, and each attempt product is verified against its files before it is read.

**Mandatory checks.** Before a snapshot is committed, the records exactly as written are checked:

| Check | Fails when |
|---|---|
| `schema` | a line is not a record of the objective's format (`generic-messages-v2`, `generic-preference-v1`, `generic-feedback-v1`) |
| `template` | brain's dataset check refuses a record for the target's tokenizer and chat template |
| `length` | a record is longer than `max_seq_len` target tokens |
| `loss_mask` | a record (each candidate of a pair) supervises no assistant message |
| `duplicates` | two records hold the same conversation |
| `sensitive` | a record holds a recognised secret (a private key, a credential, a bearer or shaped token), named by kind and never repeated |
| `evaluation_leakage` | a record is of a task on the `eval` split, or of the same task or a near copy of one an evaluation plan of a source run examines, or of a task in no collection the run pinned |
| `family_separation` | a family is in both splits of a split by family, or a training family is one a `transfer` plan examines |

A failing check stops the build with every problem of every check, and nothing is committed. The template check
needs a brain service (`--brain-endpoint`, or brain on `PATH`); without one a preview and a build are refused.

**Snapshots.** A snapshot is a product of the store under `datasets/snapshots/`: its records (`train.jsonl`,
`validation.jsonl`), `accepted.jsonl`, `excluded.jsonl`, `supervision.jsonl`, `composition.json`, `dataset.json` and
`report.md` as `dataset.project` writes them, and `snapshot.json` (`splinter.dataset-snapshot/v1`): the
specification, every source stage with its product digest, the collections, annotation and review digests, the
curation policy with every trace it accepted, the transfer plans, the trainer that checked it, the seed, the split and the groups held out, and every check. Its
identity is the digest of all of those inputs and of the build's version; its id is its content address. The same
inputs give the snapshot already there, a changed input (an annotation added, a decision recorded, a run continued)
gives a new one, and a committed snapshot never changes: it is verified against its files whenever it is read.

```bash
splinter dataset spec check datasets/vim-sft.yaml
splinter dataset spec preview datasets/vim-sft.yaml --samples 2
splinter dataset spec build datasets/vim-sft.yaml
splinter dataset snapshot list
splinter dataset snapshot show 3f9a1c
splinter dataset snapshot export 3f9a1c --out exports/vim-sft
```

`preview` shows what a build would make and keeps nothing: the sources, the waterfall of trials, every admitted and
excluded trial with its reason, the records of each task and family, the groups held out, the tokens brain counted
(total, context and supervised; absent when not counted), sample records and every check; it exits 1 when a check
fails. `snapshot export` writes into a new or empty directory the snapshot's files (the records as brain trains
them, the manifest, supervision, admissions and exclusions), the portable formats under `portable/` as
`dataset.export` writes them (for records that are conversations; a pair or a judged completion is none, and
`snapshot-export.json` says `portable: false`), and `snapshot-export.json`; brain's dataset check reads every record
for the target first (a pair as its two conversations), and a record it refuses fails the export with each one
named.

`snapshot train` trains a candidate on a supervised (`sft`) snapshot without a recipe written by hand: a run whose
generated recipe imports the snapshot's own records (`dataset.import` of its directory under `datasets/snapshots/`)
and trains on them (the `model.train` stage `dataset train` adds), with the training flags of `dataset train`. Its
settings are held to the contract brain publishes for its training action and brain checks the run over the records as
it would be sent (`validate_only`: the memory a card would hold, each dataset's counts, or a refusal naming the
record); `--plan` prints the recipe and brain's answer and runs nothing, otherwise the run starts as a detached job
(`runs/NAME-trained-HEX`, named by the snapshot and the settings, or `--out`). A snapshot of another objective is
refused with why.

```bash
splinter dataset snapshot train 3f9a1c --base brain:Qwen/Qwen3-4B --rank 16 --steps 200 --plan
```

The workbench's Datasets view lists the project's snapshots as rows beside a run's datasets, shows the selected
snapshot's provenance (its sources, curation policy, annotation and review revisions, seed, split and checks) and
pages its records, each leading to the trial it was made from in its own run
(`splinter_sdk::dataset_specs::snapshot_records` reads a page, each record with its trial); see the
[workbench guide](../guides/workbench.md#datasets-and-where-a-record-came-from).

## The `dataset` command

`splinter dataset` has these subcommands:

- `dataset conversations GRADED.JSONL --system-prompt TEXT [--advantage KIND]` builds a policy-gradient
  dataset from graded conversations with a counterpart (a client, a student). Each input line names the
  `case`, the `policy` that played the learner, the `trial`, the `reward` the case's grade earned and the
  conversation `record`; only conversations the admission rules accept are used, and the learner's turns are
  the actions. `--system-prompt` is the role prompt the learner played under, which opens every record.
  `--advantage` names how brain reads an attempt's advantage from the rewards of its case, and the manifest
  records it for the training stage.
- `dataset decision-fixtures RUNS-DIR --out FILE` writes labelled decision fixtures from the run records of an
  ablation benchmark output directory, split by task family and seed so that no task is in two splits. The
  output is a JSON-lines file, not a stored dataset.
- `dataset check DATASET-ID`, below.
- `dataset export DATASET-ID --out DIR` copies a dataset and its manifest into a directory.
- `dataset spec check|preview|build SPEC` and `dataset snapshot list|show|export`, [above](#dataset-specifications-and-snapshots).

Run `splinter dataset SUBCOMMAND --help` for every flag.

## Loading a dataset

One interface reads every dataset a run uses, as the Hugging Face `datasets` library does
(`splinter_data::load`):

```rust
let dict = load_dataset::<ChatRecord>("swedishembedded/vim-headless-mastery-sft", None, &options)?;
let train = dict.get("train").unwrap();
let loader = DataLoader::new(train, BatchSampler::new(RandomSampler::new(17), 32, false));
for batch in loader.epoch(0) { /* a Vec<&ChatRecord> */ }
```

`load_dataset(reference, config, options)` gives a `DatasetDict`: the splits of the dataset by name, each a
`Dataset` of typed records with random access (`len`, `get`, `iter`, `select`, `shuffle`). The reference is

- a directory holding `SPLIT.jsonl` files at its root or under `data/` (a configuration is a subdirectory of the
  same places);
- a dataset product a factory run wrote (a directory with `dataset.json`);
- a Hub repository, `owner/name` or `hf:owner/name@revision`, resolved to a commit, downloaded into the cache
  the options name and checked against the sizes and hashes the Hub lists. Every split says the commit it was read
  at, also when a tag or branch was asked for, so a run never trains on a moving name.

`eval`, `val` and `dev` name the `validation` split. The record type is the caller's (`Record`: one JSON line in,
the same line back); `ChatRecord` is the supervised chat record of the trainers, and `dataset.import` and
`dataset.extend` read their records through it. `DataLoader`, `BatchSampler`, `RandomSampler` and
`SequentialSampler` give batches in an order that is a function of the seed and the epoch only, so two processes
that name one seed walk a dataset the same way. A seed is always named.

Brain reads token streams for its trainers (`TokenDataset`); this loader reads the records before they are
tokenized and is the one place splinter reads a dataset.

## Validation split

A `dataset.project` or `dataset.text` stage holds records out only when it names `validation`. Whole groups
(tasks, task families or documents) are held out, never single records, and the groups are drawn by the stage's
`seed`, so the same seed on the same records holds out the same groups. `train.jsonl` and `validation.jsonl`
never share a group. A `model.train` stage evaluates the validation records every `eval_every` steps (see
[the training guide](../guides/training.md)); a dataset with no validation records is scored on its training
records.

## Manifest

Every dataset is stored under the state root by content address, beside a manifest that
names where each record came from: the experience and task it was projected from, and the
source content under them. The manifest also keeps the seeds the build drew and the build's controls. The manifest is what lets `splinter lineage` walk from a release back to the
bytes it learned from.

## Checking a stored dataset

`splinter dataset check DATASET-ID --from REF [--max-block TOKENS]` has the trainer read a stored dataset before any
device is claimed: brain's `check_dataset` over every record, read as chat records, preference pairs or judged
completions as its format is, rendered for the base `--from` names (the policy's
without it) and in the mode a supervised run reads it (reasoning when the records carry it, one example per record
when the dataset was packed). It reports the records and examples, the tokens and the supervised tokens per
example (total, min, mean, p50, p90, p99, max), the examples that supervise nothing, the examples longer than
`--max-block`, the longest records by line and every record the trainer refuses with why; for a preference or feedback dataset also the
pairing policy or class weights its manifest records and the tokenizers its records name. It exits 1 when the trainer
refuses any record or the records name more than one tokenizer. It asks a brain service started with `--training --artifact-store DIR`, with that directory given as
`--brain-artifact-store`.

## Checking recorded speech against its transcripts

`splinter dataset verify-speech METADATA` checks an audio dataset in the Hugging Face audio-folder layout (a
`metadata.jsonl` whose rows name their recording in `file_name`, relative to the file, and its transcript in `text`,
or the column `--text-column` names) before it trains anything. Each recording is sent as it is to the brain
server's transcription route, which reads WAV at any rate and channel count, Ogg/Opus and WebM/Opus, and what the
recogniser (`--recognizer`, default `brain/qwen3asr`, which hears Swedish and English) heard is compared with the
transcript on letters and digits alone: spacing, punctuation, case and bracketed marks such as `[laughter]` do not
count, so neither does a recogniser joining or splitting compounds. Two numbers judge a take:

- the similarity, one minus the character edit distance over the transcript's length: at least `--pass-at` (0.90)
  passes, below `--fail-below` (0.60) fails, and between the two is for review;
- the heard length over the transcript's, which must lie within `--min-length-ratio` and `--max-length-ratio`
  (0.80 to 1.25) whatever the similarity: a take read twice is near 2, one cut short below 0.8.

The verdict is written into each row with its evidence: `asr_model`, `asr_text`, `asr_similarity`,
`asr_length_ratio`, `asr_audio_sha256`, `validation` (`pass`, `review` or `fail`) and `validation_reason`; every other
column keeps its value and its place. A recording whose file and recogniser are those of its last hearing is not heard
again, only judged again against the transcript as it now is (`--rehear` hears every one). A file that is missing or
that the server cannot decode fails with the reason. The command exits 1 unless every recording passes.
