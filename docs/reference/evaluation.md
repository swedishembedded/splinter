<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Evaluation reference

Where a release is decided and what is checked there, the anchor suite that `eval` freezes and shows,
and the file format of the anchor suite. How to run an evaluation is in the [evaluation guide](../guides/evaluation.md).

## Where a release is decided

A candidate becomes a release in one of two places, each with its own rule:

- **A factory run's `promotion` stage** decides on the run's evaluations, each of a stated
  purpose: the target and transfer suites must be improved and the retention suite must not
  regress, and a candidate whose lineage shows its target climbing while transfer stays flat trips
  the divergence alarm. The rules are in [the learning factory](../guides/learning-factory.md#what-each-stage-guarantees).
  An evaluation of a protected plan counts an examiner's verdict only when its Ed25519 signature
  verifies under the examiner's public key and it is about this candidate at the plan's level.
- **Absorption** (`absorb`, `consolidate`) decides on counts, with no significance test: a claim
  is answered when every one of its stopping paraphrases passes, the candidate must answer a claim
  the champion did not and keep every claim the champion answered, and, when an anchor suite is
  frozen, may not get fewer of its items right. The rules are in
  [Learn from your own agent sessions](../guides/agent-sessions.md#absorb-from-sessions-to-a-release).

Both hold the candidate to the serve check before it is released:

| Check | Passes when |
|---|---|
| serve | `brain serve --adapter <candidate>` (the `brain` on `PATH`, or `--brain-bin`), with the base checkpoint the candidate was trained on as its `--checkpoint`, in a runtime directory of its own, starts - brain binds the adapter only to the base whose digest training recorded on it - reports the candidate's adapter digest, and re-answers a sample of the held-out items through its OpenAI-compatible endpoint, both sides decoding greedily and without a reasoning block, with the same answers as in-process on at least three quarters of them (the same verdict, and either the same text over its first nine tenths, runs of whitespace aside, or - worded otherwise, as a sampling server or another summation order will - the same meaning: embedded by Qwen3-Embedding, an answer must be nearer its own in-process answer than to the in-process answer of any other task, so the comparison cannot call everything alike); each task answered differently is reported with both answers |

A release made before these rules carries the report of the earlier graded-answer gate
(improvement, retention, anchor and serve checks, and its promotion record); such releases still
load, and `release list` and their reports show those numbers as recorded.

## Capabilities

A capability states what a model should learn, in a project's `capabilities/NAME.yaml`. It refers to the project's
collections, runs, datasets and releases by their paths and copies none of them (a dataset or a release as the
committed stage of a run that made it, `RUN#STAGE`):

```yaml
schema: splinter.capability/v1
description: Edit configuration files with sed, keeping comments.
tasks: [collections/sed.yaml]            # the task collections it is learned from
objectives: [sft]                        # the training objectives that may teach it
evaluations: [collections/sed-held.yaml] # the collections it is measured on (at least one)
acceptance: { min_pass_rate: 0.8, min_difference: 0.1 }
retention: { collections: [collections/basics.yaml], max_drop: 0.05 }
experiments: [runs/sed-sft]              # its runs (default: every run of the project)
datasets: [runs/sed-sft#sft]             # the datasets that teach it
releases: [runs/sed-sft#release]         # the releases it is compared across (default: every release of its runs)
collections:                             # its further evaluation collections, by kind
  baseline: [collections/sed-base.yaml]  # what the base is measured on before training
  transfer: [collections/sed-other.yaml] # unseen tasks: other instructions, values, families
  negative-control: [collections/unrelated.yaml] # what training should leave unchanged
  efficiency: [collections/sed-cost.yaml] # what a candidate is measured on for its cost
final:                                   # the sealed final collection
  collection: collections/sed-final.yaml # says `sealed: true`
  plan: eval/sed-final.yaml              # the protected plan whose examiner holds its tasks
```

Every kind of evaluation collection is named: `evaluations` are its held-out collections, `retention.collections`
its retention collections, `collections` the baseline, transfer, negative-control and efficiency ones, and `final` the
sealed final collection, examined only by a protected plan's examiner ([sealed collections](tasks.md#project-tasks)).
`capability show` lists them by kind. A capability is refused when its final collection is not sealed, is also named
for training or open evaluation, or has a task an open collection of it holds, or when its plan is not protected; and
when any other collection it names is sealed.

`splinter capability list` reads every capability and names every problem of one that is not valid (a collection that
is not there, an objective Splinter does not train, a limit out of range, no evaluation collection, a dataset or
release that is not a committed stage of that kind);
`splinter capability show NAME` shows one as it is read. `splinter capability status [NAME...]` says where each stands,
judged by the project's runs and never by a training loss:

| Status | When |
|---|---|
| `not-measured` | no run measured a model on its evaluation collections |
| `baseline-measured` | an attempt stage or an evaluation measured a model on them, and no candidate improved |
| `in-development` | a candidate was trained on its task collections after the newest evaluated one, and is not evaluated on them yet |
| `improvement-measured` | the newest evaluated candidate improved on its evaluation collections (the evaluation's paired decision is `improved`) |
| `acceptance-criteria-met` | and its pass rate and its difference over the baseline meet `acceptance`, and an evaluation on the retention collections shows nothing lost |
| `regression-found` | an evaluation of the newest candidate shows it worse than its baseline: the per-task difference's interval wholly below zero, or a retention collection's pass rate down by more than `max_drop` |

An evaluation belongs to a capability when every task it ran is a task of one kind of its evaluation collections, by
id, and is labelled with the kind (`evaluation` for the held-out collections, `retention`, `transfer`,
`negative-control`, `efficiency`); a training stage, when its run pinned a task of the capability's task collections.
An attempt stage on its held-out or baseline collections is a baseline measurement, recorded with the configuration it
ran under (the models, the agents with the version each reported, the sandboxes). Each evaluated candidate says
whether a baseline was measured under the configuration its evaluation ran the baseline arm under, and what differs
when none was: a baseline measured under another model or agent is not the candidate's baseline. A retention requirement no evaluation measured accepts nothing. The status comes with its evidence: every
candidate with its evaluations (decision, both pass rates, the difference and its interval) and its verdict, every
attempt stage that measured a baseline, every candidate trained and not evaluated, and every run that could not be
read. The capability is compared across releases: every release stage of its runs (or each release it names), oldest
first, with the candidate it promoted and what that candidate's evaluations on the capability show (its verdict and
each evaluation); a release that promoted nothing, or whose candidate no evaluation measured on the capability, says
so and has no verdict. `--seed N` is the seed of the evaluations' bootstrap intervals (drawn and printed when not given).

Each evaluated candidate is judged against every requirement its capability states, each with the evaluation that
decided it and the value it measured:

| Requirement | Measured on | Met when |
|---|---|---|
| `acceptance.min_pass_rate` | every evaluation on its evaluation collections | the candidate's pass rate is at least the limit on each |
| `acceptance.min_difference` | the same evaluations | the candidate's pass rate minus its baseline's is at least the limit on each |
| `retention.max_drop` | every evaluation on its retention collections | the pass rate fell below the baseline's by no more than the limit on each |

A requirement no evaluation measured is `unmeasured`, never met. Only evaluations count: a training stage's accuracy on
what it trained on is never read, so it is never evidence of transfer. A requirement not met names the learning
operation that answers it: `evaluate` (measure it), `teach` (curate more attempts at its task collections, build a new
dataset revision and train again) or `retain` (add retention material, or train less far). `capability status` lists
each requirement under its candidate; the workbench's Capabilities view lists them with the candidate's evidence, and
opening one not met goes to the run's datasets, where the next revision is built and trained.

A `promotion` stage that names the capability (`capability: NAME`) holds every candidate to the same requirements at
the release, beside its purpose gates: a candidate failing an acceptance criterion or a retention limit, or with one
unmeasured, is not promoted. The release records the judgement of every requirement under each candidate
(`requirements` in `release.json`, a table in its report). Its acceptance criteria measure a target improvement, so a
promotion whose `requires` leaves out `target` (a release that requires only that nothing was lost) is not held to
them; its retention limit holds whatever the promotion requires. A capability whose acceptance criteria no target
evaluation of a promotion requiring one measures, or whose retention limit no retention evaluation measures, is refused
when the recipe resolves.

```yaml
- id: release
  uses: promotion
  inputs: { evaluations: [$stages.eval.evaluation, $stages.eval-kept.evaluation] }
  with: { promote: true, capability: sed }
```

## Training warnings

The warnings a training run reports about its curve (a large generalisation gap at the step
carried, a monitoring loss that rose after it or was still falling at the end of the budget) are
carried by the exam of that candidate (`training_warnings`) and printed with its verdict.

## Suites

`splinter eval` with nothing after it shows the anchor suite in force. The anchor suite is frozen
from one or more files with `eval --freeze FILE...` (the
files' tasks in order are one version; different tasks are the next version;
the same tasks are the same version). An
anchor file is JSON Lines, `{"instruction", "reference", "kind"?}`, `kind`
(default `recall`) a closed-book kind graded against its reference by code:
`recall` (the answer states the reference), `arithmetic` (the last number the
answer states is the reference) or `format` (the answer has exactly the
non-empty lines the reference counts). The last two are what a persona
fine-tune of a reasoning model erodes and trivia cannot show. A file in this format is also
what `eval --suite FILE` grades a model on ([evaluation guide](../guides/evaluation.md#grade-a-model-on-a-file-of-tasks)).
