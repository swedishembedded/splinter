<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Curation

Curation decides which recorded trajectories become training material, for which objectives, and what each message
becomes. Splinter keeps two measurements apart: task verification (did the agent complete the task, the verifier's
verdict) and trajectory grading (how good its actions were). A decision model proposes; a person decides, except where
the model was measured, on trajectories it was not built from, to decide as well as the policy requires.

Everything here is a `splinter curation` verb (`--json`, `--yaml` or text) over `splinter_sdk::curation`, which the
workbench's Curation view (`u`, [the terminal workbench](../guides/workbench.md#curation)) calls too: the review queue,
a proposal beside its trajectory, verdicts, a person's grade, policies edited beside their YAML, calibrations and batches
started as detached jobs. Every record is appended to a file under `curation/` in the project and never rewritten; the
recorded trajectories and their runs are never changed. A trajectory is named as `splinter query trial` names it: its
run, attempt stage and slot.

## Grading

A grading policy is a versioned YAML file under `policies/` (`policies/NAME.yaml`):

```yaml
schema: splinter.grading-policy/v1
name: careful
version: 1
model: grader                 # the role that grades the `model` criteria
scale: { min: 1, max: 5 }     # a model's and a person's scores (the default)
tolerance: 1                  # how far a person's and a model's score may differ
criteria:
  - { criterion: correctness, by: verifier }
  - { criterion: tool-use, by: code, measure: failed-calls }
  - { criterion: efficiency, by: code, measure: tokens }
  - { criterion: output-quality, by: model, guidance: is the answer right and complete }
```

The criteria are `correctness`, `tool-use`, `efficiency`, `recovery`, `instruction-compliance`, `independence`,
`output-quality` and `training-suitability`, each graded once, by:

- `verifier`: correctness only, 1 when the verifier passed the task and 0 when it failed it;
- `code`: a measure of the trajectory, the measured value itself: `tool-calls`, `failed-calls` (results marked as
  errors), `repeated-actions` (a call with the same tool and arguments as an earlier one), `tokens`, `duration-seconds`,
  `intervened` (1 when the attempt was guided or a person spoke after the agent's first step). A value the trajectory did
  not record (no token counts, no start or end) is absent, never 0;
- `model`: the policy's role, asked for a score on the scale and the evidence for it. Every answer is checked against
  the policy's output schema (one object with exactly the model criteria, each `{score, evidence}`); an answer that
  breaks it goes back for correction, and one never corrected grades nothing.

```bash
splinter curation grade --policy careful --run "$RUN" --stage local --filter "grade=passed" --model "$GRADER"
splinter curation person-grade --policy careful "$RUN" --stage local --slot "$SLOT" --score output-quality=2 --evidence "it never checked the file"
splinter curation grades
splinter curation disagreements --policy careful
```

`grade` grades a policy without model criteria directly; a policy with one is graded by a batch (below) with the role
bound to `--model`. Each grade (`splinter.grade/v1`, `curation/grades.jsonl`) names the policy's name, version and
digest, who graded (code, a model by role and identity, or a person) and the digest of what was graded. A changed policy
writes new grades beside the old ones. A person's grades are kept apart from the model's; `disagreements` lists each
criterion where the latest of each differ by more than the policy's tolerance.

## Curation examples

A curation example (`splinter.curation-example/v1`, `curation/examples.jsonl`) is a trajectory a person decided: the
admission (approved or rejected) and the objectives it suits, each message's disposition with its reason, the grading
policy it was graded under, and the derived trajectory its dispositions were committed as. `example` keeps a person's
review as one: their latest approval or rejection of the trial in `reviews/decisions.jsonl` (the trace named, as
`derive approve`, `derive exclude` and the workbench write it) and the effective dispositions of its messages
([Datasets](datasets.md#trajectory-refinement)).

```bash
splinter curation example "$RUN" --stage local --slot "$SLOT" --objective sft --grading careful
splinter curation examples
```

A person's correction of a proposal becomes an example too.

## Curation policies

```yaml
schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
admission:
  verified: true                # only what the verifier passed is approved
  evidence: [original, verified-derived]
  exclude_intervened: false
grading: { policy: careful, minimum: { output-quality: 3 }, at_most: { tool-use: 1 } }
rules: |
  A tool call whose result the agent did not use is context only.
model: curator                  # the decision model's role
review: { always: false }       # true: a person reviews every proposal
calibration:
  min_labelled: 20
  max_false_acceptance: 0.2     # held against the upper end of its interval
  max_false_rejection: 0.3
  min_admission_agreement: 0.7  # held against the lower end of its interval
  min_disposition_agreement: 0.5
examples: 20                    # the latest examples the model is shown
```

`splinter curation check FILE` checks a grading or curation policy and names every problem.

## Proposals

`propose` asks the decision model about each selected trajectory. The model is shown the policy's brief and rules, the
latest examples (one per trace) and the trajectory: each message by its identifier, who spoke, what was said, the tools
called and whether a call failed, with the verdict, the measures and the latest grades under the policy's grading policy.
It answers with structured data only:

```json
{"admission": {"decision": "approve", "objectives": ["sft"]},
 "messages": [{"message": "$TRACE#2", "disposition": "context-only", "reason": "its result was not used"}],
 "reason": "the verifier passed it and it acted well",
 "needs_person": false}
```

The answer is checked against a schema with no field beyond these, so no instruction to carry out is ever accepted, and
against the trajectory and the policy: an unknown message, a message decided twice, an objective the policy does not
admit for, supervision when an objective supervises no message (only `sft` and `policy_gradient` do), a disposition the
trajectory cannot honour (supervising a person's request), dispositions on a rejection, and an approval the policy's
admission or grading requirements exclude are refused. A proposal (`splinter.curation-proposal/v1`,
`curation/proposals.jsonl`) keeps the answer, or why it was refused, with the policy, the examples and the input it was
made from. It changes nothing until a person accepts it.

```bash
splinter curation propose --policy vim-sft --run "$RUN" --stage local --model "$CURATOR" --concurrency 8
```

A batch is a factory run with one `curation.propose` item per trajectory (`curation.grade` for grades), as many asked at
once as `--concurrency` allows, each committed as it completes. Its inputs are kept under `curation/batches/ID/` and its
run under `runs/curation/ID/` (`--out` names another). A trajectory already decided under the same policy, examples and
input is not asked again. A batch that stops (the model server goes away, the process is stopped) has stored what it
committed; run the same command again and it continues, asking about no trajectory twice. A batch the workbench starts
runs as a detached job; what it has committed is stored when the project's curation is next read
(`splinter_sdk::curation::import_batches`).

`splinter_sdk::curation::batch_progress` reads where each batch run stands from its run state alone, without writing:
the items done, running and failed (the first ten failed items with the first line of why, each cut to 200
characters), the total its inputs hold (absent when they are gone), and whether the run is `starting`, `running`,
`stalled` (no controller holds it and its stage is not committed), `finished` or `failed`. It reports the newest twenty
batch runs; the workbench's Curation view lists the unfinished ones.

## Calibration

```bash
splinter curation calibrate --policy vim-sft --run "$LABELLED" --stage local --model "$CURATOR"
```

`calibrate` asks the model about a collection a person labelled (each trial approved or rejected, its dispositions
annotated) and measures its proposals against the labels. It is refused when a labelled trajectory is an example the
policy shows its model, by trace: a calibration is made on trajectories the policy was not built from. It measures, each
with its Wilson score interval:

- false acceptance: of what the person rejected and the model decided, the share it approved;
- false rejection: of what the person approved and the model decided, the share it rejected;
- admission agreement: of every labelled trajectory, the share decided as the person did (a proposal without a decision
  disagrees);
- disposition agreement: of the messages either gave a disposition, in trajectories both approved, the share given the
  same one.

A calibration (`splinter.curation-calibration/v1`, `curation/calibrations.jsonl`) is held to the policy's criteria at
the conservative end of each interval; an unmeasured share meets no criterion. The model's confidence counts for
nothing. Until the latest calibration of the same policy, examples and model meets every criterion, every proposal goes
to a person. `calibrate` exits 1 when the calibration falls short.

## The review queue

```bash
splinter curation queue --policy vim-sft
splinter curation accept "$PROPOSAL"
splinter curation accept --routine --policy vim-sft
splinter curation reject "$PROPOSAL" --reason "it never checked the file"
splinter curation change "$PROPOSAL" --decision decision.yaml
```

Each trajectory with a proposal is in one group: `needs-person` (undecided, and its proposal holds no decision, asks for
a person, or its model is not calibrated well enough, or the policy reviews every proposal), `conflicting` (a person's
decision and the latest unanswered proposal disagree), `unreviewed`, `needs-replay` (approved, and its committed
refinement changed the environment history without a replay that passed), `approved` and `rejected`. Accepting writes
the decision through the existing writers: the admission as a review line naming the trace, each disposition as an
annotation. Rejecting writes the other admission; changing writes the person's own decision. Either is kept as a
curation example of the correction. Every verdict is a `splinter.curation-decision/v1` line in
`curation/decisions.jsonl`. `accept --routine` accepts every proposal no person must review.

A dataset specification that names the policy (`curation: vim-sft`) admits the trajectories in its `approved` group
alone, and its snapshot records the policy's version and every trace it accepted
([dataset specifications](datasets.md#dataset-specifications-and-snapshots)).

## A specialised decision model

```bash
splinter curation train-decision-model --policy vim-sft --base brain:Qwen/Qwen3-4B --rank 8 --steps 200
splinter curation release-decision-model --policy vim-sft --model "$MODEL" --run "$LABELLED" --stage local
splinter curation decision-models --policy vim-sft
```

`train-decision-model` trains a decision model for a policy from its examples without a recipe written by hand. The
model is named by what it is made from (the policy, its examples, the base and the training settings) and kept under
`curation/decision-models/ID/`: its examples projected into chat records there (`dataset/`), as `curation dataset`
projects them, and a generated recipe (a `dataset.import` of those records, then the `model.train` stage `dataset train`
adds) started as a detached job in `runs/curation/decision-models/ID`. The training settings are the flags of
`splinter dataset train` (`--base`, `--method`, `--rank`, `--steps`, `--seed`, ...), held to the contract brain publishes
for its training action before anything starts; `--split-seed` and `--validation-share` split the records. Once the
records are written, brain checks the run over them as it would be sent (`validate_only`, as `dataset train` does), and
nothing starts when it refuses; its answer is `started.validation` in `--json`. `--plan` prints the recipe and what brain
checked of the settings, and writes nothing.

`release-decision-model --model curation/decision-models/ID` takes the candidate once its run has ended (before, it is
refused) and serves it as the policy's decision role: its base and adapter are kept as a champion record under the
model's directory, which `champion:curation/decision-models/ID#model` names wherever a model reference goes, served
through brain's adapter serving (`--brain-adapter-dir`; the project's `brain` connection names that server's `url`, or the model is asked of whichever brain the machine's `sven` finds). It is calibrated on the labelled collection selected (`--run`,
`--stage`, `--filter`, `--slot`), compared with the current decision model (`--current`, else the one the policy was last
released with) and released as the policy's decision model only when its calibration meets every criterion on
trajectories it was not trained on; otherwise the command says which fell short and exits 1. A release
(`splinter.curation-decision-model/v1`, `curation/decision-models.jsonl`) names the reference, the base, the adapter's
digest, the run and records it came from, the model it replaced and who released it. `propose` and `calibrate` without
`--model` ask the decision model the policy was last released with.

The steps are verbs of their own as well. `dataset` projects a policy's examples (the latest of each trace) into chat
records: the policy's brief, the trajectory as the model reads it, and the person's decision as the one supervised turn,
split into `train.jsonl` and `validation.jsonl` by `--seed` (drawn and printed when not given). Every trajectory a
calibration of the policy measured is left out.

```bash
splinter curation dataset --policy vim-sft --out curation/datasets/vim-sft-1
splinter curation compare --policy vim-sft --current "$CURATOR" --candidate "$CANDIDATE" --dataset curation/datasets/vim-sft-1
```

Calibrated on trajectories outside its training set, `compare` holds the candidate to the policy's criteria beside the
current model, and says it may be released only when it meets every one (exit 1 otherwise).
