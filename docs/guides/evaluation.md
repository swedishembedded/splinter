<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Measure what a candidate learned

Use this guide to measure a candidate yourself, outside the release gate, and to
build an exam whose result you can trust. The gate's own checks, thresholds and report
fields are in the [evaluation reference](../reference/evaluation.md); the reasoning behind
them is in [release policy](../concepts/release-policy.md).

Three tools, in order of strength:

- An `evaluation` stage of a [learning factory](learning-factory.md) recipe runs a baseline
  and a candidate on the same tasks under a plan and decides by a paired sign test.
  `splinter eval RUN --plan PLAN --out DIR` evaluates a finished run's candidates under
  another plan.
- `splinter exam` puts a candidate and the model it continues to held-out tasks and has a
  calibrated judge compare their answers.
- `splinter exam-set create` freezes an exam before any training, from sources reserved
  apart from everything a candidate saw.

```bash
splinter eval runs/knowledge --plan eval/dev.yaml --out runs/knowledge-dev
splinter exam 3f9a1c20 --prompt "the QX-7 console, boot, power and watchdog"
splinter exam-set create ./letters --families 50
splinter exam-set power --families 50 --tasks-per-family 8 --effect 0.1
```

## Name a capability's evaluation collections

A capability names each kind of collection it is measured on, apart from what it is trained on: the baseline the base
is measured on before training, the held-out collections, transfer (unseen tasks of the same procedure), retention,
a negative control and efficiency, and a final collection that is sealed. Mark the final collection `sealed: true` and
examine it only through a protected plan, whose examiner holds its tasks and signs the verdict; nothing else in the
project reads them, so it is never trained on, curated, or used to choose a parameter. `splinter capability status`
labels each evaluation of a candidate with the kind of collection it ran on; the examination of the final collection
names no tasks, so it is labelled `final` when it ran under the capability's final plan (by the plan's content).

```yaml
evaluations: [collections/sed-held.yaml]
collections: { baseline: [collections/sed-held.yaml], transfer: [collections/sed-other.yaml] }
final: { collection: collections/sed-final.yaml, plan: eval/sed-final.yaml }
```

Measure the baseline before training under the configuration the candidate will be evaluated under: the same model,
agent and sandbox as the evaluation's baseline arm. `splinter capability status` records each baseline's
configuration and says, for every evaluated candidate, whether one matched and what differed. The fields are in the
[evaluation reference](../reference/evaluation.md#capabilities).

```bash
splinter tasks run collections/sed-held.yaml:001-edit --model student=brain:Qwen/Qwen3-4B --agent sven
splinter capability status sed
```

## Evaluate a candidate on its capability and promote it

`splinter capability evaluate CAPABILITY --candidate RUN#STAGE` evaluates the candidate the training stage STAGE of
RUN made on every evaluation collection the capability names, with no recipe written by hand: held out (`held-out`,
purpose target), transfer, retention and negative control (`retention`: it must not be lost), efficiency and baseline
(measured only), and the sealed final collection through the capability's protected plan with `--final`. A collection
named for two kinds is evaluated once. Each evaluation measures the candidate against the base it was trained from
under the same agent, budget and environment, so the baseline is measured under the configuration the candidate is
evaluated under. `--promote` adds a promotion that releases the candidate only when every requirement of the
capability is met (`release` in the new run, each requirement judged in its `release.json`); `--requires retention`
narrows it to the purposes named (a release that requires only that nothing was lost), and the capability's retention
limit holds whatever it requires.

The command forks RUN, so everything it computed is reused and nothing is trained again; the new run (`RUN-evaluated`,
or `--out DIR`) keeps the generated recipe as its `recipe.yaml` and runs as a detached job. Each collection's plan is
written under `evaluations/CAPABILITY/`, named by its content, so a plan a run pinned never changes. `--plan` prints the
generated recipe and plans and starts nothing. Evaluating the new run's candidate again with the same seed (`--seed`,
printed when it is drawn) reuses the evaluations it holds: only what differs (another promotion, another seed) is
added.

```bash
splinter capability evaluate sed --candidate runs/sed-sft#lora --promote --plan
splinter capability evaluate sed --candidate runs/sed-sft#lora --promote --max-turns 8 --max-completion-tokens 8192
splinter capability evaluate sed --candidate runs/sed-sft-evaluated#lora --promote --requires retention
```

## Evaluate a run's candidates under another plan

`splinter eval RUN --plan PLAN --out DIR` runs every candidate of the run RUN under the
evaluation plan PLAN, a file of the task repository, and writes the result to DIR; the
plan's tasks, attempts, seed and significance level are the ones the plan states. Use it to
measure a candidate on tasks the run's own plan did not hold, such as a sealed plan. The
plan format and how the decision is made are in the [learning
factory](learning-factory.md#what-each-stage-guarantees).

`splinter eval` with nothing after it shows the anchor suite in force, and `--freeze FILE`
makes a file the next version of the suite. The suite and the file format are in the
[evaluation reference](../reference/evaluation.md#suites).

## Grade a model on a file of tasks

```bash
splinter eval --suite probes.jsonl
splinter eval --suite probes.jsonl --policy local:Qwen/Qwen3-0.6B
```

`eval --suite FILE` asks a model each task of a file in the anchor format, closed-book and
greedily, and grades the answer against the task's reference by code, so no judge is needed.
`--policy` names the model (default `policy:default`, what the default alias serves). The
report gives the accuracy over the tasks decided and every item with its answer and verdict,
and the evaluation is a recorded run. It measures and decides nothing: a candidate is released
by a run's gates, not by this.

## The exam

The exam (`splinter exam CANDIDATE`) measures
what the release gate's code-only grading cannot: whether a candidate gives, in
its own words, what a held-out task's reference says. It puts the same held-out
tasks to what the candidate continues (its parent release, else the base) and
to the candidate, closed-book. With `--prompt GOAL` the base is asked once more under the goal as one added system
line, and the candidate is also compared with that: training is worth what it
adds beyond telling the base what the goal is. With `--retrieve SOURCE-ID...` the candidate is
also asked with the passages of those sources that bear on each task shown
before it (as `ask --retrieve` does), compared with the candidate alone, and the
report says for how many tasks a retrieved passage overlaps the evidence the
task was written from: what retrieval found, apart from what the model made
of it. The sources hold the held-out letters too, so this measures access to
what the weights never saw, not recall of it. A judge compares each answer
with the reference, and code separately checks whether the answer states a
number, name or quotation the task's source does not hold. Before the judge
grades an arm it is calibrated on controls made from the tasks' own references
- each task's reference answering it, and another's answering it - which no
model wrote; a judge that cannot tell them apart grades nothing and the report
says it makes no claim. A task an arm gave no answer to counts as not done and
is reported as unanswered. The result is a paired sign test of the judged
results, in which tasks about one family of source text (two prints of a
letter, several questions about one document) count once, as the release gate's
improvement check counts them: a model that knows the letter gets all of its
questions right, so they are one piece of evidence; beside it, a bootstrap
interval of the candidate's gain per family (won 1, lost -1, tied 0), which is
what a result on a few families has to be read by. It never reaches a
training set. Each control the judge did not
judge as labelled is reported with the answer and the judge's reason, so a judge
that is not trusted can be seen failing.

## The powered exam

An exam of a few families cannot show a gain: the paired
tests above rest on as many units of evidence as families, which is a handful.
`exam-set create --families N` reserves the exam's families before anything is
generated or built; `--tasks-per-family` and, for a dev suite on its own families for choosing a
checkpoint, `--dev-families` and `--dev-tasks-per-family` size it. A family is a group of text parts that
print the same text (the groups a split uses, named by the least content digest
in them); a stable hash of the name chooses N of the examinable ones - long
enough to write tasks from, not so long that reserving them costs the run its
corpus, in a directory source, and not text the policy's own lineage was trained
on - and the run is refused, saying why, when the sources cannot spare that many
or reserving them would leave less to learn from than is examined. The text of a
reserved family in every edition is left out of the sources the run reads from
then on (the source records the parts as skipped, reserved), so no task, dataset
or passage index can hold it, and the exam is written from a source of the
reserved parts alone, with `--exam-tasks-per-family` tasks for each family, and
frozen under `<state>/exams/<id>/` with a ledger that refuses a changed manifest;
the manifest carries the tasks and the text they were written from, so loading it in
another state root installs the same exam there.
`splinter exam-set create` makes such an exam from sources apart from any
training run, clear of what the candidates named by `--not-trained-by` (and the
releases they continue) were trained on; `splinter exam CANDIDATE --exam-set`
puts a candidate to it. Four arms answer each task - the base, the base under the
prompt the candidate was trained under (the goal when it has none), the
candidate under the default prompt and the candidate under its own prompt - the
first answer greedy and the rest sampled (`--resamples`, three by default); a
family the candidate or a release it continues was trained on is left out. A
judge calibrated on controls from the tasks' references, and on harder wrong
answers (each task answered with the most similar reference of another family),
decodes greedily and judges each answer alone, shown only the task, the reference
and the answer: it cannot know which arm gave it or what was judged before. The
report keeps every answer and verdict of every arm so the analysis can be redone,
and for each pair of arms gives the per-task counts, the exact sign test over
tasks and over families, the difference in the share right and in the pass rate
over the samples with a family-clustered bootstrap interval, the same test over
answers of like length, the answers' lengths, the invented specifics, the number
of discordant tasks and the smallest difference the exam's own spread over
families could have shown at 80% power. The voice of each arm is also scored with
no judge, by the likelihood it gives the writer's own text of the reserved
families (brain's held-out scoring path). `splinter exam CANDIDATE --exam-set` runs this exam.

`splinter exam-set power` sizes an exam before it is paid for: it simulates the primary
comparison's test (the family-clustered interval of the difference above zero) under an assumed
effect, discordance and intraclass correlation, or under the discordance and clustering the
report of a pilot (`exam --pilot-families N`) estimated, and says how often the test finds the
effect and how often it finds one that is not there.

The judge is measured against a person, who has to supply the labels:
`exam-report labels-export` writes a sample of the exam's answers (400 by default)
stratified by arm, by what the judge said and by length, shuffled and blind to the arm, each
with the task and its reference passage and an empty `label`, and a key that keeps the arm and
the judge's verdict; the person fills each `label` with `right` or `wrong`, and `labels-import`
reports the agreement, Cohen's kappa, the share of what the judge called right that the person
called wrong and the reverse, agreement on short and on long answers and the length bias
(the judge grades each answer alone, so there is no position to favour). Nothing here makes up
a label. `exam-report memorisation` measures how much of each arm's answers is the training
text again - the share of 8, 13 and 20 word runs found in what the candidate was trained to
produce, the longest run, the answers quoting twenty words or more - so voice can be told from
memory; nearest-passage similarity and an authorship embedding are not measured.

## Choose how to improve

`splinter improve EXPERIMENT.toml...` measures each intervention an experiment names (more
samples, another episode protocol, retrieval, a candidate that a `model.train` stage kept, no
change) against the incumbent on the same target tasks and chooses the one with the greatest net value:
the one-sided lower confidence bound of the paired gain per family (Student's t over the families, at the
pricing's `confidence`, 0.95 unless named), times what a success is worth and how often it is used, less its one-time and per-use cost, or no change when none pays. Nothing is
applied. An intervention whose mechanism is not there yet is reported as not measured.
`--compare-fixed` shows what applying one intervention to every experiment would have come to.

A retrieval arm (`kind = "retrieval"`, `sources = ["SOURCE-ID", ...]`, `passages = N`) solves with
the incumbent, each task shown the passages of those stored sources that retrieval finds for its
own instruction; making the library is its one-time cost. The arms that train nothing are
measured before any trained candidate, and the report says what the decision means for
training: **permitted** only when a harness (`protocol`) or retrieval arm was measured and none of
the arms that train nothing is worth applying, **not needed** when one is (apply it instead), and
**not permitted** when neither a harness nor a retrieval arm was measured. `--decision FILE`
writes that for one experiment as a `splinter.improvement-decision/1` file. A recipe's
`model.train` stage that names it (`improvement: decisions/repair.json`, a repository file pinned
with the run's inputs) is refused when the recipe resolves unless the file permits training, so a
capability is trained only after the harness and retrieval were shown not to fix it.

`make qualify/list` shows the qualification matrix and the mandatory ablations
`scripts/qualify/qualify.py` runs as one recorded command.
