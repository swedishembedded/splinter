<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Querying runs

`splinter query` reads factory run directories as typed, paginated data. With `--json` or `--yaml` it prints the
value itself, which is how a script or an agent runtime reads a run's state. They need neither the text output nor the
database schema. Without either flag it prints text for a person, with control characters in run content (task ids,
traces, tool output) replaced. A program gets the same reads from the SDK's `splinter_sdk::query` module.

```bash
splinter --json query project
splinter --json query runs runs/
splinter --yaml query stages runs/vim-g1
splinter --json query trials runs/vim-g1 --stage local --filter 'grade=failed duration>5m' --page 2 --page-size 20
splinter --json query trial runs/vim-g1 --stage local --slot local/train/001-first/0
splinter --json query records runs/vim-g1 --dataset sft
splinter --json query progress runs/vim-g1 --stage lora-r8
splinter --json query evaluations runs/vim-g1
splinter --json query events runs/vim-g1 --since 120
splinter --json query compare runs/vim-g1 runs/vim-g1-rank16
splinter --json query compute runs/vim-g1
splinter --json query loop runs/vim-loop
splinter --json query study studies/transfer.yaml --out runs/transfer
splinter --json query probe runs/vim-g1-epochs
```

## Verbs

- `project [DIR]`: the project in `DIR` (default: the working directory) as one value: what its `splinter.yaml`
  pins, with every path resolved (`run_roots`, `state`, `job_attempt_root`, `bindings`; a setting the file does not
  make is absent), the state root job records are read from, and every run found under its run roots with the
  verdict, reason and action `splinter project status` gives it, its stages and lease, and the latest job that runs
  its controller. A project in another directory cannot pin a state root other than the one in effect: run from that
  directory instead.
- `runs [DIR...]`: each run directory under the roots (default: the working directory), searched a few levels
  deep. Each run lists its recipe, its stages by state, when a stage last changed, its controller lease, whether
  it finished, and `read_from`: `database` when its controller runs on this host, `files` when it runs on another
  (or none ever did), as `stages` reads it too.
- `stages RUN`: each stage with its operation, its state (`planned`, `pending`, `running`, `completed`, `failed`),
  its `origin`, its start and end (Unix seconds, from the event log), its product digest and its rollout slots by
  state. `origin` says where the product came from: `ran` here, `reused` (already committed under its identity),
  `imported_by_fork` (with the `source` run), or `halted` (with the `reason`). A stage without a product is
  `waiting`, `running` or `failed`. `sealed` says the stage, or one it is part of, is a protected evaluation whose
  items every other verb refuses; `interactive` says people play it (`interactive: true`, `splinter play`).
  Read on another host than its controller's, the text form says first that it was read from the run's files.
- `trials RUN --stage STAGE [--arm baseline|candidate]`: an attempt stage's trials, by page, under `--filter`. Each
  item is the trial as committed, with its `seconds` and `tokens`. With `--arm`, `STAGE` is an evaluation and the
  trials are its arm's, read from the run's product store by the digest the evaluation's result names (an arm is not
  viewed in the run).
- `trial RUN --stage STAGE [--arm baseline|candidate] --slot SLOT [--attempt N]`: one trial (the attempt that finished its slot, or an earlier
  one), with every attempt number kept for the slot and its trace read into steps: role, content, reasoning, tool
  calls with their arguments and the results that answered them, timestamps, usage, whether a step was copied
  from another trajectory, and a person's `intervention` (a correction sent through the attempt's live session: its
  `source`, `delivery` and `sent_at`) with `after_intervention`, the step id of the latest one before each step.
  `--page` pages the steps. A trace that does not read is reported as `trace_unreadable`.
  The trace carries its `digest`, and each step its `message_id` (`DIGEST#STEP`), the same on every read: what an
  annotation of the message names it by (see [trajectory refinement](datasets.md#trajectory-refinement)).
- `records RUN --dataset NAME [--validation]`: a dataset stage's records by page. Each record comes with the
  provenance the dataset recorded: pass, slot, task, trace, the messages it supervises and, for each, the id of the
  trace step it renders (`supervised_steps`, `null` where none matched). A dataset made before its projection
  recorded steps has no `supervised_steps`; `query trial` on the record's pass and slot shows the steps to match
  by hand.
- `progress RUN --stage STAGE`: the steps brain reported while a training stage (`model.train` or `train.online`)
  trained. They come from its product when committed and from its working directory otherwise. A loss brain could not represent is absent, and a job
  restarted after a crash starts a new `segment`. Once the stage is committed, `checkpoints` holds the checkpoints its
  report records (step, training and monitoring loss) and the `selected_step` that became the candidate; it is `null`
  before then and for a trainer that monitored nothing.
- `evaluations RUN [--seed N]`: each evaluation's decision, arms, paired outcomes and the interval of the per-task
  difference, bootstrapped from the seed (drawn and printed when not given). An evaluation inside a workflow stage is
  listed under its expanded key (`g2.measured`, as `splinter plan --expanded` names it), of the candidate the workflow
  trained; the workflows are read from the task repository the run was started in, and when they no longer compile
  there only the recipe's own stages are read.
- `compare RUN RUN... [--seed N]`: the runs side by side, evaluation by evaluation (matched by stage id). Each run's
  side is the evaluation as `evaluations` reads it. Every pair of runs is either `comparable`, with its candidates'
  pass rates and the paired bootstrap interval of the mean per-task difference (right minus left) over the tasks both
  were measured on, or incomparable, with every `difference` and each side's value and no number paired: a run that
  lacks the evaluation (`evaluation`) or its recorded identity (`identity`), another task set (ids and contents,
  `task_set`), plan file (`evaluation_plan`), plan `seed`, `baseline` model or connection, base of the candidate
  (`candidate_base`), or protocol (`agent`, `arguments`, `files`, `budget`, `comparisons`, `environment`,
  `sandbox`, `executor`, `temperature`, `worker`).
- `loop DIR [--seed N]`: a loop's generations (`splinter loop run --out DIR`), by number: each `gN` run, whether it
  finished, its release (what it promoted, the champion it leaves, why), the release's `readings` (per candidate and
  purpose, its decision and difference: `target` is the generation's own held-out measurement, `retention` an
  earlier generation's held-out tasks), the evaluations `evaluations` reads for it, and its own held-out
  measurement as observed (`measurement`: the evaluation its release reads as `target`, a lineage generation's
  `gN.measured`). The text form prints that measurement, with its interval, in place of the release's `target`
  reading; where none is located, `measurement` is `null` and the reading stands.
- `study STUDY --out DIR [--seed N]`: a study's arms in its order, each cell with the axis values that make it, its
  run (`DIR/CELL`) once run, whether it finished, and its evaluations; a cell not run yet has no run.
- `probe RUN [--seed N]`: a probe's result read again from its run and the run it forked: the one knob whose value
  differs between their recipes, whether its variable moved, and each evaluation probe against control, as
  `splinter probe` reported it.
- `compute RUN`: where the run ran, as its records say; nothing is sampled live. `jobs`: each job of the state root
  that ran the run's controller (`run --detach`, `resume --detach`, `project recover`), with its launcher, the
  `workers` it asked for (`nodes`, `ranks_per_node`, `gpus_per_rank`) and every attempt's last recorded `state`,
  exit code and the `ranks` its launch started. `stages`: each committed training stage's devices as brain accounted
  for them (`devices`, `wall_seconds`, each phase's seconds, `device_seconds`). `servers`: each brain server a
  committed stage reached, as it said it was then (endpoint, build, backend, device report), with the stages that
  reached it. `baseline`: the run's `baseline-v1` record, read from `baseline.json` in the run directory, where
  `splinter --json baseline > RUN/baseline.json` keeps the one printed for a registered experiment. Each is
  `{ recorded: ... }`, or `{ absent: WHY }` when the run recorded nothing of the kind.
- `costs RUN`: what each candidate an evaluation measured cost, for a product's contribution calculation.
  `training`: its training stage's devices as `compute` reads them, or `{ absent: WHY }`. `inference`: its arm of
  every evaluation of it summed: `trials`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `cost_usd` (as the
  provider reported it) and `seconds`; a total is `null` when any trial it sums did not record its part, never a
  partial sum or `0`. A protected evaluation's trials are the examiner's and are not read: it is listed in
  `protected`.
- `events RUN [--since N] [--limit K]`: the event log from line `N`. Pass the printed `next` back as `--since` to
  follow it.

A listing is read a line at a time and returns `items`, `offset`, `limit`, `total` (how many matched) and `next`
(the offset of the next page, when there is one). A page holds at most 1000 items.

## Filters

A filter is terms separated by spaces, all of which must hold. Each term is `FIELD OP VALUE` with no space inside:

| field | operators | value |
|---|---|---|
| `grade` | `=` `!=` | `passed`, `failed` (counted, not passed) or `uncounted` |
| `status` | `=` `!=` | how the trial ended: `graded`, `timeout`, `model_error`, ... |
| `task`, `model` | `=` `!=` `~` (contains) | text |
| `guided` | `=` `!=` | `true` or `false` |
| `duration` | `<` `<=` `>` `>=` `=` `!=` | seconds, or a number with `s`, `m` or `h` |
| `tokens` | `<` `<=` `>` `>=` `=` `!=` | prompt plus completion tokens |
| `interventions` | `<` `<=` `>` `>=` `=` `!=` | corrections a person sent through the attempt's live session |

A trial whose duration, tokens or interventions were not recorded matches no comparison on them
(`interventions>0` lists the trials a person corrected while they ran).

## Saved views

A saved view is a named query kept in the project as YAML, `views/NAME.yaml`, so a person, a script and the workbench
ask it the same way:

```yaml
schema: splinter.view/v1
name: failures
kind: trials                  # trials, records or stages
runs: [runs/vim-g1]           # run directories in the project; every run under its run roots when absent
recipe: vim-mastery           # only runs of this recipe
stage: local                  # trials: the attempt stage or evaluation arm
filter: grade=failed duration>5m
sort: [-duration, slot]       # columns, `-` for descending
columns: [run, slot, grade, duration, tokens]
```

A records view names its `dataset` (and `validation: true` for that split) instead of a stage; only a trials view
takes a `filter`, in the grammar above. The columns are `run`, `slot`, `grade`, `duration`, `tokens`, `model`,
`stage`, `task`, `attempt`, `status` and `guided` for trials; `run`, `line`, `slot`, `task`, `supervised`, `dataset`,
`split` and `pass` for records; `run`, `key`, `operation`, `state`, `origin`, `started`, `finished` and `product` for
stages. The first five or six are shown when a view names none.

```bash
splinter query view save failures --kind trials --stage local --filter 'grade=failed' --sort=-duration --column slot --column duration
splinter query view list
splinter query view show failures
splinter --json query view run failures --page 2
```

`save` checks the whole view first (its schema and name, a run path that is not inside the project, a filter that
does not parse, a column its kind has not) and writes it beside its place before renaming it over a view of that
name, so a view is saved whole or not at all. `list` names a file that does not load with why. `run` reads each run
through the verbs above, in the order the runs are found, and returns each row's cells in the view's columns with the
item itself; a run without the stage or dataset adds no rows, a value that was not recorded is `null` and sorts last
in either direction. The SDK's `splinter_sdk::query::views` does the same.

## What is never returned

Every path read stays inside the run directory. A stage key, dataset name or trace path that is absolute, names `..`
or leads through a link out of the run is refused. A protected evaluation's product is sealed exam material: the
examiner's signed verdict and what it was handed. Every verb refuses that stage and anything under it, and
`evaluations` returns only the signed aggregate. No verb returns a task's files (its hidden tests or its solution)
or a trial's native files.
