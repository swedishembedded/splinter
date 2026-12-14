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
  `waiting`, `running` or `failed`.
- `trials RUN --stage STAGE`: an attempt stage's trials (or an evaluation arm's, `eval-x/_arms/candidate`), by page,
  under `--filter`. Each item is the trial as committed, with its `seconds` and `tokens`.
- `trial RUN --stage STAGE --slot SLOT [--attempt N]`: one trial (the attempt that finished its slot, or an earlier
  one), with every attempt number kept for the slot and its trace read into steps: role, content, reasoning, tool
  calls with their arguments and the results that answered them, timestamps, usage, and whether a step was copied
  from another trajectory. `--page` pages the steps. A trace that does not read is reported as `trace_unreadable`.
- `records RUN --dataset NAME [--validation]`: a dataset stage's records by page. Each record comes with the
  provenance the dataset recorded: pass, slot, task, trace and the messages it supervises.
- `progress RUN --stage STAGE`: the steps brain reported while a training stage (`model.train` or `train.online`)
  trained. They come from its product when committed and from its working directory otherwise. A loss brain could not represent is absent, and a job
  restarted after a crash starts a new `segment`. Once the stage is committed, `checkpoints` holds the checkpoints its
  report records (step, training and monitoring loss) and the `selected_step` that became the candidate; it is `null`
  before then and for a trainer that monitored nothing.
- `evaluations RUN [--seed N]`: each evaluation's decision, arms, paired outcomes and the interval of the per-task
  difference, bootstrapped from the seed (drawn and printed when not given).
- `compare RUN RUN... [--seed N]`: the runs side by side, evaluation by evaluation (matched by stage id). Each run's
  side is the evaluation as `evaluations` reads it. Every pair of runs is either `comparable`, with its candidates'
  pass rates and the paired bootstrap interval of the mean per-task difference (right minus left) over the tasks both
  were measured on, or incomparable, with every `difference` and each side's value and no number paired: a run that
  lacks the evaluation (`evaluation`) or its recorded identity (`identity`), another task set (ids and contents,
  `task_set`), plan file (`evaluation_plan`), plan `seed`, `baseline` model or connection, base of the candidate
  (`candidate_base`), or protocol (`agent`, `arguments`, `files`, `budget`, `comparisons`, `environment`,
  `sandbox`, `executor`, `temperature`, `worker`).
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

A trial whose duration or tokens were not recorded matches no comparison on them.

## What is never returned

Every path read stays inside the run directory. A stage key, dataset name or trace path that is absolute, names `..`
or leads through a link out of the run is refused. A protected evaluation's product is sealed exam material: the
examiner's signed verdict and what it was handed. Every verb refuses that stage and anything under it, and
`evaluations` returns only the signed aggregate. No verb returns a task's files (its hidden tests or its solution)
or a trial's native files.
