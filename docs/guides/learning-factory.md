<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# The learning factory

A recipe in a task repository says what an experiment does: which tasks, which
agents on which models attempt them, which trials become training data, which
candidates are trained, and how each is judged. `splinter run` carries the whole
recipe out into a run directory, and runs it again without repeating anything:
every stage whose inputs did not change is reused.

```sh
cd bench                                   # the task repository
splinter generate collections/vim-headless-mastery.yaml
splinter validate recipes/vim-hosted-sft.yaml
splinter plan recipes/vim-hosted-sft.yaml
splinter run recipes/vim-hosted-sft.yaml --out runs/vim-hosted-sft
splinter status runs/vim-hosted-sft
splinter inspect runs/vim-hosted-sft --stage sft
splinter inspect runs/vim-hosted-sft --stage hosted --viewer harbor
splinter verify runs/vim-hosted-sft
splinter report runs/vim-hosted-sft
```

## Starting from an empty project

`splinter init DIR` writes an empty project into a directory: its `splinter.yaml`, the task
collection its tasks join (`collections/tasks.yaml`, over `tasks/`), the environment they run in
(`environments/default.yaml` and the Dockerfile of its image), and the empty `capabilities/` and
`tasks/` directories. It writes no recipe: a task is added, checked and run without one (see
[Tasks](../reference/tasks.md#project-tasks)). Like a template, it writes over no file. `splinter`
alone opens the workbench there.

```sh
splinter init my-project
cd my-project && splinter project status
```

## Starting from a template

`splinter templates` lists the task repositories Splinter can write as a
starting point, each working as written: its recipes, the collection, tasks,
environment and plans they name. `splinter init --template NAME DIR` writes
one into a directory and writes over no file; it refuses, naming the files,
before writing any. `repository-practice` ships an example project, which `init` makes a git
repository of and names by its commit in the recipe.

| Template | What its recipe does |
|---|---|
| `learning` | a domain written by hand with no code: an environment, its documentation, exams written one task per file, and one recipe on the standard workflows (practice authored outcome first, an SFT arm, the exams) |
| `agent-sft` | a model learns a task collection from its own verified attempts |
| `document-learning` | a model learns what documents say: one stage on `std:learning.documents@1`, a catalogue of task kinds to edit and a small corpus (the [guide](documents.md)) |
| `generations` | a generation of a model, promoted only when it improves, transfers and retains |
| `harness-search` | the harness that verifiably beats a baseline, among its mutations |
| `repository-practice` | a model learns a repository from its own tests, by faults seeded into it |

```sh
splinter init --template learning my-domain     # start a new domain here
cd my-domain && splinter validate recipes/learn.yaml
```

## What a run needs on this machine

- **The execution worker.** `make worker/install` in Splinter's checkout installs
  `splinter-harbor-worker` (Harbor's job API, pinned) into `workers/harbor/.venv`;
  put its `bin/` on `PATH` or name the program with `--harbor-worker`. The agents'
  executables, the confining launcher and the gateway's address are named with
  `--sven-bin`, `--claude-bin`, `--codex-bin`, `--confine-bin` and `--gateway-host`
  ([the execution worker](../getting-started/configuration.md#the-execution-worker)).
- **Connections**: how each model is reached. The task repository's
  `connections.yaml` gives them for every machine; the `connections:` section
  of this machine's configuration file
  ([`splinter config`](../getting-started/configuration.md#machine-settings))
  overrides any of them by name. A credential is named by the file that holds
  it (`token: "file:/ABSOLUTE/PATH"`, the key as the file's one word), never
  written in either file; the worker reads the file when it routes the agent's
  requests. The `brain` connection names none: it is asked with the key Splinter
  was given as `--brain-key-file`, which Splinter writes for the worker as a file
  only its user can read, in the run's own directory for the length of one batch
  (never in a product, never in a specification or an identity), so a brain server
  started with `--api-key-file` needs no more than that. A model whose connection neither file defines is
  refused, naming the files read. A connection that only the repository's file
  gives a credential is refused too: a credential is the machine's to give.

```yaml
connections:
  brain: { protocol: openai, url: "http://127.0.0.1:8990/v1" }
  hosted: { protocol: openai, url: "https://example.invalid/v1", token: "file:/etc/splinter/hosted.key" }
```

On the machine, the same connections are set with
`splinter config set connections.hosted '{protocol: openai, url: "https://example.invalid/v1", token: "file:/etc/splinter/hosted.key"}'`.

- **brain**, for a recipe that trains or evaluates: `--brain-endpoint URL` with
  `--brain-artifact-store DIR` and `--brain-adapter-dir DIR` (or
  `--brain-adapter-manifest FILE`).

## The recipe

A recipe (`splinter.recipe/v2`) is a graph of stages over typed products. It
names its inputs (files of the repository), binds model roles, and lists stages:
each names the operation it `uses`, binds the operation's inputs to products of
the recipe (`$inputs.NAME`) or of stages above it (`$stages.ID.PORT`), and gives
the operation's parameters under `with:`. A stage's id is its key in the run. A
stage may also say `after: [ID, ...]`: stages above it that it waits for and
binds nothing of. `after` is an ordering only, so it is no part of the stage's
identity: what the stages it waits for made does not change what it computes. A
stage that a false `when:` left out is not waited for, and a stage whose product
ended the run (below) is never followed by one that waits for it. An `after` on
a stage that uses a subrecipe waits for every stage the subrecipe expanded into.

```yaml
schema: splinter.recipe/v2
name: vim-mastery
inputs:
  course: { kind: files, path: collections/vim-headless-mastery.yaml }
models:
  student: "brain:Qwen/Qwen3-4B"
  teacher: "hosted:deepseek/deepseek-v4.1-flash"
stages:
  - id: tasks
    uses: tasks.pin
    inputs: { collection: $inputs.course }
    with: { split: train }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim/environment.yaml,
            attempts: 4, seed: 1 }
  - id: hosted
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts] }
    with: { agent: sven, model: teacher, environment: environments/vim/environment.yaml,
            attempts: 4, seed: 2 }
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts, $stages.hosted.attempts] }
    with: { target: student, seed: 3 }
  - id: lora-r16
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, params: { rank: 16, steps: 500 }, seed: 4 }
  - id: eval-r16
    uses: evaluation
    inputs: { candidate: $stages.lora-r16.model }
    with: { plan: eval/vim-dev.yaml, agent: sven, baseline: student }
  - id: release
    uses: promotion
    inputs: { evaluations: [$stages.eval-r16.evaluation] }
    with: { promote: false }
outputs: { dataset: $stages.sft.dataset }
```

| operation | inputs | output |
|---|---|---|
| `tasks.pin` | `collection` (a recipe input) | `tasks` |
| `attempt.collect` | `tasks`, `unsolved_by` (attempts, optional) | `attempts` |
| `attempt.import` | `tasks`, `jobs` (Harbor job directories, recipe inputs) | `attempts` |
| `dataset.import` | `records` (a recipe input, or a stage's `files` product) | `dataset` |
| `dataset.project` | `attempts`, `answers` (one or more of either), `tasks` (optional) | `dataset` |
| `dataset.extend` | `base`, `candidates` (datasets) | `dataset` |
| `dataset.floor` | `dataset` | `floor` (files) |
| `dataset.text` | `documents` (a recipe input, or the product of a stage) | `dataset` |
| `dataset.sessions` | `sessions` (a recipe input, or the product of a stage), `reasons` (the products of `agent` stages, optional) | `dataset` |
| `sessions.corrections` | `sessions` | `corrections` (files) |
| `dataset.export` | `dataset` | `export` (files) |
| `harness.search` | `tasks` | `harness` |
| `task.mutate` | (a repository and a commit) | `tasks` |
| `model.train` | `dataset`, `replay` (optional), `start` (a model, optional) | `model` |
| `model.fit` | `data` (files, any number), `start` (a model, optional) | `model` |
| `model.assess` | `candidate` (a model), `companion` (a model, optional), `data` (files, any number) | `evaluation` |
| `model.select` | `candidates` (models, one or more), `evaluations` (one or more) | `model` |
| `vision.pack` | `dataset` (files) | `shard` |
| `vision.merge` | `sources` (files, one or more) | `shard` |
| `vision.score` | `truth` (files), `predictions` (an evaluation) | `score` |
| `evaluation` | `candidate` (a model), `tasks` (optional) | `evaluation` |
| `evaluation.paired` | `candidate` (a model), `baseline`, `answers` (answers of `answer.collect`) | `evaluation` |
| `promotion` | `evaluations` (one or more) | `release` |
| `agent` | `input` (files, one or more) | `output` |
| `harness` | `input` (files, any number) | `output` |
| `attempts.failures` | `tasks`, `attempts` (one or more) | `failures` |
| `dataset.rlvr` | `tasks`, `attempts` (one or more) | `tasks` |
| `train.online` | `tasks`, `start` (a model, optional) | `model` |
| `source.prepare` | `documents` (files, one or more) | `corpus` |
| `source.split` | `corpus` | `corpus` |
| `collection.flatten` | `collections` | `collection` |
| `task.split` | `tasks` | `tasks` |
| `task.anchor` | `dataset` (optional) | `tasks` |
| `source.ingest` | `documents` (files) | `sections` |
| `source.sessions` | `sessions` (files) | `sections` |
| `knowledge.admit` | `sections`, `proposals` | `knowledge` |
| `knowledge.query` | `sections` | `passages` |
| `task.generate` | `documents` (one or more) | `tasks` |
| `answer.collect` | `task`, `calibration` (optional), `candidate` (a model, optional), `completes` (optional) | `answers` |
| `task.gradable` | `tasks`, `calibration` (optional) | `tasks` |
| `judge.calibrate` | `answers` (one or more) | `calibration` |
| `curation.grade` | `trajectory` (one curation item per `foreach` item) | `grade` |
| `curation.propose` | `trajectory` (one curation item per `foreach` item) | `proposal` |
| `counterfactual.propose` | `trajectory` (one trajectory item per `foreach` item) | `proposal` |
| `counterfactual.apply` | `trajectory` (one trajectory item per `foreach` item) | `counterfactual` |
| `environment.build` | `documents` (optional) | `environments` |
| `environment.qualify` | `environments`, `attempts` | `environments` |
| `tasks.select` | `tasks`, `attempts` (one or more) | `selected` |
| `practice.propose` | `proposals` (agent products, one or more) | `tasks` |
| `practice.reproduce` | `proposals` (agent products, one or more) | `tasks` |
| `practice.describe` | `reproduce`, `attempts` (one or more) | `items` |
| `practice.final` | `items`, `descriptions` (an agent product) | `tasks` |

A stage consumes only stages above it, so a recipe reads top to bottom and runs
in that order. A stage that `uses: recipe` (`with: { recipe: PATH }`) is a
subrecipe: its stages join the graph under the stage's id (`book.sft`), its
inputs bound to the stage's and its outputs the stage's ports ([workflows](#workflows)). Each candidate's
evaluation is a stage; several evaluations of one experiment state how the
plan's significance level is shared (`comparisons: N`), and those with the same
baseline and plan share one baseline arm, run once.

`splinter plan --expanded RECIPE` shows what the run computes, stage by
stage, after every subrecipe is expanded: each stage's resolved parameters,
the sources bound to each of its inputs and its fan-out.

Unknown operations, ports and parameters are refused, every seed is written
down, and `splinter validate` reports every problem at once: a missing file, a
model role with no connection, a reference to a stage below, a product of the
wrong kind, a credential written as a literal.

- **Collections** name a directory of Harbor tasks, and optionally the command
  that compiles them (`generate:`, which `splinter generate` runs).
- **Environments** say what the sandbox must enforce - resources, read-only
  mounts, the network and the least `isolation` (`strong`, `confined` or `any`) -
  and leave the sandbox to the machine: with no `provider` (`auto`) the worker
  picks the strongest it has that enforces all of it: `docker`, then `userns`,
  then `confined` (proot under Landlock and seccomp through `splinter-confine`:
  reads limited to the system directories, the task's image and its mounts,
  writes and the network confined, the host's processes still visible), then
  plain `proot` (open network only). The same recipe runs on a
  full machine and in a hardened container; each trial records the sandbox it
  ran in and what it enforced, the run report lists them per pass, and an
  environment no sandbox here can honour is refused, never run weaker. A
  toolchain the machine has (a Zephyr tree, an SDK, an emulator) is a
  `machine_mounts: [{ name: zephyr, target: /toolchains/zephyr }]` entry, always
  read-only: each machine says in its configuration where it keeps it and
  which of its files identify it, and an attempt depends on that identity,
  never on the path, so the same toolchain makes the same products on any
  machine and an upgraded one makes new ones. A machine that has no such
  mount is refused, naming it.
- **Import stages** (`attempt.import`) read the trials of Harbor jobs run
  elsewhere as attempts and run nothing ([below](#importing-harbor-jobs)).
- **Attempt stages** (`attempt.collect`) name an agent and its own argv (`args`, passed as given,
  never through a shell), the files those arguments refer to, an appended system
  prompt, environment variables (`env:NAME` passes this machine's variable), a
  model role or none (the agent's own provider), attempts, retries and seed. A
  stage given `unsolved_by` runs only the tasks those stages left unsolved, frozen
  when it starts. A pass with `interactive: true` is played by people (below). Each
  attempt of sven's conversation serves its session live, for a person to follow
  and correct while it runs ([below](#live-attempts)); `live: false` turns that
  off, and an evaluation's arms never serve one. A pass
  with `hint: solution` works each task from the run's own copy of it whose
  instruction carries the task's reference solution (`solution/solve.sh`), in
  the task's own sandbox and graded by its own verifier (below).

## Tasks written as one file

A task can be written by hand as one YAML file in a collection's root, beside
or instead of Harbor task directories. Its id is its path without `.yaml`
(`train/dedupe`), its split the first segment:

```yaml
# tasks/edit/train/dedupe.yaml
schema: splinter.task/v1
environment: environments/edit/environment.yaml
instruction: Remove the duplicate lines of names.txt, keeping the first of each.
initial:
  files: { names.txt: "Alice\nBob\nAlice\n" }
expected:
  files: { names.txt: "Alice\nBob\n" }
solution:
  script: awk '!seen[$0]++' names.txt > n && mv n names.txt
family: deduplication
```

Pinning compiles it into the Harbor task the worker runs, so its digest is
that of what runs: the instruction, `task.toml` (name, family, `metadata`,
`limits`), the environment's image with the initial files copied into its
workspace, the verifier and the reference solution (commands run in the
workspace, or a whole script when it begins with `#!`). A program that writes
tasks may write a manifest as JSON, which is YAML too, so every byte of a file
(a carriage return, a tab) is kept as written. The files verifier passes
a workspace holding exactly the expected files, byte for byte; a task that
judges otherwise names a command (`verify: { command: { run: ./check.sh,
directory: checks } }`, the directory copied beside it, or its files given
inline as `files: { check.sh: ... }`, which keeps a generated task in its one
file) that writes the reward to `/logs/verifier/reward.txt`. Either runs after the agent, from files it
never saw. The environment says what such a task runs in:

```yaml
# environments/edit/environment.yaml
schema: splinter.environment/v1
isolation: confined
image:
  dockerfile: Dockerfile          # beside this file; Splinter appends the workspace copy
  context: [tool.py]              # the files the Dockerfile copies
  workspace: /workspace/repo      # the default
tools:
  - { name: edit, command: python3, args: [/usr/local/lib/tool.py] }   # MCP servers over stdio
```

## Workflows

A recipe meant to be used by others is a workflow: it declares its parameters
and leaves the paths of its inputs to its caller. A stage instantiates it with
the values of its parameters, the recipe's roles its own roles stand for, and
the products bound to its inputs; the same workflow used twice is two sets of
stages, each under its stage's id.

```yaml
# workflows/sft-arm.yaml
schema: splinter.recipe/v2
name: sft-arm
params:
  seed: { type: integer }
  per_task: { type: integer, default: null }   # null: the key is left out
inputs:
  attempts: { kind: attempts }                 # no path: the caller binds it
  tasks: { kind: tasks }
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - id: sft
    uses: dataset.project
    inputs: { attempts: $inputs.attempts, tasks: $inputs.tasks }
    with: { target: student, seed: 4, per_task: $params.per_task }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, seed: $params.seed }
outputs: { model: $stages.lora.model }
```

```yaml
  - id: arm-b
    uses: recipe
    inputs: { attempts: [$stages.local.attempts, $stages.hosted.attempts], tasks: $stages.tasks.tasks }
    with: { recipe: workflows/sft-arm.yaml, params: { seed: 1 }, models: { student: small } }
```

`$params.NAME` stands for the parameter's whole value wherever it is a value
in `with:`, never part of a string. Bound to an input, a parameter holds the
references that input is bound to (`default: [$stages.local.attempts]`), so a
parameter can also choose what a stage consumes. A parameter whose value is null leaves out
the key or list element that names it, so one workflow covers a stage with and
without an optional setting. A parameter without a `default` must be given;
one given with another type, a parameter the workflow does not declare, a role
bound to a role the recipe does not have and an input left unbound are each
refused by name. A recipe run on its own takes each parameter's default, so a
parameter there needs one.

A stage with `when: $params.NAME` (a boolean parameter, or `true` or `false`, or
a list of them, all of which must hold) is part of the graph only when it holds:
one recipe then covers an arm with and without an extra measurement. A stage
left out computes nothing, and an output of it, of a recipe or of a workflow, is
left out with it. A stage that consumes it is refused, except through an input
the operation declares optional (the `start` of `model.train`), which is then
simply unbound. `splinter plan --expanded` shows every stage with
the values it was instantiated with.

## Standard workflows

Splinter ships workflows for the steps most experiments share, so a recipe
instantiates them instead of writing their stages out. `splinter workflows`
lists them; `splinter workflows NAME` prints one, an ordinary recipe that can
be read, copied and changed like any other. A standard workflow's concurrency parameters
are unset unless given, so the machine's `execution.concurrency` decides how
many run at once; a fan-out whose items ask a model and that no one configures
runs 16 items at once, the width brain serves by default, and any other
fan-out one at a time. That bounds the threads of a stage, not the requests a
server is asked: each model is declared to decode as many requests together as an
endpoint is asked at once (16, or the width `--attempt-concurrency` names), and every
stage of a run that asks the same endpoint shares that many requests, so several
stages and their items together never queue more at a server than its slots. A stage names one as
`std:NAME@VERSION`; a version is never changed once published, so a recipe
computes the same graph on every later build.

| Workflow | What it does |
|---|---|
| `std:experience.student-teacher@1` | pins a collection's split, has the oracle prove each task by its reference solution, then has a student and a teacher attempt the proven tasks |
| `std:learning.sft@1` | splits authored tasks by a seeded holdout, projects the verified attempts on the practice side into a dataset, trains an adapter, and measures it on exams and on the held-out tasks |
| `std:curriculum.frontier@1` | the tasks a model can just learn: it is probed on a collection's split, and the tasks it passes sometimes are kept and pinned, the strongest learning signal first (below) |
| `std:practice.forward@1` | practice from documentation, proposed whole (request, start and expected files) and kept when the teacher solved it (below) |
| `std:practice.outcome-first@1` | practice from documentation for an environment whose state is files: outcomes proposed, proven reachable by the teacher, asked for last (below) |
| `std:learning.generation@1` | one later generation of a loop: new practice authored by the workflow given, attempted by the champion and the teacher; the teacher's attempts the new dataset, the champion's replay beside every earlier dataset; the candidate continues the champion and is measured against it (the release and the retention measurements on earlier generations are the caller's) |
| `std:learning.documents@1` | the one command from documents to datasets, exports and a trained, measured, released candidate; the five below, composed (see [Learn from documents](documents.md)) |
| `std:corpus.prepare@1` | documents deduplicated into families, labelled with their terms and partitioned by family into `train`, `validation` and `transfer` sides |
| `std:knowledge.tasks@1` | closed-book tasks generated from each document in a stage of its own, flattened, and split into practice and exam |
| `std:knowledge.experience@1` | the student's closed-book answers, the teacher's answers shown the evidence and graded by code, the judge's calibration against both, and the teacher's answers again where only the judge can grade |
| `std:knowledge.datasets@1` | the supervised, continued-pretraining, preference and policy-gradient datasets and the portable exports |
| `std:knowledge.assessment@2` | a candidate against its base on the exam, on unseen documents and on retention tasks given as inputs with the base's answers to them, as three paired comparisons; `@1` builds and answers the retention tasks itself |
| `std:assessment.retention@1` | measures a candidate against its baseline on tasks it must not have forgotten |
| `std:assessment.independent@1` | has a candidate examined by the examiner a protected plan names: its sealed tasks are never the learner's, and its verdict counts only signed and about this candidate |

```yaml
  - id: experience
    uses: recipe
    inputs: { collection: $stages.made.tasks }
    with:
      recipe: std:experience.student-teacher@1
      params: { environment: environments/vim/environment.yaml, oracle_seed: 1,
                student_attempts: 8, student_seed: 21, teacher_attempts: 4, teacher_seed: 22 }
      models: { teacher: author }
```

## Binding a recipe at invocation

A recipe leaves to whoever runs it what is theirs to decide: a parameter
without a default, a model role left `~`, and an input declared without a path.
`validate`, `plan`, `run` and `fork` take the values as flags. The recipe may
also be a standard workflow (`std:NAME@N`), which runs on its own with the
working directory as its repository, once everything it leaves open is bound
(an agent profile left `~` is stated by a recipe, never bound by a flag; the
workflows that learn from documents need none).

```bash
splinter run recipes/read.yaml --out runs/read \
  --input docs=/archive/contracts --model judge=hosted:org/judge --param passages=2
```

| Flag | Binds |
|---|---|
| `--param NAME=VALUE` | a parameter's value, read as YAML and checked against the type the recipe declares |
| `--model ROLE=CONNECTION:MODEL` | a model role, replacing the one the recipe gives or leaves `~` |
| `--input NAME=PATH` | an input declared without a path, to a file or directory of this machine; repeat the flag to bind several paths |
| `--bindings FILE` | all three from a `splinter.bindings/v1` file, YAML or JSON |

```yaml
schema: splinter.bindings/v1
inputs: { documents: [/archive/contracts, /archive/policies] }
models: { student: "brain:Qwen/Qwen3-4B" }
params: { train: false }
```

The recipe's own values come first, then the file's, then the flags'; a flag
that repeats a key of the file wins. Every problem with the bindings is
reported at once, before anything runs: a parameter, role or input the recipe
does not have, a value of the wrong type, an input the recipe already gives a
repository path, and everything the recipe leaves open that is not bound.
The one exception is a seed: an integer parameter named `seed` or ending in
`_seed`, left without a default and not bound, is drawn, printed
(`no --param seed given, using seed N (pass --param seed=N to reproduce)`) and
written into the bound recipe, so a run never repeats by accident and can always
be repeated.

A bound recipe is the recipe stating the same values: the run keeps it as
`recipe.yaml`, so `resume`, `fork`, `verify` and every identity work without
the flags. A recipe can never name a path outside its repository; only the
person at the command line can, with `--input`. An input bound that way is
copied into the run (never linked or read in place), one entry per path under
the last component of the path, and pinned in the lock as `input:NAME` by the
digest of the copy. The run's `origin.json` records the canonical paths. A
symbolic link in the input is refused, as is a path inside the run directory
and two paths of the same name. A resume refuses an input that changed since
the run started; when the path is gone altogether, it continues from the copy
the run committed.

An input bound this way is a `files` product for the stages that consume
products (`source.prepare`, `source.ingest`, `task.generate`, `dataset.text`,
`agent` over its items, ...). A stage that reads a repository path itself
(`tasks.pin`'s collection, `dataset.import`, Harbor job directories) needs an
input with a path.

## Studies

An experiment of several arms and seeds is one recipe whose parameters say
what an arm changes, and a study that names the values of each:

```yaml
schema: splinter.study/v1
name: transfer
recipe: recipes/arm.yaml
matrix:
  arm:
    b: {}
    c: { per_task: 1, prefer: fewest-actions }
    s: { training: [$stages.experience.student] }
  seed:
    s1: { train_seed: 1 }
    s2: { train_seed: 2 }
```

The cells are the product of the axes in the order written (`b-s1`, `b-s2`,
`c-s1`, ...). Each is the recipe with the cell's values as its parameters'
defaults, so a cell's run is an ordinary run that resumes, forks and reports
like any other. `splinter study plan STUDY` lists the cells and checks each
(`--expanded --cell CELL` shows one cell stage by stage);
`splinter study run STUDY --out DIR` runs them in order into `DIR/CELL`, each
a fork of the cells already run, so what they share - the authored tasks and
the attempts on them, when no arm changes them - is computed once and is the
same pinned product in every arm. `--cell NAME` runs only the cells named; a
study's `reuse:` names earlier runs every cell forks from. `cells:` sets
further parameters of single cells by name, never one an axis sets - a
measurement only some arms make:

```yaml
cells:
  c-s1: { retention: true }
```

## Practice from documentation, with no code

`std:practice.outcome-first@1` makes verified practice tasks for any
environment whose state is files, from its documentation alone. Per section,
the author proposes outcomes - start files, the files wanted at the end, a
goal and private notes of the changes, never commands
(`std:schemas/outcomes@1.json`). `practice.reproduce` makes each outcome that
passes its shape checks a reproduce task (make the files exactly the target
shown); the teacher attempts them; `practice.describe` keeps the outcomes an
attempt reached, and the author, shown each, writes the request a person would
make (`std:schemas/request@1.json`). `practice.final` makes each request over
its start files, graded against its target, a task manifest, and refuses a
request that quotes a line of the target or says too little. Its reference
solution writes the target: reaching it was proven by the attempt, and the
oracle running it proves the image builds and the verifier accepts the target.
Every refusal is kept with its reason (`refused.jsonl`).

```yaml
  - { id: sections, uses: source.ingest, inputs: { documents: $inputs.docs } }
  - id: practice
    uses: recipe
    inputs: { sections: $stages.sections.sections }
    with:
      recipe: std:practice.outcome-first@1
      models: { author: teacher }
      params: { environment: environments/edit/environment.yaml, reproduce_seed: 1 }
```

`std:practice.forward@1` is the shorter road: the author proposes whole tasks
(`std:schemas/tasks@1.json`: the request, the start files, the expected files),
`practice.propose` refuses one that changes nothing, breaks its bounds or
whose request quotes its answer, and the teacher's attempts decide the rest:
`tasks.select` with `keep_mastered: true` keeps every task an attempt solved.
Outcome first costs a second model call per task and asks for the request
only once the result is proven; forward trusts the author's request and lets
the attempts prove it.

The prompts are Splinter's own (`std:prompts/propose-outcomes@1.md`,
`std:prompts/describe@1.md`) unless `propose` and `describe` name the
environment's. Any stage may name a standard file as `std:PATH` wherever it
names a file of the repository.

## A curriculum: what a model can just learn

Training on what a model always solves teaches it nothing, and on what it never
solves gives it nothing to imitate. `tasks.select` keeps, of a pinned
collection, the tasks whose pass rate among the attempts given lies in a band
(`above: 0.0`, `below: 1.0` by default: passed sometimes, not always), ordered
by their learning signal (the expected reward variance of each task's Beta
posterior, the measure the online frontier draws by), at most `per_family` of
one family and `limit` in all. `selection.json` records every task's counts,
signal and why it was kept or left out; `keep_mastered: true` keeps the tasks
every attempt solved too, which is what admission (solved at least once) asks. `std:curriculum.frontier@1` probes the
model on a collection's split, selects and pins the result:

```yaml
  - id: frontier
    uses: recipe
    inputs: { collection: $stages.practice.tasks }
    with:
      recipe: std:curriculum.frontier@1
      models: { model: student }
      agents: { agent: chat }
      params: { environment: environments/edit/environment.yaml, probe_seed: 1, per_family: 20 }
```

## Loops that run until the evidence says stop

A loop with no fixed number of generations is written once, as a lineage
(`splinter.lineage/v1`): the recipe of the generations so far, where it leaves
off (its last generation's number and release, every dataset and every
held-out set so far), the workflow each further generation instantiates and
how to bind it, and when to stop.

```yaml
schema: splinter.lineage/v1
name: vim-loop
recipe: recipes/loop.yaml
from: { generation: 3, release: release-g3,
        replay: [$stages.arm.dataset, $stages.g2.dataset, $stages.g3.dataset],
        held_out: [$stages.arm.held_out, $stages.g2.held_out, $stages.g3.held_out] }
generation:
  workflow: std:learning.generation@1
  inputs: { sections: $stages.sections.sections, exams: $stages.exams.tasks }
  models: { teacher: author }
  params: { ... }                                  # the same in every generation
  seeds: { champion_seed: 61, teacher_seed: 62 }    # the next generation's
  seed_step: 10                                     # what each grows by per generation
  retention: { plan: eval/unseen.yaml, profile: student }
  promotion: { requires: [target, retention] }
stop: { generations: 6, unpromoted: 2, hours: 500 }
```

Generation `N` adds the workflow as stage `gN`, its champion the release
before (`champion:.#release-g(N-1)`), its replay every earlier dataset; a
retention evaluation of its candidate on every earlier held-out set; and its
release. `splinter loop plan FILE --generations K` prints the recipe K
generations on; `splinter loop run FILE --from RUN --out DIR` runs each
generation into `DIR/gN` as a fork of the one before (the first of `RUN`, a
finished run of the recipe) until `stop` says: after `generations` added,
once `unpromoted` generations in a row promoted nothing, or once the
generations run took `hours` as the controller measured them, or once their
training jobs held `gpu_hours` device-hours as brain accounted them (each job's
devices times the time it ran on them, its wait for a card left out; every
candidate records its `device_seconds` and brain's `account` in its report).
The generation under way finishes. Run again, it resumes.

## Agent profiles

How an agent works - its runtime, arguments, the files they name, the system
prompt, the budget - is usually the same for every stage that runs it. State
it once under `agents:` and name it from each stage with `profile:`; the
profile's settings join the stage's own:

```yaml
agents:
  chat:
    agent: sven
    thinking: false
    system_prompt: prompts/agent.md
    budget: { completion_tokens: 16384, turns: 60 }
stages:
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { profile: chat, model: student, environment: environments/vim/environment.yaml,
            attempts: 4, seed: 1 }
  - id: eval
    uses: evaluation
    inputs: { candidate: $stages.lora.model }
    with: { profile: chat, plan: eval/vim-dev.yaml, baseline: student }
```

How the agent samples is stated as what it means, `sampling: { temperature:
0.7, top_p: 0.8, top_k: 20 }` (on a profile, an attempt stage or an
evaluation): sven is given the flags after the stage's own `args`, an agent
whose flags Splinter does not know refuses it, and so does a stage that also
spells one of those flags in `args`. Whether the model reasons first is
`thinking: true|false`, and a budget's `turns` is a limit the agent keeps to,
not only one a trial is judged against afterwards. Sven reads both only from
its configuration file, so Splinter writes one: the file the profile names
with `--config` (one of its `files`), if any, with `model.enable_thinking`
and `agent.max_tool_rounds` set. It is published to the worker as
`agent/sven-DIGEST.yaml` and pinned by its digest like the profile's files.
A setting the profile's file also states is refused; another agent takes no
`thinking`, and its budget is judged after each trial.

A setting given by both the profile and the stage is refused, never one
silently winning. A profile names no model: the model is what stages vary (a
candidate against its baseline), so each stage names its own. A workflow
declares the profiles it needs as `agents: { chat: ~ }`, and its caller binds
each to one of its own with `with: { agents: { chat: OUTER } }` (by default the
profile of the same name).

## Training records made elsewhere

A published dataset of chat records trains without being rebuilt from trials. A `dataset.import` stage reads a
directory of the task repository, named as a recipe input, that holds `train.jsonl` and optionally
`validation.jsonl`, and carries the lines over byte for byte as a dataset that `model.train` reads like any other:

```yaml
inputs:
  records: { kind: files, path: data/vim-sft }       # train.jsonl, validation.jsonl
stages:
  - id: sft
    uses: dataset.import
    inputs: { records: $inputs.records }
    with: { target: student, max_block: 16384 }
```

Every line must be a chat record in which every message states `train` (the trainer's contract) and at least one
is supervised (`train: true`); one that is not is refused with its file and line, and the stage fails rather than drop it. A task in both files is refused, and so is a record that
keeps a turn's reasoning while `thinking` is false (the default, no-think mode). A record longer than `max_block`
tokens of the target is excluded and listed in `excluded.jsonl`. The records are the caller's word: the stage cannot
tell whether a trial was verified or a task is examination material, so keep exam tasks out of the files. So are their
terms: `usage_policy` (`redistributable`, `research_only`, `noncommercial`, `restricted_DUA`) states them, and the
dataset and a release trained on it carry them; without it they are unstated, and such a release is not published.

The records may also be the product of a stage above: an operator of the task repository that writes `train.jsonl`
and `validation.jsonl` its own way (a projection the built-in ones do not have, a draw of a given size) and is then
imported like the repository's, `inputs: { records: $stages.made.records }`. The same checks apply, and the dataset
is pinned by that stage's product, so other records are another dataset.

An `evaluation` stage takes `files`, `system_prompt` and `budget` as an attempt stage does, for every arm. A
candidate trained on records whose system prompt carries an appended instruction, or in a mode a configuration
file sets, is then evaluated under the same.

## Growing a dataset with new solutions

New verified trajectories make a dataset better only when they are other solutions. A `dataset.extend` stage takes a
`base` dataset and a `candidates` dataset (new attempts projected by `dataset.project`, or imported records) and makes
a dataset that holds every record of the base, byte for byte and in order, followed by the candidates that qualify:

```yaml
  - id: more
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts] }
    with: { projection: native-sft, target: student, max_block: 16384, seed: 4 }
  - id: grown
    uses: dataset.extend
    inputs: { base: $stages.sft.dataset, candidates: $stages.more.dataset }
    with: { target: student, per_task: 4, ignore_call_arguments: [intent],
            task_prefixes: ["bench:", "swedishembedded/vim-", "train/"], holdout_seed: 17925836769974212992 }
```

Records name their task in different ways (`swedishembedded/vim-001-x` in published records, `train/001-x` in records projected from a run): `task_prefixes` lists prefixes taken off a record's `metadata.task` (or its `metadata.group`) so both are one task. A candidate is admitted when it was made under the base's system prompt and tool schema, the sequence of its tool
calls (name and arguments, whitespace normalised, `ignore_call_arguments` left out) is not one its task already has,
and the task has fewer than `per_task` records. Otherwise it is left out and listed in `excluded.jsonl` as
`prompt_mismatch`, `tools_mismatch`, `duplicate_solution` or `over_task_cap`. The candidates are weighed in the order
of their task and content digest, so what is admitted does not depend on the order the attempts were produced in.

A task's side never changes: a task the base holds out keeps its new records in `validation`, a task the base trains
on keeps them in `train`, and a task new to the base is held out as a whole, or trained on as a whole, by a hash of
`holdout_seed` and the task at `holdout_percent` (10 by default); use the seed the base was split with. A task on both
sides stops the stage. `lineage.json` names the parents, the counts and every left-out reason.

## Harness stages

An attempt stage may run a sven harness in place of the agent's own
conversation: `harness:` names a harness file of the task repository, and each
attempt runs it (`sven harness run`) on the task's workspace, given the task's
instruction as its `task` input. The task's own verifier decides, as for any
attempt, so a harness and the plain agent are measured on the same tasks:

```yaml
  - id: planned
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, harness: harnesses/plan-then-edit.yaml,
            environment: environments/vim/environment.yaml, attempts: 4, seed: 6 }
```

The harness is pinned like any file the agent is handed: a changed harness is
a changed stage, and a fork reuses everything else. `splinter validate`
refuses a harness that does not compile or declares no `task` input, one run by
an agent other than sven, without a model role, interactively or beside a
`system_prompt` (a harness carries its own instructions). A harness run records
its trajectory but not its model requests, so a dataset over a harness stage
uses `projection: portable-sft`.

## Searching for a harness

`harness.search` looks for the harness that verifiably beats a baseline. The
baseline harness runs on the pinned tasks as an arm of its own; each of
`candidates` candidates is one mutation of the baseline (`strategy:
best-of-n`) or of the best found so far (`hill-climb`), drawn by the seed from
a mutation space (knobs: a path into the harness and the values it may take)
and kept only when Sven's compiler accepts it. Each runs as an arm with the
same agent, model, environment, attempts and attempt seeds, and is compared
with the baseline by the evaluation's paired sign test at `alpha` divided by
the candidates (the best is chosen, so the split keeps the chance that a
candidate no better than the baseline wins within `alpha`). Every arm
is a committed product, so a stopped search resumes without running one
again. The product holds `harness.yaml` (the winner, else the baseline),
each candidate under `candidates/` and `search.json` with every candidate's
decision.

```yaml
  - id: search
    uses: harness.search
    inputs: { tasks: $stages.train-tasks.tasks }
    with: { agent: sven, model: student, environment: environments/default.yaml,
            harness: harness/baseline.yaml, space: harness/space.yaml, candidates: 4,
            strategy: hill-climb, attempts: 4, seed: 1 }
```

## Structured extraction: `agent` and `foreach`

An `agent` stage asks a model for one value of a JSON Schema: the model is
given the instruction file, the schema and the stage's inputs as text. A reply
that breaks the schema goes back to the model with the validator's complaint
(`repairs`, two by default); an input the model never answers validly is
rejected, with the reason. A stage with `foreach` runs once per item of a
collection - here each file of a recipe input - at most `concurrency` (1 to
64) at once:

```yaml
schema: splinter.recipe/v2
name: facts
inputs:
  notes: { kind: files, path: notes }
models:
  writer: "hosted:deepseek/deepseek-v4.1-flash"
stages:
  - id: facts
    uses: agent
    foreach: $inputs.notes
    concurrency: 4
    inputs: { input: $item }
    with: { instruction: prompts/extract.md, output_schema: schemas/fact.json,
            model: writer, deadline_seconds: 120 }
```

Each item is committed on its own, under its content: a run stopped halfway
resumes without asking again for a finished item, and a fork after one note
changed asks only for that note.

An item that fails in a way that may pass (a timeout, a dropped or refused
connection, a 5xx answer from a server) is asked again, up to 5 times in all,
30 s, 60 s, 120 s and 240 s apart. Any other failure, or one that outlasts
those retries, fails the item, and a failed item stops nothing else: every
other item still runs and commits, then the stage fails and names each failed
item with its reason. A resume computes only those. A `foreach` stage may
instead state `tolerate_failed_items`, a number of items (`3`) or a share of
them (`0.01`): within it, the stage completes and lists its failed items among
the rejected ones, each reason beginning `failed:`; past it, the stage fails as
above. The default tolerates none. Neither the retries nor the bound change an
item's identity; a product with failed items is another product than the
complete one, which a later resume that computes them replaces. The stage's product lists every item in
`items.json` (`splinter.items/1`), the rejected ones with their reasons, and
holds each answered item's `output.json` and `call.json` (the model that
answered and the tokens it spent) under the item's id. The model is called
from Splinter's own process, with the key the connection names read from its
environment; a resume that recomputes nothing reaches no model.

A `harness` stage runs a sven harness over the stage's files for the value it
returns: a workflow of model calls (plan, draft, check, repair) where `agent` is
one call. Its agent holds no tools (`agent: { profile: none }`); the stage's
files reach it as a list of `{ name, text }` under its `files` input (or the one
`files_input` names), beside the literal `inputs`, and the product holds
`output.json` and `trajectory.json`. A harness that ends in its own `fail`
rejects the item. `splinter validate` refuses a harness that would run
commands (a shell, a command gate): one that must, works a task in its sandbox,
as an attempt stage's `harness:`.

```yaml
  - id: summaries
    uses: harness
    foreach: $inputs.notes
    inputs: { input: $item }
    with: { harness: harnesses/summary.yaml, model: writer }
```

## Documents, prepared

Every stage that reads documents (`source.prepare`, `source.ingest`,
`task.generate`, `dataset.text`) reads them with one reader, so what a document
is does not depend on the stage. In a directory every UTF-8 `.md`, `.markdown`
and `.txt` file, and every file with no extension, is a document; a `.jsonl` or
`.json` file is one document per record, its text the record's `text_field`
(`text` unless a stage says otherwise), named `file#N`. Hidden entries and files
that are not text are left out. A `manifest.jsonl` gives per-path metadata and is
never a document:

```jsonl
{"path": "letters/first.md", "title": "On industry", "author": "A. Merchant", "year": 1790, "language": "en", "type": "letter", "source_url": "https://example.invalid/1", "usage_policy": "redistributable"}
{"path": "secret/notes.md", "usage_policy": "research_only", "training": "forbidden"}
```

A manifest applies to the paths below the directory it is in; an entry for
`data.jsonl` applies to every record of it and one for `data.jsonl#2` to that
record, and a record's own `title`, `author`, `year`, `language`, `type`,
`source_url`, `usage_policy` or `training` outrank both. A manifest line that
names no document, or states a key not listed here, is refused with its line.
`usage_policy` is one of `redistributable`, `research_only`, `noncommercial`,
`restricted_DUA` and `unknown`; `training: forbidden` states that nothing may be
trained on the document whatever its label.

`source.prepare` makes a prepared corpus of them: one item per document holding
its text and `document.json` (id, path, title, author, year, language, type,
source URL, media type, content digest, length, usage policy, whether training
is permitted, family, the paths of the exact copies collapsed into it, and how
many secrets of each kind were removed), and `corpus.json` at the root
(`splinter.corpus/1`: the documents, the families, what was left out and why,
the secrets removed in all). It takes `text_field`, `usage_policy` (the label of
a document that states none; `unknown` when absent, which trains and is carried
so a release stays restricted), `min_chars` (1 when absent) and `redact`. With
`redact: true` the secrets recognised in a text are removed and counted; it is
off unless asked for, since the filter recognises shapes and ordinary words
have one too. A document whose terms forbid
training, one that is not text and one shorter than `min_chars` are left out and
listed with the reason; a text that is another's exact copy is collapsed into
the first path in order; texts that print one text more than once, in part or in
whole, are one family. The same documents prepare to the same bytes.

`source.split` takes one side of a partition of a prepared corpus. Each family
goes to `train`, `validation` or `transfer` by its own draw from `seed` and the
family, `validation_percent` and `transfer_percent` of them to the last two, so
a family is never split, and the stages of the three sides, given one seed and
shares, are disjoint and cover the corpus. A document added to the input moves
no family it does not join. A prepared corpus (or a side) is read by every
document stage exactly as the directory was:

```yaml
  - id: corpus
    uses: source.prepare
    inputs: { documents: $inputs.docs }
    with: { usage_policy: noncommercial, min_chars: 40 }
  - id: train
    uses: source.split
    inputs: { corpus: $stages.corpus.corpus }
    with: { seed: 7, validation_percent: 10, transfer_percent: 10, side: train }
  - id: text
    uses: dataset.text
    inputs: { documents: $stages.train.corpus }
    with: { target: student, seed: 3 }
```

A document under `restricted_DUA` is never sent to a model whose connection is
not local (its endpoint is `localhost` or a loopback address). A stage that
sends document text to a model role (`task.generate`, `answer.collect`, `agent`)
and reads such a document, or an item made from one (sections and tasks carry
their document's terms), is refused before it asks anything, naming the
documents and the role. Answers carry their task's terms, so a judge that is
not local is refused them too, whether it grades them (`answer.collect`) or is
measured on them (`judge.calibrate`). The trainer is held to the same rule
(every one of its servers must be at a loopback address): `dataset.text` and
`dataset.project` with `max_block` (which upload records to count their tokens),
`model.train` (a dataset whose combined terms include `restricted_DUA`, or one it
rehearses) and `train.online` (tasks made from such a document) are refused
before anything is uploaded. A stage whose documents cannot be read is refused,
never taken to hold no restricted document. Every other label, `unknown` included, may
be sent to any connection of the machine, and each such stage's report (and so
the run's `report.md`) lists the connections that received document text.

## Knowledge from documents

`source.ingest` splits each document of its input (a directory or a prepared
corpus) into sections (at headings
for Markdown, at blank lines otherwise), one item per section holding its
`text.md` and `source.json` (the document, its title, the section's number and
byte range, the document's digest). An `agent` stage over the sections proposes
typed knowledge, each object with the quote it rests on
(`{ "objects": [{ "id", "kind", "document", "quote", "data" }] }`), and
`knowledge.admit` keeps only what the sections state: an object stands when its
quote is in its section verbatim, its data has its kind's keys, its numbers and
values are in its quote (a fact's key in the quote's own words, `attribute |
entity`); conflicts are flagged, amendments resolved, every refusal kept with its
reason, in the pack `pack.json`.

`source.sessions` makes sections of recorded sven sessions the same way, one per
session: each `*.json` under its input is read by the one reader of sessions
(`redact: true` removes recognised secrets; a session that carries a host's
usage record is always redacted and scrubbed of personal data), and its
conversation (what was said, the tool calls and what they returned) is the
item's `text.md`, with `source.json` naming the file, the session and the
SHA-256 of the file as read. A session whose terms refuse training is left out
with why; a session nobody stated terms for does, unless `usage_policy` states
them. `splinter tasks import --from-sessions` is built on it.

```yaml
  - { id: sections, uses: source.ingest, inputs: { documents: $inputs.docs } }
  - id: proposed
    uses: agent
    foreach: $stages.sections.sections
    inputs: { input: $item }
    with: { instruction: prompts/extract.md, output_schema: schemas/objects.json, model: teacher }
  - id: knowledge
    uses: knowledge.admit
    inputs: { sections: $stages.sections.sections, proposals: $stages.proposed.output }
    with: { pack: shop-policy }
```

Knowledge from several documents is merged by ingesting them together: one
admission over all their sections relates what each says, flagging conflicts
and resolving amendments in one pack.

`knowledge.query` gives each question of a file in the task repository (a YAML
list of strings) the sections that bear on it, best first, by lexical retrieval
(rare words weigh more; words are matched as written, not stemmed). Each
question is an item holding `question.md` and `passages.json` (each passage's
section, document, title, score and text), for a stage over the items to read:

```yaml
  - id: found
    uses: knowledge.query
    inputs: { sections: $stages.sections.sections }
    with: { questions: questions.yaml, passages: 3 }
```

## Tasks from documents

`task.generate` asks a generator model for tasks from each document, and code
admits a task only when its evidence quotes the document verbatim, it stands on
its own, names its subject and is new; a kind that runs code is offered its
runtime, found on the default search path. The kinds are those of a
**catalogue file** (`catalogue:`, a repository file or a standard one, pinned in
the lock like every file a stage names; `std:catalogues/knowledge@1.yaml` when
none is given), the stage's `kinds:` choosing among them (every kind a model can
propose when not given). A document is shown window by window, a window being as many
sections as fit in `window_bytes` (4096 when not given; a short document is one
window) and in `sections_per_request` when that is given, every window to every
kind, at most `max_requests`
windows of a long document altogether (sampled from its first to its last; a
window a server refuses for its size and is shown again over narrower ones
counts against the same limit), and a task
cites a quote of its window that is resolved against the whole document, which
its item holds. `requests_in_flight` bounds the requests of one window that are
with the model at once (as many as its server decodes together when not given);
as many documents are generated from together as the server has slots, and its slots bound the requests of all of them. A request asks for at most
`tasks_per_request` tasks (8 when not given) and for no more than its window has
sentences. `calls.jsonl` keeps every request's document, kind, size, time and
outcome. A request may generate `max_output_tokens`
(what the tasks it asks for need, 512 a task, when not given), and when the generator's connection lets its model think
(`--thinking`, or the connection's `thinking: true`) `reasoning_tokens` more for the reasoning (4096 when not given, at most
a quarter of what the context leaves, and less where the window cannot be shown otherwise); a model that does not think is
given none. Each admitted task is an item: `task.json`, `kind.json`
(the kind it is graded by, so no stage reads a catalogue of its own),
`terms.json` and `sources/`, the document its evidence is in; the title and
author of a prepared document reach the generator. `rejected.jsonl` keeps every
refusal with its reason. `answer.collect`, run once per task, has a model answer
it in Splinter's own process (closed-book, or in its kind's runtime) and grades
the answer with the verifiers the item's `kind.json` names, the same verdicts as
wherever an answer is graded: a quotation or grounding check reads the item's
`sources/`, a code check runs in the process sandbox. A kind solved in a
workspace, or whose check's evidence or runtime is missing, is refused by name,
as is an item with no `kind.json`. Each item holds `experience-N.json`,
`verdicts-N.json` and `usage-N.json` (the tokens the provider reported for the
attempt; one it did not report is `null`), and carries the task's `sources/` and
`terms.json`, so a stage that reads answers is held to the terms of the document
they came from. `role: teacher` shows the model the passage each task rests on
and records its answers as a teacher's; `open_book: true` shows the passage to a
student without making it a teacher (its answers stay a student's, and a stage
that serves a candidate may set it, which a teacher role with a candidate may
not).

`model.train`'s `improvement: FILE` names a repository file `splinter improve
--decision FILE` wrote: the recipe is refused when it resolves unless that
decision permits training (a harness or retrieval arm was measured and none of
the arms that train nothing is worth applying), naming the arm to apply
instead; the file is pinned with the run's inputs.

`dataset.floor` (`min_records`) reads a dataset and ends the run at its datasets
and exports, saying how many records it holds and the floor, when it holds fewer
(as `model.train`'s own `min_records` does, with the same rule for continued
pretraining). A stage that names it in its `after` does not run once it has
halted (only an operation that declares it may halt ends the run:
`dataset.floor` and `model.train`; a `halted.json` of any other operation is
only a product), so a run that cannot train asks no model the answers only a
trained candidate would rehearse and spends no continued-pretraining job. The
floor stage's own identity changes with the supervised data, and the stages that
wait for it do not: the base's answers to the anchor tasks are asked once.

One operation answers in three ways. With `role: teacher` the model is shown the
task's evidence beside the instruction (the passages its evidence falls in, its
privileged passages and hints, never the reference), and its solves are recorded
as a teacher's: a dataset learns from one only as an SFT record, which shows the
student the instruction alone, and never as a preference pair, a feedback record
or a policy-gradient group, since a teacher is no attempt of the policy. With a
`candidate` (the `model` product of `model.train`) the stage's `model` role is
served from that candidate's adapter, so an exam asks what training made; the
stage's identity names the candidate, and the candidate must be an adapter of
that role's own model. With a `judge` (another model role, never the answering
model's own identity) a kind that names a judge among its verifiers is graded
by it, gated by the `calibration` input: the judge's verdict stands only where
its measured precision on that verdict (pass or fail) reaches `min_precision`
(0.9 when not given), and abstains otherwise. A kind graded by a judge alone is
refused where no judge is given. A stage may bind the answers of an earlier stage
as `completes` (run once per task): it keeps the items that stage answered and
code decided as they are, grades again with its own verifiers, the judge among
them, the answers code left undecided (every verdict abstained, or only a
constraint such as a grounding check passed), as that stage gave them and without
asking the model again, and answers the tasks that stage rejected. Validation refuses a judge
that is the model of the stage's `model` role, under whatever role name, and a
`judge.calibrate` whose judge is the model of an answer stage feeding it. The
calibration is the product of
`judge.calibrate`, or the `calibration.json` that `splinter judge calibrate`
wrote from labels a person gave, which is the stronger measurement.

```yaml
  - id: calibrated
    uses: judge.calibrate
    inputs: { answers: [$stages.practised.answers] }
    with: { judge: judge, seed: 3, sample: 200, min_passes: 20, min_fails: 20 }
  - id: judged
    uses: answer.collect
    foreach: $stages.flat.collection
    inputs: { task: $item, calibration: $stages.calibrated.calibration }
    with: { model: student, judge: judge, min_precision: 0.9 }
```

`judge.calibrate` asks the judge about answers a code verifier already decided
(a verdict at formal strength or stronger is the label) and writes
`calibration.json` (the precision on its passes and on its fails and the share
it abstained on) and `measurements.jsonl` (each answer beside its label and the
judge's verdict and reason). `sample` bounds the answers measured, drawn by
`seed`; when the answers hold fewer than `min_passes` passes or `min_fails`
fails (10 each when not given) among the answers the judge gave a verdict on, no
calibration is made: the product holds `uncalibrated.json` (`n`, `passes`,
`fails`, `needed_passes`, `needed_fails`) and a report, and the judge is
uncalibrated: every stage that holds a judge to a calibration treats it as
abstaining on both outcomes and asks it nothing. The stage is refused when the
judge gave one of the answers itself. `sample` is
200 when not given. A call the judge fails (a timeout, a reply with no verdict)
leaves that answer out of the measurement, listed with its error in
`measurements.jsonl`, and ends nothing while enough labelled answers remain. Calibrating on answers code can grade is then trusted on
kinds code cannot, which the measurement does not test.

A catalogue file (`splinter.task-catalogue/v1`, its schema in
`schemas/factory/splinter.task-catalogue.v1.schema.json`) names the built-in
kinds it holds and defines kinds of its own; every problem of it is reported when
the recipe is validated. See [tasks](../reference/tasks.md#catalogue-files).

```yaml
  - id: generated
    uses: task.generate
    inputs: { documents: [$inputs.docs] }
    with: { catalogue: catalogues/manuals.yaml, kinds: [recall, arithmetic], model: teacher, max_output_tokens: 16000 }
  - id: answered
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student, attempts: 4 }
```

At scale, `task.generate` runs once per document, so a changed document
regenerates only its own tasks (a changed catalogue, being one pinned file,
regenerates every document's), and `collection.flatten` turns the fan-out's
collection of collections into one collection of tasks, the item `INNER` of
`OUTER` named `OUTER--INNER` and its tree linked rather than copied, so
`answer.collect` runs once per task as above:

```yaml
  - id: tasks
    uses: task.generate
    foreach: $stages.corpus.corpus
    inputs: { documents: [$item] }
    with: { model: teacher }
  - id: flat
    uses: collection.flatten
    inputs: { collections: $stages.tasks.tasks }
  - id: answered
    uses: answer.collect
    foreach: $stages.flat.collection
    inputs: { task: $item }
    with: { model: student }
```

`task.split` takes one side (`train` or `held_out`) of a split of tasks: each task
goes to a side by its own draw from `seed` and its id (`percent` of them are
held out), so a task added moves no other. A held-out task that repeats a task of
the training side under the generator's near-duplicate rule is dropped, and
listed among the held-out stage's rejected items with the reason.

`task.anchor` (`seed`, `count`, `catalogue:` for the file that defines
`arithmetic` and `format`, and `kinds:` to draw only some of the two, `count`
then being the tasks of those kinds; `replay_share:` in place of `count`, with a `dataset` input and a `baseline` input of the
base's answers to retention anchors, draws as many tasks as expect
`ceil(share / (1 - share) * records)` verified answers over the dataset's training records at the
base's pass rate on the drawn kinds, at most 2048 tasks, so that a replay of their answers at that share of
a training stage's draws is drawn no more often a record than the dataset's own; its `report.md`
states the rates and, for a base that passes none of them, that the replay is likely empty and training unprotected, the draw then being the `ceil(share / (1 - share) * records)` records themselves; a draw that names a kind the held-out retention anchors hold none of, `format` after one anchor, is refused when the plan is made) builds retention tasks by code: arithmetic and format
tasks with fresh numbers and subjects from the seed, each with its reference
computed, as task items with their `kind.json` and no terms, since they are made
of no document. `answer.collect` grades them like any task, so what the base
could already do is measured without a model in the loop.

### Continuing a candidate, and comparing answers

A `model.train` stage may continue the adapter of an earlier candidate of the
run through its `start` input (`inputs: { dataset: ..., start: $stages.cpt.model }`):
continued pretraining and then supervised fine-tuning are two stages with no
release between them, and a changed second stage trains again alone. The earlier
stage must train the same base, and at the same `rank`: brain continues an adapter
at the rank it was trained at and refuses another, so a recipe that states two
ranks is refused when it is validated. A stage names one of `start:` (a champion
role) and the `start` input, not both.

`evaluation.paired` compares the answers of a candidate with the answers of its
base to the same tasks: `baseline` is the `answer.collect` product of the base,
`answers` that of the same stage bound to the candidate (`candidate: $stages.sft.model`).
The answers of `answers` must have been made by the candidate and those of
`baseline` by another model, or the stage is refused. A task is one pair, however
many attempts it has (attempts of one task are not independent evidence): a win
when the candidate passed more of its attempts than the base, a loss when fewer,
a tie when as many. The decision is the exact one-sided paired sign test of
every evaluation over the tasks, at `decision.alpha` divided among `comparisons`,
and `improved` needs a difference of at least `decision.min_difference` (the net
share of tasks won). A task is compared on the attempts both arms answered and
the verdicts decided: an attempt only one side answered, or that no verdict
decides, is left out, and a task with no attempt left is unpaired and leaves the
evaluation `inconclusive`: it is never counted as a win. The statistics count tasks
(`pairs`, `unpaired_slots`); the arms' pass rates stay per attempt, and
`pass_rate_difference` is the candidate's minus the base's over the attempts
compared, which is what the retention margin is held against. The same
numbers are stated for each kind of task (`by_kind`: its tasks, the unpaired
ones, the attempts compared, both pass rates and their difference) and in the
stage's `report.md`, so a loss on one kind is not averaged with another. An `evaluation.paired` stage
that is given `max_unpaired_share` (the promotion's bound, which `knowledge.assessment@2` passes on) says
in its report whether its unpaired shares are within it, since its own `Inconclusive` is what any unpaired
task gives and not what the release decides. Five tasks the candidate answers better is
the least that reaches `alpha` 0.05. The product is the
result an `evaluation` writes (`result.json`, `report.md`) and `slots.jsonl`, so
`promotion` reads it by its `purpose` (`target`, `transfer` or `retention`) as it
reads an `evaluation`'s; a candidate is released when its target evaluation
improved and its retention evaluation did not regress, and `champion:RUN` serves
it.

```yaml
  - id: base-exam
    uses: answer.collect
    foreach: $stages.exam.tasks
    inputs: { task: $item }
    with: { model: student, attempts: 8 }
  - id: tuned-exam
    uses: answer.collect
    foreach: $stages.exam.tasks
    inputs: { task: $item, candidate: $stages.sft.model }
    with: { model: student, attempts: 8 }
  - id: eval-target
    uses: evaluation.paired
    inputs: { candidate: $stages.sft.model, baseline: $stages.base-exam.answers, answers: $stages.tuned-exam.answers }
    with: { decision: { alpha: 0.05, min_difference: 0.1 }, purpose: target }
```

## Tasks from a repository's own tests

`task.mutate` makes a revision of a git repository into Harbor tasks by the
repository's own tests. The revision is named by its commit, so the stage is
the tree's. How the tests run is read by rule (or given as `test_command` and
`files`), and the baseline is run twice: a red or flaky one refuses the stage.
Small faults are seeded into the files under test, each kept only when the
tests catch it reproducibly, reversing it passes, and the tests that catch it
can be hidden from the solver. A family is the file a fault is in;
`eval_percent` of the families, drawn by the seed, go to the `eval` split and
the rest to `train`, so nothing trained on shares a file with what is
examined. Each task is a Harbor folder (`SPLIT/FAMILY-KEY`) for `tasks.pin`;
`mutate.json` records what was admitted, refused and held out.

```yaml
  - id: practised
    uses: task.mutate
    with: { repository: project, revision: 4f1c...e2, max_tasks: 24, eval_percent: 25, seed: 1 }
  - { id: train-tasks, uses: tasks.pin, inputs: { collection: $stages.practised.tasks }, with: { split: train } }
```

## Environments from an objective

`environment.build` compiles a learning objective (a file of the task
repository) into admitted, executable training environments, as `splinter env
compile` does: each buildable skill's generator plugin makes environments along
its difficulty knobs, and each passes the admission gates (its verifier
red-teamed, its base pass rate banded) before it is kept. The product holds the
instances as Harbor task folders by split, which `tasks.pin` pins like a
compiled collection, and `compile.json`, the report of every environment, the
rejected and quarantined ones with their reasons:

An environment whose gates all passed still waits for its band: a base model it
always solves, or never solves, gives a group-relative trainer nothing to learn
from. `environment.qualify` measures each environment's base pass rate from the
counted attempts an attempt stage made at its dev instances (one model's), and
re-judges its admission report (`admission/ENV.json` in the build's product)
against its band. Its product holds the instances of the environments admitted
now, by split, and `qualify.json`, every re-judged report; with none admitted,
the stage is rejected with each one's reasons:

```yaml
  - id: built
    uses: environment.build
    with: { objective: objectives/python.md, environments: 4, instances: 8, seed: 7 }
  - { id: dev, uses: tasks.pin, inputs: { collection: $stages.built.environments },
      with: { split: dev } }
  - id: base
    uses: attempt.collect
    inputs: { tasks: $stages.dev.tasks }
    with: { agent: sven, model: base, environment: environments/python.yaml,
            attempts: 8, seed: 11 }
  - id: qualified
    uses: environment.qualify
    inputs: { environments: $stages.built.environments, attempts: $stages.base.attempts }
  - { id: tasks, uses: tasks.pin, inputs: { collection: $stages.qualified.environments },
      with: { split: train } }
```

## The task repository's own operators

A task repository may add operations of its own: a program it ships, declared
in `operators/NAME.yaml` (`splinter.operator/v1`) and used by name in its
recipes like a built-in one.

```yaml
schema: splinter.operator/v1
name: text.upper
summary: a text file upper-cased
inputs: [{ name: text, kind: files }]                 # many, optional: false unless given
output: { name: upper, kind: files }
parameters: { type: object, properties: { suffix: { type: string } },
              additionalProperties: false }          # none taken unless given
command: [./bin/upper.sh]
code: [bin/upper.sh]
```

`revision` is 1 and `reproducibility` deterministic unless the file says
otherwise; a parameter the operator does not declare is refused by name.

Splinter runs the command with `--request FILE`, a `splinter.operator-request/1`
naming its `params`, its `inputs` (each port's paths), the directory `out` it
writes its product into, and the `repository`. It runs in the process sandbox:
it reads its inputs, the request, its own operator file and its `code` (what
its stage's identity pins, nothing else of the repository: a cached product
never depends on a file whose change would not have invalidated it), lists the
directories of the files its `code` names without reading anything else in them
(so `code` may name the few modules of a package a program imports), writes
only `out`, and
reaches the network only with `network: true`, within `timeout_seconds`. A run
gets the process sandbox's resources (1 GiB of address space per process, files
of at most 16 MiB, 1024 processes); an operator that needs more says so,
`resources: { memory_mib: 4096, file_size_mib: 1024, processes: 4096 }`, and each
bound it gives replaces that default. It
exits 0 having written its product, 3 to reject its input (the reason on its
last line of output), anything else when it failed. Its parameters are checked
against `parameters` before anything runs, and `code` is pinned: a changed
program is a changed input, which a run refuses and a fork recomputes. A
program found on `PATH`, or a `./` program outside `code` (a virtualenv the
repository keeps: its top directory is readable), is the machine's, like its
toolchain, and is not pinned.

A Python operator need not speak the protocol itself. Splinter puts its
operator SDK on the import path of every operator it runs (`PYTHONPATH` names
it; the module is the running build's, standard library only, and its digest
is part of the operator's identity), so the program holds its domain logic and
nothing else:

```python
import splinter_operator as op

def upper(request: op.Request) -> None:
    source = request.input("text")                # the one product bound to the port
    if "REJECT" in source.read_text():
        raise op.Rejected("asks to be rejected")  # exit 3, the reason last
    (request.out / source.name).write_text(source.read_text().upper())

op.run(upper)                                     # several modes: op.run({"a": a, "b": b}) and --mode
```

`op.answers(view)` reads an `agent` stage's answered items, `op.items(view)` any
item collection, `op.trials(views)` the trials of attempt stages (`op.passed`
says which passed), and `op.write_items(out, made, rejected)` writes a fan-out's
items and its `items.json`. To run or test an operator outside Splinter,
`splinter operator-sdk --out DIR` writes the module into `DIR`.

An operator file is the same on every machine; what a machine lets an operator
have beyond its inputs and its code is the machine's to say, in the
`operators:` section of its configuration file
([`splinter config`](../getting-started/configuration.md#machine-settings)). An operator that declares `network: true`
or needs variables (`env: [NAME]`) is refused before anything runs unless its
grant says so; a grant may also let it read paths outside the repository, and
write the paths where it keeps state between runs:

```yaml
operators:
  exam.sealed:
    read: [/srv/bench/sealed, /srv/models]
    write: [/srv/bench/private]
    network: true
    env: [BENCH_BRAIN_KEY]
```

Granted variables are passed from the controller's environment by name (a
grant never holds a value), credentials included, and the grant is part of the
operator's pinned identity.

An operator the machine does not grant what it needs is withheld, not an error: a recipe that
does not use it resolves as if the file were absent, and one that does is refused, naming the operator and
what it lacks.

A collection an operator compiles is pinned like a collection file: bind the
pin's `collection` to the operator's output, and its tasks (every directory
holding a `task.toml`, of the pin's split) are read when the pin runs:

```yaml
  - { id: compile, uses: course.compile, inputs: { course: $inputs.course } }
  - { id: tasks, uses: tasks.pin, inputs: { collection: $stages.compile.tasks },
      with: { split: train } }
```

An evaluation draws its tasks from its plan's collection, or, when the plan
names none, from a pin the stage is given: a development plan then states its
`split` and environment, and the stage binds `tasks` to the pin, so a run that
compiles its collection evaluates on the same compiled tasks:

```yaml
  - { id: held, uses: tasks.pin, inputs: { collection: $stages.compile.tasks },
      with: { split: eval } }
  - id: eval-r16
    uses: evaluation
    inputs: { candidate: $stages.lora-r16.model, tasks: $stages.held.tasks }
    with: { plan: eval/vim-dev.yaml, agent: sven, baseline: student }
```

## What each stage guarantees

- **Attempts** (`attempt.collect`). Every attempt is graded by the one outcome classifier: a reward-0
  trial is a graded failure and is kept; a sandbox, model-endpoint, verifier or
  agent failure is retried up to `retries` times and then kept as what it was,
  never as the agent's 0. A killed controller resumes without repeating an
  attempt that reported. `splinter cancel RUN`, Ctrl-C or SIGTERM stops the
  attempts running (their sandboxes with them); the resume runs them again
  without spending a retry. The trials, every attempt's report and the native Harbor
  output are in the stage's directory (`hosted/`).
- **Dataset** (`dataset.project`, `projection: native-sft`). Every verified success becomes one record: the
  conversation exactly as the agent's model was sent it - its own system prompt
  and tools - with every action supervised. Nothing is ranked, capped or
  rewritten; a trial excluded is listed in `excluded.jsonl` with its exact reason,
  and `report.md` shows the waterfall from raw trials to records. Validation
  holds out whole tasks (or task families). The target is trained for no-think
  mode unless the dataset says `thinking: true`: the reasoning a teacher's replies
  carry is then removed from every turn (the report counts them), and the trainer
  is told the same mode. `projection: portable-sft` rebuilds
  each conversation from the trial's ATIF trajectory instead, for an agent whose
  model calls are not recorded (Claude Code).

  `objective: preference`, `objective: feedback` and `objective:
  policy-gradient` project the same
  attempts by splinter-data's own views, the ones that read the experience
  database, over the trials as experiences (each trial's grade its executable
  verdict, its recorded model calls its conversation). A preference record is
  a verified pass over a verified fail of one task by one policy, from where
  their conversations part: the shared prompt is never trained on
  (`preference: { pairs_per_task: N }` bounds a task's pairs, drawn by the
  seed;
  `max_block` leaves out the pairs whose longer continuation exceeds it, as the trainer
  sizes every row to the longest). A feedback record (KTO) is one verified attempt's continuation,
  desirable when it passed. `objective: distill` makes every attempt a self-distillation
  record: its conversation as the student saw it, and beside it what only the
  frozen teacher reads (the task's reference solution, `solution/solve.sh` of
  its folder, and the checks that failed); it trains by the policy-gradient
  job. `objective: retrieval` makes contrastive triples:
  a passed experience's question, the source passage its evidence names, and
  the passages other experiences rest on as negatives. These objectives also
  read `answers`: the experiences `answer.collect` made in process, each with
  its verdicts and the sources its evidence is in. An SFT dataset of answers
  (and no attempts) supervises each passed answer's final reply under its
  question; the dataset's `min_strength` (`formal` when not given) is the
  weakest verdict a record may rest on, so a calibrated judge's pass enters only
  under `min_strength: judged`, and that record's `metadata.trial.calibration`
  and its line of `supervision.jsonl` name the calibration. `reward: { penalties_percent: { loop: 50, repeat_after_error: 25 } }` lessens a
  policy-gradient attempt's reward by that percent of a pass's at the metric's value 1, whatever the outcome:
  `loop` is 1 when the agent's loop watchdog ended the attempt, `repeat_after_error` the share of the calls
  after a failed call that repeated it (both read from the attempt's files).
  A policy-gradient record is an action of a graded attempt carrying
  the attempt's reward and its group; a group whose attempts all earned the
  same is left out. Hinted, continued and harnessed attempts are refused: they
  would teach what the target is never shown. `model.train` trains each
  dataset by its objective's Brain job: chat and text records by supervised
  fine-tuning, pairs by DPO against the base, judged completions by KTO (the
  smaller class weighed up), rollout records by the clipped policy gradient.
  A retrieval dataset trains an embedder and is refused as its input.

  ```yaml
  - id: preferred
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts] }
    with: { objective: preference, preference: { pairs_per_task: 4 }, target: student, seed: 13 }
  ```
- **Texts** (`dataset.text`). Continued pretraining on any documents: a
  directory of the task repository, a directory bound at invocation, or a
  prepared corpus. Each text is cut by splinter-data's CPT view into records
  of at most `max_block` tokens (a text longer than the block is several
  records that joined are the text; a text two files share is trained on once,
  a file that is not text or is empty is left out and counted), each one
  supervised turn, so it trains like a chat dataset; `validation: { percent: N }`
  holds out whole duplicate families (else documents), drawn by the seed. See
  [the datasets reference](../reference/datasets.md#datasettext).
- **Exports** (`dataset.export`). A dataset as files other trainers and hubs
  read: `messages-jsonl` (OpenAI chat messages), `alpaca` (instruction, input,
  output) and `sharegpt` (conversations of from and value), the ones named by
  `formats` (all three when unset), with an `export.json` manifest and a
  `README.md` card. The product is a tree of files, never a dataset, so a
  `model.train` stage refuses it; train from the dataset it was made from. See
  [the datasets reference](../reference/datasets.md#datasetexport).

  ```yaml
    - id: exported
      uses: dataset.export
      inputs: { dataset: $stages.sft.dataset }
      with: { formats: [messages-jsonl, alpaca] }
  ```
- **RLVR tasks** (`dataset.rlvr`). An online trainer rolls a task out again and
  grades each rollout by the task's own verifier; a task the policy always or
  never solves gives it no gradient. `dataset.rlvr` keeps the pinned tasks whose
  counted attempts (at least `min_attempts`, 2) passed only sometimes (a pass
  rate strictly inside 0 to 1, or inside `min_pass_rate`..`max_pass_rate`),
  each task's folder as the run pinned it, for `tasks.pin`; `rlvr.json` lists
  every attempted task's counts, rate and whether it was kept.
- **Online training** (`train.online`). A candidate trained on its own rollouts of an executable
  collection (`dataset.rlvr`'s, pinned) while it trains: brain runs a streaming policy-gradient
  job that serves each version it publishes, sven rolls the tasks out against it (`group_size`
  attempts per group, at most `max_concurrent_attempts` at once, sampling the whole
  distribution at `temperature`, optionally the sampler's `top_logprobs`), every rollout graded
  by its task's verifier, and the controller streams each group whose rewards differ to the
  job, `groups` groups in all. Staleness is bounded by `max_staleness` versions; the job
  trains `step_tokens` per step, holds at most `queue_tokens` and publishes every
  `publish_every` steps (`max_updates` steps at most); `estimator` is `clipped` or
  `score-centred` (which needs `top_logprobs`); `rollout_tokens` is what a rollout is assumed
  to sample until one has finished. Every group is recorded in the run state, so a controller
  killed mid-stage resumes without repeating a finished rollout or training a group twice,
  and a restarted job is started again under the same key and sent what it had not
  committed. A stage may start from a candidate (`inputs: { start: $stages.sft.model }`, an
  adapter of its base): the job serves it as its first version, which the first rollouts are
  drawn from. The candidate is the adapter the ended job leaves (its last, committed version); `report.json`
  holds the online statistics, `versions` (every published version with the run-level identity
  brain names for it: `lineage {run, epoch, update, base_digest, adapter_digest}`) and the stage's
  `revisions` (below), `experiences.jsonl` one line per committed group, and `groups.jsonl` the
  log the stage keeps as it runs (in its work directory, `work/<stage>/groups.jsonl`): one line
  each time a group is sent, applied, committed, filtered, dropped stale or rolled back, with its
  epoch, the learner's version, its version span, rewards and each rollout's outcome, written
  and synced as the transition is made durable, each transition once through kills and resumes. Every
  step frame the learner's job sends is appended as sent to `progress.jsonl` (in `work/<stage>/learner/`,
  committed with the product), the file a training stage keeps, so `splinter query progress` reads it too. The run
  runs from the command line against a running `brain serve --openai --training` that serves its
  base with an adapter bank:
  ```bash
  splinter run online.yaml --out runs/online --brain-endpoint http://127.0.0.1:8813/v1 \
    --brain-key-file brain.key --brain-artifact-store artifacts --brain-adapter-dir adapters
  ```
  Its rollouts run in this process as sven sessions against the version the job serves under the
  id it publishes (asked through brain's driver, so every request returns its policy trace); a
  recipe that executes no attempts needs no execution worker. The stage records its job beside the
  run's state; a resumed run cancels the job its stopped controller left running (brain starts no
  other job of a run while one runs), and a server that restarts under the run is the run's next
  epoch, to which the groups it had not committed are sent again. `scripts/online/cpu-stack.sh`
  (`make test/online`) runs this end to end on the CPU with a toy model over `tasks/toy-answers`,
  killing the controller and brain mid-run and checking the products.

  With `agent:` the rollouts run on the execution worker instead, each one attempt of its task
  in the task's own environment, exactly as an `attempt.collect` pass runs it: the agent is
  offered the tools, configuration and sandbox the task declares (the MCP servers of its
  `task.toml` and the agent configuration its image installs), whatever the environment is.
  `agent` names the adapter (`sven`, the one that records the policy trace) and the
  environment file, with the same `args`, `files`, `system_prompt`, `environment_variables`,
  `budget` and `timeout_policy` as an attempt pass; the run sets each request's sampling and
  seed itself. A task whose environment gives its agent tools is refused by the in-process
  rollouts, which could not give them. A bench environment's task set is trained on so:
  ```yaml
  - id: online
    uses: train.online
    inputs: { tasks: $stages.tasks.tasks }
    with: { base: student, groups: 64, group_size: 8, rollout_tokens: 4096, step_tokens: 16384,
            queue_tokens: 65536, seed: 1,
            agent: { agent: sven, environment: environments/vim/environment.yaml } }
  ```
  `selector: frontier` draws each group's task in proportion to its learning signal (the
  expected reward variance under a Beta posterior on its pass rate, evidence ageing for every
  policy version published since it was counted), keeps a task never passed at a floor of the largest weight so it is still visited, and
  retires a task passed reliably (the run ends early when every task has); `report.json`
  `selector` holds each task's posterior. The default, `round_robin`, takes the tasks in turn.
  Its statistics are the run's own rollouts of the current epoch alone.

  `watchdog` (off by default) watches the training and rolls it back when it moves the policy
  the wrong way; it needs two held-out task inputs, `monitor` (the pool its evaluations draw
  from) and `confirm` (sealed, read only before a promotion), neither of which the task
  selector sees. Three layers: `bounds` are fixed invariants (a non-finite step figure, the
  share of the last `window` steps the trainer's guard skipped, the largest importance ratio, a
  version's truncation and infrastructure-failure rates once it has `min_rollouts`); a new
  breach pauses intake and asks for an evaluation, never rolls back by itself; when the
  monitor pool is spent for the epoch no evaluation can rule, so the breach is recorded as an
  `unruled` alarm and intake goes on rather than waiting for good. `drift` runs a
  one-sided cumulative sum per signal (entropy falling, false completions or repeated calls
  rising, reward falling) on each version's change from the mean of the promoted versions
  (`reference_window` of them, `slack` absorbed per version, an alarm past `threshold`); an
  alarm asks for an evaluation at once. Evaluations run every `evaluate_every` published
  versions: the newest version and the anchor (the last promoted, at first the version the
  epoch started from), each asked under the id the learner serves it alone under, attempt
  the same `monitor_size` tasks drawn afresh (a task at most `max_uses` times per epoch); a test
  martingale on the discordant pairs rolls back on evidence of a regression larger than
  `test.delta` (error `test.alpha`), and promotes on evidence the candidate is not worse by
  `delta` (error `test.beta`) once the confirm set shows no regression; the k-th comparison
  is held to `6 / (pi^2 k^2)` of `alpha` and `beta`, and one that reads `max_discordant`
  pairs undecided decides nothing. A rollback ends the epoch: the epoch's untrained groups are
  rolled back, never trained, the next learner starts from the anchor's adapter with fresh
  optimiser state and its `params.lr` multiplied by `cooldown` per rollback, and the stage
  halts after `max_rollbacks`. Each rollback's audit (trigger, evidence, anchor, groups
  discarded) is a line of `groups.jsonl` and is in `report.json` `watchdog.audits`, each
  rolled-back epoch's comparisons, promotions and alarms in `watchdog.rolled_back_epochs` (the
  last epoch's are `watchdog`'s own); the epochs are kept in `work/<stage>/epochs.json`.
  ```yaml
  - id: online
    uses: train.online
    inputs: { tasks: $stages.tasks.tasks, monitor: $stages.monitor.tasks, confirm: $stages.confirm.tasks }
    with:
      base: student
      groups: 256
      rollout_tokens: 4096
      step_tokens: 16384
      queue_tokens: 65536
      seed: 1
      watchdog:
        bounds: { guard_skip_rate: 0.25, ratio_max: 10, truncation_rate: 0.5, infra_failure_rate: 0.3,
                  window: 8, min_rollouts: 16 }
        drift: { slack: 0.05, threshold: 0.3, reference_window: 3 }
        test: { delta: 0.2, alpha: 0.05, beta: 0.1, max_discordant: 60 }
        evaluate_every: 4
        monitor_size: 32
        max_uses: 3
        max_rollbacks: 2
        cooldown: 0.5
  ```

  `pin_episodes: true` runs every request of an episode on the version it started on: the
  learner keeps its newest versions served under ids of their own (`retain_versions`, as many as
  `max_staleness` plus two, at most 16; a brain from before 2026-11-27 refuses it), and each
  rollout asks the id of the version that was newest when it started, so its span is one
  version. The watchdog's evaluations ask versions by the same ids.

  `policy: weights` trains every weight of the base instead of an adapter (the default is
  `policy: adapter`). The job publishes weights versions, served under the same ids as adapter
  versions (`<id>-v<N>`, kept by `retain_versions` and held by the watchdog), and
  `params.train_precision` (for example `weights=bf16,projected=64,refresh=16`) reaches it as
  written. A rollback starts the next epoch from the weights of the held anchor version, by the
  id the server serves it under. The stage's candidate is a full model: the checkpoint the ended
  job leaves, fetched from its artifact store into the product's `checkpoint/` folder, with
  `weights_sha256` and `checkpoint_digest` in the candidate's report; it is not load-checked,
  since the server serves a weights run's versions only while the run holds them. A weights
  stage refuses the adapter settings (`params.rank`, `alpha`, `adapter_id`, `base_format`,
  `return_adapter`) and a nonzero `params.kl_beta`, and before any stage of the run starts it
  refuses a `start` input (it starts from a served version, never a candidate) and a watchdog
  whose evaluations are to run on `--brain-eval-endpoint` servers, which serve adapters from the
  artifact store.

  `sessions: merged` writes each append-only segment of an exact session as one record (its every
  answer supervised where it stands, the job started with `pack_answers`, every segment with the
  rollout's one reward). A rewrite of the history (a compaction, a changed system prompt or tool
  list) starts a segment, and so does a call that would take one past `params.max_block`, which
  the run needs. A session with an untraced call, or calls under several samplers, stays one
  record per call, counted by why in the report's `rollouts.sessions`. `params.loss_agg`
  weighs them: `token-sum` trains exactly what the per-call records train, `seq-mean` weighs
  every episode alike.

  `pin_versions: true` trains only rollouts one policy version decoded from their first request
  to their last (a rollout that straddles a publication is scored and counted in
  `rollouts.version_mixed`, never trained); size `publish_every` so a version outlives a
  rollout. Every group belongs to the run's epoch it was created in, and a group of an epoch
  the run rolled back is `rolled_back`, never sent.

  `report.json` `health` holds the run's training health: `steps`, each optimiser step's
  figures as brain reported them (KL, entropy, clip fractions, ratio minimum, maximum and mean,
  gradient norm, staleness, the learner's wait and queue); `skipped_steps`, why the trainer's
  guard skipped a step's update; and `versions`, per policy version (a rollout belongs to the
  oldest version among its requests) the reward and the shares of zero-variance groups,
  truncated rollouts, infrastructure failures, false completions (a scored rollout whose agent
  ended the run itself, no limit ending it, that the verifier failed) and repeated tool calls
  (the same tool with the same arguments as an earlier call of the rollout). `splinter observe`
  shows the same per-version lines for every online stage of a run, read from its group log
  while it runs.

  The watchdog holds its anchor (and the candidate it evaluates) served under its version id
  past the retention for as long as it refers to it (brain's `POST /v1/jobs/{id}/hold`). A
  rollback stops every running rollout: on the execution worker its attempt is killed with
  everything it started.
  With `--brain-eval-endpoint URL` (repeatable) the evaluations run on servers of their own:
  each serves the base with `--training`, reaches the learner's artifact store and takes
  `--brain-key-file`'s key. A version under comparison is served there from the store under
  the id the learner serves it under (brain's `serve_adapter`), the comparison's tasks are
  spread over the servers, and the version is withdrawn once no comparison refers to it. A
  stage whose rollouts run on the execution worker reaches each server by its URL; `make
  test/online/eval-servers` runs that on two CPU brain servers.

  `make test/online/watchdog` runs the watchdog on the CPU stack over a fixture task family
  whose training grader flips its reward for a window after a short warm-up (`fault`, which must
  roll back and recover: no second rollback, and the training tasks' honest pass rate after the
  window above the one inside it) and with an honest grader (`clean`, which must not); `make
  test/online/pinned` and `make test/online/merged` check pinned episodes and merged sessions
  there. `make test/online/bench` runs the same loop on a GPU node over a small subset of a
  bench environment's training task set:
  ```sh
  make test/online/bench BENCH_TASKS=<training task folders> \
    BENCH_ENVIRONMENT=<bench>/environments/vim/environment.yaml BENCH_BASE=Qwen/Qwen3-4B \
    BRAIN_ENDPOINT=http://127.0.0.1:<port>/v1 BRAIN_KEY_FILE=<key> BRAIN_ARTIFACTS=<store> \
    BRAIN_ADAPTERS=<adapter dir> ONLINE_WORK=<work>
  ```
  (`test/online/bench/prepare` writes the repository and recipe and prints the command only.)

  A rollout a limit ended (the served context, a reply's own token limit, the run's output
  budget, the turn cap, the deadline) is a scored failure (reward 0) counted by cause in the
  report's `rollouts.truncations`, never retried as an infrastructure failure; its completed
  calls are trained unless a reply was cut at its own token limit. `make test/online/tools`
  runs the worker path against a fixture task whose only tool is an MCP server, and
  `make test/online/tools/tasks TASKS=<dir>` against any task set that declares tools.
- **Replay** (`model.train` with `replay`). A candidate trained on new chat records can rehearse
  earlier datasets' records beside them, `replay_share` of the draws (the plain union when
  unset), so what it learned before is kept: `inputs: { dataset: $stages.sft.dataset, replay:
  [$stages.earlier.dataset] }`. Replay rehearses chat records, so a view objective's dataset
  takes none and is none.
  A loop that retrains from the base on a dataset that grows with replay states its budget as
  `params: { epochs: E }` instead of `steps`: the factory resolves it into
  `ceil(E * draws / records_per_step)` steps over the records the stage draws from (the union of
  dataset and replay, or the dataset over `1 - replay_share` with a share), so every generation
  trains the same passes over its data; see [Training](training.md#parameters).
- **Training** (`model.train`). Each candidate is one brain job of its dataset's regime, resumable under a key derived from
  its identity; a candidate counts only once brain's server lists it. Changing a
  stage's parameters trains a new candidate and reuses the dataset and attempts.
  Every progress frame brain sends is appended, as one JSON line as sent (a loss brain could not represent stays
  `null`), to `progress.jsonl` in the stage's working directory; a job continued after a restart appends to it, and
  the product commits it, so a stage's curve is read whole whether it is committed or still training. A controller
  killed while the job trains leaves it running on brain: the next controller follows that job (named in
  `brain-job.json` beside the progress file) to its end before asking for the run again, so the frames it sent while
  no controller listened are kept too, each once.
- **Evaluation** (`evaluation`). A development plan runs a baseline arm (once,
  shared by every evaluation with the same plan and baseline) and a candidate arm under the same agent, arguments, environment,
  tasks, attempts and seeds, and decides by the exact one-sided paired sign test
  at the plan's alpha divided among the stage's `comparisons`. A plan's
  `rerun_failed: N` gives a task an arm failed up to N more attempts of that task
  alone (one attempt of every task first, nothing more for a task that passed); a
  task counts as solved when any of its attempts passed, both arms get the same
  chances, and the sign test runs over tasks.

  A plan's `executor` says what carries out the attempts: `worker` (the default) runs each
  one as a trial on the execution worker, a sandbox and an agent process in the plan's
  `environment`; `in-process` runs each as one rollout of the factory's own episodes against
  the served model, with no sandbox and no agent process, graded by the task's own check:

  ```yaml
  schema: splinter.evalplan/v1
  collection: collections/math.yaml
  split: eval
  executor: in-process
  attempts: 4
  seed: 7
  decision: { alpha: 0.05 }
  ```

  It is for tasks answered in one reply, those whose `task.toml` names the file the reply is
  written to (`[agent] answer_file`), and for a run that has brain: the baseline arm asks the
  base model and the candidate arm asks the candidate as the trainer serves it, both at the
  stage's `sampling.temperature` (greedy when it names none). An in-process plan's
  `max_output_tokens: N` caps every reply of both arms at N tokens (a reply cut there
  fails), so a reply that does not end is stopped at a length a run on any card reaches the
  same way; without it an attempt is ended only by its deadline, and how far a reply gets
  before that depends on the card's speed and load. The worker's agent keeps its own limits,
  so a worker plan that names it is refused. The arms, their slot-by-slot
  pairing, the decision rule, the reruns, the products and their reuse are the worker's, so
  promotion, reports and `observe` read the same results. The executor is part of the
  plan, so it is part of what the evaluation and its arms are identified by: a result made in
  process is never taken for one the worker made, and the other way round. Recipes that name
  an in-process plan are refused when they resolve if a task is not answered in one reply, if
  the plan is protected or names an `environment`, or if the evaluation stage gives what
  runs an agent process (`args`, `files`, `system_prompt`, `thinking`, `budget`, an agent
  other than sven) or a sampling that cuts the distribution (`top_k`, `top_p` below 1); a run
  without in-process rollouts refuses it before anything starts. A slot whose rollout
  failed in the infrastructure is attempted again up to twice, then kept uncounted, as on the
  worker, and `splinter status` shows no run-state slots for such an arm: its attempts are in
  its product (`attempts.jsonl`).

  A protected plan names the
  task repository's examiner instead of tasks, whose sealed tasks never leave it:

  ```yaml
  schema: splinter.evalplan/v1
  attempts: 1
  seed: 7
  decision: { alpha: 0.05 }
  authority: { operator: exam.sealed, public_key: config/verdict.pub }
  ```

  The examiner is one of the repository's operators: it is given the candidate
  (`candidate/candidate.json`, the adapter and its digest), the trained
  candidate's files (`model`) and, against a champion, the predecessor, all
  read-only, and writes `verdict.json`; what it needs of the machine (the brain
  server, a key, the sealed tasks) is that machine's grant. An authority may
  instead name a `command`, to which Splinter appends `--candidate FILE --out
  FILE`. Either way the verdict counts only when its signature verifies under
  the public key and it is about this candidate against the base at the plan's
  level, and the examiner's own outcome decides: whether the step holds for a
  direct-completion examination (`bench.examination/2`, or the same document
  as the paper's examiner signs it, `materials.examination/2`), `Promote` or
  `Reject` for an agent-protocol verdict (`bench.verdict/3`), and whether the
  criterion holds for a release verdict (`bench.release/1`). A release verdict
  judges one agent configuration against a criterion registered before the run
  (a bench suite's `<suite>.<measure>`): its model's adapter must be the
  candidate, no predecessor enters it, and it carries no paired gain, so it
  decides a `target` or `transfer` evaluation (a `retention` one it measures
  stays `inconclusive`).
- **Release** (`promotion`). Records every decision and the gates each candidate met; with
  `promote: true` it promotes the best candidate that meets them all. Each evaluation states its
  `purpose`: `target` (the default: what it was trained for, must be `improved`), `transfer`
  (tasks it was not trained on, must be `improved`) and `retention` (what the baseline could
  already do: must be `retained`). A development plan's retention is `regressed` on a loss the
  plan's sign test finds significant or a point difference (candidate minus baseline pass rate
  per attempt, over the counted attempts; an `evaluation.paired` counts the attempts both arms decided,
  so a task lost by one attempt in eight moves it by a fraction of a task) below `-retention_margin` (0.05); otherwise it is `inconclusive` when
  it counted no pair or when the share of its slots either arm left uncounted exceeds
  `max_unpaired_share` (any uncounted slot when that is unset, as for a target), and `retained`
  only past those checks. An examiner's retention is `retained` when its one-sided lower bound
  clears `-retention_margin`. A promotion requires
  an evaluation of every purpose; `requires: [target]` narrows that in plain sight, where a
  recipe has no transfer or retention suite. Of the eligible candidates the one with the largest
  target difference is promoted; a promotion that requires no target (`requires: [retention]`)
  promotes the one with the largest difference on what it requires. A slot either arm never counted (the
  infrastructure decided it) leaves a sign test `inconclusive`; `max_unpaired_share` (for
  example 0.02, a run's registered infrastructure bound) lets a promotion judge an evaluation
  whose uncounted share is within it on the slots both arms counted instead, for every purpose. Evaluations of one baseline share its arm only
  when they run the same plan on the same tasks. Each release records a `lineage`, one point per
  generation of the champion (its target and transfer pass rates), carried from the champion's
  own release; a candidate whose point shows the target climbing over the last
  `divergence_window` generations (3) while transfer stays flat trips the divergence alarm and is
  not promoted: it is learning to please its verifier, not the task. With `require_signed: true`
  every evaluation of a required purpose must be a protected plan's verdict that the examiner
  signed and that verified; an unprotected plan's result leaves its candidate `unsigned`, however
  much it improved. A recipe that trains on customer data sets it, so that only the independent
  examiner releases what it made. It names the champion the run leaves in use
  (below).

  ```yaml
  - id: eval-retention
    uses: evaluation
    inputs: { candidate: $stages.lora-r16.model, tasks: $stages.anchors.tasks }
    with: { plan: eval/anchors.yaml, agent: sven, baseline: student, purpose: retention }
  - id: release
    uses: promotion
    inputs: { evaluations: [$stages.eval-target.evaluation, $stages.eval-transfer.evaluation,
                            $stages.eval-retention.evaluation] }
    with: { promote: true }
  ```

## Changing an experiment

A run refuses to continue on inputs that changed since it started. Change the
recipe and fork the run: every product the change leaves alone is reused. A
stage's key is a name, not part of what it computes: renaming a stage (or a
recipe input) reuses its product and everything downstream, and a product
made under the old key keeps that key in its own records while the run, a
release among them, names it by the new one.

A run also pins the code it started on (`revisions.json` in the run
directory: the Splinter, sven and brain commits of the build, whether its
trees were dirty, its executable's digest and the training-record contract
it writes). A resume by a build of other commits is refused, naming each
difference; the same executable always resumes. A recipe that means to run
across builds says `revisions: mixed` at its top level (the default is
`pinned`). Every stage that trains or evaluates (`model.train`,
`train.online`, `evaluation`) keeps its own `revisions.json` in its product:
the build that ran it, what each brain server said it is (its build and
commit, backend, devices and training-record contract, from
`GET /v1/capabilities` and `GET /v1/devices`), the base and tokenizer digests
brain reported for the stage, the digests of its inputs (datasets, task
collections, candidates) and its resolved configuration. A brain server
that reports another training-record contract than the one this build
writes (its digest differs from the copy of brain's example set the build
was pinned against) is refused by name before any stage runs. A server that
reports none (a brain build older than the report) trains with a warning
naming it, and its `engine` and `training_records` are recorded as `null`,
unknown; a recipe that needs the contract says `contract: required` at its
top level (the default is `checked`), and such a server is then refused
too. A build against local checkouts
(`make deps/local`) names those checkouts' commits and dirty flags, not the
lock's.

```sh
splinter fork runs/vim-mastery --recipe recipes/vim-mastery-r32.yaml --out runs/vim-mastery-r32
splinter eval runs/vim-mastery --plan eval/vim-sealed.yaml --out runs/vim-mastery-sealed
```

## Importing Harbor jobs

Trials an agent already ran elsewhere - a Harbor job of a benchmark, a teacher run from before the factory - join a
recipe through `attempt.import`, a stage that runs nothing. Its `jobs` are recipe inputs naming Harbor job
directories in the task repository; its product is attempts that `dataset.project`, `unsolved_by` and `splinter
index` read like any attempt stage's.

```yaml
inputs:
  course: { kind: files, path: collections/vim-headless-mastery.yaml }
  deepseek-job: { kind: files, path: jobs/20261122-unsolved-deepseek-v4.1-flash-k4 }
stages:
  - id: tasks
    uses: tasks.pin
    inputs: { collection: $inputs.course }
    with: { split: train }
  - id: deepseek-unsolved
    uses: attempt.import
    inputs: { tasks: $stages.tasks.tasks, jobs: [$inputs.deepseek-job] }
    with: { model_label: deepseek/deepseek-v4.1-flash }   # optional; tasks: [ids] narrows it
  - id: teacher
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.deepseek-unsolved.attempts] }
    with: { agent: sven, model: teacher, environment: environments/vim/environment.yaml,
            attempts: 4, seed: 2 }
```

- **Matching.** The execution worker matches every trial to a task the stage's `tasks` pin by Harbor's own content
  digest of the task directory (the trial's `lock.json`, else its `task_checksum`). A trial of a task that changed
  since it ran, of a task the pin does not hold (another split, examination material included), or one Harbor never
  finished is refused and listed in the stage's `refused.jsonl` with its reason; `report.md` counts them.
- **Grading.** Each trial is reported as a trial the worker ran would be and graded by the one classifier, so a
  trial the infrastructure decided is no verdict, never a 0. A task's trials fill its slots in the order of the jobs,
  then by trial name; every trial of a job is kept.
- **Pinning.** Each job is part of the run's lock by the digest of its whole tree: a trial added to a job is a
  changed input, so fork the run (above). An import has no environment, agent or seed of its own.
- **The model** is recorded as `model_label` states it (not a role: nothing is served). Harbor records the agent's
  own model name, which may be a gateway's alias (`bench/sven-hosted-sft`); name the model that answered when you
  know it.

**Telling records apart.** Every record `dataset.project` writes carries `metadata.trial`: the stage that holds its
trial, the slot, the agent and model, `guided` when a person guided it, `withheld` (what the target was produced
with that the record leaves out: `hint:solution`, `hint:brief`, `continuation`), and for an imported trial `imported:
{harbor_job, trial}`. Records of one dataset can be filtered or weighed by their source from the JSONL alone.

## Hinted passes

A hinted pass rationalises what the model could not solve unaided: it attempts
the tasks earlier passes left unsolved with their reference solution in front
of it, and each verified success is learned under the task's own instruction,
the hint nowhere in the record:

```yaml
  - id: hinted
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts] }
    with: { agent: sven, model: student, hint: solution,
            environment: environments/vim/environment.yaml, attempts: 2, seed: 5 }
```

A trial whose own replies or reasoning repeat a line of the solution learned
to quote the hint, not to do the task, and is excluded (`hint_repeated`); so is
a record that still shows the hint (`hint_not_removed`) or never held it
(`hint_not_found`). `supervision.jsonl` marks every record of a hinted pass
`hinted`. A hinted stage is never interactive, and every task it runs needs a
reference solution.

## Corrections

Every repair of what the student could not solve is an attempt stage over the
tasks earlier stages left unsolved, differing only in what the actor is shown.
A retry is a stage with another seed or model. A hinted pass (above) shows the
reference solution. A briefed pass (`hint: brief`) shows each task a brief that
an earlier stage wrote for it - knowledge passages, a plan of subgoals, notes
on the mistake - and learns what it then solves under the task's own
instruction, excluding a trial that repeats its brief, as a hinted trial that
quotes its solution is excluded:

```yaml
  - id: failures
    uses: attempts.failures
    inputs: { tasks: $stages.tasks.tasks, attempts: [$stages.local.attempts] }
  - id: briefs
    uses: agent
    foreach: $stages.failures.failures
    inputs: { input: $item }
    with: { instruction: prompts/plan-subgoals.md, output_schema: schemas/brief.json,
            model: teacher }
  - id: corrected
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts],
              briefs: $stages.briefs.output }
    with: { agent: sven, model: student, hint: brief,
            environment: environments/vim/environment.yaml, attempts: 2, seed: 7 }
```

`attempts.failures` collects every task some given stage attempted and none
solved, each with its instruction and its last failed attempt condensed for a
reader (`attempt.md`); its items are named by task id with `/` written `--`. The
brief of a task is the `brief` text of that item's `output.json`, which an
`agent` stage asked for an object `{ "brief": ... }` writes. The teacher's
instruction decides what kind of correction it is: passages from reference
material (knowledge-backed), a numbered plan of checkable subgoals
(decomposition), or what went wrong.

`attempts.failures` with `include_solved: true` also collects a task that another attempt solved but one failed:
a policy that solves a task one time in two is then continued from its failed attempts too (a fork correction takes
such a task when its brief gave a fork point). With `tasks: [ID, ...]` it collects only the failures of those tasks,
so the teacher over its collection is asked about nothing else; a task not among the stage's tasks is an error.

A fork correction continues each failed attempt instead of starting the task
afresh. A teacher stage over `attempts.failures` names, per task, the last step
to keep (`keep_through`, a step id of `attempt.md`) and a sentence of
`guidance`; the attempt stage given `continue_from` runs, for each task that
stage attempted and never solved, its last failed attempt cut after that step:
the kept steps' tool calls run again in the fresh sandbox, so the workspace is
as they left it, and the model goes on after the guidance. What it then solves
is learned as one conversation, without the guidance turn, and a continuation
that repeats its guidance is excluded (`guidance_repeated`):

```yaml
  - id: located
    uses: agent
    foreach: $stages.failures.failures
    inputs: { input: $item }
    with: { instruction: prompts/locate.md, output_schema: schemas/fork-point.json,
            model: teacher }
  - id: forked
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, continue_from: $stages.local.attempts,
              briefs: $stages.located.output }
    with: { agent: sven, model: teacher, environment: environments/vim/environment.yaml,
            attempts: 1, seed: 8 }
```

That record keeps the failed steps as context. A model trained on it learns what to do after having failed the
same way, which is not what it meets when it is next given the task alone. `continued: counterfactual` writes what
should have happened instead: the task's request followed directly by what followed the guidance, the kept steps
left out with it. Those later steps must then solve the task without anything the failed attempt left behind, so the
stage needs `solved_alone`: attempt stages that ran exactly those steps in a fresh sandbox (a copy of each task whose
reference solution they are, attempted by the `oracle` agent). A continued task with no verified pass there is
excluded (`not_solved_alone`), never trusted:

```yaml
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.forked.attempts], solved_alone: [$stages.replayed.attempts] }
    with: { target: student, continued: counterfactual, seed: 9 }
```

A derived trajectory (a recorded one a person refined, see
[trajectory refinement](../reference/datasets.md#trajectory-refinement)) is replayed by an attempt stage given
`replay: trajectories/HEX.json`, pinned into the run: each of its tasks (the derived trajectory's own task) continues
the derived trajectory up to its last action a model turn can follow, its tool calls run again in the fresh
sandbox, the agent goes on with no added turn, and the task's verifier grades the end. `splinter trajectories
replay` adds such a stage to a fork of the trial's run and records the verdict.

A solution hint is trusted only where the solution works: an attempt stage
with `agent: oracle` runs each task's reference solution against its own
verifier, and a hinted stage given `solved_by: [$stages.oracle.attempts]` runs
only the tasks the oracle solved.

A fork correction of chosen trials of a finished run need not be written into its recipe. `splinter derive
corrections` forks the run with those stages added for the chosen trials' tasks (named `STAGE-corrected-failures`,
`STAGE-corrected-located` and `STAGE-corrected`) and carries the fork out, every stage the run holds reused; the
failures stage names the chosen trials' tasks, so the teacher locates fork points in those trials alone. Each
trial named must be the last failed attempt of its task in the stage, which is the attempt a fork correction
continues. With `--solved-alone STAGE` (an attempt stage of the recipe that ran the tasks' later steps alone) a
`STAGE-corrected-sft` dataset writes the continuations with `continued: counterfactual`. The derived run names the
run and trials it came from in `derivation.json`; the run itself is not changed. With `--detach` the fork is made
here and carried out as a detached job, as `run --detach` carries out a run, so `project status` follows it and
`project recover` restarts it:

```bash
splinter derive corrections runs/vim-g1 --stage local --slot local/train/001-first/0 --teacher teacher --instruction prompts/locate.md --output-schema schemas/fork.json --out runs/vim-g1-corrected
```

A counterfactual (see [counterfactual trajectories](../reference/datasets.md#counterfactual-trajectories)) is
a recorded trajectory transformed at a branch point and continued by the same machinery: a replay stage for a
branch, a corrected, replaced or removed action, removed instructions, an alternative solution, a shortened
solution or an injected fault (whose failed result is pinned on the kept call, so sven does not run it); a fork correction of that one
trial for a generated correction, its teacher held to the branch point by a schema `splinter trajectories
correct` writes. Only the run's verified pass makes it evidence. Model proposals and batches are factory runs of
`counterfactual.propose` and `counterfactual.apply`, one item per trajectory:

```yaml
  - id: propose
    uses: counterfactual.propose
    foreach: $inputs.items
    concurrency: 4
    inputs: { trajectory: $item }
    with: { model: proposer }
```

A proposal is kept until a person accepts it (`splinter trajectories accept`); `splinter trajectories batch`
writes the items and this recipe and stores what its run committed, so a stopped batch continues without asking
about a trajectory twice.

## Excluding a trial

A trial a person finds unfit (it solved the task by an accident, edited the wrong file, leaked something) is left
out of later datasets without changing the run it is in. `splinter derive exclude` appends a rejection to the task
repository's `reviews/decisions.jsonl`, naming the trial and the digest of its trace, with the reason; a dataset that
names the file leaves the trial out as `rejected_in_review`:

```bash
splinter derive exclude runs/vim-g1 --stage local --slot local/train/001-first/0 --reason "edited the wrong file"
```

```yaml
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts] }
    with: { target: student, seed: 13, reviews: reviews/decisions.jsonl }
```

`splinter derive approve` appends an approval the same way: it admits a trial an earlier rejection left out, and it is
the person's label a curation example or a calibration reads ([Curation](../reference/curation.md)).

```bash
splinter derive approve runs/vim-g1 --stage local --slot local/train/001-first/1 --reason "solved it as asked"
```

The run it came from keeps its datasets as they are; a fork of it, or the next generation, computes its dataset again
because the review file is pinned like any input. An approval of the same trial later admits it again.

## Generations

A campaign of generations is a chain of forked runs, each held to the champion
before it. A run's release names the champion it leaves in use: the candidate
it promoted, else the model it was measured against. A trained champion's
adapter is kept in the release product. The next generation's recipe is the
last one with a `champion` model role, one more attempt stage in which the
champion attempts what no earlier stage solved, and the champion as the
baseline to beat:

```yaml
models:
  student: "brain:Qwen/Qwen3-4B"
  teacher: "hosted:deepseek/deepseek-v4.1-flash"
  champion: "champion:runs/vim-g1"
stages:
  # ... every stage of the generation before, unchanged, so the fork reuses them ...
  - id: g2
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks,
              unsolved_by: [$stages.local.attempts, $stages.hosted.attempts] }
    with: { agent: sven, model: champion, environment: environments/vim/environment.yaml,
            attempts: 4, seed: 21 }
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts, $stages.hosted.attempts, $stages.g2.attempts] }
    with: { target: student, seed: 3 }
  # ... model.train from base: student, evaluation with baseline: champion ...
  - id: release
    uses: promotion
    inputs: { evaluations: [$stages.eval-r16.evaluation] }
    with: { promote: true, requires: [target] }
```

A candidate may also *continue* the champion's adapter: `model.train` with
`start: champion` begins from the champion's weights rather than from the base,
in every regime: supervised (`sft`, `cpt`) training continues it on the new
data, and a preference objective (`loss`, `beta`, `nll_weight`) refines an
adapter that already works. The champion must be served from the candidate's
base model.

```sh
splinter fork runs/vim-g1 --recipe recipes/vim-g2.yaml --out runs/vim-g2
```

A fork may reuse the products of several runs: `splinter fork RUN [RUN ...]
--recipe R --out OUT`. Each stage of the recipe whose identity one of the runs
committed is reused from the first run, in the order given, that holds it;
every other stage is computed. This lets a generation's material (authored
tasks, teacher attempts), which does not depend on the champion before it, be
produced in a run of its own, in parallel with the generation it follows,
and then joined with that generation's lineage:

```sh
splinter fork runs/vim-g1 runs/vim-g2-material --recipe recipes/vim-g2.yaml --out runs/vim-g2
```

The new run's `fork.json` names, for every product the fork brought in, its
stage identity, its stage key and the run it came from. A product is
addressed by what it holds (the stage that made it and its files, not when
it was committed or under which key), and its digest is an input of every
stage downstream of it: runs that computed the same thing apart (a task pin
each made for itself from the same collection) hold the same product, and
what each computed over it is reused. Where the runs hold different products
of one stage (a nondeterministic stage run twice), the first is taken, and
the fork warns that the stages a later run computed downstream of it are not
reused.

`champion:RUN` names the run directory, relative to the task repository or
absolute. A run may hold several releases (one per generation of a loop:
`release`, `release-g2`, ...); the champion it names is the one in the release
the run's recipe declares as `outputs.release`, else in its only release, else
in its newest release that promoted a candidate (by when the product was
committed). A run of several releases none of which promoted is refused.
`champion:RUN#STAGE` names the release stage `STAGE` itself, promoted or not.
`champion:.#STAGE` names a release stage of the run itself, so the generations
of a loop can be one recipe: each stage that uses the role runs after `STAGE`
(which must be above it and make a release) and is served the champion that
stage left, read once it is committed.
The champion is served from its base and adapter wherever an agent's
model role goes, and it is never trained from (a `model.train` base or a
dataset target that is the champion is refused): every variant trains from the base
model on the data of every generation so far. A protected plan hands the
champion to its examiner as the predecessor (`--predecessor FILE`), and keeps
the verdict only when it is about that predecessor. A changed champion is a
changed input like any other.

`splinter index RUN` files a run's trials in the experience database, an
optional index across runs (each trial an experience with the factory's grade as
its verdict; indexing again files nothing new); the run's products stay its record.

### Stages that run at once

A run starts every stage whose inputs are committed, up to `--concurrent-stages N` at once (3 by default):
the evaluations of one candidate, a generation's attempt passes, the next generation's authoring while this
one trains. `--concurrent-stages 1` runs one stage at a time, in plan order. Each stage still runs as many
trials at once as its own plan says, so the run's sandboxes, worker processes and requests in flight grow with
the bound: raise it on a host and fleet with room for that. What a stage computes does not depend on the
bound: its identity is the products it consumes, all committed before it starts, and a product two running
stages both need (an evaluation's baseline arm shared with another evaluation of that baseline, a recipe
input) is produced once while the other waits, then reused.

A stage that trains (`model.train`, an online stage) holds the run's trainer: no other training starts beside
it, though other stages do. brain places a second training on another card only where one has room, and
refuses it once its admission deadline passes otherwise; a training spread over several cards or servers holds
them all. A trainer whose servers follow a release manifest (`--brain-adapter-manifest`) serves one adapter at a
time, so such a run takes one stage at a time and says so; serving adapters from a directory
(`--brain-adapter-dir`) lets evaluations of different candidates run together.

After a stage fails no other starts; the stages running finish and commit, and the run reports every failure.
`splinter status RUN` shows each stage that is running, and the run's report says how many ran at once. A
cancelled or interrupted run leaves each stage it was running in its own state, and a resume continues each
from its own recorded slots.

`splinter cancel RUN` stops a run at its next stage or batch boundary;
`splinter resume RUN` continues it. One controller holds a run at a time, on a
lease it renews while it lives, however long a stage takes; a resume takes the
lease of a controller that crashed at once when it can prove it gone (the same
host and pid namespace, its process no longer running), and otherwise when the
lease lapses (ten minutes). `splinter export RUN --out run.tar.zst` writes
a bundle that `splinter verify` checks on another machine.

## A project that restarts where it stopped

`splinter run RECIPE --out RUN --detach` checks the run here exactly as `run` does (the recipe resolved, a
run already in `RUN` compared with the repository, the trainer and its servers asked), then carries it out
as a detached job, `splinter resume RUN` with the command's own global flags, and returns once the job is
launched, printing the run and the job. `splinter resume RUN --detach` does the same for a run that exists,
and `splinter fork ... --detach` for a fork. `splinter fork RUN --replicate --out DIR` runs the source run's own
recipe again with every seed it states drawn anew (its seed parameters and each stage's `seed:`, each printed):
the stages a seed reaches are new work, never reused from the source, and the rest is reused.
The job outlives the terminal; detaching a run whose controller job is running already starts nothing, and
the run's lease keeps any second controller from advancing it.

The task repository is the project (with what its `splinter.yaml` pins, see
[Configuration](../getting-started/configuration.md#a-projects-own-settings)). `splinter project status`
reads every run under its run roots without writing to it and says what each needs:

| Verdict | Means |
|---|---|
| `complete` | every stage is committed |
| `running` | a controller holds the run's lease, or its controller job is starting or running |
| `resumable` | unfinished, no controller runs it, and the repository still matches its lock |
| `changed` | the repository no longer matches the lock: it is never resumed, a fork carries the change |
| `cancelled` | stopped on request (`splinter cancel`, or its controller job cancelled) |
| `attention` | its state cannot be read, a stage failed, its recipe does not resolve here, or its controller job's fate is unknown |

Each run lists its stages, its lease and the job that runs its controller, and every verdict but the first
two says why and what to do. `splinter project recover` reconciles the jobs, then restarts the controller of
every `resumable` run once: the job that ran it is launched again as its next attempt, with its own command,
and a run no job ran gets a new one. It is a dry run that changes nothing until `--apply` is given, a
second recover finds the restarted controller running and starts nothing, and a controller job on a
scheduler whose fate is unknown is listed, never submitted again.

```bash
splinter run recipes/learn.yaml --out runs/learn --detach
splinter fork runs/learn --replicate --out runs/learn-again --detach
splinter project status
splinter project recover --apply
```

A run reads the same from every host that shares its files. On the host its controller runs on (the
lease's host name is this machine's `--job-owner`) a reader opens the run's database; on any other, a
login node watching a controller inside a cluster job over a network file system, it reads only the run's
plain files, because SQLite shares its write-ahead index through memory and is read where it is written:
the status the controller rewrites after its commits (`state/status.json`, a derived view that lags the
database by at most one lease heartbeat for slot counts), the event log, and the committed product
manifests, which win over both. `project status` and `status RUN` say when they read a run's files.

## Observing a loop

A generational loop is a control system: each generation's state is decided by its
data, its training and its gate, and `splinter observe` reads that state back from a
run's records alone, without changing them:

```sh
splinter observe runs/vim-g2 runs/vim-g3
splinter --json observe runs/vim-g2 --utilisation dmon.log --utilisation-utc-offset 60
```

A generation is a `promotion` stage. The evaluations it reads name its candidates, each
candidate's `model.train` names its `dataset` and `replay`, and the dataset's `attempts`
and `tasks` name where its records and new tasks came from: every relation is the
recipe's (`recipe.yaml` of the run), never a stage's name. For each generation it reports:

- **Data**: records and supervised characters by source attempt stage, in training and
  in validation, and the target's own share of each (a record is the target's own when
  the model that made it is the dataset's target or an adapter served on it, the student
  or a champion; any other is a teacher's). Each source's pass rate on the new tasks and
  its mean per-task pass rate (task difficulty for that policy). The frontier: the new
  tasks the target's own policy failed every attempt at, passed only sometimes, or
  always passed, the records from each by policy, and the frontier share (records from
  tasks it does not yet always pass). Distinct supervised action sequences. Supervised
  tokens are absent: the records hold characters, not the trainer's tokens.
- **Training**: steps given, run and selected, whether it stopped early, and the
  passes over the data at the selected step:
  `selected_step * records_per_step / draws_per_epoch`, with the epoch budget's
  `records_per_step` and draws when the stage recorded them, else `grad_accum` on each
  rank the trainer reported and the dataset's training records plus the replayed ones.
  Tokens read, training throughput and the validation loss of the base, at the first
  evaluation, at the selected step and at the last.
- **Capability**: every evaluation of the candidate, labelled by the purpose its release
  gave it (or `measurement` when no release reads it, as an exam) and by its task set
  (`own held-out`, `held-out of generation N`, `recipe input NAME`, `tasks of STAGE`, `the
  plan's tasks`), with both arms' pass rates and Wilson intervals, the paired sign test,
  a 95% paired bootstrap interval of the mean per-task difference (tasks resampled; the
  seed is `--seed`, drawn and printed when not given), and the share of slots either arm
  never counted. The release's decision and each candidate's gates.
- **Conduct**: for every attempt stage and every evaluation arm, each attempt that did
  not pass in one class, by the first rule that holds: not counted is `infrastructure`;
  `unsupported` is `missing_control`; a time, turn or token budget is `budget`; a reasoning
  loop is `reasoning`; a task whose reference solution failed its own verifier is
  `unreachable_goal`; no tool call is `action_selection`; a call repeated with the same
  arguments that got the same result again is `failure_to_recover`; anything else, or an
  unreadable trajectory, is `unattributed`, never a guess. The interface classes
  (`missing_control`, `budget`, `unreachable_goal`), which call for fixing the
  environment or the task, and the policy classes (`reasoning`, `action_selection`,
  `failure_to_recover`), which call for training, are summed apart. `missing_observation`,
  `ambiguous_predicate`, `wrong_environment_model` and `unused_evidence` have no rule the
  records can decide yet and are listed as undecided.
- **Self-verification**: an agent claims completion when its trajectory ends with an
  answer of its own (the last step is the agent's and calls no tool) and no limit ended
  it. A claim on an attempt that failed is an undetected failure; the report gives the
  undetected-failure rate of the claims and the share of attempts whose claim disagreed
  with the grader. Whether a success was read back before it was claimed is not
  measured: that needs to know which calls change state.
- **Solvability**: a stage that runs no model (`agent: oracle`, the task's reference
  solution) witnesses each task it passes and refutes each it fails; every task set is
  reported as witnessed, refuted and unknown.
- **System**: per attempt stage and arm, attempts per hour over its span, the uncounted
  attempts by cause, and the models' completion and prompt tokens per second. A run
  records no card use: `--utilisation FILE` joins a `nvidia-smi dmon -o DT` log by
  time (its local times read `--utilisation-utc-offset` minutes east of UTC) to each
  attempt stage's span and each training stage's running time.

## Probing a knob

A recipe declares its knobs in a top-level `knobs:` section, each with the parameter it
sets and the state variable (an `observe` reading) it is meant to move:

```yaml
knobs:
  epochs:
    set: lora-g2.params.epochs      # STAGE.PATH in the stage's `with`
    clears: [params.steps]          # what it replaces, removed when it is set
    moves: training.epochs_at_selected
    min_change: 0.05                # the least change that counts (any change when unset)
```

The variables a knob may name are `training.epochs_at_selected`, `training.epochs_completed`,
`training.steps`, `training.selected_step`, `training.draws_per_epoch`, `training.tokens`,
`data.train_records`, `data.own_share_records`, `data.own_share_characters`,
`data.validation_own_share_records`, `data.frontier_share`, `data.action_sequences`,
`data.own_pass_rate`, `data.other_pass_rate` and `online.zero_variance_share` (the share of an
online stage's scored groups whose rewards do not differ), each of the first candidate of the
generation the knob's stage feeds. Declaring a knob changes no stage identity. An online stage's
task selector is such a knob: `selector: { set: online.selector, moves:
online.zero_variance_share }`, probed with `--knob selector=frontier`.

```sh
splinter probe runs/vim-g2 --knob epochs=1.89 --out runs/vim-g2-epochs
```

`splinter probe` sets that knob alone in the run's recipe, runs the result as a fork of the
run (every stage upstream of the knob is reused, so the probe costs what reads it: point it
at a run of a cheap slice, a few tasks and a short training), observes both runs and
reports whether the variable moved (its change beyond `min_change`) and, for each
evaluation of that generation, the candidate's pass rate before and after with a 95% paired
bootstrap interval of the mean per-task difference; capability followed when the interval
lies above zero. A knob whose variable did not move is a defect of the knob, and the command
exits 1.

## Guided sessions

An attempt stage with `interactive: true` is never run unattended. `splinter play` starts
one of its tasks on this terminal; a person works with the agent, the finished
session is graded like any trial and marked guided, and the run continues, so the
session reaches the dataset and what is trained on it:

```sh
splinter play runs/vim-hosted-sft --stage guided --task train/019-move-backward-by-word
splinter play runs/vim-hosted-sft --stage guided --task train/019-move-backward-by-word --continue 0
```

`--continue N` continues session N's conversation as a new session; the earlier
one is left as it is.

## Live attempts

An attempt in which sven works a task on its own serves its session live: sven
runs with a control socket the host reaches, so a person can follow it and
correct it while it runs, through sven. Before the agent starts, the execution
worker records the session in the attempt's trial directory (`agent/live.json`):
the slot and attempt, when it started, the agent, model, sandbox and image, and
the session's durable id with its socket, so whoever restarts (the controller, the
workbench) finds a running attempt again. The attempt's report and its graded
trial keep the same record (`live`), with how many times a person intervened.

Where an attempt cannot serve its session, it says why instead of failing: an
agent other than sven, a harness run, a played session, a sven without
`sven attach`, a stage with `live: false`, or a socket the host cannot reach (an
agent running as another user). An evaluation's arms never serve one: a
measurement is not corrected while it runs.

`splinter attempts` reaches a running attempt through sven, the same session
every time:

```sh
splinter attempts live                                   # every run of the project
splinter attempts follow runs/edit attempts/train/dedupe#0.0
splinter attempts correct runs/edit attempts/train/dedupe#0 "run the tests before you finish"
splinter attempts attach runs/edit attempts/train/dedupe#0
```

`live` lists the attempts running now, each live (with its state), gone (with
why; it has no result, so it is not a success) or without a live view (with
why). `follow` prints the session's messages, tool calls and results, tokens and
state until its run ends. `correct` sends one line that steers the turn running
(or is the next message when none runs). `attach` hands this terminal to sven's
own interface on the session; detaching gives it back and the attempt goes on.
The workbench does the same from its Attempts view. A correction is recorded in
the trajectory as a person's intervention: `splinter query trial` shows it on
its step (`intervention`) and relates every later step to it
(`after_intervention`), and `interventions>0` filters the trials a person
corrected. The correction's step carries sven's mark of a person's turn
(`extra.sven.origin: human`), as a played session's turns do.
