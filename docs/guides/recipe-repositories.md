<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Writing a recipe repository

A recipe repository teaches a model one domain. It holds what is particular
to that domain and nothing else: where an agent works, what there is to learn,
how competence is examined, and which learning method is used. Everything a
learning run does beyond that - authoring practice, proving it, collecting and
selecting experience, training, measuring, releasing - is Splinter's, in
workflows a recipe names. This page builds one by hand, from an empty
directory; `splinter init --template learning DIR` writes the same files.

## 1. Where the agent works

An environment says what the agent's sandbox holds and what it may reach. A
task written by hand runs in its `image`: a Dockerfile beside the file, the
files it copies, and the workspace each task's files are placed in. `tools`
offers MCP servers; without them the agent works with its own shell.

```yaml
# environment/environment.yaml
schema: splinter.environment/v1
sandbox: { resources: { cpus: 2, memory_gb: 4, timeout: 10m } }
network: { mode: model-gateway-only }
image:
  dockerfile: Dockerfile
  context: [tool.py]
tools:
  - { name: edit, command: python3, args: [/usr/local/lib/tool.py] }
```

## 2. A task, by hand

A task is one file: the request, the files the agent starts with and the files
it must leave. The verifier compares the workspace with them byte for byte.

```yaml
# exams/eval/dedupe-names.yaml
schema: splinter.task/v1
environment: environment/environment.yaml
instruction: Keep each name of names.txt once, where it first appears.
initial: { files: { names.txt: "Alice\nBob\nAlice\n" } }
expected: { files: { names.txt: "Alice\nBob\n" } }
family: deduplication
```

A directory of tasks is a collection; the first directory of a task's path is
its split (`eval/`, `train/`):

```yaml
# collections/exams.yaml
schema: splinter.collection/v1
name: exams
root: exams
```

A task that a byte comparison cannot judge names a command instead
(`verify: { command: { run: ./check.sh, directory: checks } }`).

## 3. The experiment

A recipe composes standard workflows (`splinter workflows` lists them;
`splinter workflows NAME` prints one). Models are named by role, and how an
agent works (its runtime, arguments, prompt, budget) is a profile stated once:

```yaml
# recipes/learn.yaml
schema: splinter.recipe/v2
name: learn
inputs:
  sources: { kind: files, path: sources }          # the documentation, a ## section per topic
  exams: { kind: files, path: collections/exams.yaml }
models: { student: "brain:Qwen/Qwen3-4B", teacher: "brain:Qwen/Qwen3-8B" }
agents: { agent: { agent: sven, budget: { completion_tokens: 16384, turns: 30 } } }
stages:
  - { id: sections, uses: source.ingest, inputs: { documents: $inputs.sources } }
  - { id: exams, uses: tasks.pin, inputs: { collection: $inputs.exams }, with: { split: eval } }
  - id: practice                                    # authored, proven reachable, asked for last
    uses: recipe
    inputs: { sections: $stages.sections.sections }
    with: { recipe: std:practice.outcome-first@1, models: { author: teacher }, agents: { teacher: agent },
            params: { environment: environment/environment.yaml, reproduce_seed: 1 } }
  - id: experience                                  # proven by the oracle, attempted by both models
    uses: recipe
    inputs: { collection: $stages.practice.tasks }
    with: { recipe: std:experience.student-teacher@1, agents: { student: agent, teacher: agent },
            params: { environment: environment/environment.yaml, oracle_seed: 2,
                      student_attempts: 4, student_seed: 3, teacher_attempts: 2, teacher_seed: 4 } }
  - id: learn                                       # trained on verified attempts, examined
    uses: recipe
    inputs: { collection: $stages.practice.tasks, exams: $stages.exams.tasks,
              attempts: [$stages.experience.student, $stages.experience.teacher] }
    with: { recipe: std:learning.sft@1, agents: { student: agent },
            params: { holdout_percent: 25, holdout_seed: 5, max_block: 8192, dataset_seed: 6,
                      training: { rank: 16, steps: 200 }, train_seed: 7,
                      exam_plan: eval/exam.yaml, unseen_plan: eval/exam.yaml } }
```

`splinter validate recipes/learn.yaml` checks it and everything it names,
`splinter plan --expanded recipes/learn.yaml` shows every stage the workflows
expand into with its values, and `splinter run recipes/learn.yaml --out
runs/learn` runs it; a run stopped anywhere resumes without repeating work.

## 4. Arms, seeds and generations

An experiment of several arms is one recipe with parameters and a study that
names their values; each cell runs as a fork of the cells before it, so what
they share is computed once ([studies](learning-factory.md#studies)). A
stage's `when:` keeps a measurement for some cells only. A loop of
generations is one recipe: each generation's champion is the release stage
above it (`champion:.#release`), and `std:learning.generation@1` is one later
generation.

## 5. What only the domain knows

When a domain knows more than a files comparison - how its tasks are checked,
how a reference is replayed from an agent's tool calls - it adds an operator:
a program the repository ships, declared in `operators/NAME.yaml`, that a
recipe uses like a built-in step. A Python operator imports Splinter's SDK
(`import splinter_operator as op`), which Splinter puts on its path, and holds
the domain's logic alone ([operators](learning-factory.md#the-task-repositorys-own-operators)).

## 6. This machine

How models are reached and how many attempts run at once are the machine's,
never the repository's: `splinter config set connections.brain ...` and
`splinter config set execution.concurrency '{agent: 64, attempt.collect: 128}'`
([configuration](../getting-started/configuration.md)). The same repository
runs, and makes the same products, on a laptop and on a cluster.
