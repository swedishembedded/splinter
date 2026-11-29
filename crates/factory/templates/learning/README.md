<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Learning a domain with Splinter

Written by `splinter init --template learning`; yours to change. This repository teaches a model to edit text files
with the shell's text tools, and holds nothing but what is particular to that: where the agent works, what there is to
learn, how competence is examined and which learning recipe is used. Replace each with your own domain's.

| File | What it says |
|---|---|
| `environment/environment.yaml` | where the agent works: the image (`Dockerfile`), its workspace, the sandbox and the network; add `tools:` to offer MCP servers |
| `environment/Dockerfile` | what is installed in the image |
| `sources/` | the documentation practice is made from, one `##` section per topic |
| `exams/eval/*.yaml` | the exams, one task per file: the request, the files at the start and the files expected at the end |
| `collections/exams.yaml`, `eval/exam.yaml` | the exams as a collection, and how a candidate is compared with its baseline on them |
| `recipes/learn.yaml` | the experiment: practice authored from the sources, attempted by the student and the teacher, one adapter trained on the verified attempts and examined |

Run it from this directory (the models are served by the `brain` connection: `splinter config`):

```sh
splinter validate recipes/learn.yaml
splinter plan --expanded recipes/learn.yaml     # every stage the standard workflows expand into
splinter run recipes/learn.yaml --out runs/learn
```

`splinter workflows` lists the standard workflows the recipe uses and `splinter workflows NAME` prints one. A task you
write by hand is one file in `exams/` or under a practice collection:

```yaml
schema: splinter.task/v1
environment: environment/environment.yaml
instruction: Remove the duplicate lines of names.txt, keeping the first of each.
initial: { files: { names.txt: "Alice\nBob\nAlice\n" } }
expected: { files: { names.txt: "Alice\nBob\n" } }
family: deduplication
```
