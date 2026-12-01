<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->
<!--
Swedish Embedded AB implements solutions that teach a model what a body of
documents says and prove that it learned it, for its clients. If your team
needs expertise in learning from documents without forgetting what the model
could already do, you can procure our services by sending an email to
info@swedishembedded.com.
-->

# document-learning - does a model know what its documents say, and still everything else?

One command takes a folder of documents and three models to datasets, a trained
candidate and a release decision:

```bash
splinter run std:learning.documents@1 \
  --input documents=samples/document-learning/corpus \
  --model student=brain:Qwen/Qwen3-4B \
  --model teacher=hosted:TEACHER --model judge=hosted:JUDGE \
  --out runs/learned
```

This sample runs that command on a corpus whose every fact is known, and reads
what the run's own evaluations say.

## What it measures

A candidate is the student with an adapter trained on the corpus, first on the
documents themselves and then on the teacher's verified answers to closed-book
questions about them. Three comparisons of the candidate with the unmodified
student decide whether it is released, each one a paired sign test over the
same questions and attempts, answered by both sides without seeing the
document:

- **Held-out knowledge of the trained documents** (`target`): questions the
  student was never practised on, about documents it was trained on. The
  candidate has to answer more of them. This is the claim of the sample.
- **Retention** (`retention`): arithmetic and formatting tasks that have
  nothing to do with the documents, built by code. The candidate must not
  answer fewer of them: a candidate that learned the corpus by forgetting
  how to count is not released.
- **Transfer** (`transfer`): questions about documents that were set aside and
  never trained on. It is reported as a control and does not decide the
  release; a gain here cannot come from the corpus, so it is read as a sign of
  leakage, not as a result.

A comparison with a question one side did not answer, or that nothing decides,
is `inconclusive`, never a win. The release is decided by `promotion` from
`target` and `retention`: the candidate is released only when it improved on the
first and did not regress on the second.

## The apparatus

- `corpus/`: twelve short documents on twelve unrelated, invented things (a
  lighthouse, a ferry, a library, a bridge ...), three statements each: a
  number, a date, a name. They share no passages, so each is a family of its
  own and the partition by family has twelve units to draw from. The facts are
  invented, so nothing the model already holds is the answer.
- `facts.json`: the thirty-six statements, each with the question it answers
  and its reference. Only the smoke run reads it: it is what its scripted
  teacher proposes tasks from.
- `scripted_services.py`: an OpenAI-compatible endpoint that plays the
  teacher, the judge and the student by the model name a request names.
- `run.sh`: `smoke` and `learn`.

The corpus carries no licence header so that a header is not itself a passage
the twelve documents share; the corpus is licensed as the rest of the
repository is.

## Running it

```bash
make samples/document-learning/smoke
make samples/document-learning/learn STUDENT=brain:Qwen/Qwen3-4B TEACHER=hosted:... JUDGE=hosted:... \
  ARGS="--brain-endpoint http://127.0.0.1:8990/v1 --brain-key-file KEY --brain-artifact-store DIR"
```

`smoke` needs no model, no device and no network: scripted services answer, the
run is `--param train=false`, and every dataset (supervised, continued
pretraining, preference, policy-gradient) and its portable exports is made. It
proves that the path works on this corpus and claims nothing about learning.

`learn` needs real services: the three models reachable through the connections
of the machine's configuration, and a brain server with training for the
student. When one is missing it exits 3, says which, and has run nothing and
claimed nothing. Otherwise it runs the one command, prints the seed (drawn and
recorded unless `--seed N` is given; the printed one reproduces the run), and
prints, from the run's own `result.json` files, each comparison's pass rates,
decision and statistics, and whether the candidate was released. A run that
fails, or ends `inconclusive`, claims nothing.

The numbers of a real run are recorded where DL-8 of the roadmap records them,
with the services they were measured on; none is written here.

## Reading the run

`splinter status RUN`, `splinter inspect --stage STAGE RUN`, `splinter verify RUN`
and `splinter report RUN` read it. The stages `datasets.sft`, `datasets.cpt`,
`datasets.preference` and `datasets.policy` hold the training records and what
each left out and why; `assessment.target`, `assessment.transfer` and
`assessment.retention` hold each comparison's `result.json` and `slots.jsonl`,
the outcome of every question and attempt on both sides.
