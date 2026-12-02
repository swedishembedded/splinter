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

This sample runs that workflow through the SDK (`splinter-sdk`, the one way to
embed Splinter) on a corpus whose every fact is known, and reads what the run's
own evaluations say.

## What it measures

A candidate is the student with an adapter trained on the corpus, first on the
documents themselves and then on the teacher's verified answers to closed-book
questions about them. Three comparisons of the candidate with the unmodified
student decide whether it is released, each one a paired sign test over the
same questions and attempts:

- **Held-out knowledge of the trained documents** (`target`): questions the
  student was never practised on, about documents it was trained on, answered
  by both sides without seeing the document. The candidate has to answer more
  of them. This is the claim of the sample.
- **Retention** (`retention`): arithmetic and formatting tasks that have
  nothing to do with the documents, built by code, answered closed-book. The candidate must not
  answer fewer of them: a candidate that learned the corpus by forgetting
  how to count is not released.
- **Transfer** (`transfer`): questions about documents that were set aside and
  never trained on, answered open-book (each answer is shown the passage it
  rests on). It asks whether training left the model able to read a document
  it has not seen. It is reported as a control and does not decide the
  release; a gain here cannot come from the corpus, so it is read as a sign of
  leakage, not as a result.

A comparison with a question one side did not answer, or that nothing decides,
is `inconclusive`, never a win. The release is decided by `promotion` from
`target` and `retention`: the candidate is released only when it improved on the
first and did not regress on the second. The level of the sign test is shared
between those two comparisons, so the exam needs at least six tasks the
candidate answers better, and none it answers worse, to decide. `learn` sets
`exam_percent`, `transfer_percent` and `min_records` (constants of `src/main.rs`) so that
twelve documents leave an exam of well over six tasks, a transfer side of
a few documents and a supervised dataset small enough to train on (the workflow's
own floor of 50 records, for a corpus of a real size, would end this run at its
datasets); `--param NAME=VALUE` changes any of them. Continued pretraining is off
(`--param cpt=true` asks for it) until a measured run shows it beats supervised
training alone at held retention.

## The apparatus

- `corpus/`: twelve short documents on twelve unrelated, invented things (a
  lighthouse, a ferry, a library, a bridge ...), three statements each: a
  number, a date, a name. They share no passages, so each is a family of its
  own and the partition by family has twelve units to draw from. The facts are
  invented, so nothing the model already holds is the answer.
- `facts.json`: the thirty-six statements, each with the question it answers
  and its reference. Only the smoke run reads it: it is what its scripted
  teacher proposes tasks from.
- `src/`: the program, `document-learning`. `workflow.rs` is the one workflow
  run through the SDK (bind, resolve, carry out); `scripted.rs` is the smoke
  run's services (the SDK's scripted endpoint, answering as the teacher, the
  judge and the student by the model a request names); `report.rs` reads what
  the run's own files say.

The corpus carries no licence header so that a header is not itself a passage
the twelve documents share; the corpus is licensed as the rest of the
repository is.

## Running it

```bash
make samples/document-learning/smoke
make samples/document-learning/learn STUDENT=brain:Qwen/Qwen3-4B TEACHER=hosted:... JUDGE=hosted:... \
  OUT=runs/document-learning \
  ARGS="--brain-endpoint http://127.0.0.1:8990/v1 --brain-key-file KEY --brain-artifact-store DIR --brain-adapter-dir DIR"
```

or the program itself: `cargo run --release -p splinter-document-learning -- smoke` and
`... -- learn --student ... --teacher ... --judge ... --out DIR --brain-endpoint URL ...`.
It finds its corpus and facts beside its source, so it runs from any directory;
`--corpus DIR` names another corpus, and `--out` is the only place it writes
(`smoke` uses a scratch directory when it is not given).

`smoke` needs no model, no device and no network: scripted services answer, the
run is `train=false`, and every dataset (supervised, continued pretraining,
preference, policy-gradient) and its portable exports is made. It proves that
the path works on this corpus and claims nothing about learning.

`learn` needs real services: the three models reachable through the connections
of the machine's configuration (`splinter config`), and a brain server with
training for the student. When one is missing, or the models cannot be reached
from the machine's connections, it exits 3, says which, and has run nothing and
claimed nothing. Otherwise it runs the workflow into `OUT`, says the seed (drawn
and recorded unless `--seed N` is given; the printed one reproduces the run),
and prints, from the run's own `result.json` files, each comparison's pass
rates, decision and statistics, and whether the candidate was released. A run
that stops is continued by `splinter resume OUT`; one that fails or ends
`inconclusive` claims nothing. Ctrl-C stops the run and drops the model calls it
waits for; what is committed is kept.

The numbers of a real run are recorded where DL-8 of the roadmap records them,
with the services they were measured on; none is written here.

## A larger corpus

Twelve documents are too few to show learning: a small student answers almost
nothing closed-book, few tasks are decided by code, and the supervised dataset
is tiny. `corpus` writes as many invented documents as a run needs, drawn from
a seed, so the same command writes the same bytes on every machine:

```bash
cargo run --release -p splinter-document-learning -- corpus --documents 120 --seed 7 --out /tmp/dl-corpus-120
# or: make samples/document-learning/corpus DOCUMENTS=120 OUT=/tmp/dl-corpus-120 ARGS="--seed 7"
cargo run --release -p splinter-document-learning -- learn --corpus /tmp/dl-corpus-120/corpus \
  --student brain:Qwen/Qwen3-4B --teacher hosted:TEACHER --judge hosted:JUDGE \
  --out /tmp/dl-run-120 --brain-endpoint http://127.0.0.1:8990/v1 \
  --brain-key-file KEY --brain-artifact-store DIR --brain-adapter-dir DIR
```

`--documents` defaults to 120 and `--seed` to 7; `--out` must be new or empty
and gets `corpus/` (the documents, the directory to give a run as its input,
`--input documents=/tmp/dl-corpus-120/corpus`) and `facts.json` beside it, as in
the sample's own directory: the answer key is kept out of the documents, or a
run would train on every answer.
Each document is Markdown of about a hundred words in two to five sections
(History, Location, Measurements, Visiting, People) about one invented site (a
lighthouse, a ferry, a bridge, a library, an observatory ...) in an invented
town, and states four to eight facts. Every fact is one sentence with a short
exact answer (a year, a count or measure with its unit, a time, a price, the
name of an invented person or town), so the code verifiers decide recall tasks
about it. Every document also states how many visitors it welcomed in spring
and in summer, two quantities of one unit whose total it never states, so an
arithmetic question that asks for the total has a number a code verifier can
grade. `facts.json` lists each fact with its question and reference, in the
format of the sample's own (`smoke --facts` reads it). The towns and people come from
pools far smaller than the corpus, so documents share them and questions
across documents can be asked. Names are made from invented syllables; nothing
names a real person, place or brand. The generated corpus is not committed.

## Serving several local models

A real run with three local models pins one `brain serve` to each, so that
no request evicts another model: `brain serve --openai PORT --checkpoint
CHECKPOINT --ctx N --max-batch N` for the student, the teacher and the judge,
each on its own port and under its own connection (`brain`, `teacher`,
`judge`), and the run names them as
`--model student=brain:... --model teacher=teacher:... --model judge=judge:...`.
The teacher's `--ctx` sizes the windows its documents are shown through. The
"Serving several local models" section of the manual's guide to learning from
documents gives the whole setup, with the connections it needs.

## Reading the run

`splinter status RUN`, `splinter inspect --stage STAGE RUN`, `splinter verify RUN`
and `splinter report RUN` read it. The stages `datasets.sft`, `datasets.cpt` (with `cpt=true`),
`datasets.preference` and `datasets.policy` hold the training records and what
each left out and why; `assessment.target`, `assessment.transfer` and
`assessment.retention` hold each comparison's `result.json` and `slots.jsonl`,
the outcome of every question and attempt on both sides.
