<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Learn from documents, directories and commands

Use this guide to teach a model what a body of documents says and to check that
it learned it, with one command. The run is the [learning
factory](learning-factory.md)'s: one controller, every stage's product committed
under the run directory, `splinter resume` continuing a stopped run without
repeating anything finished, and `splinter inspect RUN --stage STAGE` showing
what a stage made. Every option is in the [command reference](../reference/cli.md).

## The command

```bash
splinter run std:learning.documents@1 \
  --input documents=/path/to/any/documents \
  --model student=brain:Qwen/Qwen3-4B \
  --model teacher=hosted:TEACHER --model judge=hosted:JUDGE \
  --out runs/learned
```

No recipe and no task repository is needed: the standard workflow is the recipe,
and the flags are its bindings. `--input` is a file or a directory of
documents (plain text and Markdown, JSON and JSON Lines records with a text
field, an optional `manifest.jsonl` giving a path its title, author, year and
terms); the run copies what is there and never reads the originals again. A
`--model` is `CONNECTION:NAME` of a connection in the machine's configuration.
`--param NAME=VALUE` sets a parameter of the workflow and `--bindings FILE` gives
all of these from a file (`splinter.bindings/v1`; a flag beside the file wins).
`splinter plan std:learning.documents@1 --expanded ...` shows every stage with
its resolved parameters before anything runs, and `splinter workflows
learning.documents@1` prints the workflow.

The three roles are the only models the run needs, and none of them is an
agent: tasks are answered closed-book by the model itself.

| Role | What it does | It must be |
|---|---|---|
| `teacher` | proposes closed-book tasks from each document, and answers each shown the passage it rests on | the strongest model you have |
| `judge` | grades the answers of kinds code cannot (a summary, an explanation) | another model than the teacher and the student: a model does not grade its own answers |
| `student` | the model that learns, answering closed-book and trained from its base | served by brain with training, when a candidate is trained |

The judge is part of every run, so its role has to be bound even when no task
needs it; bind it to a model other than the teacher and the student, which
validation requires. A judge's verdict stands only where the run measured it
precise: it is shown answers that code already graded, the student's and the
teacher's, and its precision on its passes and on its fails is recorded as its
calibration, which needs at least `calibration_labels` (10) passes and as many
fails among them (the teacher's open-book answers are the passes a student that
knows little cannot give). A call the judge fails leaves one answer out of the
measurement, not the run. When the answers hold fewer labels of either outcome than that, the run does not
fail for it: the judge is left uncalibrated, its stage writes `uncalibrated.json`
(the labels it had and the labels it needed) and a report saying that the judge
was not calibrated, and every stage that would have held the judge to a
calibration treats it as abstaining on both outcomes and asks it nothing. The
tasks only a judge grades are then left out of the exam and the transfer tasks,
and the answers it would have graded do not become training records.

## Serving several local models

A role bound to a local model is served by a brain server, and one `brain
serve` over a model store loads a model when a request names it and evicts
another to make room. A run whose roles are three different models asks all
of them all the time, so on one server they swap in and out request by
request, and each load is paid again. Pin one server to each model with
`--checkpoint`, on its own port, and give each its own connection:

```bash
brain serve --openai 8990 --checkpoint <student checkpoint> --ctx 4096 --max-batch 4 --api-key-file KEY &
brain serve --openai 8991 --checkpoint <teacher checkpoint> --ctx 6144 --max-batch 4 --api-key-file KEY &
brain serve --openai 8992 --checkpoint <judge checkpoint> --ctx 6144 --max-batch 4 --api-key-file KEY &
```

```yaml
# the machine's configuration (`splinter config`): `slots` is the server's --max-batch
connections:
  brain:   { protocol: openai, url: "http://127.0.0.1:8990/v1", token: "file:/etc/splinter/brain.key", slots: 4 }
  teacher: { protocol: openai, url: "http://127.0.0.1:8991/v1", token: "file:/etc/splinter/brain.key", slots: 4 }
  judge:   { protocol: openai, url: "http://127.0.0.1:8992/v1", token: "file:/etc/splinter/brain.key", slots: 4 }
```

```bash
splinter run std:learning.documents@1 --input documents=DIR \
  --model student=brain:STUDENT --model teacher=teacher:TEACHER --model judge=judge:JUDGE \
  --out runs/learned
```

The name after the colon is the model id the server lists (`GET /v1/models`).
`--ctx` is the context of every request to that server: the generator sizes
each window of a document to the teacher's context and to `window_bytes` (4096 by
default), whichever is smaller, and shows as many sections as fit in it (at most
`sections_per_request` when that is given); a longer section is cut at sentence ends to
that size. A longer `--ctx` therefore means larger requests only up to `window_bytes`,
and a context too small to hold the brief and a reply is refused with the size it needs.
`--max-batch` is how many sequences the server carries together, which is how
many of the run's requests it answers at once; a server whose slots times
context do not fit its devices refuses to start. Say it in the connection's
`slots`: the run asks that server no more requests at once than that (all its
stages together), and a stage over its models runs that many items at once. A
call waits for its turn at the server before its deadline starts, so a
deadline bounds the work and not the queue; a server that sends its headers and
then goes silent gives up its turn after the connection's first-byte limit. A connection that
states no `slots` is asked as many as `--attempt-concurrency` says (16 when it
is not given). A reply is asked for no more tokens than the tasks it asks for
need (512 a task; `max_output_tokens` of `task.generate` states another
bound) and the context leaves, a request asking for as many tasks as that
room holds at 512 each (at least one), and a context the
server does not list is taken as 8192 tokens, with a window it refuses for its
size shown again over half the room. A connection is one URL, so
one server is one connection; the connection named `brain` is the one asked
as brain's own client, which switches a reasoning model's thinking off for a
caller that wants an answer.

Every model of the run is asked the same way, whatever its role: a reasoning
model (Qwen3, for one) thinks before it answers unless its request says
otherwise, and a teacher or generator that thinks spends its reply on the
reasoning, so the run asks every request with the reasoning block closed
(`chat_template_kwargs.enable_thinking: false`) unless `--thinking` is given,
or the connection states `thinking: true` (`thinking: false` closes it for one
connection whatever the flag says). A brain server and a server on this
machine or a private network (by its address) are always sent the control; any
other OpenAI-compatible server, a host of the local network addressed by name
included (it is taken to be hosted), only when its connection states `thinking`
itself, since a hosted API may refuse a
request field it does not know (OpenAI's own API and Anthropic connections have
no such control, and a reasoning model behind them reasons as its provider
decides). When the models think, `task.generate`
allows each request `reasoning_tokens` beside its reply (4096 when the stage
states none, and no more than a quarter of what the context leaves; a smaller
context gives less); the supervised dataset is still made and trained in
no-think mode, as its `thinking: false` says. The setting is in the stage's
identity and in the connections the run pins, so a different setting makes
new products.

## What the run does

`std:learning.documents@1` is made of five workflows, each usable alone
(`std:NAME@1`):

| Workflow | What it makes |
|---|---|
| `corpus.prepare@1` | documents read once, scrubbed of credentials when `redact: true`, counted once, grouped into families of near-duplicates, labelled with their terms, and partitioned by family into `train`, `validation` and `transfer` sides (the same seed gives every family the same side whatever else is in the corpus, and a family is never on two sides) |
| `knowledge.tasks@1` | tasks proposed from each document in a stage of its own (a changed document regenerates alone), admitted only when the evidence they quote is in the document verbatim, and split into the practice a model learns from and the exam it is measured on |
| `knowledge.experience@1` | the student's closed-book answers (graded by code), the teacher's answers to every task shown its evidence (graded by code), the judge's calibration against both, and the teacher's answers to the tasks only a judge can grade |
| `knowledge.datasets@1` | the supervised dataset (the teacher's verified answers; the student is shown the instruction alone), the continued-pretraining dataset (the documents themselves, cut at section boundaries into records that fit `max_block`), with `practice` the preference and policy-gradient datasets of the student's own passes and fails, and portable exports of the first two |
| `knowledge.assessment@2` | the unmodified student's and the candidate's answers to the same tasks, as three paired comparisons: `target` (exam tasks about the trained documents), `transfer` (open-book tasks about documents never trained on, each answered with its passage shown: a control of reading unseen documents that does not decide the release) and `retention` (arithmetic and formatting tasks built by code, which it takes as inputs with the base's answers to them, asked as many times and under the same deadline as the candidate's; `knowledge.assessment@1` builds and answers them itself, from a `seed` and a count of `anchors`) |

With `train` (the default) the run trains the student's adapter on the teacher's
verified answers (with `cpt=true`, on the documents first, and the supervised stage
continues that adapter), rehearsing the student's own code-verified answers to
anchor tasks the retention comparison never asks (`replay_share`), measures the candidate with
`knowledge.assessment@2`, and `promotion` releases it only when it improved on
the exam and did not regress on retention. The sign test over the tasks decides
each comparison (one pair a task, however many attempts it has: five tasks the
candidate answers better are the least that reach 0.05); a task is compared on the
attempts both sides answered and a verdict decided, one with none is unpaired, and
more than `max_unpaired_share` of them makes it `inconclusive`, never a win. The
share counts attempts as well as tasks: the evaluation states the attempts it
left out of tasks that stayed paired (`unpaired_attempt_share`), and the release holds
the larger of the two shares to the bound. In the assessment a judge grades only if its
calibration reaches `min_precision` on passes and on fails both, so an assessment is not
decided by the answers a judge can condemn; the tasks whose kind only that judge grades
are then left out of the exam up front (`task.gradable`) and listed as ungradable.

```bash
splinter run std:learning.documents@1 --input documents=DIR \
  --model student=... --model teacher=... --model judge=... \
  --param train=false --out runs/datasets
```

With `--param train=false` the run stops at the datasets and their exports and
needs no trainer and no device; the exports (`messages-jsonl`, `alpaca`,
`sharegpt`, each with a manifest of counts, verification strengths and the
combined terms of the documents, and a card) are for training elsewhere and are
never trained from here.

The parameters have defaults for everything but the seed, and a seed that is not
given is drawn, printed (`no --param seed given, using seed N (pass --param
seed=N to reproduce)`) and recorded in the run, so no run repeats by accident
and any run can be repeated. The ones you will want:

| Parameter | Default | Meaning |
|---|---|---|
| `train` | true | train, measure and release; false stops at the datasets and exports |
| `cpt` | false | continue pretraining on the documents before the supervised stage; off until a measured run shows it beats the supervised stage alone at held retention |
| `min_records` | 50 | the fewest supervised training records the supervised stage's dataset may hold for it to train (continued pretraining needs one block); a corpus below it ends the run at its datasets and exports, as `train=false` does (not a failure), and the run says how many records it got and the floor |
| `replay_share` | 0.3 | the share of the supervised stage's training draws taken from the student's own code-verified answers to anchor tasks; only verified answers are replay records, so the student answers as many anchor tasks as expect `ceil(share / (1 - share) * records)` of them at its measured pass rate on the retention anchors of the replayed kinds (at most 2048 tasks), and a replayed record is drawn no more often than a supervised one; a student that passes none of those anchors is asked the 2048 and may replay nothing (the draw's `report.md` says so, and a run that replays none says `replay: none` in the training report and trains on the supervised records alone, with nothing protecting what the base could do); none is a task the retention comparison asks |
| `replay_kinds` | `[arithmetic]` | the anchor kinds the replay rehearses (`arithmetic`, `format`); a kind left out is never rehearsed, and retention is reported for each kind, so the loss on a kind that was not rehearsed is read apart from the one that was. Leave at least one out: a list naming both is refused when the plan is made, as is a kind the retention anchors hold none of (`format` with `anchors: 1`) |
| `practice` | false | also make the preference and policy-gradient datasets; they need tasks the student passes on some attempts and fails on others, so a small corpus may have none and the stage then fails |
| `promote` | true | release an eligible candidate; false is an experiment that releases nothing |
| `window_bytes` | 4096 | the most bytes of a document one request shows to the teacher (at least 256); a longer section is cut to it |
| `catalogue` | the standard one | the task kinds, a [catalogue file](../reference/tasks.md#catalogue-files) |
| `transfer_percent`, `exam_percent`, `validation_percent` | 10, 20, 10 | the share of families set aside as transfer, of tasks held out as the exam, of records held out for validation |
| `student_attempts`, `teacher_attempts` | 4, 1 | answers per task |
| `calibration_labels` | 10 | the passes, and fails, the judge is measured on |
| `max_unpaired_share` | 0.2 | the largest share of an evaluation's tasks that may be left unpaired (no attempt both arms answered and a verdict decided) for the release still to be decided |
| `retention_margin` | 0.05 | how far the candidate's pass rate per attempt on the retention tasks may fall below the base's, over the attempts both decided, before it counts as having forgotten |
| `min_strength` | judged | the weakest verdict a supervised record may rest on: `formal` (code only) or `judged` (a calibrated judge too) |
| `max_block` | 2048 | the longest continued-pretraining record, in tokens |
| `training` | rank 16, 1 epoch, learning rate 0.0001, 8 evaluations, patience 2 | the trainer's parameters, for both stages (a continued adapter keeps its rank): one pass over the supervised records, the validation records evaluated eight times over the run, the run stopped after two evaluations without improvement, and the adapter exported the one with the lowest validation loss, not the last step's |
| `assessment_attempts`, `anchors` | 8, 24 | answers per task and retention tasks in the comparisons |

A corpus of a dozen documents needs smaller numbers than these (a judge cannot be
measured on ten fails the student does not make, nor an exam of fewer than five
tasks decide a comparison at 0.05, and the attempts of one task never count as
more than one); the [sample](../../samples/document-learning/README.md) and the
template show them.

Documents under `restricted_DUA` are never sent to a model that is not on this
machine: the run is refused before anything is sent, naming the documents and
the role. The same holds for the trainer: a dataset made of such documents is
never uploaded to a trainer whose servers are not all on this machine, neither
to train on nor to count tokens. Every other label may go wherever the machine's connections reach, and
the run's report lists the connections that received document text.

## Start a repository of your own

```bash
splinter init --template document-learning my-repo
cd my-repo
splinter validate recipes/document-learning.yaml
splinter run recipes/document-learning.yaml --out runs/learned
```

The template is one stage on `std:learning.documents@1`, a catalogue of task
kinds to edit (`catalogues/documents.yaml`), a small corpus of four documents
in `documents/`, and `bindings.example.yaml`. Replace the documents, name your
models in `models:`, and change the catalogue to ask other kinds of question;
everything else is a parameter of the workflow.

### Sources

The stages below that read a source take these:

| You point it at | What is captured |
|---|---|
| A file | A document, split into addressable parts and sections |
| A directory | A repository source: the files under it, at the revision when it is a git work tree |
| `cmd:COMMAND ...` | The command's real output, run without a shell, with the command, working directory, exit code and truncation recorded as the source's origin |
| A stored source id | The source as captured earlier (`splinter source list`) |

`source add` stores a source. URLs are refused. The same bytes are
the same source, so capturing twice stores once. `--usage-policy` records the terms the
content is under (`redistributable`, `research_only`, `noncommercial`, `restricted_DUA` or
`unknown`); a release is restricted to local use unless every input's terms allow
distribution, as [Releases](releases.md) explains.

```bash
splinter source add ./manual.md --usage-policy research_only
splinter source add "cmd:brain --help"
splinter source list
```

## The commands behind the stages

Each stage is an operation of the factory, and each has a command-line form
for work outside a run:

| Stage | Command or operation | Reads | Writes |
|---|---|---|---|
| sources | `source add` | a file, a directory, a command's run | a source |
| sessions | `session add` | ATIF files of a person's sessions with an agent | session sources (secrets removed with `--redact`) |
| claims | `claims extract` | session sources | a claim set: what a model proposes the person taught, with their exact words |
| gates | `claims gate` | a claim set | the ledger: every proposal admitted, refused (with the reason), or superseding earlier claims |
| absorb | `absorb` | a person's sessions with an agent | the above for sessions, then kits of records per claim, a candidate trained again from the base and a release the declared count gate opens |
| corpus | `source.prepare`, `source.split` | documents | a prepared corpus and its sides |
| tasks | `task.generate`, `collection.flatten`, `task.split` | documents | tasks that quote their evidence, and `rejected.jsonl` with the reason for each refusal |
| answers | `answer.collect` | a task | k graded answers per task, each graded by its task kind's verifiers (and a calibrated judge) |
| calibration | `judge.calibrate` | answers code graded | the judge's precision on its passes and on its fails |
| dataset | `dataset.project`, `dataset.text`, `dataset.export` | answers, documents | a dataset and its manifest, or portable files |
| candidate | `model.train` | a dataset | a candidate adapter (not released) |
| evaluation | `evaluation`, `evaluation.paired` | a candidate | the paired comparison with its baseline |
| release | `promotion` | evaluations | every decision and the gates met; the best candidate promoted when `promote: true` |

Other commands act on what the stages store under the state root: `tasks variants` makes a task set of the same
facts asked in other words, each recording the task it varies, which the release gate measures and nothing trains on;
`critique` makes an experience set of critiques and revisions. A task set is made from the text parts of the sources,
and every question answered from a source must name its subject, which the source's identity or a cited section must
name; two tasks of a set that ask one question of one subject with different answers are both left out. How a stage
selects, projects and trains is in the [learning factory](learning-factory.md#what-each-stage-guarantees).

## Ask the learned model

`ask` records every answer under `<state>/answers/` with the model that
gave it and, asked through `policy:<alias>`, the release the alias
resolved to; its report carries the answer's `id` and that `release`. It answers closed-book unless
you show it a source.

Passages are built, not found: a part's paragraphs are merged forward until a
passage holds about 120 words (a header goes with what it heads, a signature with
what precedes it), a paragraph over 260 words is split at sentence ends, and a
fragment too short to say anything is left out, so an embedding is of something
with a referent and none is cut off by the embedder.

`--open-book` shows the model the whole text of one source. `--retrieve`
shows it instead the `--passages` (default 6) passages of the named sources
that bear on the question: ranked by meaning (Qwen3-Embedding), with a
fixed share of the tail given to the passages only the question's exact
words find (a name, a date), each under its part and section. With `--reranker REF` a model
reads the six candidates found for each passage shown, beside the question,
and the ones it says bear on it come first: search finds passages about the
same things as the question, and only a reader of both says whether one
bears on it. The answer
records the sources and the passages shown (part, section and how each
begins; printed under the answer, and in `--json` as `shown`), and
`splinter lineage` links it to the sources. The passages'
vectors are made once and kept in the state as derived data (an artifact found
by a pointer named for the embedding model and the passages' text), so other
sources, changed text or another model is another index and a second question
over the same sources embeds nothing.

## Say it in a sentence

`splinter "absorb the sessions in ./today"` asks the policy model, through
sven's typed method call, which command the sentence means; the reply is
a list of candidate intents (`absorb`, `ask`, `status`, `add_source`,
`list_sources`, `list_runs`, `cancel_run`), each with its arguments and a
confidence. Code decides: a single reading at confidence 0.7 or more, and
0.2 ahead of any other, runs as its command (printed on stderr first).
Anything less is asked back - in the REPL at a terminal you pick one; with
`--json` or a sentence argument the candidates are printed and the exit is
3. A remote model without the opt-in is refused; cancelling a run, running
a command (`cmd:`) and using a remote model are never done on a guess.
A path the model copied wrongly is replaced, by code, by the one path the
sentence names that exists, and never by a guess. Sentences are read by the assistant when there is one, since a
larger model reads them better; `--front-door-model` names another.
