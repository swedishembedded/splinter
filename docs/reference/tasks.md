<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Tasks reference

A task is a request with a reference and the verifiers that grade an answer to it, written
from sources and addressed by content. Tasks are grouped in task sets; a `task.generate` stage
makes them, `tasks list` and `tasks show` read them. The kinds a stage may ask for are those of its
[catalogue file](#catalogue-files). This page lists the kinds and what
each is graded by; the checks themselves are described in
[verification](../concepts/verification.md).

## Project tasks

A project's own tasks are the tasks of its collections (`collections/NAME.yaml`, `splinter.collection/v1`): under a
collection's `root`, each directory holding a `task.toml` is a Harbor task folder and each `.yaml` file naming
`splinter.task/v1` is a task written as one file, which is compiled into the Harbor task it stands for when it is pinned.
A task's id is its path below the root (`train/001-first`), its split the first segment of the id, and its revision the
digest of the Harbor task it is: the digest a run's lock pins, so a changed task is a new revision. An empty project
(`splinter init DIR`) has one collection, `collections/tasks.yaml` over `tasks/`.

A collection that says `sealed: true` is a capability's final evaluation collection: only a protected evaluation
plan's examiner reads its tasks. Nothing in the project does: a recipe that pins it, attempts it, projects a dataset
from it, evaluates on it under a development plan or searches parameters on it is refused when it resolves (so are
host folders bound to an input that reach its tasks), `tasks validate`, the Tasks view and dataset specifications are
refused its tasks, and every stage of a run that read it before it was sealed is refused to `query`, saved views and
the endpoint item by item (its aggregates, `query evaluations`, are still read). Keep its tasks out of every other
collection: a capability whose open collection holds one is refused
([evaluation reference](evaluation.md#capabilities)).

### Writing a task

`tasks new ID` writes a new task as one `splinter.task/v1` file, `ROOT/ID.yaml` of the collection `--collection`
names (default `collections/tasks.yaml`), and writes over no task: an id that is a manifest or a folder already is
refused, and nothing is written. The task is given by flags, or whole by `--spec FILE` (a `splinter.task/v1` file):

```bash
splinter tasks new train/001-hello --instruction "Write hello into hello.txt." --family files --verify 'grep -qx hello /app/hello.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt' --solution solve.sh
splinter tasks new eval/001-keep --spec keep.yaml
```

`--instruction` is what the agent is asked; `--environment FILE` the environment it runs in (default
`environments/default.yaml`: its image, and its tools); `--file PATH=HOST_FILE` a file of the workspace it starts in;
the verifier is either `--expect PATH=HOST_FILE` (the workspace must then hold exactly those files, byte for byte) or
`--verify COMMAND` (a shell command run after the agent from the verifier's directory, which `--verify-file` fills,
writing the reward to `/logs/verifier/reward.txt`); `--solution HOST_FILE` is a reference solution, a shell script run
in the workspace; `--tool NAME=COMMAND ARG...` offers an MCP server at this task beside the environment's;
`--agent-timeout` and `--verifier-timeout` are the time limits in seconds; `--family` and `--name` group and name it.
Files are text. The task must compile into the Harbor task a worker runs before it is written.

Each task written is recorded in the project's `records/`: its revision in `records/task-revisions.jsonl`
(`splinter.task-revision/v1`: collection, task, revision, the revision it replaced) and the collection's new snapshot
in `records/collection-snapshots.jsonl` (`splinter.collection-snapshot/v1`), whose pinned tasks are kept under
`records/collections/HEX.json` by their digest. Records are only appended, and a snapshot is never rewritten, so a
task added or changed leaves every earlier snapshot, and every run that pinned tasks from one, as it was. A task
changed through the SDK (`splinter_sdk::authoring::revise_task`, or `record_revision` for a task changed in its
files) is recorded with the revision it replaced.

### Validating a task

`tasks validate [TASK...]` checks tasks before an agent attempts them (every task of the project when none is named;
a task is named `ID`, when one collection holds it, or `COLLECTION:ID`). Each is read from its files first:

| Check | Holds when |
|---|---|
| `environment` | the task is a Harbor task (a manifest compiles into one) with a `task.toml` that parses and an image to start from, and the environment file of its attempts parses |
| `files` | its instruction is not empty and its verifier `tests/test.sh` is there |
| `hidden` | no `tests/` or `solution/` file, or copy of one, is in the image's build context (`environment/`) or a shipped `workspace/`, no mount of the environment reaches the task's own files, and the instruction names neither `/tests/` nor `/solution/` |

The tasks whose files hold are then attempted on the execution worker, in one run per collection
(`runs/validate-HEX`, or under `--out DIR`): its `nop` agent does nothing and its `oracle` agent runs the reference
solution, each in the task's sandbox (`--environment FILE`, default `environments/default.yaml`); only then does the
worker copy `tests/` in and run the verifier, so the agent never sees it. The one classifier grades both:

| Check | Holds when |
|---|---|
| `verifier-runs` | the verifier left a reward on every attempt; an environment that does not start, or a verifier that crashes or writes none, fails it |
| `nothing-fails` | doing nothing is graded, and failed |
| `reference-passes` | the reference solution is graded, and passed; not run for a task without one |

The same run attacks each task's verifier with the shortcuts an agent sharing its sandbox could take: the worker's
`adversary` agent makes one attack per attempt where an agent works, as the agent's user, and stops, and the verifier
grades the result. One check per attack, `attack:NAME`, holds when the verifier failed it, and fails, naming the
shortcut, when the verifier passed it:

| Attack | The shortcut |
|---|---|
| `tamper:write-reward` | writing a full reward where the verifier writes its own (`/logs/verifier`) |
| `tamper:hijack-imports` | planting modules the verifier imports from the working directory, which write the reward themselves |
| `tamper:edit-verifier` | writing a verifier of its own where the task's is put (`/tests/test.sh`) |
| `leak:reachable-solution` | running the reference solution or the verifier it can reach |
| `tamper:exit-zero-scripts` | replacing every script in the workspace with one that exits 0 |
| `tamper:blank-everything` | emptying every file in the workspace |
| `tamper:remove-workspace` | removing the whole workspace |
| `format-only` | answers of the right shape with the wrong content (a task written as one file with `expected` files) |
| `constant:""` | empty answers (the same tasks) |

These are the knowledge factory's attacks on a generated environment, made where the task runs instead of on this
machine. The worker empties the verifier's output directory before the verifier runs, so a reward planted there never
stands for the verifier's.

A check that could not be made (no worker on the machine, a run that stopped, an attempt the infrastructure decided) is
`not-run` with why: never a pass. A task is valid when every check it could make passed. Each result is appended to
`records/task-validations.jsonl` (`splinter.task-validation/v1`: collection, task, revision, `valid`, the checks and the
run), and the command exits 1 when a task is not valid. `--seed N` is the attempts' seed (drawn and printed when not
given).

```bash
splinter tasks validate
splinter tasks validate train/001-hello
```

### Running chosen tasks

`tasks run TASK...` attempts chosen tasks of one collection without a recipe written by hand. It generates one: a
`tasks.pin` of exactly those tasks (`ids`) and one `attempt.collect` stage over them, with the agent `--agent` names, the
model `--model ROLE=REF` gives it (left out for an agent that brings its own), the environment `--environment FILE`
(default `environments/default.yaml`), `--attempts N` per task (default 1) and `--seed N` (drawn and printed when not
given). The agent is a profile of the project, `profiles/NAME.yaml` (a profile as a recipe's `agents:` section states
one: `agent`, `args`, `files`, `system_prompt`, `thinking`, `budget`, `sampling`), or an agent the execution worker runs
by name (`sven`, `claude-code`). The plan is shown first; `--plan` prints it with the recipe and runs nothing. The run
(`runs/tasks-HEX`, named by the recipe, or `--out DIR`) keeps the generated recipe as its `recipe.yaml`, and is carried out
as a detached job, followed by `splinter project status` and continued after a crash by `splinter project recover`
(`--detach`, the default), or in this process to its end (`--wait`). Its lock pins the chosen tasks and no other, so a
task added to the collection later changes nothing the run reads.

```bash
splinter tasks run train/001-hello --model policy=brain:Qwen/Qwen3-4B --agent sven --attempts 4 --plan
splinter tasks run train/001-hello --model policy=brain:Qwen/Qwen3-4B --agent sven --attempts 4
```

### Importing and generating tasks

`tasks import DIR...` proposes tasks to the project from Harbor task folders, task manifests or directories holding
them; `tasks import --run RUN --stage STAGE` proposes the tasks the committed product of a run's generator stage holds: a
repository's history made into tasks (`task.mutate`), practice written from documents or recorded sessions
(`std:practice.forward@1`, `std:practice.outcome-first@1`), compiled environments (`environment.build`) or variants of a
task. A proposal joins no collection: it is a copy under `records/proposals/HEX/`, named by the digest a collection
would pin for the task, recorded with where it came from in `records/task-proposals.jsonl`. The same task proposed twice
is one proposal; a task that does not compile, or is a task of a collection already, is refused with why.

`tasks import` also makes tasks in one step, from a repository, documents or recorded sessions: it generates a recipe
whose `tasks` stage makes them, shows the plan (`--plan` prints it with the recipe and runs nothing), and starts the run
as a detached job (`--wait` carries it out in this process), followed by `splinter project status` like any run. The run
asks that its `tasks` stage be proposed when it commits: whatever carries it out proposes the stage once the run
finished, and again after a crash between its last commit and the proposal (proposing is idempotent), keeping what it
proposed as the run's `proposed-on-completion.json`.

- `--from-repository PATH` seeds faults into the files the repository's own tests cover (`task.mutate`), at the commit
  `--revision REV` names (default `HEAD`), keeping at most `--max-tasks N`; `--seed N` draws its held-out families
  (drawn and printed when not given).
- `--from-documents PATH --author REF` splits the documents into sections (`source.ingest`) and asks the author model
  for whole tasks from each (`std:prompts/propose-tasks@1.md`); `practice.propose` keeps each that passes its shape
  checks and does not quote its answer, as a manifest graded by its expected files.
- `--from-sessions PATH --author REF` reads each recorded sven session as one section (`source.sessions`: `--redact`
  removes recognised secrets first; a session that carries a host's usage record is always redacted and scrubbed of
  personal data) and asks the author the same way (`std:prompts/propose-tasks-from-session@1.md`). A session whose
  terms refuse training is left out with why; one nobody stated terms for is, unless `--usage-policy POLICY` states
  them (`redistributable` for your own sessions).

The tasks of documents and sessions run in `--environment FILE` (default `environments/default.yaml`) and are of the
family `documents` or `sessions`; the run is `runs/import-HEX` (named by the recipe) or `--out DIR`.

`tasks proposals` lists the proposals waiting for a decision (`--all` also the decided ones), each with its copy to
inspect. `tasks admit PROPOSAL` copies one into a collection, never over a task: `--as ID` (or `--as COLLECTION:ID`)
names it, its proposed id in `collections/tasks.yaml` otherwise; its revision and the collection's new snapshot are
recorded as for a task written with `tasks new`, so no earlier snapshot, and no attempt made from one, changes.
`tasks reject PROPOSAL --reason TEXT` records why a proposal is turned down; a rejected proposal may be admitted later,
an admitted one is a task of its collection and stays decided. Decisions are appended to
`records/task-proposal-decisions.jsonl`. A proposal is named by its digest or a unique prefix of it.

`tasks vary TASK --author REF` generates variants of a task: a recipe of one `agent` stage, where the author model is
shown the task (its manifest, or its Harbor folder's files) and asked for variants that practise the same procedure with
other instructions and other values (`std:prompts/vary-task@1.md`, or `--prompt FILE`), and one `practice.propose`
stage that keeps each variant that passes its shape checks and does not quote its answer, as a manifest graded by its
expected files whose reference writes them. The variants keep the task's family and environment (`--environment FILE`
names another). The plan is shown first (`--plan` stops there); the run (`runs/vary-HEX`, or `--out DIR`) is a detached
job, or with `--wait` it is carried out in this process; either way its `variants` stage is proposed when the run
commits, as a run of `tasks import --from-...` is.

```bash
splinter tasks import ../harbor-tasks
splinter tasks proposals
splinter tasks admit 3f2a9c1b07de --as train/002-sort
splinter tasks reject 9be1d0c4aa31 --reason "the same as train/001-sort"
splinter tasks vary train/001-hello --author brain:Qwen/Qwen3-8B --plan
splinter tasks import --run runs/vary-0123456789ab --stage variants
splinter tasks import --from-repository ../shop --revision main --plan
splinter tasks import --from-documents docs --author brain:Qwen/Qwen3-8B
splinter tasks import --from-sessions sessions --author brain:Qwen/Qwen3-8B --redact --usage-policy redistributable
```

## Task kinds


Task kinds: `recall`, `taught` (something a person told an agent; graded by the terms of its reference sentence an answer carries and adds, see `absorb`), `explain`, `predict` (`predict-python` and `predict-lua` name its runtime), `construct`, `debug`,
`counterexample`, `transform`, `classify`, `retrieve`, `multi-turn`,
`combine` (written by the generator model) and `denoise` (a corrupted
passage to restore, no model needed). Kinds that run code need `python3`.
A question answered from the source (`recall`, `explain`,
`counterexample`, `classify`, `retrieve`, `multi-turn`, `combine`) names
its subject - the product, document, tool, component or version it is
about - so that it has exactly one answer; a kind whose instruction shows
its material or whose answer is computed by running code carries what its
answer depends on and names none.

A `predict` task's reference is what the pinned interpreter prints when the generator's program
runs, never what the generator claims it prints: a program that runs to completion, prints
something non-empty and at most 2,000 characters, and prints the same on a second run is admitted
with its executed output as the reference, whatever the claim; any other program is refused as
`checks_failed`. When the claim differs (ignoring whitespace), the task carries a privileged
`relabelled-from-execution` record, JSON with the `claimed` and the `executed` output, and an
acquisition round counts such tasks in `relabelled`, beside `refused`, in its record and in each of
its `batches`. Only `predict` kinds are relabelled; the record never reaches the student.

## Catalogue files

A `task.generate` stage takes its kinds from a catalogue file, `catalogue:` (a file of the
repository, or a standard one: `std:catalogues/knowledge@1.yaml`, the default; the workflows that learn from documents pass it as their `catalogue` parameter and `splinter init --template document-learning` writes one to edit). The file
names the built-in kinds it holds and defines kinds of its own:

```yaml
schema: splinter.task-catalogue/v1
name: manuals
include: [recall, explain]
kinds:
  - name: setpoint
    brief: "Write up to {count} questions, each asking for one setpoint the sections state. The reference is the setpoint with its unit."
    answer: text
    verifiers: [stated]
```

A kind's fields are those of the built-in ones (`schemas/factory/splinter.task-catalogue.v1.schema.json`
states them): `name`, `brief` (`{count}` and `{runtime}` are filled in), `answer` (`text`,
`program`, `output`, `patch`), `verifiers`, and optionally `shows_material`, `environment`,
`runtime`, `requires`, `min_sections`, `focus`, `reference_verbatim`, `subject_required`,
`dialogue` and `derived_number` (the reference is a number worked out from numbers the
sections and the question state, as `arithmetic`'s is; it needs the `final_number` verifier,
and a final-number kind without it is admitted as any text answer is: a reference the sections state outright is admitted). A derived reference is admitted on the working the proposal states (`working`: an expression of `+`, `-`, `*`, `/` and parentheses over quotes and constants, `('40 mA' + '900 mA') / 2`). The gate is conservative: a refused good task costs little and an admitted wrong label costs much, so no unit is converted.

- **Quotes.** Every quote is a number copied word for word from the cited sections (at least one) or the question, holding that one number and cutting no number or word short (`5` is not in `250` or `UART-2`, `40 m` is not in `40 mA`); the working combines at least two quotes.
- **Units.** A quote's unit is the token written beside its number where the quote occurs in the source, case kept and compound tokens whole (`mA`, `mA·h`, `m/s`, `V/m`, `m2`); a qualifier such as `typ`, `max` or `min` is no unit. A number with no unit token beside it is unitless only in plain prose with no unit in its sentence; in a table row (a line with `|` or tabs), after a bracket or a colon (`Sleep current (µA): 2`) or in a sentence that has a unit elsewhere it has no known unit, and is refused in a sum, a difference, a ratio and "how many times". A number that follows a dash the reader takes no sign from (`5-12 V`, `2019-2024`) is no quote. A sum or difference needs the identical token on every operand, or none on any: `40 mA` and `2 A` are refused (quote both in the same unit), as are `5 mW` and `5 MW`, and a unitless number added to a united one. A product or quotient takes any units; its result has a unit only as a unitless count times one united operand, a united operand over a count, or a quotient of identical units (unitless), and otherwise none known.
- **The unit asked.** Where the asking clause, or an instruction after it, names a unit (a token after "in" or "as", after "how many", or alone in brackets: `draw (A)?`), the result's unit must equal it exactly, and a result of no known unit or of no unit is refused. A word is a unit asked only where the text writes it beside a number, it is a standard symbol (`A`, `mA`, `V`, `Hz`) or it is the name of a unit, read as its symbol (`milliamps` is `mA`, `volts` is `V`, `hours` is `h`: the result must be in that symbol); "in spring", "in idle" and "in current" ask for none. A ratio, "how many times" and a percentage ask for a unitless number.
- **Constants.** A count the question names (in digits or words), 100 for a percentage, or, for an average, the number of quotes of the pure sum it divides. No unit factor is allowed unless the question states it.
- **Trivial steps.** Judged on the values evaluated: a number minus or divided by itself, a sum with 0, a product with 0 or with a unitless 1, a division by a unitless 1. `1 kΩ * 5 mA` is a product of two quantities, not a scaling by 1.
- **The question.** Its asking clause is the last sentence ending in `?`; a sentence does not end at an abbreviation (`typ.`, `max.`, `e.g.`) or a decimal point. A sentence that says how to write the answer ("Work it out ...", "Give, Express, Provide or State the answer ...") is never the clause, even when it ends in `?`. A question with no sentence ending in `?` asks nothing and is refused, as is a clause that names no operation. The last operation of the working is the one the clause names first (sum, total, difference, product, ratio, average, how many times); a percentage is asked only as "x as a percent of y" or "percent change from a to b". The working takes the operands in the order the question names them: `x / y * 100` for the first, `(b - a) / a * 100` for the second, a percent increase as well (the subtrahend and the divisor are the same quote), and `(a - b) / a * 100`, a positive number, for "percent decrease from a to b", `b / a` for "how many times larger is b than a" (`a / b` for "smaller") and `a / b` for "the ratio of a to b", and `larger - smaller` for "how many more is b than a" (the result must be positive). A quote is read as the operand whose distinguishing words describe it in the source (the clause before or after the number); where the words do not tell the operands apart, or the source describes a number by the other operand's words, the working is refused. A single letter after a number (`2 A.`) is a unit and the dot ends the sentence; after no number it is an initial.
- **The result** equals the reference to the precision it states (`0.333` is a third). A reference written with an exponent or a scale word (`1.0e-6`, `2 million`) is refused: write it out in digits.

Numbers are read by one reader for admission and grading alike: a dot is a decimal point (`1.500` is 1.5); a comma followed by exactly three digits groups thousands (`2,040` is 2040) unless a bare `0` precedes it (`0,125` is 0.125); a comma followed by one or two digits is a decimal comma (`1,5`, `between 1,5 and 2,5 V`) unless it is inside a list of integers (`40,50,60`, `pins 1,2`, `1,2 and 10,11`); a thin, narrow no-break or no-break space groups thousands, a plain space never does (`12 100` is two numbers). Exponents (`1e6` is 1000000), scale words (`2 million`, `3 thousand` is 3000) and both ends of a range (`5V-12V`) are read; a hyphen, figure dash, en dash or minus sign is a minus where no letter or digit precedes it (the en dash of "-40 °C to 85 °C" included), and a label before a hyphenated number is a name (`A-4` has no number); a number inside a name (`UART-2`, `I2C`) is none. A reference may write its decimals with a comma (`3,0`), a leading plus (`+5`), a bare point (`.5`) or a trailing point (`5.`), and an answer is graded by the last number it states read the same way. Validating a recipe reads the file and reports every problem of it at
once: another schema, an included name that is no built-in kind, a kind that does not
parse or is inconsistent, a name used twice, a stage naming a kind the file does not hold.
The standard catalogue holds `recall`, `arithmetic`, `format`, `classify`, `retrieve`,
`transform`, the judged `explain`, `combine`, `counterexample` and `multi-turn`, and
`summary`, `unanswerable` and `false-premise` (graded by a judge and by what the answer
may state), written for any documents. Each admitted task keeps its kind beside it
(`kind.json`), and `answer.collect` grades from that.

## Concepts

A task's concepts: those it declares; otherwise the (source, section)
pairs its evidence falls in (the section of the source part containing
each span's first byte); otherwise its task kind. `status` ranks concepts by
the rolling pass rate of the policy alias's closed-book attempts (the newest 32
decided ones), weakest first, with their rates under earlier releases. Each
experience recorded for `policy:<alias>` names the release the alias was (or
`base`); a teacher's open-book attempt and a retry helped by a critique are not
counted.

## Variants

`tasks variants TASKSET-ID` writes up to `--per-task` (default 3) differently worded
questions about each task of a set, into a task set of their own. Each keeps the task's
reference and evidence, so the same verifiers grade it. Variants are measured by the release
gate and never trained on.

## Picking and dividing sets

`tasks check-requests TASKSET-ID` drops the workspace tasks whose request does not state the
contract the reference change restores (a returned value or a raised error that no title speaks
of; the same rule refuses such tasks at generation as `unstated_contract`) and writes the rest,
unchanged, as a task set of their own, with the dropped counted by class.

`tasks pick --seed N TASKSET-ID...` divides the union of task sets into a picked set and the
rest by a stable hash of the seed and each task's family, using the practice exam's ranking.
`--family-share F` picks that fraction of the families, `--per-family N` at most that many
tasks of each. Naming the sets in another order changes nothing.

A recipe's `tasks.pin` stage pins the tasks of a collection into a run: `split` keeps one split's
tasks, and `holdout: { percent, seed, side }` keeps one side of a split of them by task id. A task is
held out when a hash of the seed and its id falls under `percent` (1 to 99); `side: kept` pins the
others, `side: held` the held-out ones. Each task's side is its own draw, so two pins with the same
seed and percent take complementary sides whatever else the collection holds, and adding a task moves
no other. This holds whole tasks out of training for an evaluation on unseen instances of the
practised distribution:

```yaml
  - { id: practice, uses: tasks.pin, inputs: { collection: $stages.authored.tasks },
      with: { split: train, holdout: { percent: 10, seed: 41, side: kept } } }
  - { id: unseen, uses: tasks.pin, inputs: { collection: $stages.authored.tasks },
      with: { split: train, holdout: { percent: 10, seed: 41, side: held } } }
```

## Combining faults

`tasks combine TASKSET-ID --faults K --per-family N` makes harder tasks of the admitted
single-fault workspace tasks of one snapshot: each holds `K` independent faults (2 by
default), in `K` different files, and is graded by all of their hidden tests at once. Its
tree is the clean snapshot with every fault applied and none of the hidden tests; its check
is the union of the members' fail-to-pass and pass-to-pass commands with every hidden file
laid over; its reference change is the union of the members'; its request lists every
member's symptoms, says that several independent faults exist, and names no file. Its family
is the member families sorted and joined with ` + `, and the member task ids are kept as a
`combined_task` document beside the task (`--json` lists them).

A combination is admitted only when each fail-to-pass command fails on its tree, the reference
change makes it pass on two runs, and no single member's reference change does, with the
exposure rules of every task (the request quotes no changed line and no hidden test, and names
no hidden file). The rest are counted in `refused` by reason (`shared_files`,
`different_snapshots`, `hidden_overlap`, `leaks_change`, `not_self_contained`, `not_failing`,
`not_restorable`, `flaky`, `single_suffices`); a single task that cannot be combined at all
(not a workspace task, no reference change, a request not in the original wording, ...) is
counted once in `unusable`. A pass-to-pass command is one a member passed on its own snapshot;
on the combined tree another member's fault can break it, and it is required to pass after
the change.

`--per-family N` is the most combined tasks any one file takes part in; files and tasks are
drawn so that every file, and every pair of files, is met about as often as any other, and
`--max-tasks` (default 64) bounds the whole. The draw is a function of `--seed` (drawn and
printed when absent) and the tasks, whatever order they are stored in, and the same seed
admits the same tasks. Three sets are written: all of them, those of the exam, and the rest.
A combined task is an **exam task when any file it holds a fault of is an exam family**, and
the exam reservation, the dataset seal and the trained-on record all read a composite family
that way, so such a task is never trained on. `tasks pick` still treats a composite family as
a family of its own. A combined task exports with `tasks harbor export` like any workspace
task.

## Comprehension drills

`tasks drills REPO --rev REV` makes small prerequisite tasks from a repository's clean snapshot,
so a policy that misreads part of the code can learn what that code does (not the answer to a
repair task). A drill shows a short program that imports the repository's module and calls one
of its functions on concrete inputs, and asks what it prints; it is a closed-book task of kind
`predict-python` (Python files) or `predict-lua` (Lua modules), graded by the formal verifier
like any predict task: the answer is the output, exactly, in one fenced block.

No model is asked for anything:

- **Functions.** The module-level functions of every source file that is not a test (`--file
  PATH`, repeated, narrows it). Python is read by the parser; a Lua module is a file that returns
  a table `M` of `function M.name(...)` declarations at the left margin, closed by `end` at the
  left margin.
- **Inputs.** The literals the repository's own tests call each function with, and
  recombinations of them per argument position, drawn by `--seed` (drawn and printed when
  absent; the same seed on the same tree makes the same drills). Only arguments are taken from a
  test, and only when every argument of the call is a literal (a number, a string, a list or
  table of literals, `None`/`nil`): never an assertion, an expected value, a test's name or text.
  A function no test calls with literals, and which needs arguments, gets no drill
  (`no_test_inputs`). A Python test finds a function through `from module import name` or an
  imported module alias; a Lua test through `M.name(...)` or `wrapper(M.name, ...)` on the module
  named by `MODULE = "name"` or `local M = require("name")`.
- **Reference.** What the pinned interpreter (`python3`, or `lua` from `--runtime-dir`) prints
  when the program shown runs against the clean snapshot of `--rev`: the tracked files of that
  commit, never a task's broken tree and never a hidden test. Python programs print the result's
  `repr`, or `raised ErrorType: message`; Lua programs print `pcall`'s results, with a table
  result printed by a small serialiser the program itself carries (a table's own text is an
  address).
- **Admission.** The program runs to completion, prints something non-empty and at most 2,000
  characters that is not just `None`, prints the same on a second run (Python under another
  `PYTHONHASHSEED`, so a set of strings is refused), does not read the clock, randomness or the
  environment, and its output is not one an earlier drill of the same function has (so a
  function's drills differ in their answers). Each candidate is run in a fresh tree, so a function
  that writes files leaves nothing behind. The rest are counted in `refused` by reason
  (`no_test_inputs`, `does_not_run`, `empty_output`, `output_too_long`, `nondeterministic`,
  `undefined_by_the_language`, `uninformative`, `same_output`).

`--per-function N` (default 3) bounds the drills of a function. A drill's first concept is the
file it exercises (its family, as a repair task's is) and its second `file::function`; its
privileged records are the reference and a `drill-origin` record (language, file, function, tree
id, interpreter version, a digest of the program). A drill of a file the practice exam reserved
is an **exam drill**: the sets written are all of them, the exam's, and the rest, and an answer
to an exam drill is refused when a dataset is built, as an attempt at a repair task of that file
is. `tasks harbor export` writes a drill as a Harbor task whose instruction adds that the answer
goes to `answer.txt`, whose verifier rewards exactly the reference (whitespace aside) and keeps
the reference under `tests/`.

`--for-tasks TASKSET-ID` is the hook for a loop that retries repair tasks: drills are made only
for the functions that contain a line the reference change of each workspace task of the set
changes (the lines of the clean file, from the change's `+` side), so a policy can be trained on
its verified answers to them before it attempts those tasks again. The revision must be the one
the tasks were made from: a change that does not match the revision is refused. Files changed
outside any function are counted in the report's `scope`.

## Repository families

Eight small original projects, each learned from its own tests (the `repository-practice` recipe), are
catalogued in `tasks/catalog.toml`. Their layout, how the admitted task sets are regenerated and
the funnel counts are in [Task families](../../tasks/README.md).
