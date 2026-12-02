<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Document learning: one command from any documents to datasets and an evaluated model

Scope: the learning factory's path from user-supplied documents (files, directories, JSON Lines) to verified closed-book tasks, datasets (SFT, continued pretraining, preference, policy-gradient, portable exports) and a trained, evaluated, released candidate through brain's API, run by one `splinter run` that binds inputs, models and parameters at invocation (milestones DL-1 to DL-8 below).

## Target

```
splinter run std:learning.documents@1 \
  --input documents=/path/to/any/documents \
  --model student=brain:Qwen/Qwen3-4B \
  --model teacher=hosted:TEACHER --model judge=hosted:JUDGE \
  --out runs/learned

splinter run std:learning.documents@1 --input documents=DIR \
  --model student=... --model teacher=... --model judge=... \
  --param train=false --out runs/datasets      # datasets and exports only: no trainer, no GPU

splinter plan std:learning.documents@1 --bindings archive.yaml --expanded
splinter resume runs/learned
splinter status|inspect --stage STAGE|verify|report|view runs/learned
```

No recipe file, no task repository and no intermediate command is needed: the
standard workflow is the recipe, the flags are its bindings. A repository that
wants its own catalogue, prompts or stages starts from
`splinter init --template document-learning`.

The run is the existing factory run: one controller, content-addressed
products, a lock, item-level reuse. Nothing here adds a second engine,
scheduler, dataset builder, trainer or release gate.

## Grounding

An externally written proposal for this work was checked claim by claim
against the code at `d88acebc` (2026-11-30), by reading it; nothing was
compiled or run for the check. CONFIRMED means the code is as claimed, WRONG
that it is not, PARTIAL that part of the claim holds.

### Claims about the existing code

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | `task.generate` and `answer.collect` build `Catalogue::builtin()` themselves, so a custom task kind cannot be used end to end | CONFIRMED | `crates/factory/src/task_ops.rs:181` (check), `:242` (generation), `:399` (grading); `GenerateParams.kinds` is "by name in the built-in catalogue" (`:134`) |
| 2 | Task kinds are data (`TaskKind`), deserializable, validated by a `Catalogue` | CONFIRMED | `crates/knowledge/src/tasks/kind.rs:185` (`deny_unknown_fields`, serde), `:351` `Catalogue`, `insert` validates |
| 3 | The built-in kinds are recall, arithmetic, format, explain, transform, classify, retrieve, multi-turn, combine | PARTIAL | also `taught`, `advise`, `converse`, `counterexample`, `predict`, `construct`, `debug` (each again as `-lua`, and `predict-python`) and the workspace kind (`kind.rs:428-680`). `TaskKind` also has `runtime`, `requires`, `focus`, `subject_required` |
| 4 | `answer.collect` takes `model`, `attempts`, `deadline_seconds`, runs the kind's verifiers, leaves the judge out, rejects a judge-only kind, records `teacher: false` | CONFIRMED | `task_ops.rs:337` (params), `:426` (judge skipped), `:430-436` (rejection), `:518` |
| 5 | A teacher mode, a judge and its calibration have to be built | WRONG | they exist below the factory and are only not handed in: `splinter_agent::solve::open_book_prompt` and `solve_prompted` (`crates/agent/src/solve.rs:504`), `splinter_knowledge::material::teacher_material` (`crates/knowledge/src/material.rs:41`), `Provenance::teacher` (`crates/core/src/experience.rs:271`), `JudgeVerifier` (`crates/agent/src/judge.rs:83`, refuses its own model's answers), `calibrate` and `CalibratedJudge` (`crates/eval/src/verifiers/calibration.rs:78`, `:156`) |
| 6 | `validate`, `plan` and `run` take no `--input`, `--param` or `--model` | CONFIRMED | `crates/splinter/src/cli/factory.rs:19` (`RecipeArgs`), `:106` (`PlanArgs`: `--expanded` only), `:130` (`RunArgs`: recipe and `--out`) |
| 7 | Parameters can be given to subrecipes only | PARTIAL | a top-level recipe's parameters take their defaults (`crates/factory/src/graph/workflow.rs:103`, a parameter without one is refused at `:121`), but a study already sets top-level parameters by rewriting the recipe's defaults (`crates/factory/src/study.rs:264` `with_params`), and `recipe::with_eval_plan` rewrites a recipe the same way. The mechanism exists; it has no flag |
| 8 | Inputs are paths declared in repository recipes | CONFIRMED | `InputSpec.path` is repository-relative (`crates/factory/src/graph/mod.rs:78`); `plain_relative` is enforced at `crates/factory/src/resolve/mod.rs:128`, `:272`, `:398`; a `std:` workflow cannot be run on its own |
| 9 | External inputs need new capture, digest and symlink rules | PARTIAL | the capture exists for repository inputs and is what an external path needs: copied (never linked) into the product `_inputs/NAME`, checked against the lock's digest, a symbolic link refused (`crates/factory/src/run/compute.rs:292-330`, `crates/factory/src/tree.rs:96`, `:141`). Missing: an absolute path as the source, and where the binding is recorded |
| 10 | A run lock has to be designed | PARTIAL | `splinter.lock/v2` pins the recipe text, every named file, the tasks and the used connections (`crates/factory/src/resolve/mod.rs:53-72`); the run keeps `recipe.yaml`, `recipe.lock.json` and `origin.json` (`crates/factory/src/run/mod.rs:89-95`); a resume re-resolves and refuses changed inputs. Missing only: the bindings |
| 11 | New artifact kinds (corpus, sections, proposals, answers, verdicts, ...) | WRONG | `ArtifactKind` is twelve kinds (`crates/core/src/factory/operation.rs:35`); the universal-factory ledger decided that domain schemas live inside an artifact's contract and never become Rust kinds. Sections, tasks and answers are `files` collections with an item index today |
| 12 | Bounded fan-out with per-item reuse exists | CONFIRMED | `foreach` commits each item as `_items/STAGE/ID` keyed by the item's content, retries transient failures, tolerates a stated share (`run/compute.rs:14-36`). The upper bound of `concurrency` was not verified |
| 13 | Fan-out aggregation is solved by the item index | PARTIAL | the reduction is one level: each item's output under its id (`run/compute.rs:629-686`). A fanned-out `task.generate` yields a collection of collections that no `foreach` can iterate task by task; nothing flattens |
| 14 | Document generation reads every document in one stage | CONFIRMED | `task_ops.rs:270-292`: one loop, one document after another, each shown whole (every section in one request per kind). The windowed generation (`SECTIONS_PER_REQUEST`, budgets, cross-set contradictions) is in `crates/pipelines/src/tasks/mod.rs:12`, a tier the factory cannot depend on; `SourceText::select` (`crates/knowledge/src/tasks/generator.rs:210`) is the part of it below the factory |
| 15 | A content-addressed generation key and a recompute table must be built | WRONG | a computed stage's identity already names its operation revision, parameters, the models of its roles only, the files it reads, its inputs and its implementation (`run/compute.rs:204-222`), per item. Changing the judge reuses generation; changing a training parameter reuses the dataset; this is tested (`recompute::`, `reuse::`, `foreach::one_changed_item_recomputes_only_itself`) |
| 16 | A source manifest vocabulary (licence, usage policy, commercial training, redistribution) must be designed | WRONG | `splinter_core::terms` has `UsagePolicy` (five labels), `Terms`, `Use::{Training, CommercialUse, Redistribution}`, `combine_stated` and `permits_unrestricted_release` (`crates/core/src/terms.rs:39-266`); a `Source` carries its terms in its address (`crates/core/src/source.rs:229`). The factory does not read them yet: no file under `crates/factory/src` names `terms` |
| 17 | Exact, near-document and passage deduplication must be built | PARTIAL | exact: the CPT view trains a content once (`crates/data/src/views/cpt.rs`); near-document with boilerplate discounted and transitive merging: `splinter_eval::overlap::overlap_groups` (`crates/eval/src/overlap.rs:44`); cross-split content overlap: `splinter_data::overlap` (`verify_no_overlap`); task near-duplicates and contradictions: `splinter_knowledge::tasks::dedup`. None is an operation of the factory |
| 18 | Source-level partitioning must be built | PARTIAL | the complementary by-id draw exists (`crates/factory/src/holdout.rs:38` `held_out_by_id`, used by `tasks.pin holdout`) and `dataset.text` holds out whole documents; no operation partitions documents before generation |
| 19 | `dataset.text` is continued pretraining "as supervised turns"; its mask must be verified | CONFIRMED | a text was one assistant message with `train: true` and nothing before it, which brain rendered through the chat template, supervising the answer segment and taking the header as context (`render_with_supervised_suffix`); a stock Qwen3 template renders that differently from the generation prompt and a Qwen3.8-style one refuses it, so a run failed at `datasets.cpt` (see the defects below). A text is now a raw-text record, `{"text"}` (`crates/data/src/dataset.rs`, `Format::TextV1`): brain encodes it as its `pretrain` job encodes a document, ends it with the separator token and supervises every token, with no chat template (`brain/crates/data/src/text_record.rs`), under the same supervised LoRA regime (`crates/factory/src/training.rs`). Brain's `pretrain` job trains every weight (`brain/crates/trainjob/src/pretrain.rs`) and is not what `model.train` reaches: the brain trainer takes `lora` only |
| 20 | `dataset.text` integrates with corpus partitioning by configuration | WRONG | it reads only a recipe input, straight from the repository path and not from the pinned copy (`crates/factory/src/run/dataset_text.rs:64-66`, `:133`), so it cannot take a partition's output or an external input; a document is one record whatever its length, and brain refuses a record past `max_block` (`brain/crates/sdk/src/finetune.rs:2624`) |
| 21 | Dataset views SFT, preference, feedback, policy-gradient, CPT exist and one body of evidence gives several | CONFIRMED | `crates/data/src/lib.rs:20-37`; `dataset.project` takes `answers` for every objective (`crates/factory/src/run/dataset/views.rs:252`, `crates/factory/src/ops.rs:708-727`) |
| 22 | The `Strip` policy must learn to tell shown material from privileged context | WRONG | it does: an open-book kind (`shows_material`) carries its material in the instruction, privileged items are stripped by default also from a teacher's solve, and an instruction that does not stand alone is excluded (`crates/data/src/strip.rs`, `crates/data/src/lib.rs:39-46`) |
| 23 | Judged answers can be filtered into SFT | WRONG today | the factory's views admit `Strength::Formal` or stronger only (`run/dataset/views.rs:83`: "never a judge's opinion") |
| 24 | Interoperable exports exist to "expose" | WRONG | none exists; `generic-messages-v2` (brain's format) and Splinter's export-only line are the two written (`crates/data/src/dataset.rs:81-99`); `splinter export` bundles a run, `dataset export` copies a stored dataset |
| 25 | A trained candidate can start the next training stage | PARTIAL | `model.train start:` names a champion role, so a release must sit between (`crates/factory/src/ops.rs:256-260`, `champion:.#STAGE` at `crates/factory/src/champion.rs:84`); `train.online` already takes a `start` port of kind `model` (`crates/factory/src/run/online.rs:344`, `:402`), and `TrainRequest.start` is an adapter path (`crates/factory/src/training.rs:76`) |
| 26 | Evaluation is implemented and needs document suites | WRONG | the factory's `evaluation` runs an agent on pinned Harbor tasks under an evaluation plan (`crates/factory/src/ops.rs:402`, `crates/factory/src/run/eval.rs`). Nothing evaluates a candidate on closed-book tasks, and `promotion` requires evaluations: the `knowledge-learning` template stops at the adapter |
| 27 | Online RL can take document tasks through an adapter | WRONG | `train.online` takes a pinned Harbor collection and rolls it out through the episode executor the SDK injects (`crates/sdk/src/factory.rs:155`); the composable-learning ledger decided (D5) that closed-book items are a protocol of their own, never wrapped as workspace tasks |
| 28 | `champion:` references, `study`, `fork`, `loop run`, `inspect`, `verify`, `report`, `view`, `status`, `resume`, `plan --expanded` exist | CONFIRMED | `crates/splinter/src/cli.rs:64-130`, `cli/factory.rs` |
| 29 | Eight standard workflows exist, as plain recipes with no model, path or domain | CONFIRMED | `crates/factory/src/stdlib.rs:22-55`; all eight are built on Harbor attempts, none on documents |
| 30 | Runnable recipes belong under `samples/` | PARTIAL | a recipe a user starts from is a template (`crates/factory/templates/`, run end to end on fakes by `tests/it/template_runs.rs`); a sample is a program on the SDK that states what it measures. A documents-to-LoRA template exists already (`templates/knowledge-learning`), as does factory scenario A (`tests/it/closed_book.rs:408`) |

### What the proposal duplicates, over-scopes or misses

- **Parallel abstractions.** `RecipeBindings` as a second resolver beside the study's parameter rewrite; a manifest vocabulary beside `splinter_core::terms`; `dataset.mix` beside `model.train`'s `replay` port and `replay_share`; `dataset.audit` beside the dataset product's waterfall, exclusions and `supervision.jsonl` and the split and examination checks of `stage_checks`; an online-RL bridge against D5. Each is replaced below by an extension of the canonical mechanism.
- **Over-scope.** Twenty-one operations, twelve workflows, twenty-six task kinds, component-level partial verdicts, entity and event extraction, retrieval-based source groups, budgets in currency. The verifier set is a closed enum (`VerifierKind`); a new kind is a brief, an answer form and verifiers that exist, so the kinds that matter are the ones a calibrated judge or an existing code verifier can grade. Four new deterministic operations, one model operation, two extended operations and six workflows carry the target.
- **Missed: closed-book evaluation.** Without it no document run can reach `promotion` (row 26). This is the largest gap and the proposal lists evaluation as implemented.
- **Missed: three document walkers.** `knowledge_ops::documents`, `task_ops::texts` and `dataset_text::files` each walk an input tree and decide what a document is. A prepared corpus has to be read the same way by all three; one reader replaces them.
- **Missed: records longer than the block.** Whole-document CPT records fail at the trainer for any long document (row 20).
- **Missed: scrubbing.** Documents become training material; the security rule requires scrubbing first, and `splinter_knowledge::redact` exists and is not on this path.
- **Missed: the recipe needs a repository.** `splinter run` takes a recipe path in a task repository; "one command on any documents" needs a standard workflow to be runnable on its own.
- **Ordering.** The proposal puts catalogues before the teacher and verification work and evaluation last. A judged kind is useless until the judge is wired, and a pipeline that cannot evaluate cannot release; the order below builds a thin path to a released candidate first on the kinds code can grade, then widens it.

## Design decisions

1. **Bindings rewrite the recipe; the run stores the bound recipe.** `--param`, `--model` and `--bindings FILE` are applied to the recipe text before it is compiled (a parameter's default, a role's model), by the one function a study's cells use. The bound text is what the lock digests and what `recipe.yaml` in the run holds, so resume, fork, verify and identity need no new concept. Precedence: recipe, then the file, then the flags; a flag that repeats a file's key wins.
2. **An external input is a recorded location and a pinned copy.** `--input NAME=PATH` (repeatable per name) binds an input the recipe declares without a path. The canonical absolute paths are kept in the run's `origin.json` beside the repository (both are where things were on the machine that started the run); the lock pins `input:NAME` by the digest of what is copied; the existing capture copies it into `_inputs/NAME`. A symbolic link is refused, a path inside the run directory is refused, an input changed after the run started is refused as a repository input is, and a resume whose external path is gone continues from the committed `_inputs/NAME` under the lock's digest. A recipe can never name a host path: only the person at the command line can.
3. **A standard workflow runs on its own.** `RECIPE` may be `std:NAME@N`; the working directory is the repository (for connections and files the bindings name). Every input, role and parameter without a default must be bound, and all missing ones are reported at once.
4. **Documents are a `files` collection with a corpus contract.** `source.prepare` writes one item per document (its text and `document.json`: id, origin path, title, author, year, language, type, content digest, terms as a `UsagePolicy`, duplicate family, redaction counts) and `corpus.json`. One reader in `splinter-knowledge` reads either a plain tree or a prepared corpus and is the only code that decides what a document is.
5. **Partition by duplicate family, by its own draw.** `source.split` assigns each family (from `overlap_groups`) to `train`, `validation` or `transfer` by `held_out_by_id`, so adding a document moves no other, near-duplicates never straddle a split, and each side is a stage of its own that shares one draw.
6. **A task item describes itself.** `task.generate` reads a catalogue file (`splinter.task-catalogue/v1`, pinned in the lock like every named file, `std:catalogues/knowledge@1.yaml` by default) and writes the task's kind beside the task (`kind.json`), as it already writes the task's sources. `answer.collect` grades from the item; no stage reads a built-in catalogue.
7. **Scale is fan-out over documents and windows inside one.** `task.generate` runs `foreach` document; inside a document it shows `sections_per_request` sections at a time. `collection.flatten` turns the fan-out's collection of collections into one collection of tasks, so `answer.collect` runs `foreach` task as it does today.
8. **One answering operation, three uses.** `answer.collect` gains `role: teacher` (the task's evidence beside the instruction, recorded as a teacher's solve), an optional `judge` role with a `calibration` input (the existing judge behind the existing gate), and an optional `candidate` input of kind `model` (the stage's model served with that adapter). Teacher data, student practice and both arms of an evaluation are the same operation.
9. **A judge is calibrated inside the run against code.** `judge.calibrate` asks the judge about answers that a code verifier already decided, and records its precision on passes and on fails; `answer.collect` lets a judged verdict stand only above `min_precision`, and `dataset.project` admits judged passes only when the recipe states `min_strength: judged`. The default stays `formal`.
10. **Continued pretraining is a raw-text LoRA stage.** `dataset.text` takes any documents product, cuts a text at section boundaries into raw-text records (`{"text"}`, no turn, no chat template) that fit `max_block`, and holds out by family. Brain's LoRA fine-tune trains each record as its `pretrain` job trains a document, every token supervised, so no user turn is made up and a target whose template refuses a conversation without one trains all the same. A text and a conversation never share a dataset. Raw-text full-weight pretraining is brain's `pretrain` job, which this path does not use.
11. **A candidate continues a candidate through a port.** `model.train` gains the optional `start` input of kind `model` that `train.online` has; CPT then SFT is two stages and no release between.
12. **Closed-book evaluation is a paired comparison of answer collections.** `evaluation.paired` takes the candidate (so `promotion` finds it), the baseline's answers and the candidate's answers on the same tasks, pairs them by task (the attempts of one task are one pair), and decides by the sign test `evaluation` uses, writing the same `EvalResult`. Its tasks are held-out tasks of the trained documents (target), open-book tasks of the transfer documents (transfer) and code-built form tasks (retention, `splinter_knowledge::rehearsal::form_tasks`).
13. **RLVR for documents is the policy-gradient dataset and one offline round.** The student's repeated answers to tasks code can grade, grouped by task, are projected by the existing `policy-gradient` objective and trained by the existing regime. Online rollouts of closed-book tasks are deferred (see Deferred).
14. **Exports are projections of a dataset product.** `dataset.export` writes a committed dataset in `messages-jsonl`, `alpaca` and `sharegpt` with a manifest (counts, source digests, verification strengths, combined terms) and a dataset card. Brain's format stays the authority; an export is never trained from.
15. **A document under `restricted_DUA` is never sent to a model that is not local.** Decided by the project owner's delegate. `source.prepare` records each document's policy; an operation that sends document text to a model role (`task.generate`, `answer.collect`, `agent`) is refused before it sends anything when a document it reads, or an item made from one, is `restricted_DUA` and a role's connection is not local: its endpoint is `localhost` or a loopback address (`ModelBinding::is_local`), a connection with no endpoint of its own is not. The refusal names the documents and the role. `unknown` and every other label may be sent anywhere the machine's connections reach (no mandatory configuration), and a stage's report, hence the run's, lists the connections that received document text. A section or a task made from a document carries its policy in `terms.json`; an answer item carries its task's `terms.json`, so the rule holds downstream of an answer stage too (a judge that reads answers, a calibration made of them).
16. **The unit of a paired closed-book decision is the task.** The attempts of one task are not independent draws, so one task answered eight times is one pair: a win when the candidate passed more of its attempts, a loss when fewer, a tie as many; a task an arm did not answer, answered at other attempts, or left an attempt undecided is unpaired. Five tasks the candidate answers better are the least that reach `alpha` 0.05. A workflow that releases states `max_unpaired_share` (0.2) and `retention_margin` (0.05), which it hands to `promotion`.
17. **The judge is calibrated on what code graded, the teacher's answers included.** `knowledge.experience@1` has the teacher answer first without a judge (a kind only a judge grades is rejected per task), calibrates on the student's and the teacher's code-graded answers, and answers the rejected tasks again with the judge through `answer.collect`'s `completes` input, which keeps the items an earlier stage answered. `judge.calibrate` measures at most `DEFAULT_SAMPLE` answers unless told, and a call the judge fails leaves that answer out of the measurement. Validation refuses a judge bound to the model of the answers it grades or is measured on.
18. **Restricted documents bind the trainer too.** `Trainer::is_local` is true when every server is at a loopback address; `dataset.text`, `dataset.project` (with `max_block`), `model.train` and `train.online` refuse to upload what is under `restricted_DUA` to a trainer that is not. A tree that cannot be read is refused, not taken to hold nothing, and an endpoint's host is read by the URL parser.
19. **Who answers and what is shown are separate.** `answer.collect` `role` says who answers (a teacher's answers are recorded as a teacher's and enter an SFT dataset only); `open_book` says whether the passage a task rests on is shown beside the instruction. A teacher is always shown it; a student shown it stays a student, and a candidate may be asked that way. The transfer arms of the assessment are open-book, the exam and retention arms are closed-book.
20. **A fan-out whose items ask a model fills the server.** Without a stated `concurrency` and without the machine's for the operation, such a stage runs `DEFAULT_ATTEMPTS_PER_ENDPOINT` (16, what plain `brain serve` decodes together) items at once; any other fan-out one at a time. Independent stages already run together up to `--concurrent-stages`.
21. **An interrupt drops the model calls, it does not wait for them.** A computation runs its model calls under an `Abort` that the run's cancel sets within 100 ms (`Call::abortable`): the request futures are dropped where they wait, a judge's included, the item or stage records nothing, and the resume computes it again.
22. **A brain that predates raw-text records cannot be continued-pretrained.** The trainer's `check_dataset` offers a `text` kind when it reads them; one that does not is named as such from its capability listing (`GET /v1/capabilities`, `check_dataset`'s `kind` values) when the first measurement is refused. No user turn is made up to get past it, and no recipe parameter is named by the model adapter.

## Milestones

Each milestone is a set of self-contained commits; its tests are written first
and seen to fail. Tests use the factory's fakes (`Classroom` of scripted
models, `FakeTrainer`, `FakeBackend` in `crates/factory/tests/it/`) unless
stated. Every new operation is added to the registry, to the operation table
in `crates/factory/src/ops.rs` (the registry test holds the two equal), to
`docs/guides/learning-factory.md` and to `validation/capabilities.yaml` in
its own commit. A new file stays under the 800-line limit; `task_ops.rs` and
`knowledge_ops.rs` are not grown.

| # | Work | Acceptance | Status |
|---|---|---|---|
| DL-1 | Runtime bindings and standalone standard workflows | the target commands validate, plan and resume with flags alone | done: `bindings::apply` is the one binder (`study::with_params` deleted); `--input`, `--model`, `--param`, `--bindings` on `validate`, `plan`, `run` and `fork`; `std:NAME@N` accepted as the recipe. An input without a path is `External`, recorded in `origin.json`, pinned as `input:NAME` and copied by the existing capture, one entry per path under the path's last component. Every role left `~` must be bound even where only a stage a `when:` leaves out uses it. Today's standard workflows each leave an agent profile `~`, which no flag binds, so none is yet complete from flags alone (the document workflow of DL-7 has no profile). Tests: `crates/factory/tests/it/bindings.rs` (a bound recipe plans as the recipe stating its values; every unknown, ill-typed or missing binding in one report; an external directory is copied, pinned and recorded; a symbolic link, a path inside the run and a changed input refused; a resume without flags, also after the path is gone), `crates/splinter/tests/it/factory_cli.rs` (the binary binds a recipe by flags and by file with the flag winning, and a standard workflow names everything it needs) |
| DL-2 | Corpus preparation: one document reader, `source.prepare`, `source.split` | a mixed corpus becomes partitioned, deduplicated, scrubbed documents with terms | done: `splinter_knowledge::corpus::read` is the only code that decides what a document is (plain tree, JSON and JSON Lines records, `manifest.jsonl`, prepared corpus); `source.ingest`, `task.generate` and `dataset.text` use it and the three walkers are deleted. `dataset.text` reads the captured input or another stage's product, so a directory bound with `--input` works for it. A document states `training: forbidden` in its manifest to be rejected, since no usage-policy label forbids training. A family is named for the least content digest in it, so a new near-duplicate that sorts first renames (and may move) its family; a document that joins no family moves nothing. Sections and tasks carry their document's policy in `terms.json`; the transmission rule (decision 15) reads it. Tests: `crates/factory/tests/it/corpus.rs` (prepared documents, families, rejections, redactions and byte-identical reruns; disjoint covering sides and a stable partition under an added document; plain tree and prepared corpus read alike by ingest, generate and text; a bound external directory for `dataset.text`; the refusal toward a non-local role), the reader's unit specs, `ModelBinding::is_local` |
| DL-3 | Catalogue files, windowed fanned-out generation, `collection.flatten`, `task.split` | a kind defined in a file is generated and graded with no rebuild; one changed document regenerates alone | done: `splinter_knowledge::tasks::catalogue_file::parse` reads `splinter.task-catalogue/v1` (`include`, `kinds`; all problems at once; schema `schemas/factory/splinter.task-catalogue.v1.schema.json`, regenerated by `make schemas/generate`); `std:catalogues/knowledge@1.yaml` holds the six code-graded kinds, `explain`, `combine`, `counterexample`, `multi-turn` and the new judged `summary`, `unanswerable`, `false-premise`. `task.generate` revision 2 reads its catalogue as a pinned file (no `Catalogue::builtin()` is left in the factory), shows `sections_per_request` (3) sections a request through `splinter_knowledge::tasks::windows` (shared with the pipelines' generation), at most `max_requests` windows of a document, passes the document's title and author to the generator and keeps the instructions of earlier windows as repeats to avoid and refuse; each task item holds `kind.json`, which `answer.collect` grades from (an item without one is rejected). A kind's `focus` is not applied by the factory (every section is shown, as before). `collection.flatten` and `task.split` (`train` or `held_out`; a held-out near-duplicate of a trained task is dropped and listed in the held-out side's rejected items) are in `crates/factory/src/collection_ops.rs`; a fanned-out generation, a flatten and a per-task answer run end to end on the fakes. A scripted teacher that cites a fixed section number now cites a position within its window. Tests: `crates/factory/tests/it/catalogue.rs`, the catalogue file's and window's unit specs, `closed_book.rs` (kinds from `kind.json`) |
| DL-4 | Teacher, judge, calibration and candidate in `answer.collect`; `judge.calibrate`; judged admission | judge-only kinds give verified records only under a calibrated judge | done: `answer.collect` revision 2 (`task_ops/answer.rs`, grading in `task_ops/grading.rs`) takes `role` (`student`, `teacher`), `judge` with `min_precision` (0.9) and the optional inputs `calibration` and `candidate`. A teacher's prompt is `open_book_prompt` over `teacher_material` of the item's `sources/` and its experiences carry `Provenance::teacher`; a task with no material is rejected. A judge is `JudgeVerifier` behind `CalibratedJudge`: a judged verdict stands where the calibration's precision for that verdict reaches `min_precision` and is an abstention otherwise; a judge with no calibration bound is refused when the recipe is validated, one of the answering model's identity or measured as another judge's is refused when the stage runs, and a judged-only kind with no judge is rejected as before. A verifier that could not grade an answer now fails the item instead of leaving the verdict out. A bound `candidate` serves the stage's model role from the candidate's adapter through `run::training::adapter_for`, the one lookup `train.online`'s `start` uses too (`evaluation` shares `adapter_of`); the candidate's digest is among the stage's inputs. Each attempt writes `usage-N.json` (a figure the provider did not report is `null`), and each answer item carries its task's `terms.json`, so `judge.calibrate` and later stages are held to the restricted-document rule. `judge.calibrate` (`judge_ops.rs`; `answers`, `judge`, `sample`, `seed`, `deadline_seconds`, `min_passes` and `min_fails` 10 each) labels answers by the decision of verdicts at formal strength or stronger, writes `calibration.json` and `measurements.jsonl`, and is refused on too few labelled passes or fails; a person's calibration file (the same `Calibration`, as `calibration.json`) is read the same way. `dataset.project` `min_strength` (`formal`, `judged`) sets the weakest verdict of answers a view admits and is refused without answers; a judged record's `metadata.trial.calibration` and its `supervision.jsonl` line name the calibration. A teacher's solve enters an SFT dataset only (shown the student the instruction alone) and is excluded as `teacher_solve` from every other objective. Tests: `crates/factory/tests/it/teacher_judge.rs` (nine specs on scripted models: teacher prompt and SFT record, reward datasets, judged verdict above and below the precision, own-identity judge, judged admission and its calibration, candidate service and identity, calibration from code verdicts, too few labels, restricted answers and a hosted judge) |
| DL-5 | Datasets: block-bounded CPT from any documents product, `dataset.export` | SFT, CPT, preference, policy-gradient and four export formats from one run with no upstream rerun | done: `dataset.text` revision 3 writes raw-text records (`record_kind: text` in `dataset.json`) and takes `max_block` and cuts a text with `splinter_data::cut_text` (sections, then paragraphs, sentences, characters; every byte once; the sentence splitter is shared with the voice view, whose packer drops and trims by design and so is not the cutter) and holds out by duplicate family of a prepared corpus. With a trainer the cut is calibrated on the target's own count (the frame measured on a one-character record, the highest tokens a byte among the over-long records, 5% of the room kept back) and every record is measured again, one still over being left out and listed as `longer_than_max_block`; without one a token is at most two bytes and the frame one token (the separator), and `dataset.json` says which in `block.counted_by`. A dataset product carries the combined `terms` of its documents or of its answers' tasks (`terms::combine_policies`, over `combine_stated`). `dataset.export` (`export_op.rs`, `splinter_data::export`, revision 2) writes `FORMAT/{train,validation}.jsonl`, `export.json` (not `manifest.json`: that is the product's own) and `README.md`, as a files product, so `model.train` refuses it by kind; a record a format cannot hold is counted under its reason, only the conversation (or the text) of a line is read, and the stage fails when no format holds a record. A continued-pretraining dataset is held by `text-jsonl` (`{"text"}` lines) alone; the three conversation formats count its records as `not_a_conversation`, and `text-jsonl` counts a conversation as `not_raw_text`. Loss mask at brain: every token of the text and of the separator is supervised, nothing is context (`brain/crates/data/tests/it/text_records.rs`, `brain/crates/sdk/tests/it/text_finetune.rs`). The trainer measures the lines as written (`check_dataset` reads a file whose first record is a text as `kind: text`); a brain whose `check_dataset` offers no `text` kind in `GET /v1/capabilities` is named as one that does not read raw-text records. Tests: `text_dataset.rs` (block, estimate, families, the lines measured), `exports.rs`, `projections.rs` (answers), `crates/model/tests/served_text.rs` (the scripted service), `data` unit specs |
| DL-6 | `model.train` `start` port, `task.anchor`, `evaluation.paired`, promotion over them | CPT then SFT then a paired closed-book evaluation then a release, on fakes | done: `model.train` takes the optional `start` input (a model); the stage continues that candidate's adapter through `run::training::adapter_for`, the lookup `train.online` and the candidate input use, and the candidate is among the stage's inputs, so a changed later stage trains again alone. Brain continues an adapter only at the rank it was trained at (`lora_shape` in `brain/crates/sdk/src/finetune.rs` refuses another), so validation refuses a `start` input of another base or another `rank`, and one beside a `start` role. `task.anchor` (`seed`, `count`, `catalogue`) writes the `arithmetic` and `format` tasks of `form_tasks` as items with `kind.json` read from the pinned catalogue and no `terms.json`. `evaluation.paired` (`run/eval_answers.rs`, a computed operation) pairs the slots (task id and attempt) of two answer collections; a slot only one side holds, or one no verdict decides, is unpaired, and any unpaired slot makes the decision `inconclusive`. The sign test is `run::eval::decide_slots`, which `decide` now calls, so both write one `EvalResult`; `promotion` and the release read purposes through `ops::purpose_of`, and a paired evaluation's kept baseline is the base its candidate trained from. `Purpose`, `EvaluationParams` and `PromotionParams` moved to `ops/evaluation.rs`. A paired evaluation is not listed in the observation report, which reads trials. Tests: `crates/factory/tests/it/document_learning.rs` (the continued adapter and the retraining of one stage; the refusals; anchor tasks graded by code; improved, not improved and inconclusive; a release only on an improved target and a retained anchor, served by `champion:RUN`) |
| DL-7 | Standard workflows, template, sample, documentation | `splinter run std:learning.documents@1 ...` runs end to end on scripted services from the real binary | done: the six workflows are plain recipes in `stdlib/` (`corpus.prepare`, `knowledge.tasks`, `knowledge.experience`, `knowledge.datasets`, `knowledge.assessment`, `learning.documents`), no agent profile among them (closed-book answering is the model's), and the target command runs from `--input`, three `--model` flags and `--out` alone. The judge is part of every run: the student's closed-book answers are what it is calibrated on, so `knowledge.experience` always collects them, and its role has to be bound even when no task needs it (a role left `~` is bound whatever uses it; bind it to any model other than the teacher's). A seed parameter left unstated (an integer named `seed` or ending `_seed`, without a default) is drawn, printed and written into the bound recipe by `Bindings::draw_seeds`, which is how every workflow's seed follows the no-fixed-default rule and the target command needs no `--param`. The graph compiler gained a list of conditions for `when:` and an optional input that names a product a condition left out binds nothing (an output of a workflow's stage left out is left out with it), which is how `cpt: false` and `train: false` drop stages without a second graph. `practice` is off by default: the preference and policy-gradient views refuse a run whose student never passes and fails the same task, and that fails the stage. The `transfer` comparison is open-book (`answer.collect` `open_book: true` shows the passage to a student, whose answers stay a student's; a teacher role under a candidate is still refused) and is reported, not gated: `promotion` takes `target` and `retention`, so the assessment divides `alpha` between those two. The template `document-learning` (one stage on `learning.documents@1`, a catalogue, four documents, `bindings.example.yaml`) replaces `knowledge-learning`, which is deleted with the qualification script's use of it moved; the sample `samples/document-learning` has the corpus of twelve invented documents with `facts.json` and a Rust program on the SDK (`smoke`: the workflow with train=false against the SDK's scripted endpoint; `learn`: the workflow against real services, exit 3 with nothing run when a model, a connection or brain is missing), behind `make samples/document-learning/smoke` and `/learn`; `splinter_sdk::factory::carry_out` is the one place a resolved recipe is run, for the command line and the sample. Corpus documents carry no licence header: eight-word runs shared by four documents merge them into one family. A corpus of a dozen documents needs smaller calibration, exam and transfer numbers than the defaults (the template and the CLI test state them). Tests: `crates/factory/tests/it/template_runs.rs` (the template runs as written to every dataset, a CPT-then-SFT candidate, three paired evaluations and a release, and stops at the datasets with no trainer), `document_workflows.rs`, `graph_conditions.rs`, `bindings.rs` (drawn seeds), `crates/splinter/tests/it/documents_cli.rs` (the binary against a scripted endpoint and training service: to a release; killed in the student's practice and resumed, asking nothing again that it held; `--param train=false` with no brain) |
| DL-8 | Qualification on a real teacher, judge and brain student | a released candidate that beats its base on held-out knowledge, with the numbers recorded here | open: the full chain ran on local models; the third run shows the documents learned (0.08 to 0.53 held out) but a candidate that forgets is refused (numbers below) |

### DL-1 Runtime bindings

Files:
- `crates/factory/src/bindings.rs` (new): `Bindings { inputs, models, params }`; parsing of `NAME=VALUE` (a parameter's value read as YAML and checked against its `ParamType`), of a bindings file (`splinter.bindings/v1`: `inputs`, `models`, `params`), their merge, and `apply(recipe_text, &Bindings)` returning the bound recipe or every problem (unknown parameter, role or input; ill-typed value; an input the recipe gives a path). `study::with_params` is deleted in favour of it.
- `crates/factory/src/graph/mod.rs`: a top-level input may have no path when it is bound externally; `InputSpec` says which (`Repository(path)` or `External`); an input with neither is the existing error.
- `crates/factory/src/resolve/mod.rs`, `run/compute.rs`, `run/mod.rs`: the reader pins `input:NAME`; `RunOrigin` gains `inputs`; `input()` copies from the recorded paths (one entry per bound path under `files/`, a name collision refused); a missing external path with a committed `_inputs/NAME` resolves to the lock's digest.
- `crates/factory/src/stdlib.rs`, `crates/sdk/src/factory.rs`: `resolve_recipe(config, recipe, &Bindings)` accepts `std:NAME@N`; `resolve_run` reads the origin's inputs.
- `crates/splinter/src/cli/factory.rs`, `factory_session.rs`: one flattened `BindingArgs` (`--input`, `--model`, `--param`, `--bindings`) on `validate`, `plan`, `run` and `fork`; `docs/reference/cli.md` regenerated.

Tests first (`crates/factory/tests/it/bindings.rs`, `crates/splinter/tests/it/factory_cli.rs`):
- a recipe bound at invocation compiles to the plan of the recipe that states the same values (the expanded plan is the oracle);
- every unknown, ill-typed or missing binding is refused before anything runs, all in one report;
- an external directory is copied, pinned and read-only to the run; a symbolic link in it is refused; changing it after the start refuses the resume; a resume needs no flags;
- `splinter plan std:... --expanded` with flags prints the bound stages from an empty directory.

### DL-2 Corpus preparation

Files:
- `crates/core/src/factory/corpus.rs` (new): `DocumentRecord`, `CorpusReport`, `CORPUS_SCHEMA` (`splinter.corpus/1`), using `terms::UsagePolicy`; schema generated into `schemas/factory/`.
- `crates/knowledge/src/corpus.rs` (new): the one reader. A plain tree: every UTF-8 `.md`, `.markdown`, `.txt` and extensionless text file is a document; a `.jsonl` or `.json` file is one document per record, its text taken from `text_field`; an optional `manifest.jsonl` at the root gives per-path metadata and terms. A prepared corpus (recognised by `corpus.json`) is read by its items. `families(texts)` wraps `overlap_groups`; `scrub(text)` wraps `redact`.
- `crates/factory/src/source_ops.rs` (new): `source.prepare` (parameters `text_field`, `usage_policy` for documents that state none, `min_chars`; deterministic) and `source.split` (parameters `seed`, `validation_percent`, `transfer_percent`, `side`; seeded). A document whose terms forbid training is rejected with that reason; unknown terms train and are carried, as a stored source's are, so the release stays restricted.
- `knowledge_ops.rs`, `task_ops.rs`, `run/dataset_text.rs`: their walkers are replaced by the reader.

Tests first (`tests/it/corpus.rs`, a fixture of a dozen short documents: an exact copy, a second edition of one text, a JSON Lines file, a document with a planted credential, one whose manifest forbids training, one with no metadata):
- preparation yields exactly the expected documents, families, rejections and redaction counts, and the same bytes on a second run;
- no family is on two sides; the three sides are disjoint and cover every admitted document; adding a document leaves every other document's side unchanged;
- `source.ingest`, `task.generate` and `dataset.text` read a prepared corpus and a plain tree alike (metadata files are never documents).

### DL-3 Catalogues and generation at scale

Files:
- `crates/knowledge/src/tasks/catalogue_file.rs` (new): `splinter.task-catalogue/v1` (`name`, `include:` built-in kinds by name, `kinds:` of `TaskKind`), parsed into a `Catalogue`, every problem reported.
- `crates/factory/stdlib/catalogues/knowledge@1.yaml` (new, in `stdlib::FILES`): the kinds code grades (`recall`, `arithmetic`, `format`, `classify`, `retrieve`, `transform`) and the judged ones worth their cost (`explain`, `combine`, `counterexample`, `multi-turn`, and new briefs: `summary`, `unanswerable`, `false-premise`, each `judged` with `grounding`).
- `crates/factory/src/task_ops.rs`: `task.generate` revision 2: `catalogue` (a file, returned by `files()` so the lock pins it and `check_files` validates it), `kinds` optional (all model-proposable kinds otherwise), `sections_per_request`, `max_requests`, `requests_in_flight`; the author and title of `document.json` reach `SourceText`; each task item gets `kind.json`. Grading reads `kind.json`. The three `Catalogue::builtin()` calls go.
- `crates/factory/src/collection_ops.rs` (new): `collection.flatten` (ids `OUTER--INNER`, trees linked) and `task.split` (`seed`, `percent`, `side`, by `held_out_by_id`; a held task that repeats a kept one by the generator's near-duplicate rule is dropped and listed).

Tests first (`tests/it/catalogue.rs`, `tests/it/closed_book.rs`):
- a kind that exists only in a repository's catalogue file is proposed, admitted, answered and graded;
- an unknown kind, an invalid kind and a catalogue of another schema are refused by `validate`;
- a document of more sections than one request shows is covered window by window, and evidence still resolves against the whole document;
- over a fan-out, one changed document regenerates only its item, and a changed catalogue regenerates all (stated: a catalogue is one pinned file, so per-kind reuse is a stage per catalogue);
- flattened ids are stable and unique; the two sides of `task.split` are complementary and share no near-duplicate.

### DL-4 Teacher, judge and candidate

Files:
- `crates/factory/src/task_ops.rs` (split into `task_ops/generate.rs` and `task_ops/answer.rs` to stay under the limit): `answer.collect` revision 2: `role` (`student` default, `teacher`), `judge` (a role), `min_precision`, optional inputs `calibration` (`files`) and `candidate` (`model`); each attempt's token usage written beside its verdicts.
- `crates/factory/src/judge_ops.rs` (new): `judge.calibrate` (inputs `answers`, several; parameters `judge`, `sample`, `seed`, `deadline_seconds`): labels are the code verdicts, the product is `calibration.json` (the existing `Calibration`) and `measurements.jsonl`. Refused when the answers hold fewer than a stated number of passes or of fails.
- `crates/factory/src/run/compute.rs`: a computed stage whose `candidate` port is bound is handed its role's model served with that candidate's adapter (the helper `evaluation` and `train.online` use).
- `crates/factory/src/ops/dataset.rs`, `run/dataset/views.rs`: `min_strength` (`formal` default, `judged`).

Tests first:
- a teacher's answer was prompted with the task's evidence, is recorded as a teacher's solve, and its SFT record shows the student the instruction alone;
- a judge-only kind is rejected without a judge, kept with a judge whose calibration clears `min_precision`, and abstained on below it; a judge of the solver's own identity is refused;
- judged passes enter an SFT dataset only under `min_strength: judged`, and each such record names its calibration;
- an answer stage bound to a candidate asks the served adapter and its identity names the candidate's digest.

### DL-5 Datasets and exports

Files:
- `crates/data/src/views/cpt.rs`: an optional block (`tokens`, a sectioner) that cuts a text into consecutive records at section boundaries, each within the block, every byte once (the chunker of the voice view is the shared code).
- `crates/factory/src/run/dataset_text.rs`, `ops/dataset.rs`: `dataset.text` revision 2 reads its `documents` port from any `files` product through the reader, takes `max_block`, holds out by family.
- `crates/data/src/export.rs` (new): pure functions from a record to a line of `messages-jsonl`, `alpaca`, `sharegpt`; a record with tools or several supervised turns is written where the format can hold it and counted as left out where it cannot.
- `crates/factory/src/export_op.rs` (new): `dataset.export` (input `dataset`, parameters `formats`): the lines, `manifest.json` and `README.md`.

Tests first (`tests/it/text_dataset.rs`, `tests/it/projections.rs`, `crates/data` unit specs):
- a document longer than the block becomes records that each fit, concatenating to the document;
- one set of student answers gives preference and policy-gradient datasets, one set of teacher answers an SFT dataset, with no stage upstream recomputed; a teacher's solve never enters a preference pair or a reward group;
- each export line parses back to the turns of its record; no export line carries privileged material; the manifest's terms are the combination of the documents'.

### DL-6 Training chain, evaluation, release

Files:
- `crates/factory/src/ops.rs`, `run/training.rs`, `stage_checks.rs`: `model.train`'s optional `start` input of kind `model`; a stage that names both a `start` role and a `start` port is refused; the adapter lookup is the one `train.online` has, moved to one place.
- `crates/factory/src/collection_ops.rs`: `task.anchor` (`seed`, `count`): form tasks as task items with their `kind.json`.
- `crates/factory/src/run/eval_answers.rs` (new): `evaluation.paired` (inputs `candidate`, `baseline`, `answers`; parameters `decision: { alpha, min_difference }`, `comparisons`, `purpose`): a pair is a task, whatever its attempts, and the arms' answers must carry the candidate's served identity and the base's; the decision is `run::eval::decide`; the product is an `EvalResult`. `run/release.rs` reads its purpose as it reads an evaluation's.

Tests first (`tests/it/document_learning.rs`):
- the SFT stage's trainer request carries the CPT candidate's adapter as its start, and a changed SFT parameter retrains SFT alone;
- candidate answers that pass where the baseline's fail decide `improved`, the reverse `not_improved`, an unanswered slot `inconclusive`;
- with `promote: true` a candidate is released only when its target evaluation improved and its retention evaluation did not regress; the release's champion is served by `champion:RUN`.

### DL-7 Workflows, template, sample, documentation

Files:
- `crates/factory/stdlib/`: `corpus.prepare@1` (prepare and the three sides), `knowledge.tasks@1` (generate per document, flatten, split into practice and exam unless `split` is off, which the transfer documents' tasks do), `knowledge.experience@1` (teacher answers; student answers when `practice`; calibration when `judge`), `knowledge.datasets@1` (SFT, CPT when `cpt`, preference and policy-gradient when `practice`, exports), `knowledge.assessment@1` (baseline and candidate answers on exam, transfer (open-book) and anchor tasks, three paired evaluations), `learning.documents@1` (all of them, training and `promotion` when `train`). Parameters with defaults for everything but seeds; no model, path or domain in any.
- `crates/factory/templates/document-learning/`: a recipe of one stage on `learning.documents@1`, a catalogue to edit, a small corpus, `bindings.example.yaml`.
- `samples/document-learning/`: `README.md` (what it measures: held-out knowledge of the trained documents against the base, with retention), the fixture corpus, `facts.json`, `src/` (the program); make targets `samples/document-learning/smoke` and `samples/document-learning/learn`.
- `docs/guides/documents.md` (rewritten around the one command), `docs/reference/datasets.md` (exports, CPT blocks), `docs/reference/tasks.md` (catalogue files), `README.md`.

Tests first:
- every standard workflow compiles against the built-in operations (the existing stdlib test covers the new ones);
- the template runs end to end on the fakes (`tests/it/template_runs.rs`): every dataset, the candidate, three evaluations and a release are read from the run directory;
- `crates/splinter/tests/it/documents_cli.rs`: the real binary, an empty home, a scripted endpoint started by the test (chat replies by model name, the scripted training jobs), `splinter run std:learning.documents@1 --input ... --model ... --out ...` to a release, then killed midway in a second case and resumed with no repeated item.

### DL-8 Qualification on real services

`scripts/e2e/documents.sh` and `make test/e2e/documents`: a hosted teacher and
judge through a connection of the machine's configuration, a small brain
student (Qwen3-0.6B or Qwen3-4B) on a brain server with training, the sample's
corpus and then a corpus of some hundred documents. Generation and answering
run at the machine profile's concurrency so the endpoint's slots are filled.
Recorded here when run: tasks proposed, admitted and rejected by reason and
kind; the judge's calibration; dataset sizes; tokens per verified record;
base and candidate pass rates on the exam, transfer and anchor tasks with the
sign test's statistics; wall time by stage; the result of killing the
controller during generation and during training. Exit 3 when a prerequisite
is missing, with nothing claimed.

#### First complete run on local models (2026-12-01)

The sample's corpus (12 invented documents, 349 words), seed 11,
`exam_percent=35`, `transfer_percent=20`, other parameters at their defaults
(`training: {rank: 16, epochs: 3}` for CPT and SFT, `min_strength: judged`).
Teacher Qwen/Qwen3-8B (int8, context 6144, 8 slots), judge Qwen/Qwen3-4B (int8,
context 6144, 8 slots), student Qwen/Qwen3-1.7B with training, one `brain serve
--checkpoint` per model on two P40 cards. Every stage ran: corpus, generation,
code-graded teacher, calibration, judged teacher, SFT and CPT datasets and
exports, CPT then SFT through brain's train job, six answer collections, three
paired evaluations and the release decision. The brain servers were killed by
another process during generation; `splinter resume` recomputed only the six
failed generation items and reused everything committed (45 min).

| Measure | Value |
|---|---|
| tasks generated / practice / exam / unseen | 76 / 59 / 20 / 34 |
| judge calibration (n=88, labels from code verdicts) | precision on passes 0.48, on fails 1.00 |
| SFT records (train / validation) | 10 / 2 |
| CPT records | 8 |
| target (closed book, held-out tasks of trained documents) | base 0.000, candidate 0.016; 1 win, 0 losses, 7 tasks unpaired: inconclusive |
| transfer (open book, unseen documents) | base 0.615, candidate 0.588; 0 decided pairs: inconclusive |
| retention (24 anchors) | base 0.917, candidate 0.557; 14 losses: not improved |
| release | not promoted |

The chain works and the gate refused a candidate that forgot. No learning is
shown: a 4B judge calibrates below `min_precision` on passes, so every judged
teacher answer and every judged exam slot abstained, leaving 10 code-graded SFT
records and 7 of 8 decided exam tasks unpaired; three epochs of CPT and SFT on
that little data cost a third of the anchors. The next run needs a judge that
calibrates above `min_precision` (14B or larger), the larger corpus above, and
training whose retention is held (fewer epochs or replay of anchor-like data),
before a learning claim can be made.

#### Second complete run: 14B judge, replay and CPT off (2026-12-01)

The same corpus, seed and splits with the defaults the first run led to
(`cpt: false`, replay of the base's code-passed arithmetic anchors at share
0.3, `min_records: 8` for this corpus) and Qwen/Qwen3-14B (int8) as judge.
Started as one run and continued with `splinter fork` onto the build that
fixed the calibration shortfall (14 stages reused, 17 recomputed, 10 min).

| Measure | Value |
|---|---|
| judge calibration | not calibrated: code decided 9 passes and 78 fails of 87 answers, 10 of each needed; the judge abstained and was not asked |
| SFT records / replay records | 8 / 46 |
| target (closed book, 20 exam tasks kept by `task.gradable`, 18 compared) | base 0.109, candidate 0.000; 0 wins, 1 loss, 10 tasks unpaired, 56% of attempts left out: inconclusive |
| transfer (open book, unseen documents) | base 0.375, candidate 0.470; 1 win, 0 losses, 56% of attempts left out: inconclusive |
| retention (24 anchors) | base 0.906, candidate 0.995; 3 wins, 1 loss: inconclusive |
| release | not promoted |

Retention held (0.906 to 0.995) where the first run lost a third of its
anchors, but this run changed two things at once: CPT was off and replay was
on. The rehearsed kind (arithmetic) stayed at 1.000 and the unrehearsed kind
(format) rose from 0.8125 to 0.990, so at eight SFT records the run shows no
measurable cost to retention, not that replay protects it; that needs a run
with more supervised records and the arms separated. Knowledge of the documents is still not shown:
with a 1.7B student that passes almost nothing closed book, code decides too
few passes to calibrate any judge, so judged kinds cannot be taught or
examined, and eight code-graded records are too few to move the exam. A
learning claim needs the larger corpus (more code-gradable tasks, more passes
to calibrate on) or a stronger student; the pipeline itself ran every stage on
real models and decided correctly not to release.

#### Third complete run: a generated corpus of 48 documents (2026-12-02)

`document-learning corpus --documents 120 --seed 7`, cut to 48 documents
(the run on all 120 generated at about four minutes a document on one P40,
so it was forked onto the documents already generated plus the next ones),
seed 11, every other parameter at its default (`cpt: false`, replay at share
0.3, `min_records: 50`, `training: {rank: 16, epochs: 3}`), every model call
with thinking off. Teacher Qwen/Qwen3-8B, judge Qwen/Qwen3-14B, student
Qwen/Qwen3-1.7B, as before.

| Measure | Value |
|---|---|
| judge calibration (n=200) | precision on passes 0.93, on fails 1.00: calibrated |
| SFT records / replay records | 403 / 46 |
| target (closed book, held-out tasks of trained documents) | base 0.083, candidate 0.528; 78 wins, 7 losses, 29 of 162 tasks unpaired (18% of attempts left out, under `max_unpaired_share` 0.2): gate `improved` |
| transfer (open book, unseen documents) | base 0.862, candidate 0.917; 21 wins, 10 losses: inconclusive |
| retention (24 anchors) | base 0.891, candidate 0.578 (arithmetic 1.000 to 0.833, format 0.781 to 0.323); 9 losses: gate `regressed` |
| release | not promoted |

The student learned the documents: held-out questions about them went from
8% to 53% answered correctly, 78 tasks won against 7 lost, and the target
gate passed (`release.json`: `target: improved`). The release was refused on
retention alone (`retention: regressed`): format anchors fell from 0.781 to
0.323 and arithmetic from 1.000 to 0.833. The training record shows why:
replay was mixed at the stated share 0.3, but three epochs at one record per
step drove the train loss to 0.0045 against a held-out 0.80, and the model
took on the one-sentence style of the SFT answers; each replay record was
drawn about eleven times. The 29 unpaired tasks are code-verifier abstentions
on references their verifier cannot grade (arithmetic references such as "11
galleries", format references that are no line count), the same in both arms.

#### Fourth to sixth runs: the retention defaults on a regenerated corpus (2026-12-02)

`document-learning corpus --documents 48 --seed 7`, the defaults of the
fixes since the third run (`epochs: 1`, `learning_rate: 1e-4`, evaluation
every eighth of the steps with the best adapter exported, replay sized in
records, stricter admission: references a kind's verifier cannot grade and
underived arithmetic refused, `classify` dropped). Same three models.

| Run | Change | Result |
|---|---|---|
| 4 | defaults | 436 tasks generated, 433 kept; judge calibration precision on passes 0.846 (n=200), below `min_precision` 0.9, so judged passes did not count; 38 SFT records against `min_records` 50: halted at the datasets as designed |
| 5 | fork of 4, judge connection `thinking: true` | calibration 0.843 on passes: halted the same way |
| 6 | fork of 5, `min_records: 30` | 55 steps (38 records, 17 replay records at share 0.3); target base 0.000, candidate 0.000 (20 tasks unpaired); retention base 0.906, candidate 0.667: arithmetic (rehearsed) 1.000 to 0.938, format (not rehearsed) 0.8125 to 0.396; not released |

Two findings. First, the 14B judge sits close to the 0.9 threshold on this
corpus (0.93 in the third run, 0.84-0.85 here); reasoning does not move it.
Its disagreements are with strict code verdicts, so the calibration labels
themselves may be what is low. Second, the forgetting of the third run is
not only overtraining: 55 steps on 38 terse one-line answers halve the
format anchors while the rehearsed kind holds. Replay protects the kinds it
rehearses; the unrehearsed format kind, kept out of replay to measure that,
shows what it does not protect. A replay drawn from broader instruction data
than the two form-task kinds, with a separate measured family, is the next
design step; the pipeline measured and refused all three candidates
correctly.

### Defects a run against local models found

A run of `learning.documents@1` over a small corpus against three local brain
servers (student, teacher and judge, the latter two with a 6144-token context)
found five defects; each has a regression test written first.

- A generation window larger than the generator's context failed the item,
  and one failed item blocked every downstream stage. `task.generate` now
  reads the model's context (`ModelProvider::catalog_context_window`, the
  window the client's own input gate uses) and sizes each window through
  `ModelTaskGenerator::shown_windows`: the room is the context less the
  gate's minimal reply and a reply share (a quarter of the usable context at
  most, `max_output_tokens` otherwise), less the brief at its longest, the
  reply schema and the call's framing. Fewer sections than
  `sections_per_request` go in a window when they do not fit; a section alone
  over the room is cut at paragraph, line and sentence ends (`Section::cut`)
  into sections of the same text, so evidence still resolves against the whole
  document. A context that cannot hold the brief fails with the size it
  needs. A model whose context is unknown is shown `sections_per_request`
  sections as before. Tests: `tests/it/catalogue.rs`
  (`a_window_is_sized_to_the_generators_context...`,
  `a_section_over_the_budget_is_cut...`), `sections::cut_spec`,
  `windows::spec`. The pipelines tier's tasks stage
  (`crates/pipelines/src/tasks/mod.rs`) sizes its windows through the same
  `shown_windows`: `MAX_WINDOWS_PER_PART` still bounds how many sections a
  part is shown (those of that many windows of `SECTIONS_PER_REQUEST`,
  spread over the part), and those sections are then put in windows sized to
  the generator's context. Test: `tests/it/context_window.rs` in the
  pipelines crate.
  A retry after refusals carries corrections in its brief: the brief
  keeps the newest `MAX_CORRECTIONS` (2) distinct pieces of advice however many
  refusals a caller passes (`crates/knowledge/src/tasks/corrections.rs`), and
  `shown_windows` reserves the bytes of the longest such corrections beside
  the brief, so no retry of a sized window exceeds the context. The factory's
  `task.generate` passes no corrections; the pipelines tier passes them after
  repeated refusals; both size through the same `shown_windows`. Test:
  `crates/knowledge/tests/it/generation_corrections_fit.rs`.

- Continued pretraining failed on stock chat models: a real run
  (`std:learning.documents@1` with `--model student=brain:Qwen/Qwen3-1.7B`, brain
  serving the student with `--training`) stopped at `datasets.cpt` with `brain
  refused record 0: the final message does not follow the prompt the model is asked
  from`. The text was framed as one supervised assistant turn with no user turn,
  which a stock Qwen3 template renders differently with and without the generation
  prompt, and a Qwen3.8-style template refuses outright ("No user query found").
  A text is now a raw-text record, `{"text"}`, that brain's LoRA fine-tune encodes
  as its pretraining job encodes a document (`dataset.text` revision 3,
  `Format::TextV1`, `dataset.export`'s `text-jsonl`): no turn, no template, every
  token supervised. Tests: `text_dataset.rs` (the lines are texts, and the trainer
  is asked to measure those lines), `crates/data/tests/it/dataset.rs`,
  `crates/model/tests/served_text.rs`, and brain's `text_records.rs` specs.

- A pooled HTTP client outlived the runtime that drove it: each item built
  its own `ModelRuntime`, while the model's client (and its connection pool)
  is the stage's, so a pooled connection whose dispatch task died with an
  earlier item's runtime failed the next item's first request (the client
  retried and succeeded). The stage's `Context` now owns one `ModelRuntime`
  beside its models and every `Call` carries it (`Call::runtime`); the
  per-item runtimes of `task.generate`, `answer.collect` and
  `judge.calibrate` are gone. Test: `documents_cli.rs`
  (`without_training_the_run_stops_at_the_datasets...`) against a
  scripted endpoint that keeps connections alive
  (`ScriptedEndpoint::with_keep_alive`): no request fails transiently and
  connections are reused.

- The sample binary depended on the working directory: `smoke` read
  `samples/document-learning/facts.json` and the default corpus relative to
  it. They are now located from the crate (`CARGO_MANIFEST_DIR`), `--corpus` and
  `--facts` override them, and the run directory is `--out` or a scratch one.
  Test: `samples/document-learning/tests/from_anywhere.rs` (the binary run from
  an empty directory, which stays empty).

- Serving several local models was not documented: one `brain serve` over
  the store evicts a model to load another on each switch, so a run with a
  different model for each role swaps on every request. The guide
  (`docs/guides/documents.md`) and the sample's README now show one server per
  model (`--checkpoint`, its own port, `--ctx`, `--max-batch`) and the matching
  `connections:`.

### Defects an expert review and a second local run found

- `completes` carried over answers code never decided. `answer.collect` linked
  every item the earlier stage produced, so a kind whose verifiers are a judge
  beside code (the standard catalogue's `summary`, `unanswerable` and
  `false-premise`, whose grounding check passes only as a constraint; recall,
  whose stated check abstains on a long answer) was produced by the code-only
  teacher stage with no deciding verdict and linked unchanged by the judged
  one: with `min_strength: judged` none reached SFT. A stage that completes
  another now links an item only when the verdicts of every attempt decide
  (`splinter_store::decision::reward`); otherwise it grades the stored
  experience again with its own full verifier set, the judge among them,
  without a second solve (one teacher answer per task; the stored usage is
  copied). Test: `tests/it/completes.rs`.
- The judge's fan-outs asked one request at a time. `HostModels` built every
  model without declared slots, so a calibration (and `task.generate`'s
  requests per window) ran as wide as `Model::slots()`, one. `HostModels` now
  declares each model's slots as the attempts asked of one endpoint
  (`BrainEndpoints::attempts_per_endpoint`: `DEFAULT_ATTEMPTS_PER_ENDPOINT`,
  or the width `--attempt-concurrency` names shared among the endpoints), and
  `task.generate` asks as many of a window's requests at once as the model has
  slots unless `requests_in_flight` says otherwise (`knowledge.tasks@1`
  passes it). `scheduled_concurrency` defaults a model-asking fan-out to the
  same width (`Execution::attempts_per_endpoint`, which the SDK's `machine_of`
  fills from the brain endpoints, `DEFAULT_ATTEMPTS_PER_ENDPOINT` when the
  command line names none), so one number sets the items a fan-out runs and the
  slots each endpoint is asked. Test:
  `factory::tests::a_model_is_declared_to_decode_as_many_requests_as_an_endpoint_is_asked`
  in the SDK, `tests/endpoint.rs` in the model crate.
- Fan-out concurrency was per stage, not per endpoint: several stages at 16
  items each queued far more requests than a server's slots, queue wait spent
  the solve deadline, timeouts retried and failed items. The run now holds one
  semaphore per endpoint URL (`splinter_agent::limit::EndpointLimits`, owned
  by the `Factory`), sized by the slots the first model asking it declares and
  held by each model request from its first byte to the end of its stream, so
  item concurrency bounds threads and a model that declares no slots is not
  limited. A judge's verdict did not spend its deadline waiting for a permit in
  a spec with one slot, verdicts of 600 ms and a 1 s deadline (every labelled
  answer measured, none dropped); a probe of a closed-book solve under the same
  conditions was asked once per task too (not kept as a spec). The deadline is
  left as it was. Tests: `tests/it/endpoint_slots.rs` (two stages, one
  endpoint, peak in flight within its slots; a verdict queued for its turn).
- Retention compared tasks, not attempts: `evaluation.paired` fed the sign
  test synthetic per-task pairs and `decide_slots` took
  `(wins - losses) / tasks` as the difference, so a task at 7/8 against 8/8
  was a whole loss to the retention margin, and one undecided attempt
  unpaired the task. A task is now paired on the attempts both arms decided
  and unpaired only when none remain; the evaluation writes
  `pass_rate_difference` (the arms' pass rates over the attempts compared) and
  `paired_attempts`, and the retention gate holds `retention_margin` against
  `pass_rate_difference`, the sign test keeping task counts. An arm that made
  fewer attempts than the other is compared on those both made (it was
  `inconclusive`). `evaluation.paired` is revision 4 (descriptor and implementation agree). Tests:
  `document_learning::one_attempt_lost_on_a_retention_task_is_not_forgetting`,
  `document_learning::a_task_with_one_undecided_attempt_stays_paired_on_the_rest`.
- Window sizing did not take effect against a plain OpenAI connection to a
  brain server. The sizing read `catalog_context_window()`, which a provider
  answers only from what its probe at build time learned (bounded and best
  effort), while the client's own gate reads the same provider at each request
  and refused a window that sizing had left unsized. `task.generate` and
  the pipelines' tasks stage now read the window as the gate does
  (`splinter_agent::context::context_window`: the provider's knowledge, else a
  probe now). A window of a server that says nothing is sized to
  `FALLBACK_CONTEXT_TOKENS` (8192), and a window the server or the gate
  refuses for its size is shown again as windows of half the room, at most
  four times, instead of failing the item. The generator is told the context
  (`ModelTaskGenerator::with_context`) and asks for no longer a reply than the
  room its windows leave, not its policy's cap. Not reproduced against a
  server: whether the probe that failed was a timeout or the credential a
  connection without a token file sends (a server that requires a key refuses
  its model list); the code handles both. Tests: `tests/it/catalogue.rs`
  (`a_window_is_sized_to_the_context_the_server_lists_when_the_provider_has_not_learned_it`,
  `a_window_a_server_refuses_for_its_size_is_shown_again_over_half_the_room`),
  `generation_corrections_fit.rs` in the knowledge crate.

Minor findings of a later review, each with a spec written first:

- A repair resends the malformed reply and a correction, which window sizing
  did not reserve. The reservation was `repairs x (reply cap + correction)`, a
  whole reply per repair, and it refused every document, however short, at a
  6144-token context (one request needed about 6234 tokens, of which the brief
  and schema are about 1.3k; a document of 30 words adds nothing). The repair loop is
  sven's typed call (`Agent::call_with`): the rejected answer stayed in the
  thread whole. A correction turn now resends at most `REPAIR_EXCERPT_BYTES`
  (1024) of a rejected answer, its head and tail with the omitted length
  between them, and the agent's record keeps it whole (sven
  `typed_methods::a_repair_turn_resends_a_bounded_excerpt_of_a_long_malformed_answer`;
  Cargo.lock pins sven past it). `splinter_knowledge::tasks::propose::REPAIR_EXCERPT_BYTES`
  is the generator's reservation and `splinter-agent` holds it at least sven's
  by a compile-time assertion. `ModelTaskGenerator::shown_windows` keeps
  `repairs x (excerpt + correction)` beside the brief. The reply cap is the room
  one task takes for each task asked for (`REPLY_TOKENS_PER_TASK`), at most a
  quarter of the usable context and never less than one task; where the request
  does not fit beside it, `fitted` asks for fewer tasks, down to one, and only a
  context that cannot hold the request beside one task's reply is refused
  (`ContextTooSmall`, "the reply of one task"). `with_context` stores the
  context and `generate_avoiding` sizes the policy to it per request. Request
  of one kind over a four-word document at 4096 tokens: refused needing about
  5111 tokens before; after, 1646 input tokens with all its repairs beside a
  512-token reply (one task). `MIN_WINDOW_BYTES` (2048 bytes, about 560 tokens)
  stays: it is the least room a window is worth a request for, and a document
  shorter than it is shown whole, so it refuses no short document. Specs:
  `generation_corrections_fit::one_kind_over_a_short_document_fits_a_4096_token_context_with_its_repairs`,
  `a_repair_turn_after_a_malformed_reply_of_cap_length_stays_within_the_context`
  (6144 tokens, two repairs), `a_context_too_small_for_one_task_is_refused_saying_so`.
- An open-book student's solve was recorded like a closed-book one.
  `Provenance::open_book` records it (left out of the canonical form when
  false); `Provenance::shown_material` is true for a teacher or an open-book
  student. `dataset.project` excludes such an attempt from every view that
  learns from the policy's own attempts (reason `open_book`), the step views
  exclude it as `OpenBook`, and `evaluation.paired` (implementation 3) refuses
  arms that were not asked under one condition. Tests: `open_book.rs`,
  `document_learning::arms_that_differ_in_being_shown_the_material_are_refused`.
- The working copy of the documents a stage reads (`task.generate`,
  `answer.collect`, `dataset.project`, `dataset.text`) was kept in the system's
  temporary directory, which outlives a killed run. It is a `scratch-` directory
  under the stage's staging directory (`execute::scratch_in`), removed with it
  and by recovery. Test: `staged_text.rs` (generation); the dataset stages use
  the same helper and no spec holds their directory.
- A calibration's sample was cut from the order of the draw and then counted,
  so a small sample could lack a label the answers have. It takes up to half of
  `sample` from each label in the order of the draw and fills from the rest.
  Test: `calibration::a_small_sample_keeps_enough_of_each_label_whatever_the_seed`.
- A calibration the answers are too few to make failed the run even when no
  answer of a teacher waits for a judge. (Superseded: a shortfall of labels
  never fails a run; see the last review's defects below.)
- A copy that forbids training bound only byte-identical text. Every text of the
  family of a forbidden one is now left out (`forbids_training`). Test:
  `corpus_terms::a_document_that_forbids_training_binds_its_whole_family`.
- `item_terms` returns an error for a `terms.json` that cannot be read
  instead of "states none"; its callers (calibration, transmission check,
  projection) fail the item. Test: `reader_spec` in `corpus.rs`.
- The leakage spec reads the datasets as parsed JSON and holds sentences with
  quotes to the same check. `Call::cancelled`'s documentation says an item
  produced whole after a stop is committed.

### Defects a run against a batching server found

A run of `learning.documents@1` with a teacher on a `brain serve --openai
--ctx 6144 --max-batch 8` failed every `task.generate` item with `no response
headers from openai after 120 s`, at the default width and at
`--attempt-concurrency 4`. Measured against that server: a reply that is not
streamed has no headers until its generation ends, a streamed one has them in
well under a second, and a request past the server's slots has none until a
slot frees. Each defect below has a spec written first and seen failing.

- A reply was never capped on the wire. `OutputCap` set a limit only on a
  request that carried none, and sven puts the room the prompt leaves of the
  context into every request's limit, which the OpenAI driver then leaves out
  of the body (`output_limit_is_room`): the server wrote until its context was
  full, and a reply that was cut off came back as the history of the repair
  turn. The cap is now the tighter of the two and a real limit. A generation
  reply is asked for `tasks_per_request` times `REPLY_TOKENS_PER_TASK` (512)
  tokens, no more than the context leaves, unless `max_output_tokens` states
  another bound. Tests: `slow_server::a_request_asks_the_server_for_no_more_reply_than_the_operation_needs`
  (the request's `max_tokens` was absent, now the cap),
  `generation_calls::a_reply_is_asked_for_the_length_of_the_tasks_it_asks_for`
  (the cap was the fixed 6144), `generation_request::a_reply_cut_at_its_cap_and_sent_back_for_repair_still_fits_the_context`.
- The provider wrappers hid where a server runs. The endpoint limit, retry,
  timing, output cap and system prompt wrappers did not forward `is_local` or
  `endpoint_host`, so sven gave a server on this machine the hosted 120 s
  first-byte limit instead of the local 600 s and named no host in its error.
  Test: `wrapped::every_wrapper_is_the_server_it_wraps`.
- Every call already streams (the typed call, the solves, the chat, the
  judge), so a reply slower than the first-byte limit completes: held by
  `slow_server::a_reply_slower_than_the_first_byte_limit_still_arrives_by_streaming`
  against an endpoint that paces a reply as brain does
  (`ScriptedEndpoint::with_generation_time`). `Model::with_first_response`
  states the limit for a model (sven's `agent.first_byte_timeout_secs`, which
  Splinter had no way to set). The wait for an endpoint's permit counted
  against that window, so under load a healthy server was declared dead: with
  one slot, replies of 700 ms and a 1 s limit, two stages asking at once failed
  every call that queued (`no response headers`, asked again by the item
  retry). The clock now starts when the permit is held and the request is sent:
  the endpoint limit enforces the limit itself (`Model::limited_by`; a model
  naming none has sven's 120 s hosted or 600 s local default) and sven's own
  clock for such a model is left to the run's deadline, so the first-token limit
  of a limited model is also the deadline. A server's own queue past its stated
  slots still counts. `answer.collect` took no transport settings from its
  model (`first_response`, `stream_idle`); it does now. Tests:
  `endpoint_slots::waiting_for_the_endpoints_turn_does_not_spend_the_first_byte_limit`,
  `endpoint_slots::a_server_that_does_not_answer_a_sent_request_in_the_first_byte_limit_fails_the_call`.
- The width came from the host alone. A connection of the machine's
  configuration states `slots`, the server's `--max-batch`: the endpoint
  semaphore takes it and the items of a stage over its models run that many at
  once (the narrowest of the stage's roles), and it is no part of what a run
  pins. Tests: `endpoint_slots::a_connection_that_states_its_slots_is_never_asked_more_at_once`,
  `machine_config::a_model_fan_out_runs_many_items_at_once_unless_told_otherwise`.
- The generation brief was not the 7k-token prompt it was taken for. One
  request per kind of the standard catalogue over a document of a few words
  carries 3.7 to 4.1 KB through the whole stack (the kind's brief, the rules,
  the reply example, the input and the reply schema: about 1.3k tokens at three
  bytes a token), and every kind is still asked. The 7.1k-token requests were
  consistent with a repair turn carrying a reply of the size of the context's
  room; with the cap above a repaired request is the brief and a reply of at
  most the cap. Not reproduced against the live server. Tests:
  `generation_request::every_kind_of_the_standard_catalogue_is_asked_in_a_request_that_fits_a_small_context`
  (one request per kind, each under 1536 tokens), and the repair spec above
  (prompt and reply cap fit 4096).

### Defects a review of the local-model run found

Each has a spec written first and seen failing on the code it fixes.

- A reply's cap was also the whole call's budget. A typed call's
  `max_output_tokens` went both to the per-request limit and to the run's
  budget, which sven checks as `spent >= max` after every request, so a reply
  a server cut at its cap ended the run `BudgetExhausted` before it was read:
  `NoReply`, with no repair, and a repair after n tokens was given `cap - n`.
  `TypedCall` now has a `reply_cap` (the limit of every request) and a run
  budget of `(cap + slack) * (1 + repairs)` (`typed::run_budget`, `REPLY_SLACK_TOKENS`). The scripted
  endpoint reports `usage` on a streamed reply as brain does, which is what
  showed it: `generation_request::a_reply_cut_at_its_cap_and_sent_back_for_repair_still_fits_the_context`
  failed with "the reply was not sent back for repair". A request asked for
  tasks in a reply that held 184 tokens a task at a 6144-token context; it now
  asks for as many as the reply room holds at 512 each (at least one), and
  refuses only when one task does not fit. Test:
  `generation_corrections_fit::a_repair_turn_after_a_malformed_reply_of_cap_length_stays_within_the_context`
  (8 tasks asked in a reply of 1472 tokens).
- The output cap left a room limit as it was: when the room the prompt leaves
  was below the cap, no `max_tokens` was sent. The tighter of the two is now
  always a real limit (`budget::tests`).
- A call's deadline counted the wait for an endpoint's turn. A call now takes
  its turn at the server (`limit::Gate::admit`) before its deadline starts, in
  `solve` and in every typed call, and its requests go out under that turn;
  a request of a call that took none takes one as before. Tests:
  `endpoint_slots::an_answer_waiting_for_its_endpoints_turn_does_not_spend_its_deadline`
  (23 of 24 calls asked, the last dropped from the queue) and
  `endpoint_slots::a_verdict_waiting_for_its_endpoints_turn_does_not_spend_its_deadline`
  (two calibrations of one judge: six verdicts recorded as `Timeout`). The old
  form of the second spec counted a verdict that timed out among the
  measured, so it passed without the endpoint limit. A `task.generate` item
  asks `requests_in_flight` requests at once (the server's slots when not
  stated) and the stage runs as many items as that leaves of the slots
  (`machine_config::a_model_fan_out_runs_many_items_at_once_unless_told_otherwise`).
- A server that sent its headers and then stalled held its turn until the
  run's deadline (sven's first-token clock for a limited model is the
  deadline). The endpoint limit now ends a reply that is silent for longer
  than the stream idle limit (the model's own, else sven's 300 s hosted and
  1200 s local; the first-byte limit bounds the headers alone).
  Test: `limit::tests::a_server_that_goes_silent_after_its_headers_gives_up_its_turn`.
- A window the server refused for its size was shown again with `max_requests`
  dropped and every kind asked again. The kinds whose requests failed are
  reported with what the others produced (`GenerateError::Partial`), and only
  they are asked over the narrower windows, under the stage's `max_requests`.
  Test: `window_refusals::a_refused_kind_is_asked_again_over_half_the_room_and_the_others_are_not`
  (56 requests of each kind, now fewer of the one that was not refused).
  `max_requests` kept on the narrower windows has no spec of its own.
- `Strongest` asked every verifier, so the judge was asked about attempts code
  had decided. A judged verifier is now asked only when no stronger verifier
  reached a verdict. Test:
  `judge_economy::an_attempt_code_decided_makes_no_judge_call_and_one_it_did_not_makes_one`.
- A data use agreement bound only byte-identical copies, so a near duplicate of
  a restricted text stayed `unknown` and could go to a hosted model; it binds
  the whole family, as a prohibition on training does. The families are
  computed once, in `admit`, and carried to the records. Test:
  `corpus_terms::a_document_under_a_data_use_agreement_binds_its_whole_family`.

### Defects a second review of the document-learning pipeline found

Each has a spec written first and seen failing on the code it fixes.

- A target evaluation could score a win on attempts that were a sliver of
  what was asked. A slot is undecided when code abstains (the reference stated
  inside a long answer) and the gated judge abstains; since a task paired on
  any attempt both arms decided, a base answering seven attempts in eight at
  length against a terse candidate passing all eight was one pair, a win, with
  no task unpaired and nothing for `max_unpaired_share` to count. The
  evaluation now writes `unpaired_attempt_share` (the attempts of either arm
  left out of the comparison, over all attempts asked) and the release holds
  it to the same bound as the unpaired tasks: a development evaluation whose
  sign test improves is `inconclusive` when the share exceeds
  `max_unpaired_share` (any, when unset), and a retention is retained only
  within the larger of the two shares. `evaluation.paired` is revision 4,
  in its descriptor and its implementation string alike. Test:
  `document_learning::a_terse_candidate_does_not_win_over_attempts_the_base_left_undecided`
  (the target gate read `improved` before; the unit spec is
  `release::retention_spec::attempts_left_out_count_toward_the_unpaired_bound`).
- A judge that stood on its fails alone decided exams by what it could
  condemn: at pass precision 0.48 and fail precision 1.00 it kept its fails and
  abstained on passes, so the slots left decided were mostly fails. In the
  assessment's answer stages a judge now stands only when it reaches
  `min_precision` on passes and on fails both (`answer.collect`
  `judge_both_outcomes`, `CalibratedJudge::on_both_outcomes`), and the new
  `task.gradable` stage, decided from the calibration and each task's kind
  alone, leaves out of the exam and the transfer tasks the tasks whose kind only
  that judge grades, listing them as ungradable among its rejected items. Tests:
  `judge_gates::a_judge_below_the_precision_on_one_outcome_abstains_entirely_where_both_are_required`
  (a fail judged at pass precision 0.48 stood before: `unknown field` at the
  parameter, then `fail` against `abstain`),
  `judge_gates::tasks_no_verifier_can_decide_are_left_out_of_an_exam_and_listed`
  (the imprecise judge kept the task when the exclusion was disabled).
- A lock could pin a commit its dependency's remote does not hold: the lock
  gate read only the source's URL prefix, and `Cargo.lock` pinned a sven
  revision that is not an ancestor of the checkout's `origin/main`. Gate
  `lock-pushed` (`make check/gates/lock-pushed`, part of `make check`, not of
  the commit hook) reads each pinned revision against the local
  `origin/main` of `SVEN_DIR` and `BRAIN_DIR`, never fetches, says when a
  checkout is missing, and names the push order (dependencies first). Its
  specification is `scripts/gates/test-lock-pushed.py`. Run on the current
  tree it reports the sven pin.

- `documents_cli::a_killed_run_resumes_without_repeating_an_item` failed (125
  of 128 student requests and 26 of the candidate's asked before the kill)
  because its premise was stale, not because a resume repeats work: the held
  request of the student blocks only its own item and what depends on it, and
  since stages run together the stages that do not wait for the student, the
  candidate's among them, go on; its slack (`attempts * in_flight`, as large as
  the whole run's student requests) could not have caught a repeat either.
  The spec now tallies, per prompt, how often the student was asked and how
  often it answered; after the kill and the resume a prompt every attempt of
  which was answered is not asked again, and one the kill cut short is asked
  for all its attempts, exactly. The interrupted prompt's exact count shows
  the tally sees a repeat; a mutation that discards committed answer items
  failed the run itself before reaching the assertion, so the spec was not
  shown failing on a repeat by a mutation of the controller.
- Training on a handful of records cost retention (0.92 to 0.56 over the
  anchors in the first local run): CPT then SFT at three epochs on 8 to 10
  records, with no replay although `model.train` has one. The defaults of
  `learning.documents@1` now bind a replay to the supervised stage: the base's
  own code-verified answers to `task.anchor` tasks (`replay_tasks`, 48),
  drawn from the run's seed under the salt `replay` and excluding every task of
  the retention anchors' draw (`task.anchor` takes `salt` and `exclude`, so the
  two draws share no task whatever the arithmetic turns up), at `replay_share`
  0.3. `min_records` (default 50) is a floor on the training records of each
  `model.train` stage's dataset: below it the stage commits a `halted.json`
  naming the count and the floor in place of a candidate, the controller does
  not start what depends on it, and the run completes (`RunManifest.halted`,
  the run report, and `splinter run` print it) with the datasets and exports
  made, as `train=false` does. `cpt` is false by default until a measured run
  shows CPT then SFT beats SFT alone at held retention; the workflow's
  parameter description says so. A floor with CPT on halts at the CPT stage,
  after the replay was made and before anything trained. The template states
  `min_records: 1` for its four documents and the sample's `learn` states 8.
  A base that passes no anchor task leaves the replay empty: `dataset.project`
  takes `allow_empty` (default false, the workflow sets it on `replay`), the
  empty dataset is committed with a report that says no attempt was projected
  and why, and `model.train` trains on its dataset alone and writes `replay:
  none` into its report (it had failed the run with "no record of N attempts").
  Test: `document_replay::a_base_that_passes_no_anchor_task_trains_without_replay_and_says_so`.
  Not measured: whether the replay holds retention on the real run; that is the
  next run's question. Tests: `document_workflows::{continued_pretraining_is_off_by_default_until_it_is_measured_to_help,
  a_record_floor_is_a_parameter_of_both_training_stages,
  the_default_plan_rehearses_anchor_tasks_disjoint_from_the_retention_anchors}`,
  `document_replay::{the_supervised_stage_rehearses_anchor_tasks_that_retention_does_not_ask,
  a_run_below_the_record_floor_ends_at_its_datasets_and_says_why}`,
  `document_learning::a_salted_anchor_draw_leaves_out_the_tasks_of_the_draw_it_excludes`.
- `max_requests` is held over the narrower windows of a refused window
  (`window_refusals::max_requests_holds_over_the_narrower_windows_of_a_refusal`);
  it now bounds the document's windows altogether (below).
- Two connections to one URL that state different `slots` are refused when the
  connections are validated, naming both
  (`machine_config::two_connections_to_one_server_with_different_slots_are_refused`).
- The `evaluation.paired` revision stated in this ledger (2) was not the
  descriptor's (1) nor the implementation string's (3); both are 4 now.

### Defects the last expert review found

Each has a spec written first and seen failing on the code it fixes (the
four that are not behaviour, the order of a trainer's calls in one spec and the
slack of another, are specs only).

- An empty replay still inflated training by `1 / (1 - share)`: the share
  reached the epoch budget and the trainer with no record behind it, so
  `epochs: 3` trained about 4.3 passes while the report said the dataset alone.
  The share is dropped when the replay holds no record, for the budget and for
  the trainer (`run/training.rs`). Test:
  `document_replay::a_base_that_passes_no_anchor_task_trains_without_replay_and_says_so`
  (the trainer was asked a share of 0.3 over no file).
- The endpoint limit used the first-byte limit as the silence allowed between
  two events of a reply, tighter than sven's idle limits (300 s hosted, 1200 s
  local, since a long prefill sends nothing) and blind to a model's stated
  `stream_idle`. `Limited` has two clocks: first byte (headers only) and idle
  (`limit::STREAM_IDLE_HOSTED`, `STREAM_IDLE_LOCAL`, which duplicate sven's
  private defaults, or the model's own). A keepalive is an event and ends a
  silence, as it does for sven: a server that sends only keepalives is bounded
  by the run's deadline (sven's first-token clock of a limited model), since a
  keepalive cannot be told from a prefill at work. Test:
  `limit::tests::silence_between_events_is_bounded_by_the_idle_limit_not_the_first_byte_limit`.
- A call's turn at an endpoint was matched to requests by an anonymous
  counter, so a request of a call that took no turn (`agent`, `harness.call`,
  critics) could ride an admitted call's turn, and the admitted call then
  waited for a permit its own admission held. `Gate::admit` returns an
  `Admission` whose `provider()` carries the turn: its requests bypass the
  semaphore, one at a time, and every other provider queues on it. `solve`,
  typed calls (an engine per call) and `harness.call` admit; the workspace
  worker (`agent`) goes through the semaphore, so its deadline still counts
  the wait (fixed below: it admits too). Test:
  `limit::tests::an_unadmitted_caller_never_takes_the_turn_an_admitted_call_holds`.
- Retention was measured on the distribution the replay rehearses. The replay
  draws only the kinds of `replay_kinds` (default `arithmetic`; `task.anchor`
  takes `kinds`), so `format` is never rehearsed, and `evaluation.paired`
  (revision 5) states `by_kind` (tasks, unpaired tasks, attempts compared, both
  pass rates and their difference) in its result and in its report, which the
  run report carries. Limits: retention per kind is two numbers on a small
  anchor draw and is reported, not gated; the held-out kind is one the workflow
  names, not one the run proves is distinct in what it exercises. Tests:
  `document_learning::an_anchor_draw_limited_to_a_kind_makes_only_that_kind_and_as_many_as_asked`,
  `document_replay::the_replay_never_holds_the_kind_retention_keeps_apart_and_retention_is_reported_by_kind`.
- A window's failures were read through the first alone. `GenerateError::Partial`
  keeps an error per kind, and only context refusals are shown again over
  narrower windows; a kind that failed otherwise fails the document as that.
  `max_requests` bounds the windows asked of a document altogether, a refused
  window counted, and a refusal the budget leaves no request for is listed
  among the rejected as `Unasked`. Tests:
  `window_refusals::{a_kind_that_failed_for_another_reason_is_not_asked_again_beside_a_refused_one,
  max_requests_bounds_the_whole_document_when_one_kind_is_refused,
  max_requests_holds_over_the_narrower_windows_of_a_refusal}`.
- A judge whose calibration could not make any verdict stand was still asked.
  `CalibratedJudge` abstains without a model call when neither outcome (or,
  where both are required, not both) reaches the precision. Test:
  `judge_gates::a_judge_that_cannot_stand_is_not_asked_and_one_that_can_is`.
- A shortfall of code-decided labels failed a real run at `judge.calibrate`
  (9 passes of the 10 needed) wherever a teacher's answer waited for the judge.
  A shortfall is now a fact of the run: the stage commits `uncalibrated.json`
  (`n`, `passes`, `fails`, `needed_passes`, `needed_fails`) and a report that
  says the judge was not calibrated and how many labels it needs; `optional`
  and the text-matched `awaits_judge` are gone. `answer.collect` and
  `task.gradable` treat the judge as abstaining on both outcomes and ask it
  nothing, so judged-only tasks leave the exam and `min_strength` keeps their
  answers out of the datasets. Tests:
  `calibration::too_few_labels_leave_the_judge_uncalibrated_and_unasked_in_every_case`
  (the judge-only case ended the run with "a calibration needs" before),
  `document_replay::too_few_code_decided_labels_leave_the_judge_uncalibrated_and_unasked_not_the_run_failed`.
- `task.gradable` wrote no report: it writes `report.md` with what it kept and
  left out and why (the run report carries it); the release does not restate it.
  Test: `judge_gates::the_gradable_stage_reports_what_it_kept_and_what_it_left_out_with_reasons`.
- Two spellings of one server counted as two: the slot check and the endpoint
  semaphore key on `connections::server_key` (scheme, lowercase host, explicit
  default port, no path; `localhost`, `127.0.0.1` and `[::1]` one host). Test:
  `machine_config::one_server_spelled_differently_has_one_number_of_slots`.
- `OutputCap` sent the estimated room as a hard `max_tokens`. brain refuses a
  request whose prompt and `max_tokens` exceed its capacity
  (`ReplyError::Capacity`, `context_length_exceeded`), so a room estimated a
  little high was refused; a room is now sent less `ROOM_MARGIN_TOKENS`. A run's
  budget is `(cap + REPLY_SLACK_TOKENS) * (1 + repairs)`. Tests:
  `budget::tests::a_reply_is_always_sent_with_the_tighter_of_its_limit_and_the_cap_as_a_real_limit`,
  `typed::tests::every_attempt_may_report_a_little_over_its_cap`.
- `min_records` counted CPT blocks, so a corpus of a few long blocks halted
  with `cpt: true`: the floor applies to the supervised stage, and continued
  pretraining needs one block. Test:
  `document_replay::the_record_floor_counts_supervised_records_not_the_blocks_of_continued_pretraining`.
  Replay answers are still collected before a halt is known (no stage can
  condition them on a record count yet).
- The lock gate hands only a 40-character lowercase revision to git. Test:
  `scripts/gates/test-lock-pushed.py`.
- A killed run's spec decides what was committed from the run directory, not
  from the timing of requests, and the trainer-order spec compares a mapping.

### Admission of the workspace worker, and the record floor ahead of the replay

- The workspace worker (`work::solve_in_workspace`) and a harness run in a
  workspace (`solve_harness_in_workspace`) took the endpoint's semaphore but
  not a turn, so an episode's deadline counted the wait. Both now admit before
  the deadline starts and send every request through the admission's provider,
  as `solve`, typed calls and `harness.call` do. Test:
  `endpoint_turn::a_worker_waiting_for_its_endpoints_turn_does_not_spend_its_deadline`
  (a slow model under a long deadline holds the one slot of a shared endpoint;
  a second model answering at once under a 400 ms deadline is asked in between
  and concludes, its slack being its whole deadline).
- Replay answers were collected before the `min_records` halt was known, so a
  run that halts at the floor still paid for answering the anchor tasks. The
  floor is its own cheap stage, `dataset.floor` (`floor_op`), which applies
  `model.train`'s own rule (`floor_for`) to the supervised dataset and commits
  a halt product as a training stage does. `learning.documents@1` has
  `replay_answers` wait for `sft_floor` (stage-level `after`, below), so a run
  below the floor blocks the replay answers, the replay dataset, the supervised
  stage and everything after it. `model.train` keeps its own floor for recipes
  that use it alone, so the halt is reported at `sft_floor` in the workflow.
  Test: `document_replay::a_run_below_the_record_floor_ends_at_its_datasets_and_says_why`
  (24 replay tasks were answered before, none now).

### Defects the final expert review found

- `after` was an input port of `answer.collect`, so the floor stage's product
  digest, which carries the supervised dataset's digest and `min_records`,
  entered `replay_answers`' identity: any change to the supervised data asked
  the base all its anchor answers again. `after` is now a stage-level field of
  the recipe (`after: [ID, ...]`): an ordering the compiler adds to
  `depends_on` and binds nothing of, so it is outside every identity; the port
  is gone from `answer.collect`. The scheduler reads `halted.json` of any
  completed stage, not of the operations it used to name, and blocks the stages
  that wait for it. `cpt_train` waits for `sft_floor` too, so a run below the
  floor spends no continued-pretraining job. A subrecipe stage takes no
  `after`. `plan --expanded` shows the ordering-only waits as `after`. Tests:
  `document_replay::changing_the_supervised_datas_floor_does_not_ask_the_base_its_anchor_tasks_again`
  (48 anchor questions asked, 24 now), `document_replay::a_run_below_the_record_floor_makes_no_continued_pretraining_call`,
  `graph_after::a_stage_waits_for_the_stages_it_names_after_and_binds_nothing_of_them`,
  `document_workflows::the_replay_answers_and_continued_pretraining_wait_for_the_record_floor_and_bind_nothing_of_it`
  (asserts the compiled plan). Which operations may halt is settled in the
  review that follows this one.
- A judge that answered too few of enough labels (an outage) committed
  `uncalibrated.json` as a produced product, so a stalled server removed the
  judged kinds from a cached stage for good. Only the shortfall of
  code-decided labels is a record now; a failed-call shortfall fails the stage
  naming the first error, and a resume asks again. Test:
  `calibration::a_judge_that_fails_its_calls_fails_the_stage_and_is_not_recorded_uncalibrated`.
- `max_requests` dropped the windows still queued when it stopped the loop,
  and re-splits of a refused kind were queued with a limit that ignored the
  windows already queued. A re-split now gets what the limit leaves after the
  asked and the queued windows (none: the kind is recorded `Unasked`), and
  every kind of a window left at the stop is recorded `Unasked`. Test:
  `window_refusals::a_window_the_request_limit_leaves_unasked_is_recorded_not_dropped`
  (no `Unasked` record with `max_requests: 4` before).
- The turn at the endpoint was taken before the tree was laid out;
  `solve_in_workspace` and `solve_harness_in_workspace` now admit just before
  the worker or engine is built (`work.rs` was split first: the episode is
  `work/episode.rs`). Test:
  `endpoint_turn::a_worker_lays_out_its_tree_before_it_waits_for_its_turn`.
  The harness path has no hook to observe the layout, so its order is not
  specified by a test of its own.
- `Model.provider` is private. `Model::provider()` is the queued provider and
  `Model::map_provider` wraps the model's own provider, so a wrapper reaches
  admitted calls too; the gate is built from the model's current limits when
  its options are made and reads the clocks when the turn is given, so
  `with_stream_idle` and `with_first_response` after `limited_by` take effect;
  an admission owns the one-at-a-time semaphore its providers share. Tests in
  `endpoint_turn` (a wrapper after the limit, a stream idle limit after the
  limit, two providers of one turn) failed before, and `limit::tests` proves
  under a paused clock that a wait for a permit or a turn spends no first-byte
  or idle clock.
- The flaky waiting specs held the endpoint with the model they measured, so
  the slack was a share of the deadline. A slow model under a long deadline now
  holds the one slot of a shared endpoint and the measured model answers at
  once under a two second deadline
  (`endpoint_slots::a_verdict_waiting_for_its_endpoints_turn_does_not_spend_its_deadline`,
  `an_answer_waiting_for_its_endpoints_turn_does_not_spend_its_deadline`,
  `waiting_for_the_endpoints_turn_does_not_spend_the_first_byte_limit`); with
  the pre-admission behaviour restored the first two fail.
- `server_key` kept only scheme, host and port, so two backends routed by path
  on one host shared slots and an endpoint limit; the path (without its
  trailing slash, and without a final `/v1`) is part of the key
  (`machine_config::one_server_spelled_differently_has_one_number_of_slots`).
- The stall defaults and the default repairs Splinter copied from sven are
  `sven_sdk::default_first_byte`, `default_stream_idle` and
  `DEFAULT_MAX_REPAIRS`; the lock pins the sven commit that exports them.
- `task.anchor` refuses a replay draw that names every anchor kind beside an
  excluded draw (`document_learning::a_replay_draw_that_rehearses_every_anchor_kind_is_refused`);
  `projections::each_dataset_is_trained_by_its_objectives_regime` also counts
  the training calls, which a mapping alone cannot.

### Defects the review of the last fixes found

- `after` naming a subrecipe stage compiled to a dependency on an id no
  compiled stage has (a subrecipe stage expands into `ID.*`), so `next_ready`
  never selected the waiting stage and the run ended with "never had its inputs
  committed". `after` on a subrecipe now waits for every stage it expanded
  into; the compiler refuses any `depends_on` entry that is no stage above it;
  and a stage the schedule leaves over fails naming the dependencies it waited
  for. Tests: `graph_after::a_stage_waits_for_the_stages_it_names_after_and_binds_nothing_of_them`
  (the subrecipe case; `last` depended on `book`) and
  `stage_halts::a_stage_waiting_after_a_subrecipe_runs_once_the_whole_subrecipe_completed`
  (the run failed before).
- The scheduler read `halted.json` of every stage's product, so restoring the
  old two-operation check passed every test. `OperationSpec::may_halt` now
  declares it: `model.train` and `dataset.floor` do, and a `halted.json` of
  any other operation is only a product. Tests:
  `stage_halts::a_halt_from_an_operation_that_declares_it_blocks_the_stages_waiting_after_it`
  and `stage_halts::a_halted_file_from_an_operation_that_declares_no_halt_is_only_a_product`
  (a stage waiting after the undeclared operation was blocked before).
- A window the server refused for its size was shown again over narrower
  windows sampled by what `max_requests` leaves, so the sections sampled out
  were never shown to the refused kind and nothing said so. Every part of the
  refused window no narrower window shows is recorded `Unasked` for each
  refused kind. The stop at `max_requests` stays as a guard that records every
  kind of the windows it leaves; the queueing keeps it from being reached.
  Test: `window_refusals::the_parts_of_a_refused_window_the_request_limit_does_not_show_again_are_recorded`.
- `server_key` made `http://h:8992` and `http://h:8992/v1` two endpoints. A
  final `/v1`, the base every OpenAI-protocol URL ends in, is no part of a
  server's identity; any other path is, and the configuration guide says so
  (`machine_config::one_server_spelled_differently_has_one_number_of_slots`).
- `plan --expanded` showed every non-consumed dependency as `after`, a
  champion's release-stage wait included. The compiled stage now carries the
  recipe's `after` edges apart (`CompiledStage::after`) and the plan shows
  those (`graph::a_champion_of_this_run_is_the_release_of_a_stage_above_the_stages_using_it`
  asserts none for a champion wait).
- Six tests cited as `document_template::` live in `document_replay`, and four
  more cited the wrong module; every cited test path was checked against the
  test sources.

### Defects the final review found

- `OperationSpec::may_halt` of the built-in operations was a comparison of the
  operation's name; it is a field of the operation definition now. Test:
  `stage_halts::a_trainer_below_its_record_floor_blocks_the_stages_waiting_after_it`
  (a stage waiting after the trainer ran with the field false).
- The compiler's refusal of a dependency that is no stage above its stage and
  `Plan::is_ordered` share one ordering check (`plan::unordered`); a recipe
  already refused for what a stage binds is not refused a second time for the
  dependency of that binding. Tests: `graph::waits::tests::{a_dependency_that_is_no_stage_above_the_stage_is_refused,
  a_recipe_already_refused_is_not_refused_again_for_the_dependency_of_its_refusal}`
  over hand-built compiled stages, and
  `stage_halts::a_stage_waiting_for_what_never_ran_fails_naming_it` for the
  scheduler's leftover-stage error.
- `after: [a, a]` compiled to a stage waiting twice; each stage is waited for
  once (`graph_after::a_stage_named_twice_after_is_waited_for_once`).
- The bytes of a refused window not shown again are recorded without the white
  space beside them, and a spec holds each range inside the document and
  outside every request of the refused kind
  (`window_refusals::the_parts_of_a_refused_window_the_request_limit_does_not_show_again_are_recorded`
  failed with a range shifted by one byte and with the white space kept).
- The windows of a document are queued by a type that takes no more than the
  `max_requests` limit leaves room for, so no guard is needed at the point of
  asking (`the_windows_asked_never_outnumber_the_request_limit`); a section
  partly shown by narrower cut windows is recorded for exactly its unshown
  bytes (`a_section_partly_shown_by_narrower_cut_windows_is_recorded_for_its_unshown_bytes`,
  red with the start of the range shifted by one byte).
- The sample's `corpus` subcommand writes a larger invented corpus (decided
  by code, shared people and towns) from a seed, for the run the twelve
  documents could not make: too few decided passes to calibrate and too few
  supervised records.
- The registry spec was red on main because `dataset.floor` was missing from
  its list of documented operations; fixed in dfb31cdb.

### Defect: the factory's model calls reasoned by default

A run against a local `brain serve` of a reasoning model through an
`openai` connection (`teacher`, eight slots) ran one 110-word document's
`task.generate` item for over 40 minutes without finishing. The factory asked
every model through its connection with the server's default, which for such a
model is to think: one direct request returned `completion_tokens: 400`,
`reasoning_tokens: 358` and JSON cut off, and the same request with
`chat_template_kwargs.enable_thinking: false` returned the whole JSON in 50
tokens. `--thinking` (off by default) reached only the policy models the
pipelines serve; the factory's host built every connection's model without it,
and only the `brain` connection's driver closed the block.

- Every model call of a run now carries the run's setting: `Connection.thinking`
  (`true` or `false`) overrides it for one connection, `--thinking` is the run's
  default and the default of the default is off. `connections_of` states the
  effective value in each connection, so it is in the connections digest the
  lock pins; the host is handed it with every model
  (`Models::model(binding, thinking)`) and sends
  `chat_template_kwargs.enable_thinking` on every request to a brain server or
  any OpenAI-compatible server but OpenAI's own API (`RemoteModel::apply_to`).
  It is in a stage's identity beside the models it names, so a run asked to
  think shares no product with one that was not. No sven change was needed:
  the OpenAI driver already carries `driver_options` into the request body.
- With thinking on, `task.generate` allows a request `reasoning_tokens` beside
  its reply (4096 when the stage states none, at most a quarter of the usable
  context, halved until the window fits), so the reply cap `tasks x 512` is not
  spent on reasoning; the operation's implementation version is 3.
- The supervised dataset of the document workflows is made with
  `thinking: false` (its default): reasoning is removed from every turn and the
  trainer is asked for no-think mode, which is how a thinking-off student is
  prompted (`factory_run` asserts both).
- Tests, red before the change:
  `documents_thinking::every_model_call_carries_the_runs_thinking_setting`
  (of 88 requests of the run only the student's, on the `brain` connection,
  carried a control; the teacher's and the judge's carried none, and under
  `--thinking` the ones that carried it still said `false`). Green after, with
  `thinking::{a_model_is_asked_not_to_think_unless_the_run_or_its_connection_says_so,
  thinking_is_part_of_the_stage_identity_and_of_the_pinned_connections}`,
  `generation_request::{a_reasoning_allowance_is_added_to_the_reply_cap,
  reasoning_never_pushes_a_request_past_the_context}` and
  `selection::tests::an_openai_compatible_server_is_asked_whether_to_reason_and_openai_itself_is_not`.

### Defects the third complete run exposed

The third run (a generated corpus of 48 documents) left 29 of 162 exam tasks
unpaired, rejected every `classify` task at answer time, trained a one-sentence
lookup beside the anchor behaviour, and generated documents one after another at
about four minutes each. Each fix has a spec written first and seen failing.

- **Admission accepted references their kind's code verifier cannot grade.**
  23 `arithmetic` exam tasks (references such as "11 galleries", "Hobar
  Orlund", "10:45") and 6 `format` ones (a reference that is no line count) were
  abstained on identically in both arms. `Verifier::grades_reference` says from
  the task alone whether the verifier could decide its reference; the
  final-number and line-count verifiers answer it with the parse their own
  `verify` uses. Admission refuses such a proposal as `Rejection::Ungradable`
  with advice to the teacher, and `task.gradable` (implementation 3) leaves the
  same tasks of an existing collection out and reports them by reason. Red:
  `form_verifiers::a_verifier_says_from_the_task_alone_whether_its_reference_can_be_graded`
  (`unwrap_err()` on an `Ok` value for "11 galleries"),
  `task_references::a_reference_its_kinds_code_verifier_cannot_grade_is_refused_with_advice`
  (2 admitted, 1 expected), `gradable_tasks::a_task_whose_reference_its_code_verifier_cannot_grade_is_left_out_and_reported`
  (five kept, two expected).
- **`classify` was rejected at answer time while `task.gradable` kept it.** Its
  `consistency` verifier needs other answers to the same task, which an exam has
  not got. `task.gradable` leaves out any kind with a verifier that
  `verifiers::needs_a_run` (consistency, workspace), with the reason, and
  `classify` is dropped from `knowledge@1`'s and the generated document
  catalogue's `include`. Red: `gradable_tasks::a_kind_graded_by_a_verifier_that_needs_a_run_is_left_out_with_the_reason`
  (both kept), `catalogue::the_standard_catalogue_holds_the_code_graded_kinds_and_the_judged_ones_worth_their_cost`
  (`classify: [Consistency]`).
- **The arithmetic brief asked for a lookup.** It asked for "one number the
  sections state", so the SFT held 47 "...? Work it out." records answered by a
  one-sentence lookup. The brief now asks for a total, difference, product or
  quotient of stated quantities, never a figure given outright. A computed number
  is not in the evidence, so the text grounding check would have refused every such
  task; a final-number kind is instead admitted only where its reference is
  such a result of numbers its cited sections state (`grounding::computation`),
  as `Rejection::NotDerived` otherwise (a figure stated outright, or one no
  combination gives). Red: `task_kinds::the_arithmetic_brief_asks_for_a_computation_and_not_a_lookup`,
  `task_references::an_arithmetic_reference_is_admitted_only_as_a_result_of_quantities_the_sections_state`
  (`["900"]` admitted where `["860", "940"]` was expected).
- **The corpus generator's arithmetic claim was untrue.** Its facts never
  combined into a number. Every generated document now states the visitors of two
  seasons, two quantities of one unit whose total it never states. Red:
  `corpus_tests::every_document_states_two_quantities_of_one_unit_that_combine_into_a_number_it_never_states`.
- **Generation throughput.** Documents were generated one at a time
  (`requests_per_item` divided the slots by the requests each item asks), each
  100-word document as two windows of three sections, each window's kinds through
  `buffered`, which keeps a finished request waiting for the head of the line,
  and 13 kinds asked for up to 8 tasks about ~6 sentences. Item concurrency is
  now the slot count (the endpoint's own limit holds the requests to the slots);
  windows are sized by bytes (`window_bytes`, 4096 by default, and
  `sections_per_request` only when a stage states it); a request asks for no
  more tasks than its window has sentences (`SourceText::sentences`), up to
  `tasks_per_request`, and admission holds a reply to what was asked; requests
  run through `buffer_unordered` and are put back in the order of the kinds, so
  what is admitted does not depend on the arrival order. `task.generate` is
  implementation 5 and operation revision 3. Red:
  `machine_config::a_model_fan_out_runs_many_items_at_once_unless_told_otherwise`
  (`(1, 1)` where `(6, 1)`), `generation_throughput::a_short_document_is_one_window_however_many_sections_it_has`
  (3 requests, 1 expected), `generation_throughput::the_tasks_a_request_asks_for_scale_with_what_the_window_holds`
  (7 asked for a 3-sentence window).
- **`task.generate` kept no timing.** `GenerationReport.calls` was dropped. Each
  request is now a line of `calls.jsonl` in the item (document, kind, prompt
  digest and bytes, elapsed milliseconds, outcome). Red:
  `generation_throughput::every_request_is_timed_in_the_item` (no file).
  A request that fails outright (a refused window, a closed connection) is
  recorded by the item's failure, not in `calls.jsonl`.
- **`Pending::within` and `split_front` dropped windows silently.** They return
  the windows the request limit leaves no room for, and `task.generate` records
  each kind of each as `Unasked`. The queue moved to
  `crates/factory/src/task_ops/window_queue.rs`. Red:
  `window_queue::tests::the_windows_the_request_limit_leaves_no_room_for_are_handed_back_and_recorded`
  (0 handed back, 2 expected).

### Defects the review of the third run found

The third run's release was refused on retention (0.891 to 0.578). The training
record of its supervised stage shows why: replay mixed at the stated share 0.3
(46 replay records, 575.7 draws an epoch, 1728 steps), a training loss of 0.0045
against a held-out 0.80, a mean training loss of 0.36 by the end of the first
epoch, no evaluation during training (`eval_every` 0, selection `last_step`), and
each replay record drawn about eleven times against three for a supervised one.
A run of 34 steps with replay lost nothing; one of about 54 steps without it lost
0.36. Each fix has a spec written first and seen failing.

- **Training defaults of `learning.documents@1`.** `training` is now
  `{rank: 16, epochs: 1, learning_rate: 0.0001, evaluations: 8, patience: 2}`.
  `evaluations` is a budget parameter beside `epochs` (`budget::resolve`): it
  resolves with the steps into the trainer's `eval_every = max(1, steps /
  evaluations)`, so the spacing follows the dataset, and it is refused beside
  `eval_every`, beside a budget in steps, or below one. brain's job already
  exports the evaluation with the lowest validation loss when `eval_every > 0`
  and keeps its patience, so no new selection mechanism was needed; the
  scripted training service now models it (`JobScript::validation_losses`: an
  evaluation every `eval_every` steps, a stop after `patience` evaluations
  without improvement, the best evaluation's adapter exported). The validation
  records are the supervised dataset's existing validation split.
- **The replay is sized by its share.** `replay_tasks` is gone as a parameter:
  `task.anchor` takes `replay_share` in place of `count` and a `dataset` input,
  and draws `ceil(share / (1 - share) * records)` tasks over the supervised
  dataset's training records, so a replayed record is drawn no more often than
  a supervised one. The stage still waits for the record floor through
  `replay_answers`.
- Tests, red before the change: `budget::tests::{evaluations_resolve_into_the_steps_between_them_and_never_below_one,
  evaluations_need_an_epoch_budget_and_leave_no_second_say_on_eval_every}`
  (`{"evaluations":8}` left in the trainer's parameters; no problem for
  `evaluations` beside steps), `served_train_monitoring::a_monitored_fine_tune_exports_the_best_evaluation_and_stops_when_patience_runs_out`
  (an empty curve where evaluations at steps 2, 4, 6 and 8 were expected),
  `document_workflows::the_default_training_is_one_epoch_with_the_best_validation_step_and_a_replay_sized_by_its_share`
  (`{epochs: 3, rank: 16}`), `document_replay::the_supervised_stage_trains_one_epoch_and_keeps_the_best_validation_step`
  (18 steps for the template's 4 supervised records where 6 were expected, no
  `eval_every`) and `document_replay::the_replay_is_as_large_as_its_share_of_the_draws_needs_so_no_record_is_drawn_more_often`
  (48 anchor tasks for 4 supervised records, 2 expected).

- **The thinking control reached every OpenAI-compatible host.** The request
  field `chat_template_kwargs` went to every host but api.openai.com even at the
  default, so a hosted API that refuses unknown fields failed every call. A
  brain server and an OpenAI-compatible server on this machine (loopback
  address or `localhost`) are always sent it; any other host only when its
  connection states `thinking` itself (`RemoteModel::thinking_stated`, from
  `Connections::thinking_for`, which tells the connection's own word from the
  run's default written in by `with_default_thinking`). `Models::model` takes
  that as a `Thinking { on, stated }` and returns the model with its thinking
  set, so the factory's `compute.rs` no longer sets it a second time. Red:
  `selection::tests::an_openai_compatible_server_is_asked_whether_to_reason_only_where_it_is_ours_or_the_caller_says_so`
  (a hosted host asked at the default), `thinking::a_model_is_asked_not_to_think_unless_the_run_or_its_connection_says_so`
  (`stated: false` where the connection's own `thinking: false` was stated).

- **Worker-run agents ignored the connection's thinking.** A profile with no
  `thinking` left a `sven` agent at its own default, so a reasoning model behind
  a connection that closes reasoning was asked to think by the agent alone. The
  profile now takes the setting of the connection of its model (`inherited` in
  `agent_config::configure`) unless its configuration file states
  `enable_thinking` itself, and never for an agent whose configuration is not
  known. Red: `sampling::a_profile_that_states_no_thinking_takes_its_models_connection_setting`
  (no configuration made, the agent's arguments unchanged).

- **A run resumed without `--thinking` was refused as "the connections
  changed".** The lock now keeps each pinned connection's thinking setting
  (`Lock::thinking`, empty in a lock made before it was kept) and the refusal
  names it: the connections it was on or off for, and that `--thinking` or the
  connection's own `thinking` gives it back. Red:
  `resolve::the_lock_names_a_change_of_the_thinking_setting_a_run_was_started_with`
  (`["the connections changed"]`).

- **The thinking wiring had no test.** `documents_thinking::a_thinking_run_asks_generation_the_reasoning_allowance_more_than_one_that_does_not`
  runs the binary twice against the scripted endpoint and holds the reply cap
  of each generation request of the `--thinking` run to the off run's plus the
  default reasoning allowance (4096). Seen failing with the `model.thinks()`
  test removed from the generator's policy (the allowance asked of the run
  that does not think, so the two runs' caps no longer differ by it).

- **A server that ignored the control reasoned anyway and ate the reply
  cap.** A model the host asks not to think (the control was sent) is wrapped
  so that the first reasoning delta of a reply fails the call with that cause
  (`reasoning::ClosedReasoning`), as a failure the retry does not repeat. It is
  read from the reasoning the server streams (`reasoning_content`, as sven's
  OpenAI-compatible driver reads it), not from `usage.reasoning_tokens`: the
  usage record of the pinned sven carries no reasoning count. Red:
  `reasoning::tests::a_server_that_reasons_after_being_asked_not_to_fails_the_call_with_that_reason`
  (three events passed on, one failure expected) and
  `documents_thinking::a_server_that_reasons_though_asked_not_to_fails_the_call_with_that_reason`
  (the run exited 0 against an endpoint that reasons despite the control).

- **The report had no release section and called a passed gate inconclusive.**
  The paired evaluation's `Decision: Inconclusive` is what any unpaired task
  gives the sign test; the release decides on the tasks both arms counted when
  the larger of the unpaired task and attempt shares is within
  `max_unpaired_share`, which misled a reader of the third run (target gate
  `improved` beside 29 of 162 tasks unpaired). `evaluation.paired` takes the
  bound (`knowledge.assessment@1` passes it from `max_unpaired_share`; the
  evaluation's own decision is unchanged, and the stage is implementation 6) and its
  report says whether the shares are within it. The release stage now writes
  a `report.md` that the run's report carries as its `Release` section: per
  candidate every gate with its decision and its reason, which `release.json`
  keeps beside the gate (`gate_reasons`). Red:
  `eval::report::tests::the_report_says_whether_the_unpaired_shares_are_within_the_releases_bound`
  (the shares are not in the report),
  `release::tests::{a_gate_improved_on_the_tasks_both_arms_counted_says_how_much_was_unpaired_and_against_what,
  a_retention_gate_names_the_margin_and_what_was_lost,
  the_report_lists_each_gate_with_its_decision_and_reason_from_the_record}` (empty
  reasons and report) and `document_template::the_run_report_has_a_release_section_that_lists_each_gate_with_its_reason`
  (no release section in the run's report).

### Defects the fourth expert review found

Each fix has a spec written first and seen failing on the code before it.

- **A run with no validation records was refused by brain.** The supervised
  stage zeroed `eval_every` for an empty validation file and still sent the
  default `patience` 2; brain refuses that job ("selecting on the monitoring
  loss needs eval_every > 0"). The trainer now asks for no patience then and
  puts the reason in the stage report's `curve.monitoring_skipped`. The scripted
  training service refuses the same job as brain does, and evaluates the last
  step of a run that selects (brain does, so the final steps can be exported).
  Below `MIN_VALIDATION_FOR_PATIENCE` (20) validation records the run is
  evaluated and its curve kept but never stopped early, and says so in the
  same field. Red: `brain_trainer::a_run_without_validation_records_asks_for_no_patience_and_says_it_skipped_monitoring`
  (HTTP 400 from the scripted service once it refused as brain does),
  `a_handful_of_validation_records_is_watched_but_never_stops_the_run`
  (patience 2 sent over three records), `served_train_monitoring::{a_patience_without_evaluations_is_refused_as_brain_refuses_it,
  a_selecting_fine_tune_evaluates_its_last_step_though_the_spacing_does_not_reach_it}`
  (the job accepted; evaluations at 2, 4, 6 where 2, 4, 6, 7 were expected).
- **Derived arithmetic was admitted wrongly both ways, and for the wrong kinds.**
  "Derived" is now a field of the kind (`derived_number`, set for the standard
  `arithmetic`; it needs the final-number verifier), so a user kind that grades
  a stated number by the final number keeps the grounded admission of a text
  answer. The search lives in `tasks/arithmetic.rs`: operands are the numbers of
  the cited sections and of the question (thousands separators and decimals
  read; a minus is a sign only where it does not follow a letter or a digit; a
  number inside a name such as `UART-2` or `I2C` is none), expressions over up
  to three distinct occurrences (by position) with + - * /, a percentage of two,
  a final unit conversion (1000, 1,000,000, 60, 3600, 24), the reference
  compared at the precision it states (`0.333` is a third), a trivial step
  refused (`a - a`, `a / a`, a product with 1, a sum with 0), and the operation a
  question names (sum or total, difference, product or times, ratio or per,
  percent) required of the expression. The search is bounded by `MAX_OPERANDS`
  (24, the question's numbers first). The arithmetic brief promises what the
  check accepts. Red (the previous algorithm behind the new signature): six of
  seven `arithmetic::tests` failed, among them 943 as a sum of three (found
  unrelated), 80 from two pumps of 40 (found unrelated, the duplicate dropped),
  2022 from `UART-2` (admitted), 940 for a question asking the difference
  (admitted); `task_references::only_a_kind_that_asks_for_a_derived_number_refuses_a_stated_one`
  failed with the user kind refused. `admit.rs` and `kind.rs` were split first
  (`cited.rs`, `builtin_kinds.rs`).
- **Reasoning was detected in whitespace.** `ClosedReasoning` failed a call on a
  reasoning delta of `"\n\n"`; it now reads non-blank text. Red:
  `reasoning::tests::a_server_that_answers_without_reasoning_is_not_touched`
  (two events passed on of four).
- **`calls.jsonl` counted the wait for the endpoint as the request's time.** A
  request now records `queued_ms` (the wait for the endpoint's turn, which the
  call's deadline does not count) beside `elapsed_ms` (from the moment the
  endpoint had it). `TaskProposer::propose_queued` carries it; the sven proposer
  measures the turn. Red: `generation_throughput::a_request_that_waited_for_the_endpoint_records_the_wait_apart_from_its_time`
  (elapsed 633 ms for the request that waited behind a 300 ms one).
- **Sentences were split at decimal points and tables had none.** A sentence
  ends at `.`, `!` or `?` before white space or the end of the text, a
  paragraph's lines are one run, and a list or table line is one thing to ask
  about (`tasks/units.rs`). Red: `source_units::a_sentence_ends_at_a_full_stop_before_white_space_and_a_list_or_table_line_counts_alone`
  (2 for `3.3 V` in one sentence).
- **An oversized section was shown whole.** Sections are cut to `window_bytes`
  as well as to the context room, offsets preserved. Red:
  `source_units::a_section_longer_than_a_window_is_cut_to_the_window`. The
  window-refusal specs, which relied on sections shown whole, state a window
  as large as their sections.
- **`window_bytes` is a parameter of `knowledge.tasks@1` and
  `learning.documents@1`**, and the stale sentence of the documents guide is
  corrected. Red: `document_workflows::the_window_a_request_shows_is_a_parameter_of_the_workflows_that_generate_tasks`.
- **A non-loopback LAN server at the default had no reasoning guard.** The
  guard no longer depends on the control being sent: an OpenAI-compatible server
  on a private network is held to closed reasoning (`RemoteModel::guards_reasoning`).
  Red: `selection::tests::a_server_on_the_local_network_is_held_to_closed_reasoning_at_the_default`.
- **`grades_reference` accepted `NaN` and `inf`**; the reference must be finite.
  Red: `form_verifiers::a_verifier_says_from_the_task_alone_whether_its_reference_can_be_graded`.
- **Replay sizing counted tasks, not records.** Only the base's formally
  verified answers are replay records, so at base pass rate p each replay record
  was drawn about 1/p times as often as a supervised one. The retention anchors
  and the base's answers to them are now stages of `learning.documents@1`
  (`anchor`, `base_anchor`, after the record floor) that `knowledge.assessment@1`
  takes as inputs, so the base answers them once. `task.anchor` takes those
  answers as `baseline` and draws `ceil(target / p)` tasks, `target` being
  `ceil(share / (1 - share) * records)` and `p` the mean of the base's pass rates
  per attempt on the replayed kinds, at most `MAX_REPLAY_TASKS` (2048); a base
  that passes none of them is asked the maximum, and the draw's `report.md`
  says the replay may be empty. The draw keeps its salt and its exclusion of the
  retention anchors. Red: `document_replay::the_replay_draws_tasks_until_the_records_the_share_names_are_expected_at_the_base_pass_rate`
  (8 replay records for a target of 16 over 4 supervised records, the base passing
  half the arithmetic anchors), `a_base_that_passes_none_of_the_replayed_kind_draws_the_bounded_maximum_and_says_so`
  (2 tasks drawn), `document_workflows::the_default_plan_rehearses_anchor_tasks_disjoint_from_the_retention_anchors`.
- **`thinking` "stated" had two definitions.** The factory's connections knew
  whether the setting was written; the orchestrator's configuration held a plain
  switch and stated it only by turning it on. Now there is one: the setting is
  stated when a connection writes it or the run does (`--thinking`, or the
  configuration), whatever its value. `Config::thinking` and
  `RemoteModel::thinking` are `Option<bool>` (`None` is not stated and asks for
  no reasoning), `Connections::with_default_thinking` takes the run's
  `Option<bool>`, and a run's `--thinking` now states the setting of the
  connections that wrote none, so a non-loopback host is sent the control.
  Red: `thinking::a_model_is_asked_not_to_think_unless_the_run_or_its_connection_says_so`
  (`Thinking { on: true, stated: false }` for a run asked to think).

### Defects the fifth expert review found

Each fix has a spec written first and seen failing on the code before it.

- **The derived-number search accepted almost any number.** On a datasheet
  paragraph of 18 operands the review measured 81% of the integers 1..1000
  accepted as derived for "What is the sum of the two?", 88% with no named
  operation and 98% of one-decimal values (any expression containing the named
  operation passed, a question naming none accepted anything, every scale was
  tried, a decimal reference matched to half its last place), and it refused
  correct forms (an average, a percent change, "3 packs of 200 Wh", "how many
  times larger"). The search is deleted. The proposal now carries its working,
  `working`: an expression of `+ - * /` and parentheses over quotes and
  constants (`('40 mA' + '900 mA') / 2`). Admission (`tasks/arithmetic.rs`)
  needs every quote word for word in the cited sections or the question,
  holding one number and cutting none short (`5` is not in `250` or `UART-2`);
  a constant to be a count the question names, 100 for a percentage, or a unit
  factor; no trivial operation and at least two quoted numbers; the last
  operation to be one the question names (a total is a sum or a product, an
  average and "how many times" are quotients, a percentage a product or a
  quotient), a question naming none being refused; and the result to equal the
  reference at the precision the reference states. Numbers in a quote or the
  question are read with both ends of a range (`5V-12V`), exponents (`1e6`),
  scale words (`2 million`) and comma or typographic-space thousands separators
  (a plain space does not group, see the sixth review). A result equal to an incidental number of the sections ("Section 3")
  is no longer a lookup, and no operand is dropped past a bound. The arithmetic
  brief asks for `working` and the schema carries it as one string with no
  description, since the reply schema is part of every request's size. Red
  (`working` accepted and unused, the search deciding):
  `task_references::a_derived_number_is_admitted_only_on_working_that_evaluates_to_it`
  (`["21", "21", "940", "940"]` admitted for `["940"]`: no working, working that
  evaluates to another number, a fabricated quote),
  `an_average_a_percent_change_a_total_of_packs_and_a_times_larger_are_admitted_with_their_working`
  (`["600"]` of four), `a_result_equal_to_an_incidental_number_of_the_sections_is_still_derived`
  (refused as stated), `arithmetic::tests::a_range_keeps_both_ends_and_a_number_is_read_as_written`
  (`[5.0]` for `[5.0, 12.0]`), `task_kinds::the_arithmetic_brief_asks_for_a_computation_and_not_a_lookup`.
  The standard catalogue's request over a 4096-token context was already over
  that context before this change (4124 needed tokens against 4096 in
  `generation_request::every_kind_of_the_standard_catalogue_is_asked_in_a_request_that_fits_a_small_context`
  and two `window_refusals` specs); the arithmetic brief is now the longest of
  the catalogue and adds about 100 tokens to it.
- **The private-network reasoning guard failed every call with a false reason.**
  The guard held a model to closed reasoning on a private network without the
  control having been sent, so its failure blamed a control the server was never
  given. The control is now sent wherever the guard applies (a brain server, and
  an OpenAI-compatible server on this machine or a private network by its
  address), and the guard is `!thinks() && sends_thinking_control()`. The
  failure names `thinking: true` and `thinking: false` on the connection. A host
  of the local network addressed by name is taken to be hosted and is sent the
  control, and held to it, only when the connection or the run states `thinking`;
  the documentation says so. Red:
  `selection::tests::a_server_on_the_local_network_is_held_to_closed_reasoning_at_the_default`
  (guard true, control not sent),
  `an_openai_compatible_server_is_asked_whether_to_reason_only_where_it_is_ours_or_the_caller_says_so`
  (no control to `192.168.1.20`), `reasoning::tests::the_failure_lists_the_connection_settings_that_end_it`.
- **Monitoring was described and modelled as selecting only with a patience.**
  Brain exports the best evaluation whenever `eval_every` is above 0, so the
  report's `monitoring_skipped` text no longer says the last step is exported
  where the run evaluates, and the scripted training service evaluates the last
  step whenever the run evaluates, patience or not. Red:
  `brain_trainer::a_handful_of_validation_records_is_watched_but_never_stops_the_run`
  (text said "exports the last step"),
  `served_train_monitoring::a_fine_tune_that_evaluates_selects_and_takes_its_last_step_without_a_patience`
  (evaluations at 2, 4, 6 where 2, 4, 6, 7 were expected).
- **A base that passes no anchor task drew 2048 replay tasks.** They would be
  the same few answers drawn many times over, and the replay is likely empty.
  The draw is now the target (`ceil(share / (1 - share) * records)`), and its
  report says the replay is likely empty and training unprotected. Red:
  `document_replay::a_base_that_passes_none_of_the_replayed_kind_draws_the_target_and_says_so`
  (1844 tasks for a target of 2).
- **A replay kind the retention anchors hold none of failed only at the replay
  draw.** The anchors draw `arithmetic` and `format` turn about, so one anchor
  holds `arithmetic` only; the plan check of `task.anchor` now refuses a draw
  that names a kind the held-out anchors hold none of. Red:
  `document_replay::a_replay_of_a_kind_the_retention_anchors_hold_none_of_is_refused_at_the_plan`.
- **`knowledge.assessment@1` was changed in place** (parameters removed,
  inputs required). `@1` is restored as it was (it builds and answers the
  retention anchors from a `seed` and a count of `anchors`), and the version that
  takes the anchors and the base's answers to them as inputs is
  `knowledge.assessment@2`, which `learning.documents@1` runs; a spec holds that
  the base's answers are asked with the assessment's `attempts` and
  `deadline_seconds`. Red:
  `document_workflows::the_assessment_that_takes_the_base_answers_to_the_anchors_is_a_new_version`
  (no `@2`).
- **A `window_bytes` below a section's framing cut sections into one-byte
  pieces.** The policy and the plan check of `task.generate` refuse a window
  below `LEAST_WINDOW_BYTES` (256). Red:
  `generation_calls::a_window_too_small_to_show_a_section_is_refused`,
  `document_workflows::a_window_too_small_to_show_a_section_is_refused_when_the_plan_is_made`.
- **An unreadable validation file was treated as empty.** The trainer now fails
  naming the file; an empty file is still the case of no records. Red:
  `brain_trainer::a_validation_file_that_cannot_be_read_fails_the_run_naming_it`.

### Defects the sixth expert review found

Each fix has a spec written first and seen failing on the code before it.

- **A long working aborted the process.** `MAX_DEPTH` bounded parentheses
  only; `a + 2 + 2 + ...` is a left-deep tree and `evaluate` recursed into it
  (a stack overflow at 5 000 terms in debug). A working over 512 bytes is
  refused before it is read and one of more than 16 operations while it is,
  so evaluation's recursion is bounded by the working. Red:
  `arithmetic::tests::a_working_of_twenty_thousand_terms_is_refused_and_does_not_overflow_the_stack`
  (the test process aborted with SIGABRT, stack overflow),
  `a_working_of_more_than_sixteen_operations_is_refused`.
- **NaN was admitted for any reference.** `'1e308' * '1e308' - '1e308' * '1e308'`
  is `inf - inf`, and `NaN > tolerance` is false. A step that is not finite is
  refused, and the comparison to the reference is the negation of "within the
  tolerance". Red: `a_result_that_is_not_finite_is_never_a_reference`.
- **A working quoted only from the question was admitted.** At least one quote
  must occur in the cited sections. Red:
  `a_working_quoted_only_from_the_question_is_no_derivation_from_the_sections`.
- **Units were never compared** (`'40 mA' + '2 A'` was 42). A sum or
  difference takes the second quote in the first's unit (`mA` and `A`, with
  the SI prefixes of a known base unit, scaled: 2040 mA) and refuses quotes of
  different bases; a product or quotient may relate any. Units of other text
  (`EUR`) are compared as written without case; a quote with no unit text and
  one with is a mismatch. Red: `a_sum_or_difference_is_over_quotes_of_one_unit_scaled_to_the_first`.
- **The brief's own example failed on its constant.** `('40 mA' + '900 mA') / 2`
  for an average: a divisor equal to the number of quotes of the dividend is
  allowed where the question asks for an average, and the brief says so with
  the unit and the section rules (the factory's teacher is sent the brief, and
  advice only after earlier refusals; see the seventh review). Red: `an_average_may_divide_by_the_number_of_quotes_it_sums`.
- **Operation words matched incidentally and their union was accepted.** "At
  all times ... per load" asked for a product, "more than 1 A ... average" for a
  difference. Words count only in the last sentence that asks (a sentence with
  what, how, which, calculate and the like), the scene words `times`,
  `more than` and `less than` are no longer words, and the one nearest the
  head of that sentence gives the last operation. Red:
  `operation_words_outside_the_interrogative_clause_name_nothing`,
  `of_several_operation_words_the_one_nearest_the_head_gives_the_last_operation`.
- **Number reading.** A comma before one or two digits is a decimal comma
  (`1,5 EUR` is 1.5; `1,200` is still a thousand); a plain space separates
  columns and never groups (`12 100 mA` is 12 and 100), only the thin, narrow
  no-break and no-break spaces do (`1\u202f000\u202f000`); a reference `0.` is
  held to the unit, not to 0.5. Red: `numbers_are_read_as_a_table_writes_them`
  (`[1.0, 5.0]` for `[1.5]`), `a_reference_that_states_no_decimals_is_held_to_the_unit`.
  `tasks/arithmetic.rs` is split into `arithmetic/numbers.rs` and
  `arithmetic/parse.rs` with its specs in `arithmetic/tests.rs`.
- **The replay report misstated the base's pass rate.** It printed a rate
  where a count belongs ("passed 0.5 of 96"); it now prints passed and decided
  counts. Red: `document_replay::the_replay_draws_tasks_until_the_records_the_share_names_are_expected_at_the_base_pass_rate`.
- **A branch of the scripted trainer was unreachable and its comment stale.**
  The last step of a run that evaluates is always evaluated (brain arms its
  selection whenever `eval_every` is above 0), so only a job of no steps takes
  no evaluation; that is now the explicit condition. Behaviour is unchanged,
  so no spec could fail first.
- **`knowledge.assessment@1` and `@2` were 90-line near-copies.** `@1` is now
  its two anchor stages and a `recipe` stage over `@2`, with the interface and
  outputs it had; its expanded plan is held equal to the plan of its former text
  (kept as a fixture). Red:
  `document_workflows::the_assessment_that_builds_its_anchors_is_those_stages_and_the_one_that_takes_them`.
- **Weak specs.** The spec of the base's and the candidate's attempts and
  deadline compared two absent keys; it asserts the parameters each stage
  states. The selection spec asserted the guard equal to the implementation's
  formula; it holds concrete cases only. The arithmetic brief spec holds the
  brief to every rule of the working: the operation named, two or more quotes
  of one number each word for word, one at least from the sections, one unit
  in a sum, a named count (an average's the number of quotes), 100 for a
  percentage, the last operation the question's.
- **`--thinking` was documented two ways.** The run flag is copied into every
  remote connection's `thinking`, so a hosted OpenAI-compatible server is sent
  the control when the connection states `thinking` or the run is given the
  flag; the manual's configuration page said the flag did not count. The
  manual, the help, the command reference and the failure text now agree. No
  code changed, so no spec could fail first.
- Nits: a stale doc comment on `derived_number`, uneven wrapping in the standard
  catalogue, and the ledger's format retention is 0.8125 as the report prints it.

### Defects the seventh review found

- **Every arithmetic question the brief asks for was refused.** The brief ends
  each question "Work it out, then end your reply with 'The answer is' and the
  number", and `work` counted as an interrogative, so that ending was the
  asking clause and named no operation (the same for "Give the answer in mA.").
  The asking clause is now the last sentence ending in `?`, or, where none
  does, the last that names an operation; a sentence that says how to write the
  answer ("Work it out", "Round to ...", "Give/State/Report the answer ...") is
  never the clause. The clause alone gives the operation and the 100 of a
  percentage; `%` is a word of its own (`20%`); "how many amperes more", "how
  much larger" name a difference, "how many times larger" a quotient. Red: the
  five `task_references` agent specs and
  `an_instruction_on_how_to_answer_never_asks_and_a_question_before_it_does`,
  `a_question_is_read_for_its_operation_however_it_words_a_difference_or_a_percentage`.
- **Repair advice never reached the factory's teacher.** `task.generate`
  passed no refusals, so the rules moved into the advice were never sent
  (the pipelines tier sends it after three refusals). The arithmetic brief
  states the section, unit and average rules again, with its wording trimmed to
  stay inside the 4096-token request bound and the `NotDerived` advice
  shortened (its room is reserved in every request), and `task.generate` now
  carries each kind's refusals from the earlier windows of a document into the
  next request's `avoid`. Red:
  `the_arithmetic_brief_asks_for_a_computation_and_not_a_lookup`,
  `window_refusals::a_window_is_sent_the_advice_for_what_its_kind_was_refused_in_an_earlier_window`.
- **Units were not carried through products and quotients.** `'3 sensors' *
  '40 mA' + '2 A'` and `'3' * '40 mA' + '2 A'` were admitted at 122 (2120 mA),
  `'2 A' / '40 mA'` at 0.05 (50) and `'40 mA' / '2 A' * 100` at 2000 (2). A
  unit is now units to a power and a scale through every node: a count or a
  label (`sensors`) beside a known unit scales it and drops out, a quotient of
  one base at two scales is the pure number, and a sum or difference needs the
  same powers after scaling; the `Derived` shortcut is gone. Red:
  `a_product_or_quotient_carries_the_unit_of_what_it_scales`,
  `a_quotient_of_one_unit_at_two_scales_is_a_pure_number`.
- **A unit was everything beside the number.** It is the word after the number
  (or the symbol attached before it), case kept: `'max 5 mW' + 'max 5 MW'` is
  5000000005 mW, not 10, `'draw 40 mA' + '2 A'` is no longer refused, and a
  quote may not begin or end inside a word of the source (`'40 m'` in `40 mA`).
  Red: `a_unit_is_the_word_beside_the_number_and_is_compared_with_its_case`.
- **An average divided any dividend.** The divisor is the number of quotes of a
  pure sum only. Red: `an_average_divides_by_the_quotes_of_a_pure_sum_only`.
- **Number reading.** A comma before one or two digits is a decimal unless it
  is in a list of integers (`Pins 1,2 and 10,11`, `40,50,60`); `1,500` is 1500;
  a dot is always a decimal point (`1.500` is 1.5; European thousands dots are
  not read); a reference may write `3,0`. Red:
  `a_comma_between_digits_is_a_decimal_only_before_one_or_two_digits_outside_a_list`,
  `a_reference_may_write_its_decimals_with_a_comma`.
- **Mutations survived.** Specs now hold the nesting limit of six levels
  (`a_working_nests_six_levels_of_parentheses_and_no_more`), the count beside a
  quantity in a sum, and unit comparison with case. The negated `close` of the
  result check is gone.
- **A timing spec was load-dependent.** `a_request_that_waited_for_the_endpoint_records_the_wait_apart_from_its_time`
  held its slot 300 ms and asserted upper bounds a loaded machine broke; it
  holds 600 ms and asserts the wait at least half of it and a request's own
  time between the hold and twice the hold less a tenth, which merging the
  wait into it exceeds. It holds a stall margin of 540 ms; a request the
  machine delays by more fails it.

### Defects the eighth review found

Each fix has a spec written first and seen failing on the code before it.

- **The arithmetic gate kept finding unit and number edge cases.** Seven rounds
  of them, in a gate whose wrong admission is a wrong training label, so the
  gate is now conservative and the unit algebra (scale tables, prefix
  conversion, "a label beside a known unit is a count", unit factors as
  constants) is gone. A quote's unit is the token beside its number where the
  quote occurs in the source, case kept, compound tokens whole (`mA·h`, `m/s`,
  `V/m`, `m2`). A sum or difference needs the identical token on every operand
  or none (`40 mA` and `2 A` are refused, with advice to quote both in one
  unit); a product or quotient has a unit only as a count times one united
  operand, a united operand over a count, or a quotient of identical tokens;
  a unit the asking clause names must equal the result's; a ratio, "how many
  times" and a percentage are unitless, and a percentage is asked only as "a as
  a percent of b" or "percent change from a to b". The trivial-step check is on
  the evaluated values (`1 kΩ * 5 mA` is a product). The asking clause is the
  last sentence ending in `?` (no split at `typ.`, `max.`, `e.g.` or a decimal
  point), instructions on how to answer are never it, and a question that asks
  nothing is refused. Red against the code before: twelve specs in
  `unit_tests`, `question_tests` and `tests` of `tasks::arithmetic`
  (`a_sum_or_difference_needs_the_identical_unit_token_and_converts_nothing`,
  `a_unit_token_is_kept_whole_with_its_digits_and_its_compound_marks`,
  `a_quotes_unit_is_read_where_it_occurs_in_the_source_not_in_the_quote`,
  `a_bare_number_does_not_join_a_united_one_in_a_sum`,
  `a_product_or_quotient_has_a_unit_only_where_a_rule_gives_one`,
  `a_step_is_trivial_by_the_values_it_evaluates_not_by_the_units_beside_them`,
  `no_constant_is_a_unit_factor_unless_the_question_names_it`,
  `a_question_that_asks_nothing_is_refused`,
  `a_dot_after_an_abbreviation_or_inside_a_number_does_not_end_the_sentence`,
  `a_percentage_is_asked_as_a_percent_of_another_or_as_a_change_between_two`,
  `a_unit_the_clause_asks_the_answer_in_is_the_unit_of_the_result`, and the
  instruction spec ending in `?`). The two mutations the review found alive
  (the `instructs` filter, the first against the last `?`) are killed by
  `an_instruction_on_how_to_answer_is_never_the_clause_even_when_it_ends_in_a_question_mark`
  and `the_asking_clause_is_the_last_sentence_ending_in_a_question_mark`; each
  fails with its mutation applied.
- **The grader read numbers differently from the gate.** `FinalNumberVerifier`
  dropped every comma (`3,5` was 35) and a reference `3,0` was ungradable
  while admission accepted it. One reader in `splinter-core` serves both: a dot
  is a decimal point, a comma before exactly three digits groups thousands
  unless a bare `0` precedes it (`0,125` is 0.125), a comma before one or two
  digits is a decimal outside a list of integers (`between 1,5 and 2,5 V` is two
  decimals, `pins 1,2` two pins). Red:
  `numbers_are_read_as_a_table_writes_them` and
  `a_decimal_comma_is_read_in_a_reference_and_in_an_answer` (eval), and the
  admission-level `a_reference_with_a_decimal_comma_is_admitted_and_graded_as_that_number`
  (agent).
- **The looping-mutant test passed without the budget.** It raised only the wall
  time, so the kernel's 5 CPU-second limit killed the mutant and the test passed
  with the `timeout` wrapper removed. It now sets the CPU time to the sandbox
  limit too and fails with the wrapper disabled (a 135 s run against a 20 s
  limit).
- **`task.mutate` ran a project's tests under a script's limits.** It built its
  generator with the defaults (1 GiB of address space, 10 s, 5 CPU-seconds),
  which break a cargo link; the workspace limits (and the test rig's copy of
  them) are now one definition in `splinter-sandbox`, used by the orchestrator,
  `task.mutate` and the cargo rig. Red:
  `the_tests_of_a_repository_run_under_the_limits_a_workspace_has_in_production`
  (a baseline refused as red).
- **The cause of the load-dependent workspace tests, measured.** The cargo
  fixture rig ran its builds under the script defaults; a cold link starts a
  thread per core, each reserving address space, so under 1 GiB per process a
  busy machine failed the link (`Resource temporarily unavailable`) and the
  suite reported no tests (`refused {BrokenBuild: 6}`). Fixed by running the rig
  under the workspace limits; the looping-mutant test's whole-run bound is now
  the sandbox limit (five minutes) a looping mutant would spend alone. Both
  tests pass at `--test-threads=4` after the fix; the 13 s and 95 s timings in
  the removed entry were not repeated under load.

### Defects the ninth review found

Wrong labels the arithmetic gate admitted, and normal questions it refused. Each
fix has a spec written first and seen failing on the code before it (red lines
below), except where noted.

- **A unit written elsewhere than beside the number made the quote unitless.**
  `| Sleep current | 2 | 5 | µA |`, `Sleep current (µA): 2.` and `40 typ` were
  pure numbers, so `'2' + '40'` and `'40' / '2'` (true ratio 20000) were
  admitted. A number with no unit token beside it now has no known unit in a
  table row, after a bracket or a colon, or in a sentence with a unit elsewhere;
  it is unitless only in plain prose with no unit in its sentence, and a
  qualifier (`typ`, `max`, `min`, `nom`) is no unit. Red:
  `a_number_in_a_table_row_without_its_unit_beside_it_has_no_known_unit`.
- **A quote after a dash the reader takes no sign from** (`5-12 V`, an en dash
  or an em dash between numbers) is refused. Red: `a_dash_before_a_number_that_is_no_sign_makes_it_no_quote`.
- **An en dash or figure dash was no minus** (`-40 °C` with an en dash read as 40). Red:
  `an_en_dash_or_a_figure_dash_is_a_minus_where_a_hyphen_is` (core).
- **A percentage, a ratio and a comparison constrained nothing.** The working
  must now be `x / y * 100` for "x as a percent of y", `(b - a) / a * 100` for
  "percent change from a to b", `b / a` for "how many times larger is b than a",
  `a / b` for "the ratio of a to b", and `larger - smaller`, positive, for "how
  many more is b than a", with each quote read as the operand whose
  distinguishing words describe it in the source (the clause before or after the
  number, so a table row, `40 mA when idle` and `The idle draw is 40 mA` all
  read). Red: six specs in `order_tests`.
- **A reference written with an exponent was held to the decimals of its
  mantissa** (`1.0e-6` admitted 0.0444). Such a reference, and one with a scale
  word, is refused. Red:
  `a_reference_written_with_an_exponent_or_a_scale_word_is_refused`.
- **A single letter before a dot never ended a sentence**, so `a total budget of
  2 A. What is the difference ...?` named "total". After a number it is a unit
  and ends the sentence; after none it is an initial. The rule had no spec.
  Red: `a_single_letter_after_a_number_is_a_unit_and_its_dot_ends_the_sentence`.
- **Any word after "in" was taken as the asked unit** ("in spring", "in idle",
  "in current", "in milliamps" were refused with advice to quote in that
  "unit"). A word is an asked unit only where the text writes it beside a number
  or it is a standard symbol; a unit alone in brackets (`draw (A)?`) is read.
  Red: three specs in `question_tests`.
- **Reference and grader readers.** `+5`, `.5` and `5.` were gradable as plain
  floats and were not after the shared reader; they are read again. `1e3` is
  1000 and `3 thousand` is 3000 (documented and specified); a label before a
  hyphenated number (`A-4`) reads no number. The walk around each comma of a
  list of integers was quadratic (26 KB of `1,2,...` took 2.4 s); it is bounded
  per comma. Red: `a_long_list_of_integers_is_read_in_linear_time`,
  `a_reference_may_carry_a_plus_sign_a_bare_point_or_a_trailing_point` (core) and
  the eval spec on the same references.
- **Mutants the review found alive** (unit equality in the trivial-step test, a
  quote cutting a word short on either side, the trailing-slash trim) are killed
  by specs in `context_tests`; each fails with its mutation applied. A unitless
  result with an asked unit was already refused; its spec is a guard, not a red
  line.
- **Limits.** The operand order reads the words of the source around a number,
  so a question that names its operands by words the source does not use is
  refused, as is a source that describes numbers by both clauses; a ratio or
  "how many times" that names no order (`the ratio of the two draws`) is held to
  its units only.
- **Documented limits of the conservative heuristic** (refused or read as a
  count, not defects to fix): a cell alone on its line is read as a pure count;
  a unit named only in a previous sentence is not the unit of a number; a
  part-of-whole percentage is refused; "the X of A than the X of B" is refused by
  the "of" cut; "how many more ... at full load than when idle" is refused;
  numbered operands (`channel 1` / `channel 2`) are mostly refused; a percent
  change whose decimals are stated in the question is refused; a name and a number joined by a dash
  without spaces (`Idle-40 mA`) read as one name; "in spring" is refused when the source writes
  "2020 spring"; two "how many" in one clause check the order of the first only.

## The two paths every change is held to

- **GPU-free smoke (minutes, in `make test`).** The factory tests on scripted
  models and the scripted trainer, the template run, and the binary-level
  test against the scripted endpoint. Deterministic: scripted replies, stated
  seeds, a fixture corpus with known facts, an exact and a near duplicate, a
  planted credential and a forbidden document.
- **Real path (`make test/e2e/documents`).** One command against real
  services, as DL-8 states; its numbers are the only learning claim.

## Dropped or deferred, and why

| Proposal | Decision | Reason |
|---|---|---|
| New artifact kinds | dropped | decided against in the universal-factory ledger; a collection with a schema carries each |
| `dataset.mix`, `dataset.audit`, `task.qualify`, `answer.verify`, `answer.refine`, `source.group`, `source.select`, `source.deduplicate` as operations | dropped | each is a parameter or a part of an operation above, or exists (`replay`, the dataset waterfall, admission inside `task.generate`, verifiers inside `answer.collect`, families inside `source.prepare`) |
| Reference reuse without a teacher call | deferred | an experience with no rollout is a new provenance class of the immutable vocabulary; the saving is one batched call per task |
| Component-level verdicts and partial-success projections | deferred | a verdict is pass, fail or abstain throughout `splinter-core` and every view; no code verifier produces components |
| Cross-document synthesis beyond `combine` within a document | deferred | needs retrieval over the corpus at generation time; `knowledge.query` (BM25) is the starting point |
| Online RL on document tasks | deferred | D5 keeps closed-book items out of the workspace protocol; it needs an in-process implementation of the online `RolloutExecutor` seam for closed-book tasks. The offline policy-gradient round covers eligible RLVR |
| Raw-text full-weight pretraining | deferred | brain's `pretrain` job trains every weight; reaching it from `model.train` is a second method beside `lora` and belongs with the api-only-brain work |
| CSV, Parquet, PDF, EPUB, OCR formats; include and exclude patterns | deferred | each needs a new dependency to be evaluated; a manifest or a directory selects documents meanwhile |
| Parquet and Hub layouts of exports | deferred | publishing is the distribution ledger's; JSON Lines is read by the common loaders |
| Budgets in tokens and currency reported by `plan` | deferred | token usage is recorded per attempt from DL-4; an estimate before the run needs a tokenizer the controller does not hold |
| Study arms (base, CPT, SFT, CPT+SFT, with RLVR) | deferred to after DL-8 | `splinter.study/v1` over `learning.documents@1`'s boolean parameters needs no code once bindings reach `study` |
| Learning which generation strategies help | deferred | needs DL-8's per-kind yield and gain first |

## Open

- Not verified on a real run: the eighth review's arithmetic gate rules (exact
  unit tokens, the asked unit, the asking clause as the last sentence ending in
  `?`, the percentage shapes) were made against scripted proposals. A gate this
  strict may refuse most of what a model writes; the next run's `calls.jsonl`
  shows how many arithmetic proposals are refused for each reason, and whether
  the brief's new wording (the unit of the answer, quotes in one unit) moves it.
- Not verified on a real run: the sixth review's admission rules (units, the
  interrogative clause, an average's divisor, decimal commas) were made against
  scripted proposals; the next run's `calls.jsonl` shows how many arithmetic
  proposals are refused for each reason.
- Not verified on a real run: the fifth review's fixes were made against scripted
  models. The next run's `calls.jsonl` shows how many arithmetic proposals carry
  a `working` that evaluates and how many are refused as not derived, and whether
  the teacher quotes one number at a time.
- Not verified on a real run: the fourth review's fixes were made against scripted
  models. The next run's `calls.jsonl` shows whether `queued_ms` and `elapsed_ms`
  now separate a slow request from one that waited, and its training report
  whether `monitoring_skipped` is empty.
- Not verified on a real run: the third run's defects were fixed against
  scripted models; the next local run answers whether the unpaired share falls,
  the arithmetic records stop being lookups and a document is generated in
  well under the earlier four minutes (`calls.jsonl` holds the times to read).
- Not verified: that the replay holds retention on a real run (the first run
  lost 0.92 to 0.56 before it existed), and whether a judge at pass precision
  above `min_precision` makes the exam decide; the next local run answers both.
- Not verified on a real run: that one epoch with the best evaluation exported
  and a replay sized by its share hold retention (the third run lost 0.891 to
  0.578); the scripted training service models the selection, brain's own job
  was not run, and `training.json` of the next run states `selection` and the
  evaluations taken.
- Not verified: raw-text records trained by a real brain server (the scripted
  service and brain's own toy-model jobs read them; no card was used). The
  calibrated cut was run against a trainer that counts bytes, not a
  tokenizer.
- Not verified: the upper bound of a stage's `concurrency`; how brain
  treats a continued adapter of another rank; how a teacher's solve of a
  dialogue kind should be framed (it is shown the instruction as any other
  task's).
- A role that only a stage a `when:` leaves out uses is still bound, so the
  `judge` of the document workflows has to be given at the command line even
  when no task needs it.
- `overlap_groups` holds every text in memory; a corpus larger than memory
  needs an index. Measure on DL-8's larger corpus before deciding.
- A judge calibrated on answers code can grade is then trusted on kinds code
  cannot grade. That is an assumption the calibration does not test;
  `splinter judge calibrate` with labels a person wrote remains the stronger
  measurement and its file is accepted as the `calibration` input.
