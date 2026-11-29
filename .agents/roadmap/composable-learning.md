<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Composable learning: recipe repositories a developer writes by hand

Scope: the user-facing abstraction hierarchy of Splinter (parameterised workflows and their standard library, agent and machine profiles, canonical task and environment contracts, the operator SDK, lineages and studies), measured by how small and self-contained a recipe repository for a new executable environment becomes; the continuous-learning materials repository is migrated onto it as the first consumer.

## Problem

Splinter's internals are tiered (`architecture.toml`); its user-facing model is
flat. A recipe repository programs the stage engine instruction by instruction,
so the materials repository's Vim experiment (revision `b6ef00a`) needs:

| Measured at `b6ef00a` | Count |
|---|---|
| recipe files / lines | 28 / 8,495 |
| arm recipes that are a verbatim copy of the material run plus 1-3 changed lines | 18 |
| lines of `vim-manual-loop-g3.yaml` (generations 1-3 unrolled by hand, ids suffixed `-g2`, `-g3`) | 795 |
| operators / operator modules / lines of artifact-protocol plumbing in them | 7 / 2 / ~350 |
| prompts that are another prompt plus one paragraph | 2 (`author-steps-b.md`, `-c.md`) |
| stages repeating one agent's argv, files, system prompt and budget | 4 per arm |
| task layout code a domain writes (`harbor_task.py`) | 121 lines |

Root causes in Splinter: a subrecipe took no parameters and bound model roles
only by name, so an arm or a generation could not be "the workflow with these
values"; a stage's identity included its name, so reuse across recipes needed
byte-identical stage ids; no agent profile, no task manifest a person writes,
no operator SDK; generations and arms have no representation.

## Layers

Each layer compiles into the one below; a recipe may use any layer directly.

| Level | Concept | Written as |
|---|---|---|
| 5 | an experiment: learn this environment from this source | a recipe whose stages are standard workflows |
| 4 | a learning strategy: SFT arm, continual generations, study of arms | `std:` workflows, `splinter.study/v1` |
| 3 | a method: verified authoring, oracle-gated experience | `std:` workflows |
| 2 | an operation: `attempt.collect`, `model.train`, an external operator | a stage |
| 1 | execution: sandboxed agent, training job | adapters, worker |
| 0 | content-addressed products | the store |

Rules: one recipe language (no separate experiment schema); composition, never
inheritance or deep merge; a parameter is substituted only as a whole value;
every effective value is visible in `splinter plan --expanded`; workflows are
versioned; Splinter owns no domain knowledge (Vim, Lua, Zephyr are repositories).

## Decisions

- **D1. Identity is content, not name.** A stage's identity drops its name
  (`splinter.stage/3`); two stages that compute the same thing share one
  product, whatever their ids. No compatibility with runs of earlier builds.
- **D2. The materials repository is migrated in place.** The paper pins
  `b6ef00a`; later commits may change everything.
- **D3. One recipe language.** "Experiment" is a role a recipe plays; a
  separate frontend is reconsidered only after CL8.
- **D4. No backward compatibility** for recipes, operators or run stores.

## Increments

| Id | What | Acceptance | Status |
|---|---|---|---|
| CL0 | `splinter plan --expanded`; expanded plans of every materials recipe at `b6ef00a` as the equivalence oracle | 26 of 28 recipes expand (the two later loop generations need finished champion runs) | done |
| CL1 | parameterised subrecipes: typed `params:` with defaults, `$params.NAME` as a whole value in `with:` and in input bindings (null leaves the key out), `with: { recipe, params, models, agents }`, inputs without a path bound by the caller, `when:` on a stage | arms collapse to one material workflow plus one arm workflow; expanded plans equal the baseline but for id prefixes | done (`graph/workflow.rs`); accepted by the materials migration: every transfer cell, both calibration cells and the loop compile to the baseline's stages, parameters and bindings |
| CL2 | `std:` workflow library shipped with Splinter, versioned (`std:NAME@N`), listed and printed by `splinter workflows`; a workflow leaves roles, profiles and input paths to its caller (`~`) | a recipe uses a standard workflow with no file of its own; every standard workflow compiles against the built-in operations (test) | done: `crates/factory/stdlib/` (`experience.student-teacher@1`, `learning.sft@1`, `assessment.retention@1`), `stdlib.rs` |
| CL3 | D1: name-free stage identity; one product, several views | two stages of the same computation under other ids share one product; forks need no id agreement | done: `splinter.stage/3` has no `name`, and inputs are named by the port they are bound to (`dataset#0`), never by the upstream key, so renaming a stage or a recipe input reuses it and everything downstream (test: a renamed run computes nothing; a release recomputed after renaming a training stage names the new key). Products keep the key they were made under as a record (a trial's `pass`, a dataset's `name`, an adapter's tag, unique by its identity digest); nothing looks a product up by it: the release takes each candidate's key from the plan, not the evaluation product. Identical stages in one run merge, the second waiting for the first |
| CL4 | agent profiles: `agents:` bundles of how an agent works, taken by a stage with `profile:`, bound into workflows like roles (CL4a); typed sampling and reasoning translated by the agent adapter instead of sven argv (CL4b); scheduling concurrency in the machine profile (CL4c) | no stage of a migrated recipe repeats an agent's settings (CL4a); no recipe names a sven flag (CL4b) or a concurrency (CL4c) | CL4a done (`b637baee`); CL4c done (`d13296b7`, `23d20c4c`; materials `cf949fe`: no recipe states a concurrency, the run script's machine file does, every cell and the loop still equivalent). CL4b sampling done (`d4ff5783`): `sampling: { temperature, top_p, top_k }` translated to sven's flags after `args`, other agents refuse it (`sampling.rs`). CL4b reasoning and the turn cap done: `thinking` and a budget's `turns` are made into one sven configuration (the profile's own `--config` file layered under `model.enable_thinking` and `agent.max_tool_rounds`), published as `agent/sven-DIGEST.yaml` and pinned like the profile's files (`agent_config.rs`); a setting stated in both is refused. Online rollouts keep their budget as a judgement only |
| CL5 | canonical task manifest (`splinter.task/v1`: instruction, initial files, expected files or a command verifier, solution, family, metadata, limits; YAML or JSON) compiled by `tasks.pin` into the Harbor task the worker runs; the environment file names the image (Dockerfile, context, workspace) and the tools (MCP servers) | a task written by hand in one file runs; `harbor_task.py` deleted | done (`task_manifest.rs`, `8cf799e3`, `a2ead3b4`); materials `9d2a0c7` deleted `harbor_task.py`, `environment.toml` and the grading library. Checked: a Vim manifest an operator wrote was pinned by `splinter run`, its compiled reference passed its compiled verifier, the untouched workspace failed it. Not checked: a live attempt through the worker's sandbox (no model servers here) |
| CL6 | Python operator SDK owning request, items, products, exit codes; operator files with defaults | the materials operators keep only domain logic | done: `splinter_operator` (standard library only) written beside every request and named on `PYTHONPATH`, its digest in every operator's identity (`b1fa2d39`); `splinter operator-sdk` for tests outside Splinter (`b7a515e7`); operator files default revision, parameters and reproducibility (`f1104339`). Materials `12fe045`: the operators are request wiring over Vim functions (348 to 191 lines), checked by `splinter run` of `vim.manual.tasks` in the sandbox |
| CL7 | standard authoring workflows with domain hooks; `task.generate`, `environment.build` and agent+operator chains reconciled onto one contract | a domain with files for state needs no orchestration operator | outcome-first done for any file environment with no domain code (`practice.reproduce\|describe\|final`, `std:practice.outcome-first@1`, standard schemas and prompts as `std:PATH`; `9a2fe289`). Forward done: `practice.propose`, `std:practice.forward@1` (proposed whole, kept when the teacher solved them; `tasks.select keep_mastered`). Reconciliation decided (D5): one contract for workspace tasks, in two forms - the manifest a person writes and the Harbor folder it compiles to, which every pin accepts; `environment.build` already emits that compiled form (its plugin verifiers are commands a manifest's `verify.command` would only re-wrap), so it stays. `task.generate` makes tasks of another protocol (closed-book answers graded in process by `answer.collect`, no workspace and no sandbox image), which a workspace manifest would misrepresent; it keeps its item contract. The paper's Vim pipelines keep their operators: they are the method the paper reports (Vim-specific shape checks, references replayed from the tool calls) |
| CL8 | studies: `splinter.study/v1` matrices of a recipe's parameters plus per-cell parameters, each cell the recipe with its values, run as forks of the cells before it (CL8a: `study.rs`, `splinter study plan\|run`); generations in one run: `champion:.#STAGE` and `std:learning.generation@1` (CL8b) | 21 arm recipes one recipe and one study (CL8a); g1-g3 one recipe (CL8b) | done (materials `2fd5f62`) |
| CL12 | curriculum: `tasks.select` keeps the tasks whose pass rate lies in a band, by the Beta-posterior learning signal the online frontier uses, capped per family and in all, each decision recorded; `std:curriculum.frontier@1` probes, selects and pins | a recipe trains only on what its model can just learn, with no domain code | done (`e6a495a6`) |
| CL9 | unbounded lineages under a controller with enforced stop rules | a loop with no fixed end is one file; it stops on its rule | done: `splinter.lineage/v1` (`lineage.rs`), `splinter loop plan\|run`; seeds a stated base plus `seed_step` per generation (the paper's pattern); stop on `generations` or `unpromoted`. Test: two added generations run as forks on the fake services and stop by `unpromoted`; the paper's loop continued to generation 5 validates (106 stages). Compute bound: `stop.hours`, the wall-clock the controller measured running generations (test: three 50-minute generations cross two hours). GPU-hours done: brain's job status carries each job's account (brain `6e7cda7e`), the served trainer delivers it beside the adapter, every candidate records `device_seconds` (devices times running time, the wait for a card left out), and `stop.gpu_hours` ends a lineage on the sum (tests: a delivered account, a generation's device time read from its run, a lineage stopping on device-hours). It is the only multi-generation driver: the earlier `generation` and `campaign` commands were removed before this work (`d631cd0f`, `803fa47c`; `engineering-cleanup.md` SC-5 corrected) |
| CL10 | examination contracts without the learner reaching the examiner's data or keys | examiner isolation test | decided: the canonical examiner is Splinter's authority protocol (a protected plan names an examiner operator or command; its sealed tasks, keys and servers are its machine's grants; a verdict counts only signed under the plan's public key and about this candidate), and a domain's examiner is a program that implements it. `std:assessment.independent@1` asks for it from a recipe; checked end to end with a signed verdict in `external::an_examiner_operator_examines_a_candidate_and_its_verdict_is_verified`. The materials repository's Lua examiner is such an operator (materials `52814b0`: `exam.sealed`, the examiner machine's exam, private directory and servers its grant; `sealed: true` in its predict recipe), tested as Splinter runs it against a stand-in server. It found that a direct-completion verdict (`bench.examination/2` and the paper's `materials.examination/2`) carries no `verdict` field: the gate now yields the examiner's own outcome per protocol (`step_holds`, else `verdict`), where every real examination had read as inconclusive; a fixture signed by the materials code verifies here |
| CL11 | generality: new domains on the same layers | each repository: environment, prompts, exams, domain code only | template `learning` (`95a22210`), a shell text-tools domain with no program; the materials repository's Lua prediction domain (materials `92f2269`): its only code the generator operator `predict.tasks` (self-contained manifests with an inline check), `recipes/predict/learn.yaml` otherwise standard workflows (curriculum, experience, SFT). Checked under Splinter: the oracle passed every drawn exam task in its sandbox, an agent that did nothing failed every one, a fork reused every earlier stage. Zephyr on vemu: the repository `applications/zephyr-learning` (`c04b0a3`..`28f3a52`): six task manifests (a broken Zephyr 4.4 application, the line its firmware prints, the reference fix), a `firmware` tool built for qemu_cortex_m3 and run on vemu's Cortex-M3 board, `recipes/check.yaml` and `recipes/learn.yaml` on std workflows; its only code the tool. Its toolchains (the Zephyr tree with modules, the SDK, vemu) are machine mounts (`0635c45f`). Checked under Splinter with the Harbor worker in the confined sandbox: every reference fix passed (6 of 6), every untouched application failed, graded (0 of 4). Bringing it up found two Splinter defects (`52fb01ec`, `036a6027`: an image tool lost its executable bit and the image cache ignored modes) and that host-built tools need the machine's loader in the sandbox. |

## Open designs

- **D5, decided: two task protocols, one compiled form each.** Workspace tasks are manifests or the Harbor folders they compile
  to; generated ones may emit either. Closed-book items are answered and graded in process and are not workspace tasks.

- **CL9 (done; kept for its rationale), unbounded lineages.** A `splinter.lineage/v1` file names the first generation's
  recipe, the generation workflow with its per-generation inputs (every earlier
  generation's dataset as replay, the previous release as champion) and the retention and
  promotion every generation adds; a controller extends the recipe one generation at a
  time (the text `recipes/vim-manual/loop.yaml` holds for three), runs it as a fork of the
  previous generation's run, and stops on `generations`, on `unpromoted: K` (no promotion
  in the last K releases) or on a compute bound read from the stage records. Open
  question before code: how a generation's seeds are derived (named per generation in the
  file, or a recorded function of a base seed and the generation number).
- **CL10 (decided; see the row), examination.** The materials examiner (`materials/examination/`) and the
  factory's `authority: { operator }` both examine a candidate; first decide which is
  canonical, then extract its contracts (candidate, verdict, plan) into a package the
  learner reaches only through published artifacts, its keys and sealed exams never in
  the learner's grants.

## Live checks (CPU, a served Qwen3-0.6B)

A live run of the `learning` template's tasks against brain serving Qwen3-0.6B on this machine's CPU, sven in the
worker's proot sandbox on the pinned Debian image, found two defects that every test with fakes had passed:
the worker's `pidfd_open` raced a command asyncio had already reaped (every attempt failed as an infrastructure
fault; fixed `0e8bc514`), and a task manifest with no initial files compiled to a Dockerfile copying an empty
workspace that pinning does not keep (fixed `2385428c`). The documented YAML form of a command verifier never
parsed (an externally tagged enum; fixed `05166c9c`).

With both fixed, every task built its image and six sven attempts ran in their sandboxes, and the run surfaced a
third defect: Ctrl-C or SIGTERM on `splinter run` exited the controller at once and left the worker and every
sandboxed agent running against the model server, and `splinter cancel` waited for the whole attempt batch
(fixed `17aa5f1f`: a cancel or signal kills the batch, the resume reruns it without spending retries; verified
live, no process survived).

No attempt reached a model reply. Brain on this CPU took 22 s for a 16-token reply to a one-line prompt and 79 s
to prefill 522 tokens, and a sven request is about 3k tokens, so the first turn alone outlasts the 480 s attempt
timeout (every attempt ended `timeout` with no tool call). The rest of the chain (dataset, LoRA, exam, release)
needs a GPU-served model; the fakes cover it. Everything after the attempts then ran against the real brain on CPU (Qwen3-0.6B): chat records made of the
Zephyr tasks imported (`dataset.import`), a LoRA trained by brain (4 steps, its loss falling 0.45 to 0.16 before the last
step), the candidate served by brain from the adapter directory it serves (`--serve-adapters`; its load checked), handed
to a protected plan's examiner (a stand-in signer: it decides nothing) whose Ed25519 verdict Splinter verified, and
released and promoted as the champion with its adapter digest. It found that `dataset.import` admitted records the
trainer refuses (a message stating no `train`; fixed `f1588557`). The agent attempts then ran with a real model too: one sven attempt by Qwen3-0.6B, served by
brain on CPU, at the Zephyr `train/sum-array` task in the confined sandbox (the toolchains mounted read-only, the network
the model gateway only; the timeout raised to 90 minutes, the first token taking about 14 of them on CPU). The model
wrote 748 tokens and called `edit_file` on a file that does not exist (`/workspace/app/firmware/main.rs`), the tool
refused it, the step timed out, and the firmware check built and ran the untouched application: reward 0, `it did
not print: sum=15`, counted as a graded `timeout`. Every stage has now run on real services; what a CPU cannot give is a
model good enough, and fast enough, for attempts that succeed (a GPU host: the zephyr-learning README). On a brain built with the job account (`6e7cda7e`), a fork retraining the LoRA
(seed 2; the dataset reused) recorded brain's account in the candidate's report: one device (`cpu`), 93.4 s of wall time
(15.9 s loading the model, 72.5 s of optimiser steps, 5.0 s finalising, no wait for a card), and `device_seconds` 93.388,
the devices times the time less the wait. A CPU counts as a device here: `gpu_hours` bounds whatever brain trained on. The same candidate was then examined by the paper's examiner for real (a protected
plan's command: `materials.examination examine`, its own key and sealed exam of eight Lua items, both models served by
brain): the candidate answered one right, the base none, one win and no loss, one-sided p 0.5, so the step does not hold;
Splinter verified the signed `materials.examination/2` verdict, decided `not_improved`, and the release promoted nothing. The Zephyr domain has its own examiner (zephyr-learning `d3242f4`): sealed firmware tasks
the learner never sees, both models answering each by direct completion, every answer built and run on vemu, a signed
`bench.examination/2` verdict. Examining the same candidate on four sealed tasks (none a practice task; each checked
broken-fails, fixed-passes first), both models fixed none (about 2.5 minutes a task on CPU); Splinter verified the
signature (the examiner's own canonical bytes, in Python, matching the verifier's), decided `not_improved`, and the
release promoted nothing. Seen in brain, not Splinter: it keeps computing a request whose
client disconnected (CPU busy for minutes after every connection closed).

## Measured

- Reproducibility, the Zephyr check run twice from scratch with separate state (oracle and nop over six tasks, confined
  sandbox, real builds on vemu): every stage identity equal in both runs; the task pins' products byte-identical, the
  attempt products not (trials record their own timings and logs); all ten trials graded the same in both (every
  reference fix passed, every untouched application failed). Before `4dc73ce2` the attempt stages had a different
  identity in each run, a product's digest then carrying when it was committed; before `29fce58` a verifier under load
  overran its 60-second default and the trials were lost to it.
- Reuse: a fork of the finished check ran nothing in 3 s, against 289 s and 327 s for the two runs from scratch.

| Materials repository | `b6ef00a` | `2fd5f62` |
|---|---|---|
| recipe and study files / lines | 28 / 8,495 | 7 / 817 |
| arm recipes | 21 (generated copies) | 1 recipe + 1 study of 18 cells |
| loop | 3 recipes, 1,577 lines | 1 recipe, 277 lines |
| stages repeating an agent's settings | every attempt and evaluation stage | none: 2 profiles per recipe |

Equivalence: every cell's `splinter study plan --expanded --cell CELL` (and the loop's `plan --expanded`)
equals the baseline's expanded plan stage by stage once keys are mapped (`material.proposed` for
`proposed`): operation, revision, parameters, bound inputs, fan-out and concurrency. Defects the
migration found in Splinter and fixed: a workflow input bound to a top-level input was refused
(`54fb5a12`); an unbound workflow role was reported at every stage using it (`7d1c3371`).

Known: the `stage_concurrency` tests measure how many stages ran at once with timed fakes; two of
them (`the_default_bound_runs_independent_stages_together`,
`independent_stages_run_together_up_to_the_bound_and_a_dependency_waits_for_its_inputs`) each failed
once under the load of the full factory suite and pass alone, repeatedly. So did two pipelines tests
in an 18-minute full run (`powered::a_batching_model_is_asked_every_draw_of_every_task_at_once_up_to_its_slots_and_judged_alike`,
`timeline_release::a_better_candidate_is_released_and_a_worse_one_is_rejected_and_recorded`): both pass
alone. They resolve with
`resolve`, which this work left as it was; the timing bound is the suspect, not recorded here as fixed.

## Baseline

The expanded plans are made from a copy of the materials repository at
`b6ef00a` with stub inputs (a one-section manual, a one-task course):
`splinter --json plan --expanded RECIPE` from its root. A migrated recipe is
equivalent when its expanded plan equals the baseline's after the id prefix
its workflow adds is removed from keys and references.
