<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Universal factory: one typed artifact graph for data, learning and evaluation

Scope: the learning factory generalised from a fixed six-stage recipe into a typed, composable artifact transformation graph that ingests sources, builds knowledge, tasks and environments, runs agents and harnesses, projects datasets, trains through Brain and evaluates - with `learn`, `practice`, `harness optimise`, campaigns and the task repository's CLI dissolved into operators and recipes.

## Status

Done (U0-U9 and adaptive sandboxing, `docs/guides/learning-factory.md`):
artifact and operation contracts in `splinter-core` (`ArtifactKind`, `Port`,
`splinter.operation/1`, `splinter.stage/2`); the `splinter.recipe/v2` compiler
with references, ports, subrecipes, roles and static validation; the
controller dispatching operations; collections, `foreach`, shards and
item-level reuse; `agent` and `harness` operations and every repair mode as an
intervention plan; knowledge, synthesis and environment operations, external
operators, the examiner as an operator; typed dataset projections; training,
evaluation and promotion operations with target, transfer and retention gates;
templates and `splinter init`; scenarios A-E as factory tests with no
experience database; `splinter-confine` (Landlock + seccomp) chosen per trial
and recorded. Stages run concurrently up to `--concurrent-stages` (default 3);
forks hard-link their blobs.

Invariants, each enforced by a test or a dependency check: one durable
controller (`splinter-factory`); one agent implementation (sven); one owner of
model computation (brain); products are immutable; every operation declares
typed inputs and outputs and unknown parameters are errors; identity includes
every behaviour-changing input; evidence is separate from claims; the
experience database is an optional index; protected evaluation is never read
by a generation or training stage; one implementation per mechanism.

## Finish for release

- [ ] Reaping a run's escaped processes without a pid namespace: two
  `process_runner` tests fail on hosts that give none (and the fork-bomb test
  as root). Follow the tree with a subreaper and kill it whole.
- [ ] Generation-2 evaluate and rollback outcomes of the 2026-11-19 campaign
  demonstration were never recorded; record them or state that they are lost.

## Needs a GPU run or hardware

- A full GPU run of the vim-mastery recipe (`crates/factory/tests/it/fixtures/v2/vim-mastery.yaml`) or the campaign recipes on
  Qwen3-4B, and a campaign with `curriculum = "capability"` on real models;
  the evidence so far is a CPU run on Qwen3-0.6B.
- `executor: in-process` evaluation plans measured against a served model,
  including greedy decoding through brain's server.
- `--concurrent-stages` measured on a GPU run (2.7x on three CPU stages).
- The sven adapter's sandbox commands before the agent starts (3.7 s setup,
  5.2 s to the first call at the median on the old worker), re-measured on the
  fixed worker before merging them.

## Not started (outside this release)

- The `agent` operation's schema enforced by constrained decoding (needs a
  runtime schema on sven's `Method`).
- Repair modes not ported from the retired drivers: fork corrections from a
  student's last good step, knowledge-backed corrections, decomposition into
  subgoals, the hinted retry's sufficiency run; a preference view that tells
  guided repairs apart.
- Failure diagnosis: a model producer of `Hypothesis`; gateway statuses per
  request from its usage log; infrastructure failures of exam runs as
  fixtures.
- Bench's pre-registered exam plans named per generation; a family minimum on
  retention's non-inferiority bound.
- Fork cost: batch a fork's commit-point syncs (three fsyncs and a directory
  sync per product remain).
- Attempt-stage throughput: grade attempts as the worker reports them and
  retry during the batch (18.8 of 64.9 min nearly idle on one stage of the
  2026-11-26 run); request times in the attempt report to tell a mid-run stall
  from a timeout.
- Budgets: a short `--budget` can leave the task stage nothing; a persistent
  configuration file for the global flags.
- Repository tasks: test selection for large suites, model-written faults
  with symptom-only issue text, maintainer conventions as tasks, non-code
  workspaces.
- Claude Code trials on the hosted endpoint (it rejects the `anthropic-beta`
  header); `ReplayPolicy::{FailureTargeted, LearningProgress}` are kept only
  so recorded ledgers read.
