<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Architecture rules

Read this before you design anything, add a crate or a dependency, or decide
which crate owns a change. `architecture.toml` is authoritative for the tiers,
the forbidden pairs and the reviewed exceptions; `make check/gates/architecture`
enforces it against `cargo metadata`, and `scripts/gates/test-architecture.py`
is the gate's own specification. What each crate owns is stated in its
`src/lib.rs` documentation.

## Ownership

| System | Owns | Must not own |
|---|---|---|
| **sven** | Running agents: tools, sessions, delegation, permissions, the authoritative trajectory of what an agent did | What to learn, training, release decisions |
| **brain** | Model computation: inference, training algorithms, evaluation arithmetic, checkpoints, adapters, serving | Which experiences qualify, campaign scheduling, release authority |
| **Splinter** | The learning campaign: intent, task acquisition, evidence admission, dataset curation, run scheduling (the learning factory schedules agent attempts on an execution worker and grades them with its one classifier), lineage, release decisions | Re-implementations of anything sven or brain provide; an agent's own behaviour (each agent, Sven included, runs itself in the worker's sandbox) |

Neither sven nor brain depends on Splinter.

**The learning factory** (`splinter-factory`) is the one production control
plane for recipes: it plans a recipe into stages, schedules attempts on an
execution worker (`workers/harbor`, Harbor's public job API behind the
`ExecutionBackend` seam), grades every attempt with the one classifier in
`splinter-core::factory::trial`, and trains and serves candidates through the
`Trainer` seam (`BrainTrainer`: brain's job API). The worker never grades; the
experience database is an optional index, never the factory's run state.

**sven** is consumed through its public SDK, `sven-sdk`, by `splinter-agent`
(which runs agents and typed calls) and `splinter-model` (which hands sven
a provider for a model brain serves). The vocabulary holds sven's
trajectory format, `atif`, which `sven-sdk` re-exports. Needing any other sven
crate is a gap in sven's SDK: fix it there, never reach further in.

**brain** is reached through its API: `splinter-model` is the only crate that
speaks to it, and a local model is always requested from a `brain serve` (HTTP
OpenAI-compatible endpoints, `/v1/jobs` training jobs, adapters served from a
directory or a manifest), either one the run is given (`--brain-endpoint`) or
one it starts and owns (`splinter_model::ManagedBrain`). Nothing in Splinter
loads weights, decodes or trains in its own process, and nothing re-implements
what brain computes. What brain's API does not offer yet is a gap to fix in
brain, recorded in `.agents/roadmap/api-only-brain.md`, never an in-process
fallback. The one brain crate `splinter-model` links is `brain-survival`
(pure survival arithmetic, no dependency), the `[[brain.exception]]` row of
`architecture.toml`; the architecture gate refuses any other brain dependency,
and a stale row.

**The rule that decides a boundary:** each project proves its own capabilities
with its own standalone samples, and Splinter proves they compose. If moving
something into Splinter leaves sven or brain unable to demonstrate a capability
without Splinter, the boundary is drawn wrong. A reusable mechanism (a training
objective, a replay sampler, a verifier interface) stays in the project that
owns the computation; Splinter keeps the decision about when and on what to use
it.

## Tiers

Dependencies flow down; a crate depends only on lower tiers, except for the
same-tier pairs `architecture.toml` lists with their reasons.

```text
sample, surface   splinter (CLI), splinter-tui (the terminal workbench) and
                  samples/*: depend on the SDK and nothing else (the workbench
                  also on its interaction state, held to the same rule)
interaction       splinter-app: terminal-independent interface state, commands,
                  bindings, reducer, read model and readers, over the SDK alone
sdk               splinter-sdk: the one way to embed Splinter
workflow          splinter-pipelines: stages and the pipelines that order them;
                  splinter-goal: the goal-directed learning loop
application       splinter-orchestrator: what a run is carried out with;
                  splinter-served: rollouts over a served policy
adapters          splinter-agent (sven) and splinter-model (brain and sven's provider)
domain            splinter-knowledge: intake and task construction
measurement       splinter-eval and splinter-data: what is measured, what is trained on
storage           splinter-store, splinter-sandbox and splinter-hub: state on disk, processes, the model hub
foundation        splinter-core (the vocabulary) and splinter-expdb (the database)
```

The same rule holds inside a crate, between its top-level modules: no module
cycle, except one `architecture.toml` lists as `[[allow.module_cycle]]` with
its reason, and a crate with `[module_tiers.<crate>]` puts every module in a
tier that uses only its own tier and those below. The list of cycles only
shrinks, so a cycle is cured, never grown: move what one side needs to the
module that owns it, or put a new module where its tier says. The gate reads
the module graph from the sources (`scripts/gates/module_graph.py`), so a
dependency in test code does not count.

## Where a change goes

| If you are adding... | It belongs in... |
|---|---|
| A new noun, an id, or an invariant of one | `splinter-core` |
| A new kind of durable state, or a way to read it | `splinter-store` (or the crate whose types it embeds, when it cannot sit below them) |
| A new place code runs | `splinter-sandbox` |
| A call to the Hugging Face Hub (what a bundle holds and when it is published is `splinter-pipelines`' `hub`) | `splinter-hub` |
| A new verifier, a measurement, a release-gate check | `splinter-eval` |
| A new training projection, or a change to the dataset format | `splinter-data` |
| A new source parser, chunker, or task-construction rule | `splinter-knowledge` |
| Anything that runs a sven agent or a typed sven call | `splinter-agent` |
| Another agent runtime behind the agent-runner contract (prepare, run, cancel, collect); its episodes have the one record shape, and no stage branches on the runtime | `splinter-agent` (`runner`) |
| Anything that touches brain: inference, training, residency, what a trainer can read | `splinter-model` |
| A setting, a model role, a service a process shares, run recording | `splinter-orchestrator` |
| Collecting, validating or training on rollouts of a policy a model server serves, or a task family plugged into them | `splinter-served` |
| A stage, a pipeline, the order stages run in | `splinter-pipelines` (a pipeline that shares no stage with the others, like the goal-directed loop of `splinter-goal`, is its own crate) |
| A public type or entry point for callers | `splinter-sdk` |
| Command-line grammar or output | `splinter` |
| Interface state, a command or key binding, a view's projection, a reader of what the interface shows | `splinter-app` |
| Drawing, the terminal, mouse hit-testing, the workbench's event loop | `splinter-tui` |
| A controlled learning sample | `samples/<name>`, on the SDK alone |

Two questions before adding anything:

1. *Could a completely different learning pipeline use this?* If yes, it
   belongs below the pipelines. If no, it belongs in the pipeline.
2. *Would sven or brain still make sense without Splinter if this lived
   there?* If moving it upstream keeps them whole, it probably belongs there.

## Laws

- **One implementation.** Never copy code out of sven or brain; depend on it.
- **A mechanism never decides when it is used.** A verifier is eval's; which
  verifier grades a kind is a pipeline's. A trainer is the model adapter's;
  choosing supervised or preference training is a pipeline's. A typed call is
  the agent's; asking it is a stage's.
- **No learning algorithm in the CLI, the SDK or the orchestrator.** They
  compose and present; algorithms live in the project that owns the
  computation, and the decision to use one lives in a pipeline.
- **A model is asked for by role.** No stage names a model; it names a role
  (`policy`, `teacher`, `generator`, `planner`, `judge`, `critic`, `router`)
  and configuration decides who plays it (`splinter_core::role` holds the
  rule). No code that generates tasks calls brain.
- **An experience is immutable.** Verdicts, rewards, step labels and dataset
  membership are facts derived about it. Never rewrite an experience to encode
  a later interpretation: add an annotation, or project a new view. The one
  exception is erasure of withdrawn data
  (`.agents/decisions/0003-withdrawn-data-is-erased-on-request.md`): an erased
  experience is gone, never rewritten.
- **No crate per training algorithm, and no experience format per pipeline.**
  Experience is collected once and reinterpreted; algorithms are brain's.
- **The stage engine records, stages do not.** A stage does its work and
  reports what it did; cancel, budget, skipping, timing and the run record are
  the engine's.
- **Configuration is a value.** Only `splinter-orchestrator`'s `config` module
  (and the worker's `process_environment` module) reads or writes the
  environment; everything below takes settings as arguments, and the worker
  takes them on its command line. A credential is a file, never a variable
  (`make check/gates/env-reads`).

## Changing one thing touches several

- **A training objective:** the objective and its line format (`data`); what
  the backend can train from a file (`model` capabilities and its dataset
  check); the stage that picks the objective (`pipelines`); the SDK's exposure
  and the docs.
- **A task kind:** the kind catalogue and its admission rules (`knowledge`),
  the verifier that grades it and the kinds' names (`eval`, `core`), a
  fixture, an evaluation suite, the docs.
- **A model role:** the role and its fallback rule (`core::role`), the
  configuration that feeds it (`orchestrator`), the stage that asks for it,
  `status` output, the docs.
- **A pipeline:** its stages and order (`pipelines`, on the stage engine), its
  request and report, the SDK method, the CLI verb if it has one, a scripted
  integration spec, and the README's tables of what Splinter learns from and
  produces when either changes.
- **A kind of task the gate probes:** the suite that holds its tasks and how a
  model is attempted at them (`pipelines` release), the numbers the report
  keeps and the rule that decides them (`eval` gate), the exam or anchor that
  supplies the tasks, the serve check's comparison of a served run with the
  candidate's answers, the CLI's report of the gate, the docs.
- **A field of an experience:** the vocabulary (`core`), its canonical form and
  golden test (`crates/store/tests/it/identity.rs`), ingestion, every projection
  that reads it, and a note on compatibility with what is already stored: an
  address must not change for state that is already there.
