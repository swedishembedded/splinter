<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Engineering cleanup: one path per mechanism

Scope: the technical debt the campaigns left in Splinter's code (parallel intervention paths, dataset options threaded through one request, the size of `splinter-pipelines`, hand-copied contracts, dead and experiment-named code), each with its target design and safety net.

## Status

`generation run` is retired, `dataset build` and the repair fork's CLI are
gone (the silent-flag defects of SC-1 went with them), and the campaign
factory module is deleted. What is left is refactoring, scheduled after the
release.

**SC-3 done.** A dataset build states the experience sets, the view with
exactly the options it reads (`ViewOptions`, one variant per view, in
`pipelines/src/datasets/request.rs`) and what is done with any view's records
(`OutputOptions`); the omnibus request (23 fields, plus 16 more in its
reward, transition and voice parts, every one stated for every view) and its
128-line applicability check are gone. Five options a view accepted and never
read (strip on rehearsal and transition, the voice options, pass curation off
sft-step, action and role filters on views that render no run, a block split
without a bound) can no longer be stated; no committed caller stated them.
The curation filters of the action views (role, action, repository history)
are each decided once, by splinter-data's `Rendering`, where the role filter
was asked by five views, the action filter implemented twice and the history
gate three times. `crates/pipelines/tests/it/dataset_views.rs` holds the
golden records of all sixteen views under 33 option combinations, unchanged
by the refactor. What a projection states about how its records were
made is one `ProjectionReport` that the manifest records whole (it was a
`Projection` field, its default, a `Manifest` field and a copy, per fact);
`crates/data/tests/fixtures/manifest-every-field.json` pins the manifest of a
projection that states every one. A view states its name (`NAME`, which
`ViewName` reads) and objective (`View::objective`, which `View::projection`
and the factory's dataset stage read) once. The six views that take only a minimum strength
and a strip hold one `views::graded::Graded`, which decides "passed",
"decided at the strength" and the student's turn for each.

The factory's dataset stage (`factory/src/run/dataset/views.rs`) stays a
front-end of its own, by design: it maps the recipe schema's options onto
the same splinter-data views the SDK build uses, so the projection is one
implementation with two option vocabularies. It cannot use the SDK's
`BuildRequest`: `splinter-factory` is an application-tier crate and
`splinter-pipelines` a workflow-tier one above it. It also has what the SDK
build lacks (reward penalties, merged agent sessions cut at the block).

**SC-4 started.** Clusters with no edge back into `splinter-pipelines` are
their own crates: `splinter-served` (rollouts over a served policy,
application tier, 1.7k lines) and `splinter-goal` (the goal-directed loop,
workflow tier, 1.5k lines); `splinter_sdk` keeps their paths. The crate is
45.3k source lines in 74 modules (was 48.6k in 76). Its largest module
cycle is 2 modules, 6.6k lines (was 17, 21.4k). Verify no
longer reaches the release (what a model answered and how it was graded,
`Probe`, is `graded`'s), solving no longer reaches the curriculum (the
policy label a provenance records is `policy_used`'s), and training no longer
reaches the release gate (a base with an adapter as a reference is
`splinter_orchestrator::model_ref`'s, the records a run trains on and holds
out are `train`'s), and a dataset build no longer reaches training (the
weights a run trains and whether records train for thinking mode are
`block`'s). The cycles left are two modules each: absorb and claims,
exam_set and powered, bench and rl_build.

**SC-10 started: one way to add a factory operation.** An operation
states its contract as a `registry::Contract` in its own module (made
into its descriptor with the parameter schema generated from its
parameters' type; `registry::params` is the one parse); the 26
hand-built descriptors, 11 port helpers and 13 parameter parses are
gone. `crates/factory/tests/it/plan_golden.rs` pins every template
recipe's plan and every operation's descriptor. The controller's 14
built-in stages are one table (`run::built_in`), not three lists. The
guide's table of operations is the one documented list, held to the
registry by its spec. An operation writes a JSON file of its product
with `execute::write_json`, and every dataset stage writes its five
record files through `run/dataset/records.rs` (the SFT projection is
`run/dataset/sft.rs`, beside the views). A built-in stage is one
`run::BuiltIn` in its own module: its resolve check (through
`resolve::StageCheck`), its `splinter plan` wording (through
`describe::Describing`), identity and produce; `resolve::check` and
`describe::work` dispatch through `run::built_in`. The rules a check applies
(`stage_checks.rs` before) live with the operation they check; a
computed operation states the problems its place in the recipe shows
through `OperationSpec::stage_problems`, so `resolve::check` names no
operation. Adding a computed
operation touches its module, `lib.rs`, one `.with` in
`builtins::registry` and one guide row (it was six places); a built-in
stage adds its run module, a `names` constant, a `Builtin` entry, its
`mod` and `run::built_in` row, and a guide row (it was eleven). `ops` holds
the built-in operations' names, contracts and parameters and
`builtins::registry` the one list of operations; a recipe's vocabulary
(`recipe`, with `ModelRef::is_champion`) and graph no longer reach
either; an operation reads a committed product through `view` (trials,
tasks, dataset, records, halt) and the record floor is `floor_op`'s, and
a champion's run is compiled against the resolving registry, so the
crate's largest module cycle is 5 modules (20.2k lines; was 43, 41.1k):
the controller, resolving, wording, champions and the operation list.

**SC-11 started: one reader per knowledge concept.** A stored source
part's text is read through `splinter_knowledge::source_text::SourceText`
(the generator, retrieval, the concept resolver, the teacher's material,
the skill section index, the survey); which parts are text and the order
a partial pass covers them in are `Part::is_text` and
`Source::text_parts{,_spread}` in core; which section a span falls in is
`sections::section_at`. What a verifier kind is made from is
`VerifierKind::needs`, which pipelines' verify and the factory's grading
dispatch on. `crates/knowledge/tests/it/source_text_golden.rs` pins what
every reader makes of the same sources; `ask` shows a source through
it too. Readers that stay their own, by design: splinter-data's views
(cpt, voice, retrieval) share `views::source_text`, which maps a part to
an exclusion and sits below knowledge; `exam_set` bundles every part and
refuses one that is not text; `reserve` and `grouping` read content by
digest across sources, not a part of one. A core-level reader would hold
no store and none of their policies. The media type of a file by its name
is decided twice on purpose: `capture` ignores the extension's case,
`corpus` does not, and one rule would re-section `.MD` corpus documents
and change their digests. An origin's locator is `Origin::locator`. A
factory plugin states the skills routed to it (`plugins::Route`, ordered
by `plugins::ROUTES`) and its stand-in: a routed plugin is its module and
four lines of `plugins/mod.rs` (id, `builtin_with`, doc row, `ROUTES`),
where it was also an import, a rule and a doc line in `objective.rs` and,
with a stand-in, `compile.rs`.

## Not started (outside this release)

- **SC-2 One intervention interface and one execution path (L).**
- **SC-4** Split `splinter-pipelines` (M/L), the rest. `timeline` and `hub`
  reach no cycle but bench and rl_build's, yet read the crate's core (timeline the
  predictive release and dataset lineage; hub bench, datasets, sealed,
  set_import and train): as crates they would depend on
  `splinter-pipelines`, a same-tier exception, and removing either would
  touch as many files as it does now, so they stay modules. Left: the
  two-module cycles absorb and claims (`absorb::generation`), exam_set and
  powered, bench and rl_build (practice material read by both); `sealed`
  and `experiment` move with SC-8.
- **SC-3** (rest) `ViewName` and `ViewOptions` mirror each other: a view
  is a `ViewName` variant, its `ALL` entry and `as_str` arm, a `ViewOptions`
  variant, its `name()` and `default_of` arms. Neither map can be derived
  from the other without giving up the exhaustive match that makes a missing
  arm a compile error (deriving `name()` from `default_of` by discriminant
  turns it into a runtime lookup), or generating both enums by a macro.
  Folding `ViewName` into `ViewOptions` removes a public SDK type: it needs a
  decision record in `.agents/decisions/` first.
- **SC-6** The training-records contract copied by hand: a fixture sync check
  against brain's training-records fixtures and an ATIF fixture corpus from
  sven.
- **SC-9** Retire the prose-reading filters of `experiences rationalise`
  (after path-guided unhinted resampling replaces them).
- **SC-8** Move the in-process examination (`pipelines/src/{exam,exam_set,
  exam_seal,sealed,canaries}.rs`, `release/`) to the examiner once it owns
  repository-snapshot tasks.
