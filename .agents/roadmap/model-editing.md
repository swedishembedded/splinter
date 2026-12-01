<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Model editing: knowledge written into weights by a solve instead of a training run

Scope: the learning factory's path from admitted document knowledge to associations, a direct weight edit computed by brain's `edit` job, and the same paired evaluation and promotion every trained candidate goes through (items ME-1 to ME-7 below).

**Status: designed 2026-12-01; nothing implemented here.** The numerical half
(capture, statistics, the constrained solve, the edit as an adapter, the
served `edit` action) is brain's and lives in brain's `model-editing` ledger;
brain's `edit` action exists as of 2026-12-01, so ME-2 onwards can start. A gap
in it is brain's to close, never an in-process fallback here. sven needs no
change: executable checks keep running through `splinter-agent` as today.

## Target

```
splinter run std:learning.editing@1 \
  --input documents=/path/to/documents \
  --model policy=brain:Qwen/Qwen3-4B --model generator=... --model judge=...
```

The result is a release whose candidate is a base digest plus an adapter
digest, exactly like a trained candidate, so `evaluation`, `evaluation.paired`,
`promotion`, lineage and aliases apply unchanged; an edited and a trained arm
on the same corpus are compared by the same gate.

## Why this is small here

| plan element | what already exists | decision |
|---|---|---|
| fact extraction with provenance | `source.ingest`, agent proposals, `knowledge.admit` (verbatim quote, kind keys, every number in the quote; conflicts flagged, never merged) | reuse; add one derived object (ME-1) |
| construction / dev / sealed splits | `source.split`, `tasks.pin` holdout, `task.anchor`; protected plans with a signed sealed verdict (`eval_plan.rs`, `eval/src/promotion`) | reuse; the solve never sees the sealed side |
| baseline, target, retention, transfer | `evaluation` with `Purpose` target/transfer/retention, paired sign test, `retention_margin` (`run/release.rs`) | reuse; the plan's fixed percentages are dropped for these bars |
| candidate search | studies (matrix cells as forks) and generations | reuse for rank, layers and `lambda` sweeps; no new optimizer |
| reaching brain | `splinter-model` `served_train::run_action` over `/v1/jobs`, bulk data by blake3 digest (`merge_served` is the closest precedent) | one new action name, `edit` |
| releases, rollback | immutable releases, pointers with history, `champion:RUN` | rollback is moving the alias back; no patch transactions |
| workflows | `std:NAME@N` YAML in `crates/factory/stdlib/`, expanded into one graph | one new workflow; there is no `recipes/workflows/` convention |

Corrections to the original plan:

- **"Knowledge Pack" is taken.** `splinter_knowledge::objects::Pack` is the
  admitted-object pack (`pack.json`). The weight artifact is called an *edit*
  (an adapter produced by brain's `edit` action) everywhere.
- **No new `ArtifactKind`s.** The universal-factory ledger decided that domain
  schemas live inside an artifact's contract; an edit candidate is a `Model`,
  associations are a `Files` collection with a schema.
- **One operation, not ten.** `edit.prepare/baseline/analyze/solve/apply/
  search/compose/export` collapse to `model.edit` beside `model.train`;
  baseline, search and export are existing operations; localisation and
  statistics are inside brain's action ("a mechanism never decides when it is
  used": the workflow chooses editing, brain does not).
- **No crate per method.** Everything lands in `factory`, `knowledge`, `model`.

## Work, in order

| id | item | acceptance | status |
|---|---|---|---|
| ME-1 | Associations: from admitted `fact` and `threshold` objects, a generator proposes `(subject, prompt with the subject, target, paraphrases, neighbourhood prompts)`; code admits one only if subject and target occur in the object's quote and every number of the target is in it; contradictions with another admitted association are refused by name. In `crates/knowledge`, an operation `knowledge.associations` in `factory` | on the document-learning corpus every admitted association traces to a quote; a planted contradiction is refused | open |
| ME-2 | `splinter-model`: `run_action("edit", ...)` with associations and a preservation set published by digest, the report and adapter digest back; `TrainingCapabilities` gains the edit entry; a scripted double of the action for tests | cancel, resume and a refused action behave as for `merge`; no bulk data in the request | open: brain's `edit` action exists (params `base`, `associations_digest`, `preserve_digest`, `statistics_digest`, `layers`, `write_share`, `group`, `target_steps`, `target_clamp`, `install_as`; outputs `adapter_digest`, `statistics_digest` and the report) |
| ME-3 | `model.edit` operation: inputs `associations` (Files), `preserve` (Dataset), `base` (Model); output `model`; parameters `layers`, `rank_per_edit`, `lambda`, `seed`; registered in `ops.rs`, schemas regenerated | compiles, plans and resumes on the scripted double; a failed edit fails the stage with brain's reason | blocked on ME-2 |
| ME-4 | `std:learning.editing@1`: corpus, knowledge, associations, `model.edit`, the same three evaluations and promotion as `learning.documents@1`; `splinter init --template` row | runs end to end on scripted services from the real binary | open |
| ME-5 | Comparison on the document-learning corpus (12 invented documents, 36 facts, so nothing was seen in pretraining): base, edit, LoRA SFT (`learning.documents@1`) and edit-then-SFT, same student, same held-out tasks, same gate; cost per arm (GPU seconds, teacher calls) recorded | the four arms' paired results and costs recorded here; a negative result is recorded as such | open (needs DL-8's real services) |
| ME-6 | Hybrid routing: tasks the edited candidate still fails go to `model.train` with `start` set to the edited model | fewer training steps to the same gate than SFT alone, or the measured reason it is not | open |
| ME-7 | Sequential editing across generations: each generation's associations edited onto the champion, earlier associations in brain's preserved set, lineage forgetting evaluation per generation | retention of every earlier generation's held-out set reported by lineage | open |

Not planned until ME-5 says the mechanism carries its weight: donor transfer,
composition of independently produced edits, suppression of records, and
choosing per objective between editing, training and retrieval.

## Measured numbers

None yet.
