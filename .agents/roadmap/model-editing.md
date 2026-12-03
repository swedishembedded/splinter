<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Model editing: direct weight edits through the factory

Scope: the learning factory's path from admitted document knowledge to associations, a direct weight edit computed by brain's `edit` job, and the same paired evaluation and promotion every trained candidate goes through (items ME-1 to ME-7).

## Status

Designed 2026-12-01; nothing implemented here. Brain's `edit` action exists
(params `base`, `associations_digest`, `preserve_digest`,
`statistics_digest`, `layers`, `write_share`, `group`, `target_steps`,
`target_clamp`, `install_as`; outputs `adapter_digest`, `statistics_digest`
and a report). The result is a release whose candidate is a base digest plus
an adapter digest, so evaluation, promotion, lineage and aliases apply
unchanged. Decisions: the weight artifact is an *edit* (`Pack` is taken), no
new `ArtifactKind`s, one operation `model.edit` beside `model.train`, no crate
per method.

## Not started (outside this release)

- **ME-1** `knowledge.associations`: from admitted `fact` and `threshold`
  objects, associations whose subject and target occur in the quote;
  contradictions refused by name.
- **ME-2** `run_action("edit", ...)` in `splinter-model` with associations and
  a preservation set by digest, and a scripted double.
- **ME-3** The `model.edit` operation; **ME-4** `std:learning.editing@1` and
  its `splinter init --template` row.
- **ME-5** Base, edit, SFT and edit-then-SFT compared on the document-learning
  corpus with costs (GPU); **ME-6** failed tasks routed to `model.train` from
  the edited model; **ME-7** sequential edits across generations.
