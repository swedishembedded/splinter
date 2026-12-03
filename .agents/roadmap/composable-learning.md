<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Composable learning: recipe repositories a developer writes by hand

Scope: the user-facing abstraction hierarchy of Splinter (parameterised workflows and their standard library, agent and machine profiles, canonical task and environment contracts, the operator SDK, lineages and studies), measured by how small and self-contained a recipe repository for a new executable environment becomes.

## Status

Done (CL0-CL12, `docs/guides/recipe-repositories.md`): `splinter plan --expanded`;
parameterised subrecipes; the versioned `std:` workflow library
(`crates/factory/stdlib/`); name-free stage identity (`splinter.stage/3`);
agent profiles with typed sampling, reasoning and turn caps translated by the
agent adapter, and concurrency in the machine profile; the canonical task
manifest (`splinter.task/v1`) and its compiled Harbor form; the Python
operator SDK (`splinter_operator`); standard authoring workflows
(outcome-first and forward practice); studies (`splinter.study/v1`); unbounded
lineages (`splinter.lineage/v1`, `splinter loop plan|run`); the examiner as an
authority operator whose signed verdict is verified; curriculum by pass rate;
new domains on the same layers (a shell text-tools template, the materials
repository's Lua prediction domain, Zephyr on vemu). The continuous-learning
materials repository is migrated onto it.
