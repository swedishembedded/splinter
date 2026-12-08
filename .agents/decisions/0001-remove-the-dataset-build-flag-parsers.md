<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 0001: Remove the dataset build flag parsers from the SDK

## Status

Accepted.

## Context

`splinter_sdk::datasets` exports `parse_strip`, `StripPolicy`,
`parse_strength` and `parse_reward_metric`. Each turns the text of a
`dataset build` command-line flag (`--strip all|keep:K,..|mix:F`,
`--min-strength`, `--reward-metric NAME=WEIGHT`) into the value the build
takes. That command is retired: a build is stated as a typed
`BuildRequest`, whose `GradedOptions::strip` is a `Strip`, whose
`min_strength` is a `Strength` and whose `RewardOptions::reward_metrics`
are `(String, f64)` pairs.

Nothing calls the parsers. A search of this repository (crates, samples,
docs, scripts, recipes and tasks) finds only their definitions, their unit
test and one integration spec that builds a `mix:0.5` strip through
`parse_strip` where `Strip::Mix` states it directly. Neither sven nor
brain, nor any other project checked out beside them, names any of them.
A recipe states its dataset options in YAML through the factory's own
types, not through these parsers.

`parse_advantage` is not part of this: `dataset conversations --advantage`
still parses with it.

## Decision

Remove the four from the SDK, with a BREAKING entry in the CHANGELOG. A
caller states the value they produced: `Strip::All`, `Strip::Keep(kinds)`,
`Strip::Mix { keep_fraction, seed }`, a `Strength` variant, a
`(name, weight)` pair.

## Consequences

No capability is lost: every value the parsers produced is constructible
from the public types, and the rules they checked hold without them: a
fraction in [0, 1] is `Fraction::new`'s, a known privileged kind is the
`PrivilegedKind` enum, and a named metric with a weight from 0 to 1 is
checked by the build that reads it (`RewardShape::shaped` refuses an
unnamed metric, a negative weight and weights that do not sum to one). A command-line surface that needs
the text forms again parses them in the `splinter` crate, where the grammar
lives.
