<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 0002: Bare `splinter` opens the workbench inside a project

## Status

Accepted.

## Context

`splinter` with no command starts a REPL on the current policy, each line
handled as `splinter "<line>"` would be. The terminal workbench
(`.agents/roadmap/terminal-workbench.md`) is meant to be what a researcher
gets by typing `splinter` in a project: the project reopened where it
stopped, its runs restarted, everything inspectable.

Both cannot own the bare command. Scripts and agent runtimes that call
`splinter` without a terminal must not be put into raw terminal mode.

## Decision

Bare `splinter` opens the workbench when standard input and output are both
terminals and the working directory is a task repository (it holds a
`splinter.project/v1` file or a `recipes/` directory). Otherwise it starts
the REPL, as today. `splinter repl` starts the REPL anywhere, and the
workbench's command line accepts the same sentences, so no capability is
lost. `splinter "<sentence>"` is unchanged.

## Consequences

The CHANGELOG states the change. The manual's first-run page and the
generated CLI reference describe both paths. A test covers each branch of
the choice (terminal or not, project or not).
