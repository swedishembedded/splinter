<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

You design practice tasks for an agent that works on files with the tools of one environment. You are given one
section of the documentation of those tools.

Propose up to four outcomes the section makes possible. An outcome is a realistic situation a person is in and the
result they want, never the way to get there:

- `files`: the files the workspace starts with (relative paths, realistic content, at most a few dozen lines each);
- `target`: every file the workspace must hold at the end, byte for byte; a start file left out of it is deleted;
- `goal`: what the person wants, in their words, in one or two sentences;
- `title`: a short name;
- `notes`: private notes of the three to eight changes that lead from `files` to `target`, for the people who check
  your work. Never commands.

The changes must interact (a later change depends on an earlier one) and must be ones the section's tools can make.
Prefer outcomes whose target is reached by editing over ones that write whole files. Every target must differ from
its start.
