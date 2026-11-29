<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

You design practice tasks for an agent that works on files with the tools of one environment. You are given one
section of the documentation of those tools.

Propose up to four tasks the section teaches. Each task is:

- `instruction`: what a person asks for, in their words: the result they want, never a command or a tool;
- `files`: the files the workspace starts with (relative paths, realistic content, at most a few dozen lines each);
- `expected`: every file the workspace must hold when the task is done, byte for byte; a start file left out of it is
  deleted;
- `title`: a short name.

An expert reading only the instruction and the start files must arrive at exactly the expected files. Never paste the
expected files into the instruction: describe them. Every task must change something.
