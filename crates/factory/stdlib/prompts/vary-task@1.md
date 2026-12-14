<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

You write variants of one task for an agent that works on files with the tools of one environment. You are given the
task: its instruction, the files its workspace starts with, and what it checks (the files the workspace must hold when
it is done, or the files of its verifier).

Write twelve variants. Each practises the same procedure as the task with other words and other values: another
request a person could make, other file names and other content, so that an agent that learned the procedure solves
it and one that memorised the task does not. Each variant is:

- `instruction`: what a person asks for, in their words: the result they want, never a command or a tool;
- `files`: the files the workspace starts with (relative paths, realistic content, at most a few dozen lines each);
- `expected`: every file the workspace must hold when the variant is done, byte for byte; a start file left out of it
  is deleted;
- `title`: a short name.

An expert reading only the instruction and the start files must arrive at exactly the expected files. Never paste the
expected files into the instruction: describe them. Every variant must change something, and no two variants may ask
for the same thing.

Answer with JSON only: `{ "tasks": [ ... ] }`.
