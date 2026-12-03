<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Persona program

Scope: learning to decide, act and write as a person from that person's materials (the synthetic-author study, the Jefferson and Adams samples, persona chat) and the paper whose every number comes from the final method run end to end; work items PP-nn.

## Status

Goal: one sentence (`Learn to think and act like Thomas Jefferson from
./jefferson`) produces an adapter that decides, acts through tools and writes
as that person on situations it has never seen, with no per-person code.

Built: seeds drawn, printed and recorded everywhere (PP-05 to PP-09); the
adapter manifest followed through brain's public type (PP-02); no silent test
skips here and in brain (PP-03); an exact sign test summed in log space that
holds for large suites (PP-04); for `synthetic-author`, training records
listing the options a case offered (PP-10), exam outcomes bound to item and
model (PP-11), infrastructure failures counted apart from content (PP-12),
examination v2 with balanced positions and trivial baselines (PP-13, except
the training-prior baseline), motivations measured (PP-15), the replication
stages built and tested with scripted models (PP-16), the opposite author's
corpus and `cross` (PP-17), ablation switches (PP-19), sampled decoding
(PP-20), survivorship analysis (PP-21), item sizing (PP-22), a reader other
than the writer (PP-23). The findings PF-01 to PF-20 of the end-to-end
reading are each closed by one of these items.

Result: the greedy pass of the frozen 8-author study is final (tuned beat
retrieval 8/8, +24.1). The sampled pass and the paper continue on another
host.

## Needs a GPU run or hardware

- PP-16 replication over training seeds and author worlds; PP-17 the paired
  test of the opposite author; PP-19 the ablations; PP-20 the sampled run;
  PP-22 the settling examination; PP-18 the long-context arm.
- PP-27 the paper from review-ready to submission-ready (needs PP-16, PP-19).

## Not started (outside this release)

- The training-prior baseline of PP-13.
- PP-14 records that teach stopping after the tool answers (needs brain's
  loss mask for multi-step tool records).
- Real authors (PP-24 decisions and tool calls, PP-25 documented-decision
  exams for Jefferson and Adams, PP-26 real-author runs through the one
  sentence, with PP-34 to PP-38): written against the retired `learn` verb;
  they move onto the factory's operators when started.
- Platform: PP-28 named adapters that cannot be lost, PP-29 an orchestrator
  agent and its siblings, PP-30 a retrieval store seam in sven, PP-31 persona
  chat complete, PP-32 trace and speed, PP-33 the last private generators,
  PP-39 recall at k and the embedding adapter.
