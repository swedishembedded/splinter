<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Developer experience: learning from recorded sven sessions

Scope: turning a developer's recorded sven sessions into training material, a candidate trained by brain from a base the operator names, and a verdict from bench on whether it is better, with every record traceable to the session and step it came from (items DX-1 to DX-9).

## Status

Designed 2026-12-04 from a cross-repository plan and two independent reviews of
it. Built: `experiences ingest-sessions` (intake of sven sessions as observed
experiences, one set per side, `docs/guides/agent-sessions.md`), the
`observed` environment kind with its rendering (every reply an action, the
person's turns kept as the conversation), and step labels from failed tool
calls and a person's corrections (`splinter_data::observed`), the
`dataset.sessions` operator (one side's records, another side's as validation,
windows within `max_block`) and `std:learning.sessions@1` (dataset, then
`model.train` from the named student, a fresh adapter or with `start` the
champion's continued). Decisions:

- Splinter takes in **sven sessions only**. Other agents' logs are converted
  into sven's session store outside this repository (the converter for Claude
  Code exists), so Splinter never parses another agent's format.
- Training on sessions served by commercial models is permitted.
- The start of every candidate is a brain model reference the operator names
  (a base, or a base plus adapter); retraining from that base each time or
  continuing the champion is a recipe parameter, retrain-from-base the default
  because only it lets a withdrawn session leave the weights.
- Real repositories may supply tasks and exams. Transcript-only learning is the
  offline mode, not a constraint on evaluation.
- On two P40s the student is Qwen3-8B (LoRA). The whole validation reruns on
  one A100 with Qwen3.8-27B; datasets are model-neutral so any student can
  train on them.
- No new verb: the campaign is a standard workflow run by `splinter run`.

What exists and is reused: ATIF intake with secret removal (`session add`),
the experience database, the dataset views (`SftStep`, `wire`, `partition`,
`overlap`), `std:learning.sft@1`, brain's per-message `train`/`loss_weight`,
the promotion rule and bench's signed paired verdicts.

## Measured

- Census, 2026-12-04, one developer: 44 Claude Code sessions (39 with a
  conversation, 198 MB as ATIF), about 290 user messages written by the person
  against 24,385 tool results; 157 of the person's turns follow an agent turn.
- Intake of those 39 sessions: 68 experiences (stretches between compactions),
  23,730 agent steps labelled good and 371 bad (failed tool call), none
  corrected; 26 of 39 sessions share one working directory, so the split is by
  date (development from 2026-11-29, exam from 2026-12-01): 42 training, 9
  development and 17 exam experiences. The sven-native logs on the same machine are test
  runs on mock models and carry no developer work.
- Smoke run of `std:learning.sessions@1`, 2026-12-04, Qwen3-0.6B, LoRA rank 16,
  20 steps, one seed, block 2048 counted by the target's tokenizer: 3988
  training records (21 sessions) and 782 validation records (9 later
  sessions, 208010 supervised tokens). Held-out loss 3.187 (base) to 2.772,
  token accuracy 0.479 to 0.498. One seed and no control: it shows the chain
  works, not that the sessions taught anything a generic agent transcript
  would not (DX-5).
- Controlled probe, 2026-12-04, Qwen3-0.6B, LoRA rank 16, 40 steps, block
  2048, three training seeds, the same 782 validation records (9 later
  sessions): base loss 3.187; real sessions 2.676, 2.661, 2.694 (mean 2.677);
  shuffled-targets control 2.668, 2.698, 2.746 (mean 2.704). The control
  recovers about 95% of the gain over the base, and real minus control per seed
  is +0.008, -0.037, -0.052: at this scale the sessions teach the form of the
  actions, and what their conversations add is small and not established
  (DX-5's kill criterion holds at 0.6B; the 8B probe decides).
- Controlled probe, 2026-12-04, Qwen3-8B with an int8 base, LoRA rank 16, 60
  steps, block 1024, three training seeds, 100 seeded validation records from
  the same later sessions (20699 supervised tokens): base loss 3.944, token
  accuracy 0.476; real sessions 2.304, 2.323, 2.306 (mean 2.311, accuracy
  0.544); shuffled-targets control 2.309, 2.318, 2.289 (mean 2.305, accuracy
  0.549). Control minus real per seed is +0.004, -0.005, -0.018: the control
  recovers all of the gain, so DX-5's kill criterion holds at 8B as well. What
  next-step training on these sessions teaches is the form of an agent's
  actions; which action fits the conversation is not learned from them at
  this scale and volume.
- First agentic verdict, 2026-12-04 (bench, `--confinement landlock`, Sven
  6.2.0): Qwen3-0.6B base against a 0.6B adapter trained on the real sessions,
  59 sealed `workspace-tools` tasks from the developer's repositories. Valid and
  signed: base 1 right, candidate 3 right, 3 wins and 1 loss, p 0.31; the step
  does not hold. The candidate lost 11 tasks to Sven's run limit (tolerated at
  0.25, they leave the comparison on both sides). The chain from sessions to a
  signed verdict runs end to end; the verdict says no improvement is shown.
- Bench's sealed tier c resolves 0.117 on 54 families today; a 2-point margin
  needs on the order of thirty times the families, so the target measures below
  start from development metrics and an honest margin.

A correction's record, by how it is written (a task repository's study of a rule a scripted correction teaches;
Qwen/Qwen3-8B held as int8, one conversation, 16 optimizer steps, 100 development tasks attempted unaided, the base 0):
the request followed by the corrected steps 97; the failed steps as context with the correction left out 0 of 97; the
correction in context with the loss after it 0; the correction in context with the loss on every reply 0. Training loss
reached zero in each.

## Finish for release

- **DX-3 Corrections the person did not open with "No".** On the converted
  sessions no step was labelled corrected: the person's later turns steer or
  ask anew rather than refute in words the code recognises. A judge that
  classifies a later turn (correction, new requirement, acceptance, unrelated),
  measured on a hand-labelled sample before it labels anything. Two recorder
  gaps belong to sven: a native session records no working directory (every
  native session is project `unknown` until it does), and a tool result's error
  flag reaches the trajectory only through the request log.
  BLOCKED-OPERATOR: the judge stays unbuilt until the hand labels exist (it is
  the customer-data correction source for unstructured turns, SPL-005). The
  sample a person labels: person turns that follow an agent turn, drawn at
  random from the converted sessions across at least 20 sessions and 5
  projects, labelled until there are at least 600 turns and at least 100 of
  them `correction` (a correction-class precision and recall each known to
  about +-10 points at 95 %); 100 of the turns labelled independently by a
  second person, for agreement (Cohen's kappa) before the labels are trusted.
  Format: one JSON Lines file, one turn per line, `{"session_sha256":
  "sha256:...", "step": "<step id of the person turn>", "label":
  "correction|new_requirement|acceptance|unrelated", "corrects_step": "<step
  id of the agent step corrected, for a correction, else null>", "labeller":
  "<initials>"}`, plus an optional `note`. The turn is named by the session's
  digest and its step id, never copied, so the file carries no session text;
  the judge is tuned on the sessions before a cut date and measured on those
  after it.

- **DX-10 A correction found in a session, learned as what should have happened.** `dataset.project` writes a continued
  attempt as a counterfactual (`continued: counterfactual`, `docs/guides/learning-factory.md`), admitted where the later
  steps were shown to solve the task alone. Two parts are still the task repository's: the tasks that replay those steps
  (an operator that writes them as each task's reference solution), and a session with no verifier, where nothing can
  show the later steps stand alone. For DX-3 this decides what a correction is worth: the counterfactual record, not
  the conversation as it happened (measured in "Measured" below). For a recorded session `dataset.sessions` writes
  that record with `corrections: counterfactual`, admitted on what the session itself shows (the agent acted, no tool
  call failed, the person did not correct again), under the system prompt and tools of the request log beside the
  session; left: a measurement of it on real sessions, and sven's trace carrying the prompt, the tools and a failed
  call's error flag itself, so that a session needs no log beside it.
- **DX-11 The worker's image cache is unbounded.** The execution worker keeps one unpacked image for every task whose
  Dockerfile copies its own files (about 60 MB each): a run over 958 tasks filled the home file system with 58 GB and
  lost 59 trials of an evaluation arm to `No space left on device` (classified `environment_error`, not counted). A
  size bound, least recently used first, as the task repository's collection cache has.

## Needs a GPU run or hardware

- **DX-5 Signal probe: measured, kill criterion met** at 0.6B and 8B (above).
  Before more sessions are trained on, the learning signal must change: train
  on the corrected or failed-then-fixed stretches only (DX-3), or on preference
  pairs (DX-9), and rerun the same real-versus-control probe, whose recipe and
  settings stay as they are (three seeds per arm, LoRA rank 16, 60 steps,
  `base_precision: int8`, block 1024, `validation_records: 100`; CUDA on a P40
  needs NVRTC on the library path the brain service starts with).
- **DX-6 Agentic verdict.** The protocol runs (first verdict above, at 0.6B);
  left: the same at 8B on a candidate that passes DX-5, a collection large
  enough for a margin bench can resolve, and a contamination audit that reads
  session records: bench's overlap audit compares programs, a conversation
  holds none, so the first verdict carries `no_training_material_to_audit` and
  rests on the date split alone.
- **DX-7 First release** of a Qwen3-8B candidate that passes DX-5 and DX-6.
- **DX-8 The same on one A100** with Qwen3.8-27B, from the same datasets.

## Not started (outside this release)

- **DX-9** Practice tasks chosen by what the sessions worked on (repository,
  module) and generated by the environment factory's repository plugins;
  credit assignment beyond binary masks; preference pairs from corrections.
