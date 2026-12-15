<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# The terminal workbench

`splinter tui` opens a project in the terminal: what each run needs and
what the runs found, every run's stages as a tree with what each did, an
attempt stage's trials, a trial's conversation, a run's event trail, a
training stage's curves, a run's evaluations, its candidates and releases,
and the jobs. From it a run is started, resumed, forked, replicated,
cancelled, verified and exported, a failed job retried, a decision recorded
in the project's review file and an interactive stage played, each by the
same operation its command performs; keyboard and mouse do the same things.

In a terminal inside a task repository (a directory with a `splinter.yaml`
or a `recipes/` directory), `splinter` alone opens it too; without a
terminal, or anywhere else, `splinter` reads sentences as `splinter repl`
does.

```sh
cd bench                          # a task repository with runs below it
splinter
splinter tui
splinter tui --run runs/vim-hosted-sft
splinter tui --demo               # a demo project, removed on exit
splinter tui --no-mouse           # leave selection and scrolling to the terminal
```

Runs are looked for where `splinter project status` looks: under the run
roots the project's `splinter.yaml` names, or in the working directory and
two levels below it (`runs/NAME`) without one; `--run DIR` opens one run
alone. `--demo` builds a demo
project in a temporary directory first: real runs of real recipes, made by
the learning factory's controller on a scripted worker and trainer (one run
to the end and released, a fork of it with another adapter rank, one whose
teacher pass lost its worker, and `runs/played`, whose interactive stage has
one session played). It needs no model, GPU or worker to open; its
`recipes/teacher.yaml`, the teacher's attempts alone, starts a new run, and
Play on a trial of `runs/played` plays another session, on the execution
worker the machine (or `--harbor-worker`) names.
`--read-only` refuses every action that would change the project: each is
listed disabled, with why and the command that performs it.

## Views

| Key | View | What it shows |
|---|---|---|
| `0` | Overview | the project and what can be done next: its tasks, the trajectories awaiting review, the attempts running now (how many can be followed live, how many are gone or have no live view, each with why; `Enter` opens the Attempts view) and its configuration, each opening where it is kept, then the next steps (create a task, import tasks, learn from a recorded session, learn from documents), each taken by `Enter` or saying why it cannot be; below, each run's verdict as `splinter project status` gives it (complete, running, resumable, changed, cancelled, attention) with why, its committed stages and how far its running stages got; below, the findings of every run, problems first |
| `a` | Capabilities | the project's capabilities (`capabilities/NAME.yaml`): where each stands (not measured, baseline measured, in development, improvement measured, acceptance criteria met, regression found), judged by the project's evaluations as `splinter capability status` judges it, and why; below, the selected one's evidence (each candidate with its verdict, each of its evaluations, each baseline measurement, each candidate not evaluated yet), each opening the stage it is in |
| `t` | Tasks | the project's tasks independently of runs: each collection's tasks with family, split, revision (the digest of its content), its last validation, and its attempts and passes across every run; below, the selected task's attempts, run by run, each opening its conversation, beside the tasks proposed to the project (imported or generated), each waiting to be admitted or rejected |
| `A` | Attempts | the attempts running now across the project's runs, as their worker recorded them: each with its state (running, idle, gone with why, no live view with why), elapsed time, model and environment; below, the selected one's session followed live: its messages, tool calls with their results and errors, the answer being written, tokens and corrections, marked incomplete when events were lost |
| `y` | Trajectories | every recorded trajectory of the project across runs, a page at a time: the trial, its run, whether it was verified, where its refinement stands (original, draft, committed, stale, replayed, verified), the last review decision, the datasets that admitted it, model, agent, family, capabilities, interventions and status; `Enter` opens it in the conversation |
| `1` | Runs | the runs, and the selected run's stages: done, running, failed or waiting, and whether each was computed, reused, forked from another run (named) or halted; a stage marked `*` holds trials |
| `2` | Trials | the attempt stage's trials: task, slot, status, passed, reward, time, tokens, model, start; the selected trial's summary below |
| `3` | Conversation | the trial's trajectory as a chat: who spoke, what was said, reasoning, each tool call folded (`Space` or a click unfolds its arguments and result), a person's intervention (a correction sent while the attempt ran) marked as one with the steps after it saying so; `r` shows every step as recorded, as JSON, then as YAML; each message's disposition, and `P` the projected record ([Refining a trajectory](#refining-a-trajectory)) |
| `4` | Events | the run's event trail, newest last |
| `5` | Training | a training stage's curves: every numeric series brain sent (the loss first, then the learning rate and the rest), each with its last value, range, gaps and trend; the selected series plotted below |
| `6` | Evaluations | the run's evaluations: candidate, purpose, decision, difference, the interval of the per-task difference and the paired wins and losses; below, both arms' pass rates with their intervals and the candidate's pass rate by task |
| `7` | Models | the run's candidates (the step selected, the steps run, the passes over the data, the validation loss beside the base's) and releases (what was promoted and why), then the state root's stored releases (`stored`: when, from which candidate, under which aliases); below, a candidate's parent, training configuration, datasets, evaluations and release decision [as below](#what-a-candidate-was-trained-with), or for a release the chain it came from: the training, the dataset and the attempt stages it drew records from, or for a stored release the lineage `splinter release list --lineage` walks |
| `8` | Jobs | the state root's jobs (`splinter jobs list`): state, attempts, launcher, last change and command; below, the selected job's launch, exit and what happened |
| `9` | Datasets | the run's datasets (objective, records, excluded) beside the project's dataset snapshots (name, digest, objective, records, when it was committed, how many attempt stages it learned from); below, the selected dataset's filtering waterfall, each exclusion reason unfolding into the trials it excluded, or the selected snapshot's provenance, and its records by page with the task, pass and supervised messages each came from |
| `u` | Curation | the project's grading and curation policies (`policies/NAME.yaml`), each valid or with its problems and a curation policy's calibration; beside them the selected curation policy's review queue (needs a person, conflicting, unreviewed, needs replay, approved, rejected, the counts in its title); below, the selected proposal beside its trajectory, or the selected policy's problems, calibrations and released decision model |

The header names every view; when the terminal is too narrow for every
title and for where the person is, the views not shown are named by their
keys alone, each still a tab a click shows.

`Enter` opens the selection (a run's stages, a stage's trials, a trial's
conversation), `Ctrl+o` or `Esc` goes back (`Esc` first closes an overlay or
drops a key sequence begun) and `Tab` (`Ctrl+i`) forward; each view
keeps its selection, scroll, sort and filter for what it shows, so going
back finds it as it was left. `?` lists every key; the list and the hints on
the status bar come from the same table the keys are read through.

## What it looks like

The demo project (`splinter tui --demo`) in a terminal of 100 by 30: the
runs and the selected run's stages, its tasks with one task's attempts across
the runs, the finished run's release among its
models with what it was trained from, its dataset's waterfall and
records, a curation policy's review queue with a proposal beside its
trajectory, and a refined trajectory with its projected record (`~` marks a
cut-off cell, `x`s a derived trajectory's identifier, which differs with
every build of the demo). A test redraws these from the demo and fails when a
view changes.

<!-- screen: runs -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 Runs │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ u  run runs/fork-r16 (fro~
┌ Runs (4) ─────────────────────────────────┐┌ Stages of runs/fork-r16 ────────────────────────────┐
│run               state      stages  failed││  tasks                    done     forked from runs~│
│runs/fork-r16     finished   10/10   0     ││  local *                  done     forked from runs~│
│runs/interrupted  failed     2/7     1     ││  remote *                 done     forked from runs~│
│runs/played       finished   2/2     0     ││  sft                      done     forked from runs~│
│runs/vim          finished   10/10   0     ││  lora-r16                 done     computed         │
│                                           ││▸ eval-lora-r16            done     computed         │
│                                           ││  release                  done     computed         │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
│                                           ││                                                     │
└───────────────────────────────────────────┘└─────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

<!-- screen: tasks -->
```text
 splinter │ 0 │ a │ t Tasks │ A │ y │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ u  run runs/fork-r16 (fr~
┌ Tasks (5) ───────────────────────────────────────────────────────────────────────────────────────┐
│task                                 family     split  collection revision     valid tries  passed│
│eval/001-held                        editing    eval   vim        146edc9ccc0a none  16     10    │
│eval/002-held                        editing    eval   vim        3a7487a682bb none  16     10    │
│train/001-first                      editing    train  vim        17d430f32658 none  10     7     │
│train/002-second                     editing    train  vim        4ce8c7afb624 none  13     2     │
│train/003-third                      editing    train  vim        91e8e4847fdd none  9      6     │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ Attempts at train/001-first across runs (10) ──┐┌ Proposed tasks (0) none: I imports tasks ──────┐
│run          stage          slot   pass review  ││task            state      family   proposal    │
│runs/fork-r~ local          #0.0   yes  none    ││none                                            │
│runs/fork-r~ local          #1.0   yes  none    ││                                                │
│runs/fork-r~ local          #2.0   no   none    ││                                                │
│runs/interr~ local          #0.0   yes  none    ││                                                │
│runs/interr~ local          #1.0   yes  none    ││                                                │
│runs/interr~ local          #2.0   no   none    ││                                                │
│runs/played  played (playe~ #0.0   yes  none    ││                                                │
│runs/vim     local          #0.0   yes  rejected││                                                │
└────────────────────────────────────────────────┘└────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

<!-- screen: trajectories -->
```text
 splinter │ 0 │ a │ t │ A │ y Trajectories │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ u  run runs/fork-~
┌ Trajectories (32) 1-32 of 32; Enter opens, ] and [ page, f filters by KEY=VALUE ─────────────────┐
│trial              run          verified   refinement review     dataset    model          interv.│
│train/001-first#0~ runs/fork-r~ passed     original   unreviewed sft        brain:Qwen/Qw~ ?      │
│train/001-first#1~ runs/fork-r~ passed     committed  unreviewed sft        brain:Qwen/Qw~ ?      │
│train/001-first#2~ runs/fork-r~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/fork-r~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/fork-r~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/fork-r~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/003-third#0~ runs/fork-r~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/003-third#1~ runs/fork-r~ passed     original   unreviewed sft        brain:Qwen/Qw~ ?      │
│train/003-third#2~ runs/fork-r~ passed     original   unreviewed sft        brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/fork-r~ passed     original   unreviewed sft        hosted:deepse~ ?      │
│train/002-second#~ runs/fork-r~ failed     original   unreviewed none       hosted:deepse~ ?      │
│train/001-first#0~ runs/interr~ passed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/001-first#1~ runs/interr~ passed     committed  unreviewed none       brain:Qwen/Qw~ ?      │
│train/001-first#2~ runs/interr~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/interr~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/interr~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/interr~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/003-third#0~ runs/interr~ failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/003-third#1~ runs/interr~ passed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/003-third#2~ runs/interr~ passed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/001-first#0~ runs/played  passed     original   unreviewed none       hosted:deepse~ ?      │
│train/001-first#0~ runs/vim     passed     original   rejected   sft        brain:Qwen/Qw~ ?      │
│train/001-first#1~ runs/vim     passed     committed  unreviewed sft        brain:Qwen/Qw~ ?      │
│train/001-first#2~ runs/vim     failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
│train/002-second#~ runs/vim     failed     original   unreviewed none       brain:Qwen/Qw~ ?      │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

<!-- screen: models -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 Models │ 8 │ 9 │ u  run runs/vim (from f~
┌ Candidates and releases of runs/vim (2) ─────────────────────────────────────────────────────────┐
│gen kind      stage            summary                                                            │
│1   candidate lora-r8          step 30 selected, 40 of 40 steps, 6.00 epochs at the selected step~│
│1   release   release          promoted lora-r8                                                   │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ Candidate ───────────────────────────────────────────────────────────────────────────────────────┐
│lora-r8: step 30 selected, 40 of 40 steps, 6.00 epochs at the selected step, validation loss 0.90~│
│parent: the base, a fresh adapter (nothing continued)                                             │
│training: lora on brain:Qwen/Qwen3-4B, rank 8, 40 steps, seed 1                                   │
│trained on sft                                                                                    │
│sft holds 5 training and 0 validation records for brain:Qwen/Qwen3-4B                             │
│sft drew 4 records from local (the target's own: brain:Qwen/Qwen3-4B)                             │
│sft drew 1 records from remote (another model's: hosted:deepseek/deepseek-v4.1-flash)             │
│evaluation eval-lora-r8 (target): improved, difference +0.7500                                    │
│release release promoted it, eligible; gates retention missing, target improved, transfer missing │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

<!-- screen: datasets -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 Datasets │ u  run runs/vim (from~
┌ Datasets of runs/vim and the project's snapshots (2) ────────────────────────────────────────────┐
│dataset               kind     objective  train   valid   excluded digest       created    sources│
│sft                   stage    sft        5       0       6        n/m          n/m        n/m    │
│vim-sft               snapshot sft        1       0       n/m      2da78c1ac975 yyyy-mm-dd 1      │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ Waterfall (5) Enter unfolds a reason,┐┌ Records (5) train 0-5 of 5 ([ ] page, v split) approved: ┐
│what                          count   ││line   task               supervised   review   request   │
│raw_trials                    11      ││0      train/001-first    msgs 2,4,6,~ approved # Replace~│
│verified_successes            5       ││1      train/001-first    msgs 2,4,6,~ none     # Replace~│
│projected                     5       ││2      train/003-third    msgs 2,4,6,~ none     # Replace~│
│accepted                      5       ││3      train/003-third    msgs 2,4,6,~ none     # Replace~│
│+ excluded: not_a_success:gr~ 6       ││4      train/002-second   msgs 2,4,6,~ none     # Replace~│
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
│                                      ││                                                          │
└──────────────────────────────────────┘└──────────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

<!-- screen: curation -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ u Curation  run runs/fork-r16 ~
┌ Policies (2) ─────────────────┐┌ Review queue of vim-sft (2) needs-person 2 ─────────────────────┐
│policy          v   problems   ││group        task               proposed    why                  │
│careful         1   valid      ││needs-person train/001-first    approve     its model is not cal~│
│vim-sft         1   valid      ││needs-person train/001-first    reject      its model is not cal~│
│                               ││                                                                 │
│                               ││                                                                 │
│                               ││                                                                 │
│                               ││                                                                 │
│                               ││                                                                 │
│                               ││                                                                 │
│                               ││                                                                 │
│                               ││                                                                 │
└───────────────────────────────┘└─────────────────────────────────────────────────────────────────┘
┌ Proposal for train/001-first (12) Enter on the queue: accept, reject or change; K accepts; Enter ┐
│trajectory   runs/vim local/train/001-first/0 (needs-person)                                      │
│proposed     approve for sft: the verifier passed it                                              │
│model        brain:Qwen/Qwen3-4B                                                                  │
│review       a person must review it: its model is not calibrated well enough                     │
│message      #1 user: # Replace one character                                                     │
│message      #2 agent -> context-only (its result was not used): I'll open main.txt and use `r` t~│
│message      #3 agent: The cursor was on `c`, so `r` replaced that instead. I need to move right ~│
│message      #4 agent: The file was already modified to `aot`, so `l` moved to `o`... actually it~│
│message      #5 agent: `ccot` in insert mode left the line as `ot` (the `c` was consumed as the c~│
│message      #6 agent: The `\<Esc>` wasn't interpreted. Let me use `:normal!` with a real escape ~│
│message      #7 agent: The file now contains `cat`. Let me verify the final content. [vim-vim]    │
│message      #8 agent: Done.                                                                      │
│                                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

## Where a run is read from

A run whose controller runs on this host is read from its database; one
whose controller runs on another host (a cluster job watched from a login
node over a shared file system) from its plain files, or through the
[status endpoint](../reference/endpoint.md) its controller serves when the
run records one, over TLS verified against the authority the run publishes
when it is served beyond loopback. The runs list's `from` column says which
(`database`, `files`, `endpoint`), and the header names it beside the run
shown, with the endpoint's address: `run runs/vim (from endpoint
n442:7480)`. An endpoint that stops answering is read from the files again.

## Overview and findings

A project without runs opens on its overview, the project's lines in
focus. Create a task opens the new-task form (`T`); learn from a recorded
session and learn from documents open the new-run form on the standard
workflows `std:learning.sessions@1` and `std:learning.documents@1`, whose
inputs, models and parameters it lists; import tasks opens the import form
(`I`). A project with
runs opens on them, and `0` focuses the runs' verdicts.

The overview reads the project's status as `splinter project status` does,
without writing to any run, and asks every run's records what the factory's
observation finds (`splinter observe`): a reference solution its own
verifier refused, attempts the infrastructure decided, a candidate whose
selected checkpoint is worse than the base on the validation records, an
evaluation's decision with its interval, slots one arm never counted, a
release that promoted nothing. Each finding is a fixed rule over a
measurement, never an estimate, and names the stage its evidence is in:
`Enter` on it shows that stage's trials, curves, evaluation or release. The
intervals are bootstrap intervals; the seed they are drawn with is printed
when the workbench opens and shown with each interval, and `--seed` draws
them again the same way. `Enter` on an evaluation shows its candidate arm's
trials, read from the product the evaluation's result names (as `splinter
query trials --arm` reads them), each opening its conversation; the
candidate's pass rate by task is listed below it.

## Comparing runs

`c` on a run of the runs list marks it (a second `c` unmarks it), and `C`
compares the marked runs evaluation by evaluation, as `splinter query
compare` does and in the same text, with the seed the views' intervals are
drawn with. Two runs' sides of an evaluation are paired only when nothing
makes them incomparable: then the interval of their per-task difference is
shown; otherwise every aspect in which they differ (task set, plan, seed,
baseline, the candidate's base, protocol, a missing evaluation) is named,
with no number beside another. Comparing changes nothing, so a read-only
session compares too.

## Datasets and where a record came from

`Enter` on a release in the models view (`7`) opens the dataset that
trained the candidate it promoted, as the release names it (the training
stage, the dataset stage and its product, which the run's dataset must
still be), with its records in focus. A release that promoted nothing, one
made before releases named their training, one whose dataset is no longer
that product, and a stored release of the state root (made outside a
factory run, by absorb, consolidation or predictive release) say so
instead, beside their lineage.

`Enter` on an exclusion reason of the waterfall lists the trials it
excluded, and `Enter` on one shows its task's trials in the attempt stage
it was recorded in, the slot picked out; `Enter` on a record does the same
for the trial it was made from, down to the attempt whose trace it names,
whose grade is in its row. `]` and `[` page through the records, `v`
switches between training and validation records. A trial's conversation
names the records it became and which of their messages are supervised,
and marks each step a supervised message renders (`supervised in DATASET
SPLIT#LINE` beside its heading).

The project's [dataset snapshots](../reference/datasets.md#dataset-specifications-and-snapshots) are rows of the same
table, after the run's own datasets, whichever run is in focus: each with its name, the first twelve digits of its
content address, objective, records, the day it was committed and how many attempt stages it learned from; an
exclusion count is `n/m` for a snapshot, which keeps only what it admitted. On a snapshot, the pane below the table
names its provenance instead of a waterfall: the attempt stages it learned from (each with its run, the digest of its
product and how many of its trials), the curation policy and version it admitted by and how many traces that
accepted, the annotation and review revisions it honoured (or that it honoured none), its seed, its validation split
and the groups held out, who checked its records, and every check with whether it passed. The records pane pages its
records like a run's (`]`, `[` and `v`), each read from the verified snapshot. `Enter` on a record opens the trial it
was made from in that trial's own run, its task's trials in its attempt stage with the slot picked out; a run the
project no longer lists is said instead. A snapshot never changes, so its records are not reviewed: `m` on one offers
to export it (`:snapshot-export`), and `m` on a record only the trial.

<!-- screen: snapshots -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 Datasets │ u  run runs/vim (from~
┌ Datasets of runs/vim and the project's snapshots (2) ────────────────────────────────────────────┐
│dataset               kind     objective  train   valid   excluded digest       created    sources│
│sft                   stage    sft        5       0       6        n/m          n/m        n/m    │
│vim-sft               snapshot sft        1       0       n/m      2da78c1ac975 yyyy-mm-dd 1      │
│                                                                                                  │
│                                                                                                  │
│                                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ Snapshot (20) Enter on a record opens┐┌ Records (1) train 0-1 of 1 ([ ] page, v split) ──────────┐
│what                          count   ││line   task               supervised   review   request   │
│an immutable snapshot                 ││0      train/001-first    msgs 2,4,6,~ none     # Replace~│
│snapshot 2da78c1ac975 (vim-s~         ││                                                          │
│sft by native-sft for brain:~         ││                                                          │
│1 training and 0 validation ~         ││                                                          │
│source runs/vim/local (produ~         ││                                                          │
│policy: none, no curation ad~         ││                                                          │
│annotation revision: none ho~         ││                                                          │
│review revision: none honour~         ││                                                          │
│seed 3                                ││                                                          │
│split: no validation split            ││                                                          │
│records checked by splinter-~         ││                                                          │
│checks: 8 of 8 passed                 ││                                                          │
│  schema passed (each line a~         ││                                                          │
│  template passed (read by b~         ││                                                          │
│  length passed (no max_seq_~         ││                                                          │
│  loss_mask passed                    ││                                                          │
│  duplicates passed                   ││                                                          │
└──────────────────────────────────────┘└──────────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

## The dataset builder

A dataset built across runs is a [dataset specification](../reference/datasets.md#dataset-specifications-and-snapshots)
edited as a form beside its YAML. `m` on a dataset of the Datasets view offers *Build a dataset across runs from
this run*, which opens one on the run; on a trial of the Trials view it opens on the trials marked (`c`), else the
selected one, each by its slot. `:dataset FILE` opens a specification of the project, `:dataset` a new one. The
form's fields are the specification's: name, objective (`sft`, `preference`, `feedback` or `distill`), target,
sources, curation policy, annotation and review files, the evidence classes admitted, collections, the longest
record, the validation split, `per_task` and `prefer`, and the seed (drawn and shown when the form opens).

Every edit is checked on its own first, then previewed as `splinter dataset spec preview` previews it: the
records of each split and the groups held out, the waterfall of trials, every trial admitted and excluded with its
reason (the first twenty of each, the rest counted), the records of each task and family, the tokens brain counted
(absent when not counted), the curation policy's acceptances, every mandatory check with its problems, and sample
records. The preview needs a brain service to read the records with the target's template; without one it is
refused and says how to give one. Saving builds the snapshot: a failing check names every problem and nothing is
written or committed; a build that passes is committed and the specification saved in `datasets/` (a new one
never over another one's file).

`:snapshots` lists the project's snapshots (also rows of the Datasets view, `9`) with their provenance (every source with its product digest, the
annotation and review digests, the curation policy, the groups held out, the checks); `:snapshot ID` reads one
with each record and the trial it was made from, and `:record ID SPLIT LINE` goes to that trial in its own run,
its task's trials in its attempt stage with the slot picked out. `:snapshot-export ID DIR` exports one as `splinter
dataset snapshot export` does, after brain read every record.

## What a candidate was trained with

A candidate of the Models view (`7`) says in the pane below it how it was made, from the run's own records:

- its **parent**: the base (a fresh adapter, nothing continued), another candidate of the run it continued, or the
  adapter of a champion it continued, with the release of this run that made it the champion when this run's own
  release did;
- its **training configuration** as its stage resolved it, with every default the trainer applied written in: the
  method and base, the rank, steps or epochs, learning rate, precision, row length, accumulation and seed. A setting
  nobody stated or resolved is left out, never shown as a default;
- the **datasets** it trained on (the dataset first, then those it replayed) and what the first is made of;
- its **evaluations**, each with its purpose, decision and difference;
- its **release decision**: whether the release promoted it, whether it could have been, the gate each purpose reached
  and, for a release that promotes by a capability, each of the capability's requirements judged (met, failed or
  unmeasured, with the limit, what was measured, the evaluation that measured it and why).

`m` on a candidate offers *Show the dataset it trained on*, which opens that dataset of the run in the Datasets view
with its records in focus; `Enter` opens its training curves. A candidate several releases decided is one row, every
release's decision listed under it.

`m` on a candidate also offers *Evaluate it on a capability and promote it*, which opens the command line on
`:evaluate CAPABILITY` (the project's capability filled in when it has one): the candidate is evaluated on every
evaluation collection of the capability and promoted only when every requirement is met, as `splinter capability
evaluate CAPABILITY --candidate RUN#STAGE --promote` does, in a fork of its run started as a detached job
([evaluation guide](evaluation.md#evaluate-a-candidate-on-its-capability-and-promote-it)).

## Releasing from the Models view

`m` on a release of the Models view (`7`) offers what leaves Splinter with it, each opening the command line on its
command; a run's release is named by its run and stage (`RUN#STAGE`), a stored release by its id, and a candidate
offers none, saying it is released by a promotion first.

- `:release-export DIR` writes its adapter as a directory plain brain serves without Splinter, as `splinter release
  export` does (the adapter verified against its digest, its record and evaluations beside it).
- `:release-merge DIR` folds it into its base through brain's merge job, as `splinter release merge` does.
- `:release-gguf TIER DIR` writes it as one quantized GGUF through brain's merge and export jobs, as
  `splinter release export --gguf TIER` does.
- `:publish REPO [public] [license=SPDX] [token=FILE] [hub=URL]` publishes it to a model repository as `splinter
  publish model` does, private unless `public`. A public publication is first checked as it would be sent and
  shown for a yes: the licence (named, else the base's own from its model metadata), the data's terms, the files
  screened for secrets and item-level evaluation material, and the release's identity; on yes it is published only
  if the release is still the one drawn. The token file is read, never shown.
- `:rollback ALIAS` moves an alias of the release store back (to the stored release selected, else to the one its
  release was trained from): the plan, with the artifact verified present, is shown for a yes, and the alias moves
  only if it still points where it pointed when the plan was drawn.

A yes after another run came into focus does nothing; a read-only session says the command that does it.

## Acting on the project

Nothing that carries a run out runs inside the workbench: a run is started,
resumed, forked or replicated as a detached job, as `splinter run --detach`
starts one, so closing the workbench never stops work and `splinter project
status` follows it. `m` (or a right click) lists what the selection supports;
an action that cannot be taken now is listed disabled with why (a run that is
complete is not resumed, a run no controller runs is not cancelled) and the
command that takes it.

| Action | On | What it does, as the command line does it |
|---|---|---|
| New run (`+`, `:new`) | anywhere | the form below, then `splinter run RECIPE --out DIR --detach` |
| New task (`T`, `:task`) | anywhere | the task's `splinter.task/v1` document as a form beside its YAML, its id typed above (`ID`, or `COLLECTION:ID` with the collection's file); every edit is checked as the task it would write (the id, every field, its compile into the task a worker runs), then it is written as one file of its collection as `splinter tasks new ID --spec FILE` writes it, its revision and the collection's new snapshot recorded, and the Tasks view opens with it selected |
| Validate (`V`) | the marked tasks, else the selected one | `splinter tasks validate COLLECTION:ID...`: each task read from its files, then attempted on the execution worker by doing nothing and by its reference solution; the result is shown whole when it ends, recorded in the project's `records/`, and the task's `valid` column says it (`stale` once the task changed since) |
| Import tasks (`I`, `:import`) | anywhere | a form over the import (`directories`: Harbor task folders, task manifests or directories holding them; or `run` and `stage`: a run whose generator stage made tasks, each run of variants of the project named in a comment; or tasks made by a run from a `repository` (at `revision`), `documents` or `sessions` (with `redact` and `usage_policy`), written by `author` and run in `environment`) beside its YAML; each edit shows what would be proposed and refused, or the plan of the run that makes them, keeping nothing; once valid the tasks are proposed as `splinter tasks import` proposes them and the proposed tasks are in focus, or the run starts as a detached job, the workbench goes to it, and its tasks are proposed when it commits |
| Inspect a proposal (`Enter` on a proposed task) | a proposed task | its form: the task as proposed (a manifest's text, or a Harbor folder's instruction and files) and the decision beside its YAML (`decision: admit` with `task: ID` or `COLLECTION:ID`, or `decision: reject` with `reason`); every edit is checked (the id free, a reason given), then it is admitted as `splinter tasks admit` admits it (its revision and the collection's new snapshot recorded) or rejected as `splinter tasks reject` records it; an admitted proposal says why it is not decided again |
| Generate variants (`m` on a task) | the selected task | a form over the variants' request (the author model, the environment, the prompt, the run's directory) beside its YAML; each edit is planned as `splinter tasks vary --plan` plans it; once valid the run starts as a detached job and the workbench goes to it; its variants are proposed when it commits |
| Train a candidate on it (`m` on a dataset) | a run's dataset | a form over the training configuration (base, method (`lora` or `full`, every weight), dataset, rank, learning rate, steps or epochs, precision, row length, accumulation, replay and its share, evaluation interval, checkpoint interval, seed, the new run's directory) beside its YAML; each edit is planned as `splinter dataset train --plan` plans it, the fork resolved, its settings held to brain's published contract and the run checked by brain as it would be sent (brain's answer shown: the memory a card would hold, the cards, each dataset's counts; a setting or a record brain refuses is shown with brain's words, a record by its dataset and line); once valid the fork starts as a detached job and the workbench goes to it |
| Run (`R`) | the marked tasks, else the selected one | a form over the run's request (the tasks, the agent: a project profile or `sven`, the model as `ROLE=REF`, the environment, the attempts, the seed, the run's directory) beside its YAML; each edit is planned as `splinter tasks run --plan` plans it and the plan and the recipe the run keeps are shown; once valid it starts as `splinter tasks run TASK... --agent PROFILE --detach` starts it, and the workbench goes to the run |
| Edit | a task written as one file | the same form on its document, written as the task's new revision with the one it replaced recorded; a Harbor task folder is changed in its files instead |
| Project configuration (`p`, `:config`) | anywhere | `splinter.yaml` as a form beside its YAML, each setting (run roots, state root, job attempt root, default bindings) a field; every edit is checked and every problem shown at once, the project it resolves to shown once it is valid, and it is saved whole or not at all; a state root or job attempt root it pins applies when the workbench is opened again |
| Resume | a run | `splinter resume RUN --detach`; a run whose recipe or pinned tasks changed is refused and forked instead |
| Cancel | a running run | asks first, naming the run, then `splinter cancel RUN`; if the run in focus changed before the yes, nothing is done |
| Fork | a run | the form below on a recipe of the project, then `splinter fork RUN --recipe RECIPE --out DIR --detach`, reusing what the change leaves unchanged |
| Replicate | a run | asks first, then `splinter fork RUN --replicate --out DIR --detach`: the run's own recipe with every seed drawn anew, so what a seed reaches is new work |
| Verify | a run | `splinter verify RUN`, the result shown whole |
| Export | a run | asks first, then `splinter export RUN --out exports/NAME.tar.zst` |
| Retry | a failed stage, a failed or lost job | the stage's run resumed; `splinter jobs retry` for the jobs |
| Reject | a trial | `splinter derive exclude RUN --stage STAGE --slot SLOT`: a rejection naming the trial's trace, so every later dataset that reads `reviews/decisions.jsonl` leaves it out |
| Approve, reject, note | a trial, its task, a dataset record | a `splinter.review/v1` line appended to `reviews/decisions.jsonl` |
| Correct (`:correct ROLE INSTRUCTION SCHEMA`) | the trials marked with `c` (else the selected one), each its task's last failed attempt | `splinter derive corrections --detach`: a fork of the run in which the teacher role locates where each went wrong and the agent continues from there, carried out as a detached job (`RUN-corrected`) |
| Attach (`e`) | a running attempt (Attempts view) | the terminal handed to `splinter attempts attach RUN ATTEMPT` (sven's own interface on the attempt's session), taken back when the person detaches; the attempt goes on |
| Correct (`s`, `:steer TEXT`) | a running attempt (Attempts view) | `splinter attempts correct RUN ATTEMPT TEXT`: one line that steers the turn it runs; its trajectory records it as a person's intervention |
| Play | a trial of an interactive stage, or a task one holds | the terminal handed to `splinter play RUN --stage STAGE --task TASK --no-run`, taken back when the session ends, then the run resumed as a detached job |

A sealed stage (a protected evaluation) is neither reviewed nor played, and
a session is played only while no controller holds the run. A run read
through its status endpoint says which stages are sealed and which are
interactive as its files do, and a sealed stage's trials are refused by the
endpoint itself. A review line
is the one `splinter view --reviews` writes; its target names what it is
about: `trial:STAGE:TASK#SLOT.ATTEMPT`, `task:TASK` or
`record:DATASET:SPLIT:LINE`, and the reviewer is the machine's name.

Every decision in `reviews/decisions.jsonl` is shown back on what it
concerns, whichever wrote it: the trials and records tables' `review`
column says the decision that stands, and the trial's summary (or, for a
record, the line above its table) lists each decision with its note and
reviewer. A decision `splinter view` recorded about a file of a trial (its
directory or its trajectory) is shown on that trial, a task's on each of
its trials, and one naming another run on none of this run's. The last
approval or rejection of a trial stands over its task's, and a note decides
nothing.

The new-run form lists the project's recipes (`recipes/`) and the standard
workflows (`std:NAME@N`). Beside the fields the chosen recipe leaves to its
runner (inputs without a path, model roles, parameters, each with its type,
its default, what it means and the values its operation allows) is the
`splinter.bindings/v1` document that binds them, which starts as the
project's default bindings: editing a field rewrites the document, and the
document can be typed directly. In the document, shifted arrows, `Home` and
`End` (or a drag of the mouse) select, `Ctrl+A` selects everything,
`Ctrl+X`, `Ctrl+C` and `Ctrl+V` cut, copy and paste (within the workbench;
`Ctrl+C` with nothing selected still quits), and `Ctrl+Z` and `Ctrl+Y` undo
and redo an edit, a field's edit included; a word typed is undone whole. Every edit is checked as `splinter validate`
checks it, every problem shown at once, and once it is valid the plan
`splinter plan --expanded` prints is shown below it. `Tab` moves between the
recipe, the fields, the document, the run's directory, whether the bindings
are written to `bindings/RECIPE.yaml` first, and the button that starts the
run; the workbench then goes to the run. A seed the bindings leave unstated
is drawn when the run starts and said on the status bar.

## Tasks

`t` shows the project's tasks independently of runs: every collection file
under `collections/` loaded as a run loads it, each task with its family,
its split, its revision (the digest of its content, which changes with any
file of the task), whether its last validation found it valid, and how
often it was attempted and passed across every run the project lists; a
task its validation found wanting says what above its attempts. A collection that does not load is named with why
in the table's title. `Enter` on a task lists its attempts below it: every
trial of it in the runs' attempt stages and evaluation arms (a sealed
stage's are never read), with its run, stage, slot, status, pass and review;
`Enter` on one opens its conversation, and back returns to the task. When a
run's attempts cannot be read, the run is named and the counts are unknown
rather than partial. Beside the attempts, the proposed tasks: each task
imported or generated and not yet a task of a collection, with its state
(proposed, admitted as `COLLECTION:ID`, rejected with the reason), family,
digest and where it came from, those waiting first; `Enter` on one opens its
form to inspect and decide it. `c` marks a task (a second `c` unmarks it). Play in Sven
(`m` on a task) plays the task where a run's interactive stage holds it, as
Play on a trial does, and says why it cannot otherwise.

## Attempts

`A` shows the attempts running now across the project's runs, found from
what their execution worker recorded when each started (its session's
durable id and control socket), so a workbench opened again, or a controller
restarted, finds them again. Each says where it stands: running or idle (its
socket serves the recorded session), gone with why (the session cannot be
reached, and the attempt has no result: it is not a success), or no live
view with why (another agent, a harness, a sandbox whose socket the host
cannot reach). The selected one that can be reached is followed live below:
its messages, each tool call with its result, errors, the answer being
written, its tokens (unmeasured until a request reports some) and how many
corrections it took; a session that lost events, or held more than the pane
keeps, says so. `Enter` focuses it.

`e` hands the terminal to the attempt's session in sven's own interface, as
Play does for a played session; detaching gives it back and the attempt goes
on. `s` opens the command line on `steer `: the line typed is sent as a
correction that steers the turn running (or is its next message when none
runs). Both go through sven, to the one session: attaching never starts a
second agent. An attempt that cannot be reached refuses both with the
reason. Once the attempt finishes, its trial is graded as any other and its
conversation (Tasks or Trials view) shows each correction as a person's
intervention, every later step saying it came after it.

A run whose controller is on another host and serves a [status endpoint](../reference/endpoint.md) is
listed and followed through it: its attempts appear beside the others with the endpoint they are read through,
followed live as the endpoint reads their sessions. The endpoint only reads, so such an attempt refuses `e` and `s`
with the reason; correct it, or attach to it, with `splinter attempts correct` or `attach` on the host it runs on.
An endpoint that does not answer is said in the view, never shown as no attempts.

## Trajectories

`y` lists every recorded trajectory of the project, one per trial of a committed attempt stage of any run (a sealed
stage is never listed), as `splinter trajectories list` lists them: the trial and its run, whether its verifier passed
it, where its refinement stands (`original`; `draft` when annotated; `committed`, `stale` when annotated again since,
`replayed`, `verified` when a replay passed), the last review decision, the datasets of its run that admitted it, the
model and agent, the task's family and the capabilities whose collections hold it, the person's interventions and how
it ended. The title says where the page lies among them (`1-200 of 950`); `]` and `[` move a page.

Its filter (`f`) is the listing's own, applied to the whole project before paging: `KEY=VALUE` terms, all of which must
hold, over `task` (a prefix when it ends in `/`), `family`, `capability`, `agent`, `model`, `status`, `verification`
(`passed`, `failed`, `unverified`), `review` (or `unreviewed`), `dataset` (or `none`), `intervention` (`yes`, `no`)
and `refinement`, such as `verification=failed refinement=original`. `Enter` opens the selected trajectory in the
conversation. `c` marks the selected trajectory (a `+` before its name).

`:cf-batch propose MODEL` and `:cf-batch apply KIND REASON` make counterfactuals over exactly the marked trajectories
(else the selected one) as a detached job, `splinter trajectories batch` over a selection: `propose` has a model
propose transformations, kept until a person accepts them (`:accept-transform` in the conversation viewer), and `apply`
applies a transformation that names no message (`alternative-solution`) to each, each marked trial resolved to the slot
its own pass recorded it in. The title shows how far a batch has come (`cf batch 01234567 (apply): 1 of 3 done, 0
failed, running`, or stalled when no controller holds it, with the first failed items and why) as the Curation view
shows a curation batch; what the batch made is stored as the view reads it and listed in each trajectory's projected
record (`P`).

```bash
splinter trajectories list --filter "verification=failed dataset=none"
```

## Refining a trajectory

The conversation viewer refines the trajectory it shows, message by message, through `splinter trajectories`; the
recorded trajectory and its run are never changed. Its first line says where the refinement stands: original, a draft
of dispositions not committed yet, or committed as a derived trajectory (its content identifier).

- **Selecting.** `c` marks or unmarks the selected message, `J` (or shift and down) and shift and up mark it and the next or the
  one before (a range); ctrl and a click marks one, shift and a click every message from the selection to the one clicked. A message
  is marked by its identifier (`DIGEST#STEP`), so the marks hold whatever is shown.
- **Dispositions and notes.** `S` (supervise), `X` (context only), `D` (omit) and `U` (restore the projection's own
  decision) set the marked messages, else the selected one, after a reason is typed (an empty one is asked for again);
  `i` writes a note. Each is appended to the project's annotation file with the machine configuration's owner name as
  its author, and refused with the reason where the record cannot honour it (supervising a request, or omitting a step
  that says and calls nothing). The heading of each message names its disposition; an omitted message is struck.
- **Undo.** The annotation file is append-only, so `Z` undoes the last disposition made in the workbench by appending
  the reverse marking (what each message was set to before, or restore); both stay in the history. A commit ends what
  may be undone.
- **The projected record.** `P` shows the record the run's own dataset writes of the trajectory (the latest commit when
  it holds every disposition since, else the draft); a run without a dataset of its attempts projects it for the model its
  stage names, else for the first [dataset specification](../reference/datasets.md#dataset-specifications-and-snapshots)
  of the project that learns from it: which dataset's settings and model it is projected for, its
  messages (recorded, omitted, supervised, context), its length in the target's tokens (original, projected,
  supervised, context; not counted, with why, without a brain service), the loss mask by message, then the record as
  brain renders it with the target's chat template (each run of one loss-mask value on its line, `s` supervised or `c`
  context, with its tokens and text; why it is not, without a brain service that renders), its structural
  problems, the causal findings (which changed step a later kept one depends on), its evidence class, its revisions and
  replays, then each message with its supervision and where it came from, and the record line exactly as the dataset
  writes it. `P` again shows the recorded trajectory.
- **Editing.** `E` replaces the selected agent message, and `b` adds a message after the selected one, in the editor
  (role, content and tool calls, each call with the result it is answered with); saving commits a derived trajectory
  with it, the messages earlier commits replaced or added carried on.
- **Committing and comparing.** `W` commits the dispositions as a derived trajectory, named by its content, the edits of
  the latest commit carried on. `=` compares the current revision with the one before (the latest commit with the
  recorded trajectory, the draft with the latest commit), message by message: each added, left out, or changed in its
  supervision, disposition or text.
- **Replaying.** `@` replays the committed derived trajectory as a detached job (`splinter trajectories replay`, in a run
  beside the trial's that keeps only the stages its tasks come from), so it goes on when the workbench closes; it is
  refused, with why, before anything is committed, when nothing the refinement changed altered what ran, or when the
  run was started from another repository. When the task's verifier passes the replay, the projected record's evidence
  becomes verified derived execution.
- **Counterfactuals.** `>` branches at the selected message and `!` has the teacher role write a correction of the
  selected failed step, each after a reason is typed: a counterfactual is made (`splinter trajectories branch`,
  `correct`) and its run started as a detached job, which restores the environment before the branch point by running
  the kept steps' tool calls again, lets the agent go on through sven, and has the task's verifier grade the end; the
  recorded trajectory is not changed. `:transform KIND REASON` makes any transformation of the marked messages (else
  the selected one): `branch`, `remove-redundant`, `remove-instructions`, `alternative-solution` (no message),
  `inject-fault`, `shorten` (the first and last action of a span) or `generate-correction`. `:transform correct-action REASON` and `:transform
  replace-tool-call REASON` open the editor on the selected message, prefilled with it (the action as a message, or its calls) and checked as the SDK checks a
  counterfactual while it is typed; saving makes the counterfactual from what was written and starts its run as a
  detached job, the recorded trajectory unchanged (`splinter trajectories transform --message FILE` reads the same
  document). The projected record (`P`)
  lists each counterfactual with its transformation, branch point, run, evidence class and which side trains, and each
  proposal a model made. `:propose-transforms MODEL` asks a model for proposals as a detached batch;
  `:accept-transform [PROPOSAL] [N]` accepts the latest (or the one named, or one transformation of it), makes it and
  runs it. `:cf-compare [ID]` sets the latest counterfactual (or the one named) beside the original: actions, messages,
  tokens and verification of each. `:train original|derived|both [ID] REASON` chooses which trains, as decisions in
  the project's review file; the derived side only once its run passed.

<!-- screen: refinement -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 │ 2 │ 3 Conversation │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ u  run runs/vim (~
┌ Conversation of train/001-first#1.0 (chat) 8 of 8 steps ─────────────────────────────────────────┐
│refinement: committed as xxxxxxxxxxxx; 2 dispositions, 0 marked; P shows the projected record     │
│user - step 1                                                                                     │
│  # Replace one character                                                                         │
│                                                                                                  │
│  **New idea:** `r{char}`: replace the character under the cursor.                                │
│                                                                                                  │
│  **Task:** Correct `cot` to `cat`.                                                               │
│                                                                                                  │
│  **Starter - `main.txt`**                                                                        │
│                                                                                                  │
│  ```text                                                                                         │
│  cot                                                                                             │
│  ```                                                                                             │
│                                                                                                  │
│  **Expected - `main.txt`**                                                                       │
│                                                                                                  │
│  ```text                                                                                         │
│  cat                                                                                             │
│  ```                                                                                             │
│                                                                                                  │
│agent - step 2 (deepseek/deepseek-v4.1-flash)  [context only]                                     │
│  I'll open main.txt and use `r` to replace `o` with `a`.                                         │
│  ▸ tool vim-vim (call_de01edfe6dd94b92ba12a09923d01212)                                          │
│                                                                                                  │
│agent - step 3 (deepseek/deepseek-v4.1-flash)                                                     │
│  The cursor was on `c`, so `r` replaced that instead. I need to move right first, then replace   │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
 NORMAL                 Enter open  C-o back  m menu  + new run  / search  f filter  ? help  q quit
```

<!-- screen: projected -->
```text
 splinter │ 0 │ a │ t │ A │ y │ 1 │ 2 │ 3 Conversation │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ u  run runs/vim (~
┌ Conversation of train/001-first#1.0 (chat) 8 of 8 steps ─────────────────────────────────────────┐
│projected record of the derived trajectory xxxxxxxxxxxx, under the dataset sft for                │
│brain:Qwen/Qwen3-4B                                                                               │
│messages: 13 of 15 recorded, 2 omitted, 5 supervised, 8 context                                   │
│tokens: not counted (no brain service is configured to count the target's tokens)                 │
│loss mask by message (s supervised, c context): c c c c s c s c s c s c s                         │
│per-token mask: no brain service is configured to render the record with the target's chat        │
│template; the mask is given per message                                                           │
│evidence: unverified-synthetic (unverified: it needs a replay (@ replays it))                     │
│structure: sound                                                                                  │
│causal: step 7 changes the environment: it ran vim-vim and is omitted                             │
│causal: step 7 may have written a path; step 8 depends on it: main.txt                            │
│the dataset leaves it out: not_admitted:unverified-synthetic: its evidence class is               │
│unverified-synthetic                                                                              │
│revisions: xxxxxxxxxxxx (latest)                                                                  │
│counterfactual 61402b46104e branch at step 2: not run yet; evidence unverified-synthetic          │
│                                                                                                  │
│#0 system  context  from the projection                                                           │
│  You are Sven, an autonomous software engineering agent working in a real development            │
│  environment.                                                                                    │
│                                                                                                  │
│  Operating Mode: `agent`                                                                         │
│                                                                                                  │
│  You are a capable coding agent.  Complete the task the user asked for, including every todo you │
│  created, before ending your turn.                                                               │
│                                                                                                  │
│  ## Project Context                                                                              │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
 NORMAL    the projected record, as the dataset writes it Enter open  C-o back  m menu  + new run ~
```

```bash
splinter trajectories annotate runs/vim --stage local --slot local/train/001-first/0 --step 2 --disposition context-only --reason "replaced the wrong character"
splinter trajectories preview runs/vim --stage local --slot local/train/001-first/0 --draft --dataset sft
```

## Capabilities

`a` shows the project's capabilities, each judged as `splinter capability
status` judges it: from the evaluations and attempts of the project's runs,
never from a training loss. A capability whose file is refused says why.
`Enter` on a capability lists its evidence below it; `Enter` on an
evaluation shows it among its run's evaluations, on a candidate (or one not
evaluated yet) its training curves, and on a baseline measurement its
trials. Each release is a row of its own, the capability compared across
releases: the candidate it promoted and what its evaluations on the
capability show, opening the release among its run's models; each dataset
the capability refers to opens among its run's datasets. The overview counts the capabilities and those meeting their
acceptance criteria. `m` on a capability offers *Evaluate its newest candidate and promote it*: the newest candidate
trained for it and not evaluated yet (else the newest evaluated) is evaluated on its collections and promoted by its
requirements, as `:evaluate` does in the Models view.

## Curation

`u` shows the project's curation, read through the same calls as
`splinter curation` ([Curation](../reference/curation.md)). The policies
are listed with their problems; a curation policy says whether its decision
model is calibrated. Its review queue lists every trajectory with a
proposal by group, the counts of the groups that hold one in the title.
`l` moves to the queue: the selected proposal is shown below it beside its
trajectory, each message with the disposition proposed for it and why
(`Enter` on a message opens the conversation there), with the proposed
admission and objectives, whether a person must review it and why, and the
trajectory's latest grades, each criterion with its evidence. `K` accepts it
as it stands; `Enter` opens the verdict's form beside its YAML: `accept`,
`reject` with the reason, or `change`, the proposed decision prefilled with
each message's disposition and reason to edit, checked by the policy's own
checks on every edit. Each verdict is written through the review and
annotation files, and a correction is kept as a curation example. A
proposal without a decision is never accepted, only changed. The menu
(`m`) also changes the proposal where its messages are: its trajectory opens
in the conversation viewer with the proposal's dispositions as a draft in
place of the refinement's (the first line says so); `S`, `X`, `D` and `U`
change a message's disposition in the draft, with a reason, and write
nothing; `W` writes the change as your decision through the verdict's save,
the proposal's admission and reason kept, and the correction is kept as a
curation example as from the form. The menu also grades the trajectory as a
person, kept apart from a model's grades.

With the policies in focus, the pane below shows the selected policy's
problems, its queue's counts, its released decision model and each
calibration: the model it bound, how many labelled trajectories it was
measured on, false acceptance and false rejection, admission and
disposition agreement, each with its interval (unmeasured when nothing was
counted), and the criteria it fell short of. A grading policy lists where a
person's and a model's grades disagree. `Enter` edits the policy beside its
YAML, checked as `splinter curation check` checks it and saved whole or not
at all. `Y` (`:accept-routine`) accepts every proposal no person must
review; the menu names how many and the calibration they rest on.

`B` (`:batch`) opens a batch of proposals or grades over the trials marked
in the Trials or Trajectories view (`c`), else the trajectory selected in
the Trajectories view, else every trial of the stage in view (narrowed by a
filter in the trials filter grammar): the policy, the model its role is
bound to (a curation policy's released decision model when left blank) and
how many are asked at once. The form shows how many trajectories it asks
about and how many were decided before; each chosen trial is named by the
slot its own pass recorded it in, so a stage that ran several passes batches
the trial it was asked for; saved, it starts as a detached job
and the workbench goes to its run, which shows its progress. The Curation
view stores what the batch has committed each time it reads, so its
proposals are queued as they are made; a batch that stops continues when it
is started again, asking about no trajectory twice.

A batch not finished is listed under the review queue from its run's state
alone, which the view only reads: how many of its trajectories are done, how
many failed (the first of them named, with why), and where it stands:
`running` while a controller holds its run, `stalled` when none does (start
it again to continue), `failed` when its stage ended with failed items. A
total its inputs no longer give is shown as unknown, never `0`. The policies'
menu (`m`) shows the newest batch's run in the Runs view.

## Training curves

`Enter` on a training stage of the stage tree, or `5`, shows its curves; `5`
picks the run's first training stage. They are read from the progress
frames the stage keeps: from its product once it is committed, from its
working directory while it trains (the view follows the file as it grows,
reading only what was appended). The plot draws, per column, the span from
the smallest to the largest value and the mean, so a one-step spike stays
visible at any width; a column whose values brain could not represent
(sent as `null`) is marked as a gap, never drawn as `0`. The checkpoints
brain evaluated are marked on the axis and the step whose checkpoint became
the candidate is drawn as a vertical line, once the stage is committed. `x`
plots by wall clock instead of by step; a job restarted after a crash
carries the clock on from where the job before it stopped. A long run is
kept in bounded memory: the latest steps exactly, older ones folded into
buckets that keep their minimum, maximum, mean and gaps.

A long conversation is read part by part and drawn by viewport, so its
first steps show while the rest is read. A value nobody measured is drawn
`n/m`, one being read `...`, one that cannot be known `?`, and one whose
last refresh failed carries `~`; none is ever drawn as `0`. Text from a
trajectory or a tool is drawn with its escape and control sequences
removed.

## Finding and filtering

`/` searches the focused pane as you type, `n` and `N` go to the next and
previous match. `f` filters its rows as the filter parses, and says where
it does not (`Esc` puts back the filter that was in force). A filter is
terms that must all hold: a word the row contains, or `field OP value` with
`:` (contains), `=`, `!=`, `>`, `>=`, `<`, `<=`, a leading `!` negating it.
Durations take `ms`, `s`, `m` or `h`, counts `k` or `M`:

```text
passed:no status:graded
reward>=0.5 duration<2m !model:teacher
```

A trial without the value (an ungraded trial's reward) satisfies no
comparison. `review=rejected` keeps the trials (or records) whose standing
review decision is a rejection; `review` is `approved`, `rejected`, `note`
or `none`. `o` sorts by the next column and `O` reverses; a click on a
column's header sorts by it, a second click reverses. Values that are
absent sort last either way.

## The mouse

A click selects, a double click opens, a right click (or `m`) lists what
the selection supports, the wheel scrolls the pane under the pointer. The
border between two panes can be dragged; a double click puts it back. A
click acts on what was drawn where it landed, never on a row that has
moved since. `--no-mouse` leaves the mouse to the terminal.

## Commands

`:` takes a command: `:sort reward desc`, `:filter passed:yes`, `:search
vim`, `:new` (the new-run form), `:task` (the new-task form), `:import` (the import form), `:config` (the project's configuration), a view's name (`:capabilities`, `:tasks`, `:runs`, `:trials`, `:conversation`, `:events`,
`:training`, `:overview`, `:evaluations`, `:models`, `:jobs`, `:datasets`), `:dataset [FILE]`, `:snapshots
[ID]`, `:snapshot-export ID DIR`, `:record ID SPLIT LINE` (the [dataset builder](#the-dataset-builder)),
`:release-export DIR`, `:release-merge DIR`, `:release-gguf TIER DIR`, `:publish REPO`, `:rollback ALIAS` ([releasing](#releasing-from-the-models-view)), `:evaluate CAPABILITY` ([candidates](#what-a-candidate-was-trained-with)), `:back`,
`:forward`, `:raw`, `:axis`, `:help`, `:q`.

A line of several words whose first is no command is a sentence, read as
`splinter "SENTENCE"` reads it (the model playing the router role):
`:what has the vim run learned` or `:add the manual as a source`. A command
the router settles on runs as a detached job of the state root, which the
jobs view (`8`) follows; a reading it is unsure of, or one that cancels a
run or needs the network, is asked back with each candidate's command, and
nothing runs. A read-only session routes no sentence.

`:save NAME` keeps the trials of the stage in focus, under the filter and
sort in force, as the project's saved view `views/NAME.yaml`
(`splinter.view/v1`, as `splinter query view save` writes it). A view
filters in the trial filter grammar of `splinter query trials`, so a filter
term without a form there (a bare word, a reward, a quoted value) is refused
by name. `:saved` lists the project's views (and the files that do not
load), and `:saved NAME` runs one across the runs it names, as `splinter
query view run` does; neither changes anything.

`:loop DIR`, `:study STUDY DIR` and `:probe RUN` show what a loop, a study
and a probe left behind, as `splinter query loop`, `query study` and `query
probe` print them: each generation with its release, champion and readings;
each study arm with its axis values and evaluations; a probe's knob against
the run it forked, with each evaluation's change. Paths are the project's.
`:compute` shows the compute of the run in focus as `splinter query compute`
prints it: the jobs that ran its controller with every attempt, its training
stages' devices and time, the brain servers it reached and its baseline
hardware record; a kind it has no record of says why, never `0`.

## Terminals

The workbench needs a terminal of at least 40 columns and 10 rows, and says
so on a smaller one; columns that do not fit are left out, the least
important first. A terminal that stops reading (a stalled SSH session)
stalls nothing else: frames are dropped, and the next is drawn whole.
`Ctrl+z` suspends it to the shell. The terminal is given back on exit, on a
crash and on `SIGTERM`. Standard output must be a terminal; `splinter status
RUN` prints a run's stages anywhere.
