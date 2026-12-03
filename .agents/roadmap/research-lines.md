<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Research lines

Scope: the state of every research programme Splinter carries (its design, registrations and results are kept in `.agents/research/`), and the software each one still needs from Splinter.

## Status

Each line's design, pre-registrations (`.agents/research/prereg/`) and
results are a record in `.agents/research/<line>.md`; this ledger holds only
where each line stands. Results so far: the loop runs end to end on real
models, and one signed generalisation result exists (distillation from a
verified teacher, tier c, +0.383); no teacher-free arm has beaten that
champion.

| Line | Record | State |
|---|---|---|
| Experience to competence | `experience-to-competence.md` | ran; open items need GPU runs (teacher-free arms, forgetting, repair yield, cross-domain exam) |
| Generic learning loop E0-E8 | `generic-learning.md` | E0-E3 and E8 ran; E4 failed its gate; E5 not run |
| Source to transfer | `source-to-transfer.md` | generations 1-3 and seed replicates ran (2026-11-27/28) |
| Recursive improvement (flywheel paper) | `recursive-improvement.md` | measured; the paper revision is open |
| Learning methods (toy world) | `learning-methods.md` | CPU results recorded |
| Speech | `speech.md` | through brain's API only; milestones M0-M4 recorded |
| Research-to-stack (RS-P1..P16) | `research-upgrades.md` | power planning, pilot labels, hidden-suite kill rates at admission, pass-rate sampling and the canary generator are built; the rest is not started |
| Fast continuous learning (CL-P1..P7) | `continual-learning.md` | CL-P1's matrix and `splinter eval matrix` are built; the rest is not started |
| Generalized autonomous learning | `generalized-autonomous-learning.md` | planned |
| Environment-supervised acquisition | `environment-supervised-acquisition.md` | planned |
| Rule acquisition | `rule-acquisition.md` | planned; pilot 1 is CPU work |
| Compact reasoning | `compact-reasoning.md` | pilots only |
| Problem state | `problem-state.md` | designed, not built |
| Voice agent paper | `voice-agent-paper-materials.md`, roadmap `voice-agent-paper.md` | see that ledger |

## Finish for release

- [ ] Two load-sensitive test flakes:
  `crates/pipelines/tests/it/solve_concurrency.rs`
  (`a_remote_model_is_asked_up_to_the_configured_width_at_once`, timing) and
  `crates/sandbox/tests/it/distributed_plan.rs`
  (`a_retry_writes_its_own_plan_naming_the_same_job`, ETXTBSY from a spawn
  racing a just-written executable). Acceptance: 20 consecutive parallel
  workspace runs without either failing.
- [ ] GL-P2 min-cost selection: rank a task's verified passes by total
  completion tokens within the student's budget (today
  `--max-passes-per-task` ranks by least reasoning per action).
- [ ] GL-P4 per-action advantages `V(s_{t+1}) - V(s_t)` carried on the
  policy-gradient view's records (it already writes one record per action).
- [ ] CL-P1 the continual matrix: fill cells from exam reports and add the
  base arm so forward transfer exists beyond the first suite.

## Needs a GPU run or hardware

- Every experiment of the table above, each registered before its run and
  judged by the separate examiner on a sealed exam.

## Not started (outside this release)

- GL-P1 the same-observation invariant as a typed record property; GL-P3
  branch values and decisive-step search; GL-P5/P8 start-state practice;
  GL-P6 the importance-ratio diagnostic.
- RS-P2..P16 and CL-P2..P7 beyond what is built (see their records).
