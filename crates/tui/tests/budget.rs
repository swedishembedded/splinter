// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces that stay responsive
// over projects of any size, for its clients. If your team needs expertise
// in fast data-heavy terminal software, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a frame costs what is on screen, not what the project holds. Over
//! a synthetic project far larger than a screen (hundreds of runs, a stage
//! of tens of thousands of trials, a conversation of thousands of steps, a
//! training stage of a hundred thousand steps, thousands of findings, ten
//! thousand tasks with the most attempts one keeps, a review queue of ten
//! thousand proposals), every
//! view is reduced and drawn within a budget a person does not notice; the
//! median of several frames is held to it, so one slow frame on a shared
//! machine does not decide. Timing holds only in the release profile.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use splinter_app::history::Sample;
use splinter_app::ids::View;
use splinter_app::input::Key;
use splinter_app::model::{
    Conversation, Curation, CurveSource, Evidence, Finding, Inventory, Origin, Overview,
    PolicyKind, PolicyRow, ProposalView, ProposedMessage, QueueRow, ReadSource, Role, RunId,
    RunProgress, RunStatus, RunSummary, Series, Severity, Stage, StageCounts, StageState, Step,
    TaskAttempt, TaskRow, TrainingCurves, TrialKey, TrialRow, Verdict, MAX_TASK_ATTEMPTS,
};
use splinter_app::value::{Reading, Slot};
use splinter_app::{reduce, Event, Model, State};
use splinter_tui::{render, HitMap};

/// What a frame (one event reduced, the screen drawn) may cost.
const FRAME_BUDGET: Duration = Duration::from_millis(50);
const RUNS: usize = 400;
const TRIALS: u32 = 20_000;
const STEPS: usize = 4_000;
const TRAINING_STEPS: u64 = 100_000;
const FINDINGS: usize = 4_000;
const TASKS: usize = 10_000;
const QUEUED: usize = 10_000;

fn run(i: usize) -> RunId {
    RunId(format!("runs/r{i:04}"))
}

fn stage(key: &str, operation: &str, has_trials: bool) -> Stage {
    Stage {
        key: key.into(),
        operation: Some(operation.into()),
        state: StageState::Completed,
        origin: Origin::Computed,
        product: None,
        error: None,
        slots: Vec::new(),
        has_trials,
        interactive: false,
        sealed: false,
    }
}

fn model() -> Model {
    let first = run(0);
    let mut model = Model {
        runs: Slot::Ready(
            (0..RUNS)
                .map(|i| RunSummary {
                    id: run(i),
                    recipe: Reading::Measured("vim".into()),
                    progress: RunProgress::Finished,
                    stages: StageCounts {
                        total: 3,
                        completed: 3,
                        ..StageCounts::default()
                    },
                    source: Reading::Measured(ReadSource::Files),
                })
                .collect(),
        ),
        ..Model::default()
    };
    model.stages.insert(
        first.clone(),
        Slot::Ready(vec![
            stage("local", "attempt.collect", true),
            stage("lora", "model.train", false),
        ]),
    );
    let key = |n: u32| TrialKey {
        run: first.clone(),
        stage: "local".into(),
        pass: "local".into(),
        task: format!("train/{n:05}"),
        slot: n % 4,
        attempt: 0,
    };
    model.trials.insert(
        (first.clone(), "local".into()),
        Slot::Ready(
            (0..TRIALS)
                .map(|n| TrialRow {
                    key: key(n),
                    status: "graded".into(),
                    passed: Some(n % 3 == 0),
                    score: Reading::Measured(f64::from(n % 3)),
                    seconds: Reading::Measured(f64::from(n % 600)),
                    tokens: Reading::Unmeasured,
                    model: Some("brain:student".into()),
                    agent: "sven".into(),
                    started: None,
                    vetoes: Vec::new(),
                    has_trace: true,
                    files: Vec::new(),
                    reviews: Vec::new(),
                })
                .collect(),
        ),
    );
    model.conversations.insert(
        key(0),
        Conversation {
            steps: (0..STEPS)
                .map(|i| Step {
                    index: i,
                    id: i.to_string(),
                    role: if i % 2 == 0 { Role::User } else { Role::Agent },
                    model: None,
                    text: "a step that says enough to wrap across a line or two of the pane"
                        .repeat(3),
                    reasoning: None,
                    calls: Vec::new(),
                    intervention: None,
                    after_intervention: None,
                    raw_json: "{}".into(),
                    raw_yaml: "{}".into(),
                })
                .collect(),
            total: Some(STEPS),
            error: None,
        },
    );
    let mut loss = Series {
        name: "loss".into(),
        history: Default::default(),
    };
    for step in 1..=TRAINING_STEPS {
        loss.history.push(Sample {
            step,
            elapsed: Some(step as f64),
            value: (step % 997 != 0).then(|| 1.0 / step as f64),
        });
    }
    model.trainings.insert(
        (first.clone(), "lora".into()),
        Slot::Ready(TrainingCurves {
            source: CurveSource::Working,
            file: None,
            frames: TRAINING_STEPS,
            unreadable: 0,
            jobs: 1,
            last_step: Some(TRAINING_STEPS),
            steps: Some(TRAINING_STEPS),
            series: vec![loss],
            dropped: 0,
            selected_step: None,
            checkpoints: (1..=100).map(|i| i * 1000).collect(),
        }),
    );
    model.overview = Slot::Ready(Overview {
        runs: (0..RUNS)
            .map(|i| RunStatus {
                id: run(i),
                verdict: Some(Verdict::Complete),
                reason: Some("every stage committed".into()),
                action: None,
                committed: 3,
                total: 3,
                running: Vec::new(),
            })
            .collect(),
        findings: (0..FINDINGS)
            .map(|i| Finding {
                run: run(i % RUNS),
                severity: Severity::Note,
                rule: format!("rule-{i}"),
                text: "an evaluation decided on its held-out tasks".into(),
                evidence: Evidence::Attempts("local".into()),
            })
            .collect(),
        ..Overview::default()
    });
    let tasks: Vec<TaskRow> = (0..TASKS)
        .map(|i| TaskRow {
            collection: "tasks".into(),
            collection_file: "collections/tasks.yaml".into(),
            manifest: None,
            id: format!("train/{i:05}"),
            name: format!("task {i}"),
            family: Some(format!("family-{}", i % 40)),
            split: Some("train".into()),
            revision: "0123456789ab".into(),
            validation: None,
            attempts: Reading::Measured(i as u64 % 7),
            passes: Reading::Measured(i as u64 % 3),
        })
        .collect();
    let attempts = (0..MAX_TASK_ATTEMPTS)
        .map(|i| TaskAttempt {
            trial: TrialKey {
                run: run(i % RUNS),
                stage: "local".into(),
                pass: "local".into(),
                task: tasks[0].id.clone(),
                slot: i as u32,
                attempt: 0,
            },
            status: "graded".into(),
            passed: Some(i % 2 == 0),
            has_trace: true,
            review: None,
            interactive: false,
        })
        .collect();
    model.inventory = Slot::Ready(Inventory {
        attempts: [(tasks[0].id.clone(), attempts)].into_iter().collect(),
        tasks,
        ..Inventory::default()
    });
    model.curation = Slot::Ready(curation(&first));
    model
}

/// A curation policy whose queue holds [`QUEUED`] proposals.
fn curation(run: &RunId) -> Curation {
    let queued = (0..QUEUED)
        .map(|i| QueueRow {
            policy: "vim-sft".into(),
            trace: format!("{i:064x}"),
            trial: TrialKey {
                run: run.clone(),
                stage: "local".into(),
                pass: "local".into(),
                task: format!("train/{i:05}"),
                slot: 0,
                attempt: 0,
            },
            slot: format!("local/train/{i:05}/0"),
            group: "needs-person".into(),
            person: None,
            proposal: Some(ProposalView {
                id: format!("{i:064x}"),
                admission: Some("approve".into()),
                objectives: vec!["sft".into()],
                reason: "the verifier passed it".into(),
                needs_person: false,
                binding: "brain:Qwen/Qwen3-4B".into(),
                problems: Vec::new(),
                messages: vec![ProposedMessage {
                    step: 2,
                    disposition: "context-only".into(),
                    reason: "unused".into(),
                }],
                decision: String::new(),
            }),
            routing: vec!["its model is not calibrated well enough".into()],
            grades: Vec::new(),
        })
        .collect();
    Curation {
        policies: vec![PolicyRow {
            name: "vim-sft".into(),
            file: "policies/vim-sft.yaml".into(),
            kind: PolicyKind::Curation,
            version: Some(1),
            problems: Vec::new(),
            counts: [("needs-person".to_owned(), QUEUED)].into_iter().collect(),
            routine: 0,
            calibrations: Vec::new(),
            released: None,
            disagreements: Vec::new(),
        }],
        queues: [("vim-sft".to_owned(), queued)].into_iter().collect(),
        batches: Vec::new(),
        imported: 0,
        problems: Vec::new(),
    }
}

/// The median cost of `frames` frames, each one key reduced and the screen
/// drawn.
fn median_frame(
    state: &mut State,
    model: &Model,
    terminal: &mut Terminal<TestBackend>,
    key: Key,
) -> Duration {
    let mut hits = HitMap::default();
    let mut costs: Vec<Duration> = (0..9)
        .map(|_| {
            let started = Instant::now();
            reduce(
                state,
                model,
                Event::Key(key),
                Instant::now(),
                &mut Vec::new(),
            );
            terminal
                .draw(|f| render(f, state, model, &mut hits))
                .unwrap();
            started.elapsed()
        })
        .collect();
    costs.sort();
    costs[costs.len() / 2]
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "a frame's cost is held to its budget only in the release profile"
)]
fn every_view_of_a_large_project_draws_within_its_budget() {
    let model = model();
    let mut state = State::new(true);
    let mut terminal = Terminal::new(TestBackend::new(200, 60)).unwrap();
    reduce(
        &mut state,
        &model,
        Event::Resize {
            width: 200,
            height: 60,
        },
        Instant::now(),
        &mut Vec::new(),
    );
    reduce(
        &mut state,
        &model,
        Event::Data,
        Instant::now(),
        &mut Vec::new(),
    );
    for (view, key) in [
        (View::Overview, Key::ch('0')),
        (View::Tasks, Key::ch('t')),
        (View::Runs, Key::ch('1')),
        (View::Trials, Key::ch('2')),
        (View::Conversation, Key::ch('3')),
        (View::Training, Key::ch('5')),
        (View::Trajectories, Key::ch('y')),
        (View::Curation, Key::ch('u')),
    ] {
        reduce(
            &mut state,
            &model,
            Event::Key(key),
            Instant::now(),
            &mut Vec::new(),
        );
        if view == View::Conversation {
            state.location.trial = model.conversations.keys().next().cloned();
        }
        if view == View::Curation {
            state.focus = splinter_app::ids::Pane::Queue;
        }
        assert_eq!(state.view(), view);
        for (what, key) in [("moving down", Key::ch('j')), ("paging", Key::ctrl('f'))] {
            let cost = median_frame(&mut state, &model, &mut terminal, key);
            assert!(
                cost <= FRAME_BUDGET,
                "{view:?}, {what}: a frame cost {cost:?}, over {FRAME_BUDGET:?}"
            );
        }
    }
}
