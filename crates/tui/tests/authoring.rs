// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches verified cell by cell,
// for its clients. If your team needs expertise in testing terminal
// software, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: what the authoring views draw, cell by cell, on a test backend: the
//! project's configuration as a form beside its YAML with every problem of
//! its check, and the Tasks view with the selected task's attempts across
//! runs, at small, medium and wide sizes, with columns dropped by priority;
//! and the hit map naming what was drawn where.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Instant;

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use splinter_app::control::Outcome;
use splinter_app::document::{DocField, DocumentKind};
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Hit, Key};
use splinter_app::value::Slot;
use splinter_app::{reduce, Event, Model, State};
use splinter_tui::{render, HitMap};

struct Screen {
    state: State,
    model: Model,
    hits: HitMap,
    lines: Vec<String>,
}

impl Screen {
    fn new(model: Model, width: u16, height: u16) -> Self {
        let mut screen = Self {
            state: State::new(false),
            model,
            hits: HitMap::default(),
            lines: Vec::new(),
        };
        screen.event(Event::Resize { width, height });
        screen.event(Event::Data);
        screen
    }

    fn event(&mut self, event: Event) {
        reduce(
            &mut self.state,
            &self.model,
            event,
            Instant::now(),
            &mut Vec::new(),
        );
        let (width, height) = self.state.size;
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        let (state, model, hits) = (&self.state, &self.model, &mut self.hits);
        terminal.draw(|f| render(f, state, model, hits)).unwrap();
        let buffer = terminal.backend().buffer();
        self.lines = (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol().to_owned())
                    .collect()
            })
            .collect();
    }

    fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// Where `needle` is drawn: (column, row).
    fn find(&self, needle: &str) -> Option<(u16, u16)> {
        self.lines.iter().enumerate().find_map(|(y, line)| {
            line.find(needle)
                .map(|byte| (line[..byte].chars().count() as u16, y as u16))
        })
    }
}

fn empty_project() -> Model {
    Model {
        runs: Slot::Ready(Vec::new()),
        ..Model::default()
    }
}

#[test]
fn the_configuration_form_draws_its_fields_beside_the_document_and_every_problem() {
    for (width, height) in [(60, 20), (100, 30), (180, 45)] {
        let mut s = Screen::new(empty_project(), width, height);
        s.event(Event::Key(Key::ch('p')));
        s.event(Event::Controlled(Outcome::DocumentOpened {
            kind: DocumentKind::ProjectConfig,
            text: Ok("schema: splinter.project/v1\nruns: []\n".into()),
            fields: vec![
                DocField::new(&["runs"], "list of paths", "the run roots", true),
                DocField::new(&["state"], "path", "the state root", false),
            ],
            origin: "splinter.yaml".into(),
        }));
        let generation = match &s.state.mode {
            splinter_app::state::Mode::Document(form) => form.generation,
            other => panic!("no form: {other:?}"),
        };
        s.event(Event::Controlled(Outcome::DocumentChecked {
            generation,
            problems: vec![
                "runs names no run root".into(),
                "unknown field models".into(),
            ],
            preview: Vec::new(),
        }));
        let text = s.text();
        for shown in [
            "Project configuration of splinter.yaml",
            "runs: list of paths = []",
            "state: path = (not set)",
            "schema: splinter.pro",
            "2 problem(s):",
            "runs names no run root",
            "unknown field models",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        // The document's text is where the mouse puts the cursor.
        let (x, y) = s.find("schema: splinter").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Text { line: 0, column: 0 }),
            "{width}x{height}"
        );
    }
}

fn tasks_project() -> Model {
    use splinter_app::model::{
        CollectionRow, Inventory, ProposalRow, ProposalStanding, RunId, TaskAttempt, TaskRow,
        TrialKey,
    };
    use splinter_app::value::Reading;
    let task = |id: &str, family: Option<&str>, tried: u64| TaskRow {
        collection: "vim".into(),
        collection_file: "collections/vim.yaml".into(),
        manifest: None,
        id: id.into(),
        name: id.into(),
        family: family.map(str::to_owned),
        split: Some("train".into()),
        revision: "0123456789ab".into(),
        validation: None,
        attempts: Reading::Measured(tried),
        passes: Reading::Measured(tried / 2),
    };
    let attempt = |slot: u32, passed: bool| TaskAttempt {
        trial: TrialKey {
            run: RunId("runs/vim".into()),
            stage: "local".into(),
            pass: "local".into(),
            task: "train/a".into(),
            slot,
            attempt: 0,
        },
        status: "graded".into(),
        passed: Some(passed),
        has_trace: true,
        review: None,
        interactive: false,
    };
    Model {
        runs: Slot::Ready(Vec::new()),
        inventory: Slot::Ready(Inventory {
            collections: vec![CollectionRow {
                file: "collections/vim.yaml".into(),
                name: Some("vim".into()),
                tasks: 2,
                error: None,
            }],
            tasks: vec![
                TaskRow {
                    validation: Some(splinter_app::model::ValidationMark {
                        valid: false,
                        current: true,
                        at: "2026-12-14T12:00:00Z".into(),
                        failed: vec!["files: the verifier tests/test.sh is missing".into()],
                    }),
                    ..task("train/a", Some("files"), 2)
                },
                task("train/b", None, 0),
            ],
            attempts: [(
                "train/a".to_owned(),
                vec![attempt(0, true), attempt(1, false)],
            )]
            .into_iter()
            .collect(),
            awaiting_review: Reading::Measured(2),
            unread: Vec::new(),
            proposals: vec![ProposalRow {
                proposal: "aa110123456789abcdef".into(),
                id: "train/sort".into(),
                family: Some("text".into()),
                origin: "../harbor".into(),
                standing: ProposalStanding::Proposed,
                path: "records/proposals/aa11/task".into(),
            }],
            proposals_unread: None,
        }),
        ..Model::default()
    }
}

#[test]
fn the_tasks_view_lists_tasks_and_the_selected_ones_attempts_across_runs() {
    for (width, height) in [(50, 14), (100, 30), (180, 45)] {
        let mut s = Screen::new(tasks_project(), width, height);
        s.event(Event::Key(Key::ch('t')));
        s.event(Event::Key(Key::ch('c')));
        assert_eq!(s.state.view(), View::Tasks);
        let text = s.text();
        for shown in [
            "Tasks (2)",
            "+ train/a",
            "train/b",
            "tries",
            "valid",
            "Attempts at train/a",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        // The attempts share their half with the proposed tasks.
        if width >= 180 {
            assert!(text.contains("not valid: files: the verifier"), "{text}");
        }
        // Columns go by priority as the terminal narrows.
        assert_eq!(text.contains("revision"), width >= 100, "{width}: {text}");
        assert_eq!(text.contains("collection"), width >= 100, "{width}: {text}");
        let (x, y) = s.find("train/b").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Row {
                pane: Pane::Tasks,
                row: RowId::Task("vim".into(), "train/b".into()),
            }),
            "{width}x{height}"
        );
        let (x, y) = s
            .find("#1.0")
            .unwrap_or_else(|| s.find("runs/vim").unwrap());
        assert!(
            matches!(
                s.hits.at(x, y),
                Some(Hit::Row { pane: Pane::TaskAttempts, row: RowId::Trial(t) }) if t.task == "train/a"
            ),
            "{width}x{height}: {:?}",
            s.hits.at(x, y)
        );
    }
}

#[test]
fn the_tasks_view_shows_the_proposed_tasks_beside_the_attempts() {
    for (width, height) in [(80, 24), (180, 45)] {
        let mut s = Screen::new(tasks_project(), width, height);
        s.event(Event::Key(Key::ch('t')));
        let text = s.text();
        for shown in ["Proposed tasks", "train/sort", "proposed", "1 to decide"] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        let (x, y) = s.find("train/sort").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Row {
                pane: Pane::Proposals,
                row: RowId::Proposal("aa110123456789abcdef".into()),
            }),
            "{width}x{height}"
        );
    }
}

#[test]
fn the_new_task_form_draws_the_id_above_its_fields_and_document() {
    for (width, height) in [(60, 20), (100, 30), (180, 45)] {
        let mut s = Screen::new(tasks_project(), width, height);
        s.event(Event::Key(Key::ch('t')));
        s.event(Event::Key(Key::ch('T')));
        s.event(Event::Controlled(Outcome::DocumentOpened {
            kind: DocumentKind::NewTask(String::new()),
            text: Ok("schema: splinter.task/v1\ninstruction: ''\n".into()),
            fields: vec![DocField::new(
                &["instruction"],
                "text",
                "what the agent is asked",
                false,
            )],
            origin: "collections/tasks.yaml".into(),
        }));
        for c in "train/a".chars() {
            s.event(Event::Key(Key::ch(c)));
        }
        let text = s.text();
        for shown in [
            "New task",
            "Task id",
            "train/a_",
            "instruction: text",
            "schema: splinter.ta",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        let (x, y) = s.find("schema: splinter").unwrap();
        assert_eq!(s.hits.at(x, y), Some(&Hit::Text { line: 0, column: 0 }));
    }
}

#[test]
fn an_empty_project_opens_on_its_overview_and_what_can_be_done_next() {
    use splinter_app::model::{Inventory, Overview};
    use splinter_app::value::Reading;
    for (width, height) in [(60, 20), (100, 30), (180, 45)] {
        let model = Model {
            runs: Slot::Ready(Vec::new()),
            overview: Slot::Ready(Overview::default()),
            inventory: Slot::Ready(Inventory {
                awaiting_review: Reading::Measured(0),
                ..Inventory::default()
            }),
            ..Model::default()
        };
        let s = Screen::new(model, width, height);
        assert_eq!(s.state.view(), View::Overview);
        let text = s.text();
        for shown in [
            "Project and what can be done next",
            "no task yet",
            "Create a task",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        assert_eq!(
            text.contains("Learn from documents"),
            height >= 30,
            "{text}"
        );
        let (x, y) = s.find("Create a task").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Row {
                pane: Pane::Next,
                row: RowId::Next("create-task"),
            }),
            "{width}x{height}"
        );
        // The runs and findings keep their border below it.
        assert_eq!(s.hits.splitters().count(), 1);
    }
}

#[test]
fn the_capabilities_view_shows_each_status_and_the_selected_ones_evidence() {
    use splinter_app::model::{CapabilityEvidence, CapabilityRow, EvidenceKind, RunId};
    for (width, height) in [(60, 20), (100, 30), (180, 45)] {
        let model = Model {
            runs: Slot::Ready(Vec::new()),
            capabilities: Slot::Ready(vec![CapabilityRow {
                name: "greet".into(),
                description: Some("Greet as asked.".into()),
                evaluations: vec!["collections/held.yaml".into()],
                status: Some("improvement-measured".into()),
                why: "lora improved on its evaluation collections".into(),
                evidence: vec![CapabilityEvidence {
                    kind: EvidenceKind::Evaluation,
                    run: Some(RunId("runs/vim".into())),
                    stage: "eval-lora".into(),
                    text: "evaluation on 4 tasks: improved, 75% against 25%".into(),
                }],
            }]),
            ..Model::default()
        };
        let mut s = Screen::new(model, width, height);
        s.event(Event::Key(Key::ch('a')));
        assert_eq!(s.state.view(), View::Capabilities);
        let text = s.text();
        for shown in [
            "Capabilities (1)",
            "greet",
            "improvement-measured",
            "Evidence for greet",
            "evaluation",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        let (x, y) = s.find("improvement-measured").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Row {
                pane: Pane::Capabilities,
                row: RowId::Capability("greet".into()),
            })
        );
        let (x, y) = s.find("runs/vim").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Row {
                pane: Pane::Evidence,
                row: RowId::Evidence(0),
            })
        );
    }
}

fn trajectories_project() -> Model {
    use splinter_app::model::{RunId, TrajectoriesAt, TrajectoryPage, TrajectoryRow, TrialKey};
    let row = |task: &str, verification: &str, refinement: &str| TrajectoryRow {
        key: TrialKey {
            run: RunId("runs/vim".into()),
            stage: "attempts".into(),
            pass: "attempts".into(),
            task: task.into(),
            slot: 0,
            attempt: 0,
        },
        slot: format!("attempts/{task}/0"),
        family: Some("edit".into()),
        capabilities: vec!["vim".into()],
        agent: "sven".into(),
        model: Some("brain:Qwen/Qwen3-4B".into()),
        status: "passed".into(),
        verification: verification.into(),
        review: Some("approved".into()),
        datasets: vec!["sft".into()],
        interventions: Some(1),
        refinement: refinement.into(),
        has_trace: true,
    };
    let mut model = Model::default();
    model.trajectories.insert(
        TrajectoriesAt::default(),
        Slot::Ready(TrajectoryPage {
            rows: vec![
                row("train/a", "passed", "verified"),
                row("train/b", "failed", "draft"),
            ],
            offset: 0,
            total: 2,
            batches: Vec::new(),
        }),
    );
    model
}

#[test]
fn marked_trajectories_and_a_counterfactual_batchs_progress_are_drawn_in_the_trajectories_view() {
    use splinter_app::model::{BatchRow, BatchState, RunId, TrajectoriesAt};

    let batch = |id: &str, state, done| BatchRow {
        id: id.into(),
        kind: "apply",
        run: RunId(format!("runs/counterfactuals/{id}")),
        state,
        total: Some(3),
        done,
        running: 1,
        failed: 0,
        failures: Vec::new(),
    };
    for (width, height) in [(50, 14), (100, 30), (180, 45)] {
        let mut model = trajectories_project();
        let Some(Slot::Ready(page)) = model.trajectories.get_mut(&TrajectoriesAt::default()) else {
            panic!("no page");
        };
        page.batches = vec![
            batch("0123456789abcdef", BatchState::Running, 1),
            batch("fedcba9876543210", BatchState::Finished, 3),
        ];
        let mut s = Screen::new(model, width, height);
        s.event(Event::Key(Key::ch('y')));
        for key in ['g', 'g', 'c'] {
            s.event(Event::Key(Key::ch(key)));
        }
        let text = s.text();
        // The marked trajectory says so before its name; the other does not.
        assert!(text.contains("+ train/a#0.0"), "{width}x{height}\n{text}");
        assert!(!text.contains("+ train/b"), "{width}x{height}\n{text}");
        // A running batch shows how far it has come, a finished one (whose
        // results are stored) none; the title keeps what fits.
        if width >= 100 {
            assert!(
                text.contains("cf batch 01234567 (apply): 1 of 3 done, 0 failed, running"),
                "{width}x{height}\n{text}"
            );
        }
        assert!(!text.contains("fedcba98"), "{width}x{height}\n{text}");
        let (x, y) = s.find("train/a#0.0").unwrap();
        assert!(
            matches!(
                s.hits.at(x, y),
                Some(Hit::Row { pane: Pane::Trajectories, row: RowId::Trial(t) }) if t.task == "train/a"
            ),
            "{width}x{height}: {:?}",
            s.hits.at(x, y)
        );
    }
}

#[test]
fn the_trajectories_view_lists_every_trajectory_with_where_its_page_lies() {
    for (width, height) in [(50, 14), (100, 30), (180, 45)] {
        let mut s = Screen::new(trajectories_project(), width, height);
        s.event(Event::Key(Key::ch('y')));
        assert_eq!(s.state.view(), View::Trajectories);
        let text = s.text();
        for shown in [
            "Trajectories (2) 1-2 of 2",
            "train/a#0.0",
            "train/b#0.0",
            "refinement",
            "verified",
            "draft",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        // Columns go by priority as the terminal narrows.
        assert_eq!(text.contains("runs/vim"), width >= 100, "{width}: {text}");
        assert_eq!(text.contains("capability"), width >= 180, "{width}: {text}");
        let (x, y) = s.find("train/b#0.0").unwrap();
        assert!(
            matches!(
                s.hits.at(x, y),
                Some(Hit::Row { pane: Pane::Trajectories, row: RowId::Trial(t) }) if t.task == "train/b"
            ),
            "{width}x{height}: {:?}",
            s.hits.at(x, y)
        );
    }
}
