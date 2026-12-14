// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A small model, and a session that drives the reducer over it.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use splinter_app::ids::{Pane, RowId};
use splinter_app::input::{Key, KeyCode, MouseAction};
use splinter_app::model::{
    Conversation, EventRow, Origin, ReadSource, Role, RunId, RunProgress, RunSummary, Stage,
    StageCounts, StageState, Step, ToolCall, TrialKey, TrialRow,
};
use splinter_app::value::{Reading, Slot};
use splinter_app::{reduce, Effect, Event, Model, State, Subscription};

pub const RUN: &str = "runs/alpha";
pub const STAGE: &str = "local";

pub fn run_id() -> RunId {
    RunId(RUN.into())
}

pub fn key(task: &str, slot: u32) -> TrialKey {
    TrialKey {
        run: run_id(),
        stage: STAGE.into(),
        pass: STAGE.into(),
        task: task.into(),
        slot,
        attempt: 0,
    }
}

pub fn trial(task: &str, slot: u32, score: Option<f64>) -> TrialRow {
    TrialRow {
        key: key(task, slot),
        status: if score.is_some() {
            "graded".into()
        } else {
            "model_error".into()
        },
        passed: score.map(|s| s >= 1.0),
        score: Reading::from_option(score),
        seconds: Reading::Measured(60.0 + f64::from(slot)),
        tokens: Reading::Unmeasured,
        model: Some("brain:student".into()),
        agent: "sven 5.9.2".into(),
        started: None,
        vetoes: Vec::new(),
        has_trace: true,
        files: Vec::new(),
        reviews: Vec::new(),
    }
}

fn stage(key: &str, has_trials: bool) -> Stage {
    Stage {
        key: key.into(),
        operation: None,
        state: StageState::Completed,
        origin: Origin::Computed,
        product: Some("0123456789ab".into()),
        error: None,
        slots: if has_trials {
            vec![("finished".into(), 5)]
        } else {
            Vec::new()
        },
        has_trials,
        interactive: false,
        sealed: false,
    }
}

pub fn summary(id: &str) -> RunSummary {
    RunSummary {
        id: RunId(id.into()),
        recipe: Reading::Measured("vim".into()),
        progress: RunProgress::Finished,
        stages: StageCounts {
            total: 3,
            completed: 3,
            ..StageCounts::default()
        },
        source: Reading::Measured(ReadSource::Files),
    }
}

pub fn trials() -> Vec<TrialRow> {
    vec![
        trial("train/a", 0, Some(1.0)),
        trial("train/a", 1, Some(0.0)),
        trial("train/b", 0, Some(0.5)),
        trial("train/b", 1, None),
        trial("train/c", 0, Some(1.0)),
    ]
}

pub fn conversation(steps: usize) -> Conversation {
    Conversation {
        steps: (0..steps)
            .map(|i| Step {
                index: i,
                id: (i + 1).to_string(),
                role: if i == 0 { Role::User } else { Role::Agent },
                model: None,
                text: format!(
                    "step {i} says something rather long that wraps across lines of a narrow pane"
                ),
                reasoning: None,
                calls: if i == 0 {
                    Vec::new()
                } else {
                    vec![ToolCall {
                        id: format!("call-{i}"),
                        name: "shell".into(),
                        arguments: "{\n  \"command\": \"ls\"\n}".into(),
                        result: Some("main.txt".into()),
                    }]
                },
                intervention: None,
                after_intervention: None,
                raw_json: format!("{{\"step_id\": \"{}\"}}", i + 1),
                raw_yaml: format!("step_id: '{}'", i + 1),
            })
            .collect(),
        total: Some(steps),
        error: None,
    }
}

/// Two runs; the first has a stage of trials between two without; one trial
/// has its conversation read.
pub fn model() -> Model {
    let mut model = Model {
        runs: Slot::Ready(vec![summary(RUN), summary("runs/beta")]),
        ..Model::default()
    };
    model.stages.insert(
        run_id(),
        Slot::Ready(vec![
            stage("tasks", false),
            stage(STAGE, true),
            stage("sft", false),
        ]),
    );
    model
        .trials
        .insert((run_id(), STAGE.into()), Slot::Ready(trials()));
    model
        .conversations
        .insert(key("train/b", 0), conversation(4));
    model.events.insert(
        run_id(),
        Slot::Ready(vec![EventRow {
            at: Reading::Measured(1_795_000_000),
            kind: "stage".into(),
            subject: "local".into(),
            detail: "{}".into(),
        }]),
    );
    model
}

/// A session: a state, the model it reads, and every effect it asked for.
pub struct Session {
    pub state: State,
    pub model: Model,
    pub effects: Vec<Effect>,
    pub now: Instant,
}

impl Session {
    pub fn new(model: Model) -> Self {
        let mut s = Self {
            state: State::new(true),
            model,
            effects: Vec::new(),
            now: Instant::now(),
        };
        s.event(Event::Resize {
            width: 120,
            height: 30,
        });
        s.event(Event::Data);
        s
    }

    pub fn event(&mut self, event: Event) {
        self.now += Duration::from_millis(10);
        reduce(
            &mut self.state,
            &self.model,
            event,
            self.now,
            &mut self.effects,
        );
    }

    pub fn keys(&mut self, keys: &[Key]) {
        for k in keys {
            self.event(Event::Key(*k));
        }
    }

    pub fn typed(&mut self, text: &str) {
        for c in text.chars() {
            self.event(Event::Key(Key::ch(c)));
        }
    }

    pub fn mouse(&mut self, action: MouseAction) {
        self.event(Event::Mouse(action));
    }

    pub fn selected(&self, pane: Pane) -> Option<RowId> {
        self.state.pane(pane).selected
    }

    /// The reads the last `Subscribe` asked for.
    pub fn subscribed(&self) -> BTreeSet<Subscription> {
        self.effects
            .iter()
            .rev()
            .find_map(|e| match e {
                Effect::Subscribe(set) => Some(set.clone()),
                _ => None,
            })
            .unwrap_or_default()
    }
}

pub const ENTER: Key = Key::plain(KeyCode::Enter);
pub const ESC: Key = Key::plain(KeyCode::Esc);
pub const BACK: Key = Key::ctrl('o');
pub const FORWARD: Key = Key::plain(KeyCode::Tab);

/// Copies the directory `from` to `to`, links as links.
pub fn copy(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let (path, target) = (entry.path(), to.join(entry.file_name()));
        let kind = entry.file_type().unwrap();
        if kind.is_symlink() {
            std::os::unix::fs::symlink(std::fs::read_link(&path).unwrap(), &target).unwrap();
        } else if kind.is_dir() {
            copy(&path, &target);
        } else {
            std::fs::copy(&path, &target).unwrap();
        }
    }
}

/// Every file under `dir` with its bytes, in order.
pub fn files(dir: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap().flatten() {
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                pending.push(path);
            } else {
                all.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
            }
        }
    }
    all.sort();
    all
}
