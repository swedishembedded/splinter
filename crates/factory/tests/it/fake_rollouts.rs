// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! A test double of the in-process rollouts an online stage and an
//! in-process evaluation run their episodes with: every task folder under
//! the asked collection is a task (named by its folder), and a rollout ends
//! at once with the reward a script says.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use splinter_core::factory::group::{RolloutOutcome, VersionSpan};
use splinter_factory::online::seams::{
    ExecutorError, FinishedRollout, OnlineRollouts, RolloutEnd, RolloutExecutor, RolloutRequest,
    RolloutsRequest,
};

/// One rollout the executor was asked to start.
#[derive(Clone, Debug, PartialEq)]
pub struct Rolled {
    /// The policy it asked.
    pub policy: String,
    /// The task folder's name.
    pub task: String,
    /// The group it belongs to.
    pub group: String,
    /// Its index in the group.
    pub index: u32,
    /// The temperature its run samples at.
    pub temperature: f32,
    /// The cap on each reply's tokens its run asks.
    pub max_output_tokens: Option<u64>,
}

/// What a rollout ends with: `reward(policy, task)`, or an infrastructure
/// failure.
pub type Script = Box<dyn Fn(&str, &str) -> Result<Option<f64>, String> + Send + Sync>;

pub struct FakeRollouts {
    script: Script,
    /// Every rollout started, in order.
    pub rolled: Mutex<Vec<Rolled>>,
}

impl FakeRollouts {
    /// Rollouts that end graded as `reward(policy, task)` says.
    pub fn graded(reward: impl Fn(&str, &str) -> Option<f64> + Send + Sync + 'static) -> Self {
        Self::scripted(move |policy, task| Ok(reward(policy, task)))
    }

    pub fn scripted(
        script: impl Fn(&str, &str) -> Result<Option<f64>, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            script: Box::new(script),
            rolled: Mutex::default(),
        }
    }

    /// The rollouts that asked `policy`.
    pub fn of(&self, policy: &str) -> Vec<Rolled> {
        self.rolled
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.policy == policy)
            .cloned()
            .collect()
    }

    pub fn count(&self) -> usize {
        self.rolled.lock().unwrap().len()
    }
}

fn task_folders(root: &Path) -> Vec<PathBuf> {
    if root.join("task.toml").is_file() {
        return vec![root.to_path_buf()];
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(root).unwrap().flatten() {
        if entry.path().is_dir() {
            found.extend(task_folders(&entry.path()));
        }
    }
    found.sort();
    found
}

struct Immediate<'a> {
    rollouts: &'a FakeRollouts,
    policy: String,
    temperature: f32,
    max_output_tokens: Option<u64>,
    started: Vec<RolloutRequest>,
}

impl RolloutExecutor for Immediate<'_> {
    fn start(&mut self, request: RolloutRequest) -> Result<(), ExecutorError> {
        self.rollouts.rolled.lock().unwrap().push(Rolled {
            policy: self.policy.clone(),
            task: request.task.clone(),
            group: request.group.to_string(),
            index: request.index,
            temperature: self.temperature,
            max_output_tokens: self.max_output_tokens,
        });
        self.started.push(request);
        Ok(())
    }

    fn wait(&mut self, _: u64) -> Result<Vec<RolloutEnd>, ExecutorError> {
        Ok(self
            .started
            .drain(..)
            .map(|request| RolloutEnd {
                result: (self.rollouts.script)(&self.policy, &request.task).map(|reward| {
                    FinishedRollout {
                        outcome: RolloutOutcome {
                            reward,
                            tokens: 1,
                            span: VersionSpan::at(0),
                            exact: false,
                            truncated: false,
                            truncation: None,
                            behaviour: None,
                            session: None,
                        },
                        records: String::new(),
                    }
                }),
                group: request.group,
                index: request.index,
            })
            .collect())
    }

    fn cancel(&mut self) {
        self.started.clear();
    }
}

impl OnlineRollouts for FakeRollouts {
    fn identity(&self) -> String {
        "fake in-process rollouts".into()
    }

    fn run(
        &self,
        request: &RolloutsRequest<'_>,
        body: &mut dyn FnMut(&mut dyn RolloutExecutor, &[String]),
    ) -> Result<(), String> {
        let ids: Vec<String> = task_folders(request.tasks)
            .iter()
            .filter_map(|d| d.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .collect();
        let mut executor = Immediate {
            rollouts: self,
            policy: request.policy.to_owned(),
            temperature: request.temperature,
            max_output_tokens: request.max_output_tokens,
            started: Vec::new(),
        };
        body(&mut executor, &ids);
        Ok(())
    }
}
