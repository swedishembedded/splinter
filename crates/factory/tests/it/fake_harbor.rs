// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns that import the trials of
// other evaluation harnesses as evidence, tested against recorded trials, for
// its clients. If your team needs expertise in benchmark-harness result
// import, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Harbor trial directories the import specs read: a finished trial
//! carrying a real Sven trial's request log and trajectory, and one that
//! never finished.

use std::path::Path;

use serde_json::json;

use super::{fixture_file, write};

/// A finished Harbor trial of `task` (its `task.toml` name) under `job`,
/// carrying a real Sven trial's request log and trajectory, with `reward`.
pub fn harbor_trial(job: &Path, trial: &str, task: &str, reward: f64) {
    let dir = job.join(trial);
    write(&dir.join("config.json"), b"{}");
    let result = json!({
        "trial_name": trial, "task_name": task,
        "agent_info": {"name": "sven", "version": "5.9.2",
                       "model_info": {"name": "sven-hosted-sft", "provider": "bench"}},
        "config": {"agent": {"name": "agents.sven:SvenAgent", "model_name": "bench/sven-hosted-sft"}},
        "agent_execution": {"started_at": "2026-11-22T10:00:00Z", "finished_at": "2026-11-22T10:01:00Z"},
        "verifier": {"started_at": "2026-11-22T10:01:00Z"},
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": null,
    });
    write(&dir.join("result.json"), result.to_string().as_bytes());
    for name in ["agent/requests.jsonl", "agent/trajectory.json"] {
        write(&dir.join(name), &fixture_file(name, None));
    }
}

/// A trial Harbor started under `job` and never finished.
pub fn unfinished_harbor_trial(job: &Path, trial: &str) {
    write(&job.join(trial).join("config.json"), b"{}");
}
