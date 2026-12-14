// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning against a
// training service that serves each policy version it trains, for its
// clients. If your team needs expertise in streaming rollouts into a running
// policy-gradient job, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The [`Learner`] of an online run on brain's streaming policy-gradient job
//! ([`StreamJob`]).
//!
//! A group is sent as brain's training records (contract v2): each member's
//! call records ([`CallRecord`]) with the member's reward, the group's key as
//! `group` and `<key>/<index>` as `rollout`. The job's answers and events map
//! onto the seam one to one: accepted or already held, a full queue (or a job
//! not ready yet) with its allowance; applied, published, dropped as stale,
//! committed, and each step's policy tokens.
//!
//! **Committed before a restart.** A run resumed in a new epoch answers the
//! keys its checkpoints hold as duplicates and does not report them again;
//! a duplicate of a key this job did not accept in its own epoch is
//! therefore reported as committed. **A restart** (the job lost, or another
//! epoch) is a [`LearnerError::restarted`]: the controller resumes against
//! the run started again and sends everything not committed. A job that
//! continues the run publishes the policy its checkpoint holds before it
//! trains; that first version is a committed one.

use std::collections::HashSet;
use std::path::Path;

use splinter_core::digest::Digest;
use splinter_core::factory::group::GroupKey;
use splinter_data::calls::CallRecord;
use splinter_data::session::SessionRecord;
use splinter_data::{dataset_line, Objective};
use splinter_model::served_train::{
    ArtifactStore, Offered, ProgressLog, StreamError, StreamEvent, StreamJob,
};

use super::seams::{
    Learner, LearnerError, LearnerEvent, LearnerState, LearnerTelemetry, OutgoingGroup,
    PublishedVersion, SendOutcome, StreamLearner, WeightsCheckpoint,
};

/// An online run's learner on a streaming job.
pub struct BrainLearner {
    job: StreamJob,
    store: ArtifactStore,
    /// Every step frame, kept as brain sent it.
    progress: ProgressLog,
    /// Keys this job accepted in its own epoch.
    accepted: HashSet<String>,
    /// Events found in answers, reported by the next poll.
    pending: Vec<LearnerEvent>,
    telemetry: LearnerTelemetry,
    /// Sums for the telemetry's means.
    staleness_sum: f64,
    queue_time_sum: f64,
    wait_sum: f64,
    measured_steps: u64,
}

fn error(e: StreamError) -> LearnerError {
    match e {
        StreamError::Restarted(why) => LearnerError::restarted(why),
        other => LearnerError::new(other.to_string()),
    }
}

fn keys(groups: Vec<String>) -> Result<Vec<GroupKey>, LearnerError> {
    groups
        .into_iter()
        .map(|g| GroupKey::new(g).map_err(|e| LearnerError::new(format!("the job named {e}"))))
        .collect()
}

/// `group` as brain's training records, one JSON line each.
///
/// # Errors
/// A member's records cannot be read.
pub fn records_of(group: &OutgoingGroup) -> Result<String, LearnerError> {
    let key = group.key.as_str();
    let mut body = String::new();
    for member in &group.members {
        let rollout = format!("{key}/{}", member.index);
        for line in member.records.lines().filter(|l| !l.trim().is_empty()) {
            // A merged session is one record; any other line is one call's.
            let record = match serde_json::from_str::<SessionRecord>(line) {
                Ok(session) => session.record(member.reward, key, &rollout),
                Err(_) => serde_json::from_str::<CallRecord>(line)
                    .map_err(|e| LearnerError::new(format!("{rollout}: a call record: {e}")))?
                    .record(member.reward, key, &rollout),
            };
            let line = dataset_line(Objective::PolicyGradient, &record)
                .map_err(|e| LearnerError::new(format!("{rollout}: {e}")))?;
            body.push_str(&line);
            body.push('\n');
        }
    }
    Ok(body)
}

/// A count in a step frame: brain writes every step figure as a float (its metrics map), so a count is a
/// non-negative whole number in either spelling; anything else is not a count.
fn count(value: &serde_json::Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        let x = value.as_f64()?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        (x >= 0.0 && x.fract() == 0.0 && x < 2f64.powi(53)).then_some(x as u64)
    })
}

impl BrainLearner {
    /// The learner of `job`, whose adapters are published to `store` and
    /// whose step frames are appended to `progress`.
    #[must_use]
    pub fn new(job: StreamJob, store: ArtifactStore, progress: ProgressLog) -> Self {
        Self {
            job,
            store,
            progress,
            accepted: HashSet::new(),
            pending: Vec::new(),
            telemetry: LearnerTelemetry::default(),
            staleness_sum: 0.0,
            queue_time_sum: 0.0,
            wait_sum: 0.0,
            measured_steps: 0,
        }
    }

    fn step(&mut self, pg: &serde_json::Value) -> LearnerEvent {
        let tokens = count(&pg["policy_tokens"]).unwrap_or(0);
        let t = &mut self.telemetry;
        t.steps += 1;
        let version = t.published.last().map_or(0, |p| p.version);
        t.step_health
            .push(super::health::StepHealth::from_pg(pg, t.steps, version));
        t.trained_tokens += tokens;
        if let Some(dropped) = count(&pg["dropped_stale"]) {
            t.dropped_stale = t.dropped_stale.max(dropped);
        }
        if let Some(max) = count(&pg["staleness_max"]) {
            t.staleness_max = Some(t.staleness_max.unwrap_or(0).max(max));
        }
        if let (Some(mean), Some(queue), Some(wait)) = (
            pg["staleness_mean"].as_f64(),
            pg["time_in_queue_seconds"].as_f64(),
            pg["learner_wait_seconds"].as_f64(),
        ) {
            self.measured_steps += 1;
            self.staleness_sum += mean;
            self.queue_time_sum += queue;
            self.wait_sum += wait;
            #[allow(clippy::cast_precision_loss)]
            let n = self.measured_steps as f64;
            t.staleness_mean = Some(self.staleness_sum / n);
            t.time_in_queue_seconds = Some(self.queue_time_sum / n);
            t.learner_wait_seconds = Some(self.wait_sum);
        }
        LearnerEvent::Step { tokens }
    }
}

impl Learner for BrainLearner {
    fn state(&mut self) -> Result<LearnerState, LearnerError> {
        // The keys the run committed are learned from its duplicates.
        Ok(LearnerState {
            policy_version: self.job.version(),
            committed: Vec::new(),
        })
    }

    fn send(&mut self, group: &OutgoingGroup) -> Result<SendOutcome, LearnerError> {
        let body = records_of(group)?;
        let key = group.key.as_str();
        match self.job.offer(&body).map_err(error)? {
            Offered::Taken {
                accepted,
                duplicates,
                ..
            } => {
                if accepted.iter().any(|k| k == key) {
                    self.accepted.insert(key.to_string());
                    return Ok(SendOutcome::Accepted);
                }
                if !duplicates.iter().any(|k| k == key) {
                    return Err(LearnerError::new(format!(
                        "the job neither accepted nor held {key}"
                    )));
                }
                if !self.accepted.contains(key) {
                    // Held from before this job's epoch: in a checkpoint.
                    self.pending.push(LearnerEvent::Committed {
                        groups: vec![group.key.clone()],
                    });
                }
                Ok(SendOutcome::Duplicate)
            }
            Offered::Full { allowance, .. } => Ok(SendOutcome::Full {
                allowance_tokens: allowance,
            }),
            Offered::NotReady { .. } => Ok(SendOutcome::Full {
                allowance_tokens: 0,
            }),
        }
    }

    fn poll(&mut self) -> Result<Vec<LearnerEvent>, LearnerError> {
        let mut events = std::mem::take(&mut self.pending);
        for event in self.job.events().map_err(error)? {
            match event {
                StreamEvent::Applied {
                    groups, skipped, ..
                } => {
                    if let Some(why) = skipped {
                        self.telemetry.skipped_steps.push(why);
                    }
                    events.push(LearnerEvent::Applied {
                        groups: keys(groups)?,
                    });
                }
                StreamEvent::Published {
                    version,
                    digest,
                    step,
                    lineage,
                    version_id,
                    artifact_digest,
                } => {
                    // A job that continues the run publishes, before it trains, the policy its checkpoint
                    // holds: that version is committed.
                    if self.job.epoch() > 1
                        && self.telemetry.steps == 0
                        && self.telemetry.published.is_empty()
                    {
                        self.telemetry.committed_step =
                            Some(self.telemetry.committed_step.unwrap_or(0).max(step));
                    }
                    self.telemetry.published.push(PublishedVersion {
                        version,
                        digest,
                        step,
                        lineage,
                        version_id,
                        artifact: artifact_digest,
                    });
                    events.push(LearnerEvent::Published { version });
                }
                StreamEvent::Dropped { groups } => events.push(LearnerEvent::Dropped {
                    groups: keys(groups)?,
                }),
                StreamEvent::Committed { step, groups } => {
                    self.telemetry.committed_step = Some(step);
                    events.push(LearnerEvent::Committed {
                        groups: keys(groups)?,
                    });
                }
                StreamEvent::Step { frame } => {
                    self.progress.append(&frame);
                    let step = self.step(&frame["pg"]);
                    events.push(step);
                }
                StreamEvent::Done { status, error } => {
                    if status != "succeeded" {
                        return Err(LearnerError::new(format!(
                            "the job ended {status}: {}",
                            error.unwrap_or_default()
                        )));
                    }
                }
            }
        }
        Ok(events)
    }

    fn finish(&mut self) -> Result<(), LearnerError> {
        self.job.finish().map_err(error)
    }

    fn hold(&mut self, version: u64, held: bool) -> Result<(), LearnerError> {
        if self
            .telemetry
            .published
            .iter()
            .all(|p| p.version_id.is_none())
        {
            return Ok(());
        }
        self.job.hold(version, held).map(drop).map_err(error)
    }

    fn version_now(&self) -> Option<String> {
        // Before its first published frame is read, a weights run's newest version is the one the server listed.
        self.telemetry
            .published
            .last()
            .and_then(|p| p.version_id.clone())
            .or_else(|| self.job.served_version().map(str::to_owned))
    }

    fn telemetry(&self) -> LearnerTelemetry {
        LearnerTelemetry {
            tokenizer_digest: self.job.tokenizer_digest().map(str::to_owned),
            ..self.telemetry.clone()
        }
    }
}

impl StreamLearner for BrainLearner {
    fn final_adapter(&mut self, to: &Path) -> Result<(), LearnerError> {
        let outputs = self.job.result().map_err(error)?;
        let hex = outputs["adapter_digest"].as_str().ok_or_else(|| {
            LearnerError::new(format!("the ended run names no adapter: {outputs}"))
        })?;
        let digest = Digest::from_content_hex(hex)
            .map_err(|e| LearnerError::new(format!("adapter digest {hex}: {e}")))?;
        self.store
            .fetch(&digest, to)
            .map_err(|e| LearnerError::new(e.to_string()))
    }

    fn final_weights(&mut self, to: &Path) -> Result<WeightsCheckpoint, LearnerError> {
        let outputs = self.job.result().map_err(error)?;
        let field = |name: &str| {
            outputs[name].as_str().map(str::to_owned).ok_or_else(|| {
                LearnerError::new(format!("the ended run names no {name}: {outputs}"))
            })
        };
        let (checkpoint_digest, weights_sha256) =
            (field("checkpoint_digest")?, field("weights_sha256")?);
        let fetched = self
            .store
            .fetch_checkpoint(&checkpoint_digest, to)
            .map_err(|e| LearnerError::new(e.to_string()))?;
        Ok(WeightsCheckpoint {
            files: fetched.into_iter().map(|f| f.path).collect(),
            weights_sha256,
            checkpoint_digest,
        })
    }

    fn served_as(&self) -> String {
        // A weights run is served under its versions' ids only; an adapter run under its publish id.
        self.job
            .served_version()
            .unwrap_or(self.job.published_as())
            .to_string()
    }
}
