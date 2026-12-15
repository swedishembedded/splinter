// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the choice between retraining, a better
// harness, more search or no change at all, on measured cost-adjusted gain,
// for its clients. If your team needs expertise in deciding how an agent
// should be improved before spending a training budget, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The arms of an improvement experiment, measured by solving the target
//! tasks: the incumbent once, every arm against it.
//!
//! Every arm attempts the same tasks as the incumbent and is graded by the
//! same verifiers and the same exposure audit (the `solve` and `verify`
//! stages); an attempt the audit failed or no verifier decided is in no
//! denominator. A family is the unit of evidence: the arm's pass rate in it
//! minus the incumbent's.
//!
//! * a **protocol** arm solves with the incumbent under another episode
//!   protocol (follow-up turns, tool-call caps);
//! * a **samples** arm solves each task `samples` times and counts it by
//!   the unbiased pass@k of its graded attempts (a task with fewer than k
//!   graded has none), which in use needs something that picks the verified
//!   attempt (a visible check, a search), and the arm says so;
//! * a **retrieval** arm solves with the incumbent, each task shown the
//!   passages of the arm's sources that retrieval finds for its own
//!   instruction; making the library (embedding the passages, or reading the
//!   kept index) is its one-time cost;
//! * a **candidate** arm solves with a model trained by an intervention (a
//!   teacher's demonstrations and training, for one), its one-time cost
//!   given with it.

use std::collections::BTreeMap;
use std::time::Instant;

use splinter_agent::CancelToken;
use splinter_core::digest::Digest;
use splinter_eval::competence::outcome_of;
use splinter_store::decision::decide;
use splinter_store::experiences::SetId;

use super::{ArmRunner, ImprovementExperiment, InterventionSpec, Measured};
use crate::retrieval::{library_of, Retrieval};
use crate::solving::{solve_tasks, SolveRequest};
use crate::verify::{exposure_failure, verify_set, Grading};
use splinter_core::model_ref::ModelRef;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;

/// What one task's graded attempts came to.
struct TaskResult {
    family: String,
    /// Graded attempts, each passed or failed.
    graded: Vec<bool>,
}

/// An arm's attempts: results by task, and the seconds they took.
struct Attempts {
    tasks: BTreeMap<Digest, TaskResult>,
    attempts: usize,
    /// Wall-clock seconds of every attempt; `None` when one did not say.
    wall_seconds: Option<f64>,
}

fn read(ctx: &Context, set: &SetId) -> Result<Attempts, OrchestratorError> {
    let store = ctx.experiences();
    let mut read = Attempts {
        tasks: BTreeMap::new(),
        attempts: 0,
        wall_seconds: Some(0.0),
    };
    for id in store.get_set(set)?.members {
        let experience = store.get(&id)?;
        let notes = store.annotations(&id)?.annotations;
        read.attempts += 1;
        let wall = outcome_of(&experience, &notes)?.wall_seconds;
        read.wall_seconds = read.wall_seconds.zip(wall).map(|(sum, wall)| sum + wall);
        let family = experience
            .concepts
            .first()
            .cloned()
            .unwrap_or_else(|| experience.task.id.to_string());
        let result = read
            .tasks
            .entry(experience.task.id.clone())
            .or_insert_with(|| TaskResult {
                family,
                graded: Vec::new(),
            });
        if notes.iter().any(|note| exposure_failure(note).is_some()) {
            continue;
        }
        if let Some(decision) = decide(&notes) {
            result.graded.push(decision.passed);
        }
    }
    Ok(read)
}

/// How a task counts as solved in an arm.
#[derive(Clone, Copy)]
enum Counting {
    /// The share of its graded attempts that passed.
    Rate,
    /// The unbiased pass@k of its graded attempts; not measured with fewer
    /// than `k` graded (any of fewer would be a smaller k's pass rate).
    AtK(usize),
}

impl Counting {
    fn of(self, graded: &[bool]) -> Option<f64> {
        if graded.is_empty() {
            return None;
        }
        let passes = graded.iter().filter(|p| **p).count();
        match self {
            Self::Rate => Some(passes as f64 / graded.len() as f64),
            Self::AtK(k) => splinter_model::stats::pass_at_k(graded.len(), passes, k),
        }
    }
}

/// Per family, the arm's pass rate minus the incumbent's, over the tasks
/// both have a graded attempt at. A family with no such task is absent.
fn family_deltas(incumbent: &Attempts, arm: &Attempts, counting: Counting) -> Vec<f64> {
    let mut families: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (task, ours) in &arm.tasks {
        let Some(theirs) = incumbent.tasks.get(task) else {
            continue;
        };
        if let (Some(a), Some(i)) = (counting.of(&ours.graded), Counting::Rate.of(&theirs.graded)) {
            families.entry(&ours.family).or_default().push(a - i);
        }
    }
    families
        .into_values()
        .map(|d| d.iter().sum::<f64>() / d.len() as f64)
        .collect()
}

/// Seconds one attempt takes on average; `NaN` (which makes an arm
/// ineligible) when attempts did not record their time.
fn seconds_per_attempt(attempts: &Attempts) -> f64 {
    match (attempts.wall_seconds, attempts.attempts) {
        (Some(total), n) if n > 0 => total / n as f64,
        _ => f64::NAN,
    }
}

/// The runner that measures arms by solving the experiment's target tasks.
pub struct SolveArms<'a> {
    ctx: &'a Context,
    cancel: CancelToken,
    incumbent: Option<(SetId, Attempts)>,
}

impl<'a> SolveArms<'a> {
    /// A runner over `ctx`, stopped by `cancel`.
    #[must_use]
    pub fn new(ctx: &'a Context, cancel: CancelToken) -> Self {
        Self {
            ctx,
            cancel,
            incumbent: None,
        }
    }

    fn solve(
        &self,
        experiment: &ImprovementExperiment,
        arm: &Arm,
    ) -> Result<SetId, OrchestratorError> {
        let pass_at_k = experiment.evaluation.pass_at_k;
        let solved = solve_tasks(
            self.ctx,
            &SolveRequest {
                task_set: &experiment.target_tasks,
                solver: &arm.solver,
                attempts: arm.attempts,
                sampling: pass_at_k.sampling_choice(),
                teacher: false,
                system: None,
                work: arm.work.clone(),
                deadline: None,
                harness: None,
                resume: None,
                passages: arm.passages.as_ref(),
                cancel: self.cancel.clone(),
            },
        )?;
        verify_set(
            self.ctx,
            &solved.experience_set,
            Grading::CodeOnly,
            &self.cancel,
        )?;
        Ok(solved.experience_set)
    }

    /// The incumbent's attempts under the experiment's own protocol,
    /// solved once and kept.
    fn incumbent(
        &mut self,
        experiment: &ImprovementExperiment,
    ) -> Result<&(SetId, Attempts), OrchestratorError> {
        if self.incumbent.is_none() {
            let set = self.solve(
                experiment,
                &Arm::incumbent(experiment, experiment.evaluation.protocol.into()),
            )?;
            let attempts = read(self.ctx, &set)?;
            self.incumbent = Some((set, attempts));
        }
        self.incumbent
            .as_ref()
            .ok_or_else(|| OrchestratorError::Refused("the incumbent was not measured".into()))
    }
}

impl ArmRunner for SolveArms<'_> {
    fn measure(
        &mut self,
        experiment: &ImprovementExperiment,
        spec: &InterventionSpec,
    ) -> Result<Measured, OrchestratorError> {
        let protocol = experiment.evaluation.protocol;
        let arm = match spec {
            InterventionSpec::NoChange => {
                let (_, incumbent) = self.incumbent(experiment)?;
                let units = family_deltas(incumbent, incumbent, Counting::Rate).len();
                return Ok(Measured {
                    deltas: vec![0.0; units],
                    one_time_cost: 0.0,
                    per_use_cost: 0.0,
                    experience_set: None,
                    note: None,
                });
            }
            InterventionSpec::Protocol { protocol, .. } => {
                Arm::incumbent(experiment, (*protocol).into())
            }
            InterventionSpec::MoreSamples { samples } => Arm {
                attempts: *samples,
                counting: Counting::AtK(*samples),
                samples: *samples,
                note: Some(
                    "pass@k: counts a task solved when any sample is verified, which in use needs \
                     a selector that picks the verified one"
                        .to_string(),
                ),
                ..Arm::incumbent(experiment, protocol.into())
            },
            InterventionSpec::Retrieval {
                sources, passages, ..
            } => {
                let started = Instant::now();
                let shown = self.retrieved(experiment, sources, *passages)?;
                Arm {
                    one_time: started.elapsed().as_secs_f64(),
                    passages: Some(shown),
                    ..Arm::incumbent(experiment, protocol.into())
                }
            }
            InterventionSpec::Candidate {
                model,
                one_time_seconds,
                ..
            } => Arm {
                solver: model.clone(),
                one_time: *one_time_seconds,
                ..Arm::incumbent(experiment, protocol.into())
            },
            InterventionSpec::Unavailable { reason, .. } => {
                return Err(OrchestratorError::Refused(format!(
                    "an intervention that is not available cannot be measured: {reason}"
                )))
            }
        };
        let set = self.solve(experiment, &arm)?;
        let measured = read(self.ctx, &set)?;
        let (_, incumbent) = self.incumbent(experiment)?;
        // The incumbent's attempt is one use; the arm's use is `samples` of
        // its attempts.
        let per_use =
            arm.samples as f64 * seconds_per_attempt(&measured) - seconds_per_attempt(incumbent);
        Ok(Measured {
            deltas: family_deltas(incumbent, &measured, arm.counting),
            one_time_cost: arm.one_time,
            per_use_cost: per_use,
            experience_set: Some(set),
            note: arm.note,
        })
    }
}

impl SolveArms<'_> {
    /// The passages of `sources` retrieval finds for each target task's
    /// instruction, `passages` at most, by task.
    fn retrieved(
        &self,
        experiment: &ImprovementExperiment,
        sources: &[String],
        passages: usize,
    ) -> Result<BTreeMap<Digest, Vec<String>>, OrchestratorError> {
        let embedder = self.ctx.embedder()?;
        let (_, library) = library_of(self.ctx, sources, &*embedder)?;
        let retrieval = Retrieval {
            library: &library,
            embedder: &*embedder,
            passages,
            rerank: None,
        };
        let mut shown = BTreeMap::new();
        for entry in self.ctx.tasks().get_set(&experiment.target_tasks)?.members {
            let task = self.ctx.tasks().get(&entry.task)?;
            shown.insert(entry.task, retrieval.find(&task.instruction)?.material());
        }
        Ok(shown)
    }
}

/// How one arm is solved and counted.
struct Arm {
    solver: ModelRef,
    /// Attempts per task.
    attempts: usize,
    work: splinter_agent::work::WorkProtocol,
    counting: Counting,
    /// Seconds spent once to have the arm.
    one_time: f64,
    /// Attempts one use of the arm takes.
    samples: usize,
    note: Option<String>,
    /// What each task is shown before its instruction, by task.
    passages: Option<BTreeMap<Digest, Vec<String>>>,
}

impl Arm {
    /// The incumbent as the experiment evaluates it, under `work`.
    fn incumbent(
        experiment: &ImprovementExperiment,
        work: splinter_agent::work::WorkProtocol,
    ) -> Self {
        Self {
            solver: experiment.incumbent.clone(),
            attempts: experiment.evaluation.pass_at_k.k,
            work,
            counting: Counting::Rate,
            one_time: 0.0,
            samples: 1,
            note: None,
            passages: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The unbiased pass@k estimator over `n` graded attempts of which `c`
    /// passed: `1 - C(n - c, k) / C(n, k)`, by hand from the binomials.
    fn unbiased(n: u64, c: u64, k: u64) -> f64 {
        let choose = |n: u64, r: u64| -> f64 {
            if r > n {
                return 0.0;
            }
            (0..r).map(|i| (n - i) as f64 / (i + 1) as f64).product()
        };
        1.0 - choose(n - c, k) / choose(n, k)
    }

    /// A samples arm's task is the unbiased pass@k of its graded attempts,
    /// `1 - C(n - c, k) / C(n, k)`, and the rate arm's pass@1's estimate
    /// `c / n`; a task with fewer than `k` graded attempts has no pass@k (an
    /// any-of-fewer would be pass@(n < k), smaller than the arm's), and no
    /// graded attempt is no measurement.
    #[test]
    fn a_samples_arm_is_the_unbiased_pass_at_k_and_never_any_of_fewer() {
        for k in 1..=8u64 {
            for c in 0..=k {
                let graded: Vec<bool> = (0..k).map(|i| i < c).collect();
                let at_k = Counting::AtK(k as usize).of(&graded).unwrap();
                assert!((at_k - unbiased(k, c, k)).abs() < 1e-12, "k {k} c {c}");
                let rate = Counting::Rate.of(&graded).unwrap();
                assert!((rate - unbiased(k, c, 1)).abs() < 1e-12, "k {k} c {c}");
            }
        }
        // One of four samples ungraded: three graded are not pass@4.
        assert_eq!(Counting::AtK(4).of(&[true, false, false]), None);
        assert_eq!(
            Counting::AtK(1).of(&[]),
            None,
            "no graded attempt is no measurement"
        );
    }
}
