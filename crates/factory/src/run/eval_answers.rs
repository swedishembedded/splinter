// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations of what a model learned from
// documents that cannot be flattered by questions it never answered, for its
// clients. If your team needs expertise in measuring knowledge acquisition
// fairly, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `evaluation.paired`: a candidate's answers to a collection of closed-book
//! tasks against the base's answers to the same tasks.
//!
//! Both arms are the products of `answer.collect` run over one collection of
//! tasks, the candidate's bound to the candidate it answers as; the
//! candidate's answers must carry the candidate's served identity as their
//! solver and the baseline's must not, so swapped or mislabelled arms are
//! refused rather than compared. An attempt is counted in an arm when the arm
//! answered it and the verdicts on the answer reach a decision
//! ([`splinter_store::decision::reward`]).
//!
//! The unit of the decision is the task, not the attempt: attempts of one
//! task are not independent draws of the student's knowledge, so a task is
//! one pair, a win when the candidate passed more of its attempts than the
//! baseline, a loss when fewer, and concordant when as many. The attempts
//! compared are those both arms answered and the verdicts decided; one
//! attempt an arm left undecided leaves that attempt out, and a task is
//! unpaired only when no attempt remains. The decision is the one
//! [`super::eval::decide_slots`] makes for every evaluation, the exact
//! one-sided paired sign test over the tasks, at `alpha` divided among the
//! comparisons: an unpaired task leaves the evaluation inconclusive rather
//! than counting for or against the candidate. How far the candidate fell
//! or rose is a separate statistic, `pass_rate_difference`: the difference
//! of the arms' pass rates over the attempts compared, which a margin (the
//! retention gate's) is held against, as a task lost by one attempt in eight
//! is not a task forgotten. `unpaired_attempt_share` is the share of the
//! arms' attempts left out of the comparison; `promotion` holds it to the
//! same bound as the share of unpaired tasks, because attempts a verifier
//! abstains on are mostly long correct answers and leaving them out favours
//! the arm that answers tersely.
//!
//! The product is the [`EvalResult`] an `evaluation` writes (`result.json`,
//! `report.md`), so `promotion` reads its purpose, its decision and its
//! statistics as it reads any evaluation's (`pairs` and `unpaired_slots`
//! count tasks here), and `slots.jsonl`, which holds every attempt's outcome
//! in both arms.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use schemars::schema_for;
use serde::Serialize;
use serde_json::{json, Value};
use splinter_core::digest::digest_of;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_core::factory::product::{ArmResult, EvalResult, EVAL_SCHEMA};
use splinter_store::decision::reward;

use super::eval::{decide_slots, report};
use super::training::candidate_of;
use crate::execute::{Call, Execute, Outcome};
use crate::knowledge_ops::{read_index, write};
use crate::ops::{params, PairedParams};
use crate::registry::OperationSpec;
use crate::task_ops::read_attempts;

/// `evaluation.paired`.
pub const PAIRED: &str = "evaluation.paired";

/// The product's evaluation result, which `promotion` reads.
const RESULT_FILE: &str = super::eval::RESULT_FILE;

/// Each slot beside what each arm made of it.
const SLOTS_FILE: &str = "slots.jsonl";

/// The `evaluation.paired` operation.
pub struct Paired;

fn port(name: &str, kind: ArtifactKind) -> Port {
    Port {
        name: name.into(),
        kind,
        many: false,
        optional: false,
    }
}

impl OperationSpec for Paired {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: PAIRED.into(),
            revision: 5,
            summary: "a candidate's answers against the base's answers to the same tasks, \
                      decided by the paired sign test"
                .into(),
            inputs: vec![
                port("candidate", ArtifactKind::Model),
                port("baseline", ArtifactKind::Files),
                port("answers", ArtifactKind::Files),
            ],
            outputs: vec![port("evaluation", ArtifactKind::Evaluation)],
            parameters: serde_json::to_value(schema_for!(PairedParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p: PairedParams = params(value)?;
        if !(p.decision.alpha > 0.0 && p.decision.alpha < 0.5) {
            return Err(format!("alpha {} is not in (0, 0.5)", p.decision.alpha));
        }
        if !(0.0..=1.0).contains(&p.decision.min_difference) {
            return Err("min_difference is a share of the slots, between 0 and 1".into());
        }
        if p.comparisons == Some(0) {
            return Err("comparisons is at least 1".into());
        }
        Ok(())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// What an arm made of each slot, by task and attempt: `Some(passed)` where
/// the verdicts on its answer decide, `None` where they do not.
type Arm = BTreeMap<(String, usize), Option<bool>>;

/// What an arm's answers were made by and under.
struct Arms {
    /// The slots of the answers collection.
    slots: Arm,
    /// The solver of every answer in it.
    solvers: BTreeSet<String>,
    /// The kind of each task answered, by task.
    kinds: BTreeMap<String, String>,
    /// Whether each answer was made open-book (shown the material) or not:
    /// two values when the arm mixes them.
    shown_material: BTreeSet<bool>,
}

/// The slots of the answers collection at `view`, their solvers and the
/// condition they were asked under.
fn arm_of(view: &Path) -> Result<Arms, String> {
    let mut arm = Arms {
        slots: Arm::new(),
        solvers: BTreeSet::new(),
        kinds: BTreeMap::new(),
        shown_material: BTreeSet::new(),
    };
    for item in read_index(view)?.items {
        for attempt in read_attempts(&view.join(&item.path))? {
            let passed = reward(&attempt.notes).map(|r| r > 0.0);
            arm.slots.insert((item.id.clone(), attempt.number), passed);
            arm.shown_material
                .insert(attempt.experience.provenance.shown_material());
            arm.kinds
                .insert(item.id.clone(), attempt.experience.task.kind.clone());
            arm.solvers.insert(attempt.experience.provenance.solver);
        }
    }
    Ok(arm)
}

/// Why two arms cannot be compared: an arm that was shown the material on
/// some answers and not others, or arms that were not asked under the same
/// condition, measure reading and remembering against each other.
fn condition_problem(baseline: &Arms, answered: &Arms) -> Option<String> {
    let name = |shown: bool| if shown { "open-book" } else { "closed-book" };
    let mixed = |arms: &Arms| arms.shown_material.len() > 1;
    if mixed(baseline) || mixed(answered) {
        return Some("an arm mixes open-book and closed-book answers".into());
    }
    let (base, candidate) = (
        baseline.shown_material.first().copied(),
        answered.shown_material.first().copied(),
    );
    match (base, candidate) {
        (Some(base), Some(candidate)) if base != candidate => Some(format!(
            "the baseline was asked {} and the candidate {}",
            name(base),
            name(candidate)
        )),
        _ => None,
    }
}

/// Why `solvers` cannot be the answers of the arm `arm`, given the identity
/// `served` the candidate is served under: the candidate's answers all name
/// it and none of the baseline's do.
fn wiring_problem(
    arm: &str,
    solvers: &BTreeSet<String>,
    served: &str,
    base: &str,
) -> Option<String> {
    let names = |solver: &String| solver.contains(served);
    if arm == "answers" {
        let others: Vec<&String> = solvers.iter().filter(|s| !names(s)).collect();
        (!others.is_empty()).then(|| {
            format!("answers were made by {others:?}, not by the candidate served as {served}")
        })
    } else {
        // A candidate served under its base's own name cannot be told apart.
        let own = base.ends_with(served);
        let named: Vec<&String> = solvers.iter().filter(|s| names(s)).collect();
        (!own && !named.is_empty())
            .then(|| format!("baseline answers were made by the candidate: {named:?}"))
    }
}

/// What the arms made of one task, over the attempts both decided.
struct Pairing {
    /// The task as one pair of outcomes for the sign test:
    /// `(Some(false), Some(true))` a win, the reverse a loss,
    /// `(Some(true), Some(true))` a tie; `(None, None)` where no attempt was
    /// decided in both arms and the task is unpaired.
    pair: (Option<bool>, Option<bool>),
    /// The attempts both arms decided.
    attempts: usize,
    /// How many of them each arm passed.
    baseline_passes: usize,
    candidate_passes: usize,
}

/// What each arm made of the attempts of `task`. An attempt either arm did not
/// answer, or whose verdicts decide nothing, leaves that attempt out; the
/// task is unpaired only when no attempt is left.
fn pairing_of(baseline: &Arm, answered: &Arm, task: &str) -> Pairing {
    let decided = |arm: &Arm| -> BTreeMap<usize, bool> {
        arm.range((task.to_owned(), 0)..=(task.to_owned(), usize::MAX))
            .filter_map(|((_, attempt), passed)| passed.map(|passed| (*attempt, passed)))
            .collect()
    };
    let (base, cand) = (decided(baseline), decided(answered));
    let both: Vec<usize> = base
        .keys()
        .filter(|a| cand.contains_key(a))
        .copied()
        .collect();
    let (b, c) = (
        both.iter().filter(|a| base[a]).count(),
        both.iter().filter(|a| cand[a]).count(),
    );
    let pair = match (both.is_empty(), c.cmp(&b)) {
        (true, _) => (None, None),
        (false, std::cmp::Ordering::Greater) => (Some(false), Some(true)),
        (false, std::cmp::Ordering::Less) => (Some(true), Some(false)),
        (false, std::cmp::Ordering::Equal) => (Some(true), Some(true)),
    };
    Pairing {
        pair,
        attempts: both.len(),
        baseline_passes: b,
        candidate_passes: c,
    }
}

/// The arm as a result: every slot a trial, those decided counted.
fn arm_result(arm: &str, model: &str, slots: &Arm) -> ArmResult {
    let counted = slots.values().flatten().count() as u64;
    let passed = slots.values().flatten().filter(|p| **p).count() as u64;
    let trials = slots.len() as u64;
    ArmResult {
        arm: arm.into(),
        model: model.into(),
        trials,
        counted,
        passed,
        pass_rate: (counted > 0).then(|| passed as f64 / counted as f64),
        pass_rate_of_trials: (trials > 0).then(|| passed as f64 / trials as f64),
        trials_product: digest_of(&slots.iter().collect::<Vec<_>>()),
    }
}

/// What the arms made of the tasks of one kind, over the attempts both decided.
#[derive(Default, Serialize)]
struct KindTally {
    /// The tasks of the kind, unpaired ones included.
    tasks: usize,
    /// The tasks of the kind with no attempt both arms decided.
    unpaired_tasks: usize,
    /// The attempts both arms decided.
    paired_attempts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    baseline_pass_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_pass_rate: Option<f64>,
    /// The candidate's pass rate over the baseline's: absent where no attempt
    /// was decided in both arms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pass_rate_difference: Option<f64>,
}

/// The comparison kept apart by the kind of task, so that what was lost on
/// one kind is not averaged with another: a kind a run rehearses and one it
/// does not are two measurements. `tasks` and `pairings` are in step.
fn by_kind(
    tasks: &BTreeSet<&str>,
    pairings: &[Pairing],
    kinds: &BTreeMap<String, String>,
) -> BTreeMap<String, KindTally> {
    let mut sums: BTreeMap<String, (KindTally, usize, usize)> = BTreeMap::new();
    for (task, pairing) in tasks.iter().zip(pairings) {
        let Some(kind) = kinds.get(*task) else {
            continue;
        };
        let (tally, baseline, candidate) = sums.entry(kind.clone()).or_default();
        tally.tasks += 1;
        tally.unpaired_tasks += usize::from(pairing.attempts == 0);
        tally.paired_attempts += pairing.attempts;
        *baseline += pairing.baseline_passes;
        *candidate += pairing.candidate_passes;
    }
    sums.into_iter()
        .map(|(kind, (mut tally, baseline, candidate))| {
            if tally.paired_attempts > 0 {
                let rate = |passes: usize| passes as f64 / tally.paired_attempts as f64;
                tally.baseline_pass_rate = Some(rate(baseline));
                tally.candidate_pass_rate = Some(rate(candidate));
                tally.pass_rate_difference = Some(rate(candidate) - rate(baseline));
            }
            (kind, tally)
        })
        .collect()
}

impl Execute for Paired {
    fn implementation(&self) -> String {
        format!("{PAIRED} 6")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: PairedParams = params(call.params)?;
        let one = |port: &str| {
            call.inputs
                .get(port)
                .and_then(|v| v.first())
                .ok_or_else(|| format!("{port} is not bound"))
        };
        let candidate = candidate_of(one("candidate")?).map_err(|e| e.to_string())?;
        let served = candidate
            .served_as
            .clone()
            .unwrap_or_else(|| candidate.name.clone());
        let (base_arm, answered_arm) = (arm_of(one("baseline")?)?, arm_of(one("answers")?)?);
        for (arm, found) in [
            ("baseline", &base_arm.solvers),
            ("answers", &answered_arm.solvers),
        ] {
            if let Some(why) = wiring_problem(arm, found, &served, &candidate.base) {
                return Err(format!("the {arm} input is wired wrongly: {why}"));
            }
        }
        if let Some(why) = condition_problem(&base_arm, &answered_arm) {
            return Err(format!("the arms are not comparable: {why}"));
        }
        let kinds: BTreeMap<String, String> = base_arm
            .kinds
            .into_iter()
            .chain(answered_arm.kinds)
            .collect();
        let (baseline, answered) = (base_arm.slots, answered_arm.slots);
        let slots: BTreeSet<&(String, usize)> = baseline.keys().chain(answered.keys()).collect();
        let tasks: BTreeSet<&str> = slots.iter().map(|slot| slot.0.as_str()).collect();
        let alpha = p.decision.alpha / f64::from(p.comparisons.unwrap_or(1));
        let pairings: Vec<Pairing> = tasks
            .iter()
            .map(|task| pairing_of(&baseline, &answered, task))
            .collect();
        let (decision, mut statistics) = decide_slots(
            pairings.iter().map(|pairing| pairing.pair),
            alpha,
            p.decision.min_difference,
        );
        // The sign test counts tasks; how much the candidate lost or gained
        // is the difference of the arms' pass rates over the attempts both
        // decided, which one attempt lost on one task hardly moves.
        let attempts: usize = pairings.iter().map(|pairing| pairing.attempts).sum();
        if attempts > 0 {
            let passes = |of: fn(&Pairing) -> usize| pairings.iter().map(of).sum::<usize>() as f64;
            statistics["pass_rate_difference"] = json!(
                (passes(|p| p.candidate_passes) - passes(|p| p.baseline_passes)) / attempts as f64
            );
            statistics["paired_attempts"] = json!(attempts);
        }
        // Tasks left unpaired are counted by the sign test; attempts left out
        // of a task that is still paired are not, and are what a terse
        // candidate profits from where a long correct answer is undecided.
        if !slots.is_empty() {
            statistics["unpaired_attempt_share"] =
                json!((slots.len() - attempts) as f64 / slots.len() as f64);
        }
        if let Some(bound) = p.max_unpaired_share {
            statistics["max_unpaired_share"] = json!(bound);
        }
        let by_kind = by_kind(&tasks, &pairings, &kinds);
        if !by_kind.is_empty() {
            statistics["by_kind"] = json!(by_kind);
        }
        let result = EvalResult {
            schema: EVAL_SCHEMA.into(),
            plan: digest_of(&p),
            protected: false,
            name: candidate.name.clone(),
            baseline: Some(arm_result("baseline", &candidate.base, &baseline)),
            candidate: Some(arm_result(&candidate.name, &served, &answered)),
            decision,
            statistics,
            signature: None,
        };
        write(&call.out.join(RESULT_FILE), &result)?;
        std::fs::write(call.out.join("report.md"), report::report(&result))
            .map_err(|e| format!("report.md: {e}"))?;
        let lines: Vec<String> = slots
            .iter()
            .map(|slot| {
                json!({
                    "task": slot.0, "attempt": slot.1,
                    "baseline": baseline.get(slot).copied(), "candidate": answered.get(slot).copied(),
                })
                .to_string()
            })
            .collect();
        std::fs::write(call.out.join(SLOTS_FILE), lines.join("\n") + "\n")
            .map_err(|e| format!("{SLOTS_FILE}: {e}"))?;
        Ok(Outcome::Produced)
    }
}
