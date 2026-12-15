// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on an
// independent, pre-registered verdict, for its clients. If your team needs
// expertise in safe model release processes, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The release stage: what the run decided about its candidates.
//!
//! Every candidate's evaluation is recorded, with the gates its candidate
//! met. Each evaluation measures its candidate for a purpose
//! ([`Purpose`]): `target` and `transfer` evaluations must find it
//! `improved` (a protected plan's only on a signed verdict); a `retention`
//! evaluation must find it retained: neither a loss the plan's sign test
//! finds significant nor a pass rate more than `retention_margin` below the
//! baseline's, measured on counted pairs with no more of its slots
//! uncounted than `max_unpaired_share` allows. A candidate is eligible when
//! every evaluation of it meets its gate and it was evaluated for every purpose the promotion
//! `requires` (all three unless the recipe narrows them). With
//! `promote: true` the eligible candidate with the largest target
//! difference is promoted (with the largest difference on what it does
//! require, when the promotion requires no target); none eligible promotes
//! nothing. With
//! `promote: false` the run is an experiment: nothing is promoted whatever
//! the verdicts.
//!
//! The release also names the champion the run leaves in use, which a
//! later generation's recipe names `champion:RUN` ([`crate::champion`]):
//! the promoted candidate; else the evaluation's baseline, kept (a champion
//! baseline stays the champion). A trained champion's adapter (a full
//! one's checkpoint, every file with its digest) is copied into the product,
//! so the record is whole without the run's other products.
//!
//! The product holds `release.json` and the champion's adapter or
//! checkpoint.

use serde_json::json;
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::Decision;
use splinter_knowledge::factory::alarm::Signal;
use splinter_store::factory::products::Staging;

use super::eval::result_of;
use super::training::candidate_of;
use super::{io, stage_error, write_json, Factory, RunError};
use crate::capability::RequirementEvidence;
use crate::champion::{Champion, TrainedFrom, RELEASE_SCHEMA};
use crate::ops::{EvaluationParams, PromotionParams, Purpose};
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;

pub use crate::champion::RELEASE_FILE;
use champion::{champion_record, kept_file, Weights};
pub(crate) use divergence::divergence;
pub use divergence::Point;
use divergence::{lineage_of, point_of, signal_name};

mod champion;
mod divergence;
mod plan;
mod reasons;
mod report;
mod requirements;
#[cfg(test)]
mod tests;

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(plan::check),
    describe: Some(plan::describe),
    identity,
    produce,
    records_revisions: false,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let mut inputs = Vec::new();
    for key in stage.sources("evaluations") {
        inputs.push((key.to_owned(), factory.product(key)?.1.digest()));
    }
    let promote = promote(stage)?;
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &stage.key,
        gates_of(factory, stage, promote)?,
        inputs,
        "",
        None,
    ))
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let promote = promote(stage)?;
    let params: PromotionParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let mut evaluated = Vec::new();
    for key in stage.sources("evaluations") {
        let mut result = result_of(&factory.view(key))?;
        // The candidate by the key this recipe gives it: a reused
        // evaluation names the key it was made under.
        result.name = factory
            .resolved
            .plan
            .stage(key)
            .and_then(|s| s.source("candidate"))
            .ok_or_else(|| stage_error(&stage.key, format!("{key} evaluates no candidate")))?
            .to_owned();
        evaluated.push((purpose_of(factory, key)?, result));
    }
    // The capability's requirements, judged on each candidate's evaluations.
    let capability = requirements::capability_of(factory, stage, &params)?;
    let staged: Vec<(String, Purpose, _)> = stage
        .sources("evaluations")
        .into_iter()
        .zip(&evaluated)
        .map(|(key, (purpose, result))| (key.to_owned(), *purpose, result.clone()))
        .collect();
    // Each candidate's gates, by purpose, with why: the weakest evaluation decides.
    let mut gates: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<Purpose, (Gate, String)>,
    > = std::collections::BTreeMap::new();
    for (purpose, result) in &evaluated {
        let (margin, bound) = (params.retention_margin, params.max_unpaired_share);
        let gate = gate_under(*purpose, result, &params);
        let why = reasons::reason(*purpose, result, gate, margin, bound);
        let held = gates.entry(result.name.clone()).or_default();
        if held.get(purpose).is_none_or(|(worse, _)| gate < *worse) {
            held.insert(*purpose, (gate, why));
        }
    }
    let lineage = lineage_of(kept_champion(factory, stage)?.1.as_ref())?;
    let generation = lineage.last().map_or(0, |p| p.generation + 1);
    let mut candidates = Vec::new();
    let mut best: Option<(f64, String)> = None;
    for (purpose, result) in &evaluated {
        let name = result.name.clone();
        let candidate = candidate_of(&factory.view(&name))?;
        let difference = result
            .statistics
            .get("difference")
            .and_then(serde_json::Value::as_f64);
        let held = &gates[&name];
        let point = point_of(&name, &evaluated, generation);
        let alarm = point
            .as_ref()
            .map(|p| divergence(&lineage, p, params.divergence_window));
        let diverging = matches!(alarm, Some(Signal::Diverging(_)));
        let judged = capability
            .as_ref()
            .map(|c| requirements::judged(c, &name, &staged, &params.required()));
        let eligible = held.values().all(|(g, _)| g.met())
            && params.required().iter().all(|p| held.contains_key(p))
            && !diverging
            && judged.iter().flatten().all(RequirementEvidence::met);
        // Ranked by its target difference; a promotion that does not require
        // a target improvement ranks it by the evaluations it does require.
        let ranks = *purpose == Purpose::Target || !params.required().contains(&Purpose::Target);
        if eligible && ranks {
            let gain = difference.unwrap_or(0.0);
            if best.as_ref().is_none_or(|(b, _)| gain > *b) {
                best = Some((gain, name.clone()));
            }
        }
        let shown: serde_json::Map<String, serde_json::Value> = Purpose::ALL
            .iter()
            .map(|p| {
                let state = held.get(p).map_or("missing", |(g, _)| g.name());
                (p.name().to_owned(), json!(state))
            })
            .collect();
        let why: serde_json::Map<String, serde_json::Value> = Purpose::ALL
            .iter()
            .map(|p| {
                let said = held.get(p).map_or(
                    "no evaluation of this purpose reached the release",
                    |(_, why)| why.as_str(),
                );
                (p.name().to_owned(), json!(said))
            })
            .collect();
        candidates.push(json!({
            "candidate": name, "purpose": purpose.name(), "decision": result.decision,
            "protected": result.protected, "signed": result.signature.is_some(),
            "difference": difference, "gates": shown, "gate_reasons": why, "eligible": eligible,
            "divergence": alarm.as_ref().map(signal_name), "point": point,
            "served_as": candidate.served_as, "artifacts": candidate.artifacts,
            "capability": params.capability, "requirements": judged,
        }));
    }
    let promoted = if promote {
        best.map(|(_, name)| name)
    } else {
        None
    };
    // The lineage the run leaves: its champion's, and the promoted
    // candidate's point when one is promoted.
    let mut left = lineage.clone();
    if let Some(name) = &promoted {
        left.extend(point_of(name, &evaluated, generation));
    }
    let champion = match &promoted {
        Some(name) => {
            let view = factory.view(name);
            let candidate = candidate_of(&view)?;
            let base = super::eval::training_base(factory, name)?;
            // The champion is served as the candidate is: an adapter on its
            // base, or the full model the trainer installed it as.
            let (served, adapter) = super::training::served_from(&view, &candidate, base)
                .map_err(|e| stage_error(&stage.key, e))?;
            let weights = match adapter {
                Some(file) => {
                    let digest = candidate
                        .adapter_artifact()
                        .map(|a| a.digest.clone())
                        .ok_or_else(|| stage_error(name, "records no adapter digest"))?;
                    Weights::Adapter(file, digest)
                }
                None => Weights::Checkpoint(
                    candidate
                        .checkpoint_artifacts()
                        .into_iter()
                        .map(|a| (view.join(&a.path), a.clone()))
                        .collect(),
                ),
            };
            champion_record(staging, served, weights, Some(name.clone()))?
        }
        None => match kept_champion(factory, stage)? {
            (_, Some(kept)) => {
                let weights = match (
                    &kept.adapter,
                    &kept.record.adapter_digest,
                    &kept.checkpoint,
                    &kept.record.checkpoint,
                ) {
                    (Some(file), Some(digest), _, _) => {
                        Weights::Adapter(file.clone(), digest.clone())
                    }
                    (_, _, Some(dir), Some(record)) => Weights::Checkpoint(
                        record
                            .files
                            .iter()
                            .map(|f| (dir.join(&f.path), kept_file(f)))
                            .collect(),
                    ),
                    _ => Weights::None,
                };
                champion_record(
                    staging,
                    kept.record.base.clone(),
                    weights,
                    kept.record.candidate.clone(),
                )?
            }
            (base, None) => champion_record(staging, base, Weights::None, None)?,
        },
    };
    let trained_from = promoted
        .as_deref()
        .map(|name| trained_from(factory, name))
        .transpose()?;
    let release = json!({
        "schema": RELEASE_SCHEMA, "promote": promote, "promoted": promoted,
        "candidates": candidates, "champion": champion, "lineage": left,
        "trained_from": trained_from,
    });
    write_json(&staging.path().join(RELEASE_FILE), &release)?;
    let text = report::report(&release);
    std::fs::write(staging.path().join("report.md"), text).map_err(io(staging.path()))
}

/// What the promoted candidate `name` (its training stage) was trained
/// on: the dataset stage its training read and that dataset's product, so
/// a reader walks from the release to the records that trained it and
/// knows when the run's dataset is no longer that product. It names no
/// directory: the run is the one that holds the release.
fn trained_from(factory: &Factory<'_>, name: &str) -> Result<TrainedFrom, RunError> {
    let dataset = factory
        .resolved
        .plan
        .stage(name)
        .and_then(|s| s.source("dataset"))
        .ok_or_else(|| stage_error(name, "trains on no dataset stage"))?
        .to_owned();
    let dataset_product = factory.product(&dataset)?.1.digest().to_string();
    Ok(TrainedFrom {
        training: name.to_owned(),
        dataset,
        dataset_product,
    })
}

/// Whether an evaluation met its purpose's gate, worst first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Gate {
    /// A protected plan's verdict without its signature.
    Unsigned,
    /// The candidate lost what the baseline could do.
    Regressed,
    /// It is not better.
    NotImproved,
    /// The evidence does not decide.
    Inconclusive,
    /// A retention evaluation found nothing lost.
    Retained,
    /// It is better.
    Improved,
}

impl Gate {
    fn met(self) -> bool {
        matches!(self, Self::Improved | Self::Retained)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Unsigned => "unsigned",
            Self::Regressed => "regressed",
            Self::NotImproved => "not-improved",
            Self::Inconclusive => "inconclusive",
            Self::Retained => "retained",
            Self::Improved => "improved",
        }
    }
}

/// The gate `result` meets for `purpose` under the promotion's `params`:
/// [`gate`], except that an evaluation of a required purpose that is not an
/// examiner-signed verdict is [`Gate::Unsigned`] when the promotion
/// requires one.
fn gate_under(
    purpose: Purpose,
    result: &splinter_core::factory::product::EvalResult,
    params: &PromotionParams,
) -> Gate {
    let signed = result.protected && result.signature.is_some();
    if params.require_signed && !signed && params.required().contains(&purpose) {
        return Gate::Unsigned;
    }
    gate(
        purpose,
        result,
        params.retention_margin,
        params.max_unpaired_share,
    )
}

/// The gate `result` meets for `purpose`.
fn gate(
    purpose: Purpose,
    result: &splinter_core::factory::product::EvalResult,
    margin: f64,
    max_unpaired_share: Option<f64>,
) -> Gate {
    if result.protected && result.signature.is_none() {
        return Gate::Unsigned;
    }
    if purpose == Purpose::Retention {
        return retention(&result.statistics, margin, max_unpaired_share);
    }
    match result.decision {
        Decision::Improved if attempts_left_out(&result.statistics, max_unpaired_share) => {
            Gate::Inconclusive
        }
        Decision::Improved => Gate::Improved,
        Decision::NotImproved => Gate::NotImproved,
        Decision::Inconclusive => match max_unpaired_share {
            Some(share) if improved_within(&result.statistics, share) => Gate::Improved,
            _ => Gate::Inconclusive,
        },
    }
}

/// The share of an evaluation's attempts that were left out of its
/// comparison (`unpaired_attempt_share`, which `evaluation.paired` states);
/// absent where the evaluation counts slots only.
fn attempt_share(statistics: &serde_json::Value) -> Option<f64> {
    statistics
        .get("unpaired_attempt_share")
        .and_then(serde_json::Value::as_f64)
}

/// Whether more attempts were left out of the comparison than the run's bound
/// allows (none, without one). A task paired on one attempt both arms decided
/// is no task paired when the arms left the rest undecided: what code cannot
/// grade is mostly what a long, correct answer says, and the arms' decided
/// attempts then favour whoever answers tersely.
fn attempts_left_out(statistics: &serde_json::Value, max_unpaired_share: Option<f64>) -> bool {
    attempt_share(statistics).is_some_and(|share| share > max_unpaired_share.unwrap_or(0.0))
}

/// Whether a development plan's paired sign test that is inconclusive only
/// because some slots went uncounted is improved on the slots both arms
/// counted, with the uncounted share at most `share`.
fn improved_within(statistics: &serde_json::Value, share: f64) -> bool {
    let number = |key: &str| statistics.get(key).and_then(serde_json::Value::as_f64);
    let (Some(pairs), Some(unpaired), Some(p), Some(alpha), Some(difference), Some(min)) = (
        number("pairs"),
        number("unpaired_slots"),
        number("p"),
        number("alpha"),
        number("difference"),
        number("min_difference"),
    ) else {
        return false;
    };
    let slots = pairs + unpaired;
    pairs > 0.0
        && slots > 0.0
        && (unpaired / slots).max(attempt_share(statistics).unwrap_or(0.0)) <= share
        && p < alpha
        && difference >= min
        && difference > 0.0
}

/// The retention gate of an evaluation's `statistics`, whichever measured
/// them; a measurement that is not there retains nothing (inconclusive).
///
/// * A development plan's paired sign test (`wins`, `losses`, `difference`,
///   `alpha`, `pairs`, `unpaired_slots`, and `pass_rate_difference` where the
///   evaluation counts tasks): inconclusive without a counted pair;
///   regressed on a loss the sign test finds significant or a pass-rate
///   difference (`pass_rate_difference`, else `difference`) below
///   `-margin`; else inconclusive when the share of slots
///   one arm did not count exceeds `max_unpaired_share` (any uncounted slot
///   when unset, the target rule); else retained.
/// * An examiner's aggregate (`gain`, `one_sided_lower`): retained only when
///   the one-sided lower bound clears `-margin` (non-inferiority);
///   regressed when the gain itself is past it; else inconclusive.
fn retention(statistics: &serde_json::Value, margin: f64, max_unpaired_share: Option<f64>) -> Gate {
    let number = |key: &str| statistics.get(key).and_then(serde_json::Value::as_f64);
    let count = |key: &str| {
        statistics
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    if let (Some(wins), Some(losses), Some(difference), Some(alpha)) = (
        count("wins"),
        count("losses"),
        // An evaluation that counts tasks states the difference of its pass
        // rates over attempts beside its sign test; the margin is held
        // against that, not against the share of tasks won or lost.
        number("pass_rate_difference").or_else(|| number("difference")),
        number("alpha"),
    ) {
        // Nothing counted retains nothing: zero pairs read as no difference.
        let (Some(pairs), Some(unpaired)) = (count("pairs"), count("unpaired_slots")) else {
            return Gate::Inconclusive;
        };
        if pairs == 0 {
            return Gate::Inconclusive;
        }
        let lost = splinter_model::stats::one_sided_p(losses, wins) < alpha;
        if lost || difference < -margin {
            return Gate::Regressed;
        }
        let share = (unpaired as f64 / (pairs + unpaired) as f64)
            .max(attempt_share(statistics).unwrap_or(0.0));
        return match max_unpaired_share {
            Some(bound) if share <= bound => Gate::Retained,
            None if share == 0.0 => Gate::Retained,
            _ => Gate::Inconclusive,
        };
    }
    match (number("gain"), number("one_sided_lower")) {
        (_, Some(lower)) if lower > -margin => Gate::Retained,
        (Some(gain), Some(_)) if gain < -margin => Gate::Regressed,
        _ => Gate::Inconclusive,
    }
}

/// The purpose the evaluation stage `key` states: an evaluation the plan
/// does not hold, or whose parameters do not read, is an error, never
/// counted as a target evaluation.
fn purpose_of(factory: &Factory<'_>, key: &str) -> Result<Purpose, RunError> {
    let stage = factory.resolved.plan.stage(key).ok_or_else(|| {
        stage_error(
            key,
            "the promotion names an evaluation the plan does not hold",
        )
    })?;
    crate::ops::purpose_of(&stage.operation, &stage.params)
        .ok_or_else(|| stage_error(key, format!("{} states no purpose", stage.operation)))
}

/// The stage identity's parameters: whether it promotes, the champion it
/// would keep, and for a promotion what it requires of each evaluation.
fn gates_of(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    promote: bool,
) -> Result<serde_json::Value, RunError> {
    let kept = kept_champion(factory, stage)?;
    let mut parameters =
        json!({ "promote": promote, "kept": kept.0, "kept_digest": kept.1.map(|c| c.digest) });
    if promote {
        let params: PromotionParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
        let purposes = stage
            .sources("evaluations")
            .iter()
            .map(|key| purpose_of(factory, key).map(Purpose::name))
            .collect::<Result<Vec<_>, _>>()?;
        parameters["requires"] = json!(params.required());
        parameters["retention_margin"] = json!(params.retention_margin);
        if let Some(share) = params.max_unpaired_share {
            parameters["max_unpaired_share"] = json!(share);
        }
        parameters["divergence_window"] = json!(params.divergence_window);
        parameters["purposes"] = json!(purposes);
    }
    let params: PromotionParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    if let Some(capability) = requirements::capability_of(factory, stage, &params)? {
        parameters["capability"] = json!({
            "name": capability.name,
            "acceptance": capability.file.acceptance,
            "retention": capability.file.retention,
        });
    }
    Ok(parameters)
}

/// Whether the stage promotes.
fn promote(stage: &PlannedStage) -> Result<bool, RunError> {
    stage
        .params::<PromotionParams>()
        .map(|p| p.promote)
        .map_err(|e| stage_error(&stage.key, e))
}

/// The model the run keeps when it promotes nothing: the baseline its
/// evaluations measured against (a champion, resolved).
fn kept_champion(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<(ModelRef, Option<Champion>), RunError> {
    let model = stage
        .sources("evaluations")
        .into_iter()
        .filter_map(|e| factory.resolved.plan.stage(e))
        .find_map(|e| baseline_of(factory, e).transpose())
        .ok_or_else(|| stage_error(&stage.key, "a release decides about evaluated candidates"))??;
    let champion = factory.champion(&stage.key, &model)?;
    Ok((model, champion))
}

/// The model the evaluation `stage` measured its candidate against: the
/// baseline role an `evaluation` names, or, for a paired comparison of
/// answers, the base its candidate was trained from.
fn baseline_of(
    factory: &Factory<'_>,
    evaluation: &PlannedStage,
) -> Result<Option<ModelRef>, RunError> {
    if let Ok(params) = evaluation.params::<EvaluationParams>() {
        return factory
            .resolved
            .model(&params.baseline)
            .cloned()
            .map(Some)
            .ok_or_else(|| {
                stage_error(
                    &evaluation.key,
                    format!("model role {} is not bound", params.baseline),
                )
            });
    }
    let Some(candidate) = evaluation.source("candidate") else {
        return Ok(None);
    };
    super::eval::training_base(factory, candidate).map(|base| Some(base.clone()))
}

/// A champion record, its adapter copied into the release product.
#[cfg(test)]
mod retention_spec {
    use super::*;
    use splinter_core::digest::Digest;
    use splinter_core::factory::product::{EvalResult, EVAL_SCHEMA};

    fn result(protected: bool, statistics: serde_json::Value) -> EvalResult {
        EvalResult {
            schema: EVAL_SCHEMA.into(),
            plan: Digest::of(b"plan"),
            protected,
            name: "lora".into(),
            baseline: None,
            candidate: None,
            decision: Decision::Inconclusive,
            statistics,
            signature: protected.then(|| "signed".into()),
        }
    }

    /// A promotion that requires signed verdicts holds a required purpose to
    /// one: an unprotected plan's improvement does not count, an examiner's
    /// signed one does, and a purpose it does not require is judged as before.
    #[test]
    fn a_promotion_requiring_signed_verdicts_counts_only_the_examiners() {
        let improved = |protected| EvalResult {
            decision: Decision::Improved,
            ..result(protected, json!({}))
        };
        let params = |require_signed, requires: Option<Vec<Purpose>>| PromotionParams {
            promote: true,
            requires,
            retention_margin: 0.05,
            divergence_window: 3,
            max_unpaired_share: None,
            capability: None,
            require_signed,
        };
        let target =
            |protected, p: &PromotionParams| gate_under(Purpose::Target, &improved(protected), p);
        assert_eq!(target(false, &params(false, None)), Gate::Improved);
        assert_eq!(target(false, &params(true, None)), Gate::Unsigned);
        assert_eq!(target(true, &params(true, None)), Gate::Improved);
        let transfer_only = params(true, Some(vec![Purpose::Transfer]));
        assert_eq!(
            target(false, &transfer_only),
            Gate::Improved,
            "not required"
        );
    }

    fn retention(protected: bool, statistics: serde_json::Value) -> Gate {
        gate(
            Purpose::Retention,
            &result(protected, statistics),
            0.05,
            None,
        )
    }

    /// A target evaluation left inconclusive only by uncounted slots is judged
    /// on the slots both arms counted when the uncounted share is within the
    /// run's bound, and stays inconclusive past it or without a bound.
    #[test]
    fn uncounted_slots_within_the_bound_do_not_block_a_clear_improvement() {
        let stats = json!({ "pairs": 200, "unpaired_slots": 4, "wins": 50, "losses": 1,
                            "p": 1e-12, "alpha": 0.05, "difference": 0.245, "min_difference": 0.0 });
        let target = |share| gate(Purpose::Target, &result(false, stats.clone()), 0.05, share);
        assert_eq!(target(None), Gate::Inconclusive);
        assert_eq!(target(Some(0.02)), Gate::Improved);
        assert_eq!(target(Some(0.01)), Gate::Inconclusive);
        let not_significant = json!({ "pairs": 200, "unpaired_slots": 1, "wins": 3, "losses": 2,
                                      "p": 0.5, "alpha": 0.05, "difference": 0.005, "min_difference": 0.0 });
        assert_eq!(
            gate(
                Purpose::Target,
                &result(false, not_significant),
                0.05,
                Some(0.02)
            ),
            Gate::Inconclusive
        );
    }

    /// Attempts left out of tasks that stay paired count toward the bound the
    /// release holds the unpaired share to, as tasks left out do: a clear
    /// improvement over few of the attempts is not one, and a retention over
    /// few of them retains nothing.
    #[test]
    fn attempts_left_out_count_toward_the_unpaired_bound() {
        let mut stats = json!({ "pairs": 8, "unpaired_slots": 0, "wins": 6, "losses": 0,
                                "p": 0.0156, "alpha": 0.05, "difference": 0.7, "min_difference": 0.0 });
        let improved = |stats: &serde_json::Value, share| {
            let mut result = result(false, stats.clone());
            result.decision = Decision::Improved;
            gate(Purpose::Target, &result, 0.05, share)
        };
        assert_eq!(improved(&stats, None), Gate::Improved);
        stats["unpaired_attempt_share"] = json!(0.75);
        assert_eq!(improved(&stats, None), Gate::Inconclusive);
        assert_eq!(improved(&stats, Some(0.2)), Gate::Inconclusive);
        assert_eq!(improved(&stats, Some(0.8)), Gate::Improved);
        let retained = paired(1, 1, 40, 0, 0.0);
        let with = |share: f64, bound| {
            let mut stats = retained.clone();
            stats["unpaired_attempt_share"] = json!(share);
            retention_within(stats, bound)
        };
        assert_eq!(with(0.5, Some(0.2)), Gate::Inconclusive);
        assert_eq!(with(0.1, Some(0.2)), Gate::Retained);
        assert_eq!(with(0.1, None), Gate::Inconclusive);
    }

    /// A development plan's paired sign test over `pairs` counted pairs and
    /// `unpaired` slots one arm did not count.
    fn paired(
        wins: u64,
        losses: u64,
        pairs: u64,
        unpaired: u64,
        difference: f64,
    ) -> serde_json::Value {
        json!({
            "wins": wins, "losses": losses, "pairs": pairs, "unpaired_slots": unpaired,
            "difference": difference, "alpha": 0.05,
        })
    }

    fn retention_within(statistics: serde_json::Value, share: Option<f64>) -> Gate {
        gate(Purpose::Retention, &result(false, statistics), 0.05, share)
    }

    /// A development plan's retention: a significant loss or a point
    /// difference below the negative margin regresses; anything else measured
    /// on counted pairs is retained.
    #[test]
    fn a_measured_retention_is_retained_unless_it_lost() {
        assert_eq!(retention(false, paired(3, 2, 40, 0, -0.01)), Gate::Retained);
        assert_eq!(
            retention(false, paired(0, 9, 40, 0, -0.02)),
            Gate::Regressed
        );
        assert_eq!(
            retention(false, paired(2, 3, 40, 0, -0.10)),
            Gate::Regressed
        );
    }

    /// A retention that counted no pair, or left more of its slots uncounted
    /// than the run's bound (any, without one: the target rule), decides
    /// nothing; a loss on the pairs it did count still regresses.
    #[test]
    fn a_retention_without_counted_pairs_or_past_the_unpaired_bound_is_inconclusive() {
        assert_eq!(
            retention_within(paired(0, 0, 0, 0, 0.0), None),
            Gate::Inconclusive
        );
        assert_eq!(
            retention_within(paired(0, 0, 0, 40, 0.0), Some(0.02)),
            Gate::Inconclusive
        );
        assert_eq!(
            retention_within(paired(1, 1, 10, 30, 0.0), Some(0.02)),
            Gate::Inconclusive
        );
        assert_eq!(
            retention_within(paired(1, 1, 99, 1, 0.0), Some(0.02)),
            Gate::Retained
        );
        assert_eq!(
            retention_within(paired(1, 1, 99, 1, 0.0), None),
            Gate::Inconclusive
        );
        assert_eq!(
            retention_within(paired(0, 9, 10, 30, -0.9), Some(0.02)),
            Gate::Regressed
        );
    }

    /// An examiner's retention is retained only when its one-sided lower bound
    /// clears the margin; a gain past the margin is a regression, and a bound
    /// that does not clear it otherwise decides nothing.
    #[test]
    fn a_signed_retention_is_held_to_its_one_sided_bound() {
        let kept = json!({ "gain": 0.0, "one_sided_lower": -0.02, "alpha": 0.05 });
        assert_eq!(retention(true, kept), Gate::Retained);
        let lost = json!({ "gain": -0.20, "one_sided_lower": -0.30, "alpha": 0.05 });
        assert_eq!(retention(true, lost), Gate::Regressed);
        let unsure = json!({ "gain": 0.0, "one_sided_lower": -0.12, "alpha": 0.05 });
        assert_eq!(retention(true, unsure), Gate::Inconclusive);
    }

    /// A retention evaluation that measured nothing retains nothing.
    #[test]
    fn a_retention_without_its_measurement_is_inconclusive() {
        assert_eq!(retention(false, json!({})), Gate::Inconclusive);
        assert_eq!(retention(false, json!({ "wins": 1 })), Gate::Inconclusive);
        assert_eq!(retention(true, json!({ "gain": 0.1 })), Gate::Inconclusive);
    }
}
