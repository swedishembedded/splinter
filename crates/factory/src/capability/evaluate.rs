// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements candidate evaluations and release decisions
// generated from what a capability states, with no pipeline written by hand,
// for its clients. If your team needs expertise in evaluating and releasing
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The recipe that evaluates a candidate on its capability's collections
//! and, when asked, promotes it by the capability's requirements: the
//! candidate's run's own recipe with one `evaluation` stage per evaluation
//! collection and a `promotion` stage, so no recipe is written by hand and
//! nothing the run computed is computed again.
//!
//! | Collection | Stage | Purpose | Gates the promotion |
//! |---|---|---|---|
//! | `evaluations` (held out) | `held-out` | target | yes |
//! | `collections.transfer` | `transfer` | transfer | yes |
//! | `retention.collections` | `retention` | retention | yes |
//! | `collections.negative-control` | `negative-control` | retention (it must not be lost) | yes |
//! | `final` (when asked) | `final` | target, under its protected plan | yes |
//! | `collections.efficiency` | `efficiency` | measured only | no |
//! | `collections.baseline` | `baseline` | measured only | no |
//!
//! A collection named for several kinds is evaluated once, under the kind
//! highest in the table. Every evaluation measures the candidate against
//! the base it was trained from, under the same plan, agent, budget and
//! environment: the baseline under the configuration the candidate is
//! evaluated under. Each open collection's plan is generated
//! ([`GeneratedPlan`]) and kept in the project under [`EVALUATIONS_DIR`],
//! named by its content, so a plan a run pinned is never changed; the final
//! collection is examined only through the capability's own protected plan.

use std::path::Path;

use serde_yaml::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::trial::RunBudget;

use super::{Capability, EvaluationKind};
use crate::ops::{names, Purpose};
use crate::task_run::{map, value, yaml};

/// The project directory the generated plans are kept in, one directory per
/// capability.
pub const EVALUATIONS_DIR: &str = "evaluations";

/// The significance level of every generated plan's improvement test.
pub const ALPHA: f64 = 0.05;

/// The id of the promotion stage that requires every purpose evaluated.
pub const PROMOTION_STAGE: &str = "release";

/// How every arm of the generated evaluations runs.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationSettings {
    /// The agent every arm runs (`sven`).
    pub agent: String,
    /// The environment file every arm runs in, relative to the project.
    pub environment: String,
    /// Attempts per task and arm.
    pub attempts: u32,
    /// The seed every plan's attempts draw from.
    pub seed: u64,
    /// The per-trial budget of every arm, when one is set.
    pub budget: Option<RunBudget>,
}

/// What to generate.
#[derive(Clone, Debug)]
pub struct EvaluationRequest<'a> {
    /// The capability.
    pub capability: &'a Capability,
    /// The recipe of the candidate's run.
    pub recipe: &'a str,
    /// The candidate: the `model.train` stage of that recipe that made it.
    pub candidate: &'a str,
    /// How every arm runs.
    pub settings: EvaluationSettings,
    /// Examine the sealed final collection too, through its protected plan.
    pub final_collection: bool,
    /// Add a promotion by the capability's requirements: `None` adds none;
    /// an empty list requires every purpose evaluated; otherwise the
    /// purposes the promotion requires (the capability's retention limit is
    /// judged whatever they are).
    pub promote: Option<Vec<Purpose>>,
}

/// One generated evaluation plan.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct GeneratedPlan {
    /// Its path in the project.
    pub path: String,
    /// Its text.
    pub text: String,
}

/// One evaluation stage the recipe gained.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct AddedEvaluation {
    /// The stage.
    pub stage: String,
    /// The kind of collection it evaluates.
    pub kind: EvaluationKind,
    /// The collection file.
    pub collection: String,
    /// The plan file it runs under.
    pub plan: String,
    /// What it measures the candidate for.
    pub purpose: Purpose,
    /// Whether the promotion reads it.
    pub gates: bool,
}

/// The generated recipe and what it adds to the candidate's run.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct GeneratedEvaluation {
    /// The recipe.
    pub recipe: String,
    /// The base model's role: every evaluation's baseline.
    pub baseline: String,
    /// The plans it runs under that the project must hold.
    pub plans: Vec<GeneratedPlan>,
    /// Its evaluation stages, in recipe order.
    pub evaluations: Vec<AddedEvaluation>,
    /// The promotion stage, when one was asked for.
    pub promotion: Option<String>,
}

/// The recipe `request` asks for.
///
/// # Errors
/// The recipe does not parse or has no such training stage, the stage
/// trains from no base role, the final collection is asked for and the
/// capability names none, or a promotion requires a purpose no collection
/// of the capability measures.
pub fn generate(request: &EvaluationRequest<'_>) -> Result<GeneratedEvaluation, String> {
    let mut doc: Value =
        serde_yaml::from_str(request.recipe).map_err(|e| format!("the run's recipe: {e}"))?;
    let stages = doc
        .get_mut("stages")
        .and_then(Value::as_sequence_mut)
        .ok_or("the run's recipe has no stages")?;
    let baseline = base_role(stages, request.candidate)?;
    let capability = request.capability;
    let mut generated = GeneratedEvaluation {
        recipe: String::new(),
        baseline: baseline.clone(),
        plans: Vec::new(),
        evaluations: Vec::new(),
        promotion: None,
    };
    let mut seen_kinds: Vec<EvaluationKind> = Vec::new();
    for (kind, collection) in evaluated_collections(capability, request.final_collection)? {
        let plan = match kind {
            EvaluationKind::Final => collection.plan.clone(),
            _ => {
                let plan = plan_of(capability, kind, &collection.file, &request.settings);
                let path = plan.path.clone();
                if !generated.plans.contains(&plan) {
                    generated.plans.push(plan);
                }
                path
            }
        };
        let (purpose, gates) = role_of(kind);
        let nth = seen_kinds.iter().filter(|k| **k == kind).count() + 1;
        seen_kinds.push(kind);
        let wanted = if nth == 1 {
            kind.name().to_owned()
        } else {
            format!("{}-{nth}", kind.name())
        };
        let stage = evaluation_stage(request, &plan, &baseline, purpose);
        let id = place(stages, &wanted, stage);
        generated.evaluations.push(AddedEvaluation {
            stage: id,
            kind,
            collection: collection.file,
            plan,
            purpose,
            gates,
        });
    }
    if let Some(narrowed) = &request.promote {
        let evaluated: Vec<Purpose> = Purpose::ALL
            .into_iter()
            .filter(|p| {
                generated
                    .evaluations
                    .iter()
                    .any(|e| e.gates && e.purpose == *p)
            })
            .collect();
        let required = if narrowed.is_empty() {
            evaluated.clone()
        } else {
            let mut required = Vec::new();
            for purpose in Purpose::ALL.into_iter().filter(|p| narrowed.contains(p)) {
                if !evaluated.contains(&purpose) {
                    return Err(format!(
                        "capability {} names no collection a {} evaluation measures, so a promotion cannot require it",
                        capability.name,
                        purpose.name()
                    ));
                }
                required.push(purpose);
            }
            required
        };
        if required.is_empty() {
            return Err(format!(
                "capability {} names no collection a promotion could be decided on",
                capability.name
            ));
        }
        let read: Vec<String> = generated
            .evaluations
            .iter()
            .filter(|e| e.gates && required.contains(&e.purpose))
            .map(|e| format!("$stages.{}.evaluation", e.stage))
            .collect();
        let wanted = if narrowed.is_empty() {
            PROMOTION_STAGE.to_owned()
        } else {
            let names: Vec<&str> = required.iter().map(|p| p.name()).collect();
            format!("{PROMOTION_STAGE}-{}", names.join("-"))
        };
        let names: Vec<&str> = required.iter().map(|p| p.name()).collect();
        let stage = map(vec![
            ("id", value(&wanted)),
            ("uses", value(names::PROMOTION)),
            ("inputs", map(vec![("evaluations", value(read))])),
            (
                "with",
                map(vec![
                    ("promote", value(true)),
                    ("requires", value(names)),
                    ("capability", value(&capability.name)),
                ]),
            ),
        ]);
        generated.promotion = Some(place(stages, &wanted, stage));
    }
    generated.recipe = yaml(&doc);
    Ok(generated)
}

/// Writes each of `plans` into the project in `project`, unless it holds
/// it already: a plan is named by its content, so one a run pinned is never
/// changed, and writing the same plans again writes nothing.
///
/// # Errors
/// A plan cannot be written, or its path holds another text.
pub fn write_plans(project: &Path, plans: &[GeneratedPlan]) -> Result<(), String> {
    for plan in plans {
        let path = project.join(&plan.path);
        match std::fs::read_to_string(&path) {
            Ok(held) if held == plan.text => continue,
            Ok(_) => {
                return Err(format!(
                    "{} holds another plan than its name says; move it away",
                    plan.path
                ))
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(format!("{}: {e}", plan.path))
            }
            Err(_) => {}
        }
        let parent = path.parent().unwrap_or(project);
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        let staged = parent.join(format!(".{}.partial", std::process::id()));
        std::fs::write(&staged, &plan.text)
            .and_then(|()| std::fs::rename(&staged, &path))
            .map_err(|e| format!("{}: {e}", plan.path))?;
    }
    Ok(())
}

/// The base role the `model.train` stage `candidate` of `stages` trains
/// from.
fn base_role(stages: &[Value], candidate: &str) -> Result<String, String> {
    let stage = stages
        .iter()
        .find(|s| s.get("id").and_then(Value::as_str) == Some(candidate))
        .ok_or_else(|| {
            let ids: Vec<&str> = stages
                .iter()
                .filter_map(|s| s.get("id").and_then(Value::as_str))
                .collect();
            format!(
                "the run has no stage {candidate}; its stages are {}",
                ids.join(", ")
            )
        })?;
    if stage.get("uses").and_then(Value::as_str) != Some(names::TRAIN) {
        return Err(format!(
            "{candidate} is not a {} stage, so it made no candidate to evaluate",
            names::TRAIN
        ));
    }
    stage
        .get("with")
        .and_then(|w| w.get("base"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("{candidate} names no base role to measure it against"))
}

/// A collection to evaluate: its file, and the plan of a final one.
struct Evaluated {
    file: String,
    plan: String,
}

/// The collections of `capability` to evaluate, each once, under the kind
/// the module's table puts first; the final one only when `examine_final`.
fn evaluated_collections(
    capability: &Capability,
    examine_final: bool,
) -> Result<Vec<(EvaluationKind, Evaluated)>, String> {
    const ORDER: [EvaluationKind; 6] = [
        EvaluationKind::HeldOut,
        EvaluationKind::Transfer,
        EvaluationKind::Retention,
        EvaluationKind::NegativeControl,
        EvaluationKind::Efficiency,
        EvaluationKind::Baseline,
    ];
    let kinds = capability.file.kinds();
    let mut out: Vec<(EvaluationKind, Evaluated)> = Vec::new();
    for wanted in ORDER {
        for (kind, file) in &kinds {
            let taken = out.iter().any(|(_, e)| super::same_path(&e.file, file));
            if *kind == wanted && !taken {
                out.push((
                    wanted,
                    Evaluated {
                        file: (*file).to_owned(),
                        plan: String::new(),
                    },
                ));
            }
        }
    }
    if examine_final {
        let last = capability.file.final_collection.as_ref().ok_or_else(|| {
            format!(
                "capability {} names no final collection to examine",
                capability.name
            )
        })?;
        // Before the measured-only kinds: it decides.
        let at = out
            .iter()
            .position(|(k, _)| matches!(k, EvaluationKind::Efficiency | EvaluationKind::Baseline))
            .unwrap_or(out.len());
        out.insert(
            at,
            (
                EvaluationKind::Final,
                Evaluated {
                    file: last.collection.clone(),
                    plan: last.plan.clone(),
                },
            ),
        );
    }
    Ok(out)
}

/// What an evaluation of `kind` measures the candidate for, and whether
/// the promotion reads it.
fn role_of(kind: EvaluationKind) -> (Purpose, bool) {
    match kind {
        EvaluationKind::HeldOut | EvaluationKind::Final => (Purpose::Target, true),
        EvaluationKind::Transfer => (Purpose::Transfer, true),
        EvaluationKind::Retention | EvaluationKind::NegativeControl => (Purpose::Retention, true),
        EvaluationKind::Efficiency | EvaluationKind::Baseline => (Purpose::Target, false),
    }
}

/// The plan of `capability`'s `kind` collection `collection`, named by its
/// content.
fn plan_of(
    capability: &Capability,
    kind: EvaluationKind,
    collection: &str,
    settings: &EvaluationSettings,
) -> GeneratedPlan {
    let body = yaml(&map(vec![
        ("schema", value(crate::eval_plan::EVAL_PLAN_SCHEMA)),
        ("collection", value(collection)),
        ("environment", value(&settings.environment)),
        ("attempts", value(settings.attempts)),
        ("seed", value(settings.seed)),
        ("decision", map(vec![("alpha", value(ALPHA))])),
    ]));
    let text = format!(
        "# Written by `splinter capability evaluate`: the plan of capability {}'s {} collection.\n{body}",
        capability.name,
        kind.name()
    );
    let digest = Digest::of(text.as_bytes());
    GeneratedPlan {
        path: format!(
            "{EVALUATIONS_DIR}/{}/{}-{}.yaml",
            capability.name,
            kind.name(),
            &digest.hex()[..12]
        ),
        text,
    }
}

/// The evaluation stage of the candidate under `plan` against `baseline`.
fn evaluation_stage(
    request: &EvaluationRequest<'_>,
    plan: &str,
    baseline: &str,
    purpose: Purpose,
) -> Value {
    let settings = &request.settings;
    let mut with = vec![
        ("plan", value(plan)),
        ("agent", value(&settings.agent)),
        ("baseline", value(baseline)),
        ("purpose", value(purpose)),
    ];
    if let Some(budget) = &settings.budget {
        with.push(("budget", value(budget)));
    }
    map(vec![
        ("uses", value(names::EVALUATION)),
        (
            "inputs",
            map(vec![(
                "candidate",
                value(format!("$stages.{}.model", request.candidate)),
            )]),
        ),
        ("with", map(with)),
    ])
}

/// Adds `stage` to `stages` as `wanted`, or as the first of `wanted-2`,
/// `wanted-3`, ... free; a stage of that id equal to it is kept instead of
/// added again. Its id, as placed.
fn place(stages: &mut Vec<Value>, wanted: &str, stage: Value) -> String {
    let mut n = 1;
    loop {
        let id = if n == 1 {
            wanted.to_owned()
        } else {
            format!("{wanted}-{n}")
        };
        let mut candidate = stage.clone();
        if let Value::Mapping(m) = &mut candidate {
            m.shift_remove("id");
            let mut with_id = serde_yaml::Mapping::new();
            with_id.insert("id".into(), value(&id));
            with_id.extend(std::mem::take(m));
            *m = with_id;
        }
        match stages
            .iter()
            .find(|s| s.get("id").and_then(Value::as_str) == Some(id.as_str()))
        {
            Some(held) if same_stage(held, &candidate) => return id,
            Some(_) => n += 1,
            None => {
                stages.push(candidate);
                return id;
            }
        }
    }
}

/// Whether two stage definitions are the same, whatever the order of
/// their keys.
fn same_stage(a: &Value, b: &Value) -> bool {
    let json = |v: &Value| serde_json::to_value(v).ok();
    json(a).is_some() && json(a) == json(b)
}

#[cfg(test)]
mod tests;
