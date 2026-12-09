// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements calibrated model judges whose verdicts
// carry the precision they were measured at, for its clients. If your team
// needs expertise in LLM-as-judge evaluation or reward modelling, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A judge measured against code, inside the run.
//!
//! `judge.calibrate` asks a judge about answers a code verifier already
//! decided, and records how often its passes and its fails agreed with
//! code: the product holds `calibration.json` (the
//! [`Calibration`] every judged verdict is gated by) and
//! `measurements.jsonl` (each labelled answer beside the judge's verdict
//! and reason). The labels are the decisions of verdicts at formal strength
//! or stronger; an answer only a judge graded is no label. The
//! measurement is refused when the answers hold fewer passes or fewer fails
//! than the stage states, and when the judge would grade its own answer.
//!
//! The calibration file a person wrote (`splinter judge calibrate`) has
//! the same format and is read the same way: it is the `calibration` input
//! of `answer.collect` wherever it is bound, and it is the stronger
//! measurement, since a judge calibrated on answers code can grade is
//! trusted on kinds code cannot.
//!
//! The answers' terms travel with the calibration: it is a product made of
//! the documents' text (a judge's reasons quote it), so one made of a
//! document under a data use agreement is itself restricted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::annotation::{Outcome, Strength};
use splinter_core::digest::Digest;
use splinter_core::experience::{Experience, Task};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_core::terms::UsagePolicy;
use splinter_eval::verifiers::calibration::{measure_tolerating, Calibration};
use splinter_knowledge::corpus::{item_terms, ItemTerms, TERMS_FILE};
use splinter_store::decision::decide;

use crate::execute::{write_json, Call, Execute, Outcome as Computed, STOPPED};
use crate::graph::CompiledPlan;
use crate::knowledge_ops::read_index;
use crate::plan::PlannedStage;
use crate::registry::{params, Contract, OperationSpec};
use crate::task_ops::read_attempts;

/// `judge.calibrate`.
pub const CALIBRATE: &str = "judge.calibrate";

/// The file a calibration is kept in: the product of `judge.calibrate`, and
/// what a person's calibration is read from.
const CALIBRATION_FILE: &str = "calibration.json";

/// What a stage whose labels fell short says instead of a calibration: the
/// labels it had and the labels it needed. A judge with no calibration but
/// this record is uncalibrated: it abstains on both outcomes and is not asked.
pub const UNCALIBRATED_FILE: &str = "uncalibrated.json";

/// Each labelled answer beside the verdict the judge gave it.
const MEASUREMENTS_FILE: &str = "measurements.jsonl";

/// How long a judge may take for one verdict, in seconds, unless stated.
pub(crate) const DEADLINE_SECONDS: u64 = 300;

/// The passes, and the fails, a calibration rests on at least, unless stated:
/// a precision measured on fewer is a guess.
const MIN_LABELS: usize = 10;

/// The most labelled answers a judge is measured on unless stated: each is a
/// call of the judge, and a precision stops moving long before every answer
/// of a large corpus has been asked about.
pub const DEFAULT_SAMPLE: usize = 200;

fn deadline() -> u64 {
    DEADLINE_SECONDS
}
fn labels() -> usize {
    MIN_LABELS
}

/// `judge.calibrate`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrateParams {
    /// The judge model's role.
    pub judge: String,
    /// The most labelled answers the judge is measured on, drawn by `seed`;
    /// [`DEFAULT_SAMPLE`] when unset.
    #[serde(default)]
    pub sample: Option<usize>,
    /// The seed of the draw.
    pub seed: u64,
    /// How long one verdict may take, in seconds.
    #[serde(default = "deadline")]
    pub deadline_seconds: u64,
    /// The fewest labelled passes the measurement is made on.
    #[serde(default = "labels")]
    pub min_passes: usize,
    /// The fewest labelled fails the measurement is made on.
    #[serde(default = "labels")]
    pub min_fails: usize,
}

/// The `judge.calibrate` operation.
pub struct Calibrate;

impl OperationSpec for Calibrate {
    fn stage_problems(&self, stage: &PlannedStage, compiled: &CompiledPlan) -> Vec<String> {
        params::<CalibrateParams>(&stage.params)
            .map(|p| calibration_problems(stage, &p, compiled))
            .unwrap_or_default()
    }
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: CALIBRATE,
            revision: 1,
            summary: "a judge's precision on passes and on fails, measured on answers code graded",
            inputs: vec![Port::new("answers", ArtifactKind::Files).many()],
            output: Port::new("calibration", ArtifactKind::Files),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
        }
        .describe::<CalibrateParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = params::<CalibrateParams>(value)?;
        if p.deadline_seconds == 0 || p.sample == Some(0) {
            return Err("needs a deadline of 1 second and a sample of at least one".into());
        }
        Ok(())
    }

    fn sends_document_text(&self) -> bool {
        true
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        params::<CalibrateParams>(value)
            .map(|p| vec![p.judge])
            .unwrap_or_default()
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// The calibration at `view`: the product of `judge.calibrate`, or the file a
/// person's `judge calibrate` wrote, which a recipe input holds under
/// `files/`, alone or in the directory bound. A view that holds more than one
/// is refused: which of them a stage is held to is not for the order of a
/// directory to say.
fn read_calibration(view: &Path) -> Result<Calibration, String> {
    let mut found: Vec<PathBuf> = [
        view.join(CALIBRATION_FILE),
        view.join("files").join(CALIBRATION_FILE),
    ]
    .into_iter()
    .filter(|path| path.is_file())
    .collect();
    let mut bound: Vec<PathBuf> = std::fs::read_dir(view.join("files"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path().join(CALIBRATION_FILE))
        .filter(|path| path.is_file())
        .collect();
    bound.sort();
    found.extend(bound);
    let path = match found.as_slice() {
        [] => return Err(format!("{} holds no {CALIBRATION_FILE}", view.display())),
        [path] => path,
        several => {
            let named: Vec<String> = several
                .iter()
                .map(|path| {
                    path.strip_prefix(view)
                        .unwrap_or(path)
                        .display()
                        .to_string()
                })
                .collect();
            return Err(format!(
                "{} holds more than one {CALIBRATION_FILE} ({}): bind the one that is the judge's",
                view.display(),
                named.join(", ")
            ));
        }
    };
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: not a calibration: {e}", path.display()))
}

/// What the judge is measured on: an answer code decided, with its label.
struct Labelled {
    task: Task,
    experience: Experience,
    label: Outcome,
}

/// The answers `judge.calibrate` reads.
struct Answers {
    /// The answers code decided, by experience.
    labelled: BTreeMap<String, Labelled>,
    /// Whether any item carries the terms of a data use agreement.
    restricted: bool,
}

/// The answers of `views` code decided, with the most restrictive terms any
/// item of them carries.
fn labelled(views: &[std::path::PathBuf]) -> Result<Answers, String> {
    let mut found = BTreeMap::new();
    let mut restricted = false;
    for view in views {
        let index = read_index(view)?;
        for item in index.items {
            let dir = view.join(&item.path);
            restricted |=
                item_terms(&dir).map_err(|e| e.to_string())? == Some(UsagePolicy::RestrictedDua);
            for attempt in read_attempts(&dir)? {
                let Some(decision) =
                    decide(&attempt.notes).filter(|d| d.strength >= Strength::Formal)
                else {
                    continue;
                };
                let id = attempt.experience.id().map_err(|e| e.to_string())?;
                found.entry(id.to_string()).or_insert_with(|| Labelled {
                    task: attempt.experience.to_task(),
                    label: if decision.passed {
                        Outcome::Pass
                    } else {
                        Outcome::Fail
                    },
                    experience: attempt.experience,
                });
            }
        }
    }
    Ok(Answers {
        labelled: found,
        restricted,
    })
}

/// At most `sample` of `drawn` (in the order of the draw), up to half of them
/// of each label and the rest filled from what is left in the same order: a
/// sample that holds few of one label because the answers hold few of it still
/// holds all it can, and one cut from the order alone is not left without a
/// label the answers have.
fn stratified(drawn: Vec<(String, Labelled)>, sample: usize) -> BTreeMap<String, Labelled> {
    let half = sample.div_ceil(2);
    let (mut passes, mut fails) = (0, 0);
    let (mut kept, mut rest) = (Vec::new(), Vec::new());
    for entry in drawn {
        let seen = match entry.1.label {
            Outcome::Pass => &mut passes,
            _ => &mut fails,
        };
        if *seen < half {
            *seen += 1;
            kept.push(entry);
        } else {
            rest.push(entry);
        }
    }
    // Both halves together may exceed the sample when it is odd: the order of
    // the draw decides which of them goes.
    kept.truncate(sample);
    let room = sample - kept.len();
    kept.extend(rest.into_iter().take(room));
    kept.into_iter().collect()
}

/// What a calibration was short of: the labels the answers held and the labels
/// it needed.
struct Shortfall {
    /// The labelled answers the judge was measured on, or would have been.
    n: usize,
    passes: usize,
    fails: usize,
    needed_passes: usize,
    needed_fails: usize,
    /// How the shortfall came about.
    cause: String,
}

/// The product of a stage whose labels fell short: no calibration, and the
/// record of the shortfall, for the people who read the run and for the
/// stages that hold a judge to a calibration, which treat the judge as
/// uncalibrated: abstaining on both outcomes and never asked. A shortfall of
/// code-decided labels is a fact of the run, not a failure of it.
fn uncalibrated(call: &Call<'_>, short: &Shortfall) -> Result<Computed, String> {
    let reason = format!(
        "the judge was not calibrated: {}, and a calibration needs {} passes and {} fails; \
         it abstains on both outcomes and is not asked",
        short.cause, short.needed_passes, short.needed_fails
    );
    write_json(
        &call.out.join(UNCALIBRATED_FILE),
        &json!({
            "reason": reason, "n": short.n, "passes": short.passes, "fails": short.fails,
            "needed_passes": short.needed_passes, "needed_fails": short.needed_fails,
        }),
    )?;
    std::fs::write(
        call.out.join("report.md"),
        format!("# Judge not calibrated\n\n{reason}\n"),
    )
    .map_err(|e| format!("report.md: {e}"))?;
    Ok(Computed::Produced)
}

impl Execute for Calibrate {
    fn implementation(&self) -> String {
        format!("{CALIBRATE} 4")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Computed, String> {
        let p = params::<CalibrateParams>(call.params)?;
        let model = call
            .models
            .get(&p.judge)
            .ok_or_else(|| format!("model role {} is not bound", p.judge))?;
        let views = call.inputs.get("answers").ok_or("no answers are bound")?;
        let Answers {
            labelled: mut found,
            restricted,
        } = labelled(views)?;
        // The draw: by the seed and the answer, so one more answer moves no other.
        let mut drawn: Vec<(String, Labelled)> = found.into_iter().collect();
        drawn.sort_by_cached_key(|(id, _)| {
            Digest::of(format!("{}:{id}", p.seed).as_bytes())
                .hex()
                .to_owned()
        });
        found = stratified(drawn, p.sample.unwrap_or(DEFAULT_SAMPLE));
        let count = |label| found.values().filter(|l| l.label == label).count();
        let (passes, fails) = (count(Outcome::Pass), count(Outcome::Fail));
        if passes < p.min_passes || fails < p.min_fails {
            return uncalibrated(
                call,
                &Shortfall {
                    n: passes + fails,
                    passes,
                    fails,
                    needed_passes: p.min_passes,
                    needed_fails: p.min_fails,
                    cause: format!(
                        "the answers hold {passes} passes and {fails} fails that code decided"
                    ),
                },
            );
        }
        if let Some(own) = found.values().find(|l| {
            let provenance = &l.experience.provenance;
            provenance.solver == model.identity
                || provenance.policy.as_deref() == Some(&model.identity)
        }) {
            return Err(format!(
                "judge role {} is the model that gave the answer to {:?}: a model does not grade its own answers",
                p.judge, own.task.instruction
            ));
        }
        let ids: Vec<&String> = found.keys().collect();
        let controls: Vec<(Task, Experience, Outcome)> = found
            .values()
            .map(|l| (l.task.clone(), l.experience.clone(), l.label))
            .collect();
        let measured = call.abortable(|abort| {
            let verifier = call.runtime.verifier(model, p.deadline_seconds, abort)?;
            let measured = measure_tolerating(&verifier, &controls).map_err(|e| e.to_string());
            // Calls the stop dropped are tolerated failures of the judge; a
            // calibration made of what was left would be a partial one.
            if abort.is_set() {
                return Err(STOPPED.to_owned());
            }
            measured
        });
        let (calibration, measurements) = measured?;
        // A call the judge failed leaves its answer out of the measurement;
        // what remains must still hold the labels a calibration needs. The
        // labels sufficed, so a shortfall here is the judge's outage, not a
        // fact of the run: the stage fails and a resume asks again, rather
        // than commit a product that leaves the judged kinds out for good.
        let answered = |label| {
            measurements
                .iter()
                .flatten()
                .filter(|m| m.label == label)
                .count()
        };
        let (passes, fails) = (answered(Outcome::Pass), answered(Outcome::Fail));
        if passes < p.min_passes || fails < p.min_fails {
            let failed: Vec<String> = measurements
                .iter()
                .filter_map(|m| m.as_ref().err().map(ToString::to_string))
                .collect();
            return Err(format!(
                "judge role {} answered {passes} passes and {fails} fails of the {} labelled answers it was asked about \
                 ({} calls failed, the first: {}); a calibration needs {} passes and {} fails",
                p.judge,
                controls.len(),
                failed.len(),
                failed.first().map_or("none", String::as_str),
                p.min_passes,
                p.min_fails
            ));
        }
        write_json(&call.out.join(CALIBRATION_FILE), &calibration)?;
        let lines: Vec<String> = ids
            .iter()
            .zip(&controls)
            .zip(&measurements)
            .map(|((id, (_, _, label)), measured)| match measured {
                Ok(m) => json!({ "experience": id, "label": m.label, "judged": m.judged, "evidence": m.evidence }),
                Err(why) => json!({ "experience": id, "label": label, "error": why.to_string() }),
            }
            .to_string())
            .collect();
        let path = call.out.join(MEASUREMENTS_FILE);
        std::fs::write(&path, lines.join("\n") + "\n")
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if restricted {
            write_json(
                &call.out.join(TERMS_FILE),
                &ItemTerms {
                    usage_policy: UsagePolicy::RestrictedDua,
                },
            )?;
        }
        Ok(Computed::Produced)
    }
}

/// What is wrong with a `judge.calibrate` stage: its judge is the model of
/// the answers it is measured on, which would grade its own answers.
fn calibration_problems(
    stage: &PlannedStage,
    params: &crate::judge_ops::CalibrateParams,
    compiled: &CompiledPlan,
) -> Vec<String> {
    stage
        .sources("answers")
        .into_iter()
        .filter_map(|source| compiled.stages.iter().find(|s| s.id == source))
        .filter(|upstream| upstream.operation == crate::task_ops::ANSWER)
        .filter_map(|upstream| {
            crate::registry::params::<crate::task_ops::AnswerParams>(&upstream.params)
                .ok()
                .map(|answers| (upstream, answers))
        })
        .filter(|(_, answers)| same_model(compiled, &params.judge, &answers.model))
        .map(|(upstream, _)| {
            format!(
                "its judge is the model of the answers it is measured on ({}): a model does not grade its own answers",
                upstream.id
            )
        })
        .collect()
}

/// The calibration a grader holds the judge at `view` to: `None` when the
/// run could not calibrate it (its stage wrote [`UNCALIBRATED_FILE`] and no
/// calibration), which abstains on both outcomes.
///
/// # Errors
/// As [`read_calibration`].
pub(crate) fn calibration_of(view: &Path) -> Result<Option<Calibration>, String> {
    if view.join(UNCALIBRATED_FILE).is_file() && !view.join(CALIBRATION_FILE).is_file() {
        return Ok(None);
    }
    read_calibration(view).map(Some)
}

/// Whether the roles `a` and `b` of `compiled` name one model: the same
/// role, or two bound to the same model. A judge is never the model it
/// grades, whatever role names it.
pub(crate) fn same_model(compiled: &CompiledPlan, a: &str, b: &str) -> bool {
    a == b
        || compiled
            .models
            .get(a)
            .zip(compiled.models.get(b))
            .is_some_and(|(a, b)| a == b)
}

#[cfg(test)]
mod tests {
    use splinter_core::annotation::Producer;

    use super::*;

    fn calibration_json(n: usize) -> String {
        serde_json::to_string(&Calibration {
            id: Digest::of(format!("measured {n}").as_bytes()),
            producer: Producer {
                name: "judge".into(),
                version: "1".into(),
            },
            n,
            precision_pass: Some(1.0),
            precision_fail: Some(1.0),
            abstain_rate: Some(0.0),
        })
        .unwrap()
    }

    /// A calibration bound by directory is the one it holds; two of them are
    /// two judges' and which one a stage uses is not for the directory
    /// order to say.
    #[test]
    fn a_directory_of_calibrations_is_read_only_when_it_holds_one() {
        let view = tempfile::tempdir().unwrap();
        for (name, n) in [("b", 2), ("a", 1)] {
            let dir = view.path().join("files").join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(CALIBRATION_FILE), calibration_json(n)).unwrap();
        }
        let why = read_calibration(view.path()).unwrap_err();
        assert!(
            why.contains("more than one") && why.contains("files/a") && why.contains("files/b"),
            "{why}"
        );
        std::fs::remove_dir_all(view.path().join("files/b")).unwrap();
        assert_eq!(read_calibration(view.path()).unwrap().n, 1);
    }
}
