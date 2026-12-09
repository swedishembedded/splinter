// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations whose every verdict is
// produced by code that names itself, for its clients. If your team needs
// expertise in rigorous answer verification, you can procure our services
// by sending an email to info@swedishembedded.com.

//! `answer.collect`: a task answered in process and graded by the verifiers
//! of the kind its item states; see the module documentation of [`super`].
//!
//! The one answering operation has three uses. A student answers the
//! instruction closed-book. A teacher (`role: teacher`) is shown the task's
//! evidence beside it, as every open-book solve is
//! ([`splinter_agent::solve::open_book_prompt`]), and its solves are recorded
//! as a teacher's. Who answers and what is shown are separate: a student with
//! `open_book` is shown the evidence too (reading a document it was not
//! trained on) and stays a student. A candidate bound to the stage serves the stage's model
//! from its adapter, so an exam asks what training made. A judge grades what
//! code cannot, behind the calibration it was measured by; a stage that
//! binds the answers of an earlier stage as `completes` keeps the answers code
//! decided as they are, grades again with its own verifiers (the judge among
//! them) the answers code left undecided, as stored, and answers only the
//! tasks that stage rejected. The model is asked once per task, and the judge
//! is asked about no more than code could not decide.

use std::path::PathBuf;
use std::time::Duration;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_agent::abort::Abort;
use splinter_agent::solve::{open_book_prompt, solve_prompted, Solution, SolveOptions};
use splinter_core::clock::{Clock, SystemClock};
use splinter_core::experience::{Provenance, Task};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_eval::verifiers::calibration::{CalibratedJudge, DEFAULT_MIN_PRECISION};
use splinter_eval::verifiers::Verifier;
use splinter_knowledge::corpus::TERMS_FILE;
use splinter_knowledge::material::teacher_material;

use super::grading::{grading, item_kind, Grading};
use super::{attempt_file, read_attempts, source_store, Attempt, SOURCES_DIR, TASK_FILE};
use crate::execute::ModelRuntime;
use crate::execute::{write_json, Call, Execute, Outcome};
use crate::graph::CompiledPlan;
use crate::judge_ops::{
    read_calibration, CALIBRATION_FILE, DEADLINE_SECONDS, STOPPED, UNCALIBRATED_FILE,
};
use crate::knowledge_ops::read_index;
use crate::plan::PlannedStage;
use crate::registry::{params, Contract, OperationSpec};

/// `answer.collect`.
pub const ANSWER: &str = "answer.collect";

fn one() -> u32 {
    1
}
fn deadline() -> u64 {
    DEADLINE_SECONDS
}
fn min_precision() -> f64 {
    DEFAULT_MIN_PRECISION
}

/// Who the answering model is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// The student: asked the instruction alone, closed-book.
    #[default]
    Student,
    /// The teacher: shown the evidence the task rests on beside the
    /// instruction. Its verified answers are training data for a student; they
    /// say nothing of what a student knows.
    Teacher,
}

/// `answer.collect`'s parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnswerParams {
    /// The answering model's role.
    pub model: String,
    /// Who the answering model is: `student` (the default) or `teacher`.
    #[serde(default)]
    pub role: Role,
    /// Whether the model is shown the evidence the task rests on beside the
    /// instruction (reading the document, not remembering it). A teacher is
    /// always shown it; a student that is shown it is still a student, so its
    /// answers are not a teacher's and a candidate may be asked this way.
    #[serde(default)]
    pub open_book: bool,
    /// Answers per task.
    #[serde(default = "one")]
    pub attempts: u32,
    /// How long one answer may take, in seconds.
    #[serde(default = "deadline")]
    pub deadline_seconds: u64,
    /// The role of the model that grades what code cannot. It is another
    /// model than `model`, and the stage binds the `calibration` it was
    /// measured by.
    #[serde(default)]
    pub judge: Option<String>,
    /// The precision, on its passes and on its fails, a judge's verdict
    /// needs to stand; below it the judge abstains.
    #[serde(default = "min_precision")]
    pub min_precision: f64,
    /// Whether the judge stands only when it reaches `min_precision` on
    /// passes and on fails both, abstaining on everything otherwise. An
    /// assessment sets it: a judge that stands on its fails alone leaves
    /// the long correct answers it cannot credit undecided, and what is
    /// decided then favours the arm that answers tersely.
    #[serde(default)]
    pub judge_both_outcomes: bool,
}

/// The `answer.collect` operation.
pub struct Answer;

impl OperationSpec for Answer {
    fn stage_problems(&self, stage: &PlannedStage, compiled: &CompiledPlan) -> Vec<String> {
        params::<AnswerParams>(&stage.params)
            .map(|p| answer_problems(stage, &p, compiled))
            .unwrap_or_default()
    }
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: ANSWER,
            revision: 2,
            summary:
                "a task answered in process by a student or a teacher and graded by its kind's \
                verifiers, a calibrated judge among them",
            inputs: vec![
                Port::new("task", ArtifactKind::Files),
                Port::new("calibration", ArtifactKind::Files).optional(),
                Port::new("candidate", ArtifactKind::Model).optional(),
                Port::new("completes", ArtifactKind::Files).optional(),
            ],
            output: Port::new("answers", ArtifactKind::Files),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
        }
        .describe::<AnswerParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = params::<AnswerParams>(value)?;
        if p.attempts == 0 || p.deadline_seconds == 0 {
            return Err("needs at least one attempt and a deadline of 1 second".into());
        }
        if !(0.0..=1.0).contains(&p.min_precision) {
            return Err(format!(
                "min_precision {} is not in [0, 1]",
                p.min_precision
            ));
        }
        Ok(())
    }

    fn sends_document_text(&self) -> bool {
        true
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        params::<AnswerParams>(value)
            .map(|p| std::iter::once(p.model).chain(p.judge).collect())
            .unwrap_or_default()
    }

    fn candidate_role(&self, value: &Value) -> Option<String> {
        params::<AnswerParams>(value).ok().map(|p| p.model)
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// The calibrated judge a stage grades with: the model of its role, held to
/// the calibration bound, as precise as `min_precision` asks.
fn calibrated_judge(
    call: &Call<'_>,
    p: &AnswerParams,
    runtime: &ModelRuntime,
    abort: &Abort,
) -> Result<Option<Box<dyn Verifier>>, String> {
    let Some(role) = &p.judge else {
        return Ok(None);
    };
    let judge = call
        .models
        .get(role)
        .ok_or_else(|| format!("model role {role} is not bound"))?;
    let answering = &call.models[&p.model];
    if judge.identity == answering.identity {
        return Err(format!(
            "judge role {role} is the answering model {}: a model does not grade its own answers",
            answering.identity
        ));
    }
    let view = call
        .inputs
        .get("calibration")
        .and_then(|v| v.first())
        .ok_or_else(|| format!("judge role {role} has no calibration bound: a judge's verdict stands only above the precision it was measured at"))?;
    // A judge the run could not calibrate abstains on both outcomes: none of
    // its verdicts stands, and none is asked of it.
    if view.join(UNCALIBRATED_FILE).is_file() && !view.join(CALIBRATION_FILE).is_file() {
        return Ok(None);
    }
    let calibration = read_calibration(view)?;
    let gated = CalibratedJudge::new(
        runtime.verifier(judge, p.deadline_seconds, abort)?,
        calibration,
        p.min_precision,
    )
    .map_err(|e| format!("the calibration is not of judge role {role}: {e}"))?;
    let gated = if p.judge_both_outcomes {
        gated.on_both_outcomes()
    } else {
        gated
    };
    Ok(Some(Box::new(gated)))
}

/// The answers an earlier stage made to this item, bound as `completes`.
struct Earlier {
    /// The earlier stage's item.
    dir: PathBuf,
    attempts: Vec<Attempt>,
}

impl Earlier {
    /// Whether code alone decided every attempt, so that nothing is left for
    /// this stage's judge to say. An attempt no verdict decided (the
    /// verifiers abstained, or only a constraint passed) is graded again.
    fn decided(&self) -> bool {
        !self.attempts.is_empty()
            && self
                .attempts
                .iter()
                .all(|a| splinter_store::decision::reward(&a.notes).is_some())
    }
}

/// The earlier stage's answers to this item, when the stage binds them as
/// `completes` and that stage produced the item.
fn earlier_answers(call: &Call<'_>) -> Result<Option<Earlier>, String> {
    let Some(earlier) = call.inputs.get("completes").and_then(|v| v.first()) else {
        return Ok(None);
    };
    let id = call
        .item
        .as_deref()
        .ok_or("completes carries over answers item by item: run the stage once per task")?;
    let Some(answered) = read_index(earlier)?.items.into_iter().find(|i| i.id == id) else {
        return Ok(None);
    };
    let dir = earlier.join(&answered.path);
    let attempts = read_attempts(&dir)?;
    Ok(Some(Earlier { dir, attempts }))
}

/// What one attempt cost, as the provider reported it: a figure it did not
/// report is absent.
fn usage_of(solution: &Solution) -> Value {
    let usage = &solution.usage;
    json!({
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cached_tokens": usage.cached_tokens,
        "cost_usd": usage.cost_usd,
        "turns": usage.turns,
        "wall_seconds": usage.wall_time.as_secs_f64(),
    })
}

impl Execute for Answer {
    fn implementation(&self) -> String {
        format!("{ANSWER} 5")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        call.abortable(|abort| answer(call, abort))
    }
}

/// One task answered, graded and written; the model's answers and the judge's
/// are dropped where they wait once `abort` is set.
fn answer(call: &Call<'_>, abort: &Abort) -> Result<Outcome, String> {
    let p = params::<AnswerParams>(call.params)?;
    let earlier = earlier_answers(call)?;
    if let Some(earlier) = earlier.as_ref().filter(|e| e.decided()) {
        crate::tree::link_tree(&earlier.dir, &call.out).map_err(|e| e.to_string())?;
        return Ok(Outcome::Produced);
    }
    let model = call
        .models
        .get(&p.model)
        .ok_or_else(|| format!("model role {} is not bound", p.model))?;
    let judge = calibrated_judge(call, &p, call.runtime, abort)?;
    let dir = call
        .inputs
        .get("task")
        .and_then(|v| v.first())
        .ok_or("no task is bound")?;
    let task: Task = serde_json::from_str(
        &std::fs::read_to_string(dir.join(TASK_FILE)).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let kind = match item_kind(dir, &task) {
        Ok(kind) => kind,
        Err(why) => return Ok(Outcome::Rejected(why)),
    };
    let stored = dir.join(SOURCES_DIR);
    let sources = stored.is_dir().then(|| source_store(&stored));
    if stored.is_dir() {
        // The answers keep the evidence they are graded against.
        crate::tree::link_tree(&stored, &call.out.join(SOURCES_DIR)).map_err(|e| e.to_string())?;
    }
    // And the terms of the document it came from, which the stages that
    // read the answers are held to.
    if dir.join(TERMS_FILE).is_file() {
        std::fs::copy(dir.join(TERMS_FILE), call.out.join(TERMS_FILE))
            .map_err(|e| format!("{TERMS_FILE}: {e}"))?;
    }
    let prompt = match (p.role == Role::Teacher || p.open_book, &sources) {
        (false, _) => task.instruction.clone(),
        (true, Some(store)) => {
            let material = teacher_material(store, &task).map_err(|e| e.to_string())?;
            if material.is_empty() {
                return Ok(Outcome::Rejected(
                    "the task rests on no material to show the model".into(),
                ));
            }
            open_book_prompt(&task.instruction, &material)
        }
        (true, None) => {
            return Ok(Outcome::Rejected(
                "the item holds no sources to show the model".into(),
            ))
        }
    };
    let scratch = crate::execute::scratch_in(&call.out).map_err(|e| e.to_string())?;
    let Grading {
        environment,
        verifiers,
    } = match grading(&task, &kind, sources.as_ref(), scratch.path(), judge) {
        Ok(grading) => grading,
        Err(why) => return Ok(Outcome::Rejected(why)),
    };
    // Answers the earlier stage left undecided are graded again as they are
    // stored: the model is asked once per task, whatever stage grades it.
    let attempts = earlier.as_ref().map_or(p.attempts, |e| {
        u32::try_from(e.attempts.len()).unwrap_or(u32::MAX)
    });
    for attempt in 0..attempts {
        let experience = match &earlier {
            Some(earlier) => {
                let stored = earlier.dir.join(attempt_file("usage", attempt));
                if stored.is_file() {
                    std::fs::copy(&stored, call.out.join(attempt_file("usage", attempt)))
                        .map_err(|e| format!("{}: {e}", stored.display()))?;
                }
                earlier.attempts[attempt as usize].experience.clone()
            }
            None => {
                let solution = call
                    .runtime
                    .get()?
                    .block_on(abort.guard(solve_prompted(
                        &task,
                        &prompt,
                        &environment,
                        model.provider(),
                        model.transport(SolveOptions::new(Duration::from_secs(p.deadline_seconds))),
                    )))
                    .map_err(|_| STOPPED.to_owned())?
                    .map_err(|e| e.to_string())?;
                write_json(
                    &call.out.join(attempt_file("usage", attempt)),
                    &usage_of(&solution),
                )?;
                let provenance = Provenance {
                    solver: model.identity.clone(),
                    generator: None,
                    policy: None,
                    prompt_digests: Vec::new(),
                    attempt: (p.attempts > 1).then_some(attempt),
                    teacher: p.role == Role::Teacher,
                    open_book: p.role != Role::Teacher && p.open_book,
                    created_at: SystemClock.utc_now(),
                };
                solution
                    .into_experience(task.clone(), provenance)
                    .map_err(|e| e.to_string())?
            }
        };
        let report = verifiers
            .run(&task, &experience)
            .map_err(|e| e.to_string())?;
        if let Some((producer, why)) = report.errors.first() {
            return Err(format!(
                "{} could not grade the answer: {why}",
                producer.name
            ));
        }
        write_json(
            &call.out.join(attempt_file("experience", attempt)),
            &experience,
        )?;
        write_json(
            &call.out.join(attempt_file("verdicts", attempt)),
            &report.annotations,
        )?;
    }
    Ok(Outcome::Produced)
}

/// What is wrong with an `answer.collect` stage's judge, calibration and
/// candidate: a judge stands only on a calibration, it is never the model
/// that answers (whatever role names it), and a model is answered by one
/// candidate in one role.
fn answer_problems(
    stage: &PlannedStage,
    params: &crate::task_ops::AnswerParams,
    compiled: &CompiledPlan,
) -> Vec<String> {
    let mut out = Vec::new();
    let calibrated = stage.inputs.contains_key("calibration");
    match (&params.judge, calibrated) {
        (Some(_), false) => out.push(
            "names a judge and binds no calibration: its verdict stands only above the precision it was measured at"
                .to_owned(),
        ),
        (None, true) => out.push("binds a calibration and names no judge".to_owned()),
        _ => {}
    }
    if params
        .judge
        .as_deref()
        .is_some_and(|judge| crate::judge_ops::same_model(compiled, judge, &params.model))
    {
        out.push(
            "its judge is the model that answers: a model does not grade its own answers"
                .to_owned(),
        );
    }
    if stage.inputs.contains_key("completes") && stage.foreach.is_none() {
        out.push(
            "binds the answers it completes and runs once: they are carried over task by task, so run it once per task"
                .to_owned(),
        );
    }
    if params.role == crate::task_ops::Role::Teacher && stage.inputs.contains_key("candidate") {
        out.push("serves a candidate as its teacher: a teacher is shown the evidence, a candidate is examined without it".to_owned());
    }
    out
}
