// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements grading of agent trajectories by criteria
// people state, measured by code where code can and by a schema-bound model
// elsewhere, for its clients. If your team needs expertise in evaluating
// agent behaviour beyond pass and fail, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Grades of a project's trajectories: by code and the verifier (no model
//! is asked), by a person, read back, and where the two disagree. A policy
//! with model criteria is graded by a batch ([`super::run_batch`]).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::{grading_policy, item_of, CurateError};
use crate::curation::grading::{self, Disagreement, Grade, Grader, Score, GRADE_SCHEMA};
use crate::curation::{file, GRADES_FILE};
use crate::refine::TrialName;

/// Grades the trial `trial` by the verifier and code criteria of the
/// grading policy `policy` of `project`, appended to the grade file; the
/// grade.
///
/// # Errors
/// The policy or the trial cannot be read; the policy grades a criterion by
/// its model (grade it by a batch); the file cannot be written.
pub fn grade_by_code(
    project: &Path,
    policy: &str,
    trial: &TrialName,
) -> Result<Grade, CurateError> {
    let (policy, _) = grading_policy(project, policy)?;
    if let Some(c) = policy.model_criteria().next() {
        return Err(CurateError::one(format!(
            "policy {} grades {} by its model: grade it by a batch",
            policy.name,
            c.criterion.as_str()
        )));
    }
    let item = item_of(project, trial)?;
    let grade = Grade {
        schema: GRADE_SCHEMA.into(),
        trace: item.trace.clone(),
        trial: item.trial.clone(),
        policy: policy.reference(),
        grader: Grader::Code,
        input: item.digest(),
        scores: policy.code_scores(&item),
        at: crate::curation::now(),
    };
    grading::append(&file(project, GRADES_FILE), &grade)?;
    Ok(grade)
}

/// A person's grade of a trajectory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonGrade {
    /// The trial.
    pub trial: TrialName,
    /// The grading policy, by name or path.
    pub policy: String,
    /// Each criterion's score and why, by criterion name.
    pub scores: BTreeMap<String, (f64, String)>,
    /// Who.
    pub author: String,
}

/// Appends a person's grade, kept apart from the model's; the grade.
///
/// # Errors
/// The policy or the trial cannot be read; no author; a score is not one
/// the policy takes; the file cannot be written.
pub fn grade_by_person(project: &Path, request: &PersonGrade) -> Result<Grade, CurateError> {
    if request.author.trim().is_empty() {
        return Err(CurateError::one("a person's grade names who gave it"));
    }
    let (policy, _) = grading_policy(project, &request.policy)?;
    let scores: BTreeMap<String, Score> = request
        .scores
        .iter()
        .map(|(name, (value, evidence))| {
            (
                name.clone(),
                Score {
                    value: Some(*value),
                    evidence: evidence.clone(),
                    by: grading::By::Person,
                },
            )
        })
        .collect();
    let problems = policy.person_problems(&scores);
    if !problems.is_empty() {
        return Err(CurateError::Refused(problems));
    }
    let item = item_of(project, &request.trial)?;
    let grade = Grade {
        schema: GRADE_SCHEMA.into(),
        input: item.trace.clone(),
        trace: item.trace,
        trial: item.trial,
        policy: policy.reference(),
        grader: Grader::Person {
            author: request.author.clone(),
        },
        scores,
        at: crate::curation::now(),
    };
    grading::append(&file(project, GRADES_FILE), &grade)?;
    Ok(grade)
}

/// Every grade of `project`, of the trace `trace` when given, in the order
/// written.
///
/// # Errors
/// The grade file holds a line that is not a grade.
pub fn grades(project: &Path, trace: Option<&Digest>) -> Result<Vec<Grade>, CurateError> {
    Ok(grading::read(&file(project, GRADES_FILE))?
        .into_iter()
        .filter(|g| trace.is_none_or(|t| &g.trace == t))
        .collect())
}

/// Where a person's and the model's (or code's) latest grades under the
/// grading policy `policy` of `project` disagree beyond its tolerance.
///
/// # Errors
/// The policy or the grade file cannot be read.
pub fn disagreements(project: &Path, policy: &str) -> Result<Vec<Disagreement>, CurateError> {
    let (policy, _) = grading_policy(project, policy)?;
    Ok(grading::disagreements(
        &grades(project, None)?,
        &policy.name,
        policy.tolerance,
    ))
}
