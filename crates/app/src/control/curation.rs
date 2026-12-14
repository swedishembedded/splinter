// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Curation through `splinter_sdk::curation`, each action the operation its
//! CLI verb performs: a verdict on a proposal (`decide`: accepted,
//! rejected with the reason, or changed to the person's own decision,
//! checked by the policy's own checks on every edit), the routine
//! proposals accepted (`accept_routine`), a policy file edited and checked
//! as `curation check` checks it, a person's grade (`grade_by_person`), and
//! a batch of grades or proposals over chosen trajectories planned on every
//! edit (`preview_batch`) and started as a detached job (`start_batch`).

use std::collections::BTreeMap;
use std::path::Path;

use serde_yaml::{Mapping, Value};
use splinter_sdk::authoring::{Launch, Started};
use splinter_sdk::curation::{
    self, BatchKind, BatchRequest, DecisionReply, PersonGrade, Verdict, POLICIES_DIR,
    PROPOSALS_FILE,
};
use splinter_sdk::project::{ControllerCommand, Detached};
use splinter_sdk::query::TrialFilter;
use splinter_sdk::trajectories::{self, TrialName};
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::{Config, Jobs};

use crate::document::DocField;
use crate::model::TrialKey;
use crate::sanitize::{clean, clean_line};

fn line(e: impl ToString) -> String {
    clean_line(&e.to_string())
}

fn digest(id: &str) -> Result<Digest, String> {
    Digest::parse(id).map_err(line)
}

/// The mapping `text` holds, with every key not in `keys` a problem.
fn options(text: &str, what: &str, keys: &[&str]) -> Result<Mapping, Vec<String>> {
    let document: Value =
        serde_yaml::from_str(text).map_err(|e| vec![line(format!("the {what}: {e}"))])?;
    let map = match document {
        Value::Mapping(map) => map,
        Value::Null => Mapping::new(),
        _ => return Err(vec![format!("the {what} is not a mapping")]),
    };
    let unknown: Vec<String> = map
        .keys()
        .filter_map(|k| k.as_str())
        .filter(|k| !keys.contains(k))
        .map(|k| {
            line(format!(
                "unknown option {k:?} (the options are {})",
                keys.join(", ")
            ))
        })
        .collect();
    if unknown.is_empty() {
        Ok(map)
    } else {
        Err(unknown)
    }
}

fn text_of(map: &Mapping, key: &str) -> Option<String> {
    map.get(key)
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// The person's name a verdict, a grade or a release is recorded under.
fn author(config: &Config) -> String {
    config.jobs.owner.clone()
}

// ---- a verdict on a proposal ----------------------------------------------

/// The fields of a verdict's form.
pub(super) fn decision_fields() -> Vec<DocField> {
    vec![
        DocField::new(
            &["verdict"],
            "accept, reject or change",
            "what the person decides",
            false,
        ),
        DocField::new(&["reason"], "text", "why, for a rejection", false),
        DocField::new(
            &["decision"],
            "decision",
            "the decision a change writes: admission, messages with dispositions and reasons",
            true,
        ),
    ]
}

/// The verdict's document: accept, with the proposed decision to change.
pub(super) fn decision_starter(root: &Path, proposal: &str) -> Result<String, String> {
    let id = digest(proposal)?;
    let proposals = read_proposals(&root.join(PROPOSALS_FILE))?;
    let found = proposals
        .iter()
        .rev()
        .find(|p| p.id == id)
        .ok_or_else(|| format!("no proposal {proposal}"))?;
    let mut text = "verdict: accept   # accept, reject or change\nreason: \"\"\n".to_owned();
    match &found.decision {
        Some(d) => {
            let mut doc = Mapping::new();
            doc.insert(
                Value::from("decision"),
                serde_yaml::to_value(d).map_err(line)?,
            );
            text.push_str(&serde_yaml::to_string(&doc).map_err(line)?);
        }
        None => text.push_str(
            "# the proposal holds no decision: change it to the person's own\ndecision:\n  \
             admission: { decision: reject, objectives: [] }\n  messages: []\n  reason: \"\"\n",
        ),
    }
    Ok(clean(&text))
}

fn read_proposals(path: &Path) -> Result<Vec<curation::Proposal>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", path.display())))
        .collect()
}

/// The verdict `text` states.
fn verdict(text: &str) -> Result<Verdict, Vec<String>> {
    let map = options(text, "verdict", &["verdict", "reason", "decision"])?;
    match text_of(&map, "verdict").as_deref() {
        Some("accept") => Ok(Verdict::Accept),
        Some("reject") => match text_of(&map, "reason") {
            Some(reason) => Ok(Verdict::Reject { reason }),
            None => Err(vec!["a rejection says why (reason)".into()]),
        },
        Some("change") => {
            let decision = map
                .get("decision")
                .cloned()
                .ok_or_else(|| vec!["a change states the decision".to_owned()])?;
            serde_yaml::from_value::<DecisionReply>(decision)
                .map(|decision| Verdict::Change { decision })
                .map_err(|e| vec![line(format!("the decision: {e}"))])
        }
        other => Err(vec![format!(
            "verdict is accept, reject or change, not {}",
            other.unwrap_or("(none)")
        )]),
    }
}

/// Every problem with the verdict `text` on `proposal`, or what it writes.
pub(super) fn decision_check(
    root: &Path,
    proposal: &str,
    text: &str,
) -> (Vec<String>, Vec<String>) {
    let checked = verdict(text).and_then(|v| {
        let id = digest(proposal).map_err(|e| vec![e])?;
        if let Verdict::Change { decision } = &v {
            let problems =
                curation::check_decision(root, &id, decision).map_err(|e| vec![line(e)])?;
            if !problems.is_empty() {
                return Err(problems.iter().map(|p| clean_line(p)).collect());
            }
        }
        Ok(v)
    });
    match checked {
        Err(problems) => (problems, Vec::new()),
        Ok(Verdict::Accept) => (
            Vec::new(),
            vec!["accepts the proposal: its admission as a review line, each disposition as an annotation".into()],
        ),
        Ok(Verdict::Reject { reason }) => (
            Vec::new(),
            vec![
                clean_line(&format!("rejects the proposal ({reason}): the other admission is written")),
                "kept as a curation example of the correction".into(),
            ],
        ),
        Ok(Verdict::Change { decision }) => (
            Vec::new(),
            vec![
                clean_line(&format!(
                    "writes the person's decision: {:?} with {} dispositions",
                    decision.admission.decision,
                    decision.messages.len()
                )),
                "kept as a curation example of the correction".into(),
            ],
        ),
    }
}

/// The verdict `text` on `proposal`, recorded.
pub(super) fn decision_save(config: &Config, proposal: &str, text: &str) -> Result<String, String> {
    let v = verdict(text).map_err(|p| p.join("; "))?;
    let id = digest(proposal)?;
    let decided = curation::decide(&config.working_dir, &id, &v, &author(config)).map_err(line)?;
    Ok(clean_line(&format!(
        "{:?} the proposal for {}",
        decided.verdict,
        decided.trace.hex().get(..12).unwrap_or_default()
    )))
}

/// The proposal `proposal` accepted as it stands.
pub(super) fn accept(config: &Config, proposal: &str) -> Result<String, String> {
    let id = digest(proposal)?;
    curation::decide(&config.working_dir, &id, &Verdict::Accept, &author(config)).map_err(line)?;
    Ok("accepted: written through the review and annotation files".into())
}

/// Every proposal of `policy` no person must review, accepted.
pub(super) fn accept_routine(config: &Config, policy: &str) -> Result<String, String> {
    let decided =
        curation::accept_routine(&config.working_dir, policy, &author(config)).map_err(line)?;
    Ok(clean_line(&format!(
        "accepted {} routine proposals of {policy}",
        decided.len()
    )))
}

// ---- a policy file -----------------------------------------------------------

/// The policy file `file`, inside the project's policies.
fn policy_path(root: &Path, file: &str) -> Result<std::path::PathBuf, String> {
    let path = Path::new(file);
    let inside = path.starts_with(POLICIES_DIR)
        && path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)));
    if inside {
        Ok(root.join(path))
    } else {
        Err(line(format!(
            "{file}: a policy is a file under {POLICIES_DIR}/"
        )))
    }
}

/// The fields of a policy's form.
pub(super) fn policy_fields() -> Vec<DocField> {
    vec![
        DocField::new(&["name"], "name", "the policy's name", false),
        DocField::new(&["version"], "number", "raised on every change", true),
        DocField::new(
            &["model"],
            "role",
            "the model role that grades or decides",
            false,
        ),
        DocField::new(
            &["objectives"],
            "list",
            "a curation policy's objectives",
            true,
        ),
        DocField::new(
            &["rules"],
            "text",
            "a curation policy's message rules",
            false,
        ),
        DocField::new(
            &["review"],
            "mapping",
            "{ always: true } routes every proposal to a person",
            true,
        ),
        DocField::new(
            &["calibration"],
            "mapping",
            "a curation policy's calibration criteria",
            true,
        ),
        DocField::new(&["criteria"], "list", "a grading policy's criteria", true),
    ]
}

/// The policy file `file`, read.
pub(super) fn policy_read(root: &Path, file: &str) -> Result<String, String> {
    let path = policy_path(root, file)?;
    std::fs::read_to_string(&path)
        .map(|t| clean(&t))
        .map_err(|e| line(format!("{}: {e}", path.display())))
}

/// Every problem of the policy `text`, or what it is.
pub(super) fn policy_check(text: &str) -> (Vec<String>, Vec<String>) {
    match curation::policy_text_problems(text) {
        Err(why) => (vec![line(why)], Vec::new()),
        Ok(problems) if !problems.is_empty() => {
            (problems.iter().map(|p| clean_line(p)).collect(), Vec::new())
        }
        Ok(_) => (
            Vec::new(),
            vec![
                "a valid policy; a changed one grades and proposes anew, beside what was recorded"
                    .into(),
            ],
        ),
    }
}

/// The policy `text` written over `file` once it checks, whole.
pub(super) fn policy_save(root: &Path, file: &str, text: &str) -> Result<String, String> {
    let (problems, _) = policy_check(text);
    if !problems.is_empty() {
        return Err(problems.join("; "));
    }
    let path = policy_path(root, file)?;
    let staging = path.with_extension(format!("yaml.tmp-{}", std::process::id()));
    std::fs::write(&staging, text)
        .and_then(|()| std::fs::rename(&staging, &path))
        .map_err(|e| line(format!("{}: {e}", path.display())))?;
    Ok(clean_line(&format!("saved {file}")))
}

// ---- a person's grade --------------------------------------------------------

/// The fields of a grade's form.
pub(super) fn grade_fields() -> Vec<DocField> {
    vec![
        DocField::new(
            &["policy"],
            "grading policy",
            "the grading policy, by name",
            false,
        ),
        DocField::new(
            &["scores"],
            "mapping",
            "each criterion's score and evidence: { CRITERION: { score: N, evidence: TEXT } }",
            true,
        ),
    ]
}

/// A grade's document: the first grading policy, each of its criteria.
pub(super) fn grade_starter(root: &Path) -> String {
    let grading = curation::policy_files(root)
        .into_iter()
        .find(|p| p.kind == Some(curation::PolicyKind::Grading) && p.problems.is_empty());
    let Some(file) = grading else {
        return "policy: \"\"   # a grading policy under policies/\nscores: {}\n".into();
    };
    let mut text = format!("policy: {}\nscores:\n", file.name);
    if let Ok((policy, _)) = curation::grading_policy(root, &file.name) {
        for c in &policy.criteria {
            let name = serde_json::to_value(c.criterion)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            text.push_str(&format!("  {name}: {{ score: null, evidence: \"\" }}\n"));
        }
    }
    clean(&text)
}

fn person_grade(trial: TrialName, text: &str, author: String) -> Result<PersonGrade, Vec<String>> {
    let map = options(text, "grade", &["policy", "scores"])?;
    let policy =
        text_of(&map, "policy").ok_or_else(|| vec!["name the grading policy".to_owned()])?;
    let mut scores = BTreeMap::new();
    if let Some(Value::Mapping(given)) = map.get("scores") {
        for (name, score) in given {
            let name = name.as_str().unwrap_or_default().to_owned();
            let Some(value) = score.get("score").and_then(Value::as_f64) else {
                continue;
            };
            let evidence = score
                .get("evidence")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            scores.insert(name, (value, evidence));
        }
    }
    if scores.is_empty() {
        return Err(vec!["score at least one criterion".into()]);
    }
    Ok(PersonGrade {
        trial,
        policy,
        scores,
        author,
    })
}

fn trial(run: &str, stage: &str, slot: &str) -> TrialName {
    TrialName {
        run: run.into(),
        stage: stage.into(),
        slot: slot.into(),
    }
}

/// Every problem with the grade `text`, or what it records.
pub(super) fn grade_check(
    root: &Path,
    run: &str,
    stage: &str,
    slot: &str,
    text: &str,
) -> (Vec<String>, Vec<String>) {
    let run = root.join(run).display().to_string();
    match person_grade(trial(&run, stage, slot), text, String::new()) {
        Err(problems) => (problems, Vec::new()),
        Ok(grade) => match curation::grading_policy(root, &grade.policy) {
            Err(e) => (vec![line(e)], Vec::new()),
            Ok(_) => (
                Vec::new(),
                vec![clean_line(&format!(
                    "records the person's scores of {}, kept apart from a model's",
                    grade.scores.keys().cloned().collect::<Vec<_>>().join(", ")
                ))],
            ),
        },
    }
}

/// The grade `text`, recorded.
pub(super) fn grade_save(
    config: &Config,
    run: &str,
    stage: &str,
    slot: &str,
    text: &str,
) -> Result<String, String> {
    let run = config.working_dir.join(run).display().to_string();
    let request =
        person_grade(trial(&run, stage, slot), text, author(config)).map_err(|p| p.join("; "))?;
    let grade = curation::grade_by_person(&config.working_dir, &request).map_err(line)?;
    Ok(clean_line(&format!(
        "graded {} under {} v{}",
        slot, grade.policy.name, grade.policy.version
    )))
}

// ---- a batch -------------------------------------------------------------------

/// The fields of a batch's form.
pub(super) fn batch_fields() -> Vec<DocField> {
    vec![
        DocField::new(&["kind"], "propose or grade", "proposals under a curation policy, or grades under a grading policy", false),
        DocField::new(&["policy"], "policy", "the policy, by name", false),
        DocField::new(&["model"], "model reference", "the model its role is bound to; a curation policy's released decision model when blank", false),
        DocField::new(&["concurrency"], "number", "trajectories asked about at once", true),
        DocField::new(&["run"], "path", "the run the trajectories are of", false),
        DocField::new(&["stage"], "stage", "their attempt stage", false),
        DocField::new(&["filter"], "filter", "only the trials this filter keeps (query trials' grammar)", false),
        DocField::new(&["slots"], "list", "only these slots (pass/task/index)", true),
    ]
}

/// A batch's document over the chosen trajectories, each trial named by the
/// slot its run recorded it in.
///
/// # Errors
/// A chosen trial is not in its run.
pub(super) fn batch_starter(
    root: &Path,
    policy: Option<&str>,
    run: Option<&str>,
    stage: Option<&str>,
    trials: &[TrialKey],
) -> Result<String, String> {
    let slots = trials
        .iter()
        .map(|t| {
            let dir = root.join(&t.run.0);
            trajectories::slot_of(&dir, &t.stage, &t.pass, &t.task, t.slot, t.attempt)
                .map(|slot| slot.to_string())
                .map_err(line)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut text = format!(
        "kind: propose\npolicy: {}\nmodel: \"\"\nconcurrency: {}\nrun: {}\nstage: {}\nfilter: \"\"\n",
        policy.unwrap_or("\"\""),
        curation::DEFAULT_CONCURRENCY,
        run.unwrap_or("\"\""),
        stage.unwrap_or("\"\""),
    );
    if slots.is_empty() {
        text.push_str("slots: []\n");
    } else {
        text.push_str("slots:\n");
        for slot in slots {
            text.push_str(&format!("  - {slot}\n"));
        }
    }
    Ok(clean(&text))
}

/// The batch `text` asks for in `config`'s project.
fn batch_request(config: &Config, text: &str) -> Result<BatchRequest, Vec<String>> {
    let root = config.working_dir.as_path();
    let keys = [
        "kind",
        "policy",
        "model",
        "concurrency",
        "run",
        "stage",
        "filter",
        "slots",
    ];
    let map = options(text, "batch", &keys)?;
    let kind = match text_of(&map, "kind").as_deref() {
        Some("propose") | None => BatchKind::Propose,
        Some("grade") => BatchKind::Grade,
        Some(other) => return Err(vec![format!("kind is propose or grade, not {other}")]),
    };
    let policy = text_of(&map, "policy").ok_or_else(|| vec!["name the policy".to_owned()])?;
    let run = text_of(&map, "run").ok_or_else(|| vec!["name the run".to_owned()])?;
    let stage = text_of(&map, "stage").ok_or_else(|| vec!["name the attempt stage".to_owned()])?;
    let slots: Vec<String> = match map.get("slots") {
        Some(Value::Sequence(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    };
    let selection = if slots.is_empty() {
        let filter: TrialFilter = text_of(&map, "filter")
            .unwrap_or_default()
            .parse()
            .map_err(|e| vec![line(format!("filter: {e}"))])?;
        curation::select(&root.join(&run), &stage, &filter).map_err(|e| vec![line(e)])?
    } else {
        slots
            .into_iter()
            .map(|slot| trial(&root.join(&run).display().to_string(), &stage, &slot))
            .collect()
    };
    let model = match (kind, text_of(&map, "model")) {
        (_, Some(model)) => model,
        (BatchKind::Propose, None) => curation::released_decision_model(root, &policy)
            .map_err(|e| vec![line(e)])?
            .map(|r| r.model)
            .ok_or_else(|| {
                vec![line(format!(
                    "policy {policy} has released no decision model: name the model"
                ))]
            })?,
        (BatchKind::Grade, None) => {
            return Err(vec!["name the model the grading role is bound to".into()])
        }
    };
    let concurrency = map
        .get("concurrency")
        .and_then(Value::as_u64)
        .map_or(curation::DEFAULT_CONCURRENCY, |n| n as usize);
    Ok(BatchRequest {
        kind,
        policy,
        selection,
        model,
        concurrency,
        out: None,
    })
}

/// Every problem with the batch `text`, or what it would ask.
pub(super) fn batch_check(config: &Config, text: &str) -> (Vec<String>, Vec<String>) {
    let planned = batch_request(config, text).and_then(|request| {
        curation::preview_batch(&config.working_dir, &request).map_err(|e| vec![line(e)])
    });
    match planned {
        Err(problems) => (problems, Vec::new()),
        Ok(plan) if plan.pending.is_empty() => (
            vec![format!(
                "every selected trajectory was decided before ({}): nothing to ask",
                plan.decided.len()
            )],
            Vec::new(),
        ),
        Ok(plan) => (
            Vec::new(),
            vec![
                format!(
                    "asks about {} trajectories ({} decided before are not asked again)",
                    plan.pending.len(),
                    plan.decided.len()
                ),
                clean_line(&format!("its run: {}", plan.run.display())),
            ],
        ),
    }
}

/// The batch `text` started as a detached job of `controller`.
pub(super) fn batch_start(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    text: &str,
) -> Result<Detached, String> {
    let request = batch_request(config, text).map_err(|p| p.join("; "))?;
    let (_, started) =
        curation::start_batch(config, &request, Launch::Detached { jobs, controller })
            .map_err(line)?;
    match started {
        Started::Detached(detached) => Ok(detached),
        Started::Finished { .. } | Started::Stopped { .. } => {
            Err("the batch was carried out in this process, not as a job".into())
        }
    }
}
