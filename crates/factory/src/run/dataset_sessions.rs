// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `dataset.sessions`: a developer's recorded sven sessions as a supervised
//! dataset of the agent's actions, one side of them.
//!
//! Every `*.json` under the stage's input (a recipe input bound to sven's
//! session store or a copy of it, or another stage's product) is read as a
//! session: validated and redacted by the one reader of sessions
//! ([`splinter_knowledge::capture::redact_session`]); a file that is not a
//! session is left out and listed. A session is put on its side by its
//! project and start ([`splinter_data::observed::side`]); only the stage's
//! side is read further. Each stretch between compactions
//! ([`splinter_data::observed::segments`]) is an experience of an observed
//! task whose instruction is its first user turn, its agent steps labelled
//! ([`splinter_data::observed::judge_steps`]), and the `sft-step` view makes
//! one record per action it admits: a good action supervised, in the
//! conversation the person had up to it, a bad one left as context.
//!
//! With `max_block`, a record longer than the block is cut into windows that
//! each keep the instruction ([`splinter_data::Projection::split_over_block`]).
//! The cut needs a length per window, which the trainer gives per line, so it
//! is calibrated: the trainer measures a bounded sample of the records
//! ([`CALIBRATION_RECORDS`] of those within [`CALIBRATION_BLOCKS`] blocks), the
//! highest tokens a byte of them takes is the rate, and the block keeps
//! [`HEADROOM_PERCENT`] of the room back. The windows are measured again and
//! one still over the block is left out and listed. Without a trainer a token
//! is taken to be [`ESTIMATED_BYTES_PER_TOKEN`] bytes, and the dataset says so.
//!
//! The product is the dataset product of [`super::dataset`]: objective `sft`,
//! projection `sft-step`, admission `observed`. A side is held out by choosing
//! the side, not by a share of it: the stage's side is `train.jsonl`, and the
//! side `validation` names, when it names one, is `validation.jsonl`, so the
//! trainer reports the base's and the candidate's loss on sessions it never
//! learned from.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::json;
use splinter_core::annotation::Strength;
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{BlockReport, DatasetProduct, WaterfallStep, DATASET_SCHEMA};
use splinter_data::observed::{
    counterfactuals, experiences, project, side, started, Side, SidePolicy,
};
use splinter_data::{dataset_line, Corpus, Objective, Record, RecordBody, SftStep, View};
use splinter_knowledge::capture::redact_session;
use splinter_store::factory::products::Staging;

use super::compute::product_of;
use super::dataset::{
    reason_name, remove_reasoning, supervised, write_records, write_rows, Accepted, Excluded,
    RecordFiles, TRAIN_FILE, VALIDATION_FILE,
};
use super::{io, stage_error, write_json, Factory, RunError};
use crate::corrections_op::{session_files, state_reasons};
use crate::describe::Describing;
use crate::graph::Source;
use crate::ops::{SessionControl, SessionCorrections, SessionSide, SessionsDatasetParams};
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::resolve::StageCheck;
use crate::view::DATASET_FILE;

/// The share of the room a cut leaves unused, in percent, for the error of a
/// rate calibrated on other records.
const HEADROOM_PERCENT: u64 = 5;

/// How many bytes of a record's line a token is at most, when no tokenizer
/// counts them.
const ESTIMATED_BYTES_PER_TOKEN: u64 = 2;

/// How many records the token rate is calibrated on.
const CALIBRATION_RECORDS: usize = 32;

/// How many blocks long, at the estimated rate, a record may be to be in the
/// calibration sample.
const CALIBRATION_BLOCKS: u64 = 4;

struct Resolved {
    params: SessionsDatasetParams,
    target: ModelRef,
    sessions: Source,
    /// The reasons written for the corrections, when the stage is given any
    /// ([`crate::corrections_op`]).
    reasons: Option<Source>,
}

fn resolved(factory: &Factory<'_>, stage: &PlannedStage) -> Result<Resolved, RunError> {
    let params: SessionsDatasetParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let target = factory
        .resolved
        .model(&params.target)
        .cloned()
        .ok_or_else(|| {
            stage_error(
                &stage.key,
                format!("model role {} is not bound", params.target),
            )
        })?;
    let sessions = stage
        .inputs
        .get("sessions")
        .and_then(|sources| sources.first())
        .cloned()
        .ok_or_else(|| stage_error(&stage.key, "reads no sessions"))?;
    let reasons = stage
        .inputs
        .get("reasons")
        .and_then(|sources| sources.first())
        .cloned();
    Ok(Resolved {
        params,
        target,
        sessions,
        reasons,
    })
}

fn counted_by(factory: &Factory<'_>) -> String {
    match factory.services.trainer {
        Some(trainer) => format!(
            "the target's tokenizer, through trainer {}; cuts keep {HEADROOM_PERCENT}% of the room back",
            trainer.identity()
        ),
        None => format!(
            "an estimate of {ESTIMATED_BYTES_PER_TOKEN} bytes a token, no tokenizer being at hand; \
             cuts keep {HEADROOM_PERCENT}% of the room back"
        ),
    }
}

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(check),
    describe: Some(describe),
    identity,
    produce,
    records_revisions: false,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let r = resolved(factory, stage)?;
    let (_, digest) = product_of(factory, &r.sessions)?;
    let reasons = match &r.reasons {
        Some(source) => Some(product_of(factory, source)?.1),
        None => None,
    };
    let p = &r.params;
    let mut parameters = json!({
        "sessions": digest, "target": r.target, "side": p.side,
        "development_percent": p.development_percent, "exam_percent": p.exam_percent,
        "development_from": p.development_from, "exam_from": p.exam_from, "validation": p.validation,
        "control": p.control, "corrections": p.corrections,
        "validation_records": p.validation_records,
    });
    if let Some(reasons) = reasons {
        parameters["reasons"] = json!(reasons);
    }
    if let Some(limit) = p.max_block {
        parameters["max_block"] = json!(limit);
        parameters["counted_by"] = json!(counted_by(factory));
    }
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &stage.key,
        parameters,
        Vec::new(),
        "",
        Some(p.seed),
    ))
}

/// The session an experience came from, for the report and the record lists.
struct Member {
    file: String,
    segment: usize,
}

/// What reading the sessions left behind.
#[derive(Default)]
struct Read {
    corpus: Corpus,
    /// The experiences of the validation side, when the stage names one.
    validation: Corpus,
    members: BTreeMap<String, Member>,
    files: u64,
    sessions_on_side: u64,
    validation_sessions: u64,
    excluded: Vec<Excluded>,
    other_side: u64,
    without_instruction: u64,
    /// Sessions read for their corrections that held none that worked.
    without_correction: Option<u64>,
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let fail = |why: String| stage_error(&stage.key, why);
    let r = resolved(factory, stage)?;
    let (root, _) = product_of(factory, &r.sessions)?;
    let reasons = match &r.reasons {
        Some(source) => Some(product_of(factory, source)?.0),
        None => None,
    };
    let mut read =
        read_sessions(&stage.key, &root, reasons.as_deref(), &r.params).map_err(&fail)?;
    let corpus = std::mem::take(&mut read.corpus);
    let validation_corpus = std::mem::take(&mut read.validation);
    // The target is trained without thinking, so it is shown no reasoning:
    // taken out before anything is measured, since the trainer refuses a turn
    // holding reasoning a no-think prompt cannot lead to.
    let mut reasoning_removed = 0;
    let mut project = |corpus: &Corpus| -> Result<splinter_data::Projection, RunError> {
        // What should have happened after a correction is one conversation,
        // so it is one record supervising all of its actions: written one
        // record an action, the first is learned apart from those that
        // finish it, and the learner goes on acting after the work is done.
        let mut projection = SftStep::new(Strength::Executable)
            .packed(r.params.corrections == Some(SessionCorrections::Counterfactual))
            .project(corpus)
            .map_err(|e| fail(e.to_string()))?;
        reasoning_removed += remove_reasoning(projection.records.iter_mut());
        match r.params.max_block {
            Some(limit) => {
                within_block(factory, &r.target, projection, limit, &stage.key, &mut read)
                    .map_err(&fail)
            }
            None => Ok(projection),
        }
    };
    let mut projection = project(&corpus)?;
    let mut validation = project(&validation_corpus)?;
    if let Some(cap) = r.params.validation_records {
        sample(&mut validation.records, cap, r.params.seed);
    }
    if r.params.control == Some(SessionControl::ShuffledTargets) {
        shuffle_targets(&mut projection.records, r.params.seed);
    }
    let block = r.params.max_block.map(|limit| BlockReport {
        max_block: limit,
        counted_by: counted_by(factory),
    });
    if projection.records.is_empty() {
        return Err(fail(format!(
            "no action to learn from on the {:?} side of {} files ({} sessions on it); left out {:?}",
            r.params.side, read.files, read.sessions_on_side, projection.excluded
        )));
    }
    let (mut lines, mut accepted, mut supervision) =
        (BTreeMap::<&str, Vec<String>>::new(), Vec::new(), Vec::new());
    for (split, records) in [
        ("train", &projection.records),
        ("validation", &validation.records),
    ] {
        let out = lines.entry(split).or_default();
        for record in records {
            let member = record
                .metadata
                .experiences
                .first()
                .and_then(|id| read.members.get(&id.to_string()));
            let (file, segment) =
                member.map_or((String::new(), 0), |m| (m.file.clone(), m.segment));
            supervision.push(json!({
                "split": split, "line": out.len(), "session": file, "segment": segment,
            }));
            out.push(dataset_line(Objective::Sft, record).map_err(|e| fail(e.to_string()))?);
            accepted.push(Accepted {
                pass: stage.key.clone(),
                slot: segment.to_string(),
                task: file,
                agent: String::new(),
                model: None,
                actions: supervised(record),
                split: split.into(),
                guided: true,
            });
        }
    }
    write_records(staging, TRAIN_FILE, &lines["train"])?;
    write_records(staging, VALIDATION_FILE, &lines["validation"])?;
    write_rows(staging, &accepted, &read.excluded, &supervision)?;
    let mut exclusions: BTreeMap<String, u64> = BTreeMap::new();
    for (reason, count) in projection.excluded.iter().chain(&validation.excluded) {
        let name = reason_name(reason);
        *exclusions.entry(name).or_default() += *count as u64;
    }
    for item in &read.excluded {
        *exclusions.entry(item.reason.clone()).or_default() += 1;
    }
    if read.other_side > 0 {
        exclusions.insert("other_side".into(), read.other_side);
    }
    if read.without_instruction > 0 {
        exclusions.insert("no_user_turn".into(), read.without_instruction);
    }
    if let Some(sessions) = read.without_correction {
        exclusions.insert("no_correction_that_worked".into(), sessions);
    }
    let waterfall = vec![
        step("files", read.files),
        step("sessions_on_side", read.sessions_on_side),
        step("experiences", read.members.len() as u64),
        step("records", projection.records.len() as u64),
        step("validation_sessions", read.validation_sessions),
        step("validation_records", validation.records.len() as u64),
    ];
    let files = RecordFiles::pinned(staging)?;
    let product = DatasetProduct {
        schema: DATASET_SCHEMA.into(),
        name: stage.key.clone(),
        objective: "sft".into(),
        projection: "sft-step".into(),
        admission: match r.params.corrections {
            Some(SessionCorrections::Counterfactual) => "observed-correction",
            None => "observed",
        }
        .into(),
        target: r.target.to_string(),
        sources: Vec::new(),
        train: files.train,
        validation: files.validation,
        accepted: files.accepted,
        excluded: files.excluded,
        supervision: files.supervision,
        waterfall,
        exclusions: exclusions.clone(),
        thinking: false,
        control: None,
        composition: None,
        sessions: BTreeMap::new(),
        terms: None,
        block,
        record_kind: None,
    };
    write_json(&staging.path().join(DATASET_FILE), &product)?;
    let mut report = format!(
        "# {}\n\n{} records from {} sessions on the {:?} side and {} validation records from {} sessions, of {} files.\n\n",
        stage.key,
        projection.records.len(),
        read.sessions_on_side,
        r.params.side,
        validation.records.len(),
        read.validation_sessions,
        read.files
    );
    report.push_str(&format!(
        "Reasoning taken out of {reasoning_removed} turns: the target is trained without thinking.\n\n"
    ));
    report.push_str("| Left out | Count |\n|---|---|\n");
    for (reason, count) in &exclusions {
        report.push_str(&format!("| {reason} | {count} |\n"));
    }
    std::fs::write(staging.path().join("report.md"), report).map_err(io(staging.path()))
}

fn step(name: &str, remaining: u64) -> WaterfallStep {
    WaterfallStep {
        step: name.into(),
        remaining,
    }
}

fn wanted(side: SessionSide) -> Side {
    match side {
        SessionSide::Train => Side::Train,
        SessionSide::Development => Side::Development,
        SessionSide::Exam => Side::Exam,
    }
}

/// Every session file under `root` on the stage's side, as experiences with
/// their step labels.
fn read_sessions(
    key: &str,
    root: &Path,
    reasons: Option<&Path>,
    params: &SessionsDatasetParams,
) -> Result<Read, String> {
    let policy = SidePolicy {
        seed: params.seed,
        development_percent: params.development_percent,
        exam_percent: params.exam_percent,
        development_from: params.development_from.clone(),
        exam_from: params.exam_from.clone(),
    };
    let mut read = Read::default();
    for (name, file) in session_files(root)? {
        read.files += 1;
        let bytes = std::fs::read(&file).map_err(|e| format!("{name}: {e}"))?;
        let mut session = match redact_session(&bytes) {
            Ok(session) => session.trajectory,
            Err(refusal) => {
                read.excluded.push(Excluded {
                    pass: key.to_owned(),
                    slot: String::new(),
                    task: name,
                    reason: "not_a_session".into(),
                    detail: refusal.to_string(),
                });
                continue;
            }
        };
        match shown(&file) {
            Ok(Some(shown)) => shown.complete(&mut session),
            Ok(None) => {}
            Err(why) => {
                read.excluded.push(Excluded {
                    pass: key.to_owned(),
                    slot: String::new(),
                    task: name,
                    reason: "request_log_unreadable".into(),
                    detail: why,
                });
                continue;
            }
        }
        let on = side(&project(&session), started(&session).as_deref(), &policy);
        let validating = params.validation.map(wanted) == Some(on);
        if validating {
            read.validation_sessions += 1;
        } else if on == wanted(params.side) {
            read.sessions_on_side += 1;
        } else {
            read.other_side += 1;
            continue;
        }
        // Read for its corrections, a session is the conversations that
        // should have happened, each an experience of its own.
        let conversations = match params.corrections {
            Some(SessionCorrections::Counterfactual) => {
                let mut found = counterfactuals(&session);
                *read.without_correction.get_or_insert(0) += u64::from(found.is_empty());
                for conversation in found.iter_mut() {
                    let Some(reasons) = reasons else { continue };
                    for (step, why) in state_reasons(reasons, &name, conversation) {
                        read.excluded.push(Excluded {
                            pass: key.to_owned(),
                            slot: String::new(),
                            task: name.clone(),
                            reason: format!("reason_{}", reason_name(&why)),
                            detail: format!("the reason written for step {step}"),
                        });
                    }
                }
                found
            }
            None => vec![session],
        };
        let mut found = Vec::new();
        for conversation in &conversations {
            let (experiences, without_instruction) =
                experiences(conversation).map_err(|e| format!("{name}: {e}"))?;
            read.without_instruction += without_instruction as u64;
            found.extend(experiences);
        }
        for observed in found {
            let id = observed.experience.id().map_err(|e| e.to_string())?;
            read.members.insert(
                id.to_string(),
                Member {
                    file: name.clone(),
                    segment: observed.segment,
                },
            );
            // The same stretch read twice (a session copied) is one experience.
            let corpus = if validating {
                &mut read.validation
            } else {
                &mut read.corpus
            };
            if corpus.get(&id).is_none() {
                corpus
                    .insert(observed.experience, observed.labels)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(read)
}

/// The records of `projection` cut to `limit` tokens of `target`; windows
/// still over it are left out and listed in `read`.
fn within_block(
    factory: &Factory<'_>,
    target: &ModelRef,
    projection: splinter_data::Projection,
    limit: u64,
    key: &str,
    read: &mut Read,
) -> Result<splinter_data::Projection, String> {
    let lines = |records: &[Record]| -> Result<Vec<String>, String> {
        records
            .iter()
            .map(|r| dataset_line(Objective::Sft, r).map_err(|e| e.to_string()))
            .collect()
    };
    let measure = |records: &[Record]| -> Counted {
        let text = lines(records)?;
        match factory.services.trainer {
            Some(trainer) => trainer.measure(target, &text).map_err(|e| e.to_string()),
            None => Ok(text
                .iter()
                .map(|l| (l.len() as u64).div_ceil(ESTIMATED_BYTES_PER_TOKEN))
                .collect()),
        }
    };
    // The rate is calibrated on a bounded sample: a record is a whole
    // conversation up to its action, so measuring them all would send the
    // trainer the square of a long session. The records no longer than a few
    // blocks, the first CALIBRATION_RECORDS of them, are measured; the
    // highest tokens a byte of them takes is the rate. With nothing measured
    // the estimate is the rate.
    let sample: Vec<Record> = projection
        .records
        .iter()
        .filter(|r| {
            dataset_line(Objective::Sft, r).is_ok_and(|l| {
                (l.len() as u64) <= CALIBRATION_BLOCKS * limit * ESTIMATED_BYTES_PER_TOKEN
            })
        })
        .take(CALIBRATION_RECORDS)
        .cloned()
        .collect();
    let estimated = 1.0 / ESTIMATED_BYTES_PER_TOKEN as f64;
    let per_byte = if factory.services.trainer.is_some() && !sample.is_empty() {
        let lengths = measure_each(&measure, &sample)?;
        lines(&sample)?
            .iter()
            .zip(&lengths)
            .filter_map(|(line, tokens)| {
                tokens
                    .as_ref()
                    .ok()
                    .map(|&t| t as f64 / (line.len().max(1)) as f64)
            })
            .fold(0.0, f64::max)
    } else {
        estimated
    };
    let room = (limit * (100 - HEADROOM_PERCENT) / 100) as usize;
    let size = |record: &Record| -> usize {
        dataset_line(Objective::Sft, record)
            .map(|l| (l.len() as f64 * per_byte).ceil() as usize)
            .unwrap_or(usize::MAX)
    };
    // A record is one action in the conversation before it, so every window
    // but its last is unsupervised: what counts is the actions lost, not the
    // windows and turns the cut set aside on the way.
    let actions = projection.records.len();
    let mut cut = projection.split_over_block(room, &size);
    cut.excluded.remove(&splinter_data::Exclusion::OverBlock);
    cut.excluded
        .remove(&splinter_data::Exclusion::NothingSupervised);
    let lost = actions.saturating_sub(cut.records.len());
    if lost > 0 {
        cut.excluded
            .insert(splinter_data::Exclusion::OverBlock, lost);
    }
    let lengths = measure_each(&measure, &cut.records)?;
    let mut kept = Vec::with_capacity(cut.records.len());
    for (record, tokens) in std::mem::take(&mut cut.records).into_iter().zip(lengths) {
        let (reason, detail) = match tokens {
            Ok(tokens) if tokens <= limit => {
                kept.push(record);
                continue;
            }
            Ok(tokens) => (
                "longer_than_max_block",
                format!("{tokens} tokens of {target} where max_block is {limit}"),
            ),
            Err(why) => ("trainer_refused", why),
        };
        let session = record
            .metadata
            .experiences
            .first()
            .and_then(|id| read.members.get(&id.to_string()))
            .map(|m| m.file.clone())
            .unwrap_or_default();
        read.excluded.push(Excluded {
            pass: key.to_owned(),
            slot: String::new(),
            task: session,
            reason: reason.into(),
            detail,
        });
    }
    cut.records = kept;
    Ok(cut)
}

/// What counting a batch gives: each record's tokens, or why the trainer
/// refused the batch.
type Counted = Result<Vec<u64>, String>;

/// The length of each of `records` as `measure` counts it, or why the trainer
/// refused it: a batch the trainer refuses is halved until each record it
/// refuses stands alone, so one record a chat template cannot render is left
/// out and named instead of failing the dataset.
fn measure_each(
    measure: &dyn Fn(&[Record]) -> Counted,
    records: &[Record],
) -> Result<Vec<Result<u64, String>>, String> {
    if records.is_empty() {
        return Ok(Vec::new());
    }
    match measure(records) {
        Ok(lengths) => Ok(lengths.into_iter().map(Ok).collect()),
        Err(why) if records.len() == 1 => Ok(vec![Err(why)]),
        Err(_) => {
            let (left, right) = records.split_at(records.len() / 2);
            let mut lengths = measure_each(measure, left)?;
            lengths.extend(measure_each(measure, right)?);
            Ok(lengths)
        }
    }
}

/// What the model was shown in a session, read from the session's request
/// log: the system prompt and the tools of its first request.
struct Shown {
    system_prompt: Option<String>,
    tools: Vec<serde_json::Value>,
}

/// The suffix of a session's request log: `NAME.json` has `NAME.requests.jsonl`
/// beside it (what sven writes with `--record-requests`).
const REQUEST_LOG_SUFFIX: &str = "requests.jsonl";

/// What the request log beside `session_file` says the model was shown; none
/// when the session has no log.
fn shown(session_file: &Path) -> Result<Option<Shown>, String> {
    let log = session_file.with_extension(REQUEST_LOG_SUFFIX);
    if !log.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&log).map_err(|e| e.to_string())?;
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let line: serde_json::Value =
        serde_json::from_str(first).map_err(|e| format!("its first line is not JSON: {e}"))?;
    let request = line
        .get("request")
        .filter(|r| r.get("messages").is_some_and(serde_json::Value::is_array))
        .ok_or("its first line holds no request with messages")?;
    let system_prompt = request["messages"]
        .get(0)
        .filter(|m| m["role"] == "system")
        .and_then(|m| m["content"].as_str())
        .map(str::to_string);
    let tools = request
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(Some(Shown {
        system_prompt,
        tools,
    }))
}

impl Shown {
    /// Gives `session` what its trace left out: the tools the model was
    /// offered, and the system prompt as the step that leads it, the steps
    /// renumbered. What the trace already holds is kept.
    fn complete(self, session: &mut atif::Trajectory) {
        if session.agent.tool_definitions.is_none() && !self.tools.is_empty() {
            session.agent.tool_definitions = Some(self.tools);
        }
        let leads = session
            .steps
            .first()
            .is_some_and(|s| s.source == atif::StepOrigin::System);
        if let (false, Some(prompt)) = (leads, self.system_prompt) {
            session
                .steps
                .insert(0, atif::TraceStep::new(0, atif::StepOrigin::System, prompt));
            for (position, step) in session.steps.iter_mut().enumerate() {
                step.step_id = position as u64 + 1;
            }
        }
    }
}

/// The shuffled-targets control: every record's supervised turn moved into
/// another record (a cyclic permutation drawn by `seed`, so none stays where
/// it was taken), the turns after it dropped, since they answer the calls of
/// the turn that was there. The same actions are learned, each once, none in
/// its own conversation: what training on the real records adds beyond it is
/// what the conversations taught.
fn shuffle_targets(records: &mut [Record], seed: u64) {
    use splinter_core::rng::SplitMix64;
    let target = |record: &Record| match &record.body {
        RecordBody::Chat { messages, .. } => messages.iter().rposition(|m| m.train),
        _ => None,
    };
    let at: Vec<usize> = (0..records.len())
        .filter(|&i| target(&records[i]).is_some())
        .collect();
    if at.len() < 2 {
        return;
    }
    // Sattolo's algorithm: a single cycle, so no record keeps its own turn.
    let mut order: Vec<usize> = (0..at.len()).collect();
    let mut rng = SplitMix64::new(seed);
    for i in (1..order.len()).rev() {
        let j = rng.below(i);
        order.swap(i, j);
    }
    let turns: Vec<_> = at
        .iter()
        .map(|&i| match &records[i].body {
            RecordBody::Chat { messages, .. } => target(&records[i]).map(|t| messages[t].clone()),
            _ => None,
        })
        .collect();
    for (k, &i) in at.iter().enumerate() {
        let Some(turn) = turns[order[k]].clone() else {
            continue;
        };
        if let (Some(t), RecordBody::Chat { messages, .. }) =
            (target(&records[i]), &mut records[i].body)
        {
            messages.truncate(t);
            messages.push(turn);
        }
    }
}

/// Keeps `cap` of `records`, drawn by `seed` (a partial shuffle), in their
/// original order: the same records and seed keep the same sample.
fn sample(records: &mut Vec<Record>, cap: usize, seed: u64) {
    use splinter_core::rng::SplitMix64;
    if records.len() <= cap {
        return;
    }
    let mut order: Vec<usize> = (0..records.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x5eed_7a11_da7a_0001);
    for i in 0..cap {
        let j = i + rng.below(order.len() - i);
        order.swap(i, j);
    }
    let mut keep: Vec<usize> = order[..cap].to_vec();
    keep.sort_unstable();
    let mut taken = std::mem::take(records)
        .into_iter()
        .map(Some)
        .collect::<Vec<_>>();
    *records = keep.into_iter().filter_map(|i| taken[i].take()).collect();
}

/// Resolving's checks of the stage: sessions bound, pinned, a validation
/// side apart from the one trained on, and project shares that add up.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let stage = c.stage;
    if stage.inputs.get("sessions").is_none_or(Vec::is_empty) {
        c.problem(
            "reads no sessions: bind `sessions` to a recipe input (a directory of sven sessions)",
        );
    }
    c.pin_inputs();
    if let Ok(params) = stage.params::<SessionsDatasetParams>() {
        if params.validation == Some(params.side) {
            c.problem("validates on the side it trains on");
        }
        if u16::from(params.development_percent) + u16::from(params.exam_percent) > 100 {
            c.problem("puts more than every project on the development and exam sides");
        }
    }
}

/// Which side of whose sessions it learns from, for which model.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<SessionsDatasetParams>().map_or_else(
        |_| String::new(),
        |p| {
            let from = d.located(stage.input("sessions"));
            format!(
                "the agent's good actions in the {:?} side of the sessions of {from}, for {}",
                p.side,
                d.model(&p.target)
            )
        },
    )
}
