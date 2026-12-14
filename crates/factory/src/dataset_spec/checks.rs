// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The checks a dataset passes before a snapshot of it is committed, run
//! over the records exactly as they were written: the record schema; the
//! target's tokenizer and chat template (brain's dataset check); the
//! longest record; a loss mask in every record; no record twice; no
//! recognised secret; no examination material (a task on the `eval` split,
//! or the same task or a near copy of one an evaluation plan examines);
//! and training apart from evaluation by task family.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::chat::WireMessage;
use splinter_core::digest::{digest_of, Digest};

use super::gather::Gathered;
use crate::run::dataset::plan::{examination_problem, examined_of};
use crate::training::{TokenCount, Trainer};

/// The checks, in the order they run.
pub const CHECKS: &[&str] = &[
    "schema",
    "template",
    "length",
    "loss_mask",
    "duplicates",
    "sensitive",
    "evaluation_leakage",
    "family_separation",
];

/// One check's result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckResult {
    /// Its name, one of [`CHECKS`].
    pub check: String,
    /// Whether it passed.
    pub passed: bool,
    /// Every problem it found, each naming its record.
    pub problems: Vec<String>,
    /// What it measured or could not, for a person.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl CheckResult {
    fn of(check: &str, problems: Vec<String>, note: Option<String>) -> Self {
        Self {
            check: check.to_owned(),
            passed: problems.is_empty(),
            problems,
            note,
        }
    }
}

/// A record line of a split, with the row that says where it came from.
pub(super) struct Line {
    pub(super) split: &'static str,
    pub(super) index: usize,
    pub(super) text: String,
    pub(super) pass: String,
    pub(super) task: String,
}

impl Line {
    fn name(&self) -> String {
        format!(
            "{} record {} ({} {})",
            self.split, self.index, self.pass, self.task
        )
    }
}

/// What the checks found, with each record's token counts when brain
/// counted them.
pub(super) struct Checked {
    pub(super) results: Vec<CheckResult>,
    pub(super) tokens: Vec<Option<TokenCount>>,
}

/// The messages of a record line, when it is one.
fn messages_of(value: &Value) -> Result<Vec<WireMessage>, String> {
    let messages = value.get("messages").ok_or("holds no messages")?.clone();
    let messages: Vec<WireMessage> =
        serde_json::from_value(messages).map_err(|e| format!("its messages do not parse: {e}"))?;
    if messages.is_empty() {
        return Err("holds no messages".into());
    }
    Ok(messages)
}

fn template(
    trainer: &dyn Trainer,
    gathered: &Gathered,
    lines: &[Line],
) -> (CheckResult, Vec<Option<TokenCount>>) {
    let texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
    match trainer.check_lines(&gathered.dataset.target, &texts) {
        Err(e) => (
            CheckResult::of(
                "template",
                vec![format!("brain's dataset check: {e}")],
                None,
            ),
            vec![None; lines.len()],
        ),
        Ok(checked) => {
            let mut problems = Vec::new();
            let mut tokens = Vec::new();
            for (line, result) in lines.iter().zip(checked) {
                match result {
                    Ok(count) => tokens.push(Some(count)),
                    Err(why) => {
                        problems.push(format!("{}: brain refused it: {why}", line.name()));
                        tokens.push(None);
                    }
                }
            }
            let note = Some(format!(
                "read by brain for {} with its tokenizer and chat template",
                gathered.dataset.target
            ));
            (CheckResult::of("template", problems, note), tokens)
        }
    }
}

fn length(gathered: &Gathered, lines: &[Line], tokens: &[Option<TokenCount>]) -> CheckResult {
    let longest = tokens.iter().flatten().map(|t| t.total).max();
    let mut problems = Vec::new();
    if let Some(limit) = gathered.dataset.max_block {
        for (line, count) in lines.iter().zip(tokens) {
            if let Some(count) = count.filter(|c| c.total > limit) {
                problems.push(format!(
                    "{}: {} tokens where max_seq_len is {limit}",
                    line.name(),
                    count.total
                ));
            }
        }
    }
    let note = match (gathered.dataset.max_block, longest) {
        (Some(limit), Some(longest)) => format!("longest record {longest} tokens of {limit}"),
        (None, Some(longest)) => format!("no max_seq_len; longest record {longest} tokens"),
        (_, None) => "no record was counted".to_owned(),
    };
    CheckResult::of("length", problems, Some(note))
}

/// What a record trains on, without where it came from: two records with
/// one content are one record twice.
fn content_of(value: &Value) -> Digest {
    let mut value = value.clone();
    if let Some(map) = value.as_object_mut() {
        map.remove("metadata");
    }
    digest_of(&value)
}

/// The checks over `lines`, the records of a staged dataset.
pub(super) fn run(gathered: &Gathered, trainer: Option<&dyn Trainer>, lines: &[Line]) -> Checked {
    let mut results = Vec::new();
    let mut schema = Vec::new();
    let mut mask = Vec::new();
    let mut seen: BTreeMap<Digest, usize> = BTreeMap::new();
    let mut duplicates = Vec::new();
    let mut sensitive = Vec::new();
    for (at, line) in lines.iter().enumerate() {
        let value: Value = match serde_json::from_str(&line.text) {
            Ok(value) => value,
            Err(e) => {
                schema.push(format!("{}: not JSON: {e}", line.name()));
                continue;
            }
        };
        match messages_of(&value) {
            Err(why) => schema.push(format!("{}: {why}", line.name())),
            Ok(messages) => {
                if !messages.iter().any(|m| m.role == "assistant" && m.train) {
                    mask.push(format!("{}: supervises no assistant message", line.name()));
                }
            }
        }
        match seen.entry(content_of(&value)) {
            std::collections::btree_map::Entry::Occupied(first) => duplicates.push(format!(
                "{} repeats {}",
                line.name(),
                lines[*first.get()].name()
            )),
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(at);
            }
        }
        let found = splinter_knowledge::redact::redact(&line.text).found;
        if !found.is_empty() {
            let kinds: Vec<String> = found.iter().map(|(k, n)| format!("{n} {k}")).collect();
            sensitive.push(format!("{}: holds {}", line.name(), kinds.join(", ")));
        }
    }
    results.push(CheckResult::of(
        "schema",
        schema,
        Some("each line a generic-messages-v2 chat record".into()),
    ));
    let tokens = match trainer {
        Some(trainer) => {
            let (result, tokens) = template(trainer, gathered, lines);
            results.push(result);
            tokens
        }
        None => {
            results.push(CheckResult::of(
                "template",
                vec!["no brain service to read the records with the target's template".into()],
                None,
            ));
            vec![None; lines.len()]
        }
    };
    results.push(length(gathered, lines, &tokens));
    results.push(CheckResult::of("loss_mask", mask, None));
    results.push(CheckResult::of("duplicates", duplicates, None));
    results.push(CheckResult::of(
        "sensitive",
        sensitive,
        Some("private keys, credentials, bearer and shaped tokens".into()),
    ));
    results.push(leakage(gathered, lines));
    results.push(families(gathered, lines));
    Checked { results, tokens }
}

/// No record of examination material: of a task on the `eval` split, or
/// the same task or a near copy of one an evaluation plan of a source run
/// examines.
fn leakage(gathered: &Gathered, lines: &[Line]) -> CheckResult {
    let examined = examined_of(
        gathered
            .runs
            .iter()
            .flat_map(|r| r.resolved.eval_plans.values()),
    );
    let mut problems = BTreeSet::new();
    let mut unknown = BTreeSet::new();
    for line in lines {
        let Some(collection) = gathered.collection_of(&line.pass) else {
            unknown.insert(line.pass.clone());
            continue;
        };
        let Some(task) = collection.collection.task(&line.task) else {
            unknown.insert(format!("{} {}", line.pass, line.task));
            continue;
        };
        if let Some(problem) =
            examination_problem(collection, task, &examined, &gathered.dataset.name)
        {
            problems.insert(format!("{}: {problem}", line.name()));
        }
    }
    // A record whose task cannot be found cannot be shown to be no
    // examination material.
    problems.extend(
        unknown
            .into_iter()
            .map(|u| format!("{u}: its task is in no collection the run pinned")),
    );
    CheckResult::of(
        "evaluation_leakage",
        problems.into_iter().collect(),
        Some(format!("against {} examined tasks", examined.len())),
    )
}

/// Training apart from evaluation by family: no family in both splits when
/// the split is by family, and none a transfer plan examines in training.
fn families(gathered: &Gathered, lines: &[Line]) -> CheckResult {
    let of = |split: &str| -> BTreeSet<&str> {
        lines
            .iter()
            .filter(|l| l.split == split)
            .map(|l| gathered.family_of(&l.task))
            .collect()
    };
    let (train, validation) = (of("train"), of("validation"));
    let mut problems = Vec::new();
    let by_family = gathered
        .dataset
        .validation
        .as_ref()
        .is_some_and(|v| v.group_by == "task_family");
    if by_family {
        for family in train.intersection(&validation) {
            problems.push(format!("family {family} is in both train and validation"));
        }
    }
    for (plan, examined) in &gathered.transfer {
        for family in train.iter().filter(|f| examined.contains(**f)) {
            problems.push(format!(
                "family {family} is trained on and examined by the transfer plan {}",
                plan.path
            ));
        }
    }
    let note = format!(
        "{} training families; {} transfer plans",
        train.len(),
        gathered.transfer.len()
    );
    CheckResult::of("family_separation", problems, Some(note))
}
