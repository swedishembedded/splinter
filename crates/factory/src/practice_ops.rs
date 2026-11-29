// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verified practice tasks generated for any
// executable environment, without domain code, for its clients. If your team
// needs expertise in task generation for agent training, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Outcome-first practice for any environment whose state is files: the
//! result is proposed first, proven reachable by an agent, and asked for
//! last. Three operations, each a stage of `std:practice.outcome-first@1`:
//!
//! - `practice.reproduce`: each outcome a model proposed (start files, target
//!   files, a goal, private notes; the agent products of a proposal stage,
//!   `{ "outcomes": [...] }`) that passes its shape checks becomes a
//!   reproduce task: make the workspace exactly the target shown. Its product
//!   holds the task manifests under `train/`, each outcome under `outcomes/`
//!   and every refusal with its reason in `refused.jsonl`.
//! - `practice.describe`: the outcomes some attempt reached (a verified
//!   success of its reproduce task) become the items a request writer is
//!   shown; the others are rejected items, with the reason.
//! - `practice.final`: each request the writer gave (the agent product of the
//!   describe stage, `{ "title", "instruction" }`) over its start files, graded
//!   against its target, becomes a practice task. A request that quotes a
//!   target file or says too little is refused. Its reference solution writes
//!   the target files: reaching them was proven by the reproduce attempt, and
//!   the oracle running it proves the environment builds and the verifier
//!   accepts the target.
//!
//! A domain refines this with its own operations where it knows more (a
//! reference replayed from the tool calls of the passing attempt); nothing
//! here knows a domain.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::digest::Digest;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{Item, ItemIndex, Rejection, ITEMS_FILE};
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::registry::OperationSpec;
use crate::run::rollout::trials_of;

/// The operation that makes reproduce tasks of proposed outcomes.
pub const REPRODUCE: &str = "practice.reproduce";
/// The operation that keeps the outcomes an attempt reached.
pub const DESCRIBE: &str = "practice.describe";
/// The operation that makes the final tasks of the requests written.
pub const FINAL: &str = "practice.final";

/// Where a product keeps its tasks: practice is never an exam.
pub(crate) const SIDE: &str = "train";
/// Where the reproduce product keeps each outcome.
const OUTCOMES: &str = "outcomes";
/// The outcome file of a describe item.
const OUTCOME_FILE: &str = "outcome.json";
/// The refusals of a product.
const REFUSED: &str = "refused.jsonl";
/// The schema of the manifests written.
pub(crate) const TASK_SCHEMA: &str = crate::task_manifest::TASK_SCHEMA;

fn max_files() -> usize {
    8
}

fn max_file_bytes() -> usize {
    8192
}

fn min_request_chars() -> usize {
    40
}

fn quoted_chars() -> usize {
    24
}

fn yes() -> bool {
    true
}

fn reproduce_family() -> String {
    "reproduce".into()
}

fn final_family() -> String {
    "outcome-first".into()
}

/// The parameters of `practice.reproduce`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReproduceParams {
    /// The environment file every task runs in, relative to the repository.
    pub environment: String,
    /// The most files an outcome may have, at the start or at the end.
    #[serde(default = "max_files")]
    pub max_files: usize,
    /// The longest file, in bytes.
    #[serde(default = "max_file_bytes")]
    pub max_file_bytes: usize,
    /// The family of the reproduce tasks.
    #[serde(default = "reproduce_family")]
    pub family: String,
}

/// The parameters of `practice.describe`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribeParams {}

/// The parameters of `practice.final`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FinalParams {
    /// The environment file every task runs in, relative to the repository.
    pub environment: String,
    /// The family of the tasks.
    #[serde(default = "final_family")]
    pub family: String,
    /// Whether the instruction shows the start files after the request.
    #[serde(default = "yes")]
    pub show_files: bool,
    /// The shortest request, in characters.
    #[serde(default = "min_request_chars")]
    pub min_request_chars: usize,
    /// The longest run of a target file's text a request may quote.
    #[serde(default = "quoted_chars")]
    pub max_quoted_chars: usize,
}

/// An outcome as proposed and kept.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProposedOutcome {
    pub(crate) title: String,
    pub(crate) goal: String,
    pub(crate) files: BTreeMap<String, String>,
    pub(crate) target: BTreeMap<String, String>,
    #[serde(default)]
    pub(crate) notes: Vec<String>,
    /// The proposal it came from (`ITEM/N`), filled in when kept.
    #[serde(default)]
    pub(crate) source: String,
}

pub(crate) fn port(name: &str, kind: ArtifactKind, many: bool) -> Port {
    Port {
        name: name.into(),
        kind,
        many,
        optional: false,
    }
}

pub(crate) fn descriptor(
    name: &str,
    summary: &str,
    inputs: Vec<Port>,
    output: &str,
    parameters: Value,
) -> OperationDescriptor {
    OperationDescriptor {
        schema: OPERATION_SCHEMA.into(),
        name: name.into(),
        revision: 1,
        summary: summary.into(),
        inputs,
        outputs: vec![port(output, ArtifactKind::Files, false)],
        parameters,
        reproducibility: Reproducibility::Deterministic,
        isolation: Isolation::Any,
    }
}

pub(crate) fn parse<T: for<'de> Deserialize<'de>>(value: &Value) -> Result<T, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

pub(crate) fn read_index(view: &Path) -> Result<ItemIndex, String> {
    let path = view.join(ITEMS_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Every answered item of an agent product: its id and its `output.json`.
pub(crate) fn answers(view: &Path) -> Result<Vec<(String, Value)>, String> {
    let mut found = Vec::new();
    for item in read_index(view)?.items {
        let path = view.join(&item.path).join("output.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        found.push((item.id, value));
    }
    Ok(found)
}

pub(crate) fn write(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    write(path, &(text + "\n"))
}

pub(crate) fn write_refused(out: &Path, refused: &[(String, String)]) -> Result<(), String> {
    let text: String = refused
        .iter()
        .map(|(id, reason)| json!({ "id": id, "reason": reason }).to_string() + "\n")
        .collect();
    write(&out.join(REFUSED), &text)
}

/// A short, stable name of `parts`.
pub(crate) fn name_of(prefix: &str, parts: &impl Serialize) -> String {
    let digest = Digest::of(serde_json::to_string(parts).unwrap_or_default().as_bytes());
    format!("{prefix}-{}", &digest.hex()[..16])
}

/// A path a task may hold in its workspace.
fn workspace_path(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && name.len() <= 200
        && name
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != ".." && !part.starts_with('.'))
}

/// Why `outcome` cannot be a task, if it cannot.
pub(crate) fn shape_problem(outcome: &ProposedOutcome, p: &ReproduceParams) -> Option<String> {
    for (kind, files) in [("start", &outcome.files), ("target", &outcome.target)] {
        if files.len() > p.max_files {
            return Some(format!("more than {} {kind} files", p.max_files));
        }
        if let Some(name) = files.keys().find(|n| !workspace_path(n)) {
            return Some(format!(
                "{kind} file {name:?} is not a plain path in the workspace"
            ));
        }
        if let Some(name) = files
            .iter()
            .find(|(_, t)| t.len() > p.max_file_bytes)
            .map(|(n, _)| n)
        {
            return Some(format!(
                "{kind} file {name} is longer than {} bytes",
                p.max_file_bytes
            ));
        }
    }
    if outcome.target.is_empty() {
        return Some("the target has no file".into());
    }
    if outcome.target == outcome.files {
        return Some("the target changes nothing".into());
    }
    None
}

/// The text of `files` shown in an instruction.
pub(crate) fn shown(files: &BTreeMap<String, String>) -> String {
    files
        .iter()
        .map(|(name, text)| format!("`{name}`\n\n```text\n{}\n```", text.trim_end_matches('\n')))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// A shell script that leaves exactly `target` in the workspace it runs in,
/// byte for byte, the files of `start` it does not keep removed.
pub(crate) fn writes_target(
    start: &BTreeMap<String, String>,
    target: &BTreeMap<String, String>,
) -> String {
    use base64::Engine as _;
    let mut script = String::from(
        "#!/bin/sh\n# Writes the target files: reaching them was proven by a verified attempt.\nset -e\n",
    );
    for name in start.keys().filter(|n| !target.contains_key(*n)) {
        let _ = writeln!(script, "rm -f '{name}'");
    }
    for (name, text) in target {
        let encoded = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
        if let Some((dir, _)) = name.rsplit_once('/') {
            let _ = writeln!(script, "mkdir -p '{dir}'");
        }
        let _ = writeln!(script, "printf '%s' '{encoded}' | base64 -d > '{name}'");
    }
    script
}

/// `practice.reproduce`.
pub struct Reproduce;

impl OperationSpec for Reproduce {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            REPRODUCE,
            "reproduce tasks of the outcomes a model proposed: make the files exactly the target shown",
            vec![port("proposals", ArtifactKind::Files, true)],
            "tasks",
            serde_json::to_value(schema_for!(ReproduceParams)).unwrap_or(Value::Null),
        )
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        parse::<ReproduceParams>(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Reproduce {
    fn implementation(&self) -> String {
        format!("{REPRODUCE} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: ReproduceParams = parse(call.params)?;
        let (mut kept, mut refused) = (BTreeSet::new(), Vec::new());
        for view in &call.inputs["proposals"] {
            for (item, answer) in answers(view)? {
                let listed = answer.get("outcomes").and_then(Value::as_array);
                for (n, raw) in listed.into_iter().flatten().enumerate() {
                    let source = format!("{item}/{n}");
                    let mut outcome: ProposedOutcome = match parse(raw) {
                        Ok(outcome) => outcome,
                        Err(why) => {
                            refused.push((source, format!("not an outcome: {why}")));
                            continue;
                        }
                    };
                    if let Some(why) = shape_problem(&outcome, &p) {
                        refused.push((source, why));
                        continue;
                    }
                    let name = name_of("reproduce", &(&outcome.files, &outcome.target));
                    if !kept.insert(name.clone()) {
                        refused.push((source, "the same outcome was proposed before".into()));
                        continue;
                    }
                    outcome.source = source;
                    write_json(
                        &call.out.join(OUTCOMES).join(format!("{name}.json")),
                        &outcome,
                    )?;
                    let instruction = format!(
                        "Make the files of the workspace exactly as shown below, byte for byte. \
                         A file not shown must not remain.\n\n{}\n",
                        shown(&outcome.target)
                    );
                    let manifest = json!({
                        "schema": TASK_SCHEMA,
                        "environment": p.environment,
                        "instruction": instruction,
                        "initial": { "files": outcome.files },
                        "expected": { "files": outcome.target },
                        "solution": { "script": writes_target(&outcome.files, &outcome.target) },
                        "family": p.family,
                        "metadata": { "title": outcome.title, "source": outcome.source },
                    });
                    write_json(&call.out.join(SIDE).join(format!("{name}.yaml")), &manifest)?;
                }
            }
        }
        write_refused(&call.out, &refused)?;
        if kept.is_empty() {
            return Ok(Outcome::Rejected(format!(
                "no outcome could be a task; {} refused",
                refused.len()
            )));
        }
        Ok(Outcome::Produced)
    }
}

/// `practice.describe`.
pub struct Describe;

impl OperationSpec for Describe {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            DESCRIBE,
            "the outcomes an attempt reached, as the items a request writer is shown",
            vec![
                port("reproduce", ArtifactKind::Files, false),
                port("attempts", ArtifactKind::Attempts, true),
            ],
            "items",
            serde_json::to_value(schema_for!(DescribeParams)).unwrap_or(Value::Null),
        )
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        parse::<DescribeParams>(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Describe {
    fn implementation(&self) -> String {
        format!("{DESCRIBE} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let reproduce = call.inputs["reproduce"]
            .first()
            .ok_or("reproduce is not bound")?;
        let mut reached = BTreeSet::new();
        for view in &call.inputs["attempts"] {
            for trial in trials_of(view).map_err(|e| e.to_string())? {
                if trial.verified_success() {
                    reached.insert(trial.task.clone());
                }
            }
        }
        let dir = reproduce.join(OUTCOMES);
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(Result::ok)
            .filter_map(|e| {
                e.file_name()
                    .to_str()?
                    .strip_suffix(".json")
                    .map(str::to_owned)
            })
            .collect();
        names.sort();
        let (mut items, mut rejected) = (Vec::new(), Vec::new());
        for name in names {
            if !reached.contains(&format!("{SIDE}/{name}")) {
                rejected.push(Rejection {
                    id: name,
                    reason: "no attempt reached the target".into(),
                });
                continue;
            }
            let source = dir.join(format!("{name}.json"));
            let text = std::fs::read_to_string(&source)
                .map_err(|e| format!("{}: {e}", source.display()))?;
            write(&call.out.join(&name).join(OUTCOME_FILE), &text)?;
            items.push(Item {
                path: name.clone(),
                id: name,
            });
        }
        let reached_any = !items.is_empty();
        let index = ItemIndex::new(items, rejected).map_err(|e| e.to_string())?;
        write_json(&call.out.join(ITEMS_FILE), &index)?;
        if !reached_any {
            return Ok(Outcome::Rejected("no attempt reached any target".into()));
        }
        Ok(Outcome::Produced)
    }
}

/// `practice.final`.
pub struct Final;

impl OperationSpec for Final {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            FINAL,
            "practice tasks of the requests written for reached outcomes, graded against the target",
            vec![
                port("items", ArtifactKind::Files, false),
                port("descriptions", ArtifactKind::Files, false),
            ],
            "tasks",
            serde_json::to_value(schema_for!(FinalParams)).unwrap_or(Value::Null),
        )
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        parse::<FinalParams>(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// Why `request` cannot be asked of an agent working toward `outcome`.
pub(crate) fn request_problem(
    request: &str,
    outcome: &ProposedOutcome,
    p: &FinalParams,
) -> Option<String> {
    if request.trim().chars().count() < p.min_request_chars {
        return Some(format!(
            "the request says too little (under {} characters)",
            p.min_request_chars
        ));
    }
    for (name, text) in &outcome.target {
        // A quoted run of the result is the answer, not the question.
        for line in text
            .lines()
            .filter(|l| l.trim().chars().count() > p.max_quoted_chars)
        {
            if request.contains(line.trim())
                && outcome
                    .files
                    .get(name)
                    .is_none_or(|start| !start.contains(line))
            {
                return Some(format!("the request quotes the target of {name}"));
            }
        }
    }
    None
}

impl Execute for Final {
    fn implementation(&self) -> String {
        format!("{FINAL} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: FinalParams = parse(call.params)?;
        let items = call.inputs["items"].first().ok_or("items is not bound")?;
        let descriptions = call.inputs["descriptions"]
            .first()
            .ok_or("descriptions is not bound")?;
        let written: BTreeMap<String, Value> = answers(descriptions)?.into_iter().collect();
        let (mut made, mut refused) = (0, Vec::new());
        for item in read_index(items)?.items {
            let Some(answer) = written.get(&item.id) else {
                refused.push((item.id, "no request was written".into()));
                continue;
            };
            let path = items.join(&item.path).join(OUTCOME_FILE);
            let outcome: ProposedOutcome = serde_json::from_str(
                &std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?,
            )
            .map_err(|e| format!("{}: {e}", path.display()))?;
            let request = answer
                .get("instruction")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if let Some(why) = request_problem(request, &outcome, &p) {
                refused.push((item.id, why));
                continue;
            }
            let title = answer
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(&outcome.title);
            let instruction = if p.show_files && !outcome.files.is_empty() {
                format!(
                    "{}\n\n## Starting point\n\n{}\n",
                    request.trim_end(),
                    shown(&outcome.files)
                )
            } else {
                format!("{}\n", request.trim_end())
            };
            let name = name_of("task", &(request, &outcome.files, &outcome.target));
            let manifest = json!({
                "schema": TASK_SCHEMA,
                "environment": p.environment,
                "instruction": instruction,
                "initial": { "files": outcome.files },
                "expected": { "files": outcome.target },
                "solution": { "script": writes_target(&outcome.files, &outcome.target) },
                "family": p.family,
                "metadata": { "title": title, "goal": outcome.goal, "source": outcome.source },
            });
            write_json(&call.out.join(SIDE).join(format!("{name}.yaml")), &manifest)?;
            made += 1;
        }
        write_refused(&call.out, &refused)?;
        if made == 0 {
            return Ok(Outcome::Rejected(format!(
                "no request could be a task; {} refused",
                refused.len()
            )));
        }
        Ok(Outcome::Produced)
    }
}
