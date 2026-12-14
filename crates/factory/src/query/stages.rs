// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers whose every stage
// says whether it ran, was reused or was brought in from another run, for
// its clients. If your team needs expertise in reproducible machine-learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A run's stages as its records say: the run state's stages, the recipe's
//! stages not begun yet, and for each where its product came from and when
//! it ran (the event log's transitions).

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::QueryError;
use crate::plan::Plan;
use crate::run::{ForkOrigin, FORK_FILE};

/// Where a stage's product came from, or why it has none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "origin", rename_all = "snake_case")]
pub enum StageOrigin {
    /// Committed after it ran in this run.
    Ran,
    /// Committed without running here: its product was already committed
    /// under its stage identity (another stage key of the same identity).
    Reused,
    /// Committed from another run by a fork.
    ImportedByFork {
        /// The run it came from.
        source: PathBuf,
    },
    /// Committed as a halt: it ended the run where it stood, and what waits
    /// for it does not run.
    Halted {
        /// Why, in the stage's words.
        reason: String,
    },
    /// Not begun, or begun and waiting for its turn.
    Waiting,
    /// Running now (or its controller died while it ran).
    Running,
    /// Failed; a resume may run it again.
    Failed,
}

/// One stage of a run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageRow {
    /// The stage key (its view's directory in the run).
    pub key: String,
    /// The stage identity, once the run state knows the stage.
    pub stage_id: Option<String>,
    /// The operation it runs (`attempt.collect`), or the recipe's `uses`
    /// for a stage not begun.
    pub operation: String,
    /// `planned` (in the recipe, not begun), `pending`, `running`,
    /// `completed` or `failed`.
    pub state: String,
    /// Where its product came from.
    pub origin: StageOrigin,
    /// When it last started running, in Unix seconds.
    pub started_at: Option<u64>,
    /// When it last completed or failed after starting, in Unix seconds.
    pub finished_at: Option<u64>,
    /// Its product's digest, once committed.
    pub product: Option<String>,
    /// Why it failed, when it did.
    pub error: Option<String>,
    /// Its rollout slots by state, for an attempt stage or evaluation arm.
    pub slots: BTreeMap<String, u64>,
    /// Whether it, or a stage it is nested under, is a protected
    /// evaluation ([`super::is_sealed`]): no verb reads its items.
    #[serde(default)]
    pub sealed: bool,
    /// Whether people play it (`interactive: true`): an attempt stage
    /// `splinter play` records sessions of, never run unattended.
    #[serde(default)]
    pub interactive: bool,
}

/// When each stage identity last started and ended, by the event log.
#[derive(Default)]
struct Windows {
    started: BTreeMap<String, u64>,
    ended: BTreeMap<String, u64>,
}

fn windows(run: &Path) -> Result<Windows, QueryError> {
    let path = run.join(splinter_store::factory::runstate::EVENTS_FILE);
    let mut out = Windows::default();
    let Ok(file) = std::fs::File::open(&path) else {
        return Ok(out);
    };
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| QueryError::read(&path, e))?;
        let Ok(event) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if event["kind"] != "stage.transition" {
            continue;
        }
        let (Some(subject), Some(at)) = (event["subject"].as_str(), event["at"].as_u64()) else {
            continue;
        };
        match event["detail"]["to"].as_str() {
            Some("running") => {
                out.started.insert(subject.to_owned(), at);
                out.ended.remove(subject);
            }
            Some("completed" | "failed") if out.started.contains_key(subject) => {
                out.ended.insert(subject.to_owned(), at);
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The stages of the run `run`: every stage its run state knows, in the
/// order it began them, then every stage not begun.
///
/// A stage not begun is listed by the keys it will run under, as `plan` (the
/// run's recipe resolved, as `splinter plan --expanded` compiles it) names
/// them, so a row keeps its key when its stage starts. Without a plan (the
/// recipe does not resolve here) the recipe's stage ids stand in, and a
/// stage that expands into several keys is listed once, by its id.
///
/// The run state is read by a reader on the host `host`
/// (`crate::run::read_run`): its database on its controller's host, its
/// plain files on any other.
///
/// # Errors
/// The run is not a run, or its state cannot be read.
pub fn stages(run: &Path, host: &str, plan: Option<&Plan>) -> Result<Vec<StageRow>, QueryError> {
    stages_read(run, host, plan).map(|(_, rows)| rows)
}

/// [`stages`], with where the run state was read from: its database or, on
/// another host than its controller's, its plain files.
///
/// # Errors
/// The run is not a run, or its state cannot be read.
pub fn stages_read(
    run: &Path,
    host: &str,
    plan: Option<&Plan>,
) -> Result<(crate::run::ReadFrom, Vec<StageRow>), QueryError> {
    super::require(run)?;
    let windows = windows(run)?;
    let forked: BTreeMap<String, PathBuf> = std::fs::read(run.join(FORK_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<ForkOrigin>(&bytes).ok())
        .map(|origin| {
            origin
                .products
                .into_iter()
                .map(|p| (p.stage.to_string(), p.source))
                .collect()
        })
        .unwrap_or_default();
    let played = interactive_stages(run, plan);
    let mut rows = Vec::new();
    let (read_from, snapshot) =
        crate::run::snapshot_of(run, host, splinter_core::clock::unix_now())
            .map_err(|e| QueryError::read(run, e))?;
    for stage in snapshot.map(|s| s.stages).unwrap_or_default() {
        let record = stage.record;
        let id = record.stage_id.to_string();
        let origin = match record.state.as_str() {
            "completed" => committed_origin(run, &record.name, &id, &windows, &forked),
            "running" => StageOrigin::Running,
            "failed" => StageOrigin::Failed,
            _ => StageOrigin::Waiting,
        };
        rows.push(StageRow {
            key: record.name.clone(),
            started_at: windows.started.get(&id).copied(),
            finished_at: windows.ended.get(&id).copied(),
            stage_id: Some(id),
            operation: record.kind.clone(),
            state: record.state.to_string(),
            origin,
            product: record.product.as_ref().map(ToString::to_string),
            error: record.error.clone(),
            slots: stage.slots,
            sealed: super::is_sealed(run, &record.name),
            interactive: played.contains(&record.name),
        });
    }
    let begun: BTreeSet<String> = rows.iter().map(|r| r.key.clone()).collect();
    for (key, operation) in graph_stages(run, plan) {
        let prefix = format!("{key}/");
        if !begun.contains(&key) && !begun.iter().any(|k| k.starts_with(&prefix)) {
            let mut row = planned_row(key, operation);
            row.sealed = super::is_sealed(run, &row.key);
            row.interactive = played.contains(&row.key);
            rows.push(row);
        }
    }
    Ok((read_from, rows))
}

/// The keys of the stages of the run `run` that people play (`interactive:
/// true`): the plan's stages so marked, or the recipe's when there is no
/// plan (the recipe does not resolve here).
#[must_use]
pub fn interactive_stages(run: &Path, plan: Option<&Plan>) -> BTreeSet<String> {
    let marked = |params: &Value| params.get("interactive") == Some(&Value::Bool(true));
    if let Some(plan) = plan {
        return plan
            .stages
            .iter()
            .filter(|s| marked(&s.params))
            .map(|s| s.key.clone())
            .collect();
    }
    std::fs::read_to_string(run.join(crate::run::RECIPE_FILE))
        .ok()
        .and_then(|text| crate::graph::parse(&text).ok())
        .map(|recipe| {
            recipe
                .stages
                .into_iter()
                .filter(|s| marked(&s.params))
                .map(|s| s.id)
                .collect()
        })
        .unwrap_or_default()
}

/// The `(key, operation)` of every stage the run's graph names, begun or not:
/// the plan's keys, or the recipe's ids when there is no plan.
fn graph_stages(run: &Path, plan: Option<&Plan>) -> Vec<(String, String)> {
    if let Some(plan) = plan {
        return plan
            .stages
            .iter()
            .map(|s| (s.key.clone(), s.operation.clone()))
            .collect();
    }
    std::fs::read_to_string(run.join(crate::run::RECIPE_FILE))
        .ok()
        .and_then(|text| crate::graph::parse(&text).ok())
        .map(|recipe| recipe.stages.into_iter().map(|s| (s.id, s.uses)).collect())
        .unwrap_or_default()
}

fn planned_row(key: String, operation: String) -> StageRow {
    StageRow {
        key,
        stage_id: None,
        operation,
        state: "planned".into(),
        origin: StageOrigin::Waiting,
        started_at: None,
        finished_at: None,
        product: None,
        error: None,
        slots: BTreeMap::new(),
        sealed: false,
        interactive: false,
    }
}

fn committed_origin(
    run: &Path,
    key: &str,
    id: &str,
    windows: &Windows,
    forked: &BTreeMap<String, PathBuf>,
) -> StageOrigin {
    if let Some(reason) = crate::view::confined(run, key)
        .ok()
        .and_then(|view| crate::view::halted(&view))
    {
        return StageOrigin::Halted { reason };
    }
    if let Some(source) = forked.get(id) {
        return StageOrigin::ImportedByFork {
            source: source.clone(),
        };
    }
    if windows.started.contains_key(id) {
        StageOrigin::Ran
    } else {
        StageOrigin::Reused
    }
}
