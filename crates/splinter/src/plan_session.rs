// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose every step can be
// inspected before anything runs, for its clients. If your team needs
// expertise in reproducible machine-learning experiments, you can procure
// our services by sending an email to info@swedishembedded.com.

//! `validate` and `plan`: a recipe compiled and checked, and the graph of
//! stages it runs shown, in outline or in full (`--expanded`); `workflows`:
//! the standard workflows a recipe may instantiate, listed or printed.

use std::collections::BTreeMap;

use serde::Serialize;
use splinter_sdk::factory::graph::Source;
use splinter_sdk::factory::resolution::Resolved;
use splinter_sdk::factory::{resolve_recipe, stdlib};
use splinter_sdk::{Config, Error};

use crate::cli::RecipeArgs;
use crate::output::{emit, Report};
use crate::session::Exit;

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// What `validate` and `plan` show.
#[derive(Serialize)]
struct PlanReport<'a> {
    recipe: &'a str,
    tasks: usize,
    /// The pins whose tasks the run compiles: counted when it runs.
    compiled: usize,
    stages: &'a [splinter_sdk::factory::plan::PlannedStage],
}

impl Report for PlanReport<'_> {
    fn human(&self) -> String {
        let tasks = match (self.tasks, self.compiled) {
            (_, 0) => format!("{} tasks", self.tasks),
            (0, _) => "the tasks the run compiles".to_owned(),
            (n, _) => format!("{n} tasks and the tasks the run compiles"),
        };
        if self.stages.is_empty() {
            return format!("{}: valid; {tasks}\n", self.recipe);
        }
        let mut out = format!("{}: {tasks}, {} stages\n", self.recipe, self.stages.len());
        for stage in self.stages {
            let after = if stage.depends_on.is_empty() {
                String::new()
            } else {
                format!(" (after {})", stage.depends_on.join(", "))
            };
            out.push_str(&format!("  {}{after}\n      {}\n", stage.key, stage.work));
        }
        out
    }
}

/// The recipe of `args`, bound and resolved.
fn resolved_recipe(config: &Config, args: &RecipeArgs) -> Result<Resolved, Error> {
    let bindings = crate::factory_session::bound(config, &args.bindings)?;
    let resolution = resolve_recipe(config, &args.recipe, &bindings).map_err(refused)?;
    // Nothing runs here, so the draw is only what let the recipe resolve.
    for (name, _) in &resolution.drawn_seeds {
        eprintln!(
            "no --param {name} given: a seed is drawn when the run starts (pass --param {name}=N to fix it)"
        );
    }
    Ok(resolution.resolved)
}

/// `validate` and `plan`.
pub fn plan(
    config: &Config,
    json: bool,
    args: &RecipeArgs,
    show_stages: bool,
) -> Result<Exit, Error> {
    let resolved = resolved_recipe(config, args)?;
    let stages = if show_stages {
        resolved.plan.stages.as_slice()
    } else {
        &[]
    };
    emit(
        json,
        &PlanReport {
            recipe: resolved.name(),
            tasks: resolved
                .collections
                .values()
                .map(|c| c.collection.tasks.len())
                .sum(),
            compiled: resolved
                .plan
                .stages
                .iter()
                .filter(|s| s.operation == splinter_sdk::factory::ops::names::PIN)
                .filter(|s| !resolved.collections.contains_key(&s.key))
                .count(),
            stages,
        },
    );
    Ok(Exit::Ok)
}

/// `plan --expanded`: every compiled stage in full.
#[derive(Serialize)]
struct ExpandedPlan {
    recipe: String,
    stages: Vec<ExpandedStage>,
}

/// One compiled stage as `plan --expanded` shows it: its sources written as
/// a recipe writes references.
#[derive(Serialize)]
struct ExpandedStage {
    key: String,
    operation: String,
    revision: u32,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    inputs: BTreeMap<String, Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    foreach: Option<String>,
    concurrency: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    tolerate_failed_items: Option<serde_json::Value>,
    /// The stages it waits for and binds nothing of (the recipe's `after`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    after: Vec<String>,
    params: serde_json::Value,
}

/// `source` written as a recipe writes the reference to it.
fn reference(source: &Source) -> String {
    match source {
        Source::Input(name) => format!("$inputs.{name}"),
        Source::Stage { stage, port } => format!("$stages.{stage}.{port}"),
        Source::Item => "$item".to_owned(),
    }
}

impl Report for ExpandedPlan {
    fn human(&self) -> String {
        serde_json::to_string_pretty(self)
            .map_or_else(|e| format!("{}: {e}\n", self.recipe), |text| text + "\n")
    }
}

/// `plan --expanded`.
pub fn plan_expanded(config: &Config, json: bool, args: &RecipeArgs) -> Result<Exit, Error> {
    let resolved = resolved_recipe(config, args)?;
    emit_expanded(json, &resolved);
    Ok(Exit::Ok)
}

/// The stages `stage` waits for without consuming a product of them.
fn ordering_only(stage: &splinter_sdk::factory::plan::PlannedStage) -> Vec<String> {
    let consumed = |id: &String| {
        stage
            .inputs
            .values()
            .flatten()
            .chain(stage.foreach.iter())
            .any(|source| matches!(source, Source::Stage { stage, .. } if stage.as_str() == id.as_str()))
    };
    stage
        .depends_on
        .iter()
        .filter(|id| !consumed(id))
        .cloned()
        .collect()
}

/// Every compiled stage of `resolved` in full, as `plan --expanded` shows it.
pub fn emit_expanded(json: bool, resolved: &Resolved) {
    let stages = resolved
        .plan
        .stages
        .iter()
        .map(|stage| ExpandedStage {
            key: stage.key.clone(),
            operation: stage.operation.clone(),
            revision: stage.revision,
            inputs: stage
                .inputs
                .iter()
                .map(|(port, sources)| (port.clone(), sources.iter().map(reference).collect()))
                .collect(),
            foreach: stage.foreach.as_ref().map(reference),
            concurrency: stage.concurrency,
            tolerate_failed_items: stage
                .tolerate_failed_items
                .as_ref()
                .and_then(|f| serde_json::to_value(f).ok()),
            after: ordering_only(stage),
            params: stage.params.clone(),
        })
        .collect();
    emit(
        json,
        &ExpandedPlan {
            recipe: resolved.name().to_owned(),
            stages,
        },
    );
}

/// The standard workflows, each with what it does.
#[derive(Serialize)]
struct Workflows {
    workflows: Vec<WorkflowEntry>,
}

/// One standard workflow, as `workflows` lists it.
#[derive(Serialize)]
struct WorkflowEntry {
    name: String,
    summary: String,
}

impl Report for Workflows {
    fn human(&self) -> String {
        self.workflows
            .iter()
            .map(|w| format!("std:{:<32} {}\n", w.name, w.summary))
            .collect()
    }
}

/// One standard workflow's recipe.
#[derive(Serialize)]
struct WorkflowText {
    name: String,
    text: &'static str,
}

impl Report for WorkflowText {
    fn human(&self) -> String {
        self.text.to_owned()
    }
}

/// `workflows [NAME]`.
pub fn workflows(json: bool, name: Option<&str>) -> Result<Exit, Error> {
    let Some(name) = name else {
        let workflows = stdlib::WORKFLOWS
            .iter()
            .map(|(name, text)| WorkflowEntry {
                name: (*name).to_owned(),
                summary: splinter_sdk::factory::graph::parse(text)
                    .ok()
                    .and_then(|r| r.summary)
                    .unwrap_or_default(),
            })
            .collect();
        emit(json, &Workflows { workflows });
        return Ok(Exit::Ok);
    };
    let name = name.strip_prefix(stdlib::PREFIX).unwrap_or(name);
    let text = stdlib::workflow(name).ok_or_else(|| {
        refused(format!(
            "no standard workflow {name}; `splinter workflows` lists them"
        ))
    })?;
    emit(
        json,
        &WorkflowText {
            name: name.to_owned(),
            text,
        },
    );
    Ok(Exit::Ok)
}

/// `operator-sdk [--out DIR]`: the operator SDK, printed or written.
pub fn operator_sdk(out: Option<&std::path::Path>) -> Result<Exit, Error> {
    let sdk = splinter_sdk::factory::external_op::SDK;
    let Some(dir) = out else {
        print!("{sdk}");
        return Ok(Exit::Ok);
    };
    std::fs::create_dir_all(dir).map_err(|e| refused(format!("{}: {e}", dir.display())))?;
    let file = dir.join("splinter_operator.py");
    std::fs::write(&file, sdk).map_err(|e| refused(format!("{}: {e}", file.display())))?;
    eprintln!("wrote {}", file.display());
    Ok(Exit::Ok)
}
