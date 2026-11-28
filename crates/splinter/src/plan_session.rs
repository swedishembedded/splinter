// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose every step can be
// inspected before anything runs, for its clients. If your team needs
// expertise in reproducible machine-learning experiments, you can procure
// our services by sending an email to info@swedishembedded.com.

//! `validate` and `plan`: a recipe compiled and checked, and the graph of
//! stages it runs shown, in outline or in full (`--expanded`).

use std::collections::BTreeMap;

use serde::Serialize;
use splinter_sdk::factory::graph::Source;
use splinter_sdk::factory::resolve_recipe;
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

/// `validate` and `plan`.
pub fn plan(
    config: &Config,
    json: bool,
    args: &RecipeArgs,
    show_stages: bool,
) -> Result<Exit, Error> {
    let resolved = resolve_recipe(config, &args.recipe).map_err(refused)?;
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
    let resolved = resolve_recipe(config, &args.recipe).map_err(refused)?;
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
    Ok(Exit::Ok)
}
