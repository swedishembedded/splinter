// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment planners that show the work an
// experiment will do before it spends anything, for its clients. If your
// team needs expertise in machine-learning experiment orchestration, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Each planned stage's work, in a person's words, as `splinter plan` shows
//! it.

use std::collections::BTreeMap;

use crate::collection::LoadedCollection;
use crate::graph::{self, CompiledPlan};
use crate::ops::{
    names, AttemptParams, EvaluationParams, ExtendDatasetParams, ImportDatasetParams, ImportParams,
    ProjectParams, PromotionParams, TrainParams,
};
use crate::plan::PlannedStage;

/// Where the recipe input `name` is, for a person (`?` when the stage binds
/// none).
fn located(compiled: &CompiledPlan, name: Option<&str>) -> String {
    name.and_then(|n| compiled.inputs.get(n).map(|spec| spec.location(n)))
        .unwrap_or_else(|| "?".to_owned())
}

/// What `stage` will do, for a person.
pub(crate) fn work(
    stage: &PlannedStage,
    compiled: &CompiledPlan,
    collections: &BTreeMap<String, LoadedCollection>,
) -> String {
    let model = |role: &str| {
        compiled
            .models
            .get(role)
            .map_or_else(|| role.to_owned(), ToString::to_string)
    };
    match stage.operation.as_str() {
        names::PIN => match collections.get(&stage.key) {
            Some(loaded) => {
                let file = located(compiled, stage.input("collection"));
                format!("pin {} tasks of {file}", loaded.collection.tasks.len())
            }
            None => {
                let selection = stage
                    .params::<crate::ops::PinParams>()
                    .map_or_else(|_| String::new(), |p| format!(" of {}", p.selection()));
                format!(
                    "pin the tasks{selection} that stage {} makes",
                    stage.source("collection").unwrap_or("?")
                )
            }
        },
        names::ATTEMPTS => {
            let Ok(p) = stage.params::<AttemptParams>() else {
                return String::new();
            };
            let unsolved = stage.sources("unsolved_by");
            let selected = if !p.tasks.is_empty() {
                format!("{} named tasks", p.tasks.len())
            } else if unsolved.is_empty() {
                "its tasks".to_owned()
            } else {
                format!("the tasks unsolved by {}", unsolved.join(", "))
            };
            let proven = stage.sources("solved_by");
            let selected = if proven.is_empty() {
                selected
            } else {
                format!("{selected} that {} solved", proven.join(", "))
            };
            let on = p
                .model
                .as_deref()
                .map_or_else(|| "its own model".to_owned(), model);
            if p.interactive {
                format!(
                    "the sessions people play of {selected} with {} on {on} (`splinter play`)",
                    p.agent
                )
            } else {
                format!(
                    "{selected} x {} attempts of {} on {on}, {} at a time",
                    p.attempts, p.agent, p.concurrency
                )
            }
        }
        names::IMPORT => {
            let Ok(p) = stage.params::<ImportParams>() else {
                return String::new();
            };
            let selected = if p.tasks.is_empty() {
                "its tasks".to_owned()
            } else {
                format!("{} named tasks", p.tasks.len())
            };
            let jobs: Vec<String> = stage
                .inputs_of("jobs")
                .into_iter()
                .map(|name| located(compiled, Some(name)))
                .collect();
            format!(
                "import the trials of {selected} from Harbor jobs {}, running nothing",
                jobs.join(", ")
            )
        }
        names::TEXT_DATASET => stage.params::<crate::ops::TextDatasetParams>().map_or_else(
            |_| String::new(),
            |p| {
                let from = located(compiled, stage.input("documents"));
                format!(
                    "the texts of {from} for continued pretraining of {}",
                    model(&p.target)
                )
            },
        ),
        names::SESSIONS_DATASET => stage
            .params::<crate::ops::SessionsDatasetParams>()
            .map_or_else(
                |_| String::new(),
                |p| {
                    let from = located(compiled, stage.input("sessions"));
                    format!(
                        "the agent's good actions in the {:?} side of the sessions of {from}, for {}",
                        p.side,
                        model(&p.target)
                    )
                },
            ),
        names::IMPORT_DATASET => stage.params::<ImportDatasetParams>().map_or_else(
            |_| String::new(),
            |p| {
                let from = located(compiled, stage.input("records"));
                format!(
                    "import the training records of {from} for {}",
                    model(&p.target)
                )
            },
        ),
        names::EXTEND_DATASET => stage.params::<ExtendDatasetParams>().map_or_else(
            |_| String::new(),
            |p| {
                format!(
                    "add the candidates' new solutions to the base dataset for {}, at most {} \
                     records a task",
                    model(&p.target),
                    p.per_task
                )
            },
        ),
        names::PROJECT => stage.params::<ProjectParams>().map_or_else(
            |_| String::new(),
            |p| {
                if p.objective == "sft" {
                    format!(
                        "{} {} records of {} attempts for {}",
                        p.projection,
                        p.objective,
                        p.admission,
                        model(&p.target)
                    )
                } else {
                    format!(
                        "{} records of verified attempts for {}",
                        p.objective,
                        model(&p.target)
                    )
                }
            },
        ),
        names::TRAIN => stage.params::<TrainParams>().map_or_else(
            |_| String::new(),
            |p| {
                format!(
                    "{} {} of {} with {}",
                    p.engine,
                    p.method,
                    model(&p.base),
                    p.params
                )
            },
        ),
        names::EVALUATION => stage.params::<EvaluationParams>().map_or_else(
            |_| String::new(),
            |p| {
                format!(
                    "{} against {} under {}",
                    stage.source("candidate").unwrap_or("?"),
                    model(&p.baseline),
                    p.plan
                ) + &format!(" ({})", p.purpose.name())
            },
        ),
        names::PROMOTION => match stage.params::<PromotionParams>() {
            Ok(p) if p.promote => {
                let required: Vec<&str> = p.required().iter().map(|r| r.name()).collect();
                format!(
                    "promote the best candidate that meets its {} evaluations",
                    required.join(", ")
                )
            }
            _ => "record the candidates without promoting any".into(),
        },
        operation => match &stage.foreach {
            Some(collection) => format!(
                "{operation} once per item of {}, {} at a time",
                source_name(collection),
                stage.concurrency
            ),
            None => format!("{operation} once"),
        },
    }
}

/// A source as the recipe names it.
fn source_name(source: &graph::Source) -> String {
    match source {
        graph::Source::Input(name) => format!("$inputs.{name}"),
        graph::Source::Stage { stage, port } => format!("$stages.{stage}.{port}"),
        graph::Source::Item => "$item".into(),
    }
}
