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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::plan::PlannedStage;

    /// Every built-in operation, and a computed one run once and per item.
    // seed: the recipe is only compiled and described; no seed reaches a random choice.
    const RECIPE: &str = r#"
schema: splinter.recipe/v2
name: every-operation
inputs:
  course: { kind: files, path: collections/vim.yaml }
  job: { kind: files, path: jobs/earlier }
  records: { kind: files, path: records }
  docs: { kind: files, path: docs }
  sessions: { kind: files, path: sessions }
models:
  student: "brain:org/student"
  teacher: "hosted:org/teacher"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train, holdout: { percent: 20, seed: 4, side: kept } } }
  - { id: named, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 4, concurrency: 2, tasks: [a, b], seed: 1 } }
  - { id: local, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.named.attempts], solved_by: [$stages.named.attempts] }, with: { agent: sven, environment: environments/vim.yaml, attempts: 2, seed: 2 } }
  - { id: played, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, with: { agent: sven, model: teacher, environment: environments/vim.yaml, interactive: true, seed: 3 } }
  - { id: imported, uses: attempt.import, inputs: { tasks: $stages.tasks.tasks, jobs: [$inputs.job] }, with: { tasks: [a] } }
  - { id: text, uses: dataset.text, inputs: { documents: $inputs.docs }, with: { target: student, seed: 3 } }
  - { id: sessions, uses: dataset.sessions, inputs: { sessions: $inputs.sessions }, with: { target: student, side: train, seed: 1, exam_from: "2026-12-01T00:00:00Z" } }
  - { id: base, uses: dataset.import, inputs: { records: $inputs.records }, with: { target: student } }
  - { id: sft, uses: dataset.project, inputs: { attempts: [$stages.local.attempts] }, with: { target: student, seed: 3 } }
  - { id: pairs, uses: dataset.project, inputs: { attempts: [$stages.local.attempts] }, with: { target: student, objective: preference, seed: 3 } }
  - { id: grown, uses: dataset.extend, inputs: { base: $stages.base.dataset, candidates: $stages.sft.dataset }, with: { target: student, per_task: 3, holdout_seed: 11 } }
  - { id: lora, uses: model.train, inputs: { dataset: $stages.grown.dataset }, with: { base: student, method: lora, params: { rank: 8 }, seed: 4 } }
  - { id: eval, uses: evaluation, inputs: { candidate: $stages.lora.model }, with: { plan: eval/held.yaml, agent: sven, baseline: student } }
  - { id: kept, uses: promotion, inputs: { evaluations: [$stages.eval.evaluation] }, with: { promote: true } }
  - { id: recorded, uses: promotion, inputs: { evaluations: [$stages.eval.evaluation] }, with: { promote: false } }
  - { id: mutated, uses: task.mutate, with: { repository: project, revision: main, max_tasks: 4, eval_percent: 50, seed: 3 } }
  - { id: searched, uses: harness.search, inputs: { tasks: $stages.tasks.tasks }, with: { agent: sven, model: student, environment: environments/vim.yaml, harness: harness/baseline.yaml, space: harness/space.yaml, candidates: 2, attempts: 8, seed: 9 } }
  - { id: online, uses: train.online, inputs: { tasks: $stages.tasks.tasks }, with: { base: student, groups: 3, group_size: 4, max_concurrent_attempts: 4, max_staleness: 100, rollout_tokens: 4, step_tokens: 4, queue_tokens: 64, checkpoint_every: 1, temperature: 0.9, seed: 5 } }
  - { id: ingested, uses: source.ingest, inputs: { documents: $inputs.docs } }
  - { id: asked, uses: knowledge.query, foreach: $stages.ingested.sections, concurrency: 3, inputs: { sections: $item }, with: { questions: questions.yaml } }
"#;

    /// What `splinter plan` says each stage of [`RECIPE`] will do, pinned:
    /// the wording of every operation, whichever module states it.
    #[test]
    fn every_operation_describes_its_stage_as_pinned() {
        let registry = crate::ops::registry();
        let (compiled, problems) =
            crate::graph::compile_partly(RECIPE, &registry, &|p: &str| Err(p.to_owned())).unwrap();
        assert!(problems.is_empty(), "{problems:?}");
        let described: Vec<String> = compiled
            .stages
            .iter()
            .map(|s| {
                let stage = PlannedStage {
                    key: s.id.clone(),
                    operation: s.operation.clone(),
                    revision: s.revision,
                    depends_on: s.depends_on.clone(),
                    work: String::new(),
                    inputs: s.inputs.clone(),
                    params: s.params.clone(),
                    foreach: s.foreach.clone(),
                    concurrency: s.concurrency,
                    tolerate_failed_items: s.tolerate_failed_items,
                    after: s.after.clone(),
                };
                format!(
                    "{}: {}",
                    s.id,
                    super::work(&stage, &compiled, &BTreeMap::new())
                )
            })
            .collect();
        let expected = [
            "tasks: pin the tasks of split train, kept side of a 20% holdout (seed 4) that stage ? makes",
            "named: 2 named tasks x 4 attempts of sven on brain:org/student, 2 at a time",
            "local: the tasks unsolved by named that named solved x 2 attempts of sven on its own model, 1 at a time",
            "played: the sessions people play of its tasks with sven on hosted:org/teacher (`splinter play`)",
            "imported: import the trials of 1 named tasks from Harbor jobs jobs/earlier, running nothing",
            "text: the texts of docs for continued pretraining of brain:org/student",
            "sessions: the agent's good actions in the Train side of the sessions of sessions, for brain:org/student",
            "base: import the training records of records for brain:org/student",
            "sft: native-sft sft records of verified-success attempts for brain:org/student",
            "pairs: preference records of verified attempts for brain:org/student",
            "grown: add the candidates' new solutions to the base dataset for brain:org/student, at most 3 records a task",
            "lora: brain lora of brain:org/student with {\"rank\":8}",
            "eval: lora against brain:org/student under eval/held.yaml (target)",
            "kept: promote the best candidate that meets its target, transfer, retention evaluations",
            "recorded: record the candidates without promoting any",
            "mutated: task.mutate once",
            "searched: harness.search once",
            "online: train.online once",
            "ingested: source.ingest once",
            "asked: knowledge.query once per item of $stages.ingested.sections, 3 at a time",
        ];
        assert_eq!(described, expected);
    }
}
