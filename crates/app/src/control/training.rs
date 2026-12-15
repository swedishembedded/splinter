// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning runs configured from a form and
// checked against the training service before they start, for their clients.
// If your team needs expertise in operating fine-tuning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A training run over a run's dataset, through the SDK's training form:
//! its configuration a document beside its form, every edit planned as a
//! fork of the run and held to brain's contract
//! (`training_form::plan_training`), and started as a detached fork
//! (`training_form::start_training`).

use std::path::{Path, PathBuf};

use serde_yaml::{Mapping, Value};
use splinter_sdk::project::{ControllerCommand, ForkedRun};
use splinter_sdk::training_form::{self, TrainingForm, TrainingRequest};
use splinter_sdk::{Config, Jobs};

use crate::document::DocField;
use crate::sanitize::clean_line;

/// The options a training document may hold.
const KEYS: [&str; 16] = [
    "base",
    "method",
    "rank",
    "learning_rate",
    "steps",
    "epochs",
    "precision",
    "max_block",
    "grad_accum",
    "replay",
    "replay_share",
    "eval_every",
    "checkpoint_every",
    "seed",
    "out",
    "dataset",
];

/// The fields of the training form.
pub(super) fn fields() -> Vec<DocField> {
    let field =
        |name: &str, kind: &str, about: &str, yaml: bool| DocField::new(&[name], kind, about, yaml);
    vec![
        field("base", "REF", "the base model (brain:Qwen/Qwen3-4B)", false),
        field(
            "method",
            "lora|full",
            "how it is trained: lora (an adapter) or full (every weight)",
            false,
        ),
        field(
            "dataset",
            "stage",
            "the dataset stage of the run it trains on",
            false,
        ),
        field("rank", "count", "the adapter's rank (lora only)", true),
        field("learning_rate", "number", "the peak learning rate", true),
        field("steps", "count", "the budget in optimiser steps", true),
        field(
            "epochs",
            "number",
            "the budget in passes over the records, in place of steps",
            true,
        ),
        field(
            "precision",
            "format",
            "what the base is held in while an adapter trains (bf16, int8); for full, what each \
             trained parameter is stored as (state=int8,sr=on)",
            false,
        ),
        field("max_block", "tokens", "the longest training row", true),
        field(
            "grad_accum",
            "count",
            "records averaged into one optimiser step",
            true,
        ),
        field(
            "replay",
            "list of stages",
            "dataset stages of the run replayed beside it",
            true,
        ),
        field(
            "replay_share",
            "share",
            "the share of the draws from the replayed datasets",
            true,
        ),
        field(
            "eval_every",
            "count",
            "optimiser steps between evaluations of the monitoring records",
            true,
        ),
        field(
            "checkpoint_every",
            "count",
            "optimiser steps between the saved states an interrupted run continues from",
            true,
        ),
        field("seed", "number", "the training seed", true),
        field(
            "out",
            "path",
            "the new run's directory (RUN-trained when left out)",
            false,
        ),
    ]
}

/// The document a training run over `dataset` starts from: a seed drawn
/// now, shown so the run can be repeated.
pub(super) fn starter(dataset: &str) -> String {
    let seed = splinter_sdk::model::seed::draw().value();
    format!(
        "dataset: {}\nbase: ''\nmethod: lora\nseed: {seed}\n",
        serde_json::to_string(dataset).unwrap_or_default()
    )
}

/// The training request `text` states over the run `run`, or every problem
/// with it.
fn request(run: &str, text: &str) -> Result<TrainingRequest, Vec<String>> {
    let document: Value =
        serde_yaml::from_str(text).map_err(|e| vec![format!("the request does not parse: {e}")])?;
    let map: Mapping = match document {
        Value::Mapping(map) => map,
        _ => return Err(vec!["the request is not a mapping of options".into()]),
    };
    let mut problems: Vec<String> = map
        .keys()
        .map(|k| k.as_str().unwrap_or_default().to_owned())
        .filter(|k| !KEYS.contains(&k.as_str()))
        .map(|k| format!("unknown option {k:?} (the options are {})", KEYS.join(", ")))
        .collect();
    let text_of = |key: &str| match map.get(key) {
        Some(Value::String(s)) => Some(s.trim().to_owned()).filter(|s| !s.is_empty()),
        Some(Value::Null) | None => None,
        Some(other) => Some(serde_json::to_string(other).unwrap_or_default()),
    };
    let mut number = |key: &str| -> Option<f64> {
        match map.get(key) {
            None | Some(Value::Null) => None,
            Some(v) => v.as_f64().or_else(|| {
                problems.push(format!("{key} is not a number"));
                None
            }),
        }
    };
    let count = |n: Option<f64>| n.map(|v| v as u32);
    let rank = count(number("rank"));
    let learning_rate = number("learning_rate").map(|v| v as f32);
    let steps = count(number("steps"));
    let epochs = number("epochs");
    let max_block = count(number("max_block"));
    let grad_accum = count(number("grad_accum"));
    let replay_share = number("replay_share");
    let eval_every = count(number("eval_every"));
    let checkpoint_every = count(number("checkpoint_every"));
    let seed = number("seed").map(|v| v as u64);
    let replay: Vec<String> = match map.get("replay") {
        Some(Value::Sequence(items)) => items
            .iter()
            .filter_map(|i| i.as_str().map(str::to_owned))
            .collect(),
        None | Some(Value::Null) => Vec::new(),
        Some(_) => {
            problems.push("replay is not a list of dataset stages".into());
            Vec::new()
        }
    };
    let Some(seed) = seed else {
        problems.push("seed is missing: the training seed".into());
        return Err(problems);
    };
    if !problems.is_empty() {
        return Err(problems);
    }
    Ok(TrainingRequest {
        run: PathBuf::from(run),
        form: TrainingForm {
            dataset: text_of("dataset").unwrap_or_default(),
            replay,
            replay_share,
            base: text_of("base").unwrap_or_default(),
            method: text_of("method").unwrap_or_else(|| "lora".to_owned()),
            rank,
            learning_rate,
            steps,
            epochs,
            precision: text_of("precision"),
            max_block,
            grad_accum,
            eval_every,
            checkpoint_every,
            seed,
        },
        out: text_of("out").map(PathBuf::from),
    })
}

/// Every problem with the training `text` asks for over the run `run`, or
/// its plan: the fork, what brain checked, the stage it adds.
pub(super) fn check(config: &Config, run: &str, text: &str) -> (Vec<String>, Vec<String>) {
    let planned = request(run, text).and_then(|request| {
        training_form::plan_training(config, &request).map_err(|e| vec![e.to_string()])
    });
    match planned {
        Err(problems) => (problems.iter().map(|p| clean_line(p)).collect(), Vec::new()),
        Ok(planned) => {
            let plan = &planned.plan;
            let root = &config.working_dir;
            let shown = |p: &Path| p.strip_prefix(root).unwrap_or(p).display().to_string();
            let mut preview = vec![
                format!(
                    "forks {} into {}, adding the stage {}",
                    shown(&plan.from),
                    shown(&plan.run),
                    training_form::TRAIN_STAGE
                ),
                format!("brain's action: {}", plan.action),
            ];
            preview.extend(plan.brain.iter().map(|l| format!("brain: {l}")));
            preview.push(format!(
                "it keeps this recipe as {}:",
                shown(&plan.recipe_file)
            ));
            preview.extend(plan.recipe.lines().map(|l| format!("  {l}")));
            (Vec::new(), preview.iter().map(|l| clean_line(l)).collect())
        }
    }
}

/// Starts the training `text` asks for over `run` as a detached fork.
pub(super) fn start(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    run: &str,
    text: &str,
) -> Result<ForkedRun, String> {
    let request = request(run, text).map_err(|p| clean_line(&p.join("; ")))?;
    let planned =
        training_form::plan_training(config, &request).map_err(|e| clean_line(&e.to_string()))?;
    training_form::start_training(config, jobs, controller, &planned)
        .map_err(|e| clean_line(&e.to_string()))
}

#[cfg(test)]
mod tests {
    use splinter_sdk::model::scripted::endpoint::{ScriptedEndpoint, SCRIPTED_KEY};
    use splinter_sdk::model::scripted::jobs::JobScript;
    use splinter_sdk::model::served_train::ArtifactStore;

    use super::*;

    /// A stand-in brain that publishes the contract of its training action
    /// (`GET /v1/capabilities`) and checks a run with `validate_only`, over the
    /// artifact store `store`; `refusal` refuses every check with it.
    fn stand_in_brain(store: &Path, refusal: Option<&str>) -> ScriptedEndpoint {
        let mut script = JobScript::over(store.to_path_buf());
        script.validate_refusal = refusal.map(str::to_owned);
        ScriptedEndpoint::start(vec![])
            .with_training(script)
            .with_capabilities(
                serde_json::json!([{ "model": "brain/train", "action": "train",
                "params": [
                    { "name": "base", "type": "str", "required": true },
                    { "name": "data", "type": "str", "required": true },
                    { "name": "steps", "type": "int", "min": 1.0, "max": 1000.0 },
                    { "name": "rank", "type": "int", "min": 1.0, "max": 256.0 },
                    { "name": "checkpoint_every", "type": "int", "min": 1.0 },
                    { "name": "seed", "type": "int", "min": 0.0 }
                ]}, { "model": "brain/train", "action": "full_train",
                "params": [
                    { "name": "base", "type": "str", "required": true },
                    { "name": "data", "type": "str", "required": true },
                    { "name": "steps", "type": "int", "min": 1.0, "max": 1000.0 },
                    { "name": "train_precision", "type": "str" },
                    { "name": "checkpoint_every", "type": "int", "min": 1.0 },
                    { "name": "seed", "type": "int", "min": 0.0 }
                ]}]),
            )
    }

    fn config_over(project: &Path, brain: &ScriptedEndpoint, store: &Path) -> Config {
        let mut config = Config::from_vars(|_| None, &project.join(".home"));
        config.working_dir = project.to_path_buf();
        config.brain = Some(
            splinter_sdk::model::BrainEndpoints::new(vec![brain.url()], SCRIPTED_KEY)
                .unwrap()
                .with_artifact_store(ArtifactStore::open(store).unwrap()),
        );
        config
    }

    #[test]
    fn a_training_form_is_planned_as_a_fork_held_to_brains_contract_and_checked_by_brain() {
        let dir = tempfile::tempdir().unwrap();
        let project = crate::demo::build(dir.path()).unwrap();
        let store = dir.path().join("artifacts");
        std::fs::create_dir_all(&store).unwrap();
        let brain = stand_in_brain(&store, None);
        let config = config_over(&project.root, &brain, &store);
        let run = crate::demo::RUN;
        let dataset = crate::demo::DATASET_STAGE;

        let (problems, _) = check(&config, run, &starter(dataset));
        assert!(problems[0].contains("base model"), "{problems:?}");
        // seed: a value the form records; nothing draws from it here.
        let good = format!(
            "dataset: {dataset}\nbase: brain:Qwen/Qwen3-4B\nmethod: lora\nrank: 8\nsteps: 20\n\
             checkpoint_every: 5\nseed: 5\n"
        );
        let (problems, preview) = check(&config, run, &good);
        assert_eq!(problems, Vec::<String>::new());
        assert!(
            preview[0].contains("adding the stage trained"),
            "{preview:?}"
        );
        assert!(
            preview.iter().any(|l| l.contains("takes every setting")),
            "{preview:?}"
        );
        // brain's answer for the run as it would be sent: its plan and the dataset as read.
        assert!(
            preview
                .iter()
                .any(|l| l.contains("checked the run as it would be sent")
                    && l.contains("bytes a card")),
            "{preview:?}"
        );
        assert!(
            preview
                .iter()
                .any(|l| l.contains("brain read train:") && l.contains("records")),
            "{preview:?}"
        );
        assert!(
            preview.iter().any(|l| l.contains("uses: model.train")),
            "{preview:?}"
        );
        let asked = brain.jobs().created();
        let asked = asked.last().unwrap();
        assert_eq!(
            (
                asked["validate_only"].as_bool(),
                asked["checkpoint_every"].as_u64()
            ),
            (Some(true), Some(5)),
            "{asked}"
        );
        assert_eq!(brain.jobs().trained(), 0, "a check trains nothing");

        // Out of brain's range: refused in brain's words.
        let (problems, _) = check(&config, run, &good.replace("steps: 20", "steps: 5000"));
        assert!(
            problems[0].contains("brain/train train steps: 5000 is not between 1 and 1000"),
            "{problems:?}"
        );
        // A setting brain's action does not take at all.
        let (problems, _) = check(
            &config,
            run,
            &good.replace("rank: 8", "rank: 8\nlearning_rate: 0.001"),
        );
        assert!(problems[0].contains("takes no param lr"), "{problems:?}");
        // A dataset the run does not hold, and an unknown option.
        let (problems, _) = check(&config, run, &good.replace(dataset, "nothing"));
        assert!(problems[0].contains("no stage nothing"), "{problems:?}");
        let (problems, _) = check(&config, run, &format!("{good}colour: red\n"));
        assert!(problems[0].contains("unknown option"), "{problems:?}");
    }

    #[test]
    fn a_full_fine_tune_is_checked_by_brain_as_its_full_train_run_and_refuses_a_rank() {
        let dir = tempfile::tempdir().unwrap();
        let project = crate::demo::build(dir.path()).unwrap();
        let store = dir.path().join("artifacts");
        std::fs::create_dir_all(&store).unwrap();
        let brain = stand_in_brain(&store, None);
        let config = config_over(&project.root, &brain, &store);
        // seed: a value the form records; nothing draws from it here.
        let good = format!(
            "dataset: {}\nbase: brain:Qwen/Qwen3-4B\nmethod: full\nsteps: 20\n\
             checkpoint_every: 5\nseed: 5\n",
            crate::demo::DATASET_STAGE
        );
        let (problems, preview) = check(&config, crate::demo::RUN, &good);
        assert_eq!(problems, Vec::<String>::new());
        assert!(
            preview.iter().any(|l| l == "brain's action: full_train"),
            "{preview:?}"
        );
        assert!(
            preview
                .iter()
                .any(|l| l.contains("as it would be sent: full_sft of")),
            "{preview:?}"
        );
        assert!(
            preview.iter().any(|l| l.contains("method: full")),
            "{preview:?}"
        );
        let asked = brain.jobs().created();
        let asked = asked.last().unwrap();
        assert_eq!(
            (
                asked["validate_only"].as_bool(),
                asked["install_as"].as_str()
            ),
            (Some(true), Some(training_form::TRAIN_STAGE)),
            "{asked}"
        );
        assert_eq!(brain.jobs().trained(), 0, "a check trains nothing");

        let (problems, _) = check(
            &config,
            crate::demo::RUN,
            &good.replace("steps: 20", "rank: 8\nsteps: 20"),
        );
        assert!(
            problems[0].contains("full_train takes no param rank"),
            "{problems:?}"
        );
    }

    #[test]
    fn a_record_brain_would_refuse_is_shown_by_its_dataset_and_line() {
        let dir = tempfile::tempdir().unwrap();
        let project = crate::demo::build(dir.path()).unwrap();
        let store = dir.path().join("artifacts");
        std::fs::create_dir_all(&store).unwrap();
        let brain = stand_in_brain(
            &store,
            Some("train: data.train: line 2: the chat template renders no turn"),
        );
        let config = config_over(&project.root, &brain, &store);
        // seed: a value the form records; nothing draws from it here.
        let good = format!(
            "dataset: {}\nbase: brain:Qwen/Qwen3-4B\nmethod: lora\nrank: 8\nsteps: 20\nseed: 5\n",
            crate::demo::DATASET_STAGE
        );
        let (problems, preview) = check(&config, crate::demo::RUN, &good);
        assert!(preview.is_empty(), "{preview:?}");
        assert!(
            problems[0].contains("brain refused the run")
                && problems[0].contains("data.train: line 2"),
            "{problems:?}"
        );
    }
}
