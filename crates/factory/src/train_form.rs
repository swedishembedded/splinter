// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning runs configured from a form and
// checked against the training service before they start, for their clients.
// If your team needs expertise in operating fine-tuning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A training configuration as a form states it, over `model.train`: the
//! dataset stage of a run it trains on (and the dataset stages it replays),
//! the base, the method and the trainer's settings. It becomes a fork of that
//! run: the run's recipe with one more `model.train` stage over the dataset,
//! so everything the run computed is reused and only the training runs
//! ([`TrainingForm::forked_recipe`]). [`TrainingForm::brain_params`] are the
//! same settings as brain's `brain/train` action names them, for a check
//! against the contract brain publishes before anything is sent;
//! [`TrainingForm::validate`] asks the trainer about the very request the
//! added stage would send, over the run's dataset, before it is queued.

use std::path::Path;

use serde_json::{json, Map, Value};
use serde_yaml::Value as Yaml;

use crate::budget::Draws;
use crate::recipe::ModelRef;
use crate::training::{TrainCheck, TrainRequest, Trainer};
use crate::view::{dataset_of, records_in};

/// The stage the form adds to the run's recipe.
pub const TRAIN_STAGE: &str = "trained";

/// The model role the added stage trains from.
pub const BASE_ROLE: &str = "trained-base";

/// The records a form's training is checked over: a dataset's files, as
/// its stage wrote them.
#[derive(Clone, Copy, Debug)]
pub struct Records<'a> {
    /// The training records.
    pub train: &'a Path,
    /// The validation records (may be empty).
    pub validation: &'a Path,
    /// The dataset's objective (`sft`, `preference`, ...).
    pub objective: &'a str,
    /// Whether the records keep reasoning.
    pub thinking: bool,
}

/// A training configuration.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingForm {
    /// The dataset stage of the run it trains on.
    pub dataset: String,
    /// The dataset stages of the run whose records are replayed beside it.
    pub replay: Vec<String>,
    /// The share of the draws that come from the replayed datasets.
    pub replay_share: Option<f64>,
    /// The base model's reference (`brain:Qwen/Qwen3-4B`).
    pub base: String,
    /// The method: `lora` (an adapter) or `full` (every weight).
    pub method: String,
    /// The adapter's rank; a full fine-tune has none, and refuses one.
    pub rank: Option<u32>,
    /// The peak learning rate.
    pub learning_rate: Option<f32>,
    /// The budget in optimiser steps.
    pub steps: Option<u32>,
    /// The budget in passes over the records, in place of steps.
    pub epochs: Option<f64>,
    /// What the base is held in while an adapter trains (`bf16`, `int8`,
    /// ...); for a full fine-tune, what each trained parameter is stored as
    /// (`state=int8,sr=on`).
    pub precision: Option<String>,
    /// The longest training row, in tokens.
    pub max_block: Option<u32>,
    /// Records averaged into one optimiser step.
    pub grad_accum: Option<u32>,
    /// Optimiser steps between evaluations of the monitoring records.
    pub eval_every: Option<u32>,
    /// Optimiser steps between the saved states an interrupted run
    /// continues from; brain's interval when not given.
    pub checkpoint_every: Option<u32>,
    /// The training seed.
    pub seed: u64,
}

impl TrainingForm {
    /// The trainer's own settings, as a recipe's `model.train` stage takes
    /// them in `params`.
    fn trainer_params(&self) -> Map<String, Value> {
        let mut params = Map::new();
        let mut put = |name: &str, value: Option<Value>| {
            if let Some(value) = value {
                params.insert(name.to_owned(), value);
            }
        };
        put("steps", self.steps.map(Value::from));
        put("epochs", self.epochs.map(Value::from));
        put("rank", self.rank.map(Value::from));
        put("learning_rate", self.learning_rate.map(|v| json!(v)));
        put("grad_accum", self.grad_accum.map(Value::from));
        put("max_block", self.max_block.map(Value::from));
        put(
            self.precision_param(),
            self.precision.clone().map(Value::from),
        );
        put("eval_every", self.eval_every.map(Value::from));
        put("checkpoint_every", self.checkpoint_every.map(Value::from));
        params
    }

    /// Whether the form trains every weight rather than an adapter.
    fn is_full(&self) -> bool {
        self.method == crate::training::FULL
    }

    /// The trainer's parameter the form's precision is: what the frozen base
    /// is held in under an adapter, what each trained parameter is stored as
    /// in a full fine-tune.
    fn precision_param(&self) -> &'static str {
        if self.is_full() {
            "train_precision"
        } else {
            "base_precision"
        }
    }

    /// The form's training as its added stage would send it, over the
    /// dataset stage of the run in `run` (and the stages it replays), asked of
    /// `trainer` before anything is queued: the same files, objective,
    /// reasoning mode and settings (an epoch budget resolved into steps over
    /// the records, as the stage resolves it).
    ///
    /// # Errors
    /// A dataset stage is not a committed dataset of the run, the base is not
    /// a model reference, the budget cannot be resolved, or the trainer
    /// refuses the request (in its words).
    pub fn validate(&self, trainer: &dyn Trainer, run: &Path) -> Result<TrainCheck, String> {
        let dataset_at = |stage: &str| {
            let view = run.join(stage);
            dataset_of(&view)
                .map(|dataset| (view, dataset))
                .map_err(|e| format!("{stage} is not a committed dataset of the run: {e}"))
        };
        let (view, dataset) = dataset_at(&self.dataset)?;
        let train = view.join(&dataset.train.path);
        let (mut replay, mut replay_records) = (Vec::new(), 0);
        for stage in &self.replay {
            let (at, replayed) = dataset_at(stage)?;
            let records = at.join(replayed.train.path);
            let count = records_in(&records).map_err(|e| e.to_string())?;
            replay_records += count;
            // A dataset without a record rehearses nothing, as in the stage.
            if count > 0 {
                replay.push(records);
            }
        }
        self.ask(
            trainer,
            &Records {
                train: &train,
                validation: &view.join(&dataset.validation.path),
                objective: &dataset.objective,
                thinking: dataset.thinking,
            },
            &replay,
            replay_records,
        )
    }

    /// The form's training over the records `records` alone (no replay),
    /// asked of `trainer` before anything is queued, as [`Self::validate`]
    /// asks it over a run's dataset.
    ///
    /// # Errors
    /// As [`Self::validate`].
    pub fn validate_records(
        &self,
        trainer: &dyn Trainer,
        records: &Records<'_>,
    ) -> Result<TrainCheck, String> {
        self.ask(trainer, records, &[], 0)
    }

    /// The request the added stage would send over `records`, rehearsing
    /// `replay` (of `replay_records` records in all), asked of `trainer`.
    fn ask(
        &self,
        trainer: &dyn Trainer,
        records: &Records<'_>,
        replay: &[std::path::PathBuf],
        replay_records: u64,
    ) -> Result<TrainCheck, String> {
        let share = self.replay_share.filter(|_| replay_records > 0);
        let draws = Draws {
            dataset: records_in(records.train).map_err(|e| e.to_string())?,
            replay: replay_records,
            replay_share: share,
        };
        let (params, _) =
            crate::budget::resolve(&Value::Object(self.trainer_params()), draws, |p| {
                trainer
                    .records_per_step(&self.method, p)
                    .map_err(|e| e.to_string())
            })?;
        let base: ModelRef = self
            .base
            .parse()
            .map_err(|e| format!("the base {}: {e}", self.base))?;
        let scratch = tempfile::tempdir().map_err(|e| format!("a directory for the check: {e}"))?;
        trainer
            .validate(&TrainRequest {
                base: &base,
                method: &self.method,
                params: &params,
                objective: records.objective,
                train: records.train,
                validation: records.validation,
                replay,
                replay_share: share.map(|s| s as f32),
                seed: self.seed,
                thinking: records.thinking,
                resume_key: TRAIN_STAGE,
                out: scratch.path(),
                start: None,
            })
            .map_err(|e| e.to_string())
    }

    /// The recipe `recipe` (the run's own) with the form's `model.train`
    /// stage added, and the base as the model role [`BASE_ROLE`].
    ///
    /// # Errors
    /// The recipe does not parse, has no stages, holds a stage of the added
    /// one's id already, or does not hold the dataset stage.
    pub fn forked_recipe(&self, recipe: &str) -> Result<String, String> {
        let mut doc: Yaml =
            serde_yaml::from_str(recipe).map_err(|e| format!("the run's recipe: {e}"))?;
        let map = doc
            .as_mapping_mut()
            .ok_or("the run's recipe is not a mapping")?;
        let stages = map
            .get_mut("stages")
            .and_then(Yaml::as_sequence_mut)
            .ok_or("the run's recipe has no stages")?;
        let ids: Vec<String> = stages
            .iter()
            .filter_map(|s| s.get("id").and_then(Yaml::as_str).map(str::to_owned))
            .collect();
        for wanted in std::iter::once(&self.dataset).chain(&self.replay) {
            if !ids.contains(wanted) {
                return Err(format!(
                    "the run has no stage {wanted}; its stages are {}",
                    ids.join(", ")
                ));
            }
        }
        if ids.iter().any(|id| id == TRAIN_STAGE) {
            return Err(format!(
                "the run has a stage {TRAIN_STAGE} already: fork the run it trained in instead"
            ));
        }
        let mut inputs = json!({ "dataset": format!("$stages.{}.dataset", self.dataset) });
        if !self.replay.is_empty() {
            inputs["replay"] = self
                .replay
                .iter()
                .map(|r| Value::from(format!("$stages.{r}.dataset")))
                .collect();
        }
        let mut with = json!({
            "base": BASE_ROLE, "method": self.method,
            "params": Value::Object(self.trainer_params()), "seed": self.seed,
        });
        if let Some(share) = self.replay_share {
            with["replay_share"] = json!(share);
        }
        let stage =
            json!({ "id": TRAIN_STAGE, "uses": "model.train", "inputs": inputs, "with": with });
        stages.push(serde_yaml::to_value(stage).map_err(|e| e.to_string())?);
        let models = map
            .entry(Yaml::from("models"))
            .or_insert_with(|| Yaml::Mapping(serde_yaml::Mapping::new()));
        let models = models
            .as_mapping_mut()
            .ok_or("the run's recipe has models that are not a mapping")?;
        models.insert(Yaml::from(BASE_ROLE), Yaml::from(self.base.clone()));
        serde_yaml::to_string(&doc).map_err(|e| e.to_string())
    }

    /// A recipe of its own, named `name`, that imports the chat records in
    /// the project directory `records` (its `train.jsonl` and
    /// `validation.jsonl`) as the stage `import` and trains the form's base
    /// on them: a `dataset.import`, then the stage [`Self::forked_recipe`]
    /// adds. What a dataset made outside a run trains with, without a recipe
    /// written by hand. `terms` is what the records' maker states about
    /// their terms (`dataset.import`'s `usage_policy`).
    ///
    /// # Errors
    /// The base is not a model reference.
    pub fn imported_recipe(
        &self,
        name: &str,
        import: &str,
        records: &Path,
        terms: Option<splinter_core::terms::UsagePolicy>,
    ) -> Result<String, String> {
        use crate::task_run::{map, value, yaml};
        let base: ModelRef = self.base.parse()?;
        let stage = map(vec![
            ("id", value(import)),
            ("uses", value("dataset.import")),
            ("inputs", map(vec![("records", value("$inputs.records"))])),
            ("with", {
                let mut with = vec![("target", value(BASE_ROLE))];
                with.extend(terms.map(|t| ("usage_policy", value(t.as_str()))));
                map(with)
            }),
        ]);
        let files = map(vec![
            ("kind", value("files")),
            ("path", value(records.to_string_lossy())),
        ]);
        let text = yaml(&map(vec![
            ("schema", value("splinter.recipe/v2")),
            ("name", value(name)),
            ("inputs", map(vec![("records", files)])),
            ("models", map(vec![(BASE_ROLE, value(base.to_string()))])),
            ("stages", Yaml::Sequence(vec![stage])),
        ]));
        Self {
            dataset: import.to_owned(),
            replay: Vec::new(),
            replay_share: None,
            ..self.clone()
        }
        .forked_recipe(&text)
    }

    /// The action of brain's `brain/train` the method runs.
    #[must_use]
    pub fn brain_action(&self) -> &'static str {
        if self.is_full() {
            "full_train"
        } else {
            "train"
        }
    }

    /// The form's settings as brain's training action names them; the
    /// datasets (`data`) are named by digest when the job is sent, and a
    /// budget in epochs becomes steps over the records then.
    #[must_use]
    pub fn brain_params(&self) -> Map<String, Value> {
        let mut params = Map::new();
        let model = self
            .base
            .split_once(':')
            .map_or(self.base.as_str(), |(_, m)| m);
        params.insert("base".into(), model.into());
        let mut put = |name: &str, value: Option<Value>| {
            if let Some(value) = value {
                params.insert(name.to_owned(), value);
            }
        };
        put("steps", self.steps.map(Value::from));
        put("rank", self.rank.map(Value::from));
        put("lr", self.learning_rate.map(|v| json!(v)));
        put("grad_accum", self.grad_accum.map(Value::from));
        put("max_block", self.max_block.map(Value::from));
        put(
            if self.is_full() {
                "train_precision"
            } else {
                "base_format"
            },
            self.precision.clone().map(Value::from),
        );
        put("eval_every", self.eval_every.map(Value::from));
        put("checkpoint_every", self.checkpoint_every.map(Value::from));
        put("replay_share", self.replay_share.map(Value::from));
        put("seed", Some(self.seed.into()));
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECIPE: &str =
        "schema: splinter.recipe/v2\nname: x\nmodels: { student: \"brain:a/b\" }\n\
        stages:\n  - { id: sft, uses: dataset.project }\n";

    #[test]
    fn the_form_adds_one_training_stage_to_the_runs_recipe() {
        let form = TrainingForm {
            dataset: "sft".into(),
            base: "brain:Qwen/Qwen3-4B".into(),
            method: "lora".into(),
            rank: Some(8),
            steps: Some(50),
            // seed: a value the recipe records; nothing draws from it here.
            seed: 4,
            ..TrainingForm::default()
        };
        let forked = form.forked_recipe(RECIPE).unwrap();
        assert!(forked.contains("id: trained") && forked.contains("$stages.sft.dataset"));
        assert!(
            forked.contains("trained-base: brain:Qwen/Qwen3-4B"),
            "{forked}"
        );
        assert!(form.forked_recipe(&forked).unwrap_err().contains("already"));
        let missing = TrainingForm {
            dataset: "nope".into(),
            ..form.clone()
        };
        assert!(missing
            .forked_recipe(RECIPE)
            .unwrap_err()
            .contains("no stage nope"));
        let params = form.brain_params();
        assert_eq!(params["base"], "Qwen/Qwen3-4B");
        assert_eq!(
            (params["rank"].as_u64(), params["steps"].as_u64()),
            (Some(8), Some(50))
        );
        assert_eq!(form.brain_action(), "train");
    }
}
