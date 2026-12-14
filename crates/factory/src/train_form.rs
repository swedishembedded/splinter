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
//! against the contract brain publishes before anything is sent.

use serde_json::{json, Map, Value};
use serde_yaml::Value as Yaml;

/// The stage the form adds to the run's recipe.
pub const TRAIN_STAGE: &str = "trained";

/// The model role the added stage trains from.
pub const BASE_ROLE: &str = "trained-base";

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
    /// The method: `lora` or `full`.
    pub method: String,
    /// The adapter's rank.
    pub rank: Option<u32>,
    /// The peak learning rate.
    pub learning_rate: Option<f32>,
    /// The budget in optimiser steps.
    pub steps: Option<u32>,
    /// The budget in passes over the records, in place of steps.
    pub epochs: Option<f64>,
    /// What the base is held in while it trains (`bf16`, `int8`, ...).
    pub precision: Option<String>,
    /// The longest training row, in tokens.
    pub max_block: Option<u32>,
    /// Records averaged into one optimiser step.
    pub grad_accum: Option<u32>,
    /// Optimiser steps between evaluations of the monitoring records.
    pub eval_every: Option<u32>,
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
        put("base_precision", self.precision.clone().map(Value::from));
        put("eval_every", self.eval_every.map(Value::from));
        params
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

    /// The action of brain's `brain/train` the method runs.
    #[must_use]
    pub fn brain_action(&self) -> &'static str {
        if self.method == "full" {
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
        put(
            "rank",
            self.rank.filter(|_| self.method != "full").map(Value::from),
        );
        put("lr", self.learning_rate.map(|v| json!(v)));
        put("grad_accum", self.grad_accum.map(Value::from));
        put("max_block", self.max_block.map(Value::from));
        put("base_format", self.precision.clone().map(Value::from));
        put("eval_every", self.eval_every.map(Value::from));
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
