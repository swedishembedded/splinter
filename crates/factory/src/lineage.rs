// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continual-learning loops that keep improving
// a model until the evidence says to stop, for its clients. If your team needs
// expertise in training successive model generations, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Lineages (`splinter.lineage/v1`): a loop of generations with no fixed
//! end, written once.
//!
//! ```yaml
//! schema: splinter.lineage/v1
//! name: vim-loop
//! recipe: recipes/loop.yaml          # the generations so far
//! from:
//!   generation: 3
//!   release: release-g3              # the champion of the next generation
//!   replay: [$stages.arm.dataset, $stages.g2.dataset, $stages.g3.dataset]
//!   held_out: [$stages.arm.held_out, $stages.g2.held_out, $stages.g3.held_out]
//! generation:
//!   workflow: std:learning.generation@1
//!   inputs: { sections: $stages.sections.sections, exams: $stages.exams.tasks }
//!   models: { teacher: author }
//!   params: { ... }                  # the same in every generation
//!   seeds: { champion_seed: 41, teacher_seed: 42 }   # the next generation's
//!   seed_step: 10                     # what each grows by per generation
//!   retention: { plan: eval/unseen.yaml, profile: student }
//!   promotion: { requires: [target, retention] }
//! stop: { generations: 10, unpromoted: 2, hours: 500 }
//! ```
//!
//! Generation `n` after `from` is the recipe with, for each generation up to
//! it: the workflow as stage `gN` (its champion role `champion-gN` the
//! release of the generation before, `champion:.#STAGE`; its `replay` every
//! earlier generation's dataset; each seed `seeds` plus `seed_step` times the
//! generations since `from`), a retention evaluation of its candidate on
//! every earlier generation's held-out tasks (`forget-gN-K`) and a release
//! `release-gN` over its held-out measurement and those. Its text is an
//! ordinary recipe, kept in its run, so every generation resumes, forks and
//! reports like any recipe; the controller runs each as a fork of the one
//! before and stops when `stop` says.

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::recipe::RecipeError;

/// The schema every lineage names.
pub const LINEAGE_SCHEMA: &str = "splinter.lineage/v1";

/// A lineage as written.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    /// Always [`LINEAGE_SCHEMA`].
    pub schema: String,
    /// Its name.
    pub name: String,
    /// The recipe of the generations so far, relative to the repository.
    pub recipe: String,
    /// Where the recipe leaves the lineage.
    pub from: From,
    /// How each further generation is added.
    pub generation: Generation,
    /// When the lineage stops.
    #[serde(default)]
    pub stop: Stop,
}

/// Where the recipe leaves the lineage.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct From {
    /// The number of the recipe's last generation.
    pub generation: u32,
    /// Its release stage: the champion of the next generation.
    pub release: String,
    /// Every dataset so far, replayed by the next generation.
    pub replay: Vec<String>,
    /// Every generation's held-out tasks so far, on which a later candidate
    /// must not regress.
    pub held_out: Vec<String>,
}

/// How each further generation is added.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Generation {
    /// The workflow instantiated per generation: its inputs include
    /// `replay`, its roles `champion`, its outputs `dataset`, `model`,
    /// `held_out` and `unseen` (the evaluation on its held-out tasks).
    pub workflow: String,
    /// Its other inputs, bound the same in every generation.
    #[serde(default)]
    pub inputs: Map<String, Value>,
    /// Its other roles, bound the same in every generation.
    #[serde(default)]
    pub models: Map<String, Value>,
    /// Its profiles, bound the same in every generation.
    #[serde(default)]
    pub agents: Map<String, Value>,
    /// Its parameters, the same in every generation.
    #[serde(default)]
    pub params: Map<String, Value>,
    /// Its seeds, each the value for the first generation after `from`.
    #[serde(default)]
    pub seeds: Map<String, Value>,
    /// What each seed grows by per generation, stated like every seed.
    #[serde(default)]
    pub seed_step: Option<u64>,
    /// The retention evaluation on every earlier generation's held-out tasks.
    pub retention: Retention,
    /// The release of each generation.
    #[serde(default)]
    pub promotion: Map<String, Value>,
}

/// The retention evaluation every generation adds per earlier generation.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retention {
    /// The evaluation plan.
    pub plan: String,
    /// The agent profile both arms run under.
    pub profile: String,
}

/// When a lineage stops.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Stop {
    /// The most generations added.
    #[serde(default)]
    pub generations: Option<u32>,
    /// Stop once this many generations in a row promoted nothing.
    #[serde(default)]
    pub unpromoted: Option<u32>,
    /// Stop once the generations run have taken this many hours, as the
    /// controller measured running them (a generation under way finishes).
    #[serde(default)]
    pub hours: Option<f64>,
}

impl Lineage {
    /// `text` as a lineage.
    ///
    /// # Errors
    /// Not a lineage, not its shape, or a stop rule that never stops.
    pub fn parse(text: &str) -> Result<Self, RecipeError> {
        let lineage: Self =
            serde_yaml::from_str(text).map_err(|e| RecipeError(vec![e.to_string()]))?;
        let mut problems = Vec::new();
        if lineage.schema != LINEAGE_SCHEMA {
            problems.push(format!(
                "this is a {} file, not a lineage ({LINEAGE_SCHEMA})",
                lineage.schema
            ));
        }
        if lineage.stop.generations.is_none()
            && lineage.stop.unpromoted.is_none()
            && lineage.stop.hours.is_none()
        {
            problems.push(
                "stop names none of `generations`, `unpromoted` and `hours`: the lineage would never stop"
                    .into(),
            );
        }
        if lineage
            .stop
            .hours
            .is_some_and(|h| !(h > 0.0 && h.is_finite()))
        {
            problems.push("stop.hours is a positive number of hours".into());
        }
        if lineage.stop.generations == Some(0) || lineage.stop.unpromoted == Some(0) {
            problems.push("a stop rule of 0 stops before anything runs".into());
        }
        if !lineage.generation.seeds.is_empty() && lineage.generation.seed_step.is_none() {
            problems.push(
                "generation.seeds needs seed_step: what each seed grows by per generation".into(),
            );
        }
        for (name, value) in &lineage.generation.seeds {
            if !value.is_u64() {
                problems.push(format!("seed {name} is not a whole number"));
            }
            if lineage.generation.params.contains_key(name) {
                problems.push(format!("{name} is both a seed and a parameter"));
            }
        }
        if lineage.generation.inputs.contains_key("replay") {
            problems.push(
                "generation.inputs.replay is the lineage's to bind (every earlier dataset)".into(),
            );
        }
        if lineage.generation.models.contains_key("champion") {
            problems.push(
                "generation.models.champion is the lineage's to bind (the release before)".into(),
            );
        }
        if problems.is_empty() {
            Ok(lineage)
        } else {
            Err(RecipeError(problems))
        }
    }

    /// The number of the `added`-th generation after `from` (1 is the first).
    #[must_use]
    pub fn number(&self, added: u32) -> u32 {
        self.from.generation + added
    }

    /// The recipe `base` (the text of [`Self::recipe`]) extended by `added`
    /// generations.
    ///
    /// # Errors
    /// The base is not a recipe.
    pub fn extended(&self, base: &str, added: u32) -> Result<String, RecipeError> {
        let mut recipe: Value =
            serde_yaml::from_str(base).map_err(|e| RecipeError(vec![e.to_string()]))?;
        let name = recipe["name"].as_str().unwrap_or(&self.name).to_owned();
        recipe["name"] = json!(format!("{name}-g{}", self.number(added)));
        let (mut replay, mut held_out) = (self.from.replay.clone(), self.from.held_out.clone());
        let mut previous = self.from.release.clone();
        let mut models = recipe["models"].as_object().cloned().unwrap_or_default();
        let mut stages = recipe["stages"].as_array().cloned().unwrap_or_default();
        for k in 1..=added {
            let n = self.number(k);
            let (id, champion) = (format!("g{n}"), format!("champion-g{n}"));
            models.insert(champion.clone(), json!(format!("champion:.#{previous}")));
            stages.push(self.generation_stage(&id, &champion, &replay, k));
            let mut evaluations = vec![json!(format!("$stages.{id}.unseen"))];
            for (earlier, tasks) in held_out.iter().enumerate() {
                let forget = format!("forget-g{n}-{}", earlier + 1);
                stages.push(json!({
                    "id": forget, "uses": "evaluation",
                    "inputs": { "candidate": format!("$stages.{id}.model"), "tasks": tasks },
                    "with": { "profile": self.generation.retention.profile, "plan": self.generation.retention.plan,
                              "baseline": champion, "purpose": "retention" },
                }));
                evaluations.push(json!(format!("$stages.{forget}.evaluation")));
            }
            let release = format!("release-g{n}");
            let mut with = Map::from_iter([("promote".to_owned(), json!(true))]);
            with.extend(self.generation.promotion.clone());
            stages.push(json!({
                "id": release, "uses": "promotion",
                "inputs": { "evaluations": evaluations }, "with": with,
            }));
            replay.push(format!("$stages.{id}.dataset"));
            held_out.push(format!("$stages.{id}.held_out"));
            previous = release;
        }
        recipe["models"] = Value::Object(models);
        recipe["stages"] = Value::Array(stages);
        recipe["outputs"] = json!({ "release": format!("$stages.{previous}.release") });
        let body = serde_yaml::to_string(&recipe).map_err(|e| RecipeError(vec![e.to_string()]))?;
        Ok(format!(
            "# Generated by `splinter lineage` from {}: {} with {added} more generation(s).\n{body}",
            self.name, self.recipe
        ))
    }

    /// The `k`-th added generation's workflow stage.
    fn generation_stage(&self, id: &str, champion: &str, replay: &[String], k: u32) -> Value {
        let mut inputs = self.generation.inputs.clone();
        inputs.insert("replay".into(), json!(replay));
        let mut models = self.generation.models.clone();
        models.insert("champion".into(), json!(champion));
        let mut params = self.generation.params.clone();
        for (name, base) in &self.generation.seeds {
            let step = self.generation.seed_step.unwrap_or_default();
            let seed = base.as_u64().unwrap_or_default() + step * u64::from(k.saturating_sub(1));
            params.insert(name.clone(), json!(seed));
        }
        let mut with = Map::from_iter([
            ("recipe".to_owned(), json!(self.generation.workflow)),
            ("models".to_owned(), Value::Object(models)),
            ("params".to_owned(), Value::Object(params)),
        ]);
        if !self.generation.agents.is_empty() {
            with.insert(
                "agents".into(),
                Value::Object(self.generation.agents.clone()),
            );
        }
        json!({ "id": id, "uses": "recipe", "inputs": inputs, "with": with })
    }

    /// Run generation after generation until the lineage stops: `run` is
    /// given each added generation's number and recipe text and says whether
    /// its release promoted a candidate and how many seconds running it took.
    /// Returns what each promoted.
    ///
    /// # Errors
    /// The base is not a recipe, or `run` failed (the generations it ran
    /// stay committed, and a new call resumes them).
    pub fn drive(
        &self,
        base: &str,
        mut run: impl FnMut(u32, &str) -> Result<(bool, f64), String>,
    ) -> Result<Vec<bool>, String> {
        let (mut promoted, mut seconds) = (Vec::new(), 0.0);
        for added in 1.. {
            let text = self.extended(base, added).map_err(|e| e.to_string())?;
            let (released, took) = run(self.number(added), &text)?;
            promoted.push(released);
            seconds += took;
            if self.stops(added, &promoted, seconds) {
                break;
            }
        }
        Ok(promoted)
    }

    /// Whether the lineage stops after `added` generations whose releases
    /// promoted as `promoted` says, in order, and that took `seconds` in all.
    #[must_use]
    pub fn stops(&self, added: u32, promoted: &[bool], seconds: f64) -> bool {
        if self.stop.generations.is_some_and(|most| added >= most) {
            return true;
        }
        if self
            .stop
            .hours
            .is_some_and(|hours| seconds >= hours * 3600.0)
        {
            return true;
        }
        self.stop.unpromoted.is_some_and(|k| {
            let k = k as usize;
            promoted.len() >= k && promoted[promoted.len() - k..].iter().all(|p| !p)
        })
    }
}
