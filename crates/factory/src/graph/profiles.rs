// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose agent settings are
// stated once and used everywhere, for its clients. If your team needs
// expertise in reproducible agent evaluation and training, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Agent profiles: how an agent works (its runtime, arguments, files, system
//! prompt, budget), stated once under `agents:` and taken by every stage that
//! names it (`with: { profile: NAME }`). A profile's settings join the
//! stage's own; a setting given by both is refused rather than one silently
//! winning. A profile names no model: the model is what a stage varies (the
//! candidate against its baseline), so it stays on the stage. A workflow
//! declares the profiles it needs as `~`; its caller binds each to one of its
//! own (`with: { agents: { NAME: OUTER } }`), by default the one of the same
//! name.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Compiler, Scope};

/// The key a stage names its profile by.
const PROFILE: &str = "profile";
/// The key no profile may set.
const MODEL: &str = "model";

/// The settings of a top-level recipe's profiles.
pub(super) fn top_level(
    declared: &BTreeMap<String, Option<Value>>,
    problems: &mut Vec<String>,
) -> BTreeMap<String, Value> {
    let mut agents = BTreeMap::new();
    for (name, settings) in declared {
        match settings {
            Some(Value::Object(map)) => {
                if map.contains_key(MODEL) {
                    problems.push(format!(
                        "profile {name} names a model; a stage names its model, a profile how the agent works"
                    ));
                }
                if map.contains_key(PROFILE) {
                    problems.push(format!("profile {name} names another profile"));
                }
                agents.insert(name.clone(), Value::Object(map.clone()));
            }
            Some(_) => problems.push(format!("profile {name} is not a mapping of settings")),
            None => problems.push(format!(
                "profile {name} has no settings: only a workflow's caller binds a profile left `~`"
            )),
        }
    }
    agents
}

impl Compiler<'_> {
    /// `params` with the settings of the profile it names, if any, in place
    /// of its `profile` key.
    pub(super) fn with_profile(&mut self, id: &str, params: Value, scope: &Scope<'_>) -> Value {
        let Value::Object(mut map) = params else {
            return params;
        };
        let Some(named) = map.remove(PROFILE) else {
            return Value::Object(map);
        };
        let Some(name) = named.as_str() else {
            self.problems.push(format!(
                "stage {id}: `profile` names an agent profile, not {named}"
            ));
            return Value::Object(map);
        };
        let Some(Value::Object(settings)) = scope.agents.get(name) else {
            self.problems
                .push(format!("stage {id}: no agent profile {name}"));
            return Value::Object(map);
        };
        for (key, value) in settings {
            if map.contains_key(key) {
                self.problems.push(format!(
                    "stage {id}: {key} is given by profile {name} and by the stage"
                ));
                continue;
            }
            map.insert(key.clone(), value.clone());
        }
        Value::Object(map)
    }

    /// A workflow's `declared` profiles, each bound to its caller's profile
    /// named in `bound` (by default the one of the same name).
    pub(super) fn bind_profiles(
        &mut self,
        id: &str,
        declared: &BTreeMap<String, Option<Value>>,
        bound: Option<&Value>,
        scope: &Scope<'_>,
    ) -> BTreeMap<String, Value> {
        let empty = serde_json::Map::new();
        let bound = match bound {
            None => &empty,
            Some(Value::Object(map)) => map,
            Some(_) => {
                self.problems.push(format!(
                    "stage {id}: `agents:` maps the workflow's profiles to the recipe's"
                ));
                &empty
            }
        };
        for name in bound.keys() {
            if !declared.contains_key(name) {
                self.problems.push(format!(
                    "stage {id}: the workflow has no agent profile {name}"
                ));
            }
        }
        let mut agents = BTreeMap::new();
        for name in declared.keys() {
            let outer = bound.get(name).and_then(Value::as_str).unwrap_or(name);
            match scope.agents.get(outer) {
                Some(settings) => {
                    agents.insert(name.clone(), settings.clone());
                }
                None => self.problems.push(format!(
                    "stage {id}: profile {name} is bound to {outer}, which is not in the recipe's `agents:`"
                )),
            }
        }
        agents
    }
}
