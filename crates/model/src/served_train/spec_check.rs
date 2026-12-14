// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training requests checked against the
// service that will run them before any card is claimed, for its clients. If
// your team needs expertise in operating fine-tuning services, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A training request held to the contract brain publishes for it, before it
//! is sent: the action's params as `GET /v1/capabilities` lists them (each
//! param's name, type, the values an enum takes, its range, whether it is
//! required). A param the action does not take, a value outside its range or
//! its values, a value of another type and a required param left out are
//! each named with what brain says the param is. Nothing is decided here
//! that brain does not publish.

use serde_json::{Map, Value};

use crate::endpoint::BrainEndpoints;
use crate::error::PolicyError;

/// The params the action `action` of `model` takes, as a capability listing
/// (`{"data": [{"model", "action", "params": [...]}]}`) lists them; `None`
/// when the listing has no such action.
fn params_of<'a>(listing: &'a Value, model: &str, action: &str) -> Option<&'a Vec<Value>> {
    listing["data"]
        .as_array()?
        .iter()
        .find(|entry| entry["model"] == model && entry["action"] == action)?["params"]
        .as_array()
}

/// Whether the action `action` of `model` in `listing` takes the param
/// `name`.
#[must_use]
pub fn takes_param(listing: &Value, model: &str, action: &str, name: &str) -> bool {
    params_of(listing, model, action).is_some_and(|params| params.iter().any(|p| p["name"] == name))
}

/// Every problem the capability listing `listing` finds with `params` as a
/// request of the action `action` of `model`; `skipped` names required
/// params the caller fills in when the request is sent (the datasets, by
/// digest), which are not missing.
#[must_use]
pub fn request_problems(
    listing: &Value,
    model: &str,
    action: &str,
    params: &Map<String, Value>,
    skipped: &[&str],
) -> Vec<String> {
    let Some(spec) = params_of(listing, model, action) else {
        return vec![format!("brain's {model} has no action {action}")];
    };
    let mut problems = Vec::new();
    for (name, value) in params {
        let Some(param) = spec.iter().find(|p| p["name"] == name.as_str()) else {
            problems.push(format!("brain's {model} {action} takes no param {name}"));
            continue;
        };
        problems.extend(value_problem(model, action, name, param, value));
    }
    for param in spec {
        let name = param["name"].as_str().unwrap_or_default();
        let required = param["required"].as_bool().unwrap_or(false);
        if required && !params.contains_key(name) && !skipped.contains(&name) {
            problems.push(format!(
                "brain's {model} {action} requires {name}: {}",
                param["help"].as_str().unwrap_or_default()
            ));
        }
    }
    problems
}

/// What is wrong with `value` as the param `param` (named `name`), if
/// anything.
fn value_problem(
    model: &str,
    action: &str,
    name: &str,
    param: &Value,
    value: &Value,
) -> Option<String> {
    let said = |what: String| Some(format!("brain's {model} {action} {name}: {what}"));
    match param["type"].as_str().unwrap_or_default() {
        "enum" => {
            let values: Vec<&str> = param["values"]
                .as_array()
                .map(|v| v.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            match value.as_str() {
                Some(given) if values.contains(&given) => None,
                _ => said(format!("{value} is not one of {}", values.join(", "))),
            }
        }
        "bool" if !value.is_boolean() => said(format!("{value} is not true or false")),
        "str" if !value.is_string() => said(format!("{value} is not text")),
        kind @ ("int" | "float") => {
            let Some(number) = value.as_f64() else {
                return said(format!("{value} is not a number"));
            };
            if kind == "int" && number.fract() != 0.0 {
                return said(format!("{value} is not a whole number"));
            }
            let min = param["min"].as_f64();
            let max = param["max"].as_f64();
            let below = min.is_some_and(|m| number < m);
            let above = max.is_some_and(|m| number > m);
            if below || above {
                let range = match (min, max) {
                    (Some(lo), Some(hi)) => format!("between {lo} and {hi}"),
                    (Some(lo), None) => format!("at least {lo}"),
                    (None, Some(hi)) => format!("at most {hi}"),
                    (None, None) => String::new(),
                };
                return said(format!("{value} is not {range}"));
            }
            None
        }
        _ => None,
    }
}

/// [`request_problems`] against the capability listing of the first of
/// `brain`'s endpoints.
///
/// # Errors
/// The listing cannot be read.
pub fn check_against_brain(
    brain: &BrainEndpoints,
    model: &str,
    action: &str,
    params: &Map<String, Value>,
    skipped: &[&str],
) -> Result<Vec<String>, PolicyError> {
    let listing = brain.get(0, "capabilities")?;
    Ok(request_problems(&listing, model, action, params, skipped))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn listing() -> Value {
        json!({ "data": [{ "model": "brain/train", "action": "train", "params": [
            { "name": "base", "type": "str", "required": true, "help": "the base model" },
            { "name": "data", "type": "str", "required": true, "help": "the datasets" },
            { "name": "steps", "type": "int", "required": false, "min": 1.0, "max": 1000000.0 },
            { "name": "lr", "type": "float", "required": false, "min": 0.0, "max": 1.0 },
            { "name": "objective", "type": "enum", "required": false, "values": ["sft", "dpo"] },
            { "name": "thinking", "type": "bool", "required": false }
        ]}]})
    }

    fn params(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn a_request_is_held_to_what_brain_publishes_for_its_action() {
        let ok = params(json!({ "base": "Qwen/Qwen3-4B", "steps": 10, "lr": 0.0002,
                                "objective": "sft", "thinking": false }));
        assert!(request_problems(&listing(), "brain/train", "train", &ok, &["data"]).is_empty());
        let bad = params(json!({ "steps": 0, "lr": "fast", "objective": "rl",
                                 "thinking": 1, "colour": "red", "base": 3 }));
        let problems = request_problems(&listing(), "brain/train", "train", &bad, &[]);
        for named in [
            "steps: 0 is not between 1 and 1000000",
            "lr: \"fast\" is not a number",
            "objective: \"rl\" is not one of sft, dpo",
            "thinking: 1 is not true or false",
            "takes no param colour",
            "base: 3 is not text",
            "requires data",
        ] {
            assert!(
                problems.iter().any(|p| p.contains(named)),
                "{named}: {problems:?}"
            );
        }
        assert_eq!(
            request_problems(&listing(), "brain/train", "full_train", &ok, &[]),
            ["brain's brain/train has no action full_train"]
        );
        assert!(takes_param(&listing(), "brain/train", "train", "lr"));
        assert!(!takes_param(
            &listing(),
            "brain/train",
            "train",
            "validate_only"
        ));
    }
}
