// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent evaluations in which an
// infrastructure failure is never mistaken for the agent's failure, for its
// clients. If your team needs expertise in trustworthy benchmark scoring,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! A trial's reward and graded aspects as its verifier recorded them, each
//! a finite number in `[0, 1]` or the reason it is unusable.

use std::collections::BTreeMap;

use serde_json::Value;

/// One reward value: a finite number in `[0, 1]`, given as a number or text.
///
/// # Errors
/// A boolean, text that is not a number, or a number outside `[0, 1]`.
pub fn parse_reward(value: &Value) -> Result<f64, String> {
    let reward = match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    }
    .ok_or_else(|| format!("reward is not a number: {value}"))?;
    if !reward.is_finite() || !(0.0..=1.0).contains(&reward) {
        return Err(format!(
            "reward must be a finite number in [0, 1], got {value}"
        ));
    }
    Ok(reward)
}

/// The scalar reward of a rewards object: its `reward` key, else its only
/// value. `Ok(None)` when there is no verdict, or several keys and none
/// named `reward` (picking one would be a guess).
///
/// # Errors
/// The chosen value is not a valid reward.
pub fn reward_of(rewards: Option<&serde_json::Map<String, Value>>) -> Result<Option<f64>, String> {
    let Some(rewards) = rewards.filter(|r| !r.is_empty()) else {
        return Ok(None);
    };
    if let Some(value) = rewards.get("reward") {
        return parse_reward(value).map(Some);
    }
    if let (1, Some(value)) = (rewards.len(), rewards.values().next()) {
        return parse_reward(value).map(Some);
    }
    Ok(None)
}

pub(super) fn rewards(result: &Value) -> Option<&serde_json::Map<String, Value>> {
    result
        .pointer("/verifier_result/rewards")
        .and_then(Value::as_object)
}

/// The reward, and why it is unusable (`None` when usable or absent).
pub(super) fn usable_reward(result: &Value) -> (Option<f64>, Option<String>) {
    let rewards = rewards(result);
    if let Err(problem) = metrics(result) {
        return (None, Some(problem));
    }
    match reward_of(rewards) {
        Err(problem) => (None, Some(problem)),
        Ok(None) if rewards.is_some_and(|r| !r.is_empty()) => {
            let names: Vec<&String> = rewards.into_iter().flat_map(|r| r.keys()).collect();
            (
                None,
                Some(format!("several rewards and none named reward: {names:?}")),
            )
        }
        Ok(reward) => (reward, None),
    }
}

/// The graded aspects beside the reward: every other key of the rewards
/// object, each a valid measurement.
///
/// # Errors
/// A metric is not a number in `[0, 1]`; the trial's measurements are then
/// unusable, which must stay visible and never read as "no metrics".
pub(super) fn metrics(result: &Value) -> Result<BTreeMap<String, f64>, String> {
    let mut out = BTreeMap::new();
    for (name, value) in rewards(result).into_iter().flatten() {
        if name == "reward" {
            continue;
        }
        let measured =
            parse_reward(value).map_err(|problem| format!("metric {name}: {problem}"))?;
        out.insert(name.clone(), measured);
    }
    Ok(out)
}
