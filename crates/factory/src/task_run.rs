// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runs over hand-picked tasks that need
// no pipeline written for them, for its clients. If your team needs
// expertise in running and recording agent attempts at scale, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The recipe of a run of chosen tasks, so that no recipe is written by hand
//! to attempt them: a `tasks.pin` of exactly those tasks of one collection
//! and one `attempt.collect` stage over it.
//!
//! The run's lock pins those tasks and no other, so a task added to the
//! collection later changes nothing the run reads. The recipe is generated
//! as text and kept by the run as its `recipe.yaml`, like any recipe.

use serde_yaml::Value;

/// The stage that pins the tasks.
pub const PIN_STAGE: &str = "tasks";

/// The attempt stage.
pub const ATTEMPT_STAGE: &str = "attempts";

/// The name a generated recipe of a run of chosen tasks carries.
pub const RECIPE_NAME: &str = "tasks-run";

/// The directory of a project its agent profiles are kept in, one
/// `NAME.yaml` each, as a recipe's `agents:` section states a profile.
pub const PROFILES_DIR: &str = "profiles";

/// The agent `name` names in `project`: its profile `profiles/NAME.yaml` when
/// there is one, else an agent the worker runs by that name.
///
/// # Errors
/// The profile cannot be read or is not YAML.
pub fn agent_choice(project: &std::path::Path, name: &str) -> Result<AgentChoice, String> {
    let file = project.join(PROFILES_DIR).join(format!("{name}.yaml"));
    if !file.is_file() {
        return Ok(AgentChoice::Adapter(name.to_owned()));
    }
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let settings: Value =
        serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(AgentChoice::Profile(name.to_owned(), settings))
}

/// How an agent is named in a run of chosen tasks.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentChoice {
    /// An agent the execution worker runs by name (`sven`, `claude-code`).
    Adapter(String),
    /// A profile: its name and its settings, as a recipe's `agents:` section
    /// states one (`{ agent: sven, thinking: false, budget: ... }`).
    Profile(String, serde_yaml::Value),
}

/// A run of chosen tasks.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskRun {
    /// The collection file the tasks are of, relative to the project.
    pub collection: String,
    /// The tasks' ids.
    pub tasks: Vec<String>,
    /// The model the agent is given: its role and its reference
    /// (`brain:Qwen/Qwen3-4B`); none for an agent that brings its own.
    pub model: Option<(String, String)>,
    /// The agent.
    pub agent: AgentChoice,
    /// The environment file the attempts run in, relative to the project.
    pub environment: String,
    /// Attempts per task.
    pub attempts: u32,
    /// The seed the attempts are drawn by.
    pub seed: u64,
}

impl TaskRun {
    /// The recipe of the run.
    #[must_use]
    pub fn recipe(&self) -> String {
        let mut with = Vec::new();
        match &self.agent {
            AgentChoice::Adapter(name) => with.push(("agent", value(name))),
            AgentChoice::Profile(name, _) => with.push(("profile", value(name))),
        }
        if let Some((role, _)) = &self.model {
            with.push(("model", value(role)));
        }
        with.push(("environment", value(&self.environment)));
        with.push(("attempts", value(self.attempts)));
        with.push(("seed", value(self.seed)));
        let mut recipe = vec![
            ("schema", value("splinter.recipe/v2")),
            ("name", value(RECIPE_NAME)),
            (
                "inputs",
                map(vec![(
                    "tasks",
                    map(vec![
                        ("kind", value("files")),
                        ("path", value(&self.collection)),
                    ]),
                )]),
            ),
        ];
        if let Some((role, reference)) = &self.model {
            recipe.push(("models", map(vec![(role.as_str(), value(reference))])));
        }
        if let AgentChoice::Profile(name, settings) = &self.agent {
            recipe.push(("agents", map(vec![(name.as_str(), settings.clone())])));
        }
        recipe.push((
            "stages",
            Value::Sequence(vec![
                pin_stage(&self.tasks),
                stage(ATTEMPT_STAGE, "attempt.collect", map(with)),
            ]),
        ));
        yaml(&map(recipe))
    }
}

/// The stage that pins exactly `tasks` of the recipe's `tasks` input.
pub(crate) fn pin_stage(tasks: &[String]) -> Value {
    map(vec![
        ("id", value(PIN_STAGE)),
        ("uses", value("tasks.pin")),
        ("inputs", map(vec![("collection", value("$inputs.tasks"))])),
        ("with", map(vec![("ids", value(tasks))])),
    ])
}

/// An attempt stage `id` of operation `uses` over the pinned tasks, with
/// `with`.
pub(crate) fn stage(id: &str, uses: &str, with: Value) -> Value {
    map(vec![
        ("id", value(id)),
        ("uses", value(uses)),
        (
            "inputs",
            map(vec![("tasks", value(format!("$stages.{PIN_STAGE}.tasks")))]),
        ),
        ("with", with),
    ])
}

/// A YAML mapping of `entries`, in their order.
pub(crate) fn map(entries: Vec<(&str, Value)>) -> Value {
    Value::Mapping(
        entries
            .into_iter()
            .map(|(k, v)| (Value::String(k.to_owned()), v))
            .collect(),
    )
}

/// `of` as a YAML value.
pub(crate) fn value(of: impl serde::Serialize) -> Value {
    serde_yaml::to_value(of).unwrap_or(Value::Null)
}

/// `value` as YAML text.
pub(crate) fn yaml(value: &Value) -> String {
    serde_yaml::to_string(value).unwrap_or_default()
}
