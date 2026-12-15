// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories that take a model from
// agent rollouts to an evaluated, released candidate, for its clients. If
// your team needs expertise in model fine-tuning pipelines, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The learning factory, configured from a [`Config`]: a recipe of the task
//! repository (the working directory) resolved with this machine's
//! connections, and the execution worker and trainer this machine offers.
//!
//! Everything else is [`splinter_factory`]'s, re-exported here.

use std::path::Path;

use splinter_agent::reasoning::ClosedReasoning;
use splinter_agent::solve::Model;
use splinter_core::factory::execution::{ModelBinding, Protocol, BRAIN_CONNECTION};
use splinter_factory::backend::credentials::Secret;
use splinter_factory::backend::HarborWorker;
use splinter_factory::bindings::{apply, Bindings};
use splinter_factory::connections::Connections;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::external_input::BoundInputs;
use splinter_factory::grants::Grants;
use splinter_factory::machine_config::MachineConfig;
use splinter_factory::recipe::RecipeError;
use splinter_factory::resolve::{resolve_bound, Resolved};
use splinter_factory::training::BrainTrainer;
use splinter_model::endpoint::{BrainEndpoints, DEFAULT_ATTEMPTS_PER_ENDPOINT};
use splinter_model::selection::{ModelSelection, RemoteModel};
use splinter_orchestrator::config::credential;
use splinter_orchestrator::config::Config;

pub use splinter_factory::{
    backend, binding_form, bindings, builtins, collection, connections, dataset_spec, derive,
    environment, eval_plan, execute, external_input, external_op, graph, knobs, lineage,
    machine_config, observe, online, ops, plan, recipe, registry, resolve as resolution, run,
    stdlib, study, templates, training, tree, view,
};

mod carry_out;
mod export;

pub use carry_out::{carry_out, carry_out_served, prepare};
pub use export::export;

/// The models a run's computed stages call in process: each binding's
/// endpoint and model, with the credential its connection names read from
/// its file, and the `brain` connection's the key held for the brain
/// endpoints. Each model is declared to decode as many requests together as
/// an endpoint is asked at once ([`BrainEndpoints::attempts_per_endpoint`]),
/// which is what the fan-outs over it ask it and what a run's stages share.
#[derive(Clone, Debug)]
pub struct HostModels {
    brain_key: Option<Secret>,
    slots: usize,
}

impl Default for HostModels {
    fn default() -> Self {
        Self {
            brain_key: None,
            slots: DEFAULT_ATTEMPTS_PER_ENDPOINT,
        }
    }
}

impl HostModels {
    /// The models of the machine `config` describes.
    #[must_use]
    pub fn of(config: &Config) -> Self {
        Self {
            brain_key: brain_key_of(config),
            slots: config.brain.as_ref().map_or(
                DEFAULT_ATTEMPTS_PER_ENDPOINT,
                BrainEndpoints::attempts_per_endpoint,
            ),
        }
    }
}

/// The key of the brain endpoints `config` names, which the `brain`
/// connection is asked with.
fn brain_key_of(config: &Config) -> Option<Secret> {
    config.brain.as_ref().map(|b| Secret::new(b.key()))
}

/// The key sent to an endpoint whose connection names no credential, so
/// that sven never falls back to a key it keeps for another endpoint.
const NO_CREDENTIAL: &str = "no-credential";

/// The sven driver that speaks to the endpoint `binding` names: for the `brain` connection a brain server, asked
/// through sven's brain driver, which switches the model's reasoning off for a caller that wants an answer (a generic
/// OpenAI client leaves a reasoning model thinking until its output budget is spent, which is most of every reply).
fn provider_of(binding: &ModelBinding) -> &'static str {
    if binding.connection == BRAIN_CONNECTION && binding.protocol == Protocol::Openai {
        return BRAIN_CONNECTION;
    }
    match binding.protocol {
        Protocol::Openai => "openai",
        Protocol::Anthropic => "anthropic",
    }
}

impl Models for HostModels {
    fn model(&self, binding: &ModelBinding, thinking: Thinking) -> Result<Model, String> {
        let provider = provider_of(binding);
        let api_key = match (&binding.token_file, &self.brain_key) {
            (Some(file), _) => BrainEndpoints::read_key(Path::new(file)).map_err(|e| {
                format!(
                    "connection {} reads its key from {file}: {e}",
                    binding.connection
                )
            })?,
            (None, Some(key)) if binding.connection == BRAIN_CONNECTION => key.expose().to_owned(),
            (None, _) => NO_CREDENTIAL.to_owned(),
        };
        let remote = RemoteModel {
            spec: format!("{provider}/{}", binding.model),
            base_url: binding.url.clone(),
            api_key: Some(api_key),
            thinking: thinking.stated.then_some(thinking.on),
            ..RemoteModel::default()
        };
        let remote_closes_reasoning = remote.guards_reasoning();
        let loaded = ModelSelection::Remote(remote)
            .load_remote()
            .map_err(|e| e.to_string())?;
        let model = Model::new(loaded.provider(), loaded.identity())
            .with_slots(self.slots)
            .with_thinking(thinking.on);
        // A server that was sent the control to close reasoning and reasons
        // anyway fails the call with that reason, not later with a reply the
        // reasoning has eaten.
        Ok(if remote_closes_reasoning {
            model.map_provider(ClosedReasoning::wrap)
        } else {
            model
        })
    }
}

/// Why the factory could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    /// A file cannot be read.
    #[error("{path}: {message}")]
    Read {
        /// The file.
        path: String,
        /// Why.
        message: String,
    },
    /// The connections file is invalid.
    #[error(transparent)]
    Connections(#[from] splinter_factory::connections::ConnectionError),
    /// The recipe is invalid.
    #[error(transparent)]
    Recipe(#[from] splinter_factory::recipe::RecipeError),
    /// The execution worker cannot be run.
    #[error("{0}")]
    Worker(String),
    /// The run directory refused (it is not a run, or its record is broken).
    #[error(transparent)]
    Run(#[from] splinter_factory::run::RunError),
}

/// The connections a run of the task repository at `repository` uses: the
/// repository's `connections.yaml`, each connection overridden by this
/// machine's configuration of the same name
/// ([`MachineConfig::layered_connections`]), and
/// each stating whether its models reason: its own `thinking`, else the
/// run's (`--thinking`).
///
/// # Errors
/// A file exists and is invalid.
pub fn connections_of(config: &Config, repository: &Path) -> Result<Connections, SetupError> {
    Ok(
        MachineConfig::layered_connections(repository, &config.factory.config)?
            .with_brain_endpoint(
                config
                    .brain
                    .as_ref()
                    .and_then(|b| b.urls().first())
                    .map(String::as_str),
            )
            .with_default_thinking(config.thinking),
    )
}

/// This machine's settings: what it grants the task repository's operators
/// and how it schedules their work.
///
/// # Errors
/// The machine configuration is invalid, or absent beside the older files
/// it replaces.
pub fn machine_of(config: &Config) -> Result<MachineConfig, SetupError> {
    let mut machine =
        MachineConfig::load(&config.factory.config).map_err(|e| SetupError::Read {
            path: config.factory.config.display().to_string(),
            message: e.to_string(),
        })?;
    // The one width: the models' slots and the items a fan-out runs at once.
    machine.execution.attempts_per_endpoint = config
        .brain
        .as_ref()
        .and_then(|b| u32::try_from(b.attempts_per_endpoint()).ok());
    Ok(machine)
}

/// What this machine grants the task repository's operators.
///
/// # Errors
/// The machine configuration is invalid, or absent beside the older
/// `operators.yaml` it replaces.
pub fn grants_of(config: &Config) -> Result<Grants, SetupError> {
    MachineConfig::load(&config.factory.config)
        .map(|machine| Grants::new(machine.operators))
        .map_err(|e| SetupError::Read {
            path: config.factory.config.display().to_string(),
            message: e.to_string(),
        })
}

/// The withdrawals recorded in the configured state root, which a run's
/// controller is given so that it trains on no withdrawn session and serves
/// no champion trained on one; empty when the state root holds none.
///
/// # Errors
/// The state root's database cannot be read.
pub fn withdrawals_of(
    config: &Config,
) -> Result<splinter_core::withdrawal::Withdrawals, SetupError> {
    splinter_store::workspace::Workspace::at(&config.state_root)
        .withdrawals()
        .map_err(|e| SetupError::Read {
            path: config.state_root.path().display().to_string(),
            message: e.to_string(),
        })
}

/// The online rollouts this machine offers an online training stage: practice
/// episodes in `ctx`, each against the version the stage's learner serves,
/// reached on the configured brain endpoint by the id it publishes under
/// (with brain's policy trace on every request). `None` without brain
/// endpoints.
#[must_use]
pub fn online_rollouts<'c>(
    config: &Config,
    ctx: &'c splinter_orchestrator::Context,
) -> Option<splinter_pipelines::episodes::online::FactoryRollouts<'c>> {
    use splinter_pipelines::episodes::online::{FactoryRollouts, OnlinePolicy};
    let brain = config.brain.clone()?;
    // seed: every online stage gives the rollouts its own seed; this one is replaced.
    let episode = splinter_pipelines::episodes::EpisodeSettings::new(1, 0);
    Some(FactoryRollouts::new(ctx, episode, move |served| {
        let url = brain
            .urls()
            .first()
            .ok_or("the brain endpoints name no URL")?
            .clone();
        let remote = RemoteModel {
            // brain's driver asks the server for its policy trace.
            spec: format!("brain/{served}"),
            base_url: Some(url),
            api_key: Some(brain.key().to_string()),
            ..RemoteModel::default()
        };
        let loaded = ModelSelection::Remote(remote)
            .load_remote()
            .map_err(|e| format!("the served policy {served}: {e}"))?;
        Ok(OnlinePolicy::Model(Model::new(
            loaded.provider(),
            loaded.identity(),
        )))
    }))
}

/// A variable of this process's environment, for an operator its machine
/// grants it to (read where the configuration reads the environment).
#[must_use]
pub fn host_variable(name: &str) -> Option<String> {
    credential(name)
}

fn bad_recipe(why: String) -> SetupError {
    SetupError::Recipe(RecipeError(vec![why]))
}

/// The bindings of a command line: the `--bindings` file, if any, with the
/// `--input`, `--model` and `--param` flags laid over it.
///
/// # Errors
/// The file cannot be read or is not a bindings file, or a flag is
/// malformed.
pub fn bindings_of(
    config: &Config,
    file: Option<&Path>,
    inputs: &[String],
    models: &[String],
    params: &[String],
) -> Result<Bindings, SetupError> {
    let bad = bad_recipe;
    let from_file = match file {
        Some(file) => {
            let path = config.working_dir.join(file);
            let text = std::fs::read_to_string(&path).map_err(|e| SetupError::Read {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
            Bindings::from_file(&text)?
        }
        None => Bindings::default(),
    };
    let mut flags = Bindings::default();
    for spec in inputs {
        flags.bind_input(spec).map_err(bad)?;
    }
    for spec in models {
        flags.bind_model(spec).map_err(bad)?;
    }
    for spec in params {
        flags.bind_param(spec).map_err(bad)?;
    }
    Ok(from_file.over(flags))
}

/// A recipe resolved, and the seeds that were drawn for it.
#[derive(Debug)]
pub struct Resolution {
    /// The recipe, bound and resolved.
    pub resolved: Resolved,
    /// Each seed parameter the bindings left unstated, with the value drawn
    /// for it: passing `--param NAME=VALUE` reproduces the run. The caller
    /// says them; a resolution that is only checked (`validate`, `plan`) is
    /// not a run, and what it drew is not what a later run will draw.
    pub drawn_seeds: Vec<(String, u64)>,
}

/// The recipe at `recipe` (relative to the working directory, the task
/// repository) or the standard workflow `std:NAME@N`, bound by `bindings`
/// and resolved with this machine's connections.
///
/// # Errors
/// The recipe, a binding, a file the recipe names, or the connections are
/// invalid.
pub fn resolve_recipe(
    config: &Config,
    recipe: &Path,
    bindings: &Bindings,
) -> Result<Resolution, SetupError> {
    let text = match recipe.to_str().and_then(|r| r.strip_prefix(stdlib::PREFIX)) {
        Some(name) => stdlib::workflow(name).map(str::to_owned).ok_or_else(|| {
            let known: Vec<&str> = stdlib::WORKFLOWS.iter().map(|(n, _)| *n).collect();
            bad_recipe(format!(
                "no standard workflow {name}; there are: {}",
                known.join(", ")
            ))
        })?,
        None => {
            let path = config.working_dir.join(recipe);
            std::fs::read_to_string(&path).map_err(|e| SetupError::Read {
                path: path.display().to_string(),
                message: e.to_string(),
            })?
        }
    };
    let mut bindings = bindings.clone();
    let drawn_seeds = bindings.draw_seeds(&text, || splinter_model::seed::draw().value())?;
    let bound = apply(&text, &bindings)?;
    let resolved = resolve_bound(
        &config.working_dir,
        &bound,
        connections_of(config, &config.working_dir)?,
        &machine_of(config)?,
        &bindings.bound_inputs(),
    )?;
    Ok(Resolution {
        resolved,
        drawn_seeds,
    })
}

/// The run in `run` resolved again from the repository and recipe it was
/// started with, for a resume.
///
/// # Errors
/// The run's record, or what it names, cannot be read.
pub fn resolve_run(config: &Config, run: &Path) -> Result<Resolved, SetupError> {
    let started = splinter_factory::run::started_with(run)?;
    Ok(resolve_bound(
        &started.repository,
        &started.recipe,
        connections_of(config, &started.repository)?,
        &machine_of(config)?,
        &started.bound,
    )?)
}

/// The recipe `text` resolved in the task repository `repository` with this
/// machine's connections and grants: what a probe of a run's knob runs.
///
/// # Errors
/// The connections or grants cannot be read, or the recipe does not resolve.
pub fn resolve_text(
    config: &Config,
    repository: &Path,
    text: &str,
    bound: &BoundInputs,
) -> Result<Resolved, SetupError> {
    Ok(resolve_bound(
        repository,
        text,
        connections_of(config, repository)?,
        &machine_of(config)?,
        bound,
    )?)
}

/// The run in `run` resolved again with its recipe's evaluation plan
/// replaced by `plan`: what a fork re-evaluating its candidates runs.
///
/// # Errors
/// As [`resolve_run`], or the recipe evaluates nothing.
pub fn resolve_run_under_plan(
    config: &Config,
    run: &Path,
    plan: &Path,
) -> Result<Resolved, SetupError> {
    let started = splinter_factory::run::started_with(run)?;
    let text =
        splinter_factory::eval_plan::with_eval_plan(&started.recipe, &plan.to_string_lossy())?;
    Ok(resolve_bound(
        &started.repository,
        &text,
        connections_of(config, &started.repository)?,
        &machine_of(config)?,
        &started.bound,
    )?)
}

/// The execution worker this machine offers.
///
/// # Errors
/// None is configured or it cannot be run.
pub fn worker(config: &Config) -> Result<HarborWorker, SetupError> {
    let program = config.factory.harbor_worker.as_ref().ok_or_else(|| {
        SetupError::Worker(
            "no execution worker: install it (`make worker/install` in Splinter's checkout) and put \
             splinter-harbor-worker on PATH, or name it with --harbor-worker"
                .into(),
        )
    })?;
    let worker = HarborWorker::new(program)
        .map_err(|e| SetupError::Worker(e.to_string()))?
        .with_tools(config.factory.worker_tools.clone());
    Ok(match brain_key_of(config) {
        Some(key) => worker.with_brain_key(key),
        None => worker,
    })
}

/// The trainer this machine offers: brain at the configured endpoints, with
/// base names read under the model store. `None` without endpoints.
#[must_use]
pub fn trainer(config: &Config) -> Option<BrainTrainer> {
    config
        .brain
        .clone()
        .map(|endpoints| BrainTrainer::new(endpoints, config.model_store.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binding(connection: &str, protocol: Protocol) -> ModelBinding {
        ModelBinding {
            connection: connection.into(),
            model: "m".into(),
            protocol,
            url: Some("http://127.0.0.1:1/v1".into()),
            token_file: None,
            drop_headers: Vec::new(),
            driver: None,
        }
    }

    #[test]
    fn a_model_is_declared_to_decode_as_many_requests_as_an_endpoint_is_asked() {
        // A fan-out over the model (a judge's calibration, a stage's items)
        // asks as many requests at once as its slots.
        let model = HostModels::default()
            .model(
                &binding("hosted", Protocol::Openai),
                Thinking {
                    on: false,
                    stated: false,
                },
            )
            .unwrap();
        assert_eq!(model.slots(), DEFAULT_ATTEMPTS_PER_ENDPOINT);
        let wide = HostModels {
            slots: 24,
            ..HostModels::default()
        };
        let model = wide
            .model(
                &binding("brain", Protocol::Openai),
                Thinking {
                    on: false,
                    stated: false,
                },
            )
            .unwrap();
        assert_eq!(model.slots(), 24);
    }

    #[test]
    fn a_credential_file_that_cannot_be_read_is_refused_naming_the_file() {
        let mut bound = binding("hosted", Protocol::Openai);
        bound.token_file = Some("/nonexistent/hosted.key".into());
        let refused = HostModels::default()
            .model(
                &bound,
                Thinking {
                    on: false,
                    stated: false,
                },
            )
            .unwrap_err();
        assert!(
            refused.contains("/nonexistent/hosted.key") && refused.contains("hosted"),
            "{refused}"
        );
    }

    #[test]
    fn a_brain_connection_is_asked_through_the_brain_driver_and_others_by_their_protocol() {
        assert_eq!(provider_of(&binding("brain", Protocol::Openai)), "brain");
        assert_eq!(provider_of(&binding("hosted", Protocol::Openai)), "openai");
        assert_eq!(
            provider_of(&binding("hosted", Protocol::Anthropic)),
            "anthropic"
        );
        assert_eq!(
            provider_of(&binding("brain", Protocol::Anthropic)),
            "anthropic"
        );
    }
}
