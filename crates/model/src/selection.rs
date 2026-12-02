// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Which model a stage runs on, and the one name every record gives it.
//!
//! Local-first: the model Splinter trains is served by a brain server from local
//! weights; a model reached over an API is an explicit alternative, used
//! for comparison and development. Every stage - an agent attempt, an
//! exploration, an evaluation, a one-shot question - selects its model the
//! same way and records it under the same identity, so a manifest's
//! `model` answers "which weights produced this" whichever stage wrote it.

use std::path::Path;
use std::sync::Arc;

use sven_sdk::model::ModelProvider;

use crate::error::PolicyError;
use crate::local::{LocalWeights, Sampling};

mod served;
use served::Served;

/// A model reached over an API, named `provider/model` the way sven's
/// configuration names it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RemoteModel {
    /// `provider/model`, e.g. `openrouter/z-ai/glm-5.3-flash`.
    pub spec: String,
    /// Endpoint override written into sven's model configuration; `None`
    /// keeps the endpoint sven's configuration already has for the provider.
    pub base_url: Option<String>,
    /// API key written into sven's model configuration; `None` keeps the key
    /// sven's configuration already has.
    pub api_key: Option<String>,
    /// Let a model reason before it answers; off asks its server for no
    /// reasoning block. `None` is not stated: the caller wrote no setting
    /// (neither its connection nor the run's `--thinking`), and the model is
    /// asked not to reason ([`Self::thinks`]). The control is sent to a brain
    /// server and to an OpenAI-compatible server on this machine always, and
    /// to any other OpenAI-compatible server but OpenAI's own API only when
    /// the caller states it, since a hosted API may refuse a request field it
    /// does not know; a model of another provider is not affected.
    pub thinking: Option<bool>,
    /// The sampling temperature to ask for; `None` keeps the provider's.
    pub temperature: Option<f32>,
    /// Nucleus sampling to ask for (`top_p`); `None` leaves the server's.
    pub top_p: Option<f32>,
    /// The number of most likely tokens to sample among (`top_k`); `None`
    /// leaves the server's.
    pub top_k: Option<u32>,
    /// The seed every request carries, so a sampled answer is the one that
    /// seed draws; `None` leaves the server to draw its own and echo it.
    pub seed: Option<u64>,
    /// The most tokens the server lets the model think in one response
    /// before it closes the thought and goes on to the answer
    /// (`thinking_budget`); `None` leaves the thought unbounded. Meaningful
    /// only with `thinking`.
    pub thinking_budget: Option<u32>,
}

impl RemoteModel {
    /// Whether the model is asked to reason: the setting the caller stated,
    /// else not.
    #[must_use]
    pub fn thinks(&self) -> bool {
        self.thinking.unwrap_or(false)
    }

    /// How this model is asked to sample, as a record an attempt keeps: what
    /// was asked of the server, not what it did (the seed it echoes is in the
    /// trajectory).
    #[must_use]
    pub fn sampling_record(&self) -> serde_json::Value {
        serde_json::json!({
            "model": self.spec,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "thinking": self.thinks(),
            "thinking_budget": self.thinking_budget,
        })
    }
}

impl RemoteModel {
    /// Whether the endpoint is OpenAI's own API: no `base_url` is the
    /// provider's default, which it is.
    fn is_openai_service(&self) -> bool {
        self.base_url.as_deref().is_none_or(|url| {
            url::Url::parse(url)
                .ok()
                .and_then(|u| {
                    u.host_str()
                        .map(|h| h.eq_ignore_ascii_case(OPENAI_API_HOST))
                })
                .unwrap_or(false)
        })
    }

    /// Whether every request carries the thinking control
    /// (`chat_template_kwargs.enable_thinking`): to a brain server and an
    /// OpenAI-compatible server on this machine always, to another
    /// OpenAI-compatible server only when the caller stated it, and never to
    /// OpenAI's own API or a model of another protocol.
    #[must_use]
    pub fn sends_thinking_control(&self) -> bool {
        let provider = self
            .spec
            .split_once('/')
            .map_or("", |(provider, _)| provider);
        provider == LOCAL_SERVER_PROVIDER
            || (provider == OPENAI_PROVIDER
                && !self.is_openai_service()
                && (self.thinking.is_some() || self.is_loopback()))
    }

    /// Whether a model asked not to reason is held to it: a reply that
    /// reasons anyway is a failure, not a reply the reasoning has eaten. Every
    /// server that is sent the control, and any OpenAI-compatible server on
    /// a private network, whether or not the control was sent to it.
    #[must_use]
    pub fn guards_reasoning(&self) -> bool {
        let provider = self
            .spec
            .split_once('/')
            .map_or("", |(provider, _)| provider);
        !self.thinks()
            && (self.sends_thinking_control()
                || (provider == OPENAI_PROVIDER
                    && !self.is_openai_service()
                    && self.is_private_network()))
    }

    /// Whether the endpoint is on this machine or on a private network: a
    /// loopback, private (RFC 1918), link-local or unique-local address, or
    /// `localhost`.
    fn is_private_network(&self) -> bool {
        self.is_loopback()
            || self
                .base_url
                .as_deref()
                .and_then(|url| url::Url::parse(url).ok())
                .is_some_and(|u| match u.host() {
                    Some(url::Host::Ipv4(ip)) => ip.is_private() || ip.is_link_local(),
                    Some(url::Host::Ipv6(ip)) => {
                        // fc00::/7 unique local, fe80::/10 link local.
                        (ip.segments()[0] & 0xfe00) == 0xfc00
                            || (ip.segments()[0] & 0xffc0) == 0xfe80
                    }
                    _ => false,
                })
    }

    /// Whether the endpoint is on this machine: a loopback address or
    /// `localhost`.
    fn is_loopback(&self) -> bool {
        self.base_url
            .as_deref()
            .and_then(|url| url::Url::parse(url).ok())
            .is_some_and(|u| match u.host() {
                Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
                Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
                Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
                None => false,
            })
    }

    /// Writes this model into sven's configuration: provider, model name,
    /// endpoint and key.
    pub fn apply_to(&self, config: &mut sven_sdk::config::Config) -> Result<(), PolicyError> {
        let (provider, name) = self
            .spec
            .split_once('/')
            .ok_or_else(|| PolicyError::Remote {
                spec: self.spec.clone(),
                reason: "a remote model is provider/model".into(),
            })?;
        config.model.provider = provider.to_string();
        config.model.name = name.to_string();
        if self.base_url.is_some() {
            config.model.base_url = self.base_url.clone();
        }
        if self.api_key.is_some() {
            config.model.api_key = self.api_key.clone();
        }
        if self.temperature.is_some() {
            config.model.temperature = self.temperature;
        }
        let mut options = config
            .model
            .driver_options
            .as_object()
            .cloned()
            .unwrap_or_default();
        // A model served by brain, or by an OpenAI-compatible server on this
        // machine, answers as the caller needs it to: without a reasoning
        // block that would spend the caller's output budget before any answer
        // is written. When it may reason, the request says so, so the answer
        // does not depend on the server's default. Another OpenAI-compatible
        // server is sent the control only when the caller states it, since a
        // hosted API may refuse a field it does not know; OpenAI's own API
        // refuses it always, and a model of another protocol has no such
        // control to send.
        if self.sends_thinking_control() {
            options.insert(
                "chat_template_kwargs".into(),
                serde_json::json!({ "enable_thinking": self.thinks() }),
            );
        }
        // Not in the OpenAI schema, so they ride in the driver's options with
        // the seed; a server that does not know one refuses the request.
        if let Some(top_p) = self.top_p {
            options.insert("top_p".into(), serde_json::json!(top_p));
        }
        if let Some(top_k) = self.top_k {
            options.insert("top_k".into(), serde_json::json!(top_k));
        }
        if let Some(seed) = self.seed {
            // An unsigned 64-bit seed, the range brain draws and echoes its
            // own seeds from.
            options.insert("seed".into(), serde_json::json!(seed));
        }
        if let (Some(budget), true) = (self.thinking_budget, self.thinks()) {
            // brain's name for the per-response thinking budget; a response
            // that exhausts it is closed by the server and continues as the
            // answer.
            options.insert(THINKING_BUDGET_FIELD.into(), serde_json::json!(budget));
        }
        if !options.is_empty() {
            config.model.driver_options = serde_json::Value::Object(options);
        }
        Ok(())
    }
}

/// The request field of brain's per-response thinking budget (it also reads
/// `thinking_token_budget` and `max_thinking_tokens`).
const THINKING_BUDGET_FIELD: &str = "thinking_budget";

/// The provider name under which sven reaches a `brain serve` on this machine.
const LOCAL_SERVER_PROVIDER: &str = "brain";

/// The provider name of sven's generic OpenAI-compatible driver.
const OPENAI_PROVIDER: &str = "openai";

/// The host of OpenAI's own API, which refuses a request field its schema
/// does not name.
const OPENAI_API_HOST: &str = "api.openai.com";

/// The model one stage runs on.
#[derive(Clone, Debug)]
pub enum ModelSelection {
    /// Served by a brain server from local weights, with an optional adapter.
    Local(LocalWeights),
    /// Reached over an API.
    Remote(RemoteModel),
}

impl ModelSelection {
    /// The identity records carry: `brain/<org>/<model>`, plus
    /// `+<adapter>` when an adapter rides along, for a local model; the
    /// `provider/model` spec for a remote one.
    #[must_use]
    pub fn identity(&self) -> String {
        match self {
            Self::Remote(remote) => remote.spec.clone(),
            Self::Local(weights) => {
                let base = format!("brain/{}", local_model_name(&weights.base));
                match weights.adapter.as_deref().and_then(Path::file_stem) {
                    Some(stem) => format!("{base}+{}", stem.to_string_lossy()),
                    None => base,
                }
            }
        }
    }

    /// The local weights, when this selection is local.
    #[must_use]
    pub fn local(&self) -> Option<&LocalWeights> {
        match self {
            Self::Local(weights) => Some(weights),
            Self::Remote(_) => None,
        }
    }

    /// A model reached over an API, loaded: a provider for it, known by its
    /// [`Self::identity`]. A local selection is refused: it is requested from
    /// a brain server ([`Self::load_served`]), never loaded here.
    pub fn load_remote(&self) -> Result<LoadedModel, PolicyError> {
        let identity = self.identity();
        let Self::Remote(remote) = self else {
            return Err(PolicyError::Endpoint {
                url: String::new(),
                reason: format!("{identity} is a local model: request it from a brain server"),
            });
        };
        let unreachable = |e: anyhow::Error| PolicyError::Remote {
            spec: remote.spec.clone(),
            reason: format!("{e:#}"),
        };
        let mut config = sven_sdk::config::load(None).map_err(unreachable)?;
        remote.apply_to(&mut config)?;
        let driver = probed_provider(&config).map_err(unreachable)?;
        Ok(LoadedModel {
            provider: Arc::from(driver),
            identity,
            served: None,
        })
    }
}

/// The provider for `config`, told what context window its server really
/// has when the server says (a brain server and OpenRouter list it).
///
/// Without it sven cannot bound a request's reply by the room the prompt
/// leaves, and a long conversation with a generous output budget is refused
/// by the server ("prompt + max_new exceeds context capacity") or never
/// compacted in time. The probe is best effort and short; a server that does
/// not say leaves the provider as the configuration describes it. It runs on
/// a thread of its own, so it is safe to call from inside an async runtime.
fn probed_provider(config: &sven_sdk::config::Config) -> anyhow::Result<Box<dyn ModelProvider>> {
    let model = config.model.clone();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?
                    .block_on(sven_sdk::drivers::from_config_probed(&model))
            })
            .join()
            .map_err(|_| anyhow::anyhow!("the context probe panicked"))?
    })
}

/// How a served model is asked to sample: the settings a request carries.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ServedSampling {
    /// The sampling temperature; zero asks the server to decode greedily.
    pub temperature: Option<f32>,
    /// Nucleus sampling (`top_p`).
    pub top_p: Option<f32>,
    /// Sampling among the `top_k` most likely tokens.
    pub top_k: Option<u32>,
    /// The seed every request carries, so a sampled answer is the one that
    /// seed draws.
    pub seed: Option<u64>,
    /// Whether the model reasons before it answers.
    pub thinking: bool,
    /// The most thinking tokens per response when it does
    /// ([`RemoteModel::thinking_budget`]).
    pub thinking_budget: Option<u32>,
}

/// A model served by a `brain serve` at `base_url` (its OpenAI-compatible
/// surface, ending in `/v1`), as `model` with the API key `api_key` it
/// printed at startup.
///
/// Built on sven's default configuration rather than the user's: what is
/// measured is the server, and no setting of the person running the check
/// (a temperature, a token limit) may change what it answers. `temperature`
/// replaces the default's when given: zero asks the server to decode
/// greedily. `seed`, when given, is sent with every request, so a sampled
/// answer is the one that seed draws.
pub fn served_model(
    base_url: &str,
    api_key: &str,
    model: &str,
    temperature: Option<f32>,
    seed: Option<u64>,
) -> Result<LoadedModel, PolicyError> {
    served_model_sampled(
        base_url,
        api_key,
        model,
        &ServedSampling {
            temperature,
            seed,
            ..ServedSampling::default()
        },
    )
}

/// [`served_model`] asked to sample as `sampling` says (temperature, top-p,
/// top-k, seed and whether it reasons), every setting on every request.
pub fn served_model_sampled(
    base_url: &str,
    api_key: &str,
    model: &str,
    sampling: &ServedSampling,
) -> Result<LoadedModel, PolicyError> {
    let spec = format!("openai/{model}");
    let config = served_config(&spec, base_url, api_key, sampling)?;
    let driver =
        sven_sdk::drivers::from_config(&config.model).map_err(|e| PolicyError::Remote {
            spec: spec.clone(),
            reason: format!("{e:#}"),
        })?;
    Ok(LoadedModel {
        provider: Arc::from(driver),
        identity: format!("{spec}@{base_url}"),
        served: None,
    })
}

/// A policy served by a `brain serve` at `base_url` as `model`, asked
/// through sven's brain driver rather than a generic OpenAI one: a request
/// that wants log-probabilities gets brain's policy trace (the policy's own
/// over the whole vocabulary), and every reply's `sampled` record goes back
/// with the answer it belongs to. Sampled as `sampling` says, every setting
/// on every request.
///
/// # Errors
/// The driver cannot be built or the server's context cannot be read.
pub fn served_policy_model(
    base_url: &str,
    api_key: &str,
    model: &str,
    sampling: &ServedSampling,
) -> Result<LoadedModel, PolicyError> {
    let spec = format!("{LOCAL_SERVER_PROVIDER}/{model}");
    let config = served_config(&spec, base_url, api_key, sampling)?;
    let driver = probed_provider(&config).map_err(|e| PolicyError::Remote {
        spec: spec.clone(),
        reason: format!("{e:#}"),
    })?;
    Ok(LoadedModel {
        provider: Arc::from(driver),
        identity: format!("{spec}@{base_url}"),
        served: None,
    })
}

/// The configuration [`served_model`] builds its driver from. Every
/// request asks the server not to open with a reasoning block
/// (`chat_template_kwargs.enable_thinking: false`) unless `sampling` lets
/// the model reason, as the local sampling defaults say ([`crate::local`]), so
/// every served answer is produced from the same prompt.
///
/// A typed call is not sent as a constrained `response_format`: the server
/// refuses a request field it cannot honor, and treats an explicit null as
/// absent. The schema stays in the prompt and the reply is parsed and, when it
/// is not the shape, sent back for correction.
fn served_config(
    spec: &str,
    base_url: &str,
    api_key: &str,
    sampling: &ServedSampling,
) -> Result<sven_sdk::config::Config, PolicyError> {
    served_config_capped(spec, base_url, api_key, sampling, None)
}

/// [`served_config`] whose replies are capped at `max_tokens` where a request
/// names no cap of its own.
fn served_config_capped(
    spec: &str,
    base_url: &str,
    api_key: &str,
    sampling: &ServedSampling,
    max_tokens: Option<u32>,
) -> Result<sven_sdk::config::Config, PolicyError> {
    let remote = RemoteModel {
        spec: spec.to_string(),
        base_url: Some(base_url.to_string()),
        api_key: Some(api_key.to_string()),
        thinking: Some(sampling.thinking),
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        thinking_budget: sampling.thinking_budget,
    };
    let mut config = sven_sdk::config::Config::default();
    remote.apply_to(&mut config)?;
    let mut options = config
        .model
        .driver_options
        .as_object()
        .cloned()
        .unwrap_or_default();
    options.insert(
        "chat_template_kwargs".into(),
        serde_json::json!({ "enable_thinking": sampling.thinking }),
    );
    options.insert("response_format".into(), serde_json::Value::Null);
    config.model.driver_options = serde_json::Value::Object(options);
    // The reply cap: sven's `max_tokens` is the context window, which the
    // server states and the driver reads from it.
    if max_tokens.is_some() {
        config.model.max_output_tokens = max_tokens;
    }
    Ok(config)
}

/// A model loaded for the length of a command: the provider every engine
/// on it shares, and its identity.
pub struct LoadedModel {
    provider: Arc<dyn ModelProvider>,
    identity: String,
    served: Option<Served>,
}

impl LoadedModel {
    /// The provider engines run the model through.
    #[must_use]
    pub fn provider(&self) -> Arc<dyn ModelProvider> {
        Arc::clone(&self.provider)
    }

    /// The identity records give the model ([`ModelSelection::identity`]).
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// A provider for the same weights sampling as `sampling` says; `None`
    /// for a model reached over an API under its own name, whose sampling is
    /// its server's. A served one sends every request to the endpoint the sampling's seed
    /// pins it to, so the requests of one attempt share one server's cache.
    pub fn resampled(
        &self,
        sampling: Sampling,
    ) -> Result<Option<Arc<dyn ModelProvider>>, PolicyError> {
        match &self.served {
            Some(served) => {
                let pin = sampling.seed.map(|seed| seed.to_le_bytes().to_vec());
                served.provider(&sampling, pin).map(Some)
            }
            None => Ok(None),
        }
    }
}

impl std::fmt::Debug for LoadedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedModel")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

/// The name a local model reports: its checkpoint directory as an
/// `org/model` pair (`.../models/Qwen/Qwen3-0.6B` is `Qwen/Qwen3-0.6B`),
/// which is how brain's model store names what it holds.
#[must_use]
pub fn local_model_name(base: &Path) -> String {
    let model = base
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let org = base
        .parent()
        .and_then(Path::file_name)
        .map(|n| n.to_string_lossy().into_owned());
    match org {
        Some(org) if !model.is_empty() => format!("{org}/{model}"),
        _ => model,
    }
}

#[cfg(test)]
mod tests;
