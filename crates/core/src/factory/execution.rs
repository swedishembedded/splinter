// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent execution that is reproducible,
// sandboxed and independent of any one agent, for its clients. If your team
// needs expertise in running coding agents at scale, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What a worker is asked to execute: one attempt at one logical slot.
//!
//! An [`ExecutionSpec`] is immutable and complete: a worker needs nothing
//! else from the controller to run it. It carries no secret: a credential is
//! named by the environment variable the worker reads it from, never by its
//! value, so a specification can be stored, hashed and shown.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::task::{plain_relative, TaskRef};
use super::trial::{RunBudget, TimeoutPolicy};
use crate::digest::Digest;

/// The schema of an [`ExecutionSpec`].
pub const EXECUTION_SCHEMA: &str = "splinter.execution/1";

/// A requested trial: one slot of one task in one pass. It stays the same
/// whichever physical attempt fills it.
#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub struct SlotKey {
    /// The rollout pass.
    pub pass: String,
    /// The task's id in the collection.
    pub task: String,
    /// The slot's index among the task's attempts in the pass, from 0.
    pub slot: u32,
}

impl SlotKey {
    /// Slot `slot` of `task` in `pass`.
    #[must_use]
    pub fn new(pass: impl Into<String>, task: impl Into<String>, slot: u32) -> Self {
        Self {
            pass: pass.into(),
            task: task.into(),
            slot,
        }
    }
}

/// `pass/task/slot`, the slot's readable name.
impl std::fmt::Display for SlotKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}/{}", self.pass, self.task, self.slot)
    }
}

/// A file pinned by content.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct FileRef {
    /// Where it is, relative to the root its owner names.
    pub path: String,
    /// Its content digest.
    pub digest: Digest,
}

/// One environment variable an agent is given.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EnvValue {
    /// A literal, non-secret value.
    Literal(String),
    /// The value of this variable in the worker's own environment.
    FromEnv(String),
}

/// How an agent is started: its name and its own argv, which Splinter does
/// not interpret.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AgentInvocation {
    /// The agent adapter, by the name the execution worker knows it by.
    pub name: String,
    /// The pinned agent version, when the recipe pins one.
    #[serde(default)]
    pub version: Option<String>,
    /// Arguments passed to the agent as they are, never through a shell.
    #[serde(default)]
    pub args: Vec<String>,
    /// Configuration files the arguments refer to, pinned by digest.
    #[serde(default)]
    pub files: Vec<FileRef>,
    /// The environment variables the agent is given; nothing else of the
    /// worker's environment reaches it.
    #[serde(default)]
    pub env: BTreeMap<String, EnvValue>,
    /// A system prompt file appended to the agent's own, when given.
    #[serde(default)]
    pub system_prompt: Option<FileRef>,
    /// A sven harness the agent runs in place of its own conversation,
    /// given the task's instruction as its `task` input (sven only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<FileRef>,
    /// A conversation the agent continues instead of starting the task
    /// afresh (sven only): a fork correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<Continuation>,
    /// Whether the agent serves its session live, for a person to follow
    /// and correct while it runs (sven's control socket). On unless turned
    /// off; an agent or sandbox that cannot serve one runs without it, and
    /// its attempt says why ([`super::attempt::LiveSession`]).
    #[serde(default = "live_by_default", skip_serializing_if = "is_live")]
    pub live: bool,
}

fn live_by_default() -> bool {
    true
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if signature
fn is_live(live: &bool) -> bool {
    *live
}

/// The result a kept call of a continued conversation is given instead of
/// being run again: an injected fault is the call's own failed result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinnedResult {
    /// The `tool_call_id` of a kept call the conversation holds a result for.
    pub call_id: String,
    /// What the model reads as the call's result.
    pub content: String,
    /// Whether the call failed, as an executed failure reaches the model.
    #[serde(default)]
    pub is_error: bool,
}

/// An earlier attempt's conversation, cut at a kept step, that an attempt
/// continues: its tool calls are run again in the fresh sandbox, so the
/// workspace is as the conversation left it, before the model goes on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Continuation {
    /// The kept conversation (an ATIF trajectory), pinned by digest.
    pub trace: FileRef,
    /// The user turn the continuation adds (guidance), or none: empty.
    #[serde(default)]
    pub prompt: String,
    /// Kept calls that are not run again, each given the result it names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned: Vec<PinnedResult>,
}

/// The wire protocol of a model connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
    /// OpenAI-compatible chat completions.
    Openai,
    /// Anthropic messages.
    Anthropic,
}

/// The model an agent is pointed at.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelBinding {
    /// The connection's name (`brain`, `hosted`).
    pub connection: String,
    /// The model id the endpoint serves.
    pub model: String,
    /// The wire protocol.
    pub protocol: Protocol,
    /// The endpoint, when the connection has one.
    #[serde(default)]
    pub url: Option<String>,
    /// The file holding the endpoint's credential, which the worker reads
    /// when it starts the attempt: never the credential itself, so a
    /// specification can be kept and compared without holding a secret.
    #[serde(default)]
    pub token_file: Option<String>,
    /// Headers of the agent's the gateway does not pass on to this
    /// endpoint (one of [`FORWARDED_HEADERS`]); empty for most.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drop_headers: Vec<String>,
    /// The agent runtime's driver for this endpoint when it is not the
    /// protocol's generic one: `brain` for a brain server, whose sampling
    /// controls (a request's seed) and policy trace the runtime then
    /// honours. Unset, the protocol's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
}

/// The driver an agent runtime reaches a brain server with.
pub const BRAIN_DRIVER: &str = "brain";

/// The connection a recipe's `brain:` model role binds to: the brain
/// endpoints Splinter itself holds the key of.
pub const BRAIN_CONNECTION: &str = "brain";

/// The agent's own headers the worker's gateway passes on to an Anthropic
/// endpoint; a connection may drop any of them.
pub const FORWARDED_HEADERS: &[&str] = &["anthropic-version", "anthropic-beta"];

impl ModelBinding {
    /// `connection:model`, as a recipe writes it.
    #[must_use]
    pub fn reference(&self) -> String {
        format!("{}:{}", self.connection, self.model)
    }

    /// Whether the endpoint is on this machine: its host is `localhost` or a
    /// loopback address. A connection with no endpoint of its own (a
    /// provider's default) or one that does not parse is not local. Only what is local keeps what it is
    /// sent from leaving the machine.
    #[must_use]
    pub fn is_local(&self) -> bool {
        self.url.as_deref().is_some_and(endpoint_is_local)
    }
}

/// Whether the endpoint at `url` is on this machine: its host is `localhost`
/// or a loopback address. A URL that does not parse is not local.
#[must_use]
pub fn endpoint_is_local(url: &str) -> bool {
    let Ok(url) = url::Url::parse(url) else {
        return false;
    };
    // The parser the HTTP client connects with decides the host, so a
    // backslash, user information or percent escapes cannot make a remote
    // host read as loopback here.
    match url.host() {
        Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

#[cfg(test)]
mod binding_spec {
    use super::*;

    fn at(url: Option<&str>) -> ModelBinding {
        ModelBinding {
            connection: "c".into(),
            model: "m".into(),
            protocol: Protocol::Openai,
            url: url.map(str::to_owned),
            token_file: None,
            drop_headers: Vec::new(),
            driver: None,
        }
    }

    /// Loopback endpoints are local, whatever the port, path or user
    /// information; a named host, a private address and a connection with
    /// no endpoint are not.
    #[test]
    fn only_a_loopback_endpoint_is_local() {
        for url in [
            "http://127.0.0.1:8990/v1",
            "http://localhost/v1",
            "https://user@LOCALHOST:1/v1",
            "http://[::1]:8990/v1",
            "http://127.1.2.3/v1",
            "http://[0:0:0:0:0:0:0:1]:80/v1",
        ] {
            assert!(at(Some(url)).is_local(), "{url}");
        }
        for url in [
            "https://example.invalid/v1",
            "http://10.0.0.5:8990/v1",
            "http://localhost.example.invalid/v1",
            "https://127.0.0.1.example.invalid/v1",
            "http://evil@example.invalid/127.0.0.1",
            "http://evil.com\\@127.0.0.1/",
            "http://127.0.0.1@evil.com/",
            "http://127.0.0.1:80@evil.com/",
            "http://localhost%2f@evil.com/",
            "not a url",
        ] {
            assert!(!at(Some(url)).is_local(), "{url}");
        }
        assert!(!at(None).is_local());
    }
}

/// What the agent's sandbox may reach on the network.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum NetworkMode {
    /// Only the model gateway.
    #[default]
    ModelGatewayOnly,
    /// Nothing.
    None,
    /// The open network.
    Open,
}

/// A directory made visible inside the sandbox.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Mount {
    /// The pinned content: a product view directory, relative to the run.
    pub source: String,
    /// The digest of the content.
    pub digest: Digest,
    /// Where it appears in the sandbox (absolute).
    pub target: String,
    /// Mounted read-only.
    pub read_only: bool,
}

/// A toolchain the machine has, by the name an environment gives it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MachineMount {
    /// Its name, which the machine grants.
    pub name: String,
    /// Where it appears in the sandbox (absolute), read-only.
    pub target: String,
    /// The digest of the files that identify it on the machine that ran.
    pub identity: Digest,
}

/// The least isolation a sandbox must give.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Isolation {
    /// Any provider.
    #[default]
    Any,
    /// Filesystem writes and the network confined by the kernel (`confined`,
    /// or stronger).
    Confined,
    /// Process and filesystem isolation (`docker`, `userns`).
    Strong,
}

impl Isolation {
    /// Whether it is the default, which a spec leaves out.
    #[must_use]
    pub fn is_any(&self) -> bool {
        *self == Self::Any
    }
}

/// The sandbox the agent runs in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SandboxSpec {
    /// The execution backend's sandbox provider: `auto` (the strongest the
    /// machine has that honours the rest), `docker`, `userns`, `confined` or
    /// `proot`.
    pub provider: String,
    /// The image, pinned by digest, when the provider takes one.
    #[serde(default)]
    pub image: Option<String>,
    /// CPUs.
    #[serde(default)]
    pub cpus: Option<u32>,
    /// Memory in MiB.
    #[serde(default)]
    pub memory_mib: Option<u64>,
    /// The agent's wall-clock limit in seconds.
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
    /// What the sandbox may reach.
    #[serde(default)]
    pub network: NetworkMode,
    /// Extra directories.
    #[serde(default)]
    pub mounts: Vec<Mount>,
    /// The machine's toolchains, mounted read-only; where each is on this
    /// machine is the backend's to be told, never part of the spec.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub machine_mounts: Vec<MachineMount>,
    /// The least isolation the provider must give; left out when any.
    #[serde(default, skip_serializing_if = "Isolation::is_any")]
    pub isolation: Isolation,
}

/// The sandbox an attempt ran in, as its worker chose it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SandboxRecord {
    /// The provider.
    pub provider: String,
    /// What it enforced (`process-isolation`, `filesystem-isolation`,
    /// `filesystem-writes`, `network-policy`, `read-only-mounts`,
    /// `resource-limits`).
    pub guarantees: Vec<String>,
}

/// One attempt at one slot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutionSpec {
    /// Always [`EXECUTION_SCHEMA`].
    pub schema: String,
    /// The logical slot this attempt fills.
    pub slot: SlotKey,
    /// The physical attempt's number for the slot, from 0.
    pub attempt: u32,
    /// The task.
    pub task: TaskRef,
    /// The task's directory, relative to the run's pinned task tree.
    pub task_dir: String,
    /// How to start the agent.
    pub agent: AgentInvocation,
    /// The model, unless the agent brings its own.
    #[serde(default)]
    pub model: Option<ModelBinding>,
    /// The sandbox.
    pub sandbox: SandboxSpec,
    /// The attempt's seed.
    pub seed: u64,
    /// The run's per-trial budget.
    #[serde(default)]
    pub budget: Option<RunBudget>,
    /// The task's timeout policy.
    #[serde(default)]
    pub timeout_policy: TimeoutPolicy,
}

/// Why a specification is refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpecError {
    /// The agent has no name.
    #[error("the agent has no name")]
    NoAgent,
    /// A literal environment value under a credential-like name.
    #[error("environment variable {0} looks like a credential; name the variable it is read from instead")]
    LiteralSecret(String),
    /// A path that escapes its root.
    #[error("path {0:?} is not a plain relative path")]
    BadPath(String),
    /// A mount target that is not absolute.
    #[error("mount target {0:?} is not an absolute path")]
    BadTarget(String),
    /// Something else is wrong.
    #[error("{0}")]
    Invalid(String),
}

/// Words a credential's variable name holds: an API key, token, secret,
/// password, authentication socket or cookie.
pub const CREDENTIAL_MARKERS: [&str; 8] = [
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
];

/// Prefixes of the variables providers keep credentials in.
pub const CREDENTIAL_PREFIXES: [&str; 6] = ["AWS_", "GOOGLE_", "AZURE_", "GITHUB_", "GH_", "HF_"];

/// Whether a variable name reads as a credential: the one rule the
/// controller (a literal under such a name is refused in a specification),
/// the sandbox (such a variable never reaches a command) and the execution
/// worker (`spec.py`, held to these lists by its own test) apply. A name is
/// a heuristic, not a proof: a secret under an innocuous name passes.
#[must_use]
pub fn credential_like(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    CREDENTIAL_MARKERS.iter().any(|m| upper.contains(m))
        || CREDENTIAL_PREFIXES.iter().any(|p| upper.starts_with(p))
}

impl ExecutionSpec {
    /// Check the invariants a worker relies on.
    ///
    /// # Errors
    /// The first violation found.
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.schema != EXECUTION_SCHEMA {
            return Err(SpecError::Invalid(format!(
                "schema {:?} is not {EXECUTION_SCHEMA}",
                self.schema
            )));
        }
        if self.agent.name.trim().is_empty() {
            return Err(SpecError::NoAgent);
        }
        for (name, value) in &self.agent.env {
            if matches!(value, EnvValue::Literal(_)) && credential_like(name) {
                return Err(SpecError::LiteralSecret(name.clone()));
            }
        }
        let files = self
            .agent
            .files
            .iter()
            .chain(self.agent.system_prompt.iter());
        for path in files.map(|f| &f.path).chain([&self.task_dir]) {
            if !plain_relative(path) {
                return Err(SpecError::BadPath(path.clone()));
            }
        }
        for mount in &self.sandbox.mounts {
            if !plain_relative(&mount.source) {
                return Err(SpecError::BadPath(mount.source.clone()));
            }
            if !mount.target.starts_with('/') || mount.target.split('/').any(|s| s == "..") {
                return Err(SpecError::BadTarget(mount.target.clone()));
            }
        }
        if self.task.id != self.slot.task {
            return Err(SpecError::Invalid(format!(
                "slot names task {} and the spec carries task {}",
                self.slot.task, self.task.id
            )));
        }
        Ok(())
    }
}
