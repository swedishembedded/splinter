// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements sandboxed agent environments whose
// isolation is never silently weakened, for its clients. If your team needs
// expertise in agent sandboxing, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Where an agent runs: an `environment.yaml` of the task repository.
//!
//! ```yaml
//! schema: splinter.environment/v1
//! sandbox:
//!   resources: { cpus: 2, memory_gb: 4, timeout: 10m }
//! mounts:
//!   - { source: knowledge/vim, target: /knowledge/vim, read_only: true }
//! machine_mounts:            # a toolchain this machine has, granted by name
//!   - { name: zephyr, target: /toolchains/zephyr }
//! network: { mode: model-gateway-only }
//! isolation: confined
//! image:                     # what a task written as a manifest runs in
//!   dockerfile: Dockerfile
//!   context: [vim_mcp.py]
//!   workspace: /workspace/repo
//! tools:
//!   - { name: vim, command: python3, args: [/usr/local/lib/vim_mcp.py] }
//! ```
//!
//! An environment states what the sandbox must enforce, not which sandbox:
//! its provider is `auto` unless it names one, and the execution worker
//! picks the strongest the machine has that enforces the network, the mounts
//! and the `isolation` it demands (`strong`: `docker` or `userns`;
//! `confined`: also `confined`, proot under kernel confinement; `any`: also
//! plain `proot`, a compatibility sandbox with an open network and no
//! read-only mounts). Each trial records the sandbox it ran in. A named
//! provider weaker than the isolation demanded, or plain proot asked for what
//! it cannot enforce, is refused here.

use serde::{Deserialize, Serialize};
use splinter_core::factory::execution::{Isolation, NetworkMode};

use crate::recipe::RecipeError;

/// The schema every environment file names.
pub const ENVIRONMENT_SCHEMA: &str = "splinter.environment/v1";

/// The sandbox providers the execution worker offers, and the strongest
/// isolation each gives (`auto`: chosen by the worker to meet the demand).
pub const PROVIDERS: &[(&str, Isolation)] = &[
    ("auto", Isolation::Strong),
    ("docker", Isolation::Strong),
    ("userns", Isolation::Strong),
    ("confined", Isolation::Confined),
    ("proot", Isolation::Any),
];

fn auto() -> String {
    "auto".into()
}

impl Default for Sandbox {
    fn default() -> Self {
        Self {
            provider: auto(),
            image: None,
            resources: Resources::default(),
        }
    }
}

/// Resources of the sandbox.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    /// CPUs.
    #[serde(default)]
    pub cpus: Option<u32>,
    /// Memory in GiB.
    #[serde(default)]
    pub memory_gb: Option<u64>,
    /// The agent's wall-clock limit: a whole number of seconds (`s`),
    /// minutes (`m`) or hours (`h`).
    #[serde(default)]
    pub timeout: Option<String>,
}

/// The sandbox section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sandbox {
    /// The provider; `auto` unless named.
    #[serde(default = "auto")]
    pub provider: String,
    /// The image, pinned by digest, when the provider takes one.
    #[serde(default)]
    pub image: Option<String>,
    /// Resources.
    #[serde(default)]
    pub resources: Resources,
}

/// A read-only or writable directory of the repository, visible in the
/// sandbox.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MountSetting {
    /// The directory, relative to the repository root.
    pub source: String,
    /// Where it appears in the sandbox.
    pub target: String,
    /// Read-only.
    #[serde(default = "yes")]
    pub read_only: bool,
}

/// A toolchain of the machine's, visible read-only in the sandbox.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineMountSetting {
    /// The name the machine grants it under.
    pub name: String,
    /// Where it appears in the sandbox.
    pub target: String,
}

fn yes() -> bool {
    true
}

/// The network section.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Network {
    /// What the sandbox may reach.
    #[serde(default)]
    pub mode: NetworkMode,
}

/// An environment file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Environment {
    /// Always [`ENVIRONMENT_SCHEMA`].
    pub schema: String,
    /// The sandbox; `auto` with no resources unless given.
    #[serde(default)]
    pub sandbox: Sandbox,
    /// Extra directories.
    #[serde(default)]
    pub mounts: Vec<MountSetting>,
    /// The machine's toolchains, by the name a machine grants them under
    /// (its `mounts:` section), read-only where they appear.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub machine_mounts: Vec<MachineMountSetting>,
    /// The network.
    #[serde(default)]
    pub network: Network,
    /// The isolation it demands.
    #[serde(default)]
    pub isolation: Isolation,
    /// The image a task written as a manifest runs in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<Image>,
    /// The tools every such task offers the agent: MCP servers over stdio.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
}

/// The image of the tasks written as manifests: a Dockerfile and its build
/// context beside the environment file; each task's initial files are copied
/// to `workspace`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    /// The Dockerfile, relative to the environment file.
    pub dockerfile: String,
    /// The files it copies, relative to the environment file.
    #[serde(default)]
    pub context: Vec<String>,
    /// Where a task's initial files are, and where the agent works.
    #[serde(default = "workspace")]
    pub workspace: String,
}

fn workspace() -> String {
    "/workspace/repo".into()
}

/// A tool the agent is offered: an MCP server the sandbox starts over stdio.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    /// Its name.
    pub name: String,
    /// The program, inside the image.
    pub command: String,
    /// Its arguments.
    #[serde(default)]
    pub args: Vec<String>,
}

fn rank(isolation: Isolation) -> u8 {
    match isolation {
        Isolation::Any => 0,
        Isolation::Confined => 1,
        Isolation::Strong => 2,
    }
}

fn level(isolation: Isolation) -> &'static str {
    match isolation {
        Isolation::Any => "any",
        Isolation::Confined => "confined",
        Isolation::Strong => "strong",
    }
}

impl Environment {
    /// Parse and check an environment file.
    ///
    /// # Errors
    /// The wrong shape or schema, an unknown provider, a provider weaker
    /// than the isolation demanded, a bad timeout or mount.
    pub fn parse(text: &str) -> Result<Self, RecipeError> {
        let env: Self = serde_yaml::from_str(text).map_err(|e| RecipeError(vec![e.to_string()]))?;
        let mut problems = Vec::new();
        if env.schema != ENVIRONMENT_SCHEMA {
            problems.push(format!(
                "schema is {:?}; expected {ENVIRONMENT_SCHEMA}",
                env.schema
            ));
        }
        match PROVIDERS
            .iter()
            .find(|(name, _)| *name == env.sandbox.provider)
        {
            None => problems.push(format!(
                "sandbox provider {:?} is not one of {:?}",
                env.sandbox.provider,
                PROVIDERS.iter().map(|(n, _)| *n).collect::<Vec<_>>()
            )),
            Some((name, gives)) if rank(*gives) < rank(env.isolation) => problems.push(format!(
                "{name} is weaker than the {} isolation the environment demands",
                level(env.isolation)
            )),
            Some(("proot", _)) if env.network.mode != NetworkMode::Open => problems.push(
                "proot cannot restrict the network; an environment on proot must say `network: { mode: open }`".into(),
            ),
            Some(("proot", _))
                if env.mounts.iter().any(|m| m.read_only) || !env.machine_mounts.is_empty() =>
            {
                problems.push(
                    "proot cannot make read-only mounts (a machine mount is read-only); leave the provider to `auto` or name a stronger one".into(),
                );
            }
            Some(_) => {}
        }
        if let Some(timeout) = &env.sandbox.resources.timeout {
            if let Err(problem) = seconds(timeout) {
                problems.push(problem);
            }
        }
        for mount in &env.mounts {
            if !splinter_core::factory::task::plain_relative(&mount.source) {
                problems.push(format!(
                    "mount source {:?} is not a plain relative path",
                    mount.source
                ));
            }
            if !mount.target.starts_with('/') || mount.target.split('/').any(|s| s == "..") {
                problems.push(format!(
                    "mount target {:?} is not an absolute path",
                    mount.target
                ));
            }
        }
        let mut named = std::collections::BTreeSet::new();
        for mount in &env.machine_mounts {
            if !splinter_core::factory::operation::plain_name(&mount.name)
                || !named.insert(&mount.name)
            {
                problems.push(format!(
                    "machine mount {:?} is not a plain name, or is named twice",
                    mount.name
                ));
            }
            if !mount.target.starts_with('/') || mount.target.split('/').any(|s| s == "..") {
                problems.push(format!(
                    "machine mount target {:?} is not an absolute path",
                    mount.target
                ));
            }
        }
        if let Some(image) = &env.image {
            for name in std::iter::once(&image.dockerfile).chain(&image.context) {
                if !splinter_core::factory::task::plain_relative(name)
                    || name.split('/').any(|p| p == "..")
                {
                    problems.push(format!(
                        "image file {name:?} is not a plain path beside the environment"
                    ));
                }
                if name == "workspace" || name.starts_with("workspace/") {
                    problems.push(format!(
                        "image file {name:?}: workspace/ holds each task's initial files"
                    ));
                }
            }
            if !image.workspace.starts_with('/') || image.workspace.split('/').any(|s| s == "..") {
                problems.push(format!(
                    "image workspace {:?} is not an absolute path",
                    image.workspace
                ));
            }
        }
        if problems.is_empty() {
            Ok(env)
        } else {
            Err(RecipeError(problems))
        }
    }

    /// The agent's wall-clock limit in seconds.
    #[must_use]
    pub fn timeout_seconds(&self) -> Option<u64> {
        self.sandbox
            .resources
            .timeout
            .as_deref()
            .and_then(|t| seconds(t).ok())
    }
}

/// `90`, `90s`, `10m` or `2h` in seconds.
///
/// # Errors
/// Anything else, or zero.
pub fn seconds(text: &str) -> Result<u64, String> {
    let (number, scale) = match text.trim().char_indices().last() {
        Some((i, 's')) => (&text.trim()[..i], 1),
        Some((i, 'm')) => (&text.trim()[..i], 60),
        Some((i, 'h')) => (&text.trim()[..i], 3600),
        _ => (text.trim(), 1),
    };
    match number.parse::<u64>() {
        Ok(n) if n > 0 => Ok(n * scale),
        _ => Err(format!(
            "timeout {text:?} is not a positive duration such as 90s, 10m or 2h"
        )),
    }
}
