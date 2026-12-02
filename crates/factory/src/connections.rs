// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model routing that keeps credentials out
// of experiment files, for its clients. If your team needs expertise in
// running agents against many model providers, you can procure our
// services by sending an email to info@swedishembedded.com.

//! How this installation reaches model providers: the `connections:` section
//! of the machine's `config.yaml` ([`crate::machine_config`]), layered over a
//! task repository's `connections.yaml`.
//!
//! ```yaml
//! connections:
//!   brain:  { protocol: openai, url: "http://127.0.0.1:8990/v1" }
//!   hosted: { protocol: openai, url: "https://example.invalid/v1", token: "file:/etc/splinter/hosted.key" }
//! ```
//!
//! A credential is only ever named by the file that holds it
//! (`file:/ABSOLUTE/PATH`, the key as its one word); a literal token in the
//! file is refused, so the file can be shared and recorded with a run.
//! Splinter reads no credential from its environment.
//!
//! The `brain` connection names no token: it is asked with the key Splinter
//! holds for its brain endpoints (`--brain-key-file`), which the execution
//! worker is given as a private file for the length of a batch
//! ([`crate::backend::HarborWorker::with_brain_key`]).
//!
//! A credential is the machine's to give. A task repository's
//! `connections.yaml` may name a connection's credential file as a shared
//! default, but such a connection is bound only when this machine's file
//! defines the connection too (its URL and its file then being the
//! machine's): otherwise a repository could have the gateway send any file
//! the controller can read to an endpoint of its choosing.

use std::collections::BTreeMap;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use splinter_core::factory::execution::{ModelBinding, Protocol, FORWARDED_HEADERS};

use crate::machine_config::MachineConfig;
use crate::recipe::ModelRef;

/// One connection: how a model provider is reached.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Connection {
    /// The wire protocol.
    pub protocol: Protocol,
    /// The endpoint.
    #[serde(default)]
    pub url: Option<String>,
    /// `file:/PATH`: the file holding the credential, its one word.
    #[serde(default)]
    #[schemars(regex(pattern = r"^file:/.+$"))]
    pub token: Option<String>,
    /// Headers of the agent's this endpoint does not take, which the
    /// worker's gateway drops (an endpoint that refuses `anthropic-beta`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drop_headers: Vec<String>,
    /// How many requests the server decodes together (a brain server's
    /// `--max-batch`): the most a run asks it at once, and the items a stage
    /// over its models runs at once. A server queues the requests past its
    /// slots without answering them, which a stage's deadlines and stall
    /// limits count as silence. Unstated, the width the host was started with
    /// (`--attempt-concurrency`), else the default. Scheduling only: it is no
    /// part of what a run pins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub slots: Option<u32>,
    /// Whether the models this connection reaches reason before they answer:
    /// every request carries the setting (a reasoning model's own default is
    /// to think, which spends a reply on its reasoning block). Unstated, the
    /// run's own setting (`--thinking`) decides, and a run that states none
    /// asks for no reasoning; stated, it overrides that for this connection. Part of what a run pins, since it
    /// changes what the models answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    /// Whether `thinking` is the no-reasoning setting written in for a run
    /// that stated none ([`Connections::with_default_thinking`]), which is
    /// not a setting anyone wrote. Never read from a file, and no part of
    /// what a run pins.
    #[serde(skip)]
    #[schemars(skip)]
    pub thinking_unstated: bool,
}

/// How a model is asked to reason, and whether its connection said so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thinking {
    /// Whether every request opens the model's reasoning block.
    pub on: bool,
    /// Whether the connection itself states it, not the run's default: a
    /// hosted API that refuses fields it does not know is sent the control
    /// only when it was stated.
    pub stated: bool,
}

/// Every connection of an installation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Connections {
    /// By name.
    #[serde(default)]
    pub connections: BTreeMap<String, Connection>,
    /// The files these were read from, or the ones looked for when none
    /// exists: what an unknown connection's error names. Not part of their
    /// identity.
    #[serde(skip)]
    pub looked_in: Vec<String>,
    /// Connections whose credential only a task repository names, with the
    /// machine file that would have to define them: refused when bound.
    #[serde(skip)]
    pub unvouched: BTreeMap<String, String>,
}

/// The server a URL reaches, as one key: scheme, host and port, lowercased,
/// with the scheme's default port made explicit, and `localhost` and the
/// loopback addresses `127.0.0.1` and `[::1]` as one host, then the path
/// without its trailing slash and without a final `/v1`, the base every
/// OpenAI-protocol URL ends in (a router may serve several backends on one host
/// under different paths, and each has slots and a limit of its own). Two
/// spellings of one server then share its slots and its endpoint limit.
/// A string that is not a `scheme://host` URL is its own key, unchanged.
#[must_use]
pub fn server_key(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let scheme = scheme.to_ascii_lowercase();
    let location = rest.split(['?', '#']).next().unwrap_or_default();
    let (authority, path) = location.split_once('/').unwrap_or((location, ""));
    let authority = authority
        .rsplit('@')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !port.contains(']') && port.chars().all(|c| c.is_ascii_digit()) => {
            (host.to_owned(), Some(port.to_owned()))
        }
        _ => (authority.clone(), None),
    };
    let host = match host.as_str() {
        "localhost" | "127.0.0.1" | "[::1]" => "localhost".to_owned(),
        _ => host,
    };
    let port = port.unwrap_or_else(|| match scheme.as_str() {
        "https" => "443".to_owned(),
        _ => "80".to_owned(),
    });
    let path = path.trim_end_matches('/');
    let path = match path.strip_suffix("v1") {
        Some("") => "",
        Some(parent) if parent.ends_with('/') => parent.trim_end_matches('/'),
        _ => path,
    };
    if path.is_empty() {
        format!("{scheme}://{host}:{port}")
    } else {
        format!("{scheme}://{host}:{port}/{path}")
    }
}

/// The connections file of a task repository: shared defaults (it can hold
/// no credential), each overridden by this machine's connection of the same
/// name.
pub const REPOSITORY_FILE: &str = "connections.yaml";

/// Why connections are refused or a model cannot be bound.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConnectionError {
    /// The file does not parse.
    #[error("connections: {0}")]
    Parse(String),
    /// A literal credential.
    #[error(
        "connection {0}: a token must be `file:/PATH` of the file holding the credential, never the credential itself"
    )]
    BadToken(String),
    /// A connection whose credential only a task repository names.
    #[error(
        "connection {connection} sends the credential in {file}, which only the task repository names; \
         a credential is the machine's to give: define {connection} in {machine}"
    )]
    Unvouched {
        /// The connection.
        connection: String,
        /// The file it would send.
        file: String,
        /// The machine's configuration file.
        machine: String,
    },
    /// A model names a connection that does not exist.
    #[error(
        "model {model} names connection {connection}, which no connections file defines ({looked_in})"
    )]
    Unknown {
        /// The model reference.
        model: String,
        /// The missing connection.
        connection: String,
        /// Where connections were read, or looked for.
        looked_in: String,
    },
}

/// The absolute path a `file:/PATH` token names; `None` for any other text,
/// a relative path included (it would mean the directory of whichever
/// process reads it).
fn token_path(token: &str) -> Option<&str> {
    token
        .strip_prefix("file:")
        .filter(|path| path.starts_with('/') && path.len() > 1)
}

impl Connections {
    /// Parse and check a connections file.
    ///
    /// # Errors
    /// Not the right shape, or a literal token.
    pub fn parse(text: &str) -> Result<Self, ConnectionError> {
        let parsed: Self =
            serde_yaml::from_str(text).map_err(|e| ConnectionError::Parse(e.to_string()))?;
        Self::validate(&parsed.connections)?;
        Ok(parsed)
    }

    /// Check `connections` by the rules of a connections file: every
    /// dropped header is one the gateway forwards, and every token is
    /// `file:/PATH`, never the credential itself.
    ///
    /// # Errors
    /// The first connection that breaks a rule.
    pub fn validate(connections: &BTreeMap<String, Connection>) -> Result<(), ConnectionError> {
        for (name, connection) in connections {
            if let Some(header) = connection
                .drop_headers
                .iter()
                .find(|h| !FORWARDED_HEADERS.contains(&h.as_str()))
            {
                return Err(ConnectionError::Parse(format!(
                    "connection {name} drops {header}, but the gateway forwards only {}",
                    FORWARDED_HEADERS.join(", ")
                )));
            }
            if let Some(token) = &connection.token {
                if token_path(token).is_none() {
                    return Err(ConnectionError::BadToken(name.clone()));
                }
            }
            if connection.slots == Some(0) {
                return Err(ConnectionError::Parse(format!(
                    "connection {name} has 0 slots; a server decodes at least one request"
                )));
            }
        }
        Self::one_slot_count_per_server(connections)
    }

    /// Connections to one URL share a server, and so its decode slots: they
    /// state the same number, or none.
    fn one_slot_count_per_server(
        connections: &BTreeMap<String, Connection>,
    ) -> Result<(), ConnectionError> {
        let mut first: BTreeMap<String, (&String, Option<u32>)> = BTreeMap::new();
        for (name, connection) in connections {
            let Some(url) = connection.url.as_deref() else {
                continue;
            };
            let server = server_key(url);
            match first.get(&server) {
                Some((other, slots)) if *slots != connection.slots => {
                    let say = |slots: &Option<u32>| {
                        slots.map_or("no slots".to_owned(), |n| format!("{n} slots"))
                    };
                    return Err(ConnectionError::Parse(format!(
                        "connections {other} and {name} both reach {url} and state different slots ({} and {}); a server has one number of decode slots",
                        say(slots),
                        say(&connection.slots)
                    )));
                }
                Some(_) => {}
                None => {
                    first.insert(server, (name, connection.slots));
                }
            }
        }
        Ok(())
    }

    /// The connections for a run of the task repository at `repository` on
    /// this machine: the repository's [`REPOSITORY_FILE`], each connection
    /// overridden by the one of the same name in the `connections:` section
    /// of `machine` (this machine's `config.yaml`). Either may be missing.
    ///
    /// # Errors
    /// A file exists but cannot be read, or is refused; the machine's file is
    /// absent while the older `connections.yaml` or `operators.yaml` beside
    /// it exist.
    pub fn layered(repository: &Path, machine: &Path) -> Result<Self, ConnectionError> {
        let in_file = |path: &Path, e: &dyn std::fmt::Display| {
            ConnectionError::Parse(format!("{}: {e}", path.display()))
        };
        let repository_file = repository.join(REPOSITORY_FILE);
        let mut layered = Self::default();
        let mut layers = Vec::new();
        match std::fs::read_to_string(&repository_file) {
            Ok(text) => {
                let found = Self::parse(&text).map_err(|e| in_file(&repository_file, &e))?;
                layers.push((repository_file, Some(found.connections), false));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                layers.push((repository_file, None, false));
            }
            Err(e) => return Err(in_file(&repository_file, &e)),
        }
        let config =
            MachineConfig::read(machine).map_err(|e| ConnectionError::Parse(e.to_string()))?;
        layers.push((machine.to_path_buf(), config.map(|c| c.connections), true));
        for (path, found, by_machine) in layers {
            let Some(found) = found else {
                layered.looked_in.push(format!("no {}", path.display()));
                continue;
            };
            for (name, connection) in &found {
                if by_machine {
                    layered.unvouched.remove(name);
                } else if connection.token.is_some() {
                    layered
                        .unvouched
                        .insert(name.clone(), machine.display().to_string());
                }
            }
            layered.connections.extend(found);
            layered.looked_in.push(format!("read {}", path.display()));
        }
        Ok(layered)
    }

    /// These connections with the run's own setting made each one's: a
    /// connection that states no `thinking` takes what the run states
    /// (`--thinking`), so the setting every model call is made with is in the
    /// connections a run pins. A run that states none asks for no reasoning
    /// (pinned as off) and states nothing: a connection's setting is stated
    /// when its file or the run wrote it, whatever its value.
    #[must_use]
    pub fn with_default_thinking(mut self, run: Option<bool>) -> Self {
        for connection in self.connections.values_mut() {
            if connection.thinking.is_none() {
                connection.thinking = Some(run.unwrap_or(false));
                connection.thinking_unstated = run.is_none();
            }
        }
        self
    }

    /// Whether the models reached through `connection` are asked with their
    /// reasoning open: what it states, else off.
    #[must_use]
    pub fn thinking_of(&self, connection: &str) -> bool {
        self.connections
            .get(connection)
            .and_then(|c| c.thinking)
            .unwrap_or(false)
    }

    /// How the models reached through `connection` are asked to reason.
    #[must_use]
    pub fn thinking_for(&self, connection: &str) -> Thinking {
        let found = self.connections.get(connection);
        Thinking {
            on: self.thinking_of(connection),
            stated: found.is_some_and(|c| c.thinking.is_some() && !c.thinking_unstated),
        }
    }

    /// The binding a worker needs for `model`.
    ///
    /// # Errors
    /// The model's connection is not defined.
    pub fn bind(&self, model: &ModelRef) -> Result<ModelBinding, ConnectionError> {
        let connection =
            self.connections
                .get(&model.connection)
                .ok_or_else(|| ConnectionError::Unknown {
                    model: model.to_string(),
                    connection: model.connection.clone(),
                    looked_in: if self.looked_in.is_empty() {
                        "the connections given".into()
                    } else {
                        self.looked_in.join("; ")
                    },
                })?;
        if let Some(machine) = self.unvouched.get(&model.connection) {
            return Err(ConnectionError::Unvouched {
                connection: model.connection.clone(),
                file: connection
                    .token
                    .as_deref()
                    .and_then(token_path)
                    .unwrap_or_default()
                    .to_owned(),
                machine: machine.clone(),
            });
        }
        Ok(ModelBinding {
            connection: model.connection.clone(),
            model: model.model.clone(),
            protocol: connection.protocol,
            url: connection.url.clone(),
            token_file: connection
                .token
                .as_deref()
                .and_then(token_path)
                .map(str::to_owned),
            drop_headers: connection.drop_headers.clone(),
            driver: None,
        })
    }
}
