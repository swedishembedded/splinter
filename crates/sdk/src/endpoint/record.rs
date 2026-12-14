// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow from anywhere without being able to
// change them, for its clients. If your team needs expertise in read-only
// status services for machine-learning jobs, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Where a run's endpoint is recorded: what was asked, kept so a restarted
//! controller serves it again, and where it answers while one does.

use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The record of a run's endpoint, below the run directory.
pub const ENDPOINT_FILE: &str = "state/endpoint.json";

/// The run endpoint's bearer token, below the run directory (`0600`).
pub const TOKEN_FILE: &str = "state/endpoint.token";

/// The schema tag of [`EndpointRecord`].
const SCHEMA: &str = "splinter.endpoint-record/1";

/// The address an endpoint is asked to bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bind {
    /// The address and port (port 0: any free one).
    pub address: SocketAddr,
    /// Whether an address beyond loopback may be bound although the
    /// endpoint speaks no TLS.
    pub allow_plaintext: bool,
}

impl Bind {
    /// Loopback, on any free port.
    #[must_use]
    pub fn loopback() -> Self {
        Self {
            address: SocketAddr::from(([127, 0, 0, 1], 0)),
            allow_plaintext: false,
        }
    }

    /// `Ok` when the address may be bound: a loopback address always, any
    /// other only with plaintext allowed (`flag` names how it is allowed).
    ///
    /// # Errors
    /// The address is not loopback and plaintext was not allowed.
    pub fn check(&self, flag: &str) -> Result<(), String> {
        if self.address.ip().is_loopback() || self.allow_plaintext {
            Ok(())
        } else {
            Err(format!(
                "{} is not a loopback address, and the endpoint speaks no TLS: its token \
                 and answers would cross the network in the clear; pass {flag} to serve \
                 it there anyway",
                self.address
            ))
        }
    }
}

/// Where an endpoint answers now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Serving {
    /// The address it is bound to.
    pub address: SocketAddr,
    /// The host it runs on, as its controller names it.
    pub host: String,
    /// The process serving it.
    pub pid: u32,
    /// When it started, in Unix seconds.
    pub since: u64,
}

impl Serving {
    /// The address a reader connects to: the bound one, or, for an
    /// unspecified one (`0.0.0.0`, `[::]`), the host's name with its port.
    #[must_use]
    pub fn reach(&self) -> String {
        if self.address.ip().is_unspecified() {
            format!("{}:{}", self.host, self.address.port())
        } else {
            self.address.to_string()
        }
    }
}

/// A run's endpoint record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointRecord {
    /// Always `splinter.endpoint-record/1`.
    pub schema: String,
    /// What was asked: every controller of the run serves it.
    pub requested: Bind,
    /// Where it answers, while a controller serves it.
    pub serving: Option<Serving>,
}

impl EndpointRecord {
    /// A record of `requested`, served nowhere yet.
    #[must_use]
    pub fn new(requested: Bind) -> Self {
        Self {
            schema: SCHEMA.to_owned(),
            requested,
            serving: None,
        }
    }

    /// The record of the run in `run`, when it has one.
    ///
    /// # Errors
    /// The record exists but cannot be read.
    pub fn read(run: &Path) -> Result<Option<Self>, String> {
        let path = run.join(ENDPOINT_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let record: Self =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if record.schema != SCHEMA {
            return Err(format!(
                "{}: schema {:?}, not {SCHEMA:?}",
                path.display(),
                record.schema
            ));
        }
        Ok(Some(record))
    }

    /// Writes the record into the run in `run`, replacing it whole.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn write(&self, run: &Path) -> Result<(), String> {
        let path = run.join(ENDPOINT_FILE);
        let temp = PathBuf::from(format!("{}.{}.tmp", path.display(), std::process::id()));
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        let written = std::fs::create_dir_all(run.join("state"))
            .and_then(|()| std::fs::File::create(&temp))
            .and_then(|mut file| file.write_all(&bytes).and_then(|()| file.sync_all()))
            .and_then(|()| std::fs::rename(&temp, &path));
        written.map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            format!("{}: {e}", path.display())
        })
    }
}
