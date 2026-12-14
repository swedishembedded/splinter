// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow from anywhere without being able to
// change them, for its clients. If your team needs expertise in read-only
// status services for machine-learning jobs, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Starting an endpoint: a run's, beside its controller, and a project's.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use splinter_factory::plan::Plan;

use super::http::{Handler, Limits, Server};
use super::record::{Bind, EndpointRecord, Serving, AUTHORITY_FILE, TOKEN_FILE};
use super::tls::ServerTls;
use super::token::Token;
use crate::Error;

/// The flag that serves a run's endpoint beyond loopback in plaintext
/// instead of TLS.
pub const ALLOW_PLAINTEXT_STATUS: &str = "--allow-plaintext-status";

/// A run's endpoint while its controller serves it; dropping it stops the
/// endpoint and records that it no longer answers.
pub struct RunEndpoint {
    server: Option<Server>,
    run: PathBuf,
    record: EndpointRecord,
}

impl RunEndpoint {
    /// Where it answers.
    #[must_use]
    pub fn serving(&self) -> Option<&Serving> {
        self.record.serving.as_ref()
    }
}

impl Drop for RunEndpoint {
    fn drop(&mut self) {
        drop(self.server.take());
        self.record.serving = None;
        // Best effort: a record left saying it serves names an address
        // nothing answers on, which a reader treats as no endpoint.
        let _ = self.record.write(&self.run);
    }
}

/// Records that the run in `run` is served at `bind` by every controller
/// that carries it out, without serving it: what a run started as a
/// detached job is given, so its controller (and one `project recover`
/// starts later) serves it.
///
/// # Errors
/// The record cannot be written.
pub fn request(run: &Path, bind: Bind) -> Result<(), Error> {
    EndpointRecord::new(bind).write(run).map_err(Error::Refused)
}

/// Forgets that the run in `run` is to be served.
///
/// # Errors
/// The record exists but cannot be removed.
pub fn forget(run: &Path) -> Result<(), Error> {
    let path = run.join(super::record::ENDPOINT_FILE);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(Error::Refused(format!("{}: {e}", path.display()))),
    }
}

/// Serves the run in `run`, carried out under `plan`, while the result
/// lives, from the controller on the host `host`: at `asked` when given
/// (and recorded, so later controllers serve it too), else as the run's
/// record asks; `None` when neither asks. A fresh token is written to the
/// run's [`TOKEN_FILE`] (`0600`), beyond loopback the certificate of a
/// fresh authority to its [`AUTHORITY_FILE`] (unless plaintext is allowed),
/// and the address it answers on to its record. Running attempts' sessions
/// are read through the `sven` executable `sven` (the `sven` on `PATH` when
/// `None`).
///
/// # Errors
/// The address cannot be bound, the certificates cannot be issued, or the
/// token, the authority or the record cannot be written.
pub fn serve_run(
    run: &Path,
    host: &str,
    plan: Option<Plan>,
    asked: Option<Bind>,
    sven: Option<&Path>,
) -> Result<Option<RunEndpoint>, Error> {
    let refused = |why: String| Error::Refused(why);
    let mut record = match asked {
        Some(bind) => EndpointRecord::new(bind),
        None => match EndpointRecord::read(run).map_err(refused)? {
            Some(record) => record,
            None => return Ok(None),
        },
    };
    let token = Token::generate().map_err(|e| refused(format!("a token: {e}")))?;
    let token_path = run.join(TOKEN_FILE);
    std::fs::create_dir_all(run.join("state"))
        .and_then(|()| token.write(&token_path))
        .map_err(|e| refused(format!("{}: {e}", token_path.display())))?;
    let tls = ServerTls::for_bind(&record.requested, host).map_err(refused)?;
    let authority = run.join(AUTHORITY_FILE);
    publish_authority(tls.as_ref(), &authority).map_err(refused)?;
    let served_tls = tls.is_some();
    let mut routes = super::routes::Routes::run(run, host, plan);
    if let Some(sven) = sven {
        routes = routes.reaching_sessions_with(sven.to_path_buf());
    }
    let server = start(record.requested, tls, token, Arc::new(routes))?;
    record.serving = Some(Serving {
        address: server.address(),
        host: host.to_owned(),
        pid: std::process::id(),
        since: splinter_core::clock::unix_now(),
        tls: served_tls,
    });
    record.write(run).map_err(refused)?;
    Ok(Some(RunEndpoint {
        server: Some(server),
        run: run.to_path_buf(),
        record,
    }))
}

/// Publishes the certificate of the authority an endpoint serves TLS under
/// at `path`, or, for an endpoint served without TLS, removes one an
/// earlier endpoint published there: a reader of a plaintext endpoint has
/// nothing to trust.
///
/// # Errors
/// The certificate cannot be written, or a stale one cannot be removed.
pub fn publish_authority(tls: Option<&ServerTls>, path: &Path) -> Result<(), String> {
    if let Some(tls) = tls {
        return tls.publish(path);
    }
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Binds `bind` and answers with `handler` and `token`, over TLS under
/// `tls` when given, within the default limits.
///
/// # Errors
/// The address cannot be bound.
pub fn start(
    bind: Bind,
    tls: Option<ServerTls>,
    token: Token,
    handler: Arc<dyn Handler>,
) -> Result<Server, Error> {
    let listener = TcpListener::bind(bind.address)
        .map_err(|e| Error::Refused(format!("cannot listen on {}: {e}", bind.address)))?;
    Server::start(listener, token, handler, Limits::default(), tls)
        .map_err(|e| Error::Refused(format!("the endpoint on {}: {e}", bind.address)))
}
