// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow from anywhere without being able to
// change them, for its clients. If your team needs expertise in read-only
// status services for machine-learning jobs, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The read-only status endpoint: a run's (or a whole project's) state over
//! HTTP, as the same JSON the query verbs print, for a reader on another
//! host than the controller's, and for a platform that drives a project
//! from outside.
//!
//! **Read-only.** Every route is a `GET` of a query; nothing a request
//! names can change a run. Control stays with the command-line verbs.
//!
//! **Authorised.** Each endpoint has a bearer token, generated when it
//! starts and written, `0600`, next to what it serves (a run's
//! [`TOKEN_FILE`]); a reader that can read the file can read the endpoint.
//! The token is compared in constant time.
//!
//! **Bound to loopback** unless another address is given, and served over
//! TLS at any other address ([`Bind::tls`]), under an authority made for
//! the endpoint whose certificate is published beside the token and whose
//! key is discarded once the endpoint's certificate is issued
//! ([`ServerTls`]); a reader trusts that authority alone ([`Authority`]).
//! Plaintext beyond loopback is served only when it is allowed explicitly.
//!
//! **Bounded and confined.** The request head, the number of requests at
//! once and per second are limited ([`Limits`]); a run is named by its
//! place in the project, never by a path, and every stage key or trace path
//! a query reads is confined to its run by the query itself.
//!
//! **Found through the run.** A run's endpoint is recorded in its
//! [`ENDPOINT_FILE`]: what was asked (so a controller restarted by
//! `project recover` serves it again) and where it answers now.

mod client;
mod http;
mod record;
mod routes;
mod serve;
mod tls;
mod token;

pub use client::{Client, MAX_ANSWER_BYTES};
pub use http::{decode, encode, serve_until, Answer, Handler, Limits, Request, Server};
pub use record::{Bind, EndpointRecord, Serving, AUTHORITY_FILE, ENDPOINT_FILE, TOKEN_FILE};
pub use routes::{PlanOf, ProjectSnapshot, Routes, RunsOf, API, JOBS_READ_LOCALLY, ROUTES};
pub use serve::{
    forget, publish_authority, request, serve_run, start, RunEndpoint, ALLOW_PLAINTEXT_STATUS,
};
pub use tls::{Authority, ServerTls};
pub use token::Token;

/// A project endpoint's bearer token, below the state root (`0600`).
pub const PROJECT_TOKEN_FILE: &str = "project-endpoint.token";

/// The certificate of the authority a project endpoint serves TLS under,
/// beside its token below the state root.
pub const PROJECT_AUTHORITY_FILE: &str = "project-endpoint.ca.pem";
