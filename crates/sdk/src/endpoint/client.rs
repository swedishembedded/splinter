// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow from anywhere without being able to
// change them, for its clients. If your team needs expertise in read-only
// status services for machine-learning jobs, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A reader of a status endpoint: one `GET` per request, with the bearer
//! token, over TLS verified under the endpoint's authority when it serves
//! TLS, the answer bounded, read whole (one cut off is an error, never an
//! answer) and parsed as JSON.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::Value;

use super::http::encode;
use super::record::{EndpointRecord, AUTHORITY_FILE, TOKEN_FILE};
use super::tls::Authority;
use super::token::Token;

/// The largest answer read.
pub const MAX_ANSWER_BYTES: u64 = 64 * 1024 * 1024;

/// How long connecting, sending and each read may take.
const TIMEOUT: Duration = Duration::from_secs(30);

/// A reader of one endpoint. Two readers are equal when they reach the same
/// address with the same token the same way: a restarted endpoint has a new
/// token, so a reader of it is never mistaken for one of the endpoint before.
#[derive(Clone, Debug)]
pub struct Client {
    reach: String,
    token: Token,
    /// The authority its TLS is verified under; `None`, plaintext.
    authority: Option<Authority>,
}

impl Client {
    /// A reader of the plaintext endpoint at `reach` (`host:port`) with
    /// `token`.
    #[must_use]
    pub fn new(reach: &str, token: Token) -> Self {
        Self {
            reach: reach.to_owned(),
            token,
            authority: None,
        }
    }

    /// A reader of the TLS endpoint at `reach` (`host:port`) with `token`,
    /// trusting `authority` and nothing else.
    #[must_use]
    pub fn tls(reach: &str, token: Token, authority: Authority) -> Self {
        Self {
            reach: reach.to_owned(),
            token,
            authority: Some(authority),
        }
    }

    /// A reader of the endpoint the run in `run` records as serving, with
    /// the token beside it and, when it serves TLS, trusting the authority
    /// published beside that; `None` when no controller serves one.
    ///
    /// # Errors
    /// The record, the token or the authority of an endpoint that serves
    /// TLS cannot be read: such an endpoint is never read in plaintext.
    pub fn of_run(run: &Path) -> Result<Option<Self>, String> {
        let Some(serving) = EndpointRecord::read(run)?.and_then(|record| record.serving) else {
            return Ok(None);
        };
        let path = run.join(TOKEN_FILE);
        let token = Token::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Some(if serving.tls {
            Self::tls(
                &serving.reach(),
                token,
                Authority::read(&run.join(AUTHORITY_FILE))?,
            )
        } else {
            Self::new(&serving.reach(), token)
        }))
    }

    /// Whether it reads over TLS.
    #[must_use]
    pub fn is_tls(&self) -> bool {
        self.authority.is_some()
    }

    /// Where it connects.
    #[must_use]
    pub fn reach(&self) -> &str {
        &self.reach
    }

    /// The answer to `GET path?query`, parsed as `T`.
    ///
    /// # Errors
    /// The endpoint cannot be reached, refuses (with its reason), its
    /// answer is cut off before its length, or it answers with something
    /// that is not a `T`.
    pub fn get<T: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<T, String> {
        let value = self.get_value(path, query)?;
        serde_json::from_value(value).map_err(|e| format!("{}{path}: {e}", self.reach))
    }

    /// The answer to `GET path?query` as JSON.
    ///
    /// # Errors
    /// As [`Self::get`].
    pub fn get_value(&self, path: &str, query: &[(&str, String)]) -> Result<Value, String> {
        let at = |e: std::io::Error| format!("{}: {e}", self.reach);
        let tcp = self.connect()?;
        tcp.set_read_timeout(Some(TIMEOUT)).map_err(at)?;
        tcp.set_write_timeout(Some(TIMEOUT)).map_err(at)?;
        let mut stream: Box<dyn ReadWrite> = match &self.authority {
            None => Box::new(tcp),
            Some(authority) => Box::new(rustls::StreamOwned::new(
                authority.connect(&self.reach)?,
                tcp,
            )),
        };
        let mut target = path.to_owned();
        for (i, (key, value)) in query.iter().enumerate() {
            target.push(if i == 0 { '?' } else { '&' });
            target.push_str(&format!("{}={}", encode(key), encode(value)));
        }
        write!(
            stream,
            "GET {target} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
            self.reach,
            self.token.secret()
        )
        .map_err(at)?;
        stream.flush().map_err(at)?;
        let mut reader = BufReader::new(stream.take(MAX_ANSWER_BYTES + 64 * 1024));
        let mut status_line = String::new();
        reader.read_line(&mut status_line).map_err(at)?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .ok_or_else(|| format!("{}: not an HTTP answer", self.reach))?;
        let mut length = None;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).map_err(at)? == 0 || header.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':') {
                if name.trim().eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse::<u64>().ok();
                }
            }
        }
        if length.is_some_and(|n| n > MAX_ANSWER_BYTES) {
            return Err(format!(
                "{}{path}: the answer is larger than the {MAX_ANSWER_BYTES} bytes read",
                self.reach
            ));
        }
        let mut body = Vec::new();
        reader
            .take(length.unwrap_or(MAX_ANSWER_BYTES))
            .read_to_end(&mut body)
            .map_err(at)?;
        // A connection that drops mid-answer ends the body early: what came
        // is never taken for the answer.
        if let Some(expected) = length.filter(|n| (body.len() as u64) < *n) {
            return Err(format!(
                "{}{path}: the answer was cut off after {} of its {expected} bytes",
                self.reach,
                body.len()
            ));
        }
        let value: Value = serde_json::from_slice(&body)
            .map_err(|e| format!("{}{path}: the answer is not JSON: {e}", self.reach))?;
        if status == 200 {
            Ok(value)
        } else {
            let why = value["error"].as_str().unwrap_or("no reason given");
            Err(format!("{}{path}: {status}: {why}", self.reach))
        }
    }

    /// A connection to the first of `reach`'s addresses that answers.
    fn connect(&self) -> Result<TcpStream, String> {
        let mut last = None;
        for address in self
            .reach
            .to_socket_addrs()
            .map_err(|e| format!("{}: {e}", self.reach))?
        {
            match TcpStream::connect_timeout(&address, TIMEOUT) {
                Ok(stream) => return Ok(stream),
                Err(e) => last = Some(e),
            }
        }
        Err(match last {
            Some(e) => format!("{}: {e}", self.reach),
            None => format!("{}: names no address", self.reach),
        })
    }
}

impl PartialEq for Client {
    fn eq(&self, other: &Self) -> bool {
        self.reach == other.reach
            && self.token == other.token
            && self.authority.is_some() == other.authority.is_some()
    }
}

impl Eq for Client {}

/// A connection's byte stream, plain or TLS.
trait ReadWrite: Read + Write {}

impl<T: Read + Write> ReadWrite for T {}
