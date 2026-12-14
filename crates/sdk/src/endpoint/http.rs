// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements small, bounded network services that expose
// long-running jobs to their operators without widening what can be reached,
// for its clients. If your team needs expertise in hardening embedded HTTP
// endpoints, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The endpoint's HTTP server: HTTP/1.1, one request per connection, `GET`
//! only, every answer JSON.
//!
//! Every limit is explicit ([`Limits`]): the request head is read up to a
//! bound and a request with a body is refused; a connection that does not
//! send its head in time is closed; at most so many requests are answered
//! at once and so many per second (a token bucket), the rest refused with
//! `503` and `429`. A request without the bearer token is refused with
//! `401` before anything is read for it; the token is compared in constant
//! time.
//!
//! Over TLS ([`ServerTls`]) the handshake is part of reading the head, so
//! it is bounded by the same time; a connection over the limit of requests
//! at once is closed without an answer, as answering it would take a
//! handshake on the accepting thread.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::tls::ServerTls;
use super::token::Token;

/// How much a server accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The most bytes of a request's line and headers.
    pub head_bytes: usize,
    /// How long a connection may take to send its request head, in all.
    pub read_timeout: Duration,
    /// How many requests are answered at once.
    pub concurrent: usize,
    /// How many requests are answered per second, on average.
    pub per_second: u32,
    /// How many requests may come at once after a quiet spell.
    pub burst: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            head_bytes: 8 * 1024,
            read_timeout: Duration::from_secs(10),
            concurrent: 16,
            per_second: 20,
            burst: 40,
        }
    }
}

/// One request, once it is authorised.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// The path, without its query.
    pub path: String,
    /// The query's parameters, percent-decoded, in order.
    pub query: Vec<(String, String)>,
}

impl Request {
    /// The first value of the parameter `name`.
    #[must_use]
    pub fn parameter(&self, name: &str) -> Option<&str> {
        self.query
            .iter()
            .find_map(|(key, value)| (key == name).then_some(value.as_str()))
    }
}

/// An answer: a status and a JSON body.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// The HTTP status.
    pub status: u16,
    /// The body.
    pub body: Value,
}

impl Answer {
    /// `200` with `body`.
    #[must_use]
    pub fn ok(body: Value) -> Self {
        Self { status: 200, body }
    }

    /// `status` with `{"error": why}`.
    #[must_use]
    pub fn refuse(status: u16, why: &str) -> Self {
        Self {
            status,
            body: json!({ "error": why }),
        }
    }
}

/// What answers authorised requests.
pub trait Handler: Send + Sync {
    /// The answer to `request`.
    fn answer(&self, request: &Request) -> Answer;
}

/// A server answering on a bound address, on a thread of its own, until it
/// is dropped.
pub struct Server {
    address: SocketAddr,
    stopping: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Server {
    /// Answers requests on `listener` that carry `token`, with `handler`,
    /// within `limits`, over TLS under `tls` when given, on a thread of its
    /// own.
    ///
    /// # Errors
    /// The listener's address cannot be read or the thread cannot start.
    pub fn start(
        listener: TcpListener,
        token: Token,
        handler: Arc<dyn Handler>,
        limits: Limits,
        tls: Option<ServerTls>,
    ) -> std::io::Result<Self> {
        let address = listener.local_addr()?;
        let stopping = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopping);
        let thread = std::thread::Builder::new()
            .name("splinter-endpoint".into())
            .spawn(move || {
                serve_until(
                    &listener,
                    &token,
                    handler.as_ref(),
                    limits,
                    tls.as_ref(),
                    &stop,
                );
            })?;
        Ok(Self {
            address,
            stopping,
            thread: Some(thread),
        })
    }

    /// The address it answers on.
    #[must_use]
    pub fn address(&self) -> SocketAddr {
        self.address
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        // The accepting thread waits in accept: a connection wakes it to see
        // that it is to stop.
        let _ = TcpStream::connect_timeout(&self.address, Duration::from_secs(1));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A token bucket: `per_second` tokens a second, up to `burst`.
struct Bucket {
    tokens: f64,
    at: Instant,
}

impl Bucket {
    fn full(limits: Limits) -> Self {
        Self {
            tokens: f64::from(limits.burst),
            at: Instant::now(),
        }
    }

    fn take(&mut self, limits: Limits) -> bool {
        let now = Instant::now();
        let earned = now.duration_since(self.at).as_secs_f64() * f64::from(limits.per_second);
        self.tokens = (self.tokens + earned).min(f64::from(limits.burst));
        self.at = now;
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

/// Answers requests on `listener` that carry `token`, with `handler`,
/// within `limits`, over TLS under `tls` when given, on this thread (each
/// request on one of its own), until `stopping` is set; returns once the
/// requests in flight are answered.
pub fn serve_until(
    listener: &TcpListener,
    token: &Token,
    handler: &dyn Handler,
    limits: Limits,
    tls: Option<&ServerTls>,
    stopping: &AtomicBool,
) {
    let busy = AtomicUsize::new(0);
    let bucket = Mutex::new(Bucket::full(limits));
    std::thread::scope(|scope| {
        for stream in listener.incoming() {
            if stopping.load(Ordering::SeqCst) {
                return;
            }
            let Ok(stream) = stream else {
                continue;
            };
            if busy.fetch_add(1, Ordering::SeqCst) >= limits.concurrent {
                busy.fetch_sub(1, Ordering::SeqCst);
                if tls.is_none() {
                    refuse_at_once(stream, &Answer::refuse(503, "too many requests at once"));
                }
                continue;
            }
            let (busy, bucket) = (&busy, &bucket);
            let spawned = std::thread::Builder::new()
                .name("splinter-endpoint-request".into())
                .spawn_scoped(scope, move || {
                    if let Ok(connection) = Connection::new(stream, tls) {
                        let _ = serve(token, handler, limits, bucket, connection);
                    }
                    busy.fetch_sub(1, Ordering::SeqCst);
                });
            if spawned.is_err() {
                // The request went with the thread that could not start.
                busy.fetch_sub(1, Ordering::SeqCst);
            }
        }
    });
}

/// Refuses a connection from the accepting thread without reading its
/// request: the answer is written (a client that does not read it holds the
/// thread a second at most), what the client sent so far is drained so
/// closing does not reset the connection under the answer, and it is
/// closed.
fn refuse_at_once(mut stream: TcpStream, answer: &Answer) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    let _ = respond(&mut stream, answer);
    let _ = stream.shutdown(std::net::Shutdown::Write);
    if stream.set_nonblocking(true).is_ok() {
        let mut sink = [0u8; 4096];
        for _ in 0..4 {
            match stream.read(&mut sink) {
                Ok(n) if n > 0 => {}
                _ => break,
            }
        }
    }
}

fn serve(
    token: &Token,
    handler: &dyn Handler,
    limits: Limits,
    bucket: &Mutex<Bucket>,
    mut stream: Connection,
) -> std::io::Result<()> {
    stream
        .socket()
        .tcp
        .set_write_timeout(Some(limits.read_timeout))?;
    // The head is read before any answer, so the answer is never reset by
    // a close with the request unread.
    let answer = match head(&mut stream, limits.head_bytes, limits.read_timeout) {
        Ok(head) => {
            let allowed = bucket
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(limits);
            if allowed {
                answer(token, handler, &head)
            } else {
                Answer::refuse(429, "too many requests")
            }
        }
        Err(refused) => refused,
    };
    respond(&mut stream, &answer)?;
    stream.close()
}

/// A request's line and headers.
struct Head {
    method: String,
    target: String,
    authorization: Option<String>,
    has_body: bool,
}

/// A connection's socket, read until a deadline when one is set: each read
/// waits only for what is left of it, so a client that sends its head (or
/// its side of a handshake) a byte at a time is cut off when the deadline
/// passes, not when it stops sending.
struct Socket {
    tcp: TcpStream,
    until: Option<Instant>,
}

impl Read for Socket {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if let Some(until) = self.until {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            self.tcp.set_read_timeout(Some(left))?;
        }
        self.tcp.read(buf)
    }
}

impl Write for Socket {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.tcp.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.tcp.flush()
    }
}

/// One request's connection: plain, or TLS over the socket.
enum Connection {
    Plain(Socket),
    Tls(Box<rustls::StreamOwned<rustls::ServerConnection, Socket>>),
}

impl Connection {
    fn new(tcp: TcpStream, tls: Option<&ServerTls>) -> std::io::Result<Self> {
        let socket = Socket { tcp, until: None };
        Ok(match tls {
            None => Self::Plain(socket),
            Some(tls) => {
                let server = tls.accept().map_err(std::io::Error::other)?;
                Self::Tls(Box::new(rustls::StreamOwned::new(server, socket)))
            }
        })
    }

    fn socket(&mut self) -> &mut Socket {
        match self {
            Self::Plain(socket) => socket,
            Self::Tls(stream) => &mut stream.sock,
        }
    }

    /// Ends the connection: over TLS, says so to the client first.
    fn close(&mut self) -> std::io::Result<()> {
        if let Self::Tls(stream) = self {
            stream.conn.send_close_notify();
            stream.flush()?;
        }
        Ok(())
    }
}

impl Read for Connection {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(socket) => socket.read(buf),
            Self::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for Connection {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(socket) => socket.write(buf),
            Self::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(socket) => socket.flush(),
            Self::Tls(stream) => stream.flush(),
        }
    }
}

/// Reads the head of a request, at most `limit` bytes of it, within
/// `timeout`.
fn head(stream: &mut Connection, limit: usize, timeout: Duration) -> Result<Head, Answer> {
    stream.socket().until = Some(Instant::now() + timeout);
    let head = read_head(stream, limit);
    stream.socket().until = None;
    head
}

fn read_head(stream: &mut Connection, limit: usize) -> Result<Head, Answer> {
    let bound = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut reader = BufReader::new(Read::by_ref(stream).take(bound));
    let mut read = 0usize;
    let mut line = |reader: &mut BufReader<_>| -> Result<String, Answer> {
        let mut text = String::new();
        let n = reader.read_line(&mut text).map_err(|e| match e.kind() {
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
                Answer::refuse(408, "the request head was not sent in time")
            }
            _ => Answer::refuse(400, "the request could not be read"),
        })?;
        read += n;
        if read > limit {
            return Err(Answer::refuse(431, "the request head is too large"));
        }
        if n > 0 && !text.ends_with('\n') {
            return Err(Answer::refuse(400, "the request ended inside its head"));
        }
        Ok(text)
    };
    let request_line = line(&mut reader)?;
    let mut parts = request_line.split_whitespace();
    let (method, target) = match (parts.next(), parts.next()) {
        (Some(method), Some(target)) => (method.to_owned(), target.to_owned()),
        _ => return Err(Answer::refuse(400, "not an HTTP request")),
    };
    let mut authorization = None;
    let mut has_body = false;
    loop {
        let header = line(&mut reader)?;
        if header.trim().is_empty() {
            break;
        }
        let Some((name, value)) = header.split_once(':') else {
            return Err(Answer::refuse(400, "a malformed header"));
        };
        let (name, value) = (name.trim(), value.trim());
        if name.eq_ignore_ascii_case("authorization") {
            authorization = Some(value.to_owned());
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            || (name.eq_ignore_ascii_case("content-length") && value != "0")
        {
            has_body = true;
        }
    }
    Ok(Head {
        method,
        target,
        authorization,
        has_body,
    })
}

fn answer(token: &Token, handler: &dyn Handler, head: &Head) -> Answer {
    let presented = head
        .authorization
        .as_deref()
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(str::trim);
    if !presented.is_some_and(|presented| token.matches(presented)) {
        return Answer::refuse(401, "a bearer token is required");
    }
    if head.method != "GET" {
        return Answer::refuse(405, "only GET is answered: the endpoint is read-only");
    }
    if head.has_body {
        return Answer::refuse(413, "a request has no body");
    }
    let (path, query) = head
        .target
        .split_once('?')
        .unwrap_or((head.target.as_str(), ""));
    let request = Request {
        path: decode(path),
        query: query
            .split('&')
            .filter(|pair| !pair.is_empty())
            .map(|pair| {
                let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
                (decode(key), decode(value))
            })
            .collect(),
    };
    handler.answer(&request)
}

fn respond(stream: &mut impl Write, answer: &Answer) -> std::io::Result<()> {
    let body = answer.body.to_string();
    let reason = match answer.status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let challenge = if answer.status == 401 {
        "WWW-Authenticate: Bearer\r\n"
    } else {
        ""
    };
    write!(
        stream,
        "HTTP/1.1 {} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{challenge}Cache-Control: no-store\r\nConnection: close\r\n\r\n",
        answer.status,
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// `text` percent-decoded (`+` is a space); a `%` not followed by two
/// hexadecimal digits stays as written.
#[must_use]
pub fn decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                match std::str::from_utf8(&bytes[i + 1..i + 3])
                    .ok()
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                {
                    Some(byte) => {
                        out.push(byte);
                        i += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            byte => out.push(byte),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `text` percent-encoded for a query value or a path segment: every byte
/// but an unreserved character.
#[must_use]
pub fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}
