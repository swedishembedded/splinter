// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements small, bounded network services that expose
// long-running jobs to their operators without widening what can be reached,
// for its clients. If your team needs expertise in hardening embedded HTTP
// endpoints, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The status endpoint's server over a real socket: a request without the
//! run's token is refused, an oversized or bodied request is refused, a
//! burst past the rate is refused, nothing but `GET` is answered, and an
//! address beyond loopback needs plaintext allowed.

#![allow(clippy::unwrap_used)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use splinter_sdk::endpoint::{Answer, Bind, Client, Handler, Limits, Request, Server, Token};

/// Echoes the path and parameters it was asked.
struct Echo;

impl Handler for Echo {
    fn answer(&self, request: &Request) -> Answer {
        Answer::ok(json!({ "path": request.path, "stage": request.parameter("stage") }))
    }
}

fn server(limits: Limits) -> (Server, Token) {
    let token = Token::generate().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = Server::start(listener, token.clone(), Arc::new(Echo), limits).unwrap();
    (server, token)
}

/// The raw answer to `request`: status and body.
fn send(address: SocketAddr, request: &[u8]) -> (u16, String) {
    let mut stream = TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    // A refusal may close the connection before all of it is sent.
    let _ = stream.write_all(request);
    let mut answer = String::new();
    let _ = stream.read_to_string(&mut answer);
    let status = answer
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body = answer
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_owned())
        .unwrap_or_default();
    (status, body)
}

#[test]
fn a_request_needs_the_token_and_gets_its_answer_with_it() {
    let (server, token) = server(Limits::default());
    let at = server.address();
    let (status, body) = send(at, b"GET /v1/run HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(status, 401, "{body}");
    let (status, _) = send(
        at,
        b"GET /v1/run HTTP/1.1\r\nAuthorization: Bearer 0000\r\n\r\n",
    );
    assert_eq!(status, 401);
    let wrong = format!("{}0", &token.secret()[1..]);
    let (status, _) = send(
        at,
        format!("GET /v1/run HTTP/1.1\r\nAuthorization: Bearer {wrong}\r\n\r\n").as_bytes(),
    );
    assert_eq!(status, 401);

    let client = Client::new(&at.to_string(), token.clone());
    let answer: serde_json::Value = client
        .get("/v1/run/trials", &[("stage", "rollouts/a b".to_owned())])
        .unwrap();
    assert_eq!(
        answer,
        json!({ "path": "/v1/run/trials", "stage": "rollouts/a b" })
    );

    let (status, body) = send(
        at,
        format!(
            "POST /v1/run HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Length: 0\r\n\r\n",
            token.secret()
        )
        .as_bytes(),
    );
    assert_eq!(status, 405, "{body}");
}

#[test]
fn an_oversized_request_or_one_with_a_body_is_refused() {
    let (server, token) = server(Limits::default());
    let at = server.address();
    let padding = "x".repeat(16 * 1024);
    let (status, _) = send(
        at,
        format!(
            "GET /v1/run HTTP/1.1\r\nAuthorization: Bearer {}\r\nX-Padding: {padding}\r\n\r\n",
            token.secret()
        )
        .as_bytes(),
    );
    assert_eq!(status, 431);
    let (status, _) = send(
        at,
        format!(
            "GET /v1/run HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Length: 5\r\n\r\nhello",
            token.secret()
        )
        .as_bytes(),
    );
    assert_eq!(status, 413);
}

/// A client that sends its head a byte at a time is cut off when the
/// head's time is up, not when it stops sending.
#[test]
fn a_head_sent_too_slowly_is_cut_off() {
    let limits = Limits {
        read_timeout: Duration::from_secs(1),
        ..Limits::default()
    };
    let (server, _token) = server(limits);
    let mut stream = TcpStream::connect(server.address()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_millis(200)))
        .unwrap();
    let began = std::time::Instant::now();
    let mut answer = Vec::new();
    // Drip until the server answers, then read the answer to its end.
    while answer.is_empty() && began.elapsed() < Duration::from_secs(20) {
        if stream.write_all(b"X-Drip: a\r\n").is_err() {
            break;
        }
        let mut buf = [0u8; 512];
        if let Ok(n) = stream.read(&mut buf) {
            if n == 0 {
                break;
            }
            answer.extend_from_slice(&buf[..n]);
        }
    }
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let _ = stream.read_to_end(&mut answer);
    let answer = String::from_utf8_lossy(&answer);
    assert!(answer.starts_with("HTTP/1.1 408"), "{answer:?}");
    assert!(
        began.elapsed() < Duration::from_secs(10),
        "{:?}",
        began.elapsed()
    );
}

#[test]
fn a_burst_past_the_rate_is_refused() {
    let limits = Limits {
        per_second: 1,
        burst: 3,
        ..Limits::default()
    };
    let (server, token) = server(limits);
    let client = Client::new(&server.address().to_string(), token);
    let refused = (0..10)
        .map(|_| client.get_value("/v1", &[]))
        .filter(|answer| answer.as_ref().is_err_and(|e| e.contains("429")))
        .count();
    assert!(refused >= 6, "{refused} of 10 refused");
}

#[test]
fn an_address_beyond_loopback_needs_plaintext_allowed() {
    let bind = |address: &str, allow_plaintext| Bind {
        address: address.parse().unwrap(),
        allow_plaintext,
    };
    assert!(bind("127.0.0.1:0", false).check("--allow").is_ok());
    assert!(bind("[::1]:0", false).check("--allow").is_ok());
    let refused = bind("0.0.0.0:8080", false).check("--allow").unwrap_err();
    assert!(refused.contains("--allow"), "{refused}");
    assert!(bind("0.0.0.0:8080", true).check("--allow").is_ok());
}
