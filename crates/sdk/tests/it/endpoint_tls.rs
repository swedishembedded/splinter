// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow over a cluster's network without
// their status crossing it in the clear, for its clients. If your team
// needs expertise in securing read-only status services, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The status endpoint beyond loopback: it serves TLS under an authority
//! made for it, whose certificate (and only that) is published beside the
//! token; a reader that trusts that authority reads it, one that trusts
//! none or another is refused, the token is still required, and plaintext
//! is served there only when it is allowed explicitly.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use serde_json::Value;
use splinter_sdk::endpoint::{
    publish_authority, serve_run, Authority, Bind, Client, EndpointRecord, ServerTls, Token,
    AUTHORITY_FILE, TOKEN_FILE,
};

/// A run directory with a lock and nothing else.
fn a_run(dir: &Path) {
    std::fs::create_dir_all(dir.join("state")).unwrap();
    std::fs::write(dir.join("recipe.lock.json"), "{}").unwrap();
}

/// Every address of the host, so a reader on it reaches the endpoint by
/// the host's name.
fn beyond_loopback(allow_plaintext: bool) -> Bind {
    Bind {
        address: "0.0.0.0:0".parse().unwrap(),
        allow_plaintext,
    }
}

#[test]
fn beyond_loopback_a_reader_needs_the_published_authority_and_the_token() {
    let dir = tempfile::tempdir().unwrap();
    a_run(dir.path());
    assert!(beyond_loopback(false).tls());
    assert!(!Bind::loopback().tls());
    let served = serve_run(
        dir.path(),
        "localhost",
        None,
        Some(beyond_loopback(false)),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    let serving = served.serving().unwrap().clone();
    assert!(serving.tls, "{serving:?}");
    assert!(dir.path().join(AUTHORITY_FILE).is_file());

    // The reader the run's record makes trusts the published authority.
    let client = Client::of_run(dir.path()).unwrap().expect("served");
    let api: Value = client.get("/v1", &[]).unwrap();
    assert_eq!(api["scope"], "run", "{api}");

    // No key is kept beside what is served: only the authority's
    // certificate and the token.
    for entry in std::fs::read_dir(dir.path().join("state")).unwrap() {
        let text = std::fs::read_to_string(entry.unwrap().path()).unwrap_or_default();
        assert!(!text.contains("PRIVATE KEY"), "{text}");
    }

    let token = Token::read(&dir.path().join(TOKEN_FILE)).unwrap();
    let reach = serving.reach();
    let refused = Client::new(&reach, token.clone())
        .get_value("/v1", &[])
        .unwrap_err();
    assert!(!refused.contains("splinter.endpoint"), "{refused}");
    let another = ServerTls::issue("localhost", "0.0.0.0:0".parse().unwrap()).unwrap();
    let other = Authority::from_pem(another.authority_pem()).unwrap();
    assert!(
        Client::tls(&reach, token, other)
            .get_value("/v1", &[])
            .is_err(),
        "a reader trusting another authority is refused"
    );
    let ours = Authority::read(&dir.path().join(AUTHORITY_FILE)).unwrap();
    let unauthorised = Client::tls(&reach, Token::generate().unwrap(), ours)
        .get_value("/v1", &[])
        .unwrap_err();
    assert!(unauthorised.contains("401"), "{unauthorised}");

    drop(served);
    let record = EndpointRecord::read(dir.path()).unwrap().unwrap();
    assert_eq!(record.serving, None);
}

#[test]
fn plaintext_is_served_beyond_loopback_only_when_allowed() {
    let dir = tempfile::tempdir().unwrap();
    a_run(dir.path());
    assert!(!beyond_loopback(true).tls());
    let served = serve_run(
        dir.path(),
        "localhost",
        None,
        Some(beyond_loopback(true)),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    let serving = served.serving().unwrap().clone();
    assert!(!serving.tls, "{serving:?}");
    assert!(!dir.path().join(AUTHORITY_FILE).exists());
    let token = Token::read(&dir.path().join(TOKEN_FILE)).unwrap();
    let api: Value = Client::new(&serving.reach(), token)
        .get("/v1", &[])
        .unwrap();
    assert_eq!(api["api"], "splinter.endpoint/v1");
}

#[test]
fn a_record_that_says_tls_is_never_read_in_plaintext() {
    let dir = tempfile::tempdir().unwrap();
    a_run(dir.path());
    let served = serve_run(
        dir.path(),
        "localhost",
        None,
        Some(beyond_loopback(false)),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    std::fs::remove_file(dir.path().join(AUTHORITY_FILE)).unwrap();
    let refused = Client::of_run(dir.path()).unwrap_err();
    assert!(refused.contains("endpoint.ca.pem"), "{refused}");
    drop(served);
}

#[test]
fn an_endpoint_served_without_tls_leaves_no_authority_to_trust() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("endpoint.ca.pem");
    let tls = ServerTls::for_bind(&beyond_loopback(false), "localhost")
        .unwrap()
        .expect("beyond loopback serves TLS");
    publish_authority(Some(&tls), &path).unwrap();
    assert!(path.is_file());

    // A later plaintext endpoint at the same place removes what an earlier
    // TLS one published, and finding nothing to remove is no error.
    publish_authority(None, &path).unwrap();
    assert!(!path.exists());
    publish_authority(None, &path).unwrap();
}
