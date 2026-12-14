// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The job record's specifications, against a stand-in brain that serves
//! jobs over HTTP: a job an earlier controller followed and left (killed
//! before it ended) is followed to its end by the next one, each of its
//! frames logged once and no run asked for again; a recorded job the server
//! no longer knows is asked for again, the record naming the new job while it
//! is followed.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use super::JOB_RECORD_FILE;
use crate::endpoint::BrainEndpoints;
use crate::served_train::{run_logged_action, JobTarget, PROGRESS_FILE};

const KEY: &str = "stand-in-key";

/// The frames every stand-in job streams: two stages, three steps.
fn frames() -> Vec<Value> {
    let mut frames = vec![
        json!({"type": "stage", "stage": "staging"}),
        json!({"type": "stage", "stage": "training"}),
    ];
    frames.extend(
        (1..=3).map(|s| json!({"type": "step", "step": s, "steps": 3, "loss": 1.0 / f64::from(s)})),
    );
    frames
}

/// What the stand-in was asked.
#[derive(Default)]
struct Asked {
    created: usize,
    forgotten: Vec<String>,
    /// Whether the record named the job when its events were asked for.
    recorded_while_followed: Vec<(String, bool)>,
}

/// A stand-in brain at `/v1` that knows the jobs `known` (and the one it
/// creates, `j-new`): each streams [`frames`], a progress event beside each,
/// then succeeds with `{"outputs": {"job": ID}}`. A job it does not know is
/// answered 404.
fn stand_in(known: &[&str], record: PathBuf) -> (String, Arc<Mutex<Asked>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Asked::default()));
    let jobs: Arc<Mutex<Vec<String>>> =
        Arc::new(Mutex::new(known.iter().map(|j| (*j).to_owned()).collect()));
    let seen = Arc::clone(&asked);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let head = read_head(&mut stream);
            let line = head.lines().next().unwrap_or_default().to_owned();
            let job_of = |rest: &str| rest.split(['/', ' ']).next().unwrap_or_default().to_owned();
            let (status, kind, body) = if line.starts_with("POST /v1/jobs ") {
                seen.lock().unwrap().created += 1;
                jobs.lock().unwrap().push("j-new".into());
                (
                    "202 Accepted",
                    "application/json",
                    json!({"id": "j-new"}).to_string(),
                )
            } else if let Some(rest) = line.strip_prefix("GET /v1/jobs/") {
                let job = job_of(rest);
                if !jobs.lock().unwrap().contains(&job) {
                    (
                        "404 Not Found",
                        "application/json",
                        json!({"error": {"message": "no such job"}}).to_string(),
                    )
                } else if rest.starts_with(&format!("{job}/events")) {
                    let named = std::fs::read_to_string(&record)
                        .is_ok_and(|text| text.contains(&format!("\"{job}\"")));
                    seen.lock()
                        .unwrap()
                        .recorded_while_followed
                        .push((job, named));
                    let mut sse = String::new();
                    for (i, frame) in frames().iter().enumerate() {
                        sse.push_str(&format!(
                            "id: {}\nevent: progress\ndata: {{}}\n\n",
                            2 * i + 1
                        ));
                        sse.push_str(&format!(
                            "id: {}\nevent: frame\ndata: {frame}\n\n",
                            2 * i + 2
                        ));
                    }
                    sse.push_str("id: 99\nevent: done\ndata: {\"status\":\"succeeded\"}\n\n");
                    ("200 OK", "text/event-stream", sse)
                } else if rest.starts_with(&format!("{job}/result")) {
                    (
                        "200 OK",
                        "application/json",
                        json!({"outputs": {"job": job}}).to_string(),
                    )
                } else {
                    (
                        "200 OK",
                        "application/json",
                        json!({"id": job, "status": "succeeded"}).to_string(),
                    )
                }
            } else if let Some(rest) = line.strip_prefix("DELETE /v1/jobs/") {
                seen.lock().unwrap().forgotten.push(job_of(rest));
                ("200 OK", "application/json", "{}".to_owned())
            } else {
                ("404 Not Found", "application/json", "{}".to_owned())
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (url, asked)
}

/// The request head, and its body read past (a creation's).
fn read_head(stream: &mut std::net::TcpStream) -> String {
    let mut bytes = Vec::new();
    let mut byte = [0u8; 1];
    while !bytes.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
        bytes.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&bytes).into_owned();
    let length = head
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|n| n.trim().parse::<usize>().unwrap_or(0))
        })
        .unwrap_or(0);
    let mut body = vec![0u8; length];
    let _ = stream.read_exact(&mut body);
    head
}

fn train(url: &str, dir: &Path) -> Value {
    let brain = BrainEndpoints::new(vec![url.to_owned()], KEY).unwrap();
    run_logged_action(
        &brain,
        dir,
        1,
        JobTarget::train("train"),
        &json!({"resume_key": "k"}),
        None,
        &mut |_| {},
    )
    .unwrap()
}

fn logged(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join(PROGRESS_FILE))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn a_job_an_earlier_controller_left_is_followed_to_its_end_each_frame_logged_once() {
    let dir = tempfile::tempdir().unwrap();
    let record = dir.path().join(JOB_RECORD_FILE);
    let (url, asked) = stand_in(&["j-left"], record.clone());
    // The killed controller logged two of its job's frames and was cut off
    // writing the third.
    let all = frames();
    let torn = all[2].to_string();
    std::fs::write(
        dir.path().join(PROGRESS_FILE),
        format!("{}\n{}\n{}", all[0], all[1], &torn[..torn.len() / 2]),
    )
    .unwrap();
    std::fs::write(
        &record,
        json!({"url": url, "id": "j-left", "frames_before": 0}).to_string(),
    )
    .unwrap();

    let outputs = train(&url, dir.path());

    assert_eq!(
        outputs["job"], "j-left",
        "the result is the job's it followed"
    );
    assert_eq!(logged(dir.path()), all, "the whole curve, each frame once");
    let asked = asked.lock().unwrap();
    assert_eq!(asked.created, 0, "the run was not asked for again");
    assert_eq!(asked.forgotten, ["j-left"], "the ended job is forgotten");
    assert!(!record.exists(), "an ended job leaves no record");
}

#[test]
fn a_recorded_job_the_server_forgot_is_asked_for_again_and_recorded_while_followed() {
    let dir = tempfile::tempdir().unwrap();
    let record = dir.path().join(JOB_RECORD_FILE);
    let (url, asked) = stand_in(&[], record.clone());
    let all = frames();
    std::fs::write(dir.path().join(PROGRESS_FILE), format!("{}\n", all[0])).unwrap();
    std::fs::write(
        &record,
        json!({"url": url, "id": "j-gone", "frames_before": 0}).to_string(),
    )
    .unwrap();

    let outputs = train(&url, dir.path());

    assert_eq!(outputs["job"], "j-new");
    let mut expected = vec![all[0].clone()];
    expected.extend(all.iter().cloned());
    assert_eq!(
        logged(dir.path()),
        expected,
        "the new job's frames follow the old ones"
    );
    let asked = asked.lock().unwrap();
    assert_eq!(asked.created, 1);
    assert_eq!(asked.recorded_while_followed, [("j-new".to_owned(), true)]);
    assert!(!record.exists());
}
