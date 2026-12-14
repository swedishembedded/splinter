// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning against a
// training service that serves each policy version it trains, for its
// clients. If your team needs expertise in streaming rollouts into a running
// policy-gradient job, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a streaming policy-gradient run takes complete groups while it
//! runs. Offered groups are queued and answered with the keys accepted and
//! those already held; a step trains once its tokens are queued, its groups
//! reported applied, every `publish_every` steps a version is published and
//! every checkpoint commits what was applied. A full queue is refused with
//! its allowance, a group of one rollout is refused as invalid, and a run
//! the server lost is a restart: the same run started again continues in the
//! next epoch and answers its committed keys as duplicates. Finishing trains
//! what is queued, commits it and ends the run.

#![allow(clippy::unwrap_used)]

use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use splinter_model::scripted::endpoint::ScriptedEndpoint;
use splinter_model::scripted::jobs::JobScript;
use splinter_model::scripted::stream::StreamScript;
use splinter_model::served_train::{
    ArtifactStore, Offered, Publish, StreamDoc, StreamError, StreamEvent, StreamJob, StreamSpec,
};

#[allow(dead_code)]
#[path = "support/served.rs"]
mod served;
use served::{endpoints, rig};

/// One record of rollout `rollout` of `group`, `tokens` policy tokens long.
fn record(group: &str, rollout: u32, reward: f64, tokens: usize) -> Value {
    json!({
        "reward": reward, "group": group, "rollout": format!("{group}/{rollout}"), "policy_version": 0,
        "messages": [
            {"role": "user", "content": "q", "train": false},
            {"role": "assistant", "content": "a", "train": true, "token_ids": vec![1; tokens],
             "behavior_logprobs": vec![-0.5; tokens]},
        ],
    })
}

/// A complete group of two rollouts of 5 tokens each.
fn group(key: &str) -> String {
    format!("{}\n{}\n", record(key, 0, 1.0, 5), record(key, 1, 0.0, 5))
}

fn spec(step_tokens: u64, queue_tokens: u64) -> StreamSpec {
    StreamSpec {
        base: "Qwen/Toy".into(),
        params: Map::from_iter([("estimator".to_string(), json!("clipped"))]),
        resume_key: Some("online-run".into()),
        checkpoint_every: Some(2),
        stream: StreamDoc {
            publish: Publish::Adapter("local/toy:splinter:online:v".into()),
            publish_every: 1,
            step_tokens,
            queue_tokens,
            max_staleness: Some(4),
            max_steps: None,
            top_k: None,
            retain_versions: None,
            start_adapter: None,
            start_weights: None,
        },
    }
}

/// Every event until `done` says it has seen enough.
fn events_until(job: &mut StreamJob, done: impl Fn(&[StreamEvent]) -> bool) -> Vec<StreamEvent> {
    let started = Instant::now();
    let mut seen = Vec::new();
    while !done(&seen) {
        assert!(started.elapsed() < Duration::from_secs(30), "{seen:?}");
        seen.extend(job.events().unwrap());
        std::thread::sleep(Duration::from_millis(20));
    }
    seen
}

fn committed(events: &[StreamEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Committed { groups, .. } => Some(groups.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

#[test]
fn groups_are_queued_trained_published_and_committed_and_a_full_queue_says_so() {
    let rig = rig();
    let script = JobScript::over(rig.store.clone());
    let paused = script.stream.paused.clone();
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let brain = endpoints(&service, &rig);
    // A step trains 10 tokens (one group); the queue holds 20.
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    assert_eq!((job.epoch(), job.version()), (1, 0));
    assert_eq!(job.published_as(), "local/toy:splinter:online:v");

    let taken = job.offer(&group("g0")).unwrap();
    assert!(
        matches!(&taken, Offered::Taken { accepted, .. } if accepted == &["g0"]),
        "{taken:?}"
    );
    let again = job.offer(&group("g0")).unwrap();
    assert!(
        matches!(&again, Offered::Taken { duplicates, .. } if duplicates == &["g0"]),
        "{again:?}"
    );
    let seen = events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Published { .. }))
    });
    assert!(seen
        .iter()
        .any(|e| matches!(e, StreamEvent::Applied { step: 1, groups, skipped: None } if groups == &["g0"])));
    assert!(seen
        .iter()
        .any(|e| matches!(e, StreamEvent::Step { frame } if frame["pg"]["policy_tokens"] == 10.0)));
    assert!(seen
        .iter()
        .any(|e| matches!(e, StreamEvent::Published { version: 1, .. })));

    let refused = job
        .offer(&format!("{}\n", record("solo", 0, 1.0, 5)))
        .unwrap_err();
    assert!(
        matches!(refused, StreamError::Refused(ref why) if why.contains("group_of_one")),
        "{refused}"
    );

    // The queue holds 20 tokens: a 30-token offer over a held step is refused.
    // The run holds its steps while the queue is filled.
    paused.store(true, std::sync::atomic::Ordering::SeqCst);
    let big = |key: &str| format!("{}\n{}\n", record(key, 0, 1.0, 15), record(key, 1, 0.0, 15));
    let _ = job.offer(&big("g1")).unwrap();
    let full = job.offer(&big("g2")).unwrap();
    assert!(
        matches!(full, Offered::Full { allowance: 0, .. }),
        "{full:?}"
    );
    paused.store(false, std::sync::atomic::Ordering::SeqCst);

    job.finish().unwrap();
    let seen = events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Done { .. }))
    });
    let mut all = committed(&seen);
    all.sort();
    assert_eq!(all, ["g0", "g1"], "{seen:?}");
}

#[test]
fn a_run_the_server_lost_is_a_restart_and_continues_in_the_next_epoch() {
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        stream: StreamScript {
            restart_at_step: Some(3),
            ..StreamScript::default()
        },
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 100)).unwrap();
    for key in ["a", "b"] {
        job.offer(&group(key)).unwrap();
    }
    // Two steps, a checkpoint at step 2: a and b committed.
    let seen = events_until(&mut job, |e| committed(e).len() == 2);
    assert_eq!(committed(&seen), ["a", "b"]);
    // The third step brings the server down before its checkpoint.
    job.offer(&group("c")).unwrap();
    let restarted = (0..200).find_map(|_| {
        std::thread::sleep(Duration::from_millis(20));
        job.events().err().or_else(|| job.offer(&group("d")).err())
    });
    assert!(
        matches!(restarted, Some(StreamError::Restarted(_))),
        "{restarted:?}"
    );

    let mut resumed = StreamJob::start(&brain, &spec(10, 100)).unwrap();
    assert_eq!(resumed.epoch(), 2);
    let answer = resumed
        .offer(&format!("{}{}{}", group("a"), group("b"), group("c")))
        .unwrap();
    let Offered::Taken {
        accepted,
        duplicates,
        ..
    } = answer
    else {
        panic!("{answer:?}")
    };
    assert_eq!(duplicates, ["a", "b"], "committed before the restart");
    assert_eq!(accepted, ["c"], "lost with the restart, taken again");
}

#[test]
fn a_run_is_ready_once_its_server_serves_its_policy_and_one_that_never_does_is_refused_by_name() {
    // A real server lists the run's policy only once its base has loaded and its first version is published:
    // rollouts drawn before then are answered "model not found".
    let rig = rig();
    let withheld = |after: Duration| {
        ScriptedEndpoint::start(vec![]).with_training(JobScript {
            stream: StreamScript {
                withhold_policy: Some(after),
                ..StreamScript::default()
            },
            ..JobScript::over(rig.store.clone())
        })
    };
    let service = withheld(Duration::from_millis(600));
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    let started = Instant::now();
    job.await_served(Duration::from_secs(30)).unwrap();
    assert!(
        started.elapsed() >= Duration::from_millis(300),
        "ready after {:?}, before the policy was served",
        started.elapsed()
    );
    // What the run reported while it was awaited is still reported.
    job.offer(&group("g0")).unwrap();
    let seen = events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Applied { .. }))
    });
    assert!(!seen.is_empty());

    let never = withheld(Duration::MAX);
    let brain = endpoints(&never, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    let refused = job.await_served(Duration::from_millis(500)).unwrap_err();
    assert!(
        refused.to_string().contains("local/toy:splinter:online:v"),
        "{refused}"
    );
}

#[test]
fn a_finished_runs_result_is_read_once_its_job_has_ended() {
    // brain answers 409 ("the job has not finished") while a finished run still writes its outputs: the receipts
    // of its last step can arrive before its result exists.
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        stream: StreamScript {
            result_pending: 3,
            ..StreamScript::default()
        },
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    job.offer(&group("g0")).unwrap();
    job.finish().unwrap();
    let outputs = job.result().unwrap();
    assert!(outputs["adapter_digest"].is_string(), "{outputs}");
}

#[test]
fn a_finish_the_server_does_not_answer_is_made_again() {
    // A connection the server closes as the finish is sent (an idle keep-alive it dropped) is no answer: the run
    // still holds its groups and ends only when it is told again.
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        stream: StreamScript {
            unanswered_calls: 2,
            ..StreamScript::default()
        },
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    job.offer(&group("g0")).unwrap();
    job.finish().unwrap();
    let seen = events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Done { .. }))
    });
    assert_eq!(committed(&seen), ["g0"], "{seen:?}");
    assert_eq!(
        service.jobs().stream_runs.finishes(),
        1,
        "the run was finished once"
    );
}

#[test]
fn a_hold_or_result_the_server_does_not_answer_is_asked_again() {
    // Both are idempotent: a hold sets whether a version is held, a result reads what the ended run wrote. A
    // connection closed under them (an idle keep-alive the server dropped) is asked again, as a finish is.
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        stream: StreamScript {
            unanswered_calls: 2,
            ..StreamScript::default()
        },
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    job.offer(&group("g0")).unwrap();
    assert!(job.hold(1, true).unwrap().ends_with("-v1"));
    job.finish().unwrap();
    let outputs = job.result().unwrap();
    assert!(outputs["adapter_digest"].is_string(), "{outputs}");
}

/// `spec` for a run that trains every weight and publishes them under `id`, keeping two versions served.
fn weights_spec(id: &str, resume_key: &str) -> StreamSpec {
    let mut spec = spec(10, 20);
    spec.resume_key = Some(resume_key.into());
    spec.stream.publish = Publish::Weights(id.into());
    spec.stream.retain_versions = Some(2);
    spec
}

#[test]
fn a_weights_run_serves_each_version_under_its_own_id_and_ends_with_a_checkpoint() {
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    let id = "Qwen/Toy:splinter:online:w";
    let mut job = StreamJob::start(&brain, &weights_spec(id, "weights-run")).unwrap();
    assert_eq!(job.published_as(), id);
    job.offer(&group("g0")).unwrap();
    let seen = events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Published { .. }))
    });
    let published = seen.iter().find_map(|e| match e {
        StreamEvent::Published {
            version_id,
            artifact_digest,
            ..
        } => Some((version_id.clone(), artifact_digest.clone())),
        _ => None,
    });
    assert_eq!(
        published,
        Some((Some(format!("{id}-v1")), None)),
        "a weights version is served under its own id and is no adapter in the store"
    );
    assert_eq!(job.hold(1, true).unwrap(), format!("{id}-v1"));
    job.finish().unwrap();
    events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Done { .. }))
    });
    let outputs = job.result().unwrap();
    let checkpoint = outputs["checkpoint_digest"].as_str().unwrap();
    let weights = outputs["weights_sha256"].as_str().unwrap();
    let dir = rig.dir.path().join("checkpoint");
    let files = ArtifactStore::open(&rig.store)
        .unwrap()
        .fetch_checkpoint(checkpoint, &dir)
        .unwrap();
    let names: Vec<&str> = files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["config.json", "model.safetensors"]);
    let hashed = splinter_core::digest::Digest::sha256_of_reader(
        std::fs::File::open(dir.join("model.safetensors")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        hashed.as_str(),
        weights,
        "the fetched weights are the ones the run reports"
    );
}

#[test]
fn a_weights_run_starts_from_a_version_the_server_serves_and_refuses_what_an_adapter_run_takes() {
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    let first = "Qwen/Toy:splinter:online:e0";
    let mut job = StreamJob::start(&brain, &weights_spec(first, "run")).unwrap();
    job.offer(&group("g0")).unwrap();
    events_until(&mut job, |e| {
        e.iter().any(|e| matches!(e, StreamEvent::Published { .. }))
    });
    let held = job.hold(1, true).unwrap();
    drop(job);

    let started = |mutate: &dyn Fn(&mut StreamSpec)| {
        let mut next = weights_spec("Qwen/Toy:splinter:online:e1", "run-e1");
        mutate(&mut next);
        StreamJob::start(&brain, &next).map(|job| job.published_as().to_string())
    };
    assert_eq!(
        started(&|s| s.stream.start_weights = Some(json!({"version": held}))).unwrap(),
        "Qwen/Toy:splinter:online:e1",
        "a held version is a start"
    );
    for (why, mutate) in [
        (
            "a version nobody serves",
            Box::new(|s: &mut StreamSpec| {
                s.stream.start_weights =
                    Some(json!({"version": "Qwen/Toy:splinter:online:nope-v9"}));
            }) as Box<dyn Fn(&mut StreamSpec)>,
        ),
        (
            "an adapter start",
            Box::new(|s| s.stream.start_adapter = Some(json!({"digest": "ab"}))),
        ),
        (
            "a rank",
            Box::new(|s| {
                s.params.insert("rank".into(), json!(8));
            }),
        ),
        (
            "a kl penalty",
            Box::new(|s| {
                s.params.insert("kl_beta".into(), json!(0.1));
            }),
        ),
    ] {
        let refused = started(&*mutate).unwrap_err();
        assert!(
            matches!(refused, StreamError::Failed(ref m) if m.contains("HTTP 400")),
            "{why}: {refused:?}"
        );
    }
    let mut adapter = spec(10, 20);
    adapter.stream.start_weights = Some(json!({"version": held}));
    let refused = StreamJob::start(&brain, &adapter).map(|_| ()).unwrap_err();
    assert!(
        matches!(refused, StreamError::Failed(ref m) if m.contains("start_weights")),
        "{refused:?}"
    );
}

#[test]
fn a_call_after_the_server_closed_an_idle_connection_is_answered_without_a_retry() {
    // brain's HTTP server closes a connection that idles between two calls. The client sits between two calls with
    // nothing polling the connection, so one the server closed must not be reused: the second hold is answered at
    // once, not after the client's wait before it sends an unanswered call again.
    const SERVER_IDLE_CLOSE: Duration = Duration::from_secs(3);
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        stream: StreamScript {
            idle_close: Some(SERVER_IDLE_CLOSE),
            ..StreamScript::default()
        },
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    job.offer(&group("g0")).unwrap();
    assert!(job.hold(1, true).unwrap().ends_with("-v1"));
    std::thread::sleep(SERVER_IDLE_CLOSE + Duration::from_millis(300));
    let asked = Instant::now();
    assert!(job.hold(1, false).unwrap().ends_with("-v1"));
    assert!(
        asked.elapsed() < Duration::from_millis(500),
        "the hold took {:?}: it was sent on a closed connection and sent again",
        asked.elapsed()
    );
}

/// A run dropped before it finished (its stage failed, or the run was
/// cancelled) cancels its job, so the server writes what it applied and lets
/// the card go; one that finished is left as it ended.
#[test]
fn a_run_dropped_before_it_finished_cancels_its_job_and_a_finished_one_does_not() {
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    drop(StreamJob::start(&brain, &spec(10, 20)).unwrap());
    assert!(
        service.jobs().was_cancelled(),
        "the dropped run's job was left running"
    );

    let rig = self::rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    let mut job = StreamJob::start(&brain, &spec(10, 20)).unwrap();
    job.finish().unwrap();
    drop(job);
    assert!(
        !service.jobs().was_cancelled(),
        "a finished run's job was cancelled"
    );
}
