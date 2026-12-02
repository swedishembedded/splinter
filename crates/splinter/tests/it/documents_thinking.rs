// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements document-learning pipelines whose model
// calls are asked the same way every time, for its clients. If your team
// needs expertise in running reasoning models in data pipelines without
// paying for their reasoning on every request, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: the one command asks every model call with the run's thinking
//! setting. The real binary, a scripted OpenAI-compatible endpoint that
//! records each request body, and the roles of a document run (student on the
//! `brain` connection, teacher and judge on another).

use crate::documents_cli::World;

/// Every model call of the run, whatever its role, is asked the same way:
/// with the reasoning block closed by default, so a reasoning model does not
/// spend its reply on thinking, and open under `--thinking`.
#[test]
fn every_model_call_carries_the_runs_thinking_setting() {
    for (flag, name, expected) in [(None, "off", false), (Some("--thinking"), "on", true)] {
        let world = World::new(&format!("thinking-{name}"), None);
        let mut args = world.learn(
            &world.root.join("out"),
            &["--param".into(), "train=false".into()],
        );
        args.extend(flag.map(str::to_owned));
        let (code, text) = world.run(&args);
        assert_eq!(code, 0, "{text}");
        let seen = world.endpoint.seen();
        assert!(seen.len() > 10, "a run asks many requests: {}", seen.len());
        let controls: Vec<_> = seen.iter().map(|request| request.thinking).collect();
        assert!(
            controls.iter().all(|c| *c == Some(expected)),
            "{name}: {controls:?}"
        );
    }
}

/// A thinking model's reasoning is paid for in the reply cap of the requests
/// that generate tasks: the cap of each request of a `--thinking` run is the
/// one of the run without the flag plus the reasoning allowance, so the reply
/// is not cut off by the thought that precedes it.
#[test]
fn a_thinking_run_asks_generation_the_reasoning_allowance_more_than_one_that_does_not() {
    let caps = |flag: Option<&str>, name: &str| -> Vec<u64> {
        let world = World::new(&format!("reasoning-room-{name}"), None);
        let mut args = world.learn(
            &world.root.join("out"),
            &["--param".into(), "train=false".into()],
        );
        args.extend(flag.map(str::to_owned));
        let (code, text) = world.run(&args);
        assert_eq!(code, 0, "{text}");
        let mut caps: Vec<u64> = world
            .endpoint
            .seen()
            .iter()
            .filter(|r| r.model == "org/teacher" && !r.last_user.contains("Reference material:"))
            .map(|r| {
                r.max_tokens
                    .expect("a generation request names its reply cap")
            })
            .collect();
        caps.sort_unstable();
        caps
    };
    let (off, on) = (caps(None, "off"), caps(Some("--thinking"), "on"));
    assert!(!off.is_empty(), "the run generated tasks");
    assert_eq!(off.len(), on.len(), "{off:?} against {on:?}");
    // The stage states no allowance: the default one, which this context holds.
    let allowance = splinter_knowledge::tasks::DEFAULT_REASONING_TOKENS;
    let wanted: Vec<u64> = off.iter().map(|cap| cap + allowance).collect();
    assert_eq!(on, wanted, "off {off:?}");
}

/// A server that ignores the control that closes reasoning and reasons anyway
/// would eat the reply cap of every call and leave replies cut off, which the
/// run would blame on its models; the call fails at once and the run says why.
#[test]
fn a_server_that_reasons_though_asked_not_to_fails_the_call_with_that_reason() {
    let world = World::new("reasons-anyway", None);
    world.endpoint.reason_despite_the_control();
    let args = world.learn(
        &world.root.join("out"),
        &["--param".into(), "train=false".into()],
    );
    let (code, text) = world.run(&args);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("ignores that control"), "{text}");
}
