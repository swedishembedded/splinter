// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: one model-reference syntax everywhere a command names a model.
//!
//! * `policy:<alias>` - the configured base, plus the adapter of the
//!   release the alias points at (`policy:default`, the champion, is the
//!   base alone before any release);
//! * `local:<checkpoint>[+<adapter>]` - a checkpoint path (absolute, or
//!   starting `./` or `../`) or a name in brain's model store, with an
//!   optional adapter (a file, or the name of one trained on the checkpoint);
//! * `remote:<provider>/<name>` - a model reached over the network, refused
//!   unless the one network opt-in is given.
//!
//! Every malformed reference is refused with an error naming what is wrong.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use splinter_core::model_ref::{ModelRef, RefError};
use splinter_model::{ModelSelection, RemoteModel};
use splinter_orchestrator::model_ref::resolve;
use splinter_orchestrator::Config;
use splinter_store::StateRoot;

fn config() -> Config {
    Config {
        factory: Default::default(),
        state_root: StateRoot::new("state"),
        jobs: Default::default(),
        model_store: PathBuf::from("/models"),
        policy_base: PathBuf::from("/models/Qwen/Qwen3-0.6B"),
        policy_context_tokens: None,
        allow_remote: false,
        command_env: BTreeMap::new(),
        working_dir: PathBuf::from("."),
        brain_binary: None,
        front_door_model: None,
        assistant_model: None,
        judge_model: None,
        bf16_base: false,
        remote_concurrency: 4,
        brain: None,
        brain_eval: None,
        brain_device: None,
        brain_backend: None,
        brain_max_batch: None,
        solve_deadline: splinter_orchestrator::config::DEFAULT_SOLVE_DEADLINE,
        coding_prompt: splinter_core::prompt::CodingPrompt::default(),
        min_calibration_controls: 2,
        workspace: Default::default(),
        thinking: None,
        served_temperature: None,
        served_top_p: None,
        served_top_k: None,
        served_seed: None,
        served_thinking_budget: None,
        build: Default::default(),
        cluster: Default::default(),
    }
}

fn parse(text: &str) -> Result<ModelRef, RefError> {
    text.parse()
}

#[test]
fn every_form_parses_and_prints_back() {
    for text in [
        "policy:default",
        "policy:staging-2",
        "local:/ckpt/Qwen3-0.6B",
        "local:Qwen/Qwen3-0.6B",
        "local:./ckpt+./train/adapter.safetensors",
        "local:Qwen/Qwen3-14B@4096",
        "local:./ckpt+a.safetensors@512",
        "remote:openrouter/z-ai/glm-5.3-flash",
    ] {
        assert_eq!(parse(text).unwrap().to_string(), text);
    }
    assert_eq!(parse("policy:default").unwrap(), ModelRef::policy_default());
    assert_eq!(
        parse("local:Qwen/Qwen3-0.6B+a.safetensors").unwrap(),
        ModelRef::Local {
            checkpoint: "Qwen/Qwen3-0.6B".into(),
            adapter: Some("a.safetensors".into()),
            context_tokens: None,
        }
    );
    assert_eq!(
        parse("remote:openrouter/z-ai/glm").unwrap(),
        ModelRef::Remote {
            provider: "openrouter".into(),
            name: "z-ai/glm".into(),
        }
    );
}

#[test]
fn malformed_references_are_refused_precisely() {
    let refused = |text: &str| parse(text).unwrap_err();
    assert!(matches!(refused(""), RefError::Empty));
    assert!(matches!(refused("Qwen3"), RefError::NoScheme { .. }));
    assert!(matches!(refused("gguf:x"), RefError::UnknownScheme { .. }));
    assert!(matches!(refused("policy:"), RefError::UnknownPolicy { .. }));
    for not_an_alias in ["policy:Champion", "policy:../x", "policy:2nd", "policy:a/b"] {
        assert!(
            matches!(refused(not_an_alias), RefError::UnknownPolicy { .. }),
            "{not_an_alias}"
        );
    }
    assert!(matches!(
        refused("local:"),
        RefError::EmptyCheckpoint { .. }
    ));
    assert!(matches!(
        refused("local:+a.safetensors"),
        RefError::EmptyCheckpoint { .. }
    ));
    assert!(matches!(
        refused("local:ckpt+"),
        RefError::EmptyAdapter { .. }
    ));
    assert!(matches!(refused("remote:"), RefError::RemoteShape { .. }));
    assert!(matches!(
        refused("remote:openrouter"),
        RefError::RemoteShape { .. }
    ));
    assert!(matches!(
        refused("remote:/glm"),
        RefError::RemoteShape { .. }
    ));
    assert!(matches!(
        refused("remote:openrouter/"),
        RefError::RemoteShape { .. }
    ));
    // The message says what the grammar is.
    let message = refused("Qwen3").to_string();
    assert!(message.contains("policy:default"), "{message}");
    assert!(message.contains("remote:<provider>/<name>"), "{message}");
}

#[test]
fn a_remote_model_is_refused_without_the_network_opt_in() {
    let remote = parse("remote:openrouter/z-ai/glm").unwrap();
    let refused = resolve(&remote, &config(), false, None).unwrap_err();
    assert!(matches!(refused, RefError::RemoteNotAllowed { .. }));
    let message = refused.to_string();
    assert!(message.contains("--allow-remote"), "{message}");

    let ModelSelection::Remote(model) = resolve(&remote, &config(), true, None).unwrap() else {
        panic!("a remote reference resolves to a remote model");
    };
    assert_eq!(model.spec, "openrouter/z-ai/glm");
    // Splinter holds no key: sven uses the one stored for the provider
    // (`sven auth set openrouter`), or a running brain server's own.
    assert_eq!(model.api_key, None, "the key is sven's to find");
    let brain = parse("remote:brain/qwen3").unwrap();
    let ModelSelection::Remote(model) = resolve(&brain, &config(), true, None).unwrap() else {
        panic!("remote");
    };
    assert_eq!(model.api_key, None);
    // The configuration's own opt-in counts the same as the flag.
    let opted_in = Config {
        allow_remote: true,
        ..config()
    };
    assert!(resolve(&remote, &opted_in, false, None).is_ok());
}

/// One definition of a stated reasoning setting: the run's, written by
/// `--thinking` into the configuration, or none. A configuration that wrote
/// nothing states nothing, so a server that is not this machine's is sent no
/// control for it.
#[test]
fn a_remote_model_states_its_reasoning_setting_only_where_the_configuration_wrote_one() {
    let remote = parse("remote:openai/qwen3").unwrap();
    let selected = |thinking: Option<bool>| {
        let config = Config {
            thinking,
            ..config()
        };
        let ModelSelection::Remote(model) = resolve(&remote, &config, true, None).unwrap() else {
            panic!("remote");
        };
        RemoteModel {
            base_url: Some("https://router.example/v1".into()),
            ..model
        }
    };
    assert_eq!(selected(None).thinking, None);
    assert!(!selected(None).sends_thinking_control());
    assert_eq!(selected(Some(true)).thinking, Some(true));
    assert!(selected(Some(true)).sends_thinking_control());
}

#[test]
fn local_references_resolve_to_weights() {
    let local = |text: &str| match resolve(&parse(text).unwrap(), &config(), false, None).unwrap() {
        ModelSelection::Local(weights) => weights,
        ModelSelection::Remote(_) => panic!("{text} is local"),
    };
    let policy = local("policy:default");
    assert_eq!(policy.base, PathBuf::from("/models/Qwen/Qwen3-0.6B"));
    assert_eq!(
        policy.adapter, None,
        "no release exists, so no champion adapter"
    );
    assert_eq!(
        local("local:Qwen/Qwen3-1.7B").base,
        PathBuf::from("/models/Qwen/Qwen3-1.7B"),
        "a bare name is looked up in the model store"
    );
    let pathed = local("local:./ckpt+train/adapter.safetensors");
    assert_eq!(pathed.base, PathBuf::from("./ckpt"));
    assert_eq!(
        pathed.adapter,
        Some(PathBuf::from("train/adapter.safetensors"))
    );
    assert_eq!(local("local:/abs/ckpt").base, PathBuf::from("/abs/ckpt"));

    // A policy reference carries the adapter of the release its alias was
    // resolved to; a local one ignores it.
    let champion = std::path::Path::new("/state/releases/ab/adapter.safetensors");
    let resolved = |text: &str| match resolve(
        &parse(text).unwrap(),
        &config(),
        false,
        Some(champion),
    )
    .unwrap()
    {
        ModelSelection::Local(weights) => weights,
        ModelSelection::Remote(_) => panic!("{text} is local"),
    };
    let pinned = resolved("policy:default");
    assert_eq!(pinned.base, PathBuf::from("/models/Qwen/Qwen3-0.6B"));
    assert_eq!(pinned.adapter.as_deref(), Some(champion));
    assert_eq!(resolved("local:/abs/ckpt").adapter, None);
}

#[test]
fn an_adapter_written_as_a_name_is_the_named_adapter_in_the_model_store() {
    let local = |text: &str| match resolve(&parse(text).unwrap(), &config(), false, None).unwrap() {
        ModelSelection::Local(weights) => weights,
        ModelSelection::Remote(_) => panic!("{text} is local"),
    };
    let named = local("local:Qwen/Qwen3-8B+maren");
    assert_eq!(named.base, PathBuf::from("/models/Qwen/Qwen3-8B"));
    assert_eq!(
        named.adapter,
        Some(PathBuf::from(
            "/models/Qwen/Qwen3-8B/adapters/local/maren/latest/adapter.brain.safetensors"
        ))
    );
    assert_eq!(
        local("local:Qwen/Qwen3-8B+maren:v2@4096").adapter,
        Some(PathBuf::from(
            "/models/Qwen/Qwen3-8B/adapters/local/maren/v2/adapter.brain.safetensors"
        ))
    );
    // A file is still a file: anything with a directory, an extension or a
    // leading dot is a path as written.
    for file in [
        "train/adapter.safetensors",
        "a.safetensors",
        "./maren",
        "/abs/maren",
    ] {
        assert_eq!(
            local(&format!("local:Qwen/Qwen3-8B+{file}")).adapter,
            Some(PathBuf::from(file)),
            "{file}"
        );
    }
}

#[test]
fn a_local_model_has_its_largest_context_unless_a_reference_limits_it() {
    let context_of =
        |text: &str| match resolve(&parse(text).unwrap(), &config(), false, None).unwrap() {
            ModelSelection::Local(weights) => weights.context_tokens,
            other => panic!("expected a local model, got {other:?}"),
        };
    assert_eq!(context_of("local:Qwen/Qwen3-14B"), None);
    assert_eq!(context_of("local:Qwen/Qwen3-14B@4096"), Some(4096));
    assert_eq!(context_of("policy:default"), None);
    let mut limited = config();
    limited.policy_context_tokens = Some(8192);
    assert!(matches!(
        resolve(&parse("policy:default").unwrap(), &limited, false, None).unwrap(),
        ModelSelection::Local(w) if w.context_tokens == Some(8192)
    ));
    assert!(matches!(
        parse("local:Qwen/Qwen3-14B@0").unwrap_err(),
        RefError::ZeroContext { .. }
    ));
    // An `@` not followed by digits is part of the path.
    assert_eq!(
        parse("local:./ckpt@v2").unwrap(),
        ModelRef::Local {
            checkpoint: "./ckpt@v2".into(),
            adapter: None,
            context_tokens: None,
        }
    );
}

#[test]
fn the_arms_of_an_exam_have_the_policys_context() {
    let mut limited = config();
    limited.policy_context_tokens = Some(8192);
    let context_of = |config: &Config, adapter: Option<&std::path::Path>| match resolve(
        &splinter_orchestrator::model_ref::arm(config, adapter),
        config,
        false,
        None,
    )
    .unwrap()
    {
        ModelSelection::Local(weights) => weights.context_tokens,
        other => panic!("expected a local model, got {other:?}"),
    };
    assert_eq!(context_of(&limited, None), Some(8192));
    assert_eq!(
        context_of(&limited, Some(std::path::Path::new("a.safetensors"))),
        Some(8192)
    );
    assert_eq!(context_of(&config(), None), None);
}
