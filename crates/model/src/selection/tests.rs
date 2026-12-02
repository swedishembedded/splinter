// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that reach their model
// only through a serving API, for its clients. If your team needs expertise
// in configuring model providers for repeatable agent attempts, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Specs of how a model selection is written into sven's configuration and
//! which request controls it carries.

use super::*;
use std::path::PathBuf;

#[test]
fn a_served_model_is_asked_to_answer_without_a_reasoning_block_and_greedily() {
    let config = served_config(
        "openai/m",
        "http://127.0.0.1:1/v1",
        "k",
        &ServedSampling {
            temperature: Some(0.0),
            ..ServedSampling::default()
        },
    )
    .unwrap();
    assert_eq!(
        config.model.driver_options["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(false)
    );
    assert_eq!(config.model.temperature, Some(0.0));
}

#[test]
fn an_openai_compatible_server_is_asked_whether_to_reason_only_where_it_is_ours_or_the_caller_says_so(
) {
    let control = |base_url: Option<&str>, thinking: bool, stated: bool| {
        let mut config = sven_sdk::config::Config::default();
        RemoteModel {
            spec: "openai/Qwen/Qwen3-8B".into(),
            base_url: base_url.map(str::to_owned),
            thinking: stated.then_some(thinking),
            ..RemoteModel::default()
        }
        .apply_to(&mut config)
        .unwrap();
        config.model.driver_options["chat_template_kwargs"]["enable_thinking"].clone()
    };
    // A server on this machine is always told, stated or not.
    for local in [
        "http://127.0.0.1:8996/v1",
        "http://localhost:8996/v1",
        "http://[::1]:8996/v1",
    ] {
        assert_eq!(
            control(Some(local), false, false),
            serde_json::json!(false),
            "{local}"
        );
        assert_eq!(
            control(Some(local), true, true),
            serde_json::json!(true),
            "{local}"
        );
    }
    // So is one on a private network, whose address names it: the guard against reasoning
    // that goes on after the control closed it applies there, so the control is sent.
    for lan in [
        "http://192.168.1.20:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://[fd00::1]:8000/v1",
    ] {
        assert_eq!(
            control(Some(lan), false, false),
            serde_json::json!(false),
            "{lan}"
        );
        assert_eq!(
            control(Some(lan), true, true),
            serde_json::json!(true),
            "{lan}"
        );
    }
    // A host on the same network addressed by name is taken to be hosted: it is told only
    // what the caller states.
    let named = Some("http://frobnicator.lan:8000/v1");
    assert!(control(named, false, false).is_null());
    assert_eq!(control(named, false, true), serde_json::json!(false));
    // A hosted API that refuses fields it does not know is told only what the caller
    // states: a connection's own setting or the run's `--thinking`.
    let hosted = Some("https://router.example/v1");
    assert!(control(hosted, false, false).is_null());
    assert_eq!(control(hosted, false, true), serde_json::json!(false));
    assert_eq!(control(hosted, true, true), serde_json::json!(true));
    // OpenAI's own API refuses a field its schema does not name, stated or not.
    assert!(control(None, false, true).is_null());
    assert!(control(Some("https://API.openai.com/v1"), true, true).is_null());
}

/// A server on the local network is held to closed reasoning at the default, as
/// one on this machine is, and only where it was sent the control that closes
/// it: the guard is a model not asked to think and a control that was sent, so
/// a failure never blames a control the server was not given.
#[test]
fn a_server_on_the_local_network_is_held_to_closed_reasoning_at_the_default() {
    let guarded = |base_url: Option<&str>, thinking: bool, stated: bool| {
        let model = RemoteModel {
            spec: "openai/Qwen/Qwen3-8B".into(),
            base_url: base_url.map(str::to_owned),
            thinking: stated.then_some(thinking),
            ..RemoteModel::default()
        };
        assert_eq!(
            model.guards_reasoning(),
            !model.thinks() && model.sends_thinking_control(),
            "{base_url:?}: the guard is the control sent to a model asked not to think"
        );
        model.guards_reasoning()
    };
    for lan in [
        "http://192.168.1.20:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://172.16.3.4/v1",
        "http://[fd00::1]:8000/v1",
        "http://127.0.0.1:8996/v1",
    ] {
        assert!(guarded(Some(lan), false, false), "{lan}");
        assert!(
            !guarded(Some(lan), true, true),
            "{lan}: reasoning is allowed"
        );
    }
    // A hosted API is held to it only where it was sent the control.
    let hosted = Some("https://router.example/v1");
    assert!(!guarded(hosted, false, false));
    assert!(guarded(hosted, false, true));
    assert!(!guarded(
        Some("http://frobnicator.lan:8000/v1"),
        false,
        false
    ));
    assert!(
        !guarded(None, false, true),
        "OpenAI's own API is not sent it"
    );
}

#[test]
fn a_model_served_on_this_machine_is_asked_for_no_reasoning_block_and_another_provider_is_not() {
    let mut config = sven_sdk::config::Config::default();
    let remote = |spec: &str| RemoteModel {
        spec: spec.to_string(),
        base_url: None,
        api_key: None,
        thinking: None,
        temperature: None,
        ..RemoteModel::default()
    };
    remote("brain/unsloth/Qwen3.8-27B-Q8_0")
        .apply_to(&mut config)
        .unwrap();
    assert_eq!(
        config.model.driver_options["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(false)
    );
    let mut other = sven_sdk::config::Config::default();
    remote("openrouter/z-ai/glm-5.3-flash")
        .apply_to(&mut other)
        .unwrap();
    assert!(other
        .model
        .driver_options
        .get("chat_template_kwargs")
        .is_none());
    // unless the configuration lets models reason
    let mut reasoning = sven_sdk::config::Config::default();
    RemoteModel {
        thinking: Some(true),
        ..remote("brain/unsloth/Qwen3.8-27B-Q8_0")
    }
    .apply_to(&mut reasoning)
    .unwrap();
    // and then the request says so rather than leave it to the server
    assert_eq!(
        reasoning.model.driver_options["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(true)
    );
}

#[test]
fn the_sampling_of_a_remote_model_rides_every_request_and_is_recorded() {
    let model = RemoteModel {
        spec: "brain/unsloth/Qwen3-8B".into(),
        temperature: Some(0.6),
        top_p: Some(0.95),
        top_k: Some(20),
        // seed: the request and the record must carry exactly this value
        seed: Some(16_022_413_115_216_019_911),
        thinking: Some(true),
        ..RemoteModel::default()
    };
    let mut config = sven_sdk::config::Config::default();
    model.apply_to(&mut config).unwrap();
    assert_eq!(config.model.temperature, Some(0.6));
    let options = &config.model.driver_options;
    assert!((options["top_p"].as_f64().unwrap() - 0.95).abs() < 1e-6);
    assert_eq!(options["top_k"], serde_json::json!(20));
    assert_eq!(options["seed"].as_u64(), Some(16_022_413_115_216_019_911));
    assert_eq!(options["chat_template_kwargs"]["enable_thinking"], true);
    // What was asked is kept with the attempt.
    let record = model.sampling_record();
    assert_eq!(record["top_k"], 20);
    assert_eq!(record["seed"].as_u64(), Some(16_022_413_115_216_019_911));
    assert_eq!(record["thinking"], true);
    // A model not given any is asked for none: the server's own settings.
    let mut plain = sven_sdk::config::Config::default();
    RemoteModel {
        spec: "brain/m".into(),
        ..RemoteModel::default()
    }
    .apply_to(&mut plain)
    .unwrap();
    for key in ["top_p", "top_k", "seed"] {
        assert!(plain.model.driver_options.get(key).is_none(), "{key}");
    }
}

#[test]
fn a_thinking_budget_is_sent_only_to_a_model_that_thinks_and_is_recorded() {
    let model = |thinking, thinking_budget| RemoteModel {
        spec: "brain/unsloth/Qwen3-8B".into(),
        thinking: Some(thinking),
        thinking_budget,
        ..RemoteModel::default()
    };
    let mut on = sven_sdk::config::Config::default();
    model(true, Some(1024)).apply_to(&mut on).unwrap();
    assert_eq!(on.model.driver_options["thinking_budget"], 1024);
    assert_eq!(
        on.model.driver_options["chat_template_kwargs"]["enable_thinking"],
        true
    );
    // Off: the budget has nothing to bound and is not sent.
    let mut off = sven_sdk::config::Config::default();
    model(false, Some(1024)).apply_to(&mut off).unwrap();
    assert!(off.model.driver_options.get("thinking_budget").is_none());
    // Unbounded thinking sends none either.
    let mut open = sven_sdk::config::Config::default();
    model(true, None).apply_to(&mut open).unwrap();
    assert!(open.model.driver_options.get("thinking_budget").is_none());
    // The record says what was asked, off or on.
    assert_eq!(
        model(true, Some(1024)).sampling_record()["thinking_budget"],
        1024
    );
    assert!(model(false, None).sampling_record()["thinking_budget"].is_null());
}

#[test]
fn a_served_model_carries_every_sampling_setting_it_is_given() {
    let config = served_config(
        "openai/m",
        "http://127.0.0.1:1/v1",
        "k",
        &ServedSampling {
            temperature: Some(0.7),
            top_p: Some(0.8),
            top_k: Some(20),
            // seed: the request must carry exactly this value
            seed: Some(7),
            thinking: true,
            thinking_budget: Some(1024),
        },
    )
    .unwrap();
    let options = &config.model.driver_options;
    assert_eq!(config.model.temperature, Some(0.7));
    assert_eq!(options["top_k"], serde_json::json!(20));
    assert!((options["top_p"].as_f64().unwrap() - 0.8).abs() < 1e-6);
    assert_eq!(options["seed"], serde_json::json!(7));
    assert_eq!(options["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(options["thinking_budget"], 1024);
}

#[test]
fn a_remote_model_is_told_the_context_window_its_server_reports() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().take(4) {
            let mut stream = stream.unwrap();
            let mut request = [0u8; 2048];
            let _ = stream.read(&mut request);
            let body = r#"{"object":"list","data":[{"id":"m","context_length":98304}]}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    let mut config = sven_sdk::config::Config::default();
    RemoteModel {
        spec: "brain/m".into(),
        base_url: Some(format!("http://127.0.0.1:{port}/v1")),
        api_key: Some("k".into()),
        thinking: None,
        temperature: None,
        ..RemoteModel::default()
    }
    .apply_to(&mut config)
    .unwrap();
    // from inside a runtime too: the probe has a thread of its own
    let provider = probed_provider(&config).unwrap();
    assert_eq!(provider.catalog_context_window(), Some(98_304));
}

#[test]
fn the_configured_temperature_is_asked_of_a_remote_model_and_otherwise_left_alone() {
    let model = |temperature| RemoteModel {
        spec: "brain/unsloth/Qwen3.8-27B-Q8_0".into(),
        base_url: None,
        api_key: None,
        thinking: None,
        temperature,
        ..RemoteModel::default()
    };
    let mut asked = sven_sdk::config::Config::default();
    model(Some(0.7)).apply_to(&mut asked).unwrap();
    assert_eq!(asked.model.temperature, Some(0.7));
    let mut default = sven_sdk::config::Config::default();
    let before = default.model.temperature;
    model(None).apply_to(&mut default).unwrap();
    assert_eq!(default.model.temperature, before);
}

#[test]
fn a_served_model_is_never_sent_a_structured_output_request_its_server_would_refuse() {
    // brain's server refuses `response_format` rather than ignore it; an explicit
    // null is "absent" to it, and keeps a typed call on its prompt-described schema.
    let config = served_config(
        "openai/m",
        "http://127.0.0.1:1/v1",
        "k",
        &ServedSampling::default(),
    )
    .unwrap();
    let options = config.model.driver_options.as_object().unwrap();
    assert!(options
        .get("response_format")
        .is_some_and(serde_json::Value::is_null));
    assert!(
        options.get("seed").is_none(),
        "no seed is sent unless given"
    );
}

#[test]
fn a_seed_given_to_a_served_model_is_sent_with_every_request_as_the_same_number() {
    let seed = u64::MAX - 6;
    let config = served_config(
        "openai/m",
        "http://127.0.0.1:1/v1",
        "k",
        &ServedSampling {
            temperature: Some(0.7),
            seed: Some(seed),
            ..ServedSampling::default()
        },
    )
    .unwrap();
    assert_eq!(config.model.driver_options["seed"].as_u64(), Some(seed));
}

fn local(adapter: Option<&str>) -> ModelSelection {
    ModelSelection::Local(LocalWeights {
        base: PathBuf::from("models/Qwen/Qwen3-0.6B"),
        adapter: adapter.map(PathBuf::from),
        context_tokens: Some(4096),
    })
}

/// One identity per model, whichever stage records it: the store's
/// org/model name, with the adapter's stem when one rides along.
#[test]
fn a_local_selection_is_named_by_its_checkpoint_and_adapter() {
    assert_eq!(local(None).identity(), "brain/Qwen/Qwen3-0.6B");
    assert_eq!(
        local(Some("train/t1/adapter.safetensors")).identity(),
        "brain/Qwen/Qwen3-0.6B+adapter"
    );
    let remote = ModelSelection::Remote(RemoteModel {
        spec: "openrouter/z-ai/glm-5.3-flash".into(),
        base_url: None,
        api_key: None,
        thinking: None,
        temperature: None,
        ..RemoteModel::default()
    });
    assert_eq!(remote.identity(), "openrouter/z-ai/glm-5.3-flash");
}

#[test]
fn a_remote_spec_without_a_provider_is_refused() {
    let mut config = sven_sdk::config::Config::default();
    let bare = RemoteModel {
        spec: "glm".into(),
        base_url: None,
        api_key: None,
        thinking: None,
        temperature: None,
        ..RemoteModel::default()
    };
    assert!(bare.apply_to(&mut config).is_err());
    let named = RemoteModel {
        spec: "openrouter/z-ai/glm".into(),
        base_url: Some("http://example.invalid/v1".into()),
        api_key: None,
        thinking: None,
        temperature: None,
        ..RemoteModel::default()
    };
    named.apply_to(&mut config).unwrap();
    assert_eq!(config.model.provider, "openrouter");
    assert_eq!(config.model.name, "z-ai/glm");
    assert_eq!(
        config.model.base_url.as_deref(),
        Some("http://example.invalid/v1")
    );
}
