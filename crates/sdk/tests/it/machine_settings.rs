// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements machine configuration that a team can edit
// from the command line and trust to stay valid, for its clients. If your
// team needs expertise in configuration tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: the factory takes this machine's connections and operator grants
//! from the one configuration file; the older separate files alone are
//! refused, not read.

#![allow(clippy::unwrap_used)]

use splinter_sdk::factory::machine_config;
use splinter_sdk::factory::{connections_of, grants_of, machine_of};
use splinter_sdk::Config;

fn config_in(dir: &std::path::Path) -> Config {
    let mut config = Config::from_env();
    config.factory.config = dir.join("config.yaml");
    config.working_dir = dir.to_path_buf();
    config
}

#[test]
fn connections_and_grants_are_read_from_the_one_file() {
    let dir = tempfile::tempdir().unwrap();
    let config = config_in(dir.path());
    let file = &config.factory.config;
    machine_config::set(
        file,
        "connections.brain",
        r#"{protocol: openai, url: "http://127.0.0.1:1/v1"}"#,
    )
    .unwrap();
    machine_config::set(file, "operators[exam.sealed]", "{network: true}").unwrap();
    let connections = connections_of(&config, dir.path()).unwrap();
    assert!(connections.bind(&"brain:m".parse().unwrap()).is_ok());
    assert!(grants_of(&config).unwrap().of("exam.sealed").network);
}

#[test]
fn the_older_files_alone_are_refused_naming_the_way_to_move_them() {
    let dir = tempfile::tempdir().unwrap();
    let config = config_in(dir.path());
    std::fs::write(
        dir.path().join("operators.yaml"),
        "schema: splinter.operator-grants/v1\ngrants:\n  exam: { network: true }\n",
    )
    .unwrap();
    let refused = grants_of(&config).unwrap_err().to_string();
    assert!(refused.contains("splinter config import"), "{refused}");
    assert!(connections_of(&config, dir.path()).is_err());
}

/// The width the command line names is one number: the machine a recipe is
/// resolved on schedules its model-asking fan-outs by it, as the models are
/// declared to decode that many requests together.
#[test]
fn the_width_the_command_line_names_reaches_the_machine_a_recipe_is_resolved_on() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config_in(dir.path());
    assert_eq!(
        machine_of(&config).unwrap().execution.attempts_per_endpoint,
        None
    );
    config.brain = Some(
        splinter_sdk::model::BrainEndpoints::new(vec!["http://127.0.0.1:1/v1".into()], "key")
            .unwrap()
            .with_attempt_concurrency(24),
    );
    assert_eq!(
        machine_of(&config).unwrap().execution.attempts_per_endpoint,
        Some(24)
    );
}

const BRAIN_ENDPOINT: &str = "http://127.0.0.1:9/v1";

fn with_brain_endpoint(mut config: Config) -> Config {
    config.brain =
        Some(splinter_sdk::model::BrainEndpoints::new(vec![BRAIN_ENDPOINT.into()], "key").unwrap());
    config
}

/// A task repository, beside the machine's configuration, holding `text` as
/// its connections file.
fn repository_with_connections(machine: &std::path::Path, text: &str) -> std::path::PathBuf {
    let repository = machine.join("repository");
    std::fs::create_dir_all(&repository).unwrap();
    std::fs::write(repository.join("connections.yaml"), text).unwrap();
    repository
}

/// A `brain` connection that names no server reaches the brain endpoint the
/// run uses, so the agent never finds a server by itself; another url-less
/// OpenAI-protocol connection still reaches OpenAI's own API.
#[test]
fn a_url_less_brain_connection_reaches_the_brain_endpoint_of_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let repository = repository_with_connections(
        dir.path(),
        "connections:\n  brain: { protocol: openai }\n  hosted: { protocol: openai }\n",
    );
    let config = with_brain_endpoint(config_in(dir.path()));
    let connections = connections_of(&config, &repository).unwrap();
    let url_of = |model: &str| connections.bind(&model.parse().unwrap()).unwrap().url;
    assert_eq!(url_of("brain:m").as_deref(), Some(BRAIN_ENDPOINT));
    assert_eq!(url_of("hosted:m"), None);
}

/// With no endpoint to take it from, a url-less `brain` connection is refused
/// at binding, naming it.
#[test]
fn a_url_less_brain_connection_without_a_brain_endpoint_is_refused_naming_it() {
    let dir = tempfile::tempdir().unwrap();
    let repository =
        repository_with_connections(dir.path(), "connections:\n  brain: { protocol: openai }\n");
    let connections = connections_of(&config_in(dir.path()), &repository).unwrap();
    let refused = connections
        .bind(&"brain:m".parse().unwrap())
        .unwrap_err()
        .to_string();
    assert!(refused.contains("connection brain"), "{refused}");
    assert!(refused.contains("--brain-endpoint"), "{refused}");
}

/// `--brain-endpoint` is the run's brain: it wins over the url the files give
/// the `brain` connection, and every other connection keeps its own url.
#[test]
fn the_brain_endpoint_wins_over_the_url_a_file_gives_the_brain_connection_only() {
    let dir = tempfile::tempdir().unwrap();
    let repository = repository_with_connections(
        dir.path(),
        "connections:\n  brain: { protocol: openai, url: \"http://127.0.0.1:8990/v1\" }\n  \
         hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    );
    let config = with_brain_endpoint(config_in(dir.path()));
    let connections = connections_of(&config, &repository).unwrap();
    let url_of = |model: &str| connections.bind(&model.parse().unwrap()).unwrap().url;
    assert_eq!(url_of("brain:m").as_deref(), Some(BRAIN_ENDPOINT));
    assert_eq!(
        url_of("hosted:m").as_deref(),
        Some("https://example.invalid/v1")
    );
}

/// Without `--brain-endpoint` a stated url is used as written.
#[test]
fn without_a_brain_endpoint_a_stated_url_is_used_as_written() {
    let dir = tempfile::tempdir().unwrap();
    let repository = repository_with_connections(
        dir.path(),
        "connections:\n  brain: { protocol: openai, url: \"http://127.0.0.1:8990/v1\" }\n",
    );
    let connections = connections_of(&config_in(dir.path()), &repository).unwrap();
    let binding = connections.bind(&"brain:m".parse().unwrap()).unwrap();
    assert_eq!(binding.url.as_deref(), Some("http://127.0.0.1:8990/v1"));
}
