// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements machine configuration that a team can edit
// from the command line and trust to stay valid, for its clients. If your
// team needs expertise in configuration tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: the one machine file. Writes are validated against the typed schema
//! and leave the file byte-identical when refused; keys with dots are
//! addressed in brackets; the schema it prints accepts what the program
//! accepts and refuses a literal credential; the two older files are
//! imported, or refused when they are all there is.

use std::path::{Path, PathBuf};

use serde_json::json;
use splinter_factory::connections::Connections;
use splinter_factory::machine_config::{self as config, MachineConfig};

fn machine() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.yaml");
    (dir, path)
}

const BRAIN: &str = r#"{protocol: openai, url: "http://127.0.0.1:8990/v1"}"#;

#[test]
fn what_is_set_is_read_back_and_reset_removes_it() {
    let (_dir, path) = machine();
    assert!(!path.exists());
    assert_eq!(
        MachineConfig::load(&path).unwrap(),
        MachineConfig::default()
    );

    config::set(&path, "connections.brain", BRAIN).unwrap();
    config::set(&path, "connections.brain.token", "file:/run/keys/sven.key").unwrap();
    assert_eq!(
        config::get(&path, "connections.brain.url").unwrap(),
        json!("http://127.0.0.1:8990/v1")
    );
    assert_eq!(
        config::get(&path, "connections.brain.token").unwrap(),
        json!("file:/run/keys/sven.key")
    );
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(
        written.starts_with('#') && written.contains("splinter config"),
        "{written}"
    );

    assert!(config::reset(&path, "connections.brain.token").unwrap());
    assert!(config::get(&path, "connections.brain.token").is_err());
    assert!(!config::reset(&path, "connections.brain.token").unwrap());

    config::reset_all(&path).unwrap();
    assert_eq!(
        MachineConfig::load(&path).unwrap(),
        MachineConfig::default()
    );
}

#[test]
fn a_refused_write_leaves_the_file_byte_identical() {
    let (_dir, path) = machine();
    config::set(&path, "connections.brain", BRAIN).unwrap();
    let before = std::fs::read(&path).unwrap();
    let refusals = [
        ("connections.brain.token", "sk-literal-secret"),
        ("connections.brain.token", "env:SVEN_KEY"),
        ("connections.brain.token", "file:relative/key"),
        ("connections.brain.nonsense", "1"),
        ("connections.brain.protocol", "carrier-pigeon"),
        ("operators.exam", "{read: [relative/path]}"),
        ("operators.exam", "{env: [lower_case]}"),
        ("connections.brain.drop_headers", "[x-not-forwarded]"),
        ("elsewhere", "1"),
        ("connections.brain.url", "{unclosed"),
    ];
    for (key, value) in refusals {
        assert!(config::set(&path, key, value).is_err(), "{key}={value}");
        assert_eq!(std::fs::read(&path).unwrap(), before, "{key}={value}");
    }
    // Removing what a connection requires is a write the file refuses too.
    assert!(config::reset(&path, "connections.brain.protocol").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn a_key_with_dots_is_addressed_in_brackets() {
    let (_dir, path) = machine();
    config::set(
        &path,
        "operators[exam.sealed]",
        "{network: true, read: [/srv/sealed]}",
    )
    .unwrap();
    assert_eq!(
        config::get(&path, "operators[exam.sealed].network").unwrap(),
        json!(true)
    );
    assert_eq!(
        config::get(&path, "operators[exam.sealed].read").unwrap(),
        json!(["/srv/sealed"])
    );
    assert!(config::get(&path, "operators.exam.sealed").is_err());
    assert!(config::get(&path, "operators[exam.sealed").is_err());
}

#[test]
fn the_printed_schema_accepts_what_the_program_accepts_and_refuses_a_literal_token() {
    let schema = config::schema();
    let validator = jsonschema::validator_for(&schema).expect("a valid JSON Schema");
    let full = json!({
        "schema": "splinter.config/v1",
        "connections": {
            "brain": {"protocol": "openai", "url": "http://127.0.0.1:8990/v1", "token": "file:/run/keys/brain.key"},
            "hosted": {"protocol": "anthropic", "drop_headers": ["anthropic-beta"]}
        },
        "operators": {"exam.sealed": {"read": ["/srv/a"], "write": ["/srv/b"], "network": true, "env": ["KEY_1"]}}
    });
    assert!(validator.is_valid(&json!({})));
    assert!(validator.is_valid(&serde_json::to_value(MachineConfig::default()).unwrap()));
    assert!(validator.is_valid(&full));
    let literal = json!({"connections": {"x": {"protocol": "openai", "token": "sk-secret"}}});
    assert!(!validator.is_valid(&literal));
    let unknown = json!({"connections": {"x": {"protocol": "openai", "colour": 1}}});
    assert!(!validator.is_valid(&unknown));
    // What the schema accepts the program reads.
    let text = serde_yaml::to_string(&full).unwrap();
    MachineConfig::parse(&text).unwrap();
}

fn legacy(dir: &Path, connections: &str, operators: &str) {
    std::fs::write(dir.join("connections.yaml"), connections).unwrap();
    std::fs::write(dir.join("operators.yaml"), operators).unwrap();
}

const OLD_CONNECTIONS: &str =
    "connections:\n  brain: { protocol: openai, url: \"http://127.0.0.1:8990/v1\" }\n";
const OLD_OPERATORS: &str =
    "schema: splinter.operator-grants/v1\ngrants:\n  exam: { network: true }\n";

#[test]
fn the_older_files_are_merged_into_the_one_and_removed() {
    let (dir, path) = machine();
    legacy(dir.path(), OLD_CONNECTIONS, OLD_OPERATORS);
    // They are all there is: refused, saying how to move them.
    let refused = MachineConfig::load(&path).unwrap_err().to_string();
    assert!(refused.contains("splinter config import"), "{refused}");

    let imported = config::import(&path).unwrap();
    assert_eq!(imported.connections, ["brain"]);
    assert_eq!(imported.operators, ["exam"]);
    assert!(!dir.path().join("connections.yaml").exists());
    assert!(!dir.path().join("operators.yaml").exists());
    assert_eq!(
        config::get(&path, "operators.exam.network").unwrap(),
        json!(true)
    );
}

#[test]
fn an_import_refuses_a_name_defined_twice_with_different_content() {
    let (dir, path) = machine();
    config::set(
        &path,
        "connections.brain",
        r#"{protocol: openai, url: "http://elsewhere/v1"}"#,
    )
    .unwrap();
    legacy(dir.path(), OLD_CONNECTIONS, OLD_OPERATORS);
    let before = std::fs::read(&path).unwrap();
    let refused = config::import(&path).unwrap_err().to_string();
    assert!(refused.contains("brain"), "{refused}");
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert!(dir.path().join("connections.yaml").exists());
}

#[test]
fn connections_come_from_the_machine_file_and_a_repository_only_credential_is_unvouched() {
    let (dir, path) = machine();
    let repository = dir.path().join("repo");
    std::fs::create_dir_all(&repository).unwrap();
    std::fs::write(
        repository.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://shared.invalid/v1\", token: \"file:/run/keys/key\" }\n",
    )
    .unwrap();
    config::set(&path, "connections.brain", BRAIN).unwrap();
    let layered = MachineConfig::layered_connections(&repository, &path).unwrap();
    assert!(layered.bind(&"brain:m".parse().unwrap()).is_ok());
    let unvouched = layered
        .bind(&"hosted:m".parse().unwrap())
        .unwrap_err()
        .to_string();
    assert!(unvouched.contains("config.yaml"), "{unvouched}");
    config::set(
        &path,
        "connections.hosted",
        r#"{protocol: openai, token: "file:/run/keys/mine"}"#,
    )
    .unwrap();
    let vouched = MachineConfig::layered_connections(&repository, &path).unwrap();
    assert!(vouched.bind(&"hosted:m".parse().unwrap()).is_ok());

    // The older file beside an absent config is refused, not read.
    let (other, absent) = machine();
    legacy(other.path(), OLD_CONNECTIONS, OLD_OPERATORS);
    let refused = MachineConfig::layered_connections(&repository, &absent)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("splinter config import"), "{refused}");
}

#[test]
fn the_machine_says_how_many_run_at_once_where_a_recipe_does_not() {
    use splinter_factory::machine_config::MachineConfig;
    use splinter_factory::resolve::resolve_on;

    let repo = crate::repo::Repo::new();
    // seed: a recipe states every pass's seed; nothing runs here.
    let recipe = "schema: splinter.recipe/v2
name: busy
inputs: { course: { kind: files, path: collections/vim.yaml } }
models: { student: \"brain:Qwen/Qwen3-4B\" }
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - id: quiet
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 1, seed: 1 }
  - id: stated
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 1, seed: 2, concurrency: 3 }
";
    let machine = MachineConfig::parse(
        "schema: splinter.config/v1\nexecution: { concurrency: { attempt.collect: 48 } }\n",
    )
    .unwrap();
    let resolved = resolve_on(&repo.root, recipe, crate::repo::connections(), &machine).unwrap();
    let stage = |key: &str| resolved.plan.stages.iter().find(|s| s.key == key).unwrap();
    assert_eq!(
        stage("quiet").params["concurrency"],
        48,
        "the machine's bound"
    );
    assert_eq!(stage("stated").params["concurrency"], 3, "the recipe's own");
    // The bound is scheduling, not science: the attempts are the same stage either way.
    let plain =
        splinter_factory::resolve::resolve(&repo.root, recipe, crate::repo::connections()).unwrap();
    assert!(plain
        .plan
        .stages
        .iter()
        .find(|s| s.key == "quiet")
        .unwrap()
        .params
        .get("concurrency")
        .is_none());
    assert!(MachineConfig::parse(
        "schema: splinter.config/v1\nexecution: { concurrency: { agent: 0 } }\n"
    )
    .is_err());
}

/// A fan-out whose items each ask a model for something fills the server's
/// decode slots by default; the machine and the stage still say otherwise,
/// and a fan-out that asks no model stays as it was. Items that each ask
/// several requests at once (`task.generate`) still run as many at once as
/// the server has slots: the endpoint's own limit holds the requests to its
/// slots, and an item between its requests leaves a slot to another item's.
#[test]
fn a_model_fan_out_runs_many_items_at_once_unless_told_otherwise() {
    use splinter_factory::bindings::{apply, Bindings};
    use splinter_factory::resolve::resolve_bound;

    let repo = crate::repo::Repo::new();
    let docs = tempfile::tempdir().unwrap();
    std::fs::write(docs.path().join("a.md"), "# A\n\nThe bridge is old.\n").unwrap();
    let mut bound = Bindings::default();
    bound
        .bind_input(&format!("documents={}", docs.path().display()))
        .unwrap();
    bound.bind_model("teacher=hosted:org/teacher").unwrap();
    // seed: the draw is irrelevant to scheduling; nothing runs here.
    bound.bind_param("seed=1").unwrap();
    let workflow = splinter_factory::stdlib::workflow("knowledge.tasks@1").unwrap();
    let default_text = apply(workflow, &bound).unwrap();
    let inputs = bound.bound_inputs();
    bound.bind_param("requests_in_flight=2").unwrap();
    let two = apply(workflow, &bound).unwrap();
    bound.bind_param("requests_in_flight=1").unwrap();
    let text = apply(workflow, &bound).unwrap();
    let resolved_with = |text: &str, machine: &MachineConfig, connections| {
        resolve_bound(&repo.root, text, connections, machine, &inputs).unwrap()
    };
    let resolved_on =
        |machine: &MachineConfig, connections| resolved_with(&text, machine, connections);
    let concurrency_of = |resolved: &splinter_factory::resolve::Resolved| {
        let stage = |key: &str| {
            resolved
                .plan
                .stages
                .iter()
                .find(|s| s.key == key)
                .unwrap()
                .concurrency
        };
        (stage("generated"), stage("flat"))
    };
    let concurrency_on =
        |machine: &MachineConfig| concurrency_of(&resolved_on(machine, crate::repo::connections()));
    let concurrency = |machine: &str| {
        let machine = MachineConfig::parse(machine).unwrap();
        concurrency_on(&machine)
    };
    let default = u32::try_from(splinter_model::endpoint::DEFAULT_ATTEMPTS_PER_ENDPOINT).unwrap();
    assert_eq!(concurrency("schema: splinter.config/v1\n"), (default, 1));
    assert_eq!(
        concurrency(
            "schema: splinter.config/v1\nexecution: { concurrency: { task.generate: 3 } }\n"
        ),
        (3, 1)
    );
    // The one width the host was asked for (`--attempt-concurrency`) is the
    // width of the items a model-asking fan-out runs at once, as it is the
    // slots each endpoint is asked.
    let mut wide = MachineConfig::default();
    wide.execution.attempts_per_endpoint = Some(40);
    assert_eq!(concurrency_on(&wide), (40, 1));
    // A connection that states its slots schedules the items of the stages
    // asking through it by them, whatever the host was asked for, and how
    // wide a server is asked is no part of what the run pins.
    let narrow = splinter_factory::connections::Connections::parse(
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\", slots: 2 }\n",
    )
    .unwrap();
    let stated = resolved_on(&wide, narrow.clone());
    assert_eq!(concurrency_of(&stated), (2, 1));
    let mut wider = narrow;
    wider.connections.get_mut("hosted").unwrap().slots = Some(6);
    assert_eq!(concurrency_of(&resolved_on(&wide, wider.clone())), (6, 1));
    assert_eq!(
        stated.lock.connections,
        resolved_on(&wide, wider).lock.connections
    );
    // However many requests each item asks at once, as many documents are
    // generated from together as the server has slots, so that the requests of
    // one document do not leave the server's other slots idle.
    let mut six = splinter_factory::connections::Connections::parse(
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\", slots: 6 }\n",
    )
    .unwrap();
    assert_eq!(
        concurrency_of(&resolved_with(&default_text, &wide, six.clone())),
        (6, 1)
    );
    assert_eq!(
        concurrency_of(&resolved_with(&two, &wide, six.clone())),
        (6, 1)
    );
    six.connections.get_mut("hosted").unwrap().slots = Some(2);
    assert_eq!(concurrency_of(&resolved_with(&two, &wide, six)), (2, 1));
}

#[test]
fn a_connection_with_no_slots_is_refused() {
    let refused = splinter_factory::connections::Connections::parse(
        "connections:\n  brain: { protocol: openai, slots: 0 }\n",
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("brain") && refused.contains("0 slots"),
        "{refused}"
    );
}

/// One server has one number of slots: two connections to one URL that state
/// different ones would schedule the same decode slots two ways, so the
/// configuration is refused, naming both. The same slots, or other servers,
/// are fine.
#[test]
fn two_connections_to_one_server_with_different_slots_are_refused() {
    let text = |a: &str, b: &str| {
        format!(
            "connections:\n  a: {{ protocol: openai, url: \"http://127.0.0.1:8992/v1\"{a} }}\n  b: {{ protocol: openai, url: \"http://127.0.0.1:8992/v1\"{b} }}\n"
        )
    };
    let refused = Connections::parse(&text(", slots: 2", ", slots: 4"))
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("a")
            && refused.contains("b")
            && refused.contains("8992")
            && refused.contains("slots"),
        "{refused}"
    );
    // One that states its slots and one that does not still say two things.
    assert!(Connections::parse(&text(", slots: 2", "")).is_err());
    assert!(Connections::parse(&text(", slots: 2", ", slots: 2")).is_ok());
    assert!(Connections::parse(&text("", "")).is_ok());
    let other = "connections:\n  a: { protocol: openai, url: \"http://127.0.0.1:8992/v1\", slots: 2 }\n  b: { protocol: openai, url: \"http://127.0.0.1:8993/v1\", slots: 4 }\n";
    assert!(Connections::parse(other).is_ok());
}

/// A server is one host, port and path however its URL is spelled: the case
/// of the host, a default port left out, a trailing slash, and `localhost`
/// for the loopback address name the same one, and so do a URL with and without
/// the `/v1` base. Two other paths on one host are two backends behind a
/// router, each with slots of its own.
#[test]
fn one_server_spelled_differently_has_one_number_of_slots() {
    let text = |a: &str, b: &str| {
        format!(
            "connections:\n  a: {{ protocol: openai, url: \"{a}\", slots: 2 }}\n  b: {{ protocol: openai, url: \"{b}\", slots: 4 }}\n"
        )
    };
    for (a, b) in [
        ("http://127.0.0.1:8992/v1", "http://localhost:8992/v1/"),
        ("http://LocalHost:8992/v1", "http://127.0.0.1:8992/v1"),
        (
            "https://Api.Example.com/v1",
            "https://api.example.com:443/v1/",
        ),
        ("http://example.com", "http://example.com:80/"),
        // `/v1` is the base every OpenAI-protocol connection ends in, not a
        // backend of its own.
        ("http://127.0.0.1:8992", "http://127.0.0.1:8992/v1"),
        (
            "http://127.0.0.1:8992/model-a",
            "http://127.0.0.1:8992/model-a/v1/",
        ),
    ] {
        assert!(Connections::parse(&text(a, b)).is_err(), "{a} and {b}");
    }
    for (a, b) in [
        ("http://127.0.0.1:8992/v1", "http://127.0.0.1:8993/v1"),
        ("http://example.com", "https://example.com"),
        (
            "http://127.0.0.1:8992/model-a/v1",
            "http://127.0.0.1:8992/model-b/v1",
        ),
        ("http://127.0.0.1:8992/v1", "http://127.0.0.1:8992/v2"),
    ] {
        assert!(Connections::parse(&text(a, b)).is_ok(), "{a} and {b}");
    }
}

#[test]
fn the_schedule_set_on_a_machine_is_kept_in_its_file() {
    use splinter_factory::machine_config::{set, MachineConfig};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.yaml");
    set(
        &path,
        "execution.concurrency",
        "{agent: 240, attempt.collect: 512}",
    )
    .unwrap();
    let machine = MachineConfig::load(&path).unwrap();
    assert_eq!(machine.execution.concurrency["attempt.collect"], 512);
}
