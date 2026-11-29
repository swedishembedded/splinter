// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! A task written as one manifest file is a task of its collection: compiled
//! into the Harbor task a worker runs, with the environment's image and
//! tools, the initial files in its workspace and a verifier that passes the
//! expected files alone.

use std::path::Path;
use std::process::Command;

use splinter_factory::collection;

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

const ENVIRONMENT: &str = "schema: splinter.environment/v1
image:
  dockerfile: Dockerfile
  context: [tool.py]
tools:
  - { name: edit, command: python3, args: [/usr/local/lib/tool.py] }
";

const MANIFEST: &str = r#"schema: splinter.task/v1
environment: environments/edit/environment.yaml
instruction: Remove the duplicate lines of names.txt, keeping the first of each.
initial:
  files:
    names.txt: "Alice\nBob\nAlice\n"
expected:
  files:
    names.txt: "Alice\nBob\n"
solution:
  script: printf 'Alice\nBob\n' > names.txt
family: deduplication
metadata: { difficulty: 1, ideas: [sort, unique], source: { section: 3 } }
"#;

fn repository() -> tempfile::TempDir {
    let repo = tempfile::tempdir().unwrap();
    write(
        &repo.path().join("environments/edit/environment.yaml"),
        ENVIRONMENT,
    );
    write(
        &repo.path().join("environments/edit/Dockerfile"),
        "FROM debian:trixie-slim\nCOPY tool.py /usr/local/lib/tool.py\n",
    );
    write(
        &repo.path().join("environments/edit/tool.py"),
        "print('tool')\n",
    );
    write(&repo.path().join("tasks/edit/train/dedupe.yaml"), MANIFEST);
    write(
        &repo.path().join("collections/edit.yaml"),
        "schema: splinter.collection/v1\nname: edit\nroot: tasks/edit\n",
    );
    repo
}

/// The verifier's reward for the workspace `files` leaves.
fn reward(task: &Path, files: &[(&str, &str)]) -> String {
    let workspace = tempfile::tempdir().unwrap();
    let logs = tempfile::tempdir().unwrap();
    for (name, text) in files {
        write(&workspace.path().join(name), text);
    }
    let status = Command::new("sh")
        .arg(task.join("tests/test.sh"))
        .env("SPLINTER_WORKSPACE", workspace.path())
        .env("SPLINTER_LOGS", logs.path())
        .status()
        .unwrap();
    assert!(status.success());
    std::fs::read_to_string(logs.path().join("verifier/reward.txt"))
        .unwrap()
        .trim()
        .to_owned()
}

#[test]
fn a_manifest_is_compiled_into_the_harbor_task_it_stands_for() {
    let repo = repository();
    let loaded = collection::load(repo.path(), "collections/edit.yaml").unwrap();
    let task = &loaded.collection.tasks[0];
    assert_eq!(task.id, "train/dedupe");
    assert_eq!(task.split.as_deref(), Some("train"));
    assert_eq!(task.family.as_deref(), Some("deduplication"));
    let dir = loaded.dir(&task.id);
    let read = |relative: &str| std::fs::read_to_string(dir.join(relative)).unwrap();
    assert!(read("instruction.md").starts_with("Remove the duplicate lines"));
    assert_eq!(
        read("environment/workspace/names.txt"),
        "Alice\nBob\nAlice\n"
    );
    assert_eq!(read("environment/tool.py"), "print('tool')\n");
    let dockerfile = read("environment/Dockerfile");
    assert!(
        dockerfile.starts_with("FROM debian:trixie-slim")
            && dockerfile.contains("COPY workspace/ /workspace/repo/")
    );
    let toml: toml::Value = read("task.toml").parse().unwrap();
    assert_eq!(toml["metadata"]["family"].as_str(), Some("deduplication"));
    assert_eq!(toml["metadata"]["difficulty"].as_integer(), Some(1));
    assert_eq!(toml["metadata"]["ideas"][1].as_str(), Some("unique"));
    assert_eq!(toml["metadata"]["source"]["section"].as_integer(), Some(3));
    assert_eq!(
        toml["environment"]["mcp_servers"][0]["name"].as_str(),
        Some("edit")
    );
    assert!(read("solution/solve.sh").contains("printf"));

    // The verifier passes exactly the expected files.
    assert_eq!(reward(&dir, &[("names.txt", "Alice\nBob\n")]), "1");
    assert_eq!(reward(&dir, &[("names.txt", "Alice\nBob\nAlice\n")]), "0");
    assert_eq!(
        reward(&dir, &[("names.txt", "Alice\nBob\n"), ("extra.txt", "x\n")]),
        "0"
    );

    // A changed image is a changed task.
    let before = task.digest.clone();
    write(
        &repo.path().join("environments/edit/Dockerfile"),
        "FROM debian:trixie\nCOPY tool.py /usr/local/lib/tool.py\n",
    );
    let again = collection::load(repo.path(), "collections/edit.yaml").unwrap();
    assert_ne!(again.collection.tasks[0].digest, before);
}

#[test]
fn a_manifest_that_cannot_run_is_refused_naming_why() {
    let repo = repository();
    let refused = |manifest: &str| {
        write(&repo.path().join("tasks/edit/train/dedupe.yaml"), manifest);
        collection::load(repo.path(), "collections/edit.yaml")
            .unwrap_err()
            .to_string()
    };
    let no_expected = MANIFEST.replace(
        "expected:\n  files:\n    names.txt: \"Alice\\nBob\\n\"\n",
        "",
    );
    assert!(refused(&no_expected).contains("the files verifier needs the `expected` files"));
    let escaping = MANIFEST.replace(
        "    names.txt: \"Alice\\nBob\\nAlice\\n\"",
        "    ../outside: x",
    );
    assert!(refused(&escaping).contains("is not a plain path inside the workspace"));
    write(
        &repo.path().join("environments/edit/environment.yaml"),
        "schema: splinter.environment/v1\n",
    );
    assert!(refused(MANIFEST).contains("has no `image:`"));
}

#[test]
fn a_manifest_written_as_json_keeps_every_byte_and_a_whole_script_is_its_own() {
    let repo = repository();
    let manifest = serde_json::json!({
        "schema": "splinter.task/v1",
        "environment": "environments/edit/environment.yaml",
        "instruction": "Set debug to true in app.conf.",
        "initial": { "files": { "app.conf": "host=a\r\ndebug=false\r\n" } },
        "expected": { "files": { "app.conf": "host=a\r\ndebug=true\r\n" } },
        "solution": { "script": "#!/usr/bin/env bash\nset -euo pipefail\nsed -i s/false/true/ app.conf\n" },
    });
    write(
        &repo.path().join("tasks/edit/train/dedupe.yaml"),
        &serde_json::to_string_pretty(&manifest).unwrap(),
    );
    let loaded = collection::load(repo.path(), "collections/edit.yaml").unwrap();
    let dir = loaded.dir("train/dedupe");
    assert_eq!(
        std::fs::read(dir.join("tests/expected/app.conf")).unwrap(),
        b"host=a\r\ndebug=true\r\n"
    );
    assert!(std::fs::read_to_string(dir.join("solution/solve.sh"))
        .unwrap()
        .starts_with("#!/usr/bin/env bash\nset -euo pipefail"));
}
