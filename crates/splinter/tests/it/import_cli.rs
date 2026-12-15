// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in turning
// repositories, documentation and recorded work into agent tasks, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: `tasks import --from-repository|--from-documents|--from-sessions`
//! makes tasks in one step: it plans a generated recipe whose tasks stage
//! is proposed when the run commits, shows the plan, and with `--plan`
//! runs nothing. Documents and sessions need the model that writes the
//! tasks; a repository is pinned to the commit its revision names.

#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use crate::authoring_cli::{empty_project, Home};

#[test]
fn tasks_are_made_from_documents_sessions_or_a_repository_by_a_planned_run() {
    let home = Home::new("generated-import");
    let project = empty_project(&home);
    std::fs::write(
        project.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    )
    .unwrap();
    std::fs::create_dir_all(project.join("notes")).unwrap();
    std::fs::write(
        project.join("notes/sort.md"),
        "# sort\n\nsort orders lines.\n",
    )
    .unwrap();
    std::fs::create_dir_all(project.join("sessions")).unwrap();

    // Documents and sessions are written by an author, which is named.
    let (code, text) = home.run_in(&project, &["tasks", "import", "--from-documents", "notes"]);
    assert_eq!(code, 2, "{text}");
    assert!(text.contains("--author"), "{text}");

    let (code, plan) = home.json_in(
        &project,
        &[
            "tasks",
            "import",
            "--from-documents",
            "notes",
            "--author",
            "hosted:org/author",
            "--plan",
        ],
    );
    assert_eq!(code, 0, "{plan}");
    let plan = &plan["plan"];
    assert_eq!(plan["stage"], "tasks");
    let recipe = plan["recipe"].as_str().unwrap();
    assert!(
        recipe.contains("source.ingest") && recipe.contains("practice.propose"),
        "{recipe}"
    );
    assert!(
        !PathBuf::from(plan["run"].as_str().unwrap()).exists(),
        "nothing ran"
    );

    let (code, plan) = home.json_in(
        &project,
        &[
            "tasks",
            "import",
            "--from-sessions",
            "sessions",
            "--author",
            "hosted:org/author",
            "--redact",
            "--usage-policy",
            "redistributable",
            "--plan",
        ],
    );
    assert_eq!(code, 0, "{plan}");
    let recipe = plan["plan"]["recipe"].as_str().unwrap();
    assert!(
        recipe.contains("source.sessions") && recipe.contains("redact: true"),
        "{recipe}"
    );

    // A repository, at the commit its revision names.
    let repository = project.join("code");
    std::fs::create_dir_all(&repository).unwrap();
    std::fs::write(repository.join("a.py"), "x = 1\n").unwrap();
    for args in [
        &["init", "-q"][..],
        &["add", "."],
        &[
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "-q",
            "-m",
            "first",
        ],
    ] {
        let status = std::process::Command::new("git")
            .args(args)
            .current_dir(&repository)
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?}");
    }
    let (code, plan) = home.json_in(
        &project,
        &["tasks", "import", "--from-repository", "code", "--plan"],
    );
    assert_eq!(code, 0, "{plan}");
    let recipe = plan["plan"]["recipe"].as_str().unwrap();
    assert!(recipe.contains("task.mutate"), "{recipe}");
    assert!(
        plan["plan"]["seed_drawn"].is_u64(),
        "a seed is drawn and said: {plan}"
    );
    let (code, text) = home.run_in(
        &project,
        &[
            "tasks",
            "import",
            "--from-repository",
            "code",
            "--revision",
            "no-such-branch",
            "--plan",
        ],
    );
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("no-such-branch"), "{text}");
}

#[test]
fn a_run_carried_out_here_proposes_its_tasks_when_it_commits() {
    use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};

    let home = Home::new("generated-import-wait");
    let project = empty_project(&home);
    let endpoint = ScriptedEndpoint::start(vec![Card::base("Qwen/Qwen3-4B")]).with_reply(|_| {
        serde_json::json!({ "tasks": [{
            "title": "Sort",
            "instruction": "Put the lines of list.txt in alphabetical order.",
            "files": { "list.txt": "pear\napple\n" },
            "expected": { "list.txt": "apple\npear\n" },
        }]})
        .to_string()
    });
    std::fs::write(
        project.join("connections.yaml"),
        format!(
            "connections:\n  brain: {{ protocol: openai, url: \"{}\" }}\n",
            endpoint.url()
        ),
    )
    .unwrap();
    let key = home.0.join("brain.key");
    std::fs::write(&key, SCRIPTED_KEY).unwrap();
    std::fs::create_dir_all(project.join("notes")).unwrap();
    std::fs::write(
        project.join("notes/sort.md"),
        "# sort\n\nsort orders lines.\n",
    )
    .unwrap();
    let (code, out) = home.json_in(
        &project,
        &[
            "--brain-endpoint",
            &endpoint.url(),
            "--brain-key-file",
            key.to_str().unwrap(),
            "tasks",
            "import",
            "--from-documents",
            "notes",
            "--author",
            "brain:Qwen/Qwen3-4B",
            "--wait",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        out["proposed"]["proposed"].as_array().unwrap().len(),
        1,
        "{out}"
    );
    let (code, listed) = home.json_in(&project, &["tasks", "proposals"]);
    assert_eq!(code, 0, "{listed}");
    let proposals = listed["proposals"].as_array().unwrap();
    assert_eq!(proposals.len(), 1, "{listed}");
    assert_eq!(proposals[0]["family"], "documents", "{listed}");
}
