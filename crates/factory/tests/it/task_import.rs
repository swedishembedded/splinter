// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in turning
// repositories, documentation and recorded work into agent tasks, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: tasks are imported from documents, recorded sessions or a
//! repository in one step. A generated recipe makes them, and the run asks
//! that its tasks stage be proposed when it commits: settled after the run,
//! its tasks are proposals of the project (once, however often it is
//! settled), and before it committed nothing is. The author is shown each
//! section; a session as its conversation, its secrets removed when asked,
//! and a session nobody stated terms for is left out unless a usage policy
//! states them.

use std::sync::{Arc, Mutex};

use serde_json::json;
use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use splinter_factory::task_import::{resolve_revision, Generator, TaskImport, TASKS_STAGE};
use splinter_factory::task_proposals::{self, Origin};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::connections;
use crate::sessions_dataset::{person, say, session};

const ENVIRONMENT: &str = "environments/default.yaml";

/// An author that writes one task per section, and keeps what it was shown.
#[derive(Default)]
struct Author(Mutex<Vec<String>>);

#[async_trait::async_trait]
impl ModelProvider for Author {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "author-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let shown = serde_json::to_string(&request.messages).unwrap_or_default();
        let n = {
            let mut seen = self.0.lock().unwrap();
            seen.push(shown);
            seen.len()
        };
        let reply = json!({ "tasks": [{
            "title": format!("Sort {n}"),
            "instruction": format!("Put the lines of list{n}.txt in alphabetical order."),
            "files": { format!("list{n}.txt"): format!("pear{n}\napple{n}\n") },
            "expected": { format!("list{n}.txt"): format!("apple{n}\npear{n}\n") },
        }]})
        .to_string();
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Scripted(Arc<Author>);

impl Models for Scripted {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(self.0.clone(), "scripted/author-1"))
    }
}

fn import(from: Generator) -> TaskImport {
    TaskImport {
        from,
        author: Some("hosted:org/author".into()),
        environment: ENVIRONMENT.into(),
    }
}

/// Carries out `recipe` in `run` of the project in `root` as a run that
/// asks to be proposed; what the author was shown.
fn carry_out(root: &std::path::Path, recipe: &str, run: &std::path::Path) -> Vec<String> {
    let resolved = resolve(root, recipe, connections()).expect("the import recipe resolves");
    task_proposals::propose_on_completion(root, run, TASKS_STAGE).unwrap();
    assert_eq!(
        task_proposals::settle(run).unwrap(),
        None,
        "nothing is proposed before the run commits"
    );
    let author = Arc::new(Author::default());
    let models = Scripted(author.clone());
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: Some(&models),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, run, services, "test-controller")
        .unwrap()
        .run()
        .unwrap();
    let shown = author.0.lock().unwrap().clone();
    shown
}

#[test]
fn tasks_written_from_sessions_are_proposed_when_the_run_commits() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    let write = |path: &str, text: &str| {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "sessions/a.json",
        &session(
            "a",
            "2026-11-01T10:00:00Z",
            vec![
                person(
                    1,
                    "Sort the guest list; the key is ghp_abcdefghijklmnopqrstuvwxyz0123456789",
                ),
                say(2, "Sorted."),
            ],
        ),
    );
    write(
        "sessions/b.json",
        &session(
            "b",
            "2026-11-02T10:00:00Z",
            vec![person(1, "Rename the queue"), say(2, "Renamed.")],
        ),
    );
    write("sessions/notes.json", "{\"not\": \"a session\"}");

    // Without stated terms, a recorded session is never made into tasks.
    let unstated = import(Generator::Sessions {
        path: "sessions".into(),
        redact: true,
        usage_policy: None,
    });
    let resolved = resolve(root, &unstated.recipe().unwrap(), connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let author = Arc::new(Author::default());
    let models = Scripted(author.clone());
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: Some(&models),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let stopped = Factory::open(&resolved, &root.join("runs/unstated"), services, "c")
        .unwrap()
        .run();
    assert!(stopped.is_err(), "no session can be read: {stopped:?}");
    assert!(author.0.lock().unwrap().is_empty());

    let stated = import(Generator::Sessions {
        path: "sessions".into(),
        redact: true,
        usage_policy: Some("redistributable".into()),
    });
    let run = root.join("runs/sessions");
    let shown = carry_out(root, &stated.recipe().unwrap(), &run);
    assert_eq!(shown.len(), 2, "one call per session: {shown:?}");
    let all = shown.join("\n");
    assert!(all.contains("Sort the guest list"), "{all}");
    assert!(
        !all.contains("schema_version"),
        "a session is shown as its conversation"
    );
    assert!(
        !all.contains("ghp_abcdefghij"),
        "its secrets are removed: {all}"
    );

    let found = task_proposals::settle(&run)
        .unwrap()
        .expect("proposed once committed");
    assert_eq!(found.proposed.len(), 2, "{found:?}");
    assert!(found
        .proposed
        .iter()
        .all(|p| p.family.as_deref() == Some("sessions")
            && matches!(&p.origin, Origin::Stage { stage, .. } if stage == TASKS_STAGE)));
    assert_eq!(task_proposals::settled(&run), Some(found));
    let again = task_proposals::settle(&run).unwrap().unwrap();
    assert!(
        again.proposed.is_empty() && again.known.len() == 2,
        "{again:?}"
    );
    assert_eq!(task_proposals::list(root).unwrap().len(), 2);
}

#[test]
fn tasks_written_from_documents_are_proposed_section_by_section() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    std::fs::create_dir_all(root.join("notes")).unwrap();
    std::fs::write(
        root.join("notes/sort.md"),
        "# sort\n\nsort orders lines.\n\n## Options\n\n-r reverses the order.\n",
    )
    .unwrap();
    let run = root.join("runs/documents");
    let documents = import(Generator::Documents {
        path: "notes".into(),
    });
    let shown = carry_out(root, &documents.recipe().unwrap(), &run);
    assert_eq!(shown.len(), 2, "one call per section");
    assert!(shown.iter().any(|s| s.contains("reverses the order")));
    let found = task_proposals::settle(&run).unwrap().unwrap();
    assert_eq!(found.proposed.len(), 2, "{found:?}");

    // Documents and sessions need the model that writes the tasks.
    let anonymous = TaskImport {
        author: None,
        ..documents
    };
    assert!(anonymous
        .recipe()
        .unwrap_err()
        .contains("author is missing"));
}

#[test]
fn a_repository_is_imported_at_the_commit_its_revision_names() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    let repository = root.join("code");
    std::fs::create_dir_all(&repository).unwrap();
    std::fs::write(repository.join("a.py"), "x = 1\n").unwrap();
    let git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(args)
            .current_dir(&repository)
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "first"]);
    let hash = resolve_revision(&repository, "HEAD").unwrap();
    assert_eq!(hash.len(), 40, "{hash}");
    assert!(resolve_revision(&repository, "no-such-branch")
        .unwrap_err()
        .contains("no-such-branch"));

    let recipe = import(Generator::Repository {
        path: "code".into(),
        revision: hash.clone(),
        max_tasks: Some(5),
        // seed: the plan is only resolved.
        seed: 4,
    })
    .recipe()
    .unwrap();
    let resolved = resolve(root, &recipe, connections()).expect("the repository recipe resolves");
    let stage = resolved
        .plan
        .stages
        .iter()
        .find(|s| s.key.contains(TASKS_STAGE))
        .unwrap();
    assert_eq!(stage.operation, "task.mutate");
    assert!(recipe.contains(&hash));
}
