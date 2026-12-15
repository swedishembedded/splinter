// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements document learning that keeps restricted
// text where its owner can remove it, for its clients. If your team needs
// expertise in learning pipelines over confidential documents, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: the text of a document a stage works on is kept in a scratch
//! directory under the stage's staging directory, which a run removes with the stage and recovers after a
//! kill, and never in the system's temporary directory, where it would
//! outlive the run.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::connections;
use crate::teacher_judge::{author, docs, recipe, Roles, Scripted, FACTS, MODELS};

/// Every file under `dir` that holds `needle`.
fn holding(dir: &Path, needle: &str, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            holding(&path, needle, found);
        } else if std::fs::read(&path)
            .is_ok_and(|bytes| String::from_utf8_lossy(&bytes).contains(needle))
        {
            found.push(path);
        }
    }
}

#[test]
fn a_generating_stage_keeps_the_text_it_is_asked_about_under_its_staging_directory() {
    let run = tempfile::tempdir().unwrap();
    let at = run.path().to_path_buf();
    let writer = author();
    let held: Arc<Mutex<Vec<PathBuf>>> = Arc::default();
    let seen = held.clone();
    // The generator, asked while the stage holds the document.
    let watching = Scripted::new(move |shown| {
        let mut found = Vec::new();
        holding(&at, FACTS[0].0, &mut found);
        seen.lock().unwrap().extend(found);
        (writer.reply)(shown)
    });
    let roles = Roles::new([
        ("org/author", watching),
        ("org/student", crate::teacher_judge::student()),
    ]);
    let repo = docs();
    let resolved = resolve(
        &repo.root,
        &recipe(MODELS, "").replace("KIND", "recall"),
        connections(),
    )
    .unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: Some(&roles),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, run.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();

    let held = held.lock().unwrap();
    assert!(
        held.iter().any(|path| {
            let parts: Vec<_> = path
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect();
            let staged = parts.iter().position(|c| c == "staging");
            staged.is_some_and(|at| parts[at..].iter().any(|c| c.starts_with("scratch-")))
        }),
        "the text was held outside the staging directory: {held:?}"
    );
}
