// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment workbenches whose every question
// can be saved, shared and asked again, for its clients. If your team needs
// expertise in reviewable machine-learning experiments, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Saved views (`splinter.view/v1`): a named query kept as YAML in a
//! project's `views/`, saved whole or not at all, listed with the ones that
//! do not read, and run through the same query functions a script calls.

use serde_json::{json, Value};
use splinter_factory::query::views::{self, SavedView, ViewItem, ViewKind};
use splinter_factory::query::{self, Page, TrialFilter};

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE};

const SLOW_FAILURES: &str = "schema: splinter.view/v1
name: failures
kind: trials
stage: local
filter: grade=failed
sort: [-slot]
columns: [slot, grade, task, duration]
";

#[test]
fn a_saved_view_is_kept_whole_and_runs_through_the_query_functions() {
    let repo = Repo::new();
    decisive(&repo);
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    let project = tempfile::tempdir().unwrap();
    let dir = project.path().join("runs/first");
    std::fs::create_dir_all(&dir).unwrap();
    run(
        &resolved(&repo, RECIPE),
        &dir,
        &backend,
        &FakeTrainer::default(),
    )
    .unwrap();

    // Saved, listed and loaded back as written.
    let view = SavedView::parse(SLOW_FAILURES).unwrap();
    assert_eq!(view.kind, ViewKind::Trials);
    let path = views::save(project.path(), &view).unwrap();
    assert_eq!(path, project.path().join("views/failures.yaml"));
    assert_eq!(views::load(project.path(), "failures").unwrap(), view);
    // A file that does not read is listed with why, never hidden.
    std::fs::write(project.path().join("views/broken.yaml"), "schema: other\n").unwrap();
    let listed = views::list(project.path()).unwrap();
    let names: Vec<&str> = listed.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["broken", "failures"]);
    assert!(listed[0].view.is_err() && listed[1].view.is_ok());

    // Each refused before anything is written: an unknown column, a filter
    // on a kind without one, a filter that does not parse, a name that is a
    // path, a name that is not its file's.
    for (wrong, text) in [
        ("column", SLOW_FAILURES.replace("duration]", "colour]")),
        (
            "filter",
            SLOW_FAILURES.replace("kind: trials", "kind: stages"),
        ),
        (
            "grammar",
            SLOW_FAILURES.replace("grade=failed", "grade=maybe"),
        ),
        (
            "name",
            SLOW_FAILURES.replace("name: failures", "name: ../x"),
        ),
    ] {
        let refused =
            SavedView::parse(&text).and_then(|v| views::save(project.path(), &v).map(|_| v));
        assert!(refused.is_err(), "{wrong}");
    }
    std::fs::write(project.path().join("views/renamed.yaml"), SLOW_FAILURES).unwrap();
    assert!(views::load(project.path(), "renamed").is_err());
    let files: Vec<String> = std::fs::read_dir(project.path().join("views"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        files.iter().all(|f| f.ends_with(".yaml")),
        "nothing half-written is left: {files:?}"
    );

    // Run over every run under the roots: the rows `query trials` returns
    // under the same filter, in the view's order, with its columns.
    let roots = [project.path().join("runs")];
    let result = views::run(&view, project.path(), &roots, "elsewhere", Page::default()).unwrap();
    assert_eq!(result.columns, ["slot", "grade", "task", "duration"]);
    let filter: TrialFilter = "grade=failed".parse().unwrap();
    let mut expected = query::trials(&dir, "local", Page::default(), &filter)
        .unwrap()
        .items;
    expected.sort_by_key(|row| std::cmp::Reverse(row.trial.slot.to_string()));
    assert_eq!(result.rows.total, expected.len() as u64);
    assert!(!expected.is_empty());
    for (row, trial) in result.rows.items.iter().zip(&expected) {
        assert_eq!(row.run, dir);
        assert_eq!(row.item, ViewItem::Trial(Box::new(trial.clone())));
        assert_eq!(
            row.cells,
            vec![
                json!(trial.trial.slot.to_string()),
                json!("failed"),
                json!(trial.trial.task),
                trial.seconds.map_or(Value::Null, |s| json!(s)),
            ]
        );
    }

    // A view of another kind, over named runs, paged.
    let stages = SavedView::parse(
        "schema: splinter.view/v1\nname: stages\nkind: stages\nruns: [runs/first]\n\
         sort: [key]\ncolumns: [key, state]\n",
    )
    .unwrap();
    let page = views::run(
        &stages,
        project.path(),
        &roots,
        "elsewhere",
        Page::new(0, 2).unwrap(),
    )
    .unwrap();
    assert_eq!(page.rows.items.len(), 2);
    assert_eq!(page.rows.next, Some(2));
    assert_eq!(
        page.rows.items[0].cells,
        vec![json!("eval-lora-r16"), json!("completed")]
    );
    // A run named outside the project is refused, by name or through a link.
    assert!(SavedView::parse(
        "schema: splinter.view/v1\nname: out\nkind: stages\nruns: [../elsewhere]\n"
    )
    .is_err());
    let elsewhere = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(elsewhere.path(), project.path().join("escape")).unwrap();
    let linked =
        SavedView::parse("schema: splinter.view/v1\nname: out\nkind: stages\nruns: [escape]\n")
            .unwrap();
    assert!(views::run(
        &linked,
        project.path(),
        &roots,
        "elsewhere",
        Page::default()
    )
    .is_err());
}
