// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the Trajectories view (`y`) lists every recorded trajectory of
//! the project across runs, a page at a time, as the SDK filters them: its
//! filter (`KEY=VALUE` terms) is the SDK's, applied before paging, so the
//! page shown starts at its first row; `]` and `[` move a page; Enter opens
//! a trajectory in the conversation viewer. The readers list the demo
//! project's trajectories from its real runs.

use splinter_app::ids::{Pane, View};
use splinter_app::input::Key;
use splinter_app::model::{Model, TrajectoriesAt, TrajectoryPage, TrajectoryRow};
use splinter_app::project::trajectories;
use splinter_app::value::Slot;
use splinter_app::Subscription;

use crate::fixture::{self, Session, ENTER};

pub(crate) fn row(task: &str, refinement: &str) -> TrajectoryRow {
    TrajectoryRow {
        key: fixture::key(task, 0),
        slot: format!("{}/{task}/0", fixture::STAGE),
        family: Some("edit".into()),
        capabilities: vec!["vim".into()],
        agent: "sven".into(),
        model: Some("brain:Qwen/Qwen3-4B".into()),
        status: "passed".into(),
        verification: "passed".into(),
        review: None,
        datasets: vec!["sft".into()],
        interventions: None,
        refinement: refinement.into(),
        has_trace: true,
    }
}

pub(crate) fn delivered(
    model: &mut Model,
    at: TrajectoriesAt,
    rows: Vec<TrajectoryRow>,
    total: u64,
) {
    let offset = at.offset;
    model.trajectories.insert(
        at,
        Slot::Ready(TrajectoryPage {
            rows,
            offset,
            total,
            batches: Vec::new(),
        }),
    );
}

#[test]
fn trajectories_are_listed_across_runs_filtered_paged_and_opened() {
    let mut model = fixture::model();
    delivered(
        &mut model,
        TrajectoriesAt::default(),
        vec![
            row("train/001-first", "original"),
            row("train/002-second", "draft"),
        ],
        450,
    );
    let mut s = Session::new(model);
    s.keys(&[Key::ch('y')]);
    assert_eq!(s.state.view(), View::Trajectories);
    assert!(s
        .subscribed()
        .contains(&Subscription::Trajectories(TrajectoriesAt::default())));
    assert_eq!(
        splinter_app::project::row_ids(&s.state, &s.model, Pane::Trajectories).len(),
        2
    );
    assert_eq!(
        trajectories::position(&s.state, &s.model).as_deref(),
        Some("1-2 of 450")
    );

    // A page on, and back.
    s.keys(&[Key::ch(']')]);
    let next = TrajectoriesAt {
        filter: String::new(),
        offset: trajectories::PAGE,
    };
    assert!(s.subscribed().contains(&Subscription::Trajectories(next)));
    s.keys(&[Key::ch('['), Key::ch('[')]);
    assert_eq!(s.state.trajectory_offset, 0);

    // The filter is the SDK's: the page asked for carries it, from its
    // first row, and the rows delivered are drawn as they are.
    s.keys(&[Key::ch(']'), Key::ch('f')]);
    s.typed("refinement=draft");
    s.keys(&[ENTER]);
    let filtered = TrajectoriesAt {
        filter: "refinement=draft".into(),
        offset: 0,
    };
    assert!(
        s.subscribed()
            .contains(&Subscription::Trajectories(filtered.clone())),
        "{:?}",
        s.subscribed()
    );
    delivered(
        &mut s.model,
        filtered,
        vec![
            row("train/002-second", "draft"),
            row("train/003-third", "draft"),
        ],
        2,
    );
    s.event(splinter_app::Event::Data);
    assert_eq!(
        splinter_app::project::row_ids(&s.state, &s.model, Pane::Trajectories).len(),
        2
    );

    // Enter opens the selected one in the conversation viewer.
    s.keys(&[Key::ch('g'), Key::ch('g'), ENTER]);
    assert_eq!(s.state.view(), View::Conversation);
    assert_eq!(
        s.state.location.trial,
        Some(fixture::key("train/002-second", 0))
    );
}

#[test]
fn the_demo_projects_trajectories_are_listed_from_its_runs() {
    use splinter_app::demo;
    use splinter_app::read::{ProjectSource, RunDirectories};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    // seed: the observations' intervals; the listing reads none.
    let source = RunDirectories::discover(&project.root)
        .with_seed(3)
        .with_services(demo::services(&project.root).unwrap());
    let page = source.trajectories(&TrajectoriesAt::default()).unwrap();
    assert!(page.total > 0, "{page:?}");
    assert!(page.rows.iter().all(|r| r.refinement == "original"));
    assert!(
        page.rows.iter().any(|r| r.key.run.0 == demo::RUN),
        "{page:#?}"
    );
    let failed = source
        .trajectories(&TrajectoriesAt {
            filter: "verification=failed".into(),
            offset: 0,
        })
        .unwrap();
    assert!(failed.rows.iter().all(|r| r.verification == "failed"));
    assert!(source
        .trajectories(&TrajectoriesAt {
            filter: "colour=blue".into(),
            offset: 0,
        })
        .unwrap_err()
        .contains("colour"));
    // Without the machine's configuration, nothing lists them.
    assert!(RunDirectories::discover(&project.root)
        .trajectories(&TrajectoriesAt::default())
        .unwrap_err()
        .contains("no machine configuration"));
}
