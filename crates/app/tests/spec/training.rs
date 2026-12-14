// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the training view. A tiered history keeps a whole run in bounded
//! memory with a one-step spike and a gap surviving any width; a training
//! stage's curves read from the demo project carry every series brain sent,
//! a null loss as a gap, the checkpoints and the selected step; a stage
//! still training is followed as its file grows; and the reducer opens a
//! training stage's curves from the stage tree, subscribes to them and
//! switches the x axis.

use splinter_app::demo::{self, worker};
use splinter_app::history::{Sample, Tiered, XAxis, COARSE, LIVE};
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{CurveSource, RunId, Stage};
use splinter_app::project::training::{plot, trend, Mark};
use splinter_app::read::{ProjectSource, RunDirectories, LOSS};
use splinter_app::value::Slot;
use splinter_app::{Subscription, Update};

use crate::fixture::{model, run_id, Session, ENTER};

fn sample(step: u64, value: Option<f64>) -> Sample {
    Sample {
        step,
        elapsed: Some(step as f64 * 2.0),
        value,
    }
}

#[test]
fn a_long_series_stays_bounded_and_keeps_its_spike_its_gap_and_its_start() {
    let mut series = Tiered::default();
    for step in 1..=20_000u64 {
        let value = match step {
            7_000 => None,
            9_001 => Some(50.0),
            _ => Some(1.0 + 1.0 / step as f64),
        };
        series.push(sample(step, value));
    }
    assert!(series.live().count() <= LIVE);
    assert!(series.coarse_len() <= COARSE, "{}", series.coarse_len());
    assert_eq!(
        series.x_range(XAxis::Step),
        Some((1.0, 20_000.0)),
        "the first step stays in view"
    );
    for width in [7, 40, 133] {
        let columns = series.columns(XAxis::Step, (1.0, 20_000.0), width);
        let max = columns
            .iter()
            .flatten()
            .map(|b| b.max)
            .fold(f64::MIN, f64::max);
        assert_eq!(max, 50.0, "the spike survives at width {width}");
        assert!(
            columns.iter().flatten().any(|b| b.gaps > 0),
            "the gap survives at width {width}"
        );
        assert!(
            columns
                .iter()
                .flatten()
                .all(|b| b.count == 0 || b.min > 1.0),
            "a gap is never a value"
        );
    }
    let summary = series.summary().unwrap();
    assert_eq!((summary.count, summary.gaps), (19_999, 1));
}

fn demo_curves() -> (tempfile::TempDir, RunDirectories) {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root);
    (dir, source)
}

#[test]
fn a_committed_training_stage_reads_as_every_series_with_its_gap_and_checkpoints() {
    let (_dir, source) = demo_curves();
    let run = RunId(demo::RUN.into());
    let stages = source.stages(&run).unwrap();
    let training = stages.iter().find(|s| s.trains()).unwrap();
    assert_eq!(training.key, "lora-r8");

    let curves = source.training(&run, &training.key).unwrap();
    assert_eq!(curves.source, CurveSource::Committed);
    assert_eq!(curves.file.as_deref(), Some("lora-r8/progress.jsonl"));
    assert_eq!(curves.last_step, Some(worker::DEMO_STEPS));
    assert_eq!(curves.jobs, 1);
    let names: Vec<&str> = curves.series.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, [LOSS, "grad.norm", "lr"], "the loss first");
    let loss = &curves.series[0].history;
    let gap = loss.live().find(|s| s.step == worker::GAP_STEP).unwrap();
    assert_eq!(gap.value, None, "a null loss is a gap, never 0");
    assert_eq!(curves.selected_step, Some(worker::SELECTED_STEP));
    assert_eq!(curves.checkpoints, [10, 20, 30, 40]);

    // Plotted narrower than the steps: the spike is a column's maximum, the
    // gap's column is marked, the selected step and checkpoints placed.
    let laid = plot(&curves, &curves.series[0], XAxis::Step, 12).unwrap();
    assert_eq!(laid.y.unwrap().1, 3.0);
    assert!(laid
        .marks
        .iter()
        .any(|m| matches!(m, Mark::Values { gaps: true, .. } | Mark::Gap)));
    assert_eq!(laid.checkpoints.len(), 4);
    assert!(laid.selected.is_some());
    // By wall clock the same marks fall on the same series.
    let clock = plot(&curves, &curves.series[0], XAxis::Clock, 12).unwrap();
    assert_eq!(clock.x, (1.5, 60.0));
    assert_eq!(trend(&curves.series[0], XAxis::Step, 40).len(), 40);

    // A stage that trains nothing keeps no curves; one outside is refused.
    let tasks = source.training(&run, "tasks").unwrap();
    assert_eq!(tasks.source, CurveSource::Absent);
    assert!(tasks.series.is_empty());
    assert!(source.training(&run, "../elsewhere").is_err());
}

#[test]
fn a_stage_still_training_is_followed_as_its_progress_grows() {
    let (dir, source) = demo_curves();
    let run = RunId(demo::FAILED_RUN.into());
    let work = dir
        .path()
        .join(demo::FAILED_RUN)
        .join("work/lora-r8/lora-r8-x");
    std::fs::create_dir_all(&work).unwrap();
    let file = work.join("progress.jsonl");
    let frame = |step: u64, loss: &str, seconds: f64| {
        format!("{{\"type\":\"step\",\"step\":{step},\"steps\":9,\"loss\":{loss},\"seconds\":{seconds}}}\n")
    };
    std::fs::write(&file, frame(1, "2.0", 1.0) + &frame(2, "null", 2.0)).unwrap();
    let first = source.training(&run, "lora-r8").unwrap();
    assert_eq!(first.source, CurveSource::Working);
    assert_eq!(first.last_step, Some(2));
    assert_eq!(first.selected_step, None, "not chosen while it trains");

    // The job restarted: its steps start over and its seconds with them.
    let mut text = std::fs::read_to_string(&file).unwrap();
    text.push_str(&frame(1, "1.5", 0.5));
    std::fs::write(&file, text).unwrap();
    let next = source.training(&run, "lora-r8").unwrap();
    assert_eq!(next.jobs, 2);
    let samples: Vec<(u64, Option<f64>, Option<f64>)> = next.series[0]
        .history
        .live()
        .map(|s| (s.step, s.elapsed, s.value))
        .collect();
    assert_eq!(
        samples,
        [
            (1, Some(1.0), Some(2.0)),
            (2, Some(2.0), None),
            (1, Some(2.5), Some(1.5)),
        ],
        "a later job's wall clock carries on from the job before"
    );
}

fn trains(key: &str) -> Stage {
    Stage {
        key: key.into(),
        operation: Some("model.train".into()),
        state: splinter_app::model::StageState::Completed,
        origin: splinter_app::model::Origin::Computed,
        product: None,
        error: None,
        slots: Vec::new(),
        has_trials: false,
        interactive: false,
        sealed: false,
    }
}

#[test]
fn a_training_stage_opens_its_curves_from_the_stage_tree_and_switches_axis() {
    let mut fixture = model();
    if let Some(Slot::Ready(stages)) = fixture.stages.get_mut(&run_id()) {
        stages.push(trains("lora"));
    }
    let mut s = Session::new(fixture);
    s.keys(&[Key::ch('l')]);
    assert_eq!(s.state.focus, Pane::Stages);
    s.keys(&[Key::ch('G'), ENTER]);
    assert_eq!(s.state.view(), View::Training);
    assert_eq!(s.state.location.training.as_deref(), Some("lora"));
    assert!(s
        .subscribed()
        .contains(&Subscription::Training(run_id(), "lora".into())));

    // The curves arrive: the loss is selected.
    let (_dir, source) = demo_curves();
    let curves = source
        .training(&RunId(demo::RUN.into()), "lora-r8")
        .unwrap();
    s.model
        .apply(Update::Training(run_id(), "lora".into(), Ok(curves)));
    s.event(splinter_app::Event::Data);
    assert_eq!(s.selected(Pane::Series), Some(RowId::Series(LOSS.into())));
    s.keys(&[Key::ch('j')]);
    assert_eq!(
        s.selected(Pane::Series),
        Some(RowId::Series("grad.norm".into()))
    );

    assert_eq!(s.state.axis, XAxis::Step);
    s.keys(&[Key::ch('x')]);
    assert_eq!(s.state.axis, XAxis::Clock);

    // From another view, 5 shows the run's first training stage.
    s.keys(&[Key::ch('1'), Key::ch('5')]);
    assert_eq!(s.state.location.training.as_deref(), Some("lora"));
}
