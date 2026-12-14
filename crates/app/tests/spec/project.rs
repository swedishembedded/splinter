// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the project-wide views. Over the demo project the overview gives
//! each run the verdict `project status` gives it and every run's findings,
//! each naming a stage of its run; a run's evaluations carry their arms'
//! intervals and paired outcome with the arms to drill into, its candidates
//! and releases their lineage; without a machine configuration the
//! verdicts and jobs say why they are absent. Through the reducer a finding
//! leads to its evidence, a run of the overview to its stages, an
//! evaluation to its candidate arm's trials and a candidate to its curves.

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{
    Arm, EvaluationRow, Evidence, Finding, ModelKind, ModelRow, Observation, Overview, RunId,
    RunStatus, Severity, Verdict,
};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::value::Slot;
use splinter_app::{Event, Subscription};

use crate::fixture::{model, run_id, Session, ENTER, STAGE};

#[test]
fn the_demo_project_reads_as_verdicts_findings_evaluations_and_lineage() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    // seed: the intervals' seed; the assertions hold for any.
    let source = RunDirectories::discover(&project.root)
        .with_seed(7)
        .with_services(demo::services(&project.root).unwrap());

    let overview = source.overview().unwrap();
    assert_eq!(overview.verdicts_unread, None);
    let verdict = |name: &str| {
        overview
            .runs
            .iter()
            .find(|r| r.id.0 == name)
            .and_then(|r| r.verdict)
    };
    assert_eq!(verdict(demo::RUN), Some(Verdict::Complete));
    assert_eq!(verdict(demo::FORKED_RUN), Some(Verdict::Complete));
    let failed = overview
        .runs
        .iter()
        .find(|r| r.id.0 == demo::FAILED_RUN)
        .unwrap();
    assert!(
        matches!(failed.verdict, Some(Verdict::Attention)),
        "a stage failed: {failed:?}"
    );
    assert!(failed.reason.as_ref().is_some_and(|r| !r.is_empty()));
    assert!(overview.unobserved.is_empty(), "{:?}", overview.unobserved);
    assert!(!overview.findings.is_empty());
    assert!(overview
        .findings
        .windows(2)
        .all(|w| w[0].severity <= w[1].severity));
    for finding in &overview.findings {
        let stages = source.stages(&finding.run).unwrap();
        assert!(
            stages.iter().any(|s| s.key == finding.evidence.stage()),
            "{finding:?} names a stage of its run"
        );
    }

    let run = RunId(demo::RUN.into());
    let observed = source.observation(&run).unwrap();
    assert_eq!(observed.seed, 7);
    let evaluation = observed
        .evaluations
        .iter()
        .find(|e| e.stage == "eval-lora-r8")
        .unwrap();
    assert_eq!(evaluation.candidate, "lora-r8");
    assert!(evaluation.candidate_arm.pass_rate.is_some());
    assert!(evaluation.pairs.is_some());
    assert!(
        !evaluation.task_rates.is_empty(),
        "the candidate's pass rate by task, as the product keeps it"
    );
    // Its arms' trials, read from the products its result names.
    assert_eq!(
        evaluation.arms,
        [
            "eval-lora-r8/_arms/baseline",
            "eval-lora-r8/_arms/candidate"
        ]
    );
    for arm in &evaluation.arms {
        let trials = source.trials(&run, arm).unwrap();
        assert!(!trials.is_empty(), "{arm}");
        assert!(trials.iter().all(|t| &t.key.stage == arm));
        let traced = trials.iter().find(|t| t.has_trace).expect("a traced trial");
        let part = source.conversation(&traced.key, 0, 3).unwrap();
        assert!(
            !part.steps.is_empty() && part.total >= part.steps.len(),
            "{arm}"
        );
    }
    let kinds: Vec<(ModelKind, &str)> = observed
        .models
        .iter()
        .map(|m| (m.kind, m.stage.as_str()))
        .collect();
    assert_eq!(
        kinds,
        [
            (ModelKind::Candidate, "lora-r8"),
            (ModelKind::Release, "release")
        ]
    );
    assert!(observed.models[0]
        .lineage
        .iter()
        .any(|l| l.contains("trained on sft")));
    assert_eq!(source.jobs().unwrap(), Vec::new(), "no job ran in the demo");

    // Without the machine's configuration: no verdicts, no jobs, and why.
    let bare = RunDirectories::discover(&project.root);
    let unread = bare.overview().unwrap();
    assert!(unread.runs.iter().all(|r| r.verdict.is_none()));
    assert!(unread.verdicts_unread.is_some());
    assert!(bare.jobs().is_err());
}

fn status(id: &str) -> RunStatus {
    RunStatus {
        id: RunId(id.into()),
        verdict: Some(Verdict::Complete),
        reason: Some("every stage committed".into()),
        action: None,
        committed: 3,
        total: 3,
        running: Vec::new(),
    }
}

fn finding(rule: &str, evidence: Evidence) -> Finding {
    Finding {
        run: run_id(),
        severity: Severity::Warning,
        rule: rule.into(),
        text: format!("{rule} found"),
        evidence,
    }
}

fn arm() -> Arm {
    Arm {
        model: None,
        pass_rate: None,
        trials: None,
    }
}

pub(crate) fn observed() -> Observation {
    Observation {
        // seed: a value the fixture carries; nothing here draws from it.
        seed: 1,
        evaluations: vec![EvaluationRow {
            stage: "eval".into(),
            candidate: "lora".into(),
            generation: 1,
            purpose: None,
            task_set: "held-out".into(),
            tasks: 2,
            decision: Some("inconclusive".into()),
            baseline: arm(),
            candidate_arm: arm(),
            wins: None,
            losses: None,
            pairs: None,
            p: None,
            difference: None,
            interval: None,
            interval_tasks: 0,
            uncounted_share: None,
            task_rates: Vec::new(),
            arms: vec!["eval/_arms/baseline".into(), "eval/_arms/candidate".into()],
        }],
        models: vec![ModelRow {
            kind: ModelKind::Candidate,
            stage: "lora".into(),
            generation: 1,
            summary: "step 3 selected".into(),
            lineage: Vec::new(),
            trained: None,
            candidate: None,
        }],
        findings: Vec::new(),
    }
}

fn session() -> Session {
    let mut fixture = model();
    fixture.overview = Slot::Ready(Overview {
        runs: vec![status(crate::fixture::RUN), status("runs/beta")],
        findings: vec![
            finding("stopped_early", Evidence::Training("lora".into())),
            finding("uncounted_slots", Evidence::Evaluation("eval".into())),
            finding("infrastructure_decided", Evidence::Attempts(STAGE.into())),
        ],
        ..Overview::default()
    });
    fixture
        .observations
        .insert(run_id(), Slot::Ready(observed()));
    Session::new(fixture)
}

#[test]
fn a_finding_leads_to_its_evidence_and_back() {
    let mut s = session();
    s.keys(&[Key::ch('0')]);
    assert_eq!(s.state.view(), View::Overview);
    assert!(s.subscribed().contains(&Subscription::Overview));

    // To the findings; the first is a training stage's curves.
    s.keys(&[Key::ch('l')]);
    assert_eq!(s.state.focus, Pane::Findings);
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Training);
    assert_eq!(s.state.location.training.as_deref(), Some("lora"));
    s.keys(&[Key::ctrl('o')]);
    assert_eq!(s.state.view(), View::Overview);

    // The second is an evaluation: shown selected among the run's.
    s.keys(&[Key::ch('l'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Evaluations);
    assert!(s
        .subscribed()
        .contains(&Subscription::Observation(run_id())));
    assert_eq!(
        s.selected(Pane::Evaluations),
        Some(RowId::Evaluation("eval".into()))
    );
    // Drilled into: its candidate arm's trials.
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(
        s.state.location.stage.as_deref(),
        Some("eval/_arms/candidate")
    );

    // The third is an attempt stage's trials.
    s.keys(&[
        Key::ctrl('o'),
        Key::ctrl('o'),
        Key::ch('l'),
        Key::ch('G'),
        ENTER,
    ]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(s.state.location.stage.as_deref(), Some(STAGE));
}

#[test]
fn a_run_of_the_overview_opens_its_stages_and_a_candidate_its_curves() {
    let mut s = session();
    s.keys(&[Key::ch('0'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Runs);
    assert_eq!(s.state.location.run, Some(RunId("runs/beta".into())));
    assert_eq!(
        s.selected(Pane::Runs),
        Some(RowId::Run(RunId("runs/beta".into())))
    );

    s.keys(&[Key::ch('k')]);
    s.event(Event::Data);
    s.keys(&[Key::ch('7')]);
    assert_eq!(s.state.view(), View::Models);
    assert_eq!(s.selected(Pane::Models), Some(RowId::Model("lora".into())));
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Training);
    assert_eq!(s.state.location.training.as_deref(), Some("lora"));

    s.keys(&[Key::ch('8')]);
    assert!(s.subscribed().contains(&Subscription::Jobs));
}

#[test]
fn a_stored_release_lists_the_lineage_it_came_by_beside_the_runs_candidates() {
    use splinter_app::read::stored_release;
    use splinter_sdk::lineage::{Lineage, Node, NodeKind};

    let id = format!("blake3:{}", "ab".repeat(32));
    let walked = Lineage {
        nodes: vec![
            Node {
                id: id.clone(),
                kind: NodeKind::Release,
                label: "the release".into(),
            },
            Node {
                id: "blake3:dd".into(),
                kind: NodeKind::Dataset,
                label: "sft of runs/vim".into(),
            },
        ],
        edges: Vec::new(),
        up: None,
        down: None,
    };
    let row = stored_release(&id, "lora-r8", "2026-12-01", &["stable".into()], &walked);
    assert_eq!(row.kind, ModelKind::Stored);
    assert_eq!(row.stage, format!("release {}", "ab".repeat(6)));
    assert!(
        row.summary.contains("lora-r8") && row.summary.contains("as stable"),
        "{}",
        row.summary
    );
    assert_eq!(row.lineage, ["dataset: sft of runs/vim"]);

    // The demo's state root holds no release: its runs list only their own.
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root)
        .with_services(demo::services(&project.root).unwrap());
    let observed = source.observation(&RunId(demo::RUN.into())).unwrap();
    assert!(
        observed.models.iter().all(|m| m.kind != ModelKind::Stored),
        "{:?}",
        observed.models
    );
}
