// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the Capabilities view (`a`) lists each capability with where it
//! stands and why, judged by the project's evaluations; a refused file says
//! why. The selected capability's evidence is listed below it, and each
//! piece opens the stage it is in: an evaluation among its run's, a
//! candidate's curves, a baseline's trials; back returns to it. The
//! overview counts them. The readers judge the demo project's capability
//! from its real runs.

use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{CapabilityEvidence, CapabilityRow, EvidenceKind, Model, RunId};
use splinter_app::value::Slot;
use splinter_app::Subscription;

use crate::fixture::{self, Session, BACK, ENTER, STAGE};

fn evidence(kind: EvidenceKind, stage: &str) -> CapabilityEvidence {
    CapabilityEvidence {
        kind,
        run: Some(fixture::run_id()),
        stage: stage.into(),
        text: format!("{} at {stage}", kind.as_str()),
    }
}

fn with_capabilities() -> Model {
    let mut model = fixture::model();
    model
        .observations
        .insert(fixture::run_id(), Slot::Ready(crate::project::observed()));
    model.capabilities = Slot::Ready(vec![
        CapabilityRow {
            name: "greet".into(),
            description: Some("Greet as asked.".into()),
            evaluations: vec!["collections/held.yaml".into()],
            status: Some("improvement-measured".into()),
            why: "sft improved on its evaluation collections".into(),
            evidence: vec![
                evidence(EvidenceKind::Candidate, "sft"),
                evidence(EvidenceKind::Evaluation, "eval"),
                evidence(EvidenceKind::Baseline, STAGE),
            ],
        },
        CapabilityRow {
            name: "broken".into(),
            description: None,
            evaluations: Vec::new(),
            status: None,
            why: "capabilities/broken.yaml: the description is empty".into(),
            evidence: Vec::new(),
        },
    ]);
    model
}

fn ids(s: &Session, pane: Pane) -> Vec<RowId> {
    splinter_app::project::row_ids(&s.state, &s.model, pane)
}

#[test]
fn a_capabilitys_evidence_leads_to_the_stages_it_is_in_and_back() {
    let mut s = Session::new(with_capabilities());
    s.keys(&[Key::ch('a')]);
    assert_eq!(s.state.view(), View::Capabilities);
    assert!(s.subscribed().contains(&Subscription::Capabilities));
    assert_eq!(
        ids(&s, Pane::Capabilities),
        [
            RowId::Capability("greet".into()),
            RowId::Capability("broken".into())
        ]
    );
    s.keys(&[ENTER]);
    assert_eq!(s.state.focus, Pane::Evidence);
    assert_eq!(ids(&s, Pane::Evidence).len(), 3);

    // The evaluation, selected among its run's.
    s.keys(&[Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Evaluations);
    assert_eq!(s.state.location.run, Some(fixture::run_id()));
    assert_eq!(
        s.selected(Pane::Evaluations),
        Some(RowId::Evaluation("eval".into()))
    );
    s.keys(&[BACK]);
    assert_eq!(s.state.view(), View::Capabilities);
    assert_eq!(s.selected(Pane::Evidence), Some(RowId::Evidence(1)));

    // The baseline: its trials; the candidate: its curves.
    s.keys(&[Key::ch('l'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(s.state.location.stage.as_deref(), Some(STAGE));
    s.keys(&[BACK, Key::ch('l'), Key::ch('g'), Key::ch('g'), ENTER]);
    assert_eq!(s.state.view(), View::Training);
    assert_eq!(s.state.location.training.as_deref(), Some("sft"));

    // The overview counts them.
    s.keys(&[Key::ch('0')]);
    let rows = splinter_app::project::next::rows(&s.state, &s.model);
    let counted = rows.iter().find(|r| r.id == "capabilities").unwrap();
    assert!(counted.state.starts_with("2 capabilities"), "{counted:?}");
}

#[test]
fn the_demo_projects_capability_is_judged_by_its_evaluations() {
    use splinter_app::demo;
    use splinter_app::read::{ProjectSource, RunDirectories};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    std::fs::create_dir_all(project.root.join("capabilities")).unwrap();
    std::fs::write(
        project.root.join("capabilities/vim.yaml"),
        "schema: splinter.capability/v1\ndescription: Edit files with vim.\n\
         tasks: [collections/vim.yaml]\nobjectives: [sft]\nevaluations: [collections/vim.yaml]\n\
         acceptance: { min_pass_rate: 0.5 }\n",
    )
    .unwrap();
    // seed: the evaluations' intervals; the status does not depend on it.
    let source = RunDirectories::discover(&project.root)
        .with_seed(3)
        .with_services(demo::services(&project.root).unwrap());
    let rows = source.capabilities().unwrap();
    assert_eq!(rows.len(), 1);
    let vim = &rows[0];
    assert_eq!(vim.description.as_deref(), Some("Edit files with vim."));
    assert!(vim.status.is_some(), "{vim:?}");
    assert!(
        vim.evidence
            .iter()
            .any(|e| e.kind == EvidenceKind::Evaluation && e.run == Some(RunId(demo::RUN.into()))),
        "{vim:#?}"
    );

    // Without the machine's configuration, nothing judges them.
    assert!(RunDirectories::discover(&project.root)
        .capabilities()
        .unwrap_err()
        .contains("no machine configuration"));
}
