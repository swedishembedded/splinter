// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose every candidate can be
// traced to the data, the settings and the evidence behind it, for its
// clients. If your team needs expertise in auditable fine-tuning pipelines,
// you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: the Models view's candidate detail. Over the demo project a
//! candidate reads with the parent it continued, its training configuration
//! as resolved, the datasets it trained on and what its release decided;
//! the detail says each of them in lines, leaves out a setting nobody
//! stated, judges each capability requirement, and links to the dataset the
//! candidate trained on.

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::menu::MenuAction;
use splinter_app::model::{
    CandidateDetail, EvaluationRow, Judgement, ModelKind, ModelRow, Observation, Parent,
    ReleaseDecision, Requirement, RunId, TrainingConfiguration,
};
use splinter_app::project::candidates::detail;
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::Event;

use crate::datasets::dataset;
use crate::fixture::{model, run_id, Session, ENTER};

#[test]
fn a_candidate_reads_with_its_parent_configuration_datasets_and_release_decision() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root)
        .with_services(demo::services(&project.root).unwrap());
    let observed = source.observation(&RunId(demo::RUN.into())).unwrap();
    let row = observed
        .models
        .iter()
        .find(|m| m.kind == ModelKind::Candidate && m.stage == "lora-r8")
        .unwrap();
    let candidate = row.candidate.as_ref().expect("its training was recorded");
    assert_eq!(candidate.parent, Parent::Base);
    let c = &candidate.configuration;
    assert_eq!(c.method.as_deref(), Some("lora"));
    assert_eq!(c.base.as_deref(), Some("brain:Qwen/Qwen3-4B"));
    assert_eq!((c.rank, c.steps, c.seed), (Some(8), Some(40), Some(1)));
    assert_eq!(
        (c.learning_rate, c.precision.as_deref()),
        (None, None),
        "a setting the recipe did not state is absent"
    );
    assert_eq!(candidate.datasets, [demo::DATASET_STAGE]);
    let [decision] = candidate.decisions.as_slice() else {
        panic!("one release read it: {:?}", candidate.decisions);
    };
    assert_eq!(decision.release, "release");
    assert!(decision.promoted);
    assert!(decision
        .gates
        .iter()
        .any(|(purpose, _)| purpose == "target"));
    assert_eq!(decision.capability, None);

    // A release, which continued nothing, has none of it.
    assert!(observed
        .models
        .iter()
        .filter(|m| m.kind == ModelKind::Release)
        .all(|m| m.candidate.is_none()));

    // Its detail says it in lines, the evaluations of the run beside it.
    let lines: Vec<String> = detail(row, &observed.evaluations)
        .into_iter()
        .map(|c| c.text)
        .collect();
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));
    assert!(has("parent: the base"), "{lines:?}");
    assert!(
        has("training: lora on brain:Qwen/Qwen3-4B, rank 8, 40 steps, seed 1"),
        "{lines:?}"
    );
    assert!(has("trained on sft"), "{lines:?}");
    assert!(has("evaluation eval-lora-r8 (target)"), "{lines:?}");
    assert!(has("release release promoted it"), "{lines:?}");
    assert!(!has("learning rate"), "{lines:?}");
}

/// A run whose candidate two promotions decided, each on its own
/// evaluation: the candidate is one row with both decisions under it, and
/// each evaluation is listed once with the purpose its stage states.
#[test]
fn a_candidate_two_promotions_decided_is_one_row_with_both_decisions() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let recipe = std::fs::read_to_string(project.root.join(demo::RUN).join("recipe.yaml"))
        .unwrap()
        + "  - id: eval-retained\n    uses: evaluation\n    inputs: { candidate: $stages.lora-r8.model }\n    \
           with: { plan: eval/dev.yaml, agent: sven, baseline: student, purpose: retention }\n  \
           - id: kept\n    uses: promotion\n    inputs: { evaluations: [$stages.eval-retained.evaluation] }\n    \
           with: { promote: true, requires: [retention] }\n";
    demo::fork_run(&project.root, demo::RUN, "runs/vim-kept", &recipe).unwrap();
    let source = RunDirectories::discover(&project.root)
        .with_services(demo::services(&project.root).unwrap());
    let observed = source.observation(&RunId("runs/vim-kept".into())).unwrap();
    let rows: Vec<&ModelRow> = observed
        .models
        .iter()
        .filter(|m| m.kind == ModelKind::Candidate && m.stage == "lora-r8")
        .collect();
    let [row] = rows.as_slice() else {
        panic!("one row for the candidate: {rows:#?}");
    };
    let candidate = row.candidate.as_ref().expect("its training was recorded");
    let releases: Vec<&str> = candidate
        .decisions
        .iter()
        .map(|d| d.release.as_str())
        .collect();
    assert_eq!(releases, ["release", "kept"]);
    let evaluated: Vec<(&str, Option<&str>)> = observed
        .evaluations
        .iter()
        .map(|e| (e.stage.as_str(), e.purpose.as_deref()))
        .collect();
    assert_eq!(
        evaluated,
        [
            ("eval-lora-r8", Some("target")),
            ("eval-retained", Some("retention"))
        ]
    );
    let lines: Vec<String> = detail(row, &observed.evaluations)
        .into_iter()
        .map(|c| c.text)
        .collect();
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));
    assert!(has("release release promoted it"), "{lines:?}");
    assert!(has("release kept promoted it"), "{lines:?}");
    assert!(!has("purpose not recorded"), "{lines:?}");
}

fn evaluation(stage: &str, candidate: &str) -> EvaluationRow {
    let observed = demo_evaluation();
    EvaluationRow {
        stage: stage.into(),
        candidate: candidate.into(),
        ..observed
    }
}

fn demo_evaluation() -> EvaluationRow {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    RunDirectories::discover(&project.root)
        .observation(&RunId(demo::RUN.into()))
        .unwrap()
        .evaluations
        .remove(0)
}

fn continued() -> ModelRow {
    ModelRow {
        kind: ModelKind::Candidate,
        stage: "polish".into(),
        generation: 2,
        summary: "step 12 selected".into(),
        lineage: vec![
            "polish trained on sft, replaying kept".into(),
            "sft holds 5 training and 1 validation records for brain:student".into(),
        ],
        trained: None,
        candidate: Some(CandidateDetail {
            parent: Parent::Champion {
                adapter: "8f31c0aa9b12".into(),
                release: None,
            },
            configuration: TrainingConfiguration {
                method: Some("lora".into()),
                rank: Some(16),
                learning_rate: Some(0.0002),
                precision: Some("bf16".into()),
                ..TrainingConfiguration::default()
            },
            datasets: vec!["sft".into(), "kept".into()],
            decisions: vec![ReleaseDecision {
                release: "release".into(),
                promoted: false,
                eligible: Some(false),
                gates: vec![
                    ("target".into(), "improved".into()),
                    ("retention".into(), "missing".into()),
                ],
                capability: Some("greeting".into()),
                requirements: vec![
                    Judgement {
                        requirement: "acceptance.min_pass_rate".into(),
                        limit: 0.9,
                        state: Requirement::Failed,
                        measured: Some(0.75),
                        evaluation: Some("eval".into()),
                        why: "0.7500 is below 0.9000".into(),
                    },
                    Judgement {
                        requirement: "retention.max_drop".into(),
                        limit: 0.1,
                        state: Requirement::Unmeasured,
                        measured: None,
                        evaluation: None,
                        why: "no evaluation measured it".into(),
                    },
                ],
            }],
        }),
    }
}

#[test]
fn the_detail_names_what_was_continued_what_was_left_out_and_each_requirement_judged() {
    let evaluations = [
        evaluation("eval-polish", "polish"),
        evaluation("x", "other"),
    ];
    let lines: Vec<String> = detail(&continued(), &evaluations)
        .into_iter()
        .map(|c| c.text)
        .collect();
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));
    assert!(
        has("parent: the champion adapter 8f31c0aa9b12, from a release outside this run"),
        "{lines:?}"
    );
    // Only what was resolved: no base, steps, seed or row length.
    assert!(
        has("training: lora, rank 16, learning rate 0.0002, precision bf16") && !has(", seed"),
        "{lines:?}"
    );
    assert!(has("trained on sft, replaying kept"), "{lines:?}");
    assert!(
        has("sft holds 5 training"),
        "the dataset's make-up stays: {lines:?}"
    );
    assert!(
        has("evaluation eval-polish") && !has("evaluation x"),
        "only its own evaluations: {lines:?}"
    );
    assert!(
        has("release release did not promote it, not eligible; gates target improved, retention missing"),
        "{lines:?}"
    );
    assert!(has("capability greeting judged polish:"), "{lines:?}");
    assert!(
        has("acceptance.min_pass_rate (limit 0.9000): failed, measured 0.7500 by eval: 0.7500 is below 0.9000"),
        "{lines:?}"
    );
    assert!(
        has("retention.max_drop (limit 0.1000): unmeasured: no evaluation measured it"),
        "{lines:?}"
    );
}

#[test]
fn a_candidate_links_to_the_dataset_it_trained_on() {
    let mut fixture = model();
    fixture
        .datasets
        .insert(run_id(), Slot::Ready(vec![dataset()]));
    fixture.observations.insert(
        run_id(),
        Slot::Ready(Observation {
            // seed: the intervals' seed of an observation this spec reads no interval of.
            seed: 1,
            evaluations: Vec::new(),
            models: vec![continued()],
            findings: Vec::new(),
        }),
    );
    let mut s = Session::new(fixture);
    s.keys(&[Key::ch('7')]);
    s.state.focus = Pane::Models;
    s.event(Event::Data);
    assert_eq!(
        s.selected(Pane::Models),
        Some(RowId::Model("polish".into()))
    );
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::ShowDataset)
        .expect("a candidate offers its dataset");
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Datasets);
    assert_eq!(s.state.focus, Pane::Records);
    assert_eq!(
        s.selected(Pane::Datasets),
        Some(RowId::Dataset("sft".into()))
    );
}
