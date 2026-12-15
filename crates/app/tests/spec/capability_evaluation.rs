// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements candidate evaluations and release decisions
// generated from what a capability states, with no pipeline written by hand,
// for its clients. If your team needs expertise in evaluating and releasing
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a candidate is evaluated on a capability and promoted by its
//! requirements from the workbench, as `splinter capability evaluate
//! --promote` does. In the Models view a candidate's menu opens the command
//! line on `:evaluate CAPABILITY` (the project's one capability filled in);
//! in the Capabilities view a capability's menu evaluates its newest
//! candidate. A release offers it not, a capability with no candidate says
//! why, and a read-only session says the command. Performed over the demo,
//! the plans are written and the candidate's run is forked.

use splinter_app::control::capabilities::EvaluateAsk;
use splinter_app::control::{Outcome, Request};
use splinter_app::demo;
use splinter_app::ids::{Pane, RowId};
use splinter_app::input::Key;
use splinter_app::menu::MenuAction;
use splinter_app::model::{
    CapabilityEvidence, CapabilityRow, EvidenceKind, ModelKind, ModelRow, Observation,
};
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Event};

use crate::fixture::{model, run_id, Session, ENTER};

fn row(kind: ModelKind, stage: &str) -> ModelRow {
    ModelRow {
        kind,
        stage: stage.into(),
        generation: 1,
        summary: String::new(),
        lineage: Vec::new(),
        trained: None,
        candidate: None,
    }
}

fn capability(name: &str, evidence: Vec<CapabilityEvidence>) -> CapabilityRow {
    CapabilityRow {
        name: name.into(),
        description: Some("Greet as asked.".into()),
        evaluations: vec!["collections/held.yaml".into()],
        status: Some("in-development".into()),
        why: String::new(),
        evidence,
    }
}

fn trained(stage: &str) -> CapabilityEvidence {
    CapabilityEvidence {
        kind: EvidenceKind::Training,
        run: Some(run_id()),
        stage: stage.into(),
        text: format!("{stage} is trained and not evaluated on its collections yet"),
    }
}

fn session(capabilities: Vec<CapabilityRow>) -> Session {
    let mut fixture = model();
    fixture.observations.insert(
        run_id(),
        Slot::Ready(Observation {
            // seed: the intervals' seed of an observation this spec reads no interval of.
            seed: 1,
            evaluations: Vec::new(),
            models: vec![
                row(ModelKind::Candidate, "lora"),
                row(ModelKind::Release, "release"),
            ],
            findings: Vec::new(),
        }),
    );
    fixture.capabilities = Slot::Ready(capabilities);
    let mut s = Session::new(fixture);
    s.state.read_only = false;
    s
}

fn menu_item(s: &mut Session) -> (String, Option<String>) {
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let item = menu
        .items
        .iter()
        .find(|i| i.action == MenuAction::Evaluate)
        .unwrap_or_else(|| panic!("no evaluation offered: {menu:?}"));
    (item.label.clone(), item.disabled.clone())
}

fn choose(s: &mut Session) {
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::Evaluate)
        .unwrap();
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
}

fn asked(s: &Session) -> Option<EvaluateAsk> {
    s.effects.iter().rev().find_map(|e| match e {
        Effect::Control(Request::Evaluate(ask)) => Some(ask.as_ref().clone()),
        _ => None,
    })
}

fn ask(capability: &str, stage: &str) -> EvaluateAsk {
    EvaluateAsk {
        capability: capability.into(),
        candidate: format!("{}#{stage}", run_id().0),
    }
}

#[test]
fn a_candidate_in_the_models_view_is_evaluated_on_the_capability_typed() {
    let mut s = session(vec![capability("greet", Vec::new())]);
    s.keys(&[Key::ch('7')]);
    s.state.focus = Pane::Models;
    s.event(Event::Data);
    s.state.pane_mut(Pane::Models).selected = Some(RowId::Model("release".into()));
    let (_, why) = menu_item(&mut s);
    assert!(
        why.is_some_and(|w| w.contains("candidate")),
        "a release is no candidate"
    );
    s.state.mode = Mode::Normal;

    s.state.pane_mut(Pane::Models).selected = Some(RowId::Model("lora".into()));
    let (label, why) = menu_item(&mut s);
    assert_eq!(why, None, "{label}");
    choose(&mut s);
    assert_eq!(
        s.state.mode,
        Mode::Command {
            text: "evaluate greet".into()
        },
        "the project's one capability is filled in"
    );
    s.keys(&[ENTER]);
    assert_eq!(asked(&s), Some(ask("greet", "lora")));

    // A read-only session says the command that does it.
    s.state.read_only = true;
    s.effects.clear();
    s.keys(&[Key::ch(':')]);
    s.typed("evaluate greet");
    s.keys(&[ENTER]);
    assert_eq!(asked(&s), None);
    let notice = s.state.notice.as_ref().unwrap().text.clone();
    assert!(
        notice
            .contains("splinter capability evaluate greet --candidate 'runs/alpha#lora' --promote"),
        "{notice}"
    );
}

#[test]
fn a_capability_evaluates_its_newest_candidate() {
    let mut s = session(vec![
        capability("greet", vec![trained("lora-r8"), trained("lora")]),
        capability("unmeasured", Vec::new()),
    ]);
    s.keys(&[Key::ch('a')]);
    s.state.focus = Pane::Capabilities;
    s.event(Event::Data);
    s.state.pane_mut(Pane::Capabilities).selected = Some(RowId::Capability("unmeasured".into()));
    let (_, why) = menu_item(&mut s);
    assert!(
        why.is_some_and(|w| w.contains("no candidate")),
        "nothing to evaluate"
    );
    s.state.mode = Mode::Normal;

    s.state.pane_mut(Pane::Capabilities).selected = Some(RowId::Capability("greet".into()));
    let (label, why) = menu_item(&mut s);
    assert_eq!(why, None);
    assert!(label.contains("lora of runs/alpha"), "{label}");
    choose(&mut s);
    assert_eq!(asked(&s), Some(ask("greet", "lora")));
}

#[test]
fn an_evaluation_writes_its_plans_and_forks_the_candidates_run() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    for (name, task) in [("held", "eval/001-held"), ("kept", "eval/002-held")] {
        std::fs::write(
            project.root.join(format!("collections/{name}.yaml")),
            format!("schema: splinter.collection/v1\nname: {name}\nroot: tasks/vim\ninclude: [{task}]\n"),
        )
        .unwrap();
    }
    std::fs::create_dir_all(project.root.join("capabilities")).unwrap();
    std::fs::write(
        project.root.join("capabilities/vim.yaml"),
        "schema: splinter.capability/v1\ndescription: Edit with vim.\n\
         evaluations: [collections/held.yaml]\nacceptance: { min_pass_rate: 0.9 }\n\
         retention: { collections: [collections/kept.yaml], max_drop: 0.1 }\n",
    )
    .unwrap();
    std::fs::write(
        project.root.join("environments/default.yaml"),
        std::fs::read_to_string(project.root.join("environments/vim.yaml")).unwrap(),
    )
    .unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // A controller that ends at once: the job is submitted, nothing runs.
    let controller = splinter_sdk::project::ControllerCommand {
        program: "/bin/true".into(),
        flags: Vec::new(),
    };
    // seed: the comparisons' seed; nothing here compares.
    let control = demo::control(&project.root, &base, Some(&controller), 1).unwrap();
    let outcome = control.perform(&Request::Evaluate(Box::new(EvaluateAsk {
        capability: "vim".into(),
        candidate: format!("{}#lora-r8", demo::RUN),
    })));
    // The fork is made and handed to be carried out as a job, which checks
    // the run as `run --detach` does: the demo machine names no brain for
    // the evaluations, and that is what refuses it.
    match outcome {
        Outcome::Failed { error, .. } => assert!(error.contains("brain"), "{error}"),
        other => panic!("{other:?}"),
    }
    let plans: Vec<_> = std::fs::read_dir(project.root.join("evaluations/vim"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(plans.len(), 2, "{plans:?}");
    let forked = project.root.join(format!("{}-evaluated", demo::RUN));
    assert!(
        forked.join("fork.json").is_file(),
        "the candidate's run is forked"
    );
}
