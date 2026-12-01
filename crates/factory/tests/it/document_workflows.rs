// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate with one command, for
// its clients. If your team needs expertise in teaching models what your
// documents say, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The standard workflows that learn from documents ask their caller for
//! documents, three roles and nothing else: no agent profile (closed-book
//! answering is the model's), no path, and no parameter without a default
//! but the seed, which the command line draws when it is not given.

use splinter_factory::graph;
use splinter_factory::stdlib::workflow;

/// Every workflow of the document path, with the roles it takes.
const WORKFLOWS: [(&str, &[&str]); 6] = [
    ("corpus.prepare@1", &[]),
    ("knowledge.tasks@1", &["teacher"]),
    ("knowledge.experience@1", &["judge", "student", "teacher"]),
    ("knowledge.datasets@1", &["student"]),
    ("knowledge.assessment@1", &["judge", "student"]),
    ("learning.documents@1", &["judge", "student", "teacher"]),
];

#[test]
fn the_document_workflows_need_only_documents_roles_and_a_seed() {
    for (name, roles) in WORKFLOWS {
        let recipe = graph::parse(workflow(name).unwrap_or_else(|| panic!("{name} is standard")))
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(
            recipe.models.keys().map(String::as_str).collect::<Vec<_>>(),
            roles,
            "{name}"
        );
        assert!(
            recipe.agents.is_empty(),
            "{name}: closed-book answering needs no agent"
        );
        let required: Vec<&str> = recipe
            .params
            .iter()
            .filter(|(_, spec)| spec.default.is_none())
            .map(|(param, _)| param.as_str())
            .collect();
        assert!(
            required.iter().all(|p| *p == "seed"),
            "{name} needs {required:?}"
        );
    }
    // The one a person runs binds its seed beside everything else.
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    assert_eq!(all.inputs.keys().collect::<Vec<_>>(), ["documents"]);
    assert!(all.params.contains_key("seed"));
}

/// The release is not blocked by every abstained or undecided slot: the
/// workflow states how many an evaluation may leave unpaired and how far
/// retention may fall, as parameters its caller can change, and hands both to
/// the promotion.
#[test]
fn the_release_states_how_much_an_evaluation_may_leave_undecided() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    for param in ["max_unpaired_share", "retention_margin"] {
        let spec = all.params.get(param).unwrap_or_else(|| panic!("{param}"));
        assert!(
            spec.default.as_ref().is_some_and(|d| d.is_number()),
            "{param}"
        );
    }
    let release = all.stages.iter().find(|s| s.id == "release").unwrap();
    for param in ["max_unpaired_share", "retention_margin"] {
        assert_eq!(
            release.params[param],
            format!("$params.{param}"),
            "the release is given {param}"
        );
    }
}

/// Transfer asks whether a candidate can read documents it never saw, so both
/// of its arms are shown the passage; the exam asks what training put in the
/// weights, so its arms are not.
#[test]
fn the_transfer_arms_read_the_documents_and_the_exam_arms_do_not() {
    let assessment = graph::parse(workflow("knowledge.assessment@1").unwrap()).unwrap();
    let open_book = |id: &str| {
        assessment
            .stages
            .iter()
            .find(|s| s.id == id)
            .unwrap_or_else(|| panic!("{id}"))
            .params
            .get("open_book")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    };
    assert!(open_book("base_transfer") && open_book("candidate_transfer"));
    assert!(!open_book("base_exam") && !open_book("candidate_exam"));
}

/// The significance level is shared among the comparisons that decide the
/// release (the target and the retention it requires), not among the control
/// that decides nothing.
#[test]
fn the_assessment_divides_alpha_among_the_comparisons_the_release_requires() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let release = all.stages.iter().find(|s| s.id == "release").unwrap();
    let required = release.params["requires"].as_array().unwrap().len();
    let assessment = graph::parse(workflow("knowledge.assessment@1").unwrap()).unwrap();
    for id in ["target", "transfer", "retention"] {
        let stage = assessment.stages.iter().find(|s| s.id == id).unwrap();
        assert_eq!(stage.params["comparisons"], required, "{id}");
    }
}

/// Tasks about the documents set aside for transfer are only asked, so no
/// practice and exam split is made of them.
#[test]
fn the_unseen_documents_tasks_are_generated_without_a_split() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let unseen = all.stages.iter().find(|s| s.id == "unseen").unwrap();
    assert_eq!(unseen.params["params"]["split"], false);
    assert!(unseen.params["params"].get("exam_percent").is_none());
}

/// Continued pretraining stays off until a measured run shows it beats the
/// supervised stage alone at held retention, and the parameter says so.
#[test]
fn continued_pretraining_is_off_by_default_until_it_is_measured_to_help() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let cpt = all.params.get("cpt").unwrap();
    assert_eq!(cpt.default, Some(serde_json::json!(false)));
    let said = cpt.description.as_deref().unwrap_or_default();
    assert!(said.contains("measured"), "{said}");
}

/// A corpus too small to train on stops the run at its datasets: the floor is
/// a parameter with a default of 50 records, handed to both training stages.
#[test]
fn a_record_floor_is_a_parameter_of_both_training_stages() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    assert_eq!(
        all.params.get("min_records").unwrap().default,
        Some(serde_json::json!(50))
    );
    for id in ["cpt_train", "sft_train"] {
        let stage = all.stages.iter().find(|s| s.id == id).unwrap();
        assert_eq!(stage.params["min_records"], "$params.min_records", "{id}");
    }
}

/// The replay's answers wait for the record floor: a run that cannot train
/// asks the base nothing for them.
#[test]
fn the_replay_answers_wait_for_the_supervised_datasets_record_floor() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let floor = all.stages.iter().find(|s| s.id == "sft_floor").unwrap();
    assert_eq!(floor.uses, "dataset.floor");
    assert_eq!(floor.params["min_records"], "$params.min_records");
    let answers = all
        .stages
        .iter()
        .find(|s| s.id == "replay_answers")
        .unwrap();
    assert_eq!(
        answers.inputs.get("after"),
        Some(&graph::Binding::Many(vec![
            "$stages.sft_floor.floor".to_owned()
        ]))
    );
}

/// The supervised stage rehearses the base's own code-verified answers to
/// anchor tasks, drawn from the run's seed under a salt of their own and
/// leaving out every task the retention anchors hold, at the share the
/// workflow states: what the exam of retention asks is not what is rehearsed.
#[test]
fn the_default_plan_rehearses_anchor_tasks_disjoint_from_the_retention_anchors() {
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let sft = all.stages.iter().find(|s| s.id == "sft_train").unwrap();
    assert_eq!(sft.params["replay_share"], "$params.replay_share");
    assert_eq!(
        all.params.get("replay_share").unwrap().default,
        Some(serde_json::json!(0.3))
    );
    let replay = sft.inputs.get("replay").expect("sft_train binds a replay");
    assert_eq!(
        replay,
        &graph::Binding::Many(vec!["$stages.replay.dataset".to_owned()])
    );
    let anchors = all.stages.iter().find(|s| s.id == "replay_tasks").unwrap();
    assert_eq!(anchors.uses, "task.anchor");
    assert_eq!(anchors.params["seed"], "$params.seed");
    assert_eq!(anchors.params["salt"], "replay");
    assert_eq!(
        anchors.params["exclude"],
        serde_json::json!({ "seed": "$params.seed", "count": "$params.anchors" })
    );
    // The retention anchors are the assessment's, drawn from the run's seed.
    let assessment = all.stages.iter().find(|s| s.id == "assessment").unwrap();
    assert_eq!(assessment.params["params"]["seed"], "$params.seed");
    assert_eq!(assessment.params["params"]["anchors"], "$params.anchors");
}
