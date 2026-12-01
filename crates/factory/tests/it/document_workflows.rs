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
