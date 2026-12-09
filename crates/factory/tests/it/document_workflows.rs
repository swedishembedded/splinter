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
const WORKFLOWS: [(&str, &[&str]); 7] = [
    ("corpus.prepare@1", &[]),
    ("knowledge.tasks@1", &["teacher"]),
    ("knowledge.experience@1", &["judge", "student", "teacher"]),
    ("knowledge.datasets@1", &["student"]),
    ("knowledge.assessment@1", &["judge", "student"]),
    ("knowledge.assessment@2", &["judge", "student"]),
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
    let assessment = graph::parse(workflow("knowledge.assessment@2").unwrap()).unwrap();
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
    let assessment = graph::parse(workflow("knowledge.assessment@2").unwrap()).unwrap();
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

/// The replay's answers and continued pretraining wait for the record floor,
/// as an ordering only: the compiled plan has them after the floor stage and
/// binds nothing of it, so what the floor reads is no part of their identity.
#[test]
fn the_replay_answers_and_continued_pretraining_wait_for_the_record_floor_and_bind_nothing_of_it() {
    // The workflow's unbound roles, inputs and seed are problems of a plan
    // nobody bound; the stages and what they wait for are compiled all the same.
    let (plan, _unbound) = graph::compile_partly(
        workflow("learning.documents@1").unwrap(),
        &splinter_factory::builtins::registry(),
        &|path| splinter_factory::stdlib::load(path, &|p| Err(format!("{p}: no such file"))),
    )
    .unwrap();
    let stage = |id: &str| plan.stages.iter().find(|s| s.id == id).unwrap();
    assert_eq!(stage("sft_floor").operation, "dataset.floor");
    let waiting = stage("replay_answers");
    assert!(waiting.depends_on.contains(&"sft_floor".to_owned()));
    assert!(
        waiting.inputs.values().flatten().all(|source| !matches!(
            source,
            graph::Source::Stage { stage, .. } if stage == "sft_floor"
        )),
        "replay_answers binds a product of the floor"
    );
    // Continued pretraining is left out by default; the recipe still orders it.
    let recipe = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let cpt = recipe.stages.iter().find(|s| s.id == "cpt_train").unwrap();
    assert_eq!(cpt.after, ["sft_floor"]);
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
    // The retention anchors are drawn once, from the run's seed, and the base answers them once:
    // the replay is sized by those answers and the assessment compares against them.
    let retention = all.stages.iter().find(|s| s.id == "anchor").unwrap();
    assert_eq!(retention.params["seed"], "$params.seed");
    assert_eq!(retention.params["count"], "$params.anchors");
    let base = all.stages.iter().find(|s| s.id == "base_anchor").unwrap();
    assert_eq!(base.after, ["sft_floor"]);
    assert_eq!(
        anchors.inputs.get("baseline"),
        Some(&graph::Binding::One(
            "$stages.base_anchor.answers".to_owned()
        ))
    );
    assert_eq!(anchors.after, ["sft_floor"]);
    let assessment = all.stages.iter().find(|s| s.id == "assessment").unwrap();
    assert_eq!(
        assessment.inputs.get("base_anchor"),
        Some(&graph::Binding::One(
            "$stages.base_anchor.answers".to_owned()
        ))
    );
}

/// The supervised stage's defaults hold what a run that forgot its anchors
/// taught: one epoch (three drove the training loss to 0.0045 against 0.80
/// held out), a stated learning rate, validation watched eight times with a
/// patience of two so the best evaluation is exported, and a replay sized
/// from the supervised records by the share, not a count that rehearses each
/// replayed record several times a supervised one.
#[test]
fn the_default_training_is_one_epoch_with_the_best_validation_step_and_a_replay_sized_by_its_share()
{
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    assert_eq!(
        all.params.get("training").unwrap().default,
        Some(serde_json::json!({
            "rank": 16, "epochs": 1, "learning_rate": 0.0001, "evaluations": 8, "patience": 2
        }))
    );
    assert!(
        !all.params.contains_key("replay_tasks"),
        "the replay's size follows from its share and the supervised records"
    );
    let anchors = all.stages.iter().find(|s| s.id == "replay_tasks").unwrap();
    assert_eq!(anchors.params["replay_share"], "$params.replay_share");
    assert!(anchors.params.get("count").is_none());
    assert_eq!(
        anchors.inputs.get("dataset"),
        Some(&graph::Binding::One("$stages.datasets.sft".to_owned()))
    );
}

/// How many bytes of a document one request shows is the person's to set from
/// the workflow that runs the whole learning, and reaches the stage that asks
/// the teacher: a parameter of `learning.documents@1` and `knowledge.tasks@1`,
/// passed down by each.
#[test]
fn the_window_a_request_shows_is_a_parameter_of_the_workflows_that_generate_tasks() {
    for name in ["knowledge.tasks@1", "learning.documents@1"] {
        let text = workflow(name).unwrap();
        let recipe = graph::parse(text).unwrap();
        assert!(recipe.params.contains_key("window_bytes"), "{name}");
        assert!(
            text.contains("window_bytes: $params.window_bytes"),
            "{name}"
        );
    }
}

/// A window under the least the generator accepts is refused when the plan is
/// made, naming that least, not at the first request.
#[test]
fn a_window_too_small_to_show_a_section_is_refused_when_the_plan_is_made() {
    let generate = splinter_factory::builtins::registry();
    let check = |bytes: usize| {
        generate
            .get("task.generate")
            .unwrap()
            .check(&serde_json::json!({ "model": "teacher", "window_bytes": bytes }))
    };
    let least = splinter_knowledge::tasks::LEAST_WINDOW_BYTES;
    let refused = check(least - 1).unwrap_err();
    assert!(
        refused.contains("window_bytes") && refused.contains(&least.to_string()),
        "{refused}"
    );
    assert!(check(least).is_ok());
}

/// A recipe a user may name keeps its version's contract: `knowledge.assessment@1`
/// still builds and answers the retention anchors itself (a seed and a count),
/// and the version that takes them, with the base's answers to them, as inputs
/// is `@2`, which `learning.documents@1` runs. The base's answers are asked
/// as many times, in as long a deadline, as the candidate's.
#[test]
fn the_assessment_that_takes_the_base_answers_to_the_anchors_is_a_new_version() {
    let first = graph::parse(workflow("knowledge.assessment@1").unwrap()).unwrap();
    assert!(first.params.contains_key("seed") && first.params.contains_key("anchors"));
    assert!(!first.inputs.contains_key("base_anchor"));
    let second = graph::parse(workflow("knowledge.assessment@2").unwrap()).unwrap();
    assert!(!second.params.contains_key("seed") && !second.params.contains_key("anchors"));
    assert!(second.inputs.contains_key("anchors") && second.inputs.contains_key("base_anchor"));

    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    let stage = |id: &str| all.stages.iter().find(|s| s.id == id).unwrap();
    let assessment = stage("assessment");
    assert_eq!(assessment.params["recipe"], "std:knowledge.assessment@2");
    // The base's answers are asked as many times as the assessment is told
    // the candidate's are, and the candidate's attempts at the anchors are
    // that same parameter of `knowledge.assessment@2`.
    let base = &stage("base_anchor").params;
    let passed_on = &assessment.params["params"];
    assert_eq!(base["attempts"], "$params.assessment_attempts");
    assert_eq!(passed_on["attempts"], "$params.assessment_attempts");
    let candidate = graph::parse(workflow("knowledge.assessment@2").unwrap()).unwrap();
    let candidate_anchor = candidate
        .stages
        .iter()
        .find(|s| s.id == "candidate_anchor")
        .unwrap();
    assert_eq!(candidate_anchor.params["attempts"], "$params.attempts");
    // Neither side has a deadline: the base's stage names none, the
    // assessment passes none on, and the candidate's defaults to none.
    assert!(!base.as_object().unwrap().contains_key("deadline_seconds"));
    assert!(!passed_on
        .as_object()
        .unwrap()
        .contains_key("deadline_seconds"));
    assert_eq!(
        candidate_anchor.params["deadline_seconds"],
        "$params.deadline_seconds"
    );
    assert!(candidate.params["deadline_seconds"]
        .default
        .clone()
        .unwrap_or_default()
        .is_null());
}

/// `knowledge.assessment@1` is the two stages that build and answer the
/// retention anchors, then `knowledge.assessment@2` over them: one
/// implementation of the three comparisons, not a near copy.
#[test]
fn the_assessment_that_builds_its_anchors_is_those_stages_and_the_one_that_takes_them() {
    let first = graph::parse(workflow("knowledge.assessment@1").unwrap()).unwrap();
    let stages: Vec<(&str, &str)> = first
        .stages
        .iter()
        .map(|s| (s.id.as_str(), s.uses.as_str()))
        .collect();
    assert_eq!(
        stages,
        [
            ("anchor", "task.anchor"),
            ("base_anchor", "answer.collect"),
            ("assessment", "recipe")
        ]
    );
    let second = graph::parse(workflow("knowledge.assessment@2").unwrap()).unwrap();
    assert_eq!(
        first.stages[2].params["recipe"],
        "std:knowledge.assessment@2"
    );
    // The interface is as it was: every parameter @2 has, and the seed and the
    // count of anchors it does not, every input but the anchors it is given,
    // and the three evaluations.
    for name in second.params.keys() {
        assert!(first.params.contains_key(name), "{name}");
    }
    assert!(first.params.contains_key("seed") && first.params.contains_key("anchors"));
    assert_eq!(
        first.inputs.keys().collect::<Vec<_>>(),
        ["calibration", "candidate", "exam", "transfer"]
    );
    assert_eq!(
        first.outputs.keys().collect::<Vec<_>>(),
        second.outputs.keys().collect::<Vec<_>>()
    );
}

/// Expanded, `knowledge.assessment@1` is the plan it was when it spelled the
/// stages out itself (kept as a fixture), up to the prefix a subrecipe's
/// stages carry.
#[test]
fn the_assessment_that_builds_its_anchors_plans_to_the_stages_and_outputs_it_always_did() {
    let direct = include_str!("fixtures/assessment_direct.yaml");
    let load = |path: &str| match path {
        "fixtures/assessment_direct.yaml" => Ok(direct.to_owned()),
        other => splinter_factory::stdlib::load(other, &|p| Err(format!("{p}: no such file"))),
    };
    let expanded = |recipe: &str, prefix: &str| {
        let first = graph::parse(workflow("knowledge.assessment@1").unwrap()).unwrap();
        let inputs: serde_json::Map<String, serde_json::Value> = first
            .inputs
            .iter()
            .map(|(name, decl)| {
                (
                    name.clone(),
                    serde_json::json!({"kind": decl.kind, "path": "some/input"}),
                )
            })
            .collect();
        let bound: serde_json::Map<String, serde_json::Value> = first
            .inputs
            .keys()
            .map(|name| (name.clone(), serde_json::json!(format!("$inputs.{name}"))))
            .collect();
        let outer = serde_json::json!({
            "schema": "splinter.recipe/v2", "name": "outer", "inputs": inputs,
            "models": {"student": "brain:some/model", "judge": "brain:some/judge"},
            "stages": [{"id": "it", "uses": "recipe", "inputs": bound,
                        "with": {"recipe": recipe, "params": {"seed": 7}}}],
            "outputs": {"target": "$stages.it.target", "transfer": "$stages.it.transfer",
                        "retention": "$stages.it.retention"},
        });
        let plan = graph::compile(
            &serde_json::to_string(&outer).unwrap(),
            &splinter_factory::builtins::registry(),
            &load,
        )
        .unwrap_or_else(|e| panic!("{recipe}: {}", e.0.join("\n")));
        let strip = |text: &str| {
            if prefix.is_empty() {
                text.to_owned()
            } else {
                text.replace(prefix, "it.")
            }
        };
        let mut stages: std::collections::BTreeMap<String, String> = plan
            .stages
            .iter()
            .map(|stage| {
                let mut stage = stage.clone();
                stage.depends_on = stage.depends_on.iter().map(|id| strip(id)).collect();
                stage.depends_on.sort();
                (
                    strip(&stage.id),
                    strip(&serde_json::to_string(&stage).unwrap()),
                )
            })
            .collect();
        stages.insert(
            "outputs".into(),
            strip(&serde_json::to_string(&plan.outputs).unwrap()),
        );
        stages
    };
    assert_eq!(
        expanded("std:knowledge.assessment@1", "it.assessment."),
        expanded("fixtures/assessment_direct.yaml", "")
    );
}
