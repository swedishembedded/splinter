// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that rehearse what a
// model already does well while it learns what it does not, for its clients.
// If your team needs expertise in continual learning without forgetting, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The document-learning template's replay, record floor and judge
//! calibration, executed: the anchor tasks the supervised stage rehearses,
//! the end of a run whose dataset is below the record floor, and the stages
//! that wait for that floor.

use std::sync::Arc;

use serde_json::Value;
use splinter_factory::run::training::candidate_of;

use crate::document_template::{
    anchor_replies, document_learning_judged, document_learning_of, document_learning_with,
    document_student, document_student_answering, document_student_on, document_teacher,
    DocumentClassroom, Learned, TEMPLATE_SEED,
};
use crate::teacher_judge::{exact_judge, Roles, Scripted};
use crate::template_runs::{run_text, written, Fakes};

/// The supervised stage rehearses the base's own code-verified answers to
/// anchor tasks, at the share the workflow states, and the tasks it
/// rehearses are not the retention anchors the candidate is measured on.
#[test]
fn the_supervised_stage_rehearses_anchor_tasks_that_retention_does_not_ask() {
    let learned = document_learning_with(|recipe| recipe.to_owned());
    let (out, replayed) = (&learned.out, &learned.replayed);
    assert_eq!(replayed.len(), 1, "{replayed:?}");
    assert!(
        replayed[0].0 >= 1 && replayed[0].1 == Some(0.3),
        "{replayed:?}"
    );
    let replay = std::fs::read_to_string(out.join("learn.replay/train.jsonl")).unwrap();
    assert!(replay.lines().count() >= 1, "the base passed anchor tasks");
    let anchors = out.join("learn.anchor");
    let index: Value =
        serde_json::from_slice(&std::fs::read(anchors.join("items.json")).unwrap()).unwrap();
    for item in index["items"].as_array().unwrap() {
        let task: Value = serde_json::from_slice(
            &std::fs::read(
                anchors
                    .join(item["path"].as_str().unwrap())
                    .join("task.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let instruction = task["instruction"].as_str().unwrap();
        assert!(
            !replay.contains(instruction),
            "retention task {instruction:?} is rehearsed"
        );
    }
}

/// The replay rehearses one anchor kind and never the other, which retention
/// keeps apart: retention is reported for each kind, so that the loss on what
/// was never rehearsed is read on its own and not averaged with what was.
#[test]
fn the_replay_never_holds_the_kind_retention_keeps_apart_and_retention_is_reported_by_kind() {
    let learned = document_learning_with(|recipe| recipe.to_owned());
    let out = &learned.out;
    let kind_of = |stage: &str, path: &str| -> String {
        let task: Value = serde_json::from_slice(
            &std::fs::read(out.join(stage).join(path).join("task.json")).unwrap(),
        )
        .unwrap();
        task["task"]["kind"].as_str().unwrap().to_owned()
    };
    let index: Value =
        serde_json::from_slice(&std::fs::read(out.join("learn.replay_tasks/items.json")).unwrap())
            .unwrap();
    let rehearsed: std::collections::BTreeSet<String> = index["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| kind_of("learn.replay_tasks", item["path"].as_str().unwrap()))
        .collect();
    assert_eq!(
        rehearsed.iter().map(String::as_str).collect::<Vec<_>>(),
        ["arithmetic"],
        "the replay holds a kind retention keeps apart"
    );
    let retention: Value = serde_json::from_slice(
        &std::fs::read(out.join("learn.assessment.retention/result.json")).unwrap(),
    )
    .unwrap();
    let by_kind = &retention["statistics"]["by_kind"];
    for kind in ["arithmetic", "format"] {
        assert!(
            by_kind[kind]["tasks"].as_u64().unwrap() > 0
                && by_kind[kind]["pass_rate_difference"].is_number(),
            "{kind}: {by_kind:#}"
        );
    }
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("| format |"), "{report}");
}

/// The replay holds as many anchor tasks as a share of the draws asks for over
/// the supervised records, so no replayed record is drawn more often than a
/// supervised one (a fixed count rehearsed 46 records about eleven times each
/// beside supervised records seen three times, and the model forgot what the
/// replay was there to hold).
#[test]
fn the_replay_is_as_large_as_its_share_of_the_draws_needs_so_no_record_is_drawn_more_often() {
    let learned = document_learning_with(|recipe| recipe.to_owned());
    let lines = |path: &str| {
        std::fs::read_to_string(learned.out.join(path))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
    };
    let sft = lines("learn.datasets.sft/train.jsonl");
    assert_eq!(sft, learned.train_records[0]);
    // ceil(0.3 / 0.7 * sft) in integers: a replay record is drawn once an epoch where a
    // supervised one is.
    let wanted = (3 * sft).div_ceil(7);
    let index: Value = serde_json::from_slice(
        &std::fs::read(learned.out.join("learn.replay_tasks/items.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        index["items"].as_array().unwrap().len(),
        wanted,
        "{sft} records"
    );
    assert_eq!(lines("learn.replay/train.jsonl"), wanted);
}

/// A base that answers right every other arithmetic anchor task of the draws
/// `draws` (seed and size, counting the arithmetic tasks in the order drawn),
/// and the documents' questions as any student of the template does.
fn half_passing_base(draws: &[(u64, usize)]) -> Arc<Scripted> {
    let mut right = Vec::new();
    for (seed, count) in draws {
        let arithmetic: Vec<(String, String)> = anchor_replies(*seed, *count)
            .into_iter()
            .filter(|(_, reply)| reply.starts_with("The answer is"))
            .collect();
        right.extend(arithmetic.into_iter().step_by(2));
    }
    document_student_answering(false, right)
}

/// The replay is sized in records, not tasks: only the base's verified answers
/// are rehearsed, so a base that passes half the arithmetic anchors is asked
/// twice the tasks, and the replay holds the records the share names (within
/// one), drawn no more often than a supervised record.
#[test]
fn the_replay_draws_tasks_until_the_records_the_share_names_are_expected_at_the_base_pass_rate() {
    let base = half_passing_base(&[
        (TEMPLATE_SEED, 24),
        (
            splinter_knowledge::rehearsal::salted_seed(TEMPLATE_SEED, "replay"),
            2 * splinter_factory::collection_ops::MAX_REPLAY_TASKS,
        ),
    ]);
    // A share of 0.8 over a handful of supervised records: a target of 4 records per record.
    let learned = document_learning_of(base, |recipe| {
        recipe.replace("min_records: 1,", "min_records: 1, replay_share: 0.8,")
    });
    let lines = |path: &str| {
        std::fs::read_to_string(learned.out.join(path))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
    };
    let sft = lines("learn.datasets.sft/train.jsonl");
    let target = 4 * sft;
    let records = lines("learn.replay/train.jsonl");
    assert!(
        records.abs_diff(target) <= 1,
        "{records} replay records for a target of {target} ({sft} supervised)"
    );
    // One record per task, so a record is drawn once an epoch at most, as a supervised one is.
    assert!(records <= target + 1, "{records} > {target}");
    let sizing = std::fs::read_to_string(learned.out.join("learn.replay_tasks/report.md")).unwrap();
    // The report states how many attempts the base passed of how many it decided
    // (half of them here), never a rate where a count belongs.
    let line = sizing.lines().find(|l| l.contains("arithmetic")).unwrap();
    let counts: Vec<u64> = line
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .filter_map(|word| word.parse().ok())
        .collect();
    let [passed, decided] = counts[..] else {
        panic!("a pass count and a decided count in {line:?}");
    };
    assert!(
        decided > 1 && 2 * passed.abs_diff(decided - passed) <= decided / 4,
        "{line}"
    );
    assert!(
        line.contains(&format!("passed {passed} of {decided}")),
        "{line}"
    );
}

/// A base that passes no anchor task of the kinds the replay draws gives the
/// replay no rate to size by: the draw is the target, not the bounded maximum
/// (which would only be the same few records drawn many times over), and the
/// report says the replay is likely empty and training unprotected.
#[test]
fn a_base_that_passes_none_of_the_replayed_kind_draws_the_target_and_says_so() {
    let learned = document_learning_of(document_student_on(false, false), |recipe| {
        recipe.to_owned()
    });
    let index: Value = serde_json::from_slice(
        &std::fs::read(learned.out.join("learn.replay_tasks/items.json")).unwrap(),
    )
    .unwrap();
    let drawn = index["items"].as_array().unwrap().len();
    let supervised = std::fs::read_to_string(learned.out.join("learn.datasets.sft/train.jsonl"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    // The recipe's replay share is 0.3: records are 0.3 / 0.7 of the supervised ones.
    let target = (3 * supervised).div_ceil(7);
    assert_eq!(
        drawn, target,
        "{drawn} tasks for {supervised} supervised records"
    );
    let sizing = std::fs::read_to_string(learned.out.join("learn.replay_tasks/report.md")).unwrap();
    assert!(
        sizing.contains("likely empty") && sizing.contains("unprotected"),
        "{sizing}"
    );
}

/// The supervised stage trains one epoch at a stated learning rate, watches
/// the validation records eight times and stops after two evaluations that did
/// not improve, and the adapter it exports is the best evaluation's.
#[test]
fn the_supervised_stage_trains_one_epoch_and_keeps_the_best_validation_step() {
    let learned = document_learning_with(|recipe| recipe.to_owned());
    let sft = learned.train_records[0];
    let params = &learned.params[0];
    // One pass over the supervised records at a share of 0.3 replay: n / 0.7 draws, a record a step.
    let steps = (10 * sft).div_ceil(7);
    assert_eq!(params["steps"], steps, "{params}");
    assert_eq!(params["eval_every"], (steps / 8).max(1), "{params}");
    assert_eq!(
        (params["patience"].as_u64(), params["rank"].as_u64()),
        (Some(2), Some(16)),
        "{params}"
    );
    assert!(params["learning_rate"]
        .as_f64()
        .is_some_and(|lr| (lr - 1e-4).abs() < 1e-12));
    assert!(params.get("epochs").is_none() && params.get("evaluations").is_none());
}

/// Code decides fewer passes than a calibration needs: the run does not fail
/// for it. The judge is left uncalibrated, so every gate that reads the
/// calibration treats it as abstaining on both outcomes and it is never
/// asked; the run goes on through its datasets and assessments, and its
/// report says that the judge was not calibrated, on how many labels, and how
/// many it would need.
#[test]
fn too_few_code_decided_labels_leave_the_judge_uncalibrated_and_unasked_not_the_run_failed() {
    let judge = exact_judge();
    let learned =
        document_learning_judged(judge.clone(), document_student_on(false, true), |recipe| {
            recipe.replace("calibration_labels: 4", "calibration_labels: 1000")
        });
    assert!(
        judge.seen().is_empty(),
        "the uncalibrated judge was asked {} times",
        judge.seen().len()
    );
    assert_eq!(learned.trained, 1, "the run went on to train");
    assert!(learned
        .out
        .join("learn.assessment.retention/result.json")
        .is_file());
    let report = std::fs::read_to_string(learned.out.join("report.md")).unwrap();
    assert!(
        report.contains("judge was not calibrated") && report.contains("needs 1000 passes"),
        "{report}"
    );
}

/// A corpus whose supervised dataset holds fewer records than the floor ends
/// at its datasets and exports, as `train: false` does, and says how many
/// records it got and what the floor is: no trainer is asked and nothing is
/// measured, and the run is complete, not failed.
#[test]
fn a_run_below_the_record_floor_ends_at_its_datasets_and_says_why() {
    let base = document_student_on(false, true);
    let learned = document_learning_of(base.clone(), |recipe| {
        recipe.replace("min_records: 1,", "min_records: 1000,")
    });
    assert_eq!(learned.trained, 0, "no trainer was asked");
    // The floor is decided before the base is asked the anchor tasks the
    // supervised stage would have rehearsed.
    let replay = anchor_replies(
        splinter_knowledge::rehearsal::salted_seed(TEMPLATE_SEED, "replay"),
        48,
    );
    let asked = base.seen().iter().any(|shown| {
        replay
            .iter()
            .any(|(question, _)| shown.contains(question.as_str()))
    });
    assert!(
        !asked,
        "the base answered a replay task of a run that halts"
    );
    let sft = std::fs::read_to_string(learned.out.join("learn.datasets.sft/train.jsonl")).unwrap();
    let records = sft.lines().filter(|l| !l.trim().is_empty()).count();
    let halted = &learned.manifest.halted;
    assert_eq!(halted.len(), 1, "{halted:?}");
    assert_eq!(halted[0].stage, "learn.sft_floor");
    assert!(
        halted[0]
            .reason
            .contains(&format!("{records} training records"))
            && halted[0].reason.contains("1000"),
        "{}",
        halted[0].reason
    );
    for stage in ["learn.datasets.sft", "learn.datasets.sft_export"] {
        assert!(learned.out.join(stage).is_dir(), "{stage}");
    }
    for stage in [
        "learn.replay_answers",
        "learn.sft_train",
        "learn.assessment.target",
        "learn.release",
    ] {
        assert!(!learned.out.join(stage).exists(), "{stage} ran");
    }
    let report = std::fs::read_to_string(learned.out.join("report.md")).unwrap();
    assert!(report.contains("1000"), "{report}");
}

/// How many of the base's questions were anchor tasks the replay draws.
fn replay_asks(base: &Scripted) -> usize {
    let replay = anchor_replies(
        splinter_knowledge::rehearsal::salted_seed(TEMPLATE_SEED, "replay"),
        48,
    );
    base.seen()
        .iter()
        .filter(|shown| {
            replay
                .iter()
                .any(|(question, _)| shown.contains(question.as_str()))
        })
        .count()
}

/// A run of the template's recipe as `text` says, into `out` of `repo`, on a
/// classroom whose base is `base`.
fn run_document_text(
    repo: &std::path::Path,
    text: &str,
    out: &std::path::Path,
    base: Arc<Scripted>,
) {
    let classroom = DocumentClassroom {
        roles: Roles::new([
            ("deepseek/deepseek-v4.1-flash", document_teacher()),
            ("inclusionai/ling-3.0-flash", exact_judge()),
            ("Qwen/Qwen3-4B", base),
        ]),
        candidate: document_student(true),
    };
    let fakes = Fakes {
        models: Some(Box::new(classroom)),
        ..Fakes::new(&[], 0)
    };
    run_text(repo, text, out, &fakes);
}

/// What the supervised data is, and the floor it must meet, are not what the
/// base's answers to anchor tasks depend on: a run that changes them asks the
/// base nothing it was already asked, though the stage that holds the floor
/// is computed again.
#[test]
fn changing_the_supervised_datas_floor_does_not_ask_the_base_its_anchor_tasks_again() {
    let repo = written("document-learning");
    let text = std::fs::read_to_string(repo.path().join("recipes/document-learning.yaml")).unwrap();
    let base = document_student_on(false, true);
    let first = repo.path().join("runs/first");
    run_document_text(repo.path(), &text, &first, base.clone());
    let asked = replay_asks(&base);
    assert!(asked > 0, "the first run asked the replay tasks");
    let second = repo.path().join("runs/second");
    splinter_factory::run::fork(&first, &second).unwrap();
    run_document_text(
        repo.path(),
        &text.replace("min_records: 1,", "min_records: 2,"),
        &second,
        base.clone(),
    );
    assert_eq!(
        replay_asks(&base),
        asked,
        "the replay answers were asked again"
    );
}

/// A run below the floor spends no trainer call on continued pretraining
/// either: it ends at its datasets.
#[test]
fn a_run_below_the_record_floor_makes_no_continued_pretraining_call() {
    let learned = document_learning_of(document_student_on(false, true), |recipe| {
        recipe.replace("min_records: 1,", "min_records: 1000, cpt: true,")
    });
    assert_eq!(learned.trained, 0, "a trainer was asked");
    assert!(!learned.out.join("learn.cpt_train").exists());
}

/// The record floor counts supervised records: continued pretraining reads
/// text in blocks, a few long ones, and a floor of records it cannot meet
/// would end a run that has what that stage needs.
#[test]
fn the_record_floor_counts_supervised_records_not_the_blocks_of_continued_pretraining() {
    let with_cpt = |floor: usize| {
        document_learning_with(move |recipe| {
            recipe.replace(
                "min_records: 1,",
                &format!("min_records: {floor}, cpt: true,"),
            )
        })
    };
    let lines = |learned: &Learned, stage: &str| {
        std::fs::read_to_string(learned.out.join(stage).join("train.jsonl"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
    };
    let probe = with_cpt(1);
    let (blocks, records) = (
        lines(&probe, "learn.datasets.cpt"),
        lines(&probe, "learn.datasets.sft"),
    );
    assert!(
        blocks < records,
        "the premise: {blocks} blocks, {records} records"
    );
    let learned = with_cpt(records);
    assert!(
        learned.manifest.halted.is_empty(),
        "{:?}",
        learned.manifest.halted
    );
    assert_eq!(
        learned.trained, 2,
        "continued pretraining and the supervised stage"
    );
}

/// A base that passes no anchor task leaves nothing to rehearse: the
/// supervised stage trains on its dataset alone, and the run says that the
/// replay was empty and why, as it does not fail.
#[test]
fn a_base_that_passes_no_anchor_task_trains_without_replay_and_says_so() {
    let learned = document_learning_of(document_student_on(false, false), |recipe| {
        recipe.to_owned()
    });
    assert_eq!(learned.trained, 1, "the supervised stage trained");
    assert_eq!(
        learned
            .replayed
            .iter()
            .map(|(files, _)| *files)
            .sum::<usize>(),
        0,
        "no record was rehearsed: {:?}",
        learned.replayed
    );
    assert!(
        learned.replayed.iter().all(|(_, share)| share.is_none()),
        "a share of nothing was still asked of the trainer: {:?}",
        learned.replayed
    );
    // One epoch over the dataset alone, not over a dataset inflated by
    // the share of draws an empty replay would have taken.
    for (params, records) in learned.params.iter().zip(&learned.train_records) {
        assert_eq!(params["steps"].as_u64(), Some(*records as u64), "{params}");
    }
    assert!(candidate_of(&learned.out.join("learn.sft_train")).is_ok());
    let report = std::fs::read_to_string(learned.out.join("report.md")).unwrap();
    assert!(
        report.contains("replay: none") && report.contains("No record: none of the"),
        "{report}"
    );
}

/// A replay of a kind the retention anchors hold none of cannot be sized by the
/// base's pass rate on it: with one retention anchor (arithmetic) a replay of
/// `format` is refused when the plan is made, not at the replay draw.
#[test]
fn a_replay_of_a_kind_the_retention_anchors_hold_none_of_is_refused_at_the_plan() {
    let anchor = splinter_factory::builtins::registry();
    let check = |kinds: serde_json::Value, anchors: usize| {
        anchor
            .get("task.anchor")
            .unwrap()
            .check(&serde_json::json!({
                "seed": 7, "salt": "replay", "replay_share": 0.3, "kinds": kinds,
                "exclude": { "seed": 7, "count": anchors },
            }))
    };
    let refused = check(serde_json::json!(["format"]), 1).unwrap_err();
    assert!(
        refused.contains("format") && refused.contains("anchors"),
        "{refused}"
    );
    assert!(check(serde_json::json!(["arithmetic"]), 1).is_ok());
    assert!(check(serde_json::json!(["format"]), 2).is_ok());
}
