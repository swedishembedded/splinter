// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec: `dataset.sessions` turns a directory of a developer's sven sessions
//! into one side's supervised dataset. Each record supervises one good action
//! of the agent in the conversation the person had up to it; an action the
//! person corrected is context, never a target; a session of another side is
//! not read and a file that is not a session is listed; and with `max_block`
//! no record is longer than the block, a long conversation cut into windows
//! that keep its instruction.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

pub(crate) fn jsonl(path: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

pub(crate) fn person(id: u64, text: &str) -> Value {
    json!({"step_id": id, "source": "user", "message": text, "extra": {"sven": {"origin": "human"}}})
}

pub(crate) fn say(id: u64, text: &str) -> Value {
    json!({"step_id": id, "source": "agent", "message": text})
}

pub(crate) fn session(id: &str, started: &str, steps: Vec<Value>) -> String {
    serde_json::to_string_pretty(&json!({
        "schema_version": "ATIF-v1.7",
        "session_id": id,
        "agent": {"name": "sven", "version": "3", "model_name": "local/coder"},
        "extra": {
            "sven": {"title": id, "status": "completed", "created_at": started, "updated_at": started},
            "import": {"working_directory": "/work/scheduler"}
        },
        "steps": steps
    }))
    .unwrap()
}

pub(crate) fn recipe(max_block: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: sessions
inputs:
  sessions: {{ kind: files, path: sessions }}
models:
  student: \"brain:org/student\"
stages:
  - id: train
    uses: dataset.sessions
    inputs: {{ sessions: $inputs.sessions }}
    # seed: no project share is set, so the hash decides no side.
    with: {{ target: student, side: train, seed: 1, exam_from: \"2026-12-01T00:00:00Z\"{max_block} }}
  - id: exam
    uses: dataset.sessions
    inputs: {{ sessions: $inputs.sessions }}
    # seed: as above.
    with: {{ target: student, side: exam, seed: 1, exam_from: \"2026-12-01T00:00:00Z\"{max_block} }}
"
    )
}

pub(crate) fn repo() -> Repo {
    let repo = Repo::new();
    repo.write(
        "sessions/a.json",
        &session(
            "a",
            "2026-11-01T10:00:00Z",
            vec![
                person(1, "Fix the scheduler deadlock"),
                say(2, "The original patch is sufficient."),
                person(3, "No, the regression test still hangs."),
                say(4, "Lock order differs between cancel and complete; fixed."),
                person(5, "Why does the order matter?"),
                say(
                    6,
                    "Two paths taking the same locks in opposite order can each hold one.",
                ),
            ],
        ),
    );
    repo.write(
        "sessions/b.json",
        &session(
            "b",
            "2026-12-02T10:00:00Z",
            vec![person(1, "Rename the queue"), say(2, "Renamed.")],
        ),
    );
    repo.write("sessions/notes.json", "{\"not\": \"a session\"}");
    repo
}

pub(crate) fn run(repo: &Repo, recipe: &str) -> tempfile::TempDir {
    run_with(repo, recipe, None)
}

fn run_with(repo: &Repo, recipe: &str, trainer: Option<&FakeTrainer>) -> tempfile::TempDir {
    let (dir, ran) = attempt(repo, recipe, trainer);
    ran.unwrap();
    dir
}

/// A run of `recipe`, and whether it finished.
pub(crate) fn attempt(
    repo: &Repo,
    recipe: &str,
    trainer: Option<&FakeTrainer>,
) -> (tempfile::TempDir, Result<(), String>) {
    attempt_knowing(repo, recipe, trainer, None)
}

/// [`attempt`] by a controller that knows the withdrawals `withdrawals`.
pub(crate) fn attempt_knowing(
    repo: &Repo,
    recipe: &str,
    trainer: Option<&FakeTrainer>,
    withdrawals: Option<&splinter_core::withdrawal::Withdrawals>,
) -> (tempfile::TempDir, Result<(), String>) {
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals,
        backend: &backend,
        trainer: trainer.map(|t| t as &dyn splinter_factory::training::Trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    let ran = Factory::open(&resolved, dir.path(), services, "test")
        .and_then(|mut factory| factory.run())
        .map(|_| ())
        .map_err(|e| e.to_string());
    (dir, ran)
}

fn supervised(line: &Value) -> Vec<String> {
    line["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["train"] == true)
        .map(|m| m["content"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn each_side_learns_the_good_actions_of_its_own_sessions() {
    let repo = repo();
    let dir = run(&repo, &recipe(""));

    let train = jsonl(&dir.path().join("train/train.jsonl"));
    let targets: Vec<Vec<String>> = train.iter().map(supervised).collect();
    assert_eq!(
        targets,
        [
            vec!["Lock order differs between cancel and complete; fixed.".to_string()],
            vec![
                "Two paths taking the same locks in opposite order can each hold one.".to_string()
            ],
        ]
    );
    // The corrected reply is in the context of what followed it.
    let last = train[1]["messages"].to_string();
    assert!(last.contains("The original patch is sufficient."));

    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["admission"], "observed");
    assert_eq!(product["projection"], "sft-step");
    assert_eq!(product["exclusions"]["not_a_session"], 1);
    assert_eq!(product["exclusions"]["other_side"], 1);

    let exam = jsonl(&dir.path().join("exam/train.jsonl"));
    assert_eq!(
        exam.iter().map(supervised).collect::<Vec<_>>(),
        [vec!["Renamed.".to_string()]]
    );
}

#[test]
fn no_record_is_longer_than_the_block() {
    let repo = repo();
    // No trainer counts tokens here: a token is taken to be two bytes of the
    // line. The block lies between the shortest and the longest record, so the
    // longest conversation has to be cut.
    let whole = jsonl(&run(&repo, &recipe("")).path().join("train/train.jsonl"));
    let tokens = |line: &Value| line.to_string().len().div_ceil(2);
    let shortest = whole.iter().map(tokens).min().unwrap();
    let longest = whole.iter().map(tokens).max().unwrap();
    let limit = (shortest + longest) / 2;
    assert!(longest > limit);

    let dir = run(&repo, &recipe(&format!(", max_block: {limit}")));
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    let mut targets = Vec::new();
    for line in &train {
        assert!(tokens(line) <= limit, "{} > {limit}: {line}", tokens(line));
        // Every window keeps the instruction.
        assert!(line.to_string().contains("Fix the scheduler deadlock"));
        targets.extend(supervised(line));
    }
    // Every action is still learned, each in a window that fits.
    assert_eq!(
        targets,
        whole.iter().flat_map(supervised).collect::<Vec<_>>()
    );
    // The windows set aside on the way are not actions lost: none was.
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["exclusions"].get("over_block"), None, "{product:#}");
    assert_eq!(
        product["exclusions"].get("nothing_supervised"),
        None,
        "{product:#}"
    );
}

#[test]
fn another_side_can_be_the_validation_records() {
    let repo = repo();
    let recipe = "schema: splinter.recipe/v2
name: sessions-validated
inputs:
  sessions: { kind: files, path: sessions }
models:
  student: \"brain:org/student\"
stages:
  - id: train
    uses: dataset.sessions
    inputs: { sessions: $inputs.sessions }
    # seed: no project share is set, so the hash decides no side.
    with: { target: student, side: train, validation: exam, seed: 1, exam_from: \"2026-12-01T00:00:00Z\" }
";
    let dir = run(&repo, recipe);
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    let validation = jsonl(&dir.path().join("train/validation.jsonl"));
    assert_eq!(train.len(), 2);
    assert_eq!(
        validation.iter().map(supervised).collect::<Vec<_>>(),
        [vec!["Renamed.".to_string()]]
    );
}

#[test]
fn a_rate_the_trainer_measured_is_not_floored_at_the_estimate() {
    let repo = repo();
    let whole = jsonl(&run(&repo, &recipe("")).path().join("train/train.jsonl"));
    // The fake trainer counts four bytes a token, so a block of a third of the
    // longest record's bytes holds it whole; the two-byte estimate would cut it.
    let longest = whole.iter().map(|l| l.to_string().len()).max().unwrap();
    let limit = longest.div_ceil(3);
    let trainer = FakeTrainer::default();
    let dir = run_with(
        &repo,
        &recipe(&format!(", max_block: {limit}")),
        Some(&trainer),
    );
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    assert_eq!(train, whole, "every record whole, none cut by the estimate");
}

#[test]
fn the_trainer_is_never_asked_to_count_more_than_a_few_blocks() {
    let repo = repo();
    let whole = jsonl(&run(&repo, &recipe("")).path().join("train/train.jsonl"));
    let longest = whole.iter().map(|l| l.to_string().len()).max().unwrap();
    // A block a tenth of the longest record: that record is more than four
    // blocks long, so it is never sent to be counted.
    let limit = longest / 10;
    let trainer = FakeTrainer::default();
    // Whether anything fits so small a block does not matter here.
    let _ = attempt(
        &repo,
        &recipe(&format!(", max_block: {limit}")),
        Some(&trainer),
    );
    let measured = trainer.measured.lock().unwrap();
    assert!(!measured.is_empty());
    let bound = 4 * limit * 2;
    assert!(
        measured.iter().all(|l| l.len() <= bound),
        "longest sent: {} bytes, bound {bound}",
        measured.iter().map(String::len).max().unwrap()
    );
}

#[test]
fn a_target_trained_without_thinking_is_never_shown_reasoning() {
    let repo = Repo::new();
    let mut step = say(2, "Fixed.");
    step["reasoning_content"] = json!("The lock order differs.");
    repo.write(
        "sessions/a.json",
        &session("a", "2026-11-01T10:00:00Z", vec![person(1, "Fix it"), step]),
    );
    repo.write(
        "sessions/b.json",
        &session(
            "b",
            "2026-12-02T10:00:00Z",
            vec![person(1, "Rename the queue"), say(2, "Renamed.")],
        ),
    );
    let dir = run(&repo, &recipe(""));
    let train = std::fs::read_to_string(dir.path().join("train/train.jsonl")).unwrap();
    assert!(train.contains("Fixed."));
    assert!(!train.contains("The lock order differs."), "{train}");
    // Nor is the trainer asked to count a turn that holds it.
    let trainer = FakeTrainer::default();
    run_with(&repo, &recipe(", max_block: 100000"), Some(&trainer));
    let measured = trainer.measured.lock().unwrap();
    assert!(!measured.is_empty());
    assert!(measured
        .iter()
        .all(|l| !l.contains("The lock order differs.")));
}

#[test]
fn a_record_the_trainer_refuses_is_left_out_and_named() {
    let repo = repo();
    repo.write(
        "sessions/c.json",
        &session(
            "c",
            "2026-11-03T10:00:00Z",
            vec![
                person(1, "Explain the template"),
                say(2, "UNRENDERABLE turn."),
            ],
        ),
    );
    let trainer = FakeTrainer {
        refuses_lines_containing: Some("UNRENDERABLE".into()),
        ..FakeTrainer::default()
    };
    let dir = run_with(&repo, &recipe(", max_block: 100000"), Some(&trainer));
    let train = std::fs::read_to_string(dir.path().join("train/train.jsonl")).unwrap();
    assert!(!train.contains("UNRENDERABLE"));
    assert!(
        train.contains("Lock order differs"),
        "the other records are kept"
    );
    let excluded = jsonl(&dir.path().join("train/excluded.jsonl"));
    let refused: Vec<&Value> = excluded
        .iter()
        .filter(|e| e["reason"] == "trainer_refused")
        .collect();
    assert_eq!(refused.len(), 1, "{excluded:?}");
    assert!(refused[0]["task"].as_str().unwrap().ends_with("c.json"));
    assert!(refused[0]["detail"]
        .as_str()
        .unwrap()
        .contains("unrenderable"));
}

#[test]
fn the_shuffled_control_learns_the_same_actions_in_the_wrong_conversations() {
    let repo = repo();
    let real = jsonl(&run(&repo, &recipe("")).path().join("train/train.jsonl"));
    let control = jsonl(
        &run(&repo, &recipe(", control: shuffled_targets"))
            .path()
            .join("train/train.jsonl"),
    );
    // The same actions are learned, each exactly once.
    let mut real_targets: Vec<Vec<String>> = real.iter().map(supervised).collect();
    let mut control_targets: Vec<Vec<String>> = control.iter().map(supervised).collect();
    real_targets.sort();
    control_targets.sort();
    assert_eq!(real_targets, control_targets);
    // But none in the conversation it was given in.
    for (r, c) in real.iter().zip(&control) {
        // The conversation before the target.
        let context = |line: &Value| -> Vec<Value> {
            line["messages"]
                .as_array()
                .unwrap()
                .iter()
                .take_while(|m| m["train"] != true)
                .cloned()
                .collect()
        };
        assert_eq!(context(r), context(c), "the contexts stay in order");
        assert_ne!(supervised(r), supervised(c), "every target moved");
    }
}

#[test]
fn the_validation_records_can_be_capped_to_a_seeded_sample() {
    let repo = repo();
    repo.write(
        "sessions/d.json",
        &session(
            "d",
            "2026-12-03T10:00:00Z",
            vec![
                person(1, "Rename the scheduler"),
                say(2, "Renamed."),
                person(3, "Now the queue"),
                say(4, "Done too."),
            ],
        ),
    );
    let recipe = |cap: &str| {
        format!(
            "schema: splinter.recipe/v2
name: capped
inputs:
  sessions: {{ kind: files, path: sessions }}
models:
  student: \"brain:org/student\"
stages:
  - id: train
    uses: dataset.sessions
    inputs: {{ sessions: $inputs.sessions }}
    # seed: no project share is set, so the hash decides no side; the cap's draw is checked against itself.
    with: {{ target: student, side: train, validation: exam, seed: 1, exam_from: \"2026-12-01T00:00:00Z\"{cap} }}
"
        )
    };
    let all = jsonl(
        &run(&repo, &recipe(""))
            .path()
            .join("train/validation.jsonl"),
    );
    assert_eq!(all.len(), 3);
    let capped = jsonl(
        &run(&repo, &recipe(", validation_records: 2"))
            .path()
            .join("train/validation.jsonl"),
    );
    assert_eq!(capped.len(), 2);
    assert!(
        capped.iter().all(|r| all.contains(r)),
        "a sample of the same records"
    );
    let again = jsonl(
        &run(&repo, &recipe(", validation_records: 2"))
            .path()
            .join("train/validation.jsonl"),
    );
    assert_eq!(capped, again, "the same seed draws the same sample");
}

#[test]
fn a_correction_that_worked_is_written_as_the_request_and_what_should_have_followed() {
    let repo = repo();
    let dir = run(
        &repo,
        &recipe("").replace("side: train,", "side: train, corrections: counterfactual,"),
    );
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    // One correction worked in the training side's session; its later
    // question and answer are no correction and are not in this dataset.
    assert_eq!(
        train.iter().map(supervised).collect::<Vec<_>>(),
        [vec![
            "Lock order differs between cancel and complete; fixed.".to_string()
        ]]
    );
    let record = train[0]["messages"].to_string();
    assert!(record.contains("Fix the scheduler deadlock"));
    // Neither the reply the person refused nor the correction is shown.
    assert!(!record.contains("The original patch is sufficient."));
    assert!(!record.contains("the regression test still hangs"));
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["admission"], "observed-correction");
    assert_eq!(product["exclusions"]["no_correction_that_worked"], 0);
}

#[test]
fn a_correction_answered_in_several_actions_is_one_record_supervising_them_all() {
    let repo = repo();
    repo.write(
        "sessions/d.json",
        &session(
            "d",
            "2026-11-03T10:00:00Z",
            vec![
                person(1, "Open the vault file"),
                say(2, "I cannot open it."),
                person(3, "No, the password is the name reversed."),
                json!({"step_id": 4, "source": "agent", "message": "Reversing the name.",
                    "tool_calls": [{"tool_call_id": "c1", "function_name": "shell",
                                    "arguments": {"cmd": "rev name"}}],
                    "observation": {"results": [{"source_call_id": "c1", "content": "eman"}]}}),
                say(5, "Opened."),
            ],
        ),
    );
    let dir = run(
        &repo,
        &recipe("").replace("side: train,", "side: train, corrections: counterfactual,"),
    );
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    // What should have happened is one conversation: learned in pieces, the
    // first action is learned without the ones that finish it.
    let ours: Vec<_> = train
        .iter()
        .filter(|r| r["messages"].to_string().contains("Open the vault file"))
        .collect();
    assert_eq!(ours.len(), 1);
    assert_eq!(supervised(ours[0]), ["Reversing the name.", "Opened."]);
    assert_eq!(train.len(), 2, "one record per correction that worked");
    let accepted = jsonl(&dir.path().join("train/accepted.jsonl"));
    let ours = accepted.iter().find(|a| a["task"] == "d.json").unwrap();
    assert_eq!(
        ours["actions"], 2,
        "the record is counted by what it supervises"
    );
}

/// A session whose correction says when a rule applies: the agent then
/// looks, and acts on what it sees.
fn corrected_by_a_rule(id: &str) -> String {
    session(
        id,
        "2026-11-04T10:00:00Z",
        vec![
            person(1, "Open the vault file"),
            say(2, "I cannot open it."),
            person(
                3,
                "No. List the directory: with a file called mode-b, open it with the name in upper case.",
            ),
            json!({"step_id": 4, "source": "agent", "message": "",
                "tool_calls": [{"tool_call_id": "c1", "function_name": "shell",
                                "arguments": {"cmd": "ls"}}],
                "observation": {"results": [{"source_call_id": "c1", "content": "vault mode-b"}]}}),
            json!({"step_id": 5, "source": "agent", "message": "",
                "tool_calls": [{"tool_call_id": "c2", "function_name": "shell",
                                "arguments": {"cmd": "open --password-in-upper-case vault"}}],
                "observation": {"results": [{"source_call_id": "c2", "content": "opened"}]}}),
            say(6, "Opened."),
        ],
    )
}

const REASONED: &str = "schema: splinter.recipe/v2
name: sessions
inputs:
  sessions: { kind: files, path: sessions }
  reasons: { kind: files, path: reasons }
models:
  student: \"brain:org/student\"
stages:
  - id: corrected
    uses: sessions.corrections
    inputs: { sessions: $inputs.sessions }
  - id: train
    uses: dataset.sessions
    inputs: { sessions: $inputs.sessions, reasons: $inputs.reasons }
    # seed: no project share is set, so the hash decides no side.
    with: { target: student, side: train, seed: 1, corrections: counterfactual }
";

#[test]
fn a_correction_whose_action_follows_what_the_agent_saw_is_given_to_a_writer_of_its_reason() {
    let repo = repo();
    repo.write("sessions/e.json", &corrected_by_a_rule("e"));
    repo.write("reasons/none/output.json", "{}");
    let dir = run(&repo, REASONED);
    let index: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("corrected/items.json")).unwrap(),
    )
    .unwrap();
    // The corrections of a.json and b.json were answered in one action,
    // which follows nothing the agent saw: there is no reason to write.
    let ids: Vec<&str> = index["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["e-3"]);
    let shown = std::fs::read_to_string(dir.path().join("corrected/e-3/correction.md")).unwrap();
    for part in [
        "Open the vault file",
        "with a file called mode-b, open it with the name in upper case",
        "ls",
        "vault mode-b",
        "open --password-in-upper-case vault",
        "step 3",
    ] {
        assert!(shown.contains(part), "{part} is not in:\n{shown}");
    }
    // The attempt the person refused teaches the writer nothing it may say.
    assert!(!shown.contains("I cannot open it."));
}

#[test]
fn a_written_reason_is_the_words_of_its_action_and_a_refused_one_is_listed() {
    let reason = "I see mode-b, so the password is the name in upper case.";
    let repo = repo();
    repo.write("sessions/e.json", &corrected_by_a_rule("e"));
    repo.write("sessions/f.json", &corrected_by_a_rule("f"));
    // The prompt a request log adds in front of a session moves no correction:
    // the writer and the dataset name it the same.
    let request = json!({"kind": "request", "seq": 1, "request": {
        "messages": [{"role": "system", "content": "You are the vault team's agent."}],
        "tools": []
    }});
    repo.write("sessions/e.requests.jsonl", &format!("{request}\n"));
    repo.write(
        "reasons/e-4/output.json",
        &json!({"reasons": [{"step": 4, "seen": "mode-b",
                             "rule": "the password is the name in upper case"}]})
        .to_string(),
    );
    repo.write(
        "reasons/f-3/output.json",
        &json!({"reasons": [{"step": 3, "seen": "mode-b",
                             "rule": "the user told me to use upper case"}]})
        .to_string(),
    );
    let dir = run(&repo, REASONED);
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    let of = |file: &str| -> Vec<String> {
        let accepted = jsonl(&dir.path().join("train/accepted.jsonl"));
        let line = accepted.iter().position(|a| a["task"] == file).unwrap();
        supervised(&train[line])
    };
    assert_eq!(of("e.json"), ["", reason, "Opened."]);
    assert!(dir.path().join("corrected/e-4/correction.md").is_file());
    // A refused reason leaves the correction as it happened, still learned.
    assert_eq!(of("f.json"), ["", "", "Opened."]);
    let excluded = jsonl(&dir.path().join("train/excluded.jsonl"));
    let refused: Vec<&Value> = excluded
        .iter()
        .filter(|e| e["reason"] == "reason_names_the_correction")
        .collect();
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0]["task"], "f.json");
    // Written again with another reason, it is another dataset.
    repo.write(
        "reasons/e-4/output.json",
        &json!({"reasons": [{"step": 4, "seen": "mode-b", "rule": "upper case"}]}).to_string(),
    );
    let again = run(&repo, REASONED);
    assert_ne!(
        std::fs::read_to_string(again.path().join("train/train.jsonl")).unwrap(),
        std::fs::read_to_string(dir.path().join("train/train.jsonl")).unwrap()
    );
}

#[test]
fn a_writer_asked_again_gives_the_reason_its_first_reading_was_refused() {
    let repo = repo();
    repo.write("sessions/e.json", &corrected_by_a_rule("e"));
    repo.write("sessions/f.json", &corrected_by_a_rule("f"));
    let rule = "the password is the name in upper case";
    let reading =
        |seen: &str| json!({"reasons": [{"step": 3, "seen": seen, "rule": rule}]}).to_string();
    // The first reading names what the request already said for both
    // sessions; the second names what was seen, for one of them.
    repo.write("reasons/e-3/output.json", &reading("vault"));
    repo.write("reasons/f-3/output.json", &reading("vault"));
    repo.write("again/e-3/output.json", &reading("mode-b"));
    repo.write("again/f-3/output.json", &reading("vault"));
    let recipe = REASONED
        .replace(
            "  reasons: { kind: files, path: reasons }",
            "  reasons: { kind: files, path: reasons }\n  again: { kind: files, path: again }",
        )
        .replace(
            "reasons: $inputs.reasons }",
            "reasons: [$inputs.reasons, $inputs.again] }",
        );
    let dir = run(&repo, &recipe);
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    let accepted = jsonl(&dir.path().join("train/accepted.jsonl"));
    let of = |file: &str| -> Vec<String> {
        let line = accepted.iter().position(|a| a["task"] == file).unwrap();
        supervised(&train[line])
    };
    assert_eq!(of("e.json")[1], format!("I see mode-b, so {rule}."));
    assert_eq!(of("f.json")[1], "");
    // Only an action left without a reason is listed, once, by its last refusal.
    let excluded = jsonl(&dir.path().join("train/excluded.jsonl"));
    let refused: Vec<&str> = excluded
        .iter()
        .filter(|e| e["reason"] == "reason_names_nothing_seen")
        .map(|e| e["task"].as_str().unwrap())
        .collect();
    assert_eq!(refused, ["f.json"]);
}

#[test]
fn a_session_is_learned_as_it_was_said_unless_secrets_are_asked_to_be_removed() {
    let repo = repo();
    // Ordinary words about a password are not a secret, and a filter that
    // takes them for one removes the lesson: nothing is removed unless asked.
    repo.write(
        "sessions/g.json",
        &session(
            "g",
            "2026-11-05T10:00:00Z",
            vec![
                person(
                    1,
                    "For these files the password is the name reversed. Open the vault.",
                ),
                say(2, "Opened with the name reversed."),
            ],
        ),
    );
    let said = |recipe: &str| -> String {
        let dir = run(&repo, recipe);
        std::fs::read_to_string(dir.path().join("train/train.jsonl")).unwrap()
    };
    let kept = said(&recipe(""));
    assert!(kept.contains("the password is the name reversed"));
    assert!(!kept.contains("[REDACTED"));
    let removed = said(&recipe(", redact: true"));
    assert!(removed.contains("the password is [REDACTED:credential]"));
    assert!(!removed.contains("the password is the name reversed"));
}

#[test]
fn a_request_log_beside_a_session_says_what_the_model_was_shown() {
    let repo = repo();
    // sven's trace of a session holds neither the system prompt nor the tools
    // the model was offered; its request log (`--record-requests`) does.
    let request = json!({"kind": "request", "seq": 1, "request": {
        "messages": [
            {"role": "system", "content": "You are the scheduler team's agent."},
            {"role": "user", "content": "Fix the scheduler deadlock"}
        ],
        "tools": [{"name": "shell", "description": "Run a command.",
                   "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
    }});
    repo.write("sessions/a.requests.jsonl", &format!("{request}\n"));
    repo.write(
        "sessions/c.json",
        &session(
            "c",
            "2026-11-02T10:00:00Z",
            vec![person(1, "Rename the queue"), say(2, "Renamed.")],
        ),
    );
    repo.write("sessions/c.requests.jsonl", "not a request log\n");
    let dir = run(&repo, &recipe(""));
    let train = jsonl(&dir.path().join("train/train.jsonl"));
    assert_eq!(train.len(), 2);
    for line in &train {
        assert_eq!(line["messages"][0]["role"], "system");
        assert_eq!(
            line["messages"][0]["content"],
            "You are the scheduler team's agent."
        );
        assert_eq!(line["messages"][0]["train"], false);
        assert_eq!(line["tools"][0]["function"]["name"], "shell");
    }
    // A log that cannot be read leaves its session out, named: it is never
    // trained under a prompt it was not held under.
    assert!(!train
        .iter()
        .any(|l| l.to_string().contains("Rename the queue")));
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["exclusions"]["request_log_unreadable"], 1);
}
