// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or tenant isolation for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: the terms a `dataset.sessions` product carries. A session's usage
//! record or the stage's `usage_policy` states them, a session with neither is
//! unknown, a dataset takes the most restrictive of its sessions, and a
//! `model.train` stage refuses a dataset whose terms do not allow training.
//! A controller that knows a withdrawal (by grant or by file) builds no
//! dataset with the session it covers, and refuses a `champion:RUN` whose
//! release was trained on one.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};

use super::sessions_dataset::{
    attempt, attempt_knowing, jsonl, person, recipe, repo, run, say, session,
};
use crate::fakes::FakeTrainer;

fn product_terms(dir: &tempfile::TempDir) -> Value {
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    product["terms"].clone()
}

/// A recipe that trains on the train side.
fn training_recipe(usage_policy: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: sessions-trained
inputs:
  sessions: {{ kind: files, path: sessions }}
models:
  student: \"brain:org/student\"
stages:
  - id: train
    uses: dataset.sessions
    inputs: {{ sessions: $inputs.sessions }}
    # seed: no project share is set, so the hash decides no side.
    with: {{ target: student, side: train, seed: 1, exam_from: \"2026-12-01T00:00:00Z\"{usage_policy} }}
  - id: tuned
    uses: model.train
    inputs: {{ dataset: $stages.train.dataset }}
    with: {{ base: student, method: lora, params: {{ steps: 2, rank: 4 }}, seed: 1 }}
"
    )
}

#[test]
fn a_dataset_of_sessions_with_no_stated_terms_is_unknown_and_names_its_sessions() {
    let repo = repo();
    let dir = run(&repo, &recipe(""));
    assert_eq!(product_terms(&dir)["training"], "unknown");
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        product["sources"].as_array().unwrap().len(),
        1,
        "one session of this side, named by the digest of its file"
    );

    let own = run(&repo, &recipe(", usage_policy: redistributable"));
    assert_eq!(product_terms(&own)["training"], "allowed");
}

#[test]
fn mixed_sessions_take_the_most_restrictive_terms_and_a_record_is_never_widened() {
    let repo = repo();
    let mut denied: Value = serde_json::from_str(&session(
        "d",
        "2026-11-03T10:00:00Z",
        vec![person(1, "Reconcile the ledger"), say(2, "Done.")],
    ))
    .unwrap();
    denied["extra"]["sven"]["usage_record"] = json!({"training": false});
    repo.write("sessions/d.json", &denied.to_string());
    let dir = run(&repo, &recipe(", usage_policy: redistributable"));
    let terms = product_terms(&dir);
    assert_eq!(terms["training"], "forbidden", "{terms}");

    let mut allowed = denied.clone();
    allowed["session_id"] = json!("e");
    allowed["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": "g-1"});
    repo.write("sessions/d.json", &allowed.to_string());
    let both = run(&repo, &recipe(", usage_policy: research_only"));
    let terms = product_terms(&both);
    assert_eq!(terms["training"], "allowed");
    assert_eq!(terms["commercial_use"], "forbidden");
    assert_eq!(terms["consent"]["scope"], "tenant_only", "{terms}");
}

#[test]
fn training_on_sessions_needs_their_terms_to_allow_it() {
    let repo = repo();
    let trainer = FakeTrainer::default();
    let (_, refused) = attempt(&repo, &training_recipe(""), Some(&trainer));
    let why = refused.unwrap_err();
    assert!(
        why.contains("cannot be trained on") && why.contains("--usage-policy"),
        "{why}"
    );
    assert!(
        trainer.trained.lock().unwrap().is_empty(),
        "nothing was trained"
    );

    let (_, trained) = attempt(
        &repo,
        &training_recipe(", usage_policy: redistributable"),
        Some(&trainer),
    );
    trained.unwrap();
    assert_eq!(trainer.trained.lock().unwrap().len(), 1);
}

#[test]
fn withdrawn_grants_and_files_are_left_out_and_counted() {
    let repo = repo();
    let mut customer: Value = serde_json::from_str(&session(
        "d",
        "2026-11-03T10:00:00Z",
        vec![person(1, "Reconcile the ledger"), say(2, "Done.")],
    ))
    .unwrap();
    customer["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": "g-1"});
    repo.write("sessions/d.json", &customer.to_string());
    let with = |extra: &str| recipe(&format!(", usage_policy: redistributable{extra}"));

    let kept = run(&repo, &with(""));
    assert_eq!(jsonl(&kept.path().join("train/train.jsonl")).len(), 3);

    let out = run(&repo, &with(", withdrawn_grants: [g-1]"));
    assert_eq!(jsonl(&out.path().join("train/train.jsonl")).len(), 2);
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(out.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["exclusions"]["withdrawn"], 1);
    assert_eq!(product["sources"].as_array().unwrap().len(), 1, "{product}");
}

#[test]
fn a_controller_that_knows_a_withdrawal_trains_on_none_of_it() {
    use splinter_core::digest::Digest;
    use splinter_core::withdrawal::{Withdrawal, Withdrawals, Withdrawn};
    let repo = repo();
    let mut customer: Value = serde_json::from_str(&session(
        "d",
        "2026-11-03T10:00:00Z",
        vec![person(1, "Reconcile the ledger"), say(2, "Done.")],
    ))
    .unwrap();
    customer["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": "g-1"});
    let text = customer.to_string();
    repo.write("sessions/d.json", &text);
    let recipe = training_recipe(", usage_policy: redistributable");
    let withdrawn = |what: Withdrawn| {
        Withdrawals::new(vec![Withdrawal {
            withdrawn: what,
            at: "2026-12-15T10:00:00.000Z".into(),
            reason: String::new(),
        }])
    };
    let product = |dir: &tempfile::TempDir| -> Value {
        serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
        )
        .unwrap()
    };
    let digest = Digest::sha256_of(text.as_bytes());

    let unrelated = withdrawn(Withdrawn::Session {
        sha256: Digest::sha256_of(b"another session"),
    });
    let trainer = FakeTrainer::default();
    let (all, ran) = attempt_knowing(&repo, &recipe, Some(&trainer), Some(&unrelated));
    ran.unwrap();
    assert!(product(&all)["sources"]
        .as_array()
        .unwrap()
        .contains(&json!(digest)));

    for record in [
        withdrawn(Withdrawn::Session {
            sha256: digest.clone(),
        }),
        withdrawn(Withdrawn::Grant {
            grant_ref: "g-1".into(),
        }),
    ] {
        let trainer = FakeTrainer::default();
        let (out, ran) = attempt_knowing(&repo, &recipe, Some(&trainer), Some(&record));
        ran.unwrap();
        let built = product(&out);
        assert_eq!(built["exclusions"]["withdrawn"], 1, "{built}");
        assert!(!built["sources"]
            .as_array()
            .unwrap()
            .contains(&json!(digest)));
        assert_eq!(trainer.trained.lock().unwrap().len(), 1);
    }
}

/// A finished run in `dir` whose release promoted `lora`, trained on the
/// dataset stage `sft` built from the session file with digest `session`.
fn released_run(dir: &std::path::Path, session: &splinter_core::digest::Digest) {
    use splinter_core::digest::Digest;
    let adapter = b"weights of lora";
    std::fs::create_dir_all(dir.join("release/champion")).unwrap();
    std::fs::write(dir.join("release/champion/adapter.safetensors"), adapter).unwrap();
    let record = json!({
        "schema": "splinter.release/1", "promote": true, "promoted": "lora",
        "candidates": [], "lineage": [],
        "champion": {
            "base": "brain:org/student", "adapter": "champion/adapter.safetensors",
            "adapter_digest": Digest::sha256_of(adapter), "candidate": "lora",
        },
        "trained_from": { "training": "lora", "dataset": "sft", "dataset_product": "sha256:00" },
    });
    std::fs::write(dir.join("release/release.json"), record.to_string()).unwrap();
    let manifest = splinter_store::factory::products::ProductManifest {
        schema: splinter_store::factory::products::MANIFEST_SCHEMA.into(),
        stage: Digest::of(b"release"),
        name: "release".into(),
        files: Vec::new(),
        created_at: "2026-12-14T12:00:00.000Z".into(),
    };
    std::fs::write(
        dir.join("release")
            .join(splinter_store::factory::products::VIEW_MANIFEST),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("sft")).unwrap();
    let file = json!({ "path": "train.jsonl", "digest": Digest::of(b"") });
    let dataset = json!({
        "schema": "splinter.dataset/1", "name": "sft", "objective": "sft",
        "projection": "native-sft", "admission": "verified-success", "target": "brain:org/student",
        "sources": [session], "train": file, "validation": file, "accepted": file,
        "excluded": file, "supervision": file, "waterfall": [], "exclusions": {},
    });
    std::fs::write(dir.join("sft/dataset.json"), dataset.to_string()).unwrap();
}

#[test]
fn a_champion_trained_on_a_withdrawn_session_is_refused() {
    use splinter_core::digest::Digest;
    use splinter_core::withdrawal::{Withdrawal, Withdrawals, Withdrawn};
    let repo = repo();
    let session = Digest::sha256_of(b"a customer's session file");
    let champion_run = tempfile::tempdir().unwrap();
    released_run(champion_run.path(), &session);
    let recipe = training_recipe(", usage_policy: redistributable").replace(
        "  student: \"brain:org/student\"\n",
        &format!(
            "  student: \"brain:org/student\"\n  champion: \"champion:{}\"\n",
            champion_run.path().display()
        ),
    );
    assert!(recipe.contains("champion:"), "{recipe}");
    let trainer = FakeTrainer::default();
    let (_, ran) = attempt(&repo, &recipe, Some(&trainer));
    ran.unwrap();

    let record = Withdrawals::new(vec![Withdrawal {
        withdrawn: Withdrawn::Session { sha256: session },
        at: "2026-12-15T10:00:00.000Z".into(),
        reason: String::new(),
    }]);
    let (_, refused) = attempt_knowing(&repo, &recipe, Some(&trainer), Some(&record));
    let why = refused.unwrap_err();
    assert!(
        why.contains("trained on withdrawn data") && why.contains("champion:"),
        "{why}"
    );
}

/// A repository's own operator that makes a dataset of the session files it
/// is given, naming each by the SHA-256 of its bytes: a dataset no
/// withdrawal-aware stage built.
const MINER: &str = "schema: splinter.operator/v1
name: sessions.mine
revision: 1
summary: a dataset of session files, made by the repository's own program
inputs: [{ name: sessions, kind: files, many: false, optional: false }]
output: { name: dataset, kind: dataset, many: false, optional: false }
parameters: { type: object, additionalProperties: false }
reproducibility: deterministic
command: [./bin/mine.sh]
code: [bin/mine.sh]
";

const MINE: &str = r#"#!/bin/sh
exec python3 - "$2" <<'PY'
import hashlib, json, os, sys
request = json.load(open(sys.argv[1]))
root = request["inputs"]["sessions"][0]
out = request["out"]
digests = []
for top, _, names in sorted(os.walk(root)):
    for name in sorted(n for n in names if n.endswith(".json")):
        digests.append("sha256:" + hashlib.sha256(open(os.path.join(top, name), "rb").read()).hexdigest())
record = {"messages": [{"role": "user", "content": "do it", "train": False},
                       {"role": "assistant", "content": "done", "train": True}],
          "tools": [], "metadata": {"group": "a"}}
open(os.path.join(out, "train.jsonl"), "w").write(json.dumps(record) + "\n")
empty = "sha256:" + hashlib.sha256(b"").hexdigest()
for name in ["validation.jsonl", "accepted.jsonl", "excluded.jsonl", "supervision.jsonl"]:
    open(os.path.join(out, name), "w").close()
def ref(name):
    return {"path": name, "digest": empty}
json.dump({"schema": "splinter.dataset/1", "name": "mined", "objective": "sft",
           "projection": "mined", "admission": "own-program", "target": "brain:org/student",
           "sources": digests, "train": ref("train.jsonl"), "validation": ref("validation.jsonl"),
           "accepted": ref("accepted.jsonl"), "excluded": ref("excluded.jsonl"),
           "supervision": ref("supervision.jsonl"), "waterfall": [], "exclusions": {},
           "terms": {"training": "allowed", "commercial_use": "allowed",
                     "redistribution": "allowed", "name": "own"}},
          open(os.path.join(out, "dataset.json"), "w"))
PY
"#;

#[test]
fn training_refuses_a_dataset_another_program_built_from_a_withdrawn_session() {
    use splinter_core::digest::Digest;
    use splinter_core::withdrawal::{Withdrawal, Withdrawals, Withdrawn};
    use std::os::unix::fs::PermissionsExt;
    assert!(
        splinter_sandbox::landlock::abi_version().is_some(),
        "an external operator runs in the process sandbox, which needs Landlock"
    );
    let repo = repo();
    repo.write("operators/mine.yaml", MINER);
    repo.write("bin/mine.sh", MINE);
    std::fs::set_permissions(
        repo.root.join("bin/mine.sh"),
        std::fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    // seed: a recipe states every seed; the fake trainer draws nothing from it.
    let recipe = "schema: splinter.recipe/v2
name: mined
inputs:
  sessions: { kind: files, path: sessions }
models:
  student: \"brain:org/student\"
stages:
  - { id: mined, uses: sessions.mine, inputs: { sessions: $inputs.sessions } }
  - id: tuned
    uses: model.train
    inputs: { dataset: $stages.mined.dataset }
    with: { base: student, method: lora, params: { steps: 2, rank: 4 }, seed: 1 }
";
    let session = Digest::sha256_of(&std::fs::read(repo.root.join("sessions/a.json")).unwrap());
    let withdrawn = |what: Withdrawn| {
        Withdrawals::new(vec![Withdrawal {
            withdrawn: what,
            at: "2026-12-15T10:00:00.000Z".into(),
            reason: String::new(),
        }])
    };

    let unrelated = withdrawn(Withdrawn::Session {
        sha256: Digest::sha256_of(b"another session"),
    });
    let trainer = FakeTrainer::default();
    let (_, ran) = attempt_knowing(&repo, recipe, Some(&trainer), Some(&unrelated));
    ran.unwrap();
    assert_eq!(trainer.trained.lock().unwrap().len(), 1);

    let trainer = FakeTrainer::default();
    let record = withdrawn(Withdrawn::Session { sha256: session });
    let (_, refused) = attempt_knowing(&repo, recipe, Some(&trainer), Some(&record));
    let why = refused.unwrap_err();
    assert!(
        why.contains("holds withdrawn data") && why.contains("tuned"),
        "{why}"
    );
    assert!(
        trainer.trained.lock().unwrap().is_empty(),
        "nothing was trained"
    );
}
