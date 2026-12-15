// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec: a developer's recorded sven sessions become experiences to learn
//! from as they were. Each session is validated and has its secrets removed;
//! each stretch between compactions is an experience of an observed task (the
//! person's first words in it, in the session's project) whose agent steps
//! carry labels; every session lands on the side its project and time decide,
//! one experience set per side; a file that is not a session is refused with
//! the reason; and taking the same sessions in again changes nothing.

#![allow(clippy::unwrap_used)]

use crate::common;

use std::fs;
use std::path::Path;

use common::{config, Scratch};
use serde_json::{json, Value};
use splinter_core::annotation::{intake_terms, AnnotationBody, Label};
use splinter_core::clock::FixedClock;
use splinter_core::experience::Environment;
use splinter_core::terms::{Permission, UsagePolicy};
use splinter_data::observed::SidePolicy;
use splinter_orchestrator::Context;
use splinter_pipelines::observed::{ingest_observed_sessions, ObservedIntake};

fn context(test: &str) -> (Scratch, Context) {
    let scratch = Scratch::new(test);
    let ctx = Context::new(config(&scratch), false)
        .unwrap()
        .with_clock(Box::new(FixedClock::new("2026-12-04T09:00:00.000Z")));
    (scratch, ctx)
}

fn person(id: u64, text: &str) -> Value {
    json!({"step_id": id, "source": "user", "message": text, "extra": {"sven": {"origin": "human"}}})
}

fn session(id: &str, project: &str, started: &str, steps: Vec<Value>) -> Value {
    json!({
        "schema_version": "ATIF-v1.7",
        "session_id": id,
        "agent": {"name": "sven", "version": "3", "model_name": "local/coder"},
        "extra": {
            "sven": {"title": id, "status": "completed", "created_at": started, "updated_at": started},
            "import": {"working_directory": project}
        },
        "steps": steps
    })
}

pub(crate) fn write(dir: &Path, name: &str, value: &Value) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join(name), serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn sessions(dir: &Path) {
    write(
        dir,
        "a.json",
        &session(
            "a",
            "/work/scheduler",
            "2026-11-01T10:00:00Z",
            vec![
                person(1, "Fix the scheduler deadlock"),
                json!({"step_id": 2, "source": "agent", "message": "",
                       "tool_calls": [{"tool_call_id": "c1", "function_name": "read", "arguments": {"path": "x.rs"}}],
                       "observation": {"results": [{"source_call_id": "c1", "content": "no such file",
                                                    "extra": {"is_error": true}}]}}),
                json!({"step_id": 3, "source": "agent", "message": "The original patch is sufficient."}),
                person(4, "No, the regression test still hangs."),
                json!({"step_id": 5, "source": "agent", "message": "Lock order fixed."}),
                json!({"step_id": 6, "source": "system", "message": "context_compaction",
                       "extra": {"context_management": {"type": "compaction", "boundary": "replace"}}}),
                json!({"step_id": 7, "source": "user", "message": "Summary: the deadlock is fixed.",
                       "extra": {"sven": {"origin": "notice"}}}),
                person(8, "Now add a regression test"),
                json!({"step_id": 9, "source": "agent", "message": "Added."}),
            ],
        ),
    );
    write(
        dir,
        "b.json",
        &session(
            "b",
            "/work/parser",
            "2026-11-02T10:00:00Z",
            vec![
                person(
                    1,
                    "Connect with api_key=sk-abcdefghijklmnopqrstuvwxyz0123456789 please",
                ),
                json!({"step_id": 2, "source": "agent", "message": "Connected."}),
            ],
        ),
    );
    fs::write(dir.join("notes.json"), "{\"not\": \"a session\"}").unwrap();
}

pub(crate) fn intake(exam_from: Option<&str>) -> ObservedIntake {
    ObservedIntake {
        sides: SidePolicy {
            // The shares are zero, so no seed changes a side: any will do.
            seed: std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), 0_u8),
            development_percent: 0,
            exam_percent: 0,
            development_from: None,
            exam_from: exam_from.map(str::to_string),
        },
        max_bytes: 1 << 20,
        redact: true,
        usage_policy: None,
    }
}

#[test]
fn sessions_become_labelled_experiences_on_their_sides() {
    let (scratch, ctx) = context("observed-intake");
    let dir = scratch.0.join("sessions");
    sessions(&dir);

    let report = ingest_observed_sessions(
        &ctx,
        std::slice::from_ref(&dir),
        &intake(Some("2026-11-02T00:00:00Z")),
    )
    .unwrap();
    assert_eq!((report.sessions, report.segments), (2, 3));
    assert_eq!(report.refused.len(), 1);
    assert!(report.refused[0].file.ends_with("notes.json"));
    // Session a predates the exam date, b does not.
    assert_eq!(report.sides.get("train").map(|s| s.experiences), Some(2));
    assert_eq!(report.sides.get("exam").map(|s| s.experiences), Some(1));

    let store = ctx.experiences();
    let train = store.get_set(&report.sides["train"].set).unwrap();
    let mut instructions = Vec::new();
    for id in &train.members {
        let experience = store.get(id).unwrap();
        assert_eq!(experience.environment.kind, Environment::OBSERVED);
        assert_eq!(experience.environment.spec["project"], "/work/scheduler");
        instructions.push(experience.instruction.clone());
        let labels: Vec<(u64, Label)> = store
            .annotations(id)
            .unwrap()
            .annotations
            .iter()
            .filter_map(|note| match &note.body {
                AnnotationBody::StepLabel { step, label, .. } => Some((*step, *label)),
                _ => None,
            })
            .collect();
        if experience.instruction == "Fix the scheduler deadlock" {
            assert_eq!(labels, [(2, Label::Bad), (3, Label::Bad), (5, Label::Good)]);
        }
    }
    instructions.sort();
    assert_eq!(
        instructions,
        [
            "Fix the scheduler deadlock",
            "Summary: the deadlock is fixed."
        ]
    );

    let exam = store.get_set(&report.sides["exam"].set).unwrap();
    let secret = store.get(&exam.members[0]).unwrap();
    let text = serde_json::to_string(&secret.trajectory).unwrap();
    assert!(!text.contains("sk-abcdefghijklmnopqrstuvwxyz0123456789"));
    assert!(text.contains("[REDACTED:"));

    // The same sessions again: the same experiences, the same sets.
    let again =
        ingest_observed_sessions(&ctx, &[dir], &intake(Some("2026-11-02T00:00:00Z"))).unwrap();
    assert_eq!(again.sides, report.sides);
}

fn stated_training(ctx: &Context, set: &splinter_store::experiences::SetId) -> Vec<Permission> {
    let store = ctx.experiences();
    store
        .get_set(set)
        .unwrap()
        .members
        .iter()
        .map(|id| {
            let notes = store.annotations(id).unwrap().annotations;
            intake_terms(&notes).unwrap().training
        })
        .collect()
}

#[test]
fn observed_sessions_state_unknown_terms_until_the_operator_or_a_record_says_otherwise() {
    let (scratch, ctx) = context("observed-terms");
    let dir = scratch.0.join("sessions");
    sessions(&dir);
    let train =
        |report: &splinter_pipelines::observed::IngestedObserved| report.sides["train"].set.clone();

    let unstated =
        ingest_observed_sessions(&ctx, std::slice::from_ref(&dir), &intake(None)).unwrap();
    assert!(stated_training(&ctx, &train(&unstated))
        .iter()
        .all(|p| *p == Permission::Unknown));

    // Taking the same files in again under a policy restates them: the
    // earlier "unknown" about the same file no longer binds.
    let own = ObservedIntake {
        usage_policy: Some(UsagePolicy::Redistributable),
        ..intake(None)
    };
    let stated = ingest_observed_sessions(&ctx, std::slice::from_ref(&dir), &own).unwrap();
    assert!(stated_training(&ctx, &train(&stated))
        .iter()
        .all(|p| *p == Permission::Allowed));

    // A customer's session keeps its record's denial whatever the operator says.
    let mut denied = session(
        "c",
        "/work/billing",
        "2026-11-03T10:00:00Z",
        vec![
            person(1, "Reconcile the ledger"),
            json!({"step_id": 2, "source": "agent", "message": "Done."}),
        ],
    );
    denied["extra"]["sven"]["usage_record"] = json!({"training": false});
    let customer = scratch.0.join("customer");
    write(&customer, "c.json", &denied);
    let report = ingest_observed_sessions(&ctx, &[customer], &own).unwrap();
    assert!(stated_training(&ctx, &train(&report))
        .iter()
        .all(|p| *p == Permission::Forbidden));
}

pub(crate) fn customer(id: &str, grant: &str, text: &str) -> Value {
    let mut value = session(
        id,
        "/work/billing",
        "2026-11-03T10:00:00Z",
        vec![
            person(1, text),
            json!({"step_id": 2, "source": "agent", "message": "Done."}),
        ],
    );
    value["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": grant});
    value
}

pub(crate) fn sft_build(
    ctx: &Context,
    set: &splinter_store::experiences::SetId,
) -> splinter_pipelines::datasets::Built {
    use splinter_pipelines::datasets::{build, BuildRequest, SftStepOptions, ViewOptions};
    build(
        ctx,
        &BuildRequest::new(
            vec![set.clone()],
            ViewOptions::SftStep(SftStepOptions::default()),
        ),
    )
    .unwrap()
}

#[test]
fn a_withdrawn_grant_or_file_keeps_its_sessions_out_of_every_dataset_built_after() {
    use splinter_core::digest::Digest;
    use splinter_core::withdrawal::Withdrawn;
    use splinter_data::Exclusion;
    use splinter_pipelines::withdrawals::{list, withdraw};

    let (scratch, ctx) = context("observed-withdrawn");
    let dir = scratch.0.join("sessions");
    write(
        &dir,
        "kept.json",
        &customer("kept", "g-own", "Reconcile the ledger"),
    );
    write(
        &dir,
        "gone.json",
        &customer("gone", "g-1", "Close the quarter"),
    );
    write(
        &dir,
        "file.json",
        &customer("file", "g-2", "Archive the invoices"),
    );
    let report = ingest_observed_sessions(&ctx, std::slice::from_ref(&dir), &intake(None)).unwrap();
    assert_eq!(report.refused.len(), 0);
    let set = report.sides["train"].set.clone();

    let before = sft_build(&ctx, &set);
    assert_eq!(before.records, 3);
    assert_eq!(before.excluded.get(&Exclusion::Withdrawn), None);

    // Withdrawing a grant removes what was taken in under it ...
    withdraw(
        &ctx,
        Withdrawn::Grant {
            grant_ref: "g-1".into(),
        },
        "customer request",
    )
    .unwrap();
    let by_grant = sft_build(&ctx, &set);
    assert_eq!(by_grant.records, 2);
    assert_eq!(by_grant.excluded.get(&Exclusion::Withdrawn), Some(&1));

    // ... and a file, named by the digest of its bytes, removes that file.
    let bytes = fs::read(dir.join("file.json")).unwrap();
    let sha256 = Digest::sha256_of(&bytes);
    withdraw(&ctx, Withdrawn::Session { sha256 }, "").unwrap();
    let by_file = sft_build(&ctx, &set);
    assert_eq!(by_file.records, 1);
    assert_eq!(by_file.excluded.get(&Exclusion::Withdrawn), Some(&2));

    // The earlier dataset is untouched: a withdrawal is a record, not an edit.
    assert_eq!(
        ctx.datasets()
            .get(&before.dataset)
            .unwrap()
            .manifest
            .counts
            .records,
        3
    );
    assert_eq!(list(&ctx).unwrap().records().len(), 2);
    assert!(withdraw(
        &ctx,
        Withdrawn::Grant {
            grant_ref: " ".into()
        },
        ""
    )
    .is_err());
}

#[test]
fn a_dataset_of_sessions_nobody_stated_terms_for_is_refused_for_training_and_allowed_to_export() {
    use splinter_pipelines::datasets::{
        build, BuildRequest, OutputOptions, SftStepOptions, ViewOptions,
    };

    let (scratch, ctx) = context("observed-fail-closed");
    let dir = scratch.0.join("sessions");
    sessions(&dir);
    let report = ingest_observed_sessions(&ctx, std::slice::from_ref(&dir), &intake(None)).unwrap();
    let set = report.sides["train"].set.clone();
    let request = BuildRequest::new(
        vec![set.clone()],
        ViewOptions::SftStep(SftStepOptions::default()),
    );
    let refused = build(&ctx, &request).unwrap_err().to_string();
    assert!(
        refused.contains("cannot be made to train on") && refused.contains("--usage-policy"),
        "{refused}"
    );

    let mut export = request.clone();
    export.output = OutputOptions {
        export_only: true,
        ..OutputOptions::default()
    };
    assert!(build(&ctx, &export).is_ok(), "an export is not training");

    let own = ObservedIntake {
        usage_policy: Some(UsagePolicy::Redistributable),
        ..intake(None)
    };
    ingest_observed_sessions(&ctx, &[dir], &own).unwrap();
    assert!(
        build(&ctx, &request).is_ok(),
        "stated by the operator, it trains"
    );
}

fn owned(id: &str, owner: &str, scope: &str) -> Value {
    let mut value = customer(id, &format!("g-{id}"), &format!("Task of {id}"));
    value["extra"]["sven"]["usage_record"]["owner_ref"] = json!(owner);
    value["extra"]["sven"]["usage_record"]["scope"] = json!(scope);
    value
}

#[test]
fn a_tenants_root_takes_in_only_its_tenants_data_and_the_shared_root_only_what_may_be_shared() {
    use splinter_core::terms::Admission;
    use splinter_pipelines::sessions::{intake as take, IntakeRequest, DEFAULT_MAX_SESSION_BYTES};
    use splinter_pipelines::tenancy::{admission, set_admission};

    let (scratch, ctx) = context("observed-tenancy");
    let dir = scratch.0.join("sessions");
    write(
        &dir,
        "a-own.atif.json",
        &owned("a-own", "tenant-a", "tenant_only"),
    );
    write(
        &dir,
        "a-shared.atif.json",
        &owned("a-shared", "tenant-a", "shared"),
    );
    write(
        &dir,
        "b-shared.atif.json",
        &owned("b-shared", "tenant-b", "shared"),
    );
    write(
        &dir,
        "nobody.atif.json",
        &session(
            "nobody",
            "/work/x",
            "2026-11-03T10:00:00Z",
            vec![
                person(1, "Anything"),
                json!({"step_id": 2, "source": "agent", "message": "Done."}),
            ],
        ),
    );
    let paths = [dir.clone()];
    let taken = |ctx: &Context| {
        let report = take(
            ctx,
            &IntakeRequest {
                paths: &paths,
                max_bytes: DEFAULT_MAX_SESSION_BYTES,
                redact: false,
                usage_policy: None,
            },
        )
        .unwrap();
        let mut names: Vec<String> = report
            .sessions
            .iter()
            .map(|s| s.path.rsplit('/').next().unwrap().to_string())
            .collect();
        names.sort();
        (names, report.refused)
    };

    // A root nobody ruled on takes in everything.
    assert_eq!(admission(&ctx).unwrap(), Admission::Any);
    let (all, _) = taken(&ctx);
    assert_eq!(all.len(), 4);

    let (_scratch, tenant) = context("observed-tenancy-a");
    set_admission(
        &tenant,
        &Admission::Tenant {
            owner_ref: "tenant-a".into(),
        },
    )
    .unwrap();
    let (own, refused) = taken(&tenant);
    assert_eq!(own, ["a-own.atif.json", "a-shared.atif.json"]);
    assert_eq!(refused.len(), 2);
    assert!(
        refused.iter().any(|r| r.reason.contains("tenant-b")),
        "{refused:?}"
    );
    assert!(
        set_admission(&tenant, &Admission::Shared).is_err(),
        "a root's rule is fixed once set"
    );
    assert!(set_admission(
        &tenant,
        &Admission::Tenant {
            owner_ref: "tenant-a".into()
        }
    )
    .is_ok());

    let (_scratch, shared) = context("observed-tenancy-shared");
    set_admission(&shared, &Admission::Shared).unwrap();
    let (open, _) = taken(&shared);
    assert_eq!(open, ["a-shared.atif.json", "b-shared.atif.json"]);
    // The observed-experience intake holds the same rule.
    let report = ingest_observed_sessions(&shared, &[dir], &intake(None)).unwrap();
    assert_eq!(report.sessions, 2);
    assert_eq!(report.refused.len(), 2);
}

#[test]
fn a_customers_planted_secrets_and_personal_data_reach_no_dataset_and_the_scrub_is_recorded() {
    use splinter_data::pii::DETECTORS_VERSION;

    let canaries = [
        "sk-canaryabcdefghijklmnopqrstuvwxyz0123",
        "anna.canary@example.se",
        "850709-1232",
        "+46 70 123 45 67",
    ];
    let said = format!(
        "Mail {} with key {} about pnr {}, phone {}",
        canaries[1], canaries[0], canaries[2], canaries[3]
    );
    let (scratch, ctx) = context("observed-canary");
    let dir = scratch.0.join("sessions");
    let mut planted = customer("canary", "terms-2026-12", &said);
    planted["steps"][1] = json!({"step_id": 2, "source": "agent", "message": said});
    write(&dir, "canary.json", &planted);
    // The operator did not ask for redaction: a customer's session is
    // redacted and scrubbed regardless.
    let own = ObservedIntake {
        redact: false,
        ..intake(None)
    };
    let report = ingest_observed_sessions(&ctx, std::slice::from_ref(&dir), &own).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    let set = report.sides["train"].set.clone();
    let built = sft_build(&ctx, &set);
    assert!(built.records > 0);
    let mut written = String::new();
    for entry in walk(&built.path) {
        written.push_str(&String::from_utf8_lossy(&fs::read(entry).unwrap()));
    }
    for canary in canaries {
        assert!(!written.contains(canary), "{canary} reached the dataset");
    }
    let store = ctx.experiences();
    let members = store.get_set(&set).unwrap().members;
    let scrub = store
        .annotations(&members[0])
        .unwrap()
        .annotations
        .into_iter()
        .find_map(|note| match note.body {
            AnnotationBody::Intake { scrub, .. } => scrub,
            _ => None,
        })
        .expect("the intake statement records the scrub");
    assert_eq!(scrub.detectors_version, DETECTORS_VERSION);
    assert!(scrub.counts["email"] > 0 && scrub.counts["personnummer"] > 0);
}

/// Every file under `dir`.
fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    if dir.is_file() {
        files.push(dir.to_path_buf());
        return files;
    }
    for entry in fs::read_dir(dir).unwrap() {
        files.extend(walk(&entry.unwrap().path()));
    }
    files
}
