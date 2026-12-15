// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that stop spending compute the
// moment a run cannot go on, for its clients. If your team needs expertise in
// resumable machine-learning controllers, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A run ends where an operation that declares it may halt says it did
//! (`halted.json` in its product): the stages that wait for it, by what they
//! consume or by `after`, do not run. A file of that name from an operation
//! that declares nothing is only a product. A stage waiting `after` a whole
//! subrecipe runs once every stage of it has completed.

use std::path::Path;

use serde_json::Value;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_factory::execute::{Call, Execute, Outcome};
use splinter_factory::registry::{OperationSpec, Registry};
use splinter_factory::resolve::{resolve_with, Resolved};
use splinter_factory::run::{Factory, RunError, RunManifest, Services};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome as Trial};
use crate::repo::{connections, Repo};

/// `test.declares` and `test.silent`: copy nothing, write a product, and
/// write `halted.json` when the `halt` parameter says so. Only the first
/// declares that it may halt.
struct Write {
    name: &'static str,
    declares: bool,
}

fn port(name: &str) -> Port {
    Port {
        name: name.into(),
        kind: ArtifactKind::Files,
        many: false,
        optional: false,
    }
}

impl OperationSpec for Write {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: self.name.into(),
            revision: 1,
            summary: self.name.into(),
            inputs: vec![port("text")],
            outputs: vec![port("out")],
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "halt": { "type": "boolean" } },
                "additionalProperties": false
            }),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }
    fn check(&self, _: &Value) -> Result<(), String> {
        Ok(())
    }
    fn may_halt(&self) -> bool {
        self.declares
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Write {
    fn implementation(&self) -> String {
        "test write 1".into()
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        std::fs::write(call.out.join("product.txt"), "made").map_err(|e| e.to_string())?;
        if call.params["halt"].as_bool().unwrap_or(false) {
            std::fs::write(
                call.out.join("halted.json"),
                r#"{"reason": "the test stopped here"}"#,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(Outcome::Produced)
    }
}

fn resolved(repo: &Repo, recipe: &str) -> Resolved {
    let registry: Registry = splinter_factory::builtins::registry()
        .with(Write {
            name: "test.declares",
            declares: true,
        })
        .with(Write {
            name: "test.silent",
            declares: false,
        });
    resolve_with(&repo.root, recipe, connections(), registry).unwrap()
}

fn run(resolved: &Resolved, dir: &Path) -> Result<RunManifest, RunError> {
    run_with(resolved, dir, None)
}

fn run_with(
    resolved: &Resolved,
    dir: &Path,
    trainer: Option<&FakeTrainer>,
) -> Result<RunManifest, RunError> {
    let backend = FakeBackend::with(Trial::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: trainer.map(|t| t as &dyn splinter_factory::training::Trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(resolved, dir, services, "test")?;
    factory.run()
}

fn recipe(halting: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: halts
inputs: {{ seed: {{ kind: files, path: seed }} }}
stages:
  - {{ id: stop, uses: {halting}, inputs: {{ text: $inputs.seed }}, with: {{ halt: true }} }}
  - {{ id: waits, uses: test.silent, after: [stop], inputs: {{ text: $inputs.seed }} }}
  - {{ id: free, uses: test.silent, inputs: {{ text: $inputs.seed }} }}
"
    )
}

fn keys(manifest: &RunManifest) -> Vec<&str> {
    manifest.stages.iter().map(|s| s.key.as_str()).collect()
}

#[test]
fn a_halt_from_an_operation_that_declares_it_blocks_the_stages_waiting_after_it() {
    let repo = Repo::new();
    repo.write("seed/seed.txt", "seed");
    let dir = tempfile::tempdir().unwrap();
    let manifest = run(&resolved(&repo, &recipe("test.declares")), dir.path()).unwrap();
    assert_eq!(keys(&manifest), ["stop", "free"]);
    assert_eq!(manifest.halted.len(), 1);
    assert_eq!(manifest.halted[0].stage, "stop");
    assert_eq!(manifest.halted[0].reason, "the test stopped here");
}

#[test]
fn a_halted_file_from_an_operation_that_declares_no_halt_is_only_a_product() {
    let repo = Repo::new();
    repo.write("seed/seed.txt", "seed");
    let dir = tempfile::tempdir().unwrap();
    let manifest = run(&resolved(&repo, &recipe("test.silent")), dir.path()).unwrap();
    assert_eq!(keys(&manifest), ["stop", "waits", "free"]);
    assert!(manifest.halted.is_empty(), "{:?}", manifest.halted);
}

#[test]
fn a_stage_waiting_after_a_subrecipe_runs_once_the_whole_subrecipe_completed() {
    let repo = Repo::new();
    repo.write("seed/seed.txt", "seed");
    repo.write(
        "fragment.yaml",
        "schema: splinter.recipe/v2
name: fragment
inputs: { text: { kind: files, path: unused } }
stages:
  - { id: first, uses: test.silent, inputs: { text: $inputs.text } }
  - { id: second, uses: test.silent, inputs: { text: $inputs.text } }
outputs: { out: $stages.second.out }
",
    );
    let recipe = "schema: splinter.recipe/v2
name: after_subrecipe
inputs: { seed: { kind: files, path: seed } }
stages:
  - { id: made, uses: test.silent, inputs: { text: $inputs.seed } }
  - { id: book, uses: recipe, inputs: { text: $stages.made.out }, with: { recipe: fragment.yaml } }
  - { id: last, uses: test.silent, after: [book], inputs: { text: $inputs.seed } }
";
    let dir = tempfile::tempdir().unwrap();
    let manifest = run(&resolved(&repo, recipe), dir.path()).unwrap();
    assert_eq!(
        keys(&manifest),
        ["made", "book.first", "book.second", "last"]
    );
}

/// A workflow file a recipe's subrecipe stage loads is one of the run's
/// inputs: changed after the run began, the lock names it, so the run is
/// refused rather than continued on a graph it did not start with.
#[test]
fn a_changed_workflow_is_a_changed_input_of_the_run() {
    let repo = Repo::new();
    repo.write("seed/seed.txt", "seed");
    let fragment = |second: &str| {
        format!(
            "schema: splinter.recipe/v2
name: fragment
inputs: {{ text: {{ kind: files, path: unused }} }}
stages:
  - {{ id: first, uses: test.silent, inputs: {{ text: $inputs.text }} }}
  - {{ id: {second}, uses: test.silent, inputs: {{ text: $inputs.text }} }}
outputs: {{ out: $stages.{second}.out }}
"
        )
    };
    repo.write("fragment.yaml", &fragment("second"));
    let recipe = "schema: splinter.recipe/v2
name: after_subrecipe
inputs: { seed: { kind: files, path: seed } }
stages:
  - { id: made, uses: test.silent, inputs: { text: $inputs.seed } }
  - { id: book, uses: recipe, inputs: { text: $stages.made.out }, with: { recipe: fragment.yaml } }
";
    let before = resolved(&repo, recipe).lock;
    repo.write("fragment.yaml", &fragment("renamed"));
    let after = resolved(&repo, recipe).lock;
    assert_eq!(
        after.changes(&before),
        ["the workflow fragment.yaml changed"]
    );

    // A lock made before workflows were kept is compared without them, so a
    // run started then still continues.
    let mut older = before.clone();
    older.workflows = None;
    assert!(after.changes(&older).is_empty());
}

/// A trainer below its `min_records` ends the run at its datasets on its own,
/// not through a `dataset.floor` stage: the stage waiting `after` it is blocked
/// and the run reports the halt.
#[test]
fn a_trainer_below_its_record_floor_blocks_the_stages_waiting_after_it() {
    let repo = Repo::new();
    repo.write("seed/seed.txt", "seed");
    repo.write(
        "records/train.jsonl",
        r#"{"messages":[{"role":"user","content":"do it","train":false},{"role":"assistant","content":"done","train":true}],"tools":[],"metadata":{"group":"g"}}
"#,
    );
    // seed: a recipe states every seed; the fake trainer draws nothing from them.
    let recipe = "schema: splinter.recipe/v2
name: trainer_halts
inputs:
  seed: { kind: files, path: seed }
  records: { kind: files, path: records }
models:
  student: \"brain:Qwen/Qwen3-4B\"
stages:
  - { id: text, uses: dataset.import, inputs: { records: $inputs.records }, with: { target: student } }
  - { id: lora, uses: model.train, inputs: { dataset: $stages.text.dataset }, with: { base: student, method: lora, params: { rank: 8 }, seed: 1, min_records: 1000 } }
  - { id: waits, uses: test.silent, after: [lora], inputs: { text: $inputs.seed } }
";
    let trainer = FakeTrainer::default();
    let dir = tempfile::tempdir().unwrap();
    let manifest = run_with(&resolved(&repo, recipe), dir.path(), Some(&trainer)).unwrap();
    assert_eq!(keys(&manifest), ["text", "lora"]);
    assert_eq!(manifest.halted.len(), 1, "{:?}", manifest.halted);
    assert_eq!(manifest.halted[0].stage, "lora");
    assert!(
        manifest.halted[0].reason.contains("1000"),
        "{}",
        manifest.halted[0].reason
    );
    assert!(
        trainer.trained.lock().unwrap().is_empty(),
        "nothing trained"
    );
}

/// A stage the schedule leaves over, with a dependency that neither completed
/// nor halted, fails naming what it waited for rather than ending the run as
/// if it had nothing to do. The compiler never plans one, so the plan is
/// edited after it was compiled.
#[test]
fn a_stage_waiting_for_what_never_ran_fails_naming_it() {
    let repo = Repo::new();
    repo.write("seed/seed.txt", "seed");
    let mut resolved = resolved(&repo, &recipe("test.silent"));
    let free = resolved
        .plan
        .stages
        .iter_mut()
        .find(|stage| stage.key == "free")
        .unwrap();
    free.depends_on.push("ghost".into());
    assert!(
        !resolved.plan.is_ordered(),
        "a stage waiting for one that is no stage above it is unordered"
    );
    let dir = tempfile::tempdir().unwrap();
    let failure = run(&resolved, dir.path()).unwrap_err().to_string();
    assert!(
        failure.contains("free") && failure.contains("never ran") && failure.contains("ghost"),
        "{failure}"
    );
}
