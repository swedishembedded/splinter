// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning that trains
// every weight of a served policy on its own rollouts and rolls it back on
// evidence, for its clients. If your team needs expertise in continuous
// full-parameter training, you can procure our services by sending an email
// to info@swedishembedded.com.

//! Spec (GPU-free, end to end): `train.online` with `policy: weights` trains
//! every weight of its base. Its stream publishes weights (no adapter
//! settings reach the server) and the stage's candidate is a full model built
//! from the checkpoint the run ends with. A watchdog's rollback starts the
//! next epoch from the weights of the held anchor version, by the id the
//! server serves it under. What a weights run cannot do is refused before
//! any stage runs: continue a candidate, or have its watchdog's evaluations
//! run on evaluation servers (which serve adapters).

#![allow(clippy::unwrap_used)]

use crate::common;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use common::{config, Scratch};
use serde_json::{json, Value};
use splinter_agent::solve::Model;
use splinter_core::clock::FixedClock;
use splinter_core::model_ref::ModelRef;
use splinter_factory::connections::Connections;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{EvaluationServers, Factory, RunError, Services};
use splinter_factory::training::BrainTrainer;
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::ArtifactStore;
use splinter_orchestrator::Context;
use splinter_pipelines::episodes::online::{FactoryRollouts, OnlinePolicy};
use splinter_pipelines::episodes::EpisodeSettings;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};

use super::online_factory::fakes::{FakeBackend, Outcome};
use super::online_factory::{repo, task, Policy};

/// The scripted policy with its draws fixed: it solves every task, or none.
struct Fixed(bool);

#[async_trait::async_trait]
impl ModelProvider for Fixed {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "policy-fixed"
    }
    async fn complete(&self, mut req: CompletionRequest) -> anyhow::Result<ResponseStream> {
        // The scripted policy solves a task when the seed is even.
        req.sampling.seed = Some(u64::from(!self.0));
        Policy.complete(req).await
    }
}

// seed: a recipe states every seed; the scripted policy's choices follow the rollouts' own seeds.
const RECIPE: &str = r#"
schema: splinter.recipe/v2
name: weights
inputs:
  course: { kind: files, path: collections/rl.yaml }
models:
  student: "brain:Qwen/Toy"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - { id: monitor, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: monitor } }
  - { id: confirm, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: confirm } }
  - id: online
    uses: train.online
    inputs: { tasks: $stages.tasks.tasks, monitor: $stages.monitor.tasks, confirm: $stages.confirm.tasks }
    with:
      base: student
      policy: weights
      groups: 8
      group_size: 4
      max_concurrent_attempts: 4
      max_staleness: 100
      rollout_tokens: 4
      step_tokens: 8
      queue_tokens: 64
      checkpoint_every: 1
      max_output_tokens: 48
      seed: 3
      params: { train_precision: "weights=bf16,projected=64,refresh=16" }
WATCHDOG
"#;

/// The watchdog of a run that rolls back once: the first three discordant pairs in the anchor's favour decide.
const WATCHDOG: &str = r#"
      watchdog:
        bounds: { guard_skip_rate: 1.0, ratio_max: 1000, truncation_rate: 1.0, infra_failure_rate: 1.0,
                  window: 8, min_rollouts: 1000 }
        drift: { slack: 0.05, threshold: 10, reference_window: 3 }
        test: { delta: 0.25, alpha: 0.5, beta: 0.5, max_discordant: 12 }
        evaluate_every: 1
        monitor_size: 12
        max_uses: 50
        max_rollbacks: 1
        cooldown: 0.5
"#;

/// A repository with training, monitor and confirm tasks.
fn tasks_repo(root: &Path) {
    repo(root);
    for (id, file) in [
        ("monitor/one", "greeting.txt"),
        ("monitor/two", "count.txt"),
        ("monitor/three", "greeting.txt"),
        ("monitor/four", "count.txt"),
        ("monitor/five", "greeting.txt"),
        ("monitor/six", "count.txt"),
        ("monitor/seven", "greeting.txt"),
        ("monitor/eight", "count.txt"),
        ("monitor/nine", "greeting.txt"),
        ("monitor/ten", "count.txt"),
        ("monitor/eleven", "greeting.txt"),
        ("monitor/twelve", "count.txt"),
        ("confirm/sealed", "greeting.txt"),
    ] {
        let (instruction, check) = if file == "count.txt" {
            (
                "Make count.txt hold the number three.",
                "grep -qx 3 count.txt",
            )
        } else {
            (
                "Write hello world into greeting.txt.",
                "grep -q 'hello world' greeting.txt",
            )
        };
        task(root, id, instruction, file, check);
    }
}

/// A scripted training service with its artifact store, and the trainer over it.
struct World {
    scratch: Scratch,
    service: ScriptedEndpoint,
    trainer: BrainTrainer,
    resolved: splinter_factory::resolve::Resolved,
}

fn world(name: &str, recipe: &str) -> World {
    let scratch = Scratch::new(name);
    let root = scratch.0.join("repo");
    tasks_repo(&root);
    let store = scratch.0.join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()));
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_refused_wait(Duration::from_millis(50));
    let trainer = BrainTrainer::new(endpoints, scratch.0.join("models"));
    let connections = Connections::parse(&format!(
        "connections:\n  brain: {{ protocol: openai, url: \"{}\" }}\n",
        service.url()
    ))
    .unwrap();
    let resolved = resolve(&root, recipe, connections).unwrap();
    World {
        scratch,
        service,
        trainer,
        resolved,
    }
}

impl World {
    /// Runs the recipe; each rollout asks the policy `choose` makes of the id it is served under.
    fn run(
        &self,
        choose: impl Fn(&str) -> OnlinePolicy + Send + Sync + 'static,
        servers: Option<&EvaluationServers<'_>>,
    ) -> Result<(), RunError> {
        let ctx = Context::new(config(&self.scratch), false)
            .unwrap()
            .with_clock(Box::new(FixedClock::new("2026-12-01T09:00:00.000Z")))
            .with_model(
                ModelRef::policy_default(),
                Model::new(Arc::new(Policy), "scripted/policy-1"),
            );
        // seed: episodes draw their own seeds from the stage's.
        let rollouts = FactoryRollouts::new(&ctx, EpisodeSettings::new(1, 0), move |served| {
            Ok(choose(served))
        });
        let backend = FakeBackend::with(Outcome::Fail);
        let services = Services {
            withdrawals: None,
            backend: &backend,
            trainer: Some(&self.trainer),
            models: None,
            variables: None,
            online: Some(&rollouts),
            build: splinter_core::build::BuildInfo::this_executable(),
        };
        let mut factory = Factory::open(
            &self.resolved,
            &self.scratch.0.join("run"),
            services,
            "test",
        )
        .unwrap();
        if let Some(servers) = servers {
            factory = factory.with_evaluation_servers(servers);
        }
        factory.run().map(drop)
    }

    /// The `stream` document of every run the service was asked to create, and its other params.
    fn streams(&self) -> Vec<(Value, Value)> {
        self.service
            .jobs()
            .created()
            .into_iter()
            .map(|params| {
                let doc: Value = serde_json::from_str(params["stream"].as_str().unwrap()).unwrap();
                (doc, params)
            })
            .collect()
    }

    fn product(&self, file: &str) -> Value {
        let path = self.scratch.0.join("run/online").join(file);
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }
}

fn mixed() -> OnlinePolicy {
    OnlinePolicy::Model(Model::new(Arc::new(Policy), "scripted/policy-1"))
}

fn fixed(solves: bool) -> OnlinePolicy {
    OnlinePolicy::Model(Model::new(Arc::new(Fixed(solves)), "scripted/policy-fixed"))
}

#[test]
fn a_weights_stage_publishes_weights_and_its_candidate_is_the_full_model_the_run_ended_with() {
    let world = world("online-weights", &RECIPE.replace("WATCHDOG\n", ""));
    world.run(|_| mixed(), None).unwrap();

    let streams = world.streams();
    assert_eq!(streams.len(), 1, "{streams:?}");
    let (doc, params) = &streams[0];
    assert!(
        doc["publish_weights"].as_str().is_some() && doc.get("publish_adapter").is_none(),
        "{doc}"
    );
    assert!(doc.get("start_adapter").is_none() && doc.get("start_weights").is_none());
    for adapter_setting in [
        "rank",
        "alpha",
        "adapter_id",
        "base_format",
        "return_adapter",
    ] {
        assert!(params.get(adapter_setting).is_none(), "{params}");
    }
    assert_eq!(
        params["train_precision"], "weights=bf16,projected=64,refresh=16",
        "the training precision reaches the job as the recipe wrote it"
    );

    let candidate = world.product("candidate.json");
    assert_eq!(candidate["kind"], "full");
    let artifacts: Vec<&str> = candidate["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["path"].as_str().unwrap())
        .collect();
    assert!(
        artifacts.contains(&"checkpoint/model.safetensors")
            && artifacts.contains(&"checkpoint/config.json"),
        "{artifacts:?}"
    );
    let weights = candidate["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["path"] == "checkpoint/model.safetensors")
        .unwrap();
    assert_eq!(
        weights["digest"], candidate["report"]["weights_sha256"],
        "the candidate's weights are the ones the run reported"
    );
    assert!(candidate["report"]["checkpoint_digest"].is_string());

    // Its learner's step frames are committed with it and read as any
    // training stage's progress is.
    let progress =
        splinter_factory::observe::progress::progress_of(&world.scratch.0.join("run"), "online")
            .unwrap();
    assert_eq!(
        progress.source,
        splinter_factory::observe::progress::ProgressSource::Committed
    );
    assert!(!progress.points.is_empty(), "{progress:?}");
    assert!(
        !world
            .scratch
            .0
            .join("run/online/adapter.safetensors")
            .exists(),
        "a weights stage leaves no adapter"
    );
}

#[test]
fn a_rollback_in_a_weights_stage_restarts_from_the_weights_of_the_held_anchor_version() {
    let world = world(
        "online-weights-rollback",
        &RECIPE.replace("WATCHDOG\n", WATCHDOG),
    );
    // Every rollout of a weights run is pinned to a version (the server serves no other id). The anchor is the first
    // version, the weights the run starts from, which solves some tasks: its groups have something to learn from.
    // Every later version of the first epoch solves none, so over the monitor tasks the anchor wins the discordant
    // pairs and the watchdog rolls back; the second epoch starts from the anchor's weights and trains as the first did.
    world
        .run(
            |served| match served.rsplit_once("-v") {
                None => mixed(),
                Some((_, "1")) => mixed(),
                Some(_) if served.contains(":e1-v") => mixed(),
                Some(_) => fixed(false),
            },
            None,
        )
        .unwrap();

    let report = world.product("report.json");
    let audits = report["watchdog"]["audits"].as_array().unwrap();
    assert_eq!(audits.len(), 1, "one rollback: {:#}", report["watchdog"]);
    let anchor = audits[0]["anchor"]["id"].as_str().unwrap();
    assert!(anchor.ends_with("-v1"), "{anchor}");

    let streams = world.streams();
    assert_eq!(streams.len(), 2, "one stream per epoch: {streams:?}");
    let (first, second) = (&streams[0].0, &streams[1].0);
    assert!(first.get("start_weights").is_none(), "{first}");
    assert_eq!(
        second["start_weights"],
        json!({"version": anchor}),
        "the next epoch starts from the held anchor"
    );
    assert!(
        second["publish_weights"].as_str().unwrap().ends_with(":e1"),
        "{second}"
    );
    for (doc, _) in &streams {
        assert!(doc.get("publish_adapter").is_none() && doc.get("start_adapter").is_none());
    }
    assert_eq!(world.product("candidate.json")["kind"], "full");
}

#[test]
fn what_a_weights_stage_cannot_do_is_refused_before_any_stage_runs() {
    // Evaluation servers serve adapters from the artifact store: a weights stage's watchdog cannot use them.
    let world = world(
        "online-weights-servers",
        &RECIPE.replace("WATCHDOG\n", WATCHDOG),
    );
    let eval = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")]);
    let ctx = Context::new(config(&world.scratch), false).unwrap();
    let eval_rollouts = FactoryRollouts::new(
        &ctx,
        // seed: refused before any rollout.
        EpisodeSettings::new(1, 0),
        |_| Ok(OnlinePolicy::Reference(ModelRef::policy_default())),
    );
    let servers = EvaluationServers {
        endpoints: BrainEndpoints::new(vec![eval.url()], SCRIPTED_KEY).unwrap(),
        rollouts: vec![&eval_rollouts],
    };
    let refused = world
        .run(|_| mixed(), Some(&servers))
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("policy: weights") && refused.contains("evaluation servers"),
        "{refused}"
    );
    assert!(
        world.service.jobs().created().is_empty(),
        "nothing was trained"
    );

    // A weights stage starts from a version a server serves, never from a candidate.
    let continuing = RECIPE.replace("WATCHDOG\n", "").replace(
        "  - id: online\n",
        "  - id: adapter\n    uses: train.online\n    inputs: { tasks: $stages.tasks.tasks }\n    with: { base: student, groups: 2, rollout_tokens: 4, step_tokens: 8, queue_tokens: 64, seed: 3 }\n  - id: online\n",
    ).replace("tasks: $stages.tasks.tasks, monitor", "tasks: $stages.tasks.tasks, start: $stages.adapter.model, monitor");
    let world = self::world("online-weights-start", &continuing);
    let refused = world.run(|_| mixed(), None).unwrap_err().to_string();
    assert!(
        refused.contains("policy: weights") && refused.contains("start"),
        "{refused}"
    );
    assert!(world.service.jobs().created().is_empty());
}
