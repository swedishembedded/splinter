// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that stop within seconds
// of an operator's interrupt and continue from what they committed, for its
// clients. If your team needs expertise in cancellable model-serving
// clients, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: an interrupt does not wait for the model. A run whose model never
//! answers stops well within the deadline its call would wait out, having committed nothing
//! of the items in flight, and a resume against a model that answers
//! completes the same run.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, RunError, Services};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::connections;
use crate::teacher_judge::{author, docs, items, recipe, Scripted, FACTS, MODELS};

/// A model that accepts every request and never answers it.
struct Silent {
    asked: AtomicUsize,
}

#[async_trait::async_trait]
impl ModelProvider for Silent {
    fn name(&self) -> &str {
        "silent"
    }
    fn model_name(&self) -> &str {
        "model-1"
    }
    async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        std::future::pending().await
    }
}

/// The author writes tasks; the tutor is whichever model it is given.
struct Classroom {
    tutor: Arc<dyn ModelProvider>,
}

impl Models for Classroom {
    fn model(&self, binding: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        let provider: Arc<dyn ModelProvider> = match binding.model.as_str() {
            "org/author" => author(),
            "org/tutor" => Arc::clone(&self.tutor),
            other => return Err(format!("no scripted model {other}")),
        };
        Ok(Model::new(provider, format!("scripted/{}", binding.model)))
    }
}

const TAUGHT: &str = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher, deadline_seconds: 120 }
";

/// How long after the interrupt the run may take to stop: half the
/// deadline a call that waited for the silent model would spend, so only a
/// run that waited for it fails, however loaded the machine.
const STOPPED_WITHIN: Duration = Duration::from_secs(60);

/// The services of one run of `classroom`'s models.
fn services<'a>(backend: &'a FakeBackend, classroom: &'a Classroom) -> Services<'a> {
    Services {
        withdrawals: None,
        backend,
        trainer: None,
        models: Some(classroom),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    }
}

#[test]
fn an_interrupt_stops_a_run_whose_model_never_answers_and_a_resume_completes_it() {
    let repo = docs();
    let text = recipe(MODELS, TAUGHT).replace("KIND", "recall");
    let resolved = resolve(&repo.root, &text, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let dir = tempfile::tempdir().unwrap();
    let silent = Arc::new(Silent {
        asked: AtomicUsize::new(0),
    });
    let classroom = Classroom {
        tutor: silent.clone(),
    };
    let interrupted = AtomicBool::new(false);
    let interrupted_at = std::sync::Mutex::new(None);
    let stopped = std::thread::scope(|scope| {
        scope.spawn(|| {
            while silent.asked.load(Ordering::SeqCst) == 0 {
                std::thread::sleep(Duration::from_millis(20));
            }
            *interrupted_at.lock().unwrap() = Some(Instant::now());
            interrupted.store(true, Ordering::SeqCst);
        });
        Factory::open(
            &resolved,
            dir.path(),
            services(&backend, &classroom),
            "test",
        )
        .unwrap()
        .with_cancel(|| interrupted.load(Ordering::SeqCst))
        .run()
    });
    assert!(matches!(stopped, Err(RunError::Cancelled)), "{stopped:?}");
    let waited = interrupted_at.lock().unwrap().unwrap().elapsed();
    assert!(
        waited < STOPPED_WITHIN,
        "the run waited {waited:?} for the model after the interrupt"
    );
    assert!(!dir.path().join("taught").join("items.json").exists());

    let classroom = Classroom {
        tutor: Scripted::new(|_| FACTS[0].3.to_owned()),
    };
    Factory::open(
        &resolved,
        dir.path(),
        services(&backend, &classroom),
        "test",
    )
    .unwrap()
    .run()
    .unwrap();
    assert_eq!(items(dir.path(), "taught").len(), FACTS.len());
}
