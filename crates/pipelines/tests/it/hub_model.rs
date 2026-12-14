// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases published with their
// evidence and nothing they must not carry, for its clients. If your team
// needs expertise in distributing fine-tuned models responsibly, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: a release published to a Hugging Face model repository, against a
//! local emulator of the Hub.
//!
//! * It goes to a private repository, with the files plain brain serves and
//!   a card generated from its evidence (base, training, datasets and their
//!   terms, every gate check); publishing it again commits nothing.
//! * Public publication needs approval, a licence and a release made for
//!   unrestricted distribution; refused, nothing reaches the Hub. The
//!   licence is the base's own when its model metadata stated one, recorded
//!   with the release; else the person names it.
//! * Terms that do not allow passing on what was built refuse even a
//!   private publication.
//! * A recognised secret, or item-level evaluation material, in what would
//!   be published refuses it before anything is sent.
//! * A release a run's promotion stage made is published by the same
//!   function, with a card from the run's evidence.

#![allow(clippy::unwrap_used)]

use serde_json::json;
use splinter_core::terms::{Distribution, UsagePolicy};
use splinter_pipelines::hub::{plan_model_publication, publish_model, Hub, ModelPublishRequest};

use crate::common::hub::{Emulator, Quirks};
use crate::common::Scratch;
use crate::release_tools::{context, lineage, release_with, run_release, ALIAS};

const REPO: &str = "lab/vim-model";
const KEPT: &str = "models/lab/vim-model";

fn hub(emulator: &Emulator) -> Hub {
    Hub::new(emulator.url(), Some("test-token".into()))
        .unwrap()
        .for_models()
}

fn request(release: &str, license: Option<&str>, public: bool) -> ModelPublishRequest {
    ModelPublishRequest {
        release: release.into(),
        repo: REPO.into(),
        license: license.map(str::to_owned),
        public,
    }
}

/// Whether the Hub was asked to change anything.
fn wrote(emulator: &Emulator) -> bool {
    emulator
        .log()
        .iter()
        .any(|l| l.starts_with("POST") || l.starts_with("PUT"))
}

#[test]
fn a_release_is_published_private_with_a_card_from_its_evidence() {
    let scratch = Scratch::new("hub-model-private");
    let ctx = context(&scratch);
    let [_, _, third] = lineage(&ctx);
    let emulator = Emulator::start(Quirks::default());
    let published = publish_model(&ctx, &hub(&emulator), &request(ALIAS, None, false)).unwrap();
    assert!(published.committed && published.private);
    assert_eq!(published.release, third.to_string());
    assert_eq!(emulator.private(KEPT), Some(true));
    for file in [
        "adapter.safetensors",
        "adapter-manifest.json",
        "release.json",
        "evaluation.json",
        "README.md",
    ] {
        assert!(published.files.iter().any(|f| f == file), "{file}");
        assert!(emulator.file(KEPT, file).is_some(), "{file} on the hub");
    }
    let card = String::from_utf8(emulator.file(KEPT, "README.md").unwrap()).unwrap();
    for expected in [
        "license: other",
        "base_model: Qwen/Qwen3-0.6B",
        "## Training",
        "## Datasets",
        "## Evaluation",
        "unmeasured",
        "apache-2.0",
        "## Limits",
    ] {
        assert!(card.contains(expected), "{expected} in\n{card}");
    }
    let stored = ctx.releases().get(&third).unwrap();
    assert_eq!(
        emulator.file(KEPT, "adapter.safetensors").unwrap(),
        std::fs::read(&stored.artifact).unwrap()
    );

    let again = publish_model(&ctx, &hub(&emulator), &request(ALIAS, None, false)).unwrap();
    assert!(!again.committed);
    assert_eq!(again.commit, published.commit);
    assert_eq!(emulator.commits(KEPT), 1);
}

#[test]
fn public_publication_needs_approval_a_licence_and_unrestricted_terms() {
    let scratch = Scratch::new("hub-model-public");
    let ctx = context(&scratch);
    lineage(&ctx);
    let emulator = Emulator::start(Quirks::default());
    let refused = publish_model(&ctx, &hub(&emulator), &request(ALIAS, None, true)).unwrap_err();
    assert!(refused.to_string().contains("licence"), "{refused}");
    let restricted = release_with(
        &ctx,
        "restricted",
        None,
        false,
        UsagePolicy::Redistributable.terms("apache-2.0"),
        Distribution::Restricted,
        json!({ "trainer": "spec" }),
    );
    let prefix = restricted.0.hex()[..12].to_owned();
    let refused = publish_model(
        &ctx,
        &hub(&emulator),
        &request(&prefix, Some("apache-2.0"), true),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("unrestricted"), "{refused}");
    assert!(!wrote(&emulator), "nothing reaches the hub");

    let public = publish_model(
        &ctx,
        &hub(&emulator),
        &request(ALIAS, Some("apache-2.0"), true),
    )
    .unwrap();
    assert!(!public.private);
    assert_eq!(emulator.private(KEPT), Some(false));
    let card = String::from_utf8(emulator.file(KEPT, "README.md").unwrap()).unwrap();
    assert!(card.contains("license: apache-2.0"), "{card}");
}

#[test]
fn terms_that_forbid_passing_on_refuse_even_a_private_publication() {
    let scratch = Scratch::new("hub-model-terms");
    let ctx = context(&scratch);
    let research = release_with(
        &ctx,
        "research",
        None,
        false,
        UsagePolicy::ResearchOnly.terms("research licence"),
        Distribution::Restricted,
        json!({ "trainer": "spec" }),
    );
    let emulator = Emulator::start(Quirks::default());
    let refused = publish_model(
        &ctx,
        &hub(&emulator),
        &request(&research.0.hex()[..12], None, false),
    )
    .unwrap_err();
    assert!(
        refused.to_string().contains("forbid passing on"),
        "{refused}"
    );
    assert!(!wrote(&emulator));
}

#[test]
fn a_secret_or_item_level_material_is_never_published() {
    let scratch = Scratch::new("hub-model-screen");
    let ctx = context(&scratch);
    let emulator = Emulator::start(Quirks::default());
    let publish = |name: &str, record: serde_json::Value| {
        let id = release_with(
            &ctx,
            name,
            None,
            false,
            UsagePolicy::Redistributable.terms("apache-2.0"),
            Distribution::Unrestricted,
            record,
        );
        publish_model(
            &ctx,
            &hub(&emulator),
            &request(&id.0.hex()[..12], None, false),
        )
        .unwrap_err()
        .to_string()
    };
    let secret = publish(
        "secret",
        json!({ "note": "password=hunter2-correct-horse" }),
    );
    assert!(
        secret.contains("credential") && !secret.contains("hunter2"),
        "{secret}"
    );
    let items = publish(
        "items",
        json!({ "items": [{ "task": "sealed-1", "passed": true }] }),
    );
    assert!(items.contains("item-level"), "{items}");
    assert!(!wrote(&emulator), "nothing reaches the hub");
}

#[test]
fn a_runs_promoted_release_is_published_by_the_same_function() {
    let scratch = Scratch::new("hub-model-run");
    let ctx = context(&scratch);
    let run = run_release(
        &scratch.0.join("runs/vim"),
        &UsagePolicy::Redistributable.terms("apache-2.0"),
        true,
    );
    let emulator = Emulator::start(Quirks::default());
    let published = publish_model(&ctx, &hub(&emulator), &request(&run, None, false)).unwrap();
    assert!(published.committed && published.private);
    assert_eq!(published.release, format!("{run}#release"));
    let card = String::from_utf8(emulator.file(KEPT, "README.md").unwrap()).unwrap();
    for expected in [
        "base_model: Qwen/Qwen3-0.6B",
        "- method: lora",
        "target evaluation: improved",
        "retention: retained",
        "apache-2.0",
    ] {
        assert!(card.contains(expected), "{expected} in\n{card}");
    }
    assert_eq!(
        emulator.file(KEPT, "adapter.safetensors").unwrap(),
        b"weights of lora"
    );
}

#[test]
fn the_bases_own_licence_lets_a_release_go_public_without_one_named() {
    let scratch = Scratch::new("hub-model-licence");
    let ctx = context(&scratch);
    let licensed = release_with(
        &ctx,
        "licensed",
        None,
        false,
        UsagePolicy::Redistributable.terms("apache-2.0"),
        Distribution::Unrestricted,
        json!({ "trainer": "spec", "base_license": "mit" }),
    );
    let emulator = Emulator::start(Quirks::default());
    // What a person approves a public publication on, nothing sent.
    let plan = plan_model_publication(&ctx, &request(&licensed.0.hex()[..12], None, true)).unwrap();
    assert_eq!(plan.license.as_deref(), Some("mit"));
    assert!(plan.license_from_base);
    assert_eq!(plan.identity, licensed.0.to_string());
    assert!(plan.files.iter().any(|f| f == "README.md"));
    assert!(!wrote(&emulator));
    let public = publish_model(
        &ctx,
        &hub(&emulator),
        &request(&licensed.0.hex()[..12], None, true),
    )
    .unwrap();
    assert!(!public.private);
    let card = String::from_utf8(emulator.file(KEPT, "README.md").unwrap()).unwrap();
    assert!(card.contains("license: mit"), "{card}");
    assert!(card.contains("its metadata states it: mit"), "{card}");

    // A run's release reads its base's licence from the model store.
    let run = run_release(
        &scratch.0.join("runs/vim"),
        &UsagePolicy::Redistributable.terms("apache-2.0"),
        true,
    );
    let base = scratch.0.join("models/Qwen/Qwen3-0.6B");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("README.md"), "---\nlicense: apache-2.0\n---\n").unwrap();
    let other = Emulator::start(Quirks::default());
    publish_model(&ctx, &hub(&other), &request(&run, None, true)).unwrap();
    let card = String::from_utf8(other.file(KEPT, "README.md").unwrap()).unwrap();
    assert!(card.contains("license: apache-2.0"), "{card}");
    let released: serde_json::Value =
        serde_json::from_slice(&other.file(KEPT, "release.json").unwrap()).unwrap();
    assert_eq!(released["base_license"], "apache-2.0");
}
