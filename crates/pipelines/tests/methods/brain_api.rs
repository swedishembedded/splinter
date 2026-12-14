// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training clients held to the real service
// they drive, checked on a toy model on the CPU, for its clients. If your
// team needs expertise in fine-tuning through a serving engine's API, you
// can procure our services by sending an email to info@swedishembedded.com.

//! What brain answers before a run and after a merge, on the toy base on the CPU: a fine-tune checked with
//! `validate_only` (the plan it would train with, each dataset as its trainer read it, nothing trained), a record
//! rendered by the base's chat template with its per-token loss mask, and a merged adapter exported as a quantized
//! GGUF fetched by digest.

use splinter_core::annotation::Strength;
use splinter_core::digest::Digest;
use splinter_data::SftFinal;
use splinter_model::served_train::{
    check_dataset, export_served, merge_served, validate_fine_tune, CheckSpec, ExportSource,
    GgufExport, Install,
};
use splinter_model::train::{BasePrecision, FineTune};

use crate::lab::{dataset, demonstrations, Lab};
use crate::world::split;

#[test]
#[ignore = "trains a toy model and starts brain: make test/methods runs it"]
fn brain_checks_a_run_renders_its_records_and_exports_a_merge_as_a_gguf() {
    let lab = Lab::new();
    let brain = lab.endpoints();
    let train = lab.dir.path().join("check-train.jsonl");
    dataset(
        &SftFinal::new(Strength::Executable),
        &demonstrations(&split().train[..8]),
        &train,
    );
    let attempt = lab.attempt("check");
    let request = FineTune {
        model_dir: &lab.base,
        train: &train,
        held_out: &train,
        held_out_text: None,
        monitor: None,
        eval_every: 0,
        patience: 0,
        attempt_dir: &attempt,
        steps: 2,
        rank: 4,
        alpha: 8.0,
        replay: &[],
        replay_share: None,
        weighted_replay: &[],
        grad_accum: 1,
        continue_from: None,
        cancel: None,
        base: BasePrecision::Fp32,
        learning_rate: Some(1e-3),
        weight_decay: 0.0,
        // seed: nothing is drawn by a check; the seed only picks the endpoint asked.
        seed: 1,
        max_block: None,
        thinking: false,
        pack_answers: false,
        on_step: None,
        keep_evaluations: None,
        resume_key: Some("brain-api-check"),
        checkpoint_every: Some(1),
    };
    let checked = validate_fine_tune(brain, &request).unwrap();
    assert_eq!(checked.objective, "sft", "{checked:?}");
    assert_eq!(checked.datasets["train"].records, 8, "{checked:?}");
    assert!(
        checked.datasets["train"].supervised_tokens > 0,
        "{checked:?}"
    );
    assert!(
        checked.device_bytes.is_some_and(|b| b > 0) && checked.footprint.is_some(),
        "{checked:?}"
    );
    assert_eq!(checked.rank, Some(4));

    // Each record rendered by the base's chat template: the runs expand to the counts brain lists.
    let mut spec = CheckSpec::chat("toy/chat", false, false);
    spec.render = true;
    let report = check_dataset(brain, &train, &spec).unwrap();
    assert_eq!(report.rendered.len(), report.per_record.len());
    for (rendered, counted) in report.rendered.iter().zip(&report.per_record) {
        assert_eq!(rendered.line, counted.line);
        let mask = rendered.examples[0].loss_mask();
        let trained = mask.iter().filter(|t| **t).count();
        assert_eq!(
            (mask.len() - trained, trained),
            (counted.prompt, counted.trained)
        );
    }

    // An adapter merged into the toy base, and the merge exported as a GGUF by brain.
    let adapter = lab.sft("merged", &train, &train, 2, None);
    let models = lab.dir.path().join("models");
    let merged = merge_served(
        brain,
        &lab.base,
        &adapter,
        &Install {
            models_dir: &models,
            name: "brain-api-merged",
        },
        &lab.attempt("merge"),
        None,
    )
    .unwrap();
    assert!(merged.weights.is_file());
    let mut export = GgufExport::of(ExportSource::Model("local/brain-api-merged".into()));
    export.tier = Some("Q8_0".into());
    let out = lab.dir.path().join("merged-Q8_0.gguf");
    let gguf = export_served(brain, &export, &lab.attempt("export"), &out, None).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(Digest::of(&bytes), gguf.artifact_digest);
    assert_eq!((gguf.tier.as_str(), gguf.format.as_str()), ("Q8_0", "gguf"));
    assert!(
        gguf.quantized > 0 && gguf.quantized <= gguf.tensors,
        "{gguf:?}"
    );
}
