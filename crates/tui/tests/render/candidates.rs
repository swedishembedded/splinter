// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose every candidate can be
// traced to the data, the settings and the evidence behind it, for its
// clients. If your team needs expertise in auditable fine-tuning pipelines,
// you can procure our services by sending an email to info@swedishembedded.com.

//! The Models view as drawn: a candidate's parent, training configuration,
//! datasets, evaluations and release decision below its row, and a release's
//! lineage where a release is selected, each row registered where it is
//! drawn.

use splinter_app::ids::{Pane, RowId};
use splinter_app::input::{Hit, Key};

use super::screen;

#[test]
fn a_candidate_shows_how_it_was_trained_and_what_its_release_decided() {
    let mut s = screen(140, 30);
    s.keys(&[Key::ch('G'), Key::ch('7')]);
    let text = s.text();
    assert!(text.contains("Candidate"), "{text}");
    assert!(text.contains("parent: the base"), "{text}");
    assert!(
        text.contains("training: lora on brain:Qwen/Qwen3-4B, rank 8, 40 steps, seed 1"),
        "{text}"
    );
    assert!(text.contains("trained on sft"), "{text}");
    assert!(text.contains("evaluation eval-lora-r8 (target)"), "{text}");
    assert!(text.contains("release release promoted it"), "{text}");
    assert!(
        !text.contains("learning rate"),
        "a setting nobody stated is absent: {text}"
    );

    // The candidate's row is where it is drawn.
    let (x, y) = s.find("lora-r8").unwrap();
    assert_eq!(
        s.hits.at(x, y),
        Some(&Hit::Row {
            pane: Pane::Models,
            row: RowId::Model("lora-r8".into())
        }),
        "{text}"
    );

    // A release says the chain it came from instead.
    s.keys(&[Key::ch('j')]);
    let text = s.text();
    assert!(text.contains("Lineage"), "{text}");
    assert!(!text.contains("parent: the base"), "{text}");
}
